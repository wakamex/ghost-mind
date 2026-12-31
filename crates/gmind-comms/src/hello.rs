//! How the gminds of a tribe tell each other who is in it. Each says hello to every key of the others that it knows,
//! with its own proof and the ids of those that it has, and gets the ones that it lacks. All of it is sealed for the
//! receiver. Nobody has to trust whoever passes a proof on, because each gmind checks it by itself.

use crate::claim::Proof;
use crate::config::{CommsConfig, now_unix_secs};
use crate::tribe::{Known, LOOK_EVERY_S, look, take_in};
use crate::{COPIES_AT_ONCE, Relays, load_roster, ship, stored, way_to};
use anyhow::Result;
use futures_util::future::join_all;
use gmind_mission::TribeRoster;
use nostr::nips::nip44;
use nostr::prelude::{Event, Keys, PublicKey};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::time::Duration;
use tokio::sync::Notify;
use tokio::sync::mpsc::UnboundedReceiver;

const HELLO: &str = "hello";
const ANSWER: &str = "answer";
pub(crate) const TOPICS: [&str; 2] = [HELLO, ANSWER];

/// How long a relay keeps a note, and how often each gmind says hello again. So a relay always has a hello for somebody
/// who has been away.
const KEPT_S: u64 = 7 * 86_400;
const HELLO_EVERY_S: u64 = 5 * 86_400;
/// How many proofs of others go in one note, so that a relay takes it. Whoever lacks more says hello again.
const PER_NOTE: usize = 8;
/// How many notes wait while the chain does not answer.
const MOST_WAITING: usize = 200;
/// How often `gmind comms watch` tries again what did not work.
const TRY_EVERY: Duration = if cfg!(test) { Duration::from_millis(300) } else { Duration::from_secs(60) };

/// What has gone between us and one key of somebody else.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct Contact {
    /// Whether the owner has named them, so that they hear of us before we know whether they are in the tribe.
    pub is_named: bool,
    /// When we say hello to them.
    pub hello_due: u64,
    /// The time on our last note to them.
    wrote_at: u64,
    /// The time on the last hello of theirs that we have heard.
    heard_at: u64,
}

impl Contact {
    /// Whether a relay has our last hello for them.
    pub fn has_hello(&self) -> bool {
        self.hello_due > now_unix_secs() + LOOK_EVERY_S
    }

    /// A note to them. Of two notes a relay keeps only the later one, so each gets a later time than the last.
    fn write(&mut self, to: PublicKey, note: Note) -> Letter {
        self.wrote_at = now_unix_secs().max(self.wrote_at + 1);
        Letter { to, at: self.wrote_at, note }
    }
}

/// What one gmind tells another.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Note {
    /// The proof of whoever sends it.
    proof: Proof,
    /// In a hello, the ids of all proofs that its sender has. An answer has none, and nobody answers to it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    knows: Option<BTreeSet<String>>,
    /// In an answer, proofs that the receiver lacks.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    others: Vec<Proof>,
}

/// A note that goes out.
struct Letter {
    to: PublicKey,
    at: u64,
    note: Note,
}

/// A note that came in.
pub(crate) struct Heard {
    from: PublicKey,
    at: u64,
    note: Note,
}

/// Takes in what other gminds tell, and returns the answers that they get, and whether somebody new is in. Fails when
/// the chain does not tell whether something is true, and then none of it counts as heard.
async fn hear(cfg: &CommsConfig, roster: &TribeRoster, heard: &[Heard]) -> Result<(Vec<Letter>, bool)> {
    let proofs = |Heard { note, .. }: &Heard| [note.proof.clone()].into_iter().chain(note.others.clone());
    let taken = take_in(cfg, heard.iter().flat_map(proofs).collect()).await?;
    Known::change(cfg, |known| {
        for Heard { from, note, .. } in heard {
            known.confirm(&note.proof, *from);
        }
        let own = known.own().map(|own| own.proof.clone());
        let theirs: BTreeSet<PublicKey> = known.keys_in(roster).into_iter().map(|(_, claimed)| claimed.key).collect();
        let proofs: Vec<Proof> = known.members_in(roster).into_iter().map(|member| member.proof.clone()).collect();
        let mut answers = Vec::new();
        for Heard { from, at, note } in heard.iter().filter(|heard| theirs.contains(&heard.from)) {
            let has_more = note.knows.iter().flatten().any(|id| !known.has(id));
            let contact = known.contacts.entry(*from).or_default();
            match &note.knows {
                Some(knows) if *at > contact.heard_at => {
                    contact.heard_at = *at;
                    // They know somebody whom we do not. It takes its time, because they may be wrong about it.
                    if has_more {
                        contact.hello_due = contact.hello_due.min(contact.wrote_at + LOOK_EVERY_S);
                    }
                    let lacks: Vec<&Proof> = proofs.iter().filter(|proof| !knows.contains(&proof.id())).collect();
                    if let Some(proof) = own.clone().filter(|_| !lacks.is_empty()) {
                        let others = lacks.into_iter().filter(|other| **other != proof).take(PER_NOTE);
                        let others = others.cloned().collect();
                        answers.push(contact.write(*from, Note { proof, knows: None, others }));
                    }
                }
                // There may be more where these came from.
                None if note.others.iter().any(|proof| taken.contains(&proof.id())) => contact.hello_due = 0,
                _ => {}
            }
        }
        (answers, !taken.is_empty())
    })
}

/// The hellos that are due: to the keys of all members, and to those whom the owner has named.
fn hellos(cfg: &CommsConfig, roster: &TribeRoster, us: &PublicKey) -> Result<Vec<Letter>> {
    Known::change(cfg, |known| {
        let members = known.members_in(roster);
        let own = members.iter().find(|member| Some(member.claim.character) == known.us);
        // Without a claim of ours that holds and names this key, nobody would believe it.
        let Some(own) = own.filter(|own| own.claim.names(us)) else { return Vec::new() };
        let knows = members.iter().map(|member| member.proof.id()).collect();
        let note = Note { proof: own.proof.clone(), knows: Some(knows), others: Vec::new() };
        let named = known.contacts.iter().filter(|(_, contact)| contact.is_named).map(|(key, _)| *key);
        let mut receivers: BTreeSet<PublicKey> = named.collect();
        receivers.extend(known.keys_in(roster).into_iter().map(|(_, claimed)| claimed.key).filter(|key| key != us));
        let now_s = now_unix_secs();
        let hello = |to| {
            let contact = known.contacts.entry(to).or_default();
            (contact.hello_due <= now_s).then(|| {
                contact.hello_due = now_s + LOOK_EVERY_S;
                contact.write(to, note.clone())
            })
        };
        receivers.into_iter().filter_map(hello).collect()
    })
}

/// Hands these letters over. Whoever got a hello gets the next one days later, and the others when it is tried again.
async fn deliver(cfg: &CommsConfig, keys: &Keys, letters: Vec<Letter>) -> Result<()> {
    if letters.is_empty() {
        return Ok(());
    }
    let receivers: Vec<PublicKey> = letters.iter().map(|letter| letter.to).collect();
    // A relay that wants to know who calls gets a key that says nothing.
    let way = way_to(cfg, &Keys::generate(), &receivers).await?;
    let events: Vec<Event> = letters.iter().map(|letter| letter.seal(keys)).collect::<Result<_>>()?;
    let mut sent = Vec::new();
    for some in Vec::from_iter(events.iter().zip(&way.theirs)).chunks(COPIES_AT_ONCE) {
        let some = some.iter().map(|(event, theirs)| way.relays.publish("the tribe", event, theirs.iter()));
        sent.extend(join_all(some).await);
    }
    way.relays.client.disconnect().await;
    Known::change(cfg, |known| {
        for (letter, sent) in letters.iter().zip(sent) {
            if letter.note.knows.is_some() && sent.is_ok_and(|sent| !sent.taken_by.is_empty()) {
                known.contacts.entry(letter.to).or_default().hello_due = now_unix_secs() + HELLO_EVERY_S;
            }
        }
    })
}

/// Asks the chain when it is time to, takes in what others tell, answers them, and says hello to whoever has not heard
/// of us. Tells whether somebody new is in, and what went wrong. What could not be checked stays in `heard`.
pub(crate) async fn keep_up(
    cfg: &CommsConfig,
    roster_path: &Path,
    keys: &Keys,
    heard: &mut Vec<Heard>,
) -> (bool, Result<()>) {
    if Known::load(cfg).us.is_none() {
        heard.clear();
        return (false, Ok(()));
    }
    let roster = match load_roster(roster_path) {
        Ok(roster) => roster,
        Err(why) => return (false, Err(why)),
    };
    let looked = look(cfg).await;
    let (mut letters, is_new, took) = match hear(cfg, &roster, heard).await {
        Ok((answers, is_new)) => {
            heard.clear();
            (answers, is_new, Ok(()))
        }
        Err(why) => (Vec::new(), false, Err(why)),
    };
    let told = async {
        letters.extend(hellos(cfg, &roster, &keys.public_key())?);
        deliver(cfg, keys, letters).await
    };
    (is_new, looked.and(took).and(told.await))
}

/// Does that once, with the notes that these relays have.
pub(crate) async fn sync(cfg: &CommsConfig, roster_path: &Path, keys: &Keys, relays: &Relays) -> Result<()> {
    if Known::load(cfg).us.is_none() {
        return Ok(());
    }
    let relays = relays.client.relays().await;
    let notes = ship::sealed_for(keys.public_key(), &TOPICS);
    let told = join_all(relays.values().map(|relay| stored(relay, notes.clone()))).await;
    let events = told.into_iter().flat_map(|(events, _)| events).map(|event| (event.id, event));
    let events: BTreeMap<_, Event> = events.collect();
    let mut heard = events.values().filter_map(|event| Heard::open(keys, event)).take(MOST_WAITING).collect();
    keep_up(cfg, roster_path, keys, &mut heard).await.1
}

/// Does that for as long as it is polled, with the notes that come in, and tells `new` when somebody new is in.
pub(crate) async fn keep(
    config: &Path,
    roster_path: &Path,
    keys: &Keys,
    mut notes: UnboundedReceiver<Event>,
    new: &Notify,
) {
    let (mut heard, mut told) = (Vec::new(), None);
    loop {
        let (is_new, went) = match CommsConfig::load(config) {
            Ok(cfg) => keep_up(&cfg, roster_path, keys, &mut heard).await,
            Err(why) => (false, Err(why)),
        };
        if is_new {
            new.notify_one();
        }
        let why = went.err().map(|why| format!("{why:#}"));
        if let Some(why) = why.as_ref().filter(|_| why != told) {
            eprintln!("gmind comms watch: {why}. It is tried again.");
        }
        told = why;
        let first = tokio::time::timeout(TRY_EVERY, notes.recv()).await.ok().flatten();
        let more = std::iter::from_fn(|| notes.try_recv().ok());
        heard.extend(first.into_iter().chain(more).filter_map(|note| Heard::open(keys, &note)));
        heard.truncate(MOST_WAITING);
    }
}

/// Whether this event is such a note.
pub(crate) fn is_note(event: &Event) -> bool {
    event.tags.identifier().is_some_and(|topic| TOPICS.contains(&&*topic))
}

impl Letter {
    /// Only the receiver can open it. Our key stands in it, because the receiver may not know us yet, and only that key
    /// can have sealed what follows.
    fn seal(&self, ours: &Keys) -> Result<Event> {
        let topic = if self.note.knows.is_some() { HELLO } else { ANSWER };
        let sealed = ship::sealed_text(ours, &self.to, &serde_json::to_string(&self.note)?)?;
        let author = ship::author(ours, &self.to)?;
        let whole = [ours.public_key().as_bytes(), sealed.as_bytes()].concat();
        let content = nip44::encrypt(author.secret_key(), &self.to, whole, nip44::Version::V2)?;
        ship::addressed(&author, &self.to, topic, content, self.at, KEPT_S)
    }
}

impl Heard {
    fn open(ours: &Keys, event: &Event) -> Option<Self> {
        let whole = nip44::decrypt_to_bytes(ours.secret_key(), &event.pubkey, &event.content).ok()?;
        let (from, sealed) = whole.split_at_checked(PublicKey::LEN)?;
        let from = PublicKey::from_slice(from).ok()?;
        let text = ship::unsealed(ours, &from, std::str::from_utf8(sealed).ok()?)?;
        let mut note: Note = serde_json::from_str(&text).ok()?;
        note.others.truncate(PER_NOTE);
        event.verify().is_ok().then(|| Self { from, at: event.created_at.as_secs(), note })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chain::tests::Asked;
    use crate::claim::tests::key;
    use crate::tests::{Member as Person, Refuses, relay};
    use crate::tribe::tests::{TRIBE, Tribe, agent, cfg, joins, knows, proof, takes_in};
    use crate::tribe::{join, joined, shut_out};
    use crate::{MessageDirection, read_inbox_records, sync_inbox};
    #[cfg(unix)]
    use crate::{WakeMode, WatchOptions, watch_inbox};
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    use gmind_mission::PeerKind;
    use nostr::prelude::Filter;
    use nostr_sdk::local_relay::LocalRelayBuilder;

    /// The notes that a relay has.
    async fn notes(relay: &str) -> BTreeSet<Event> {
        let relays = [nostr::prelude::RelayUrl::parse(relay).unwrap()];
        let relays = Relays::reach(&Keys::generate(), &relays).await.unwrap();
        let notes = Filter::new().kind(ship::REPORT).identifiers(TOPICS);
        let (events, end) = stored(relays.client.relays().await.values().next().unwrap(), notes).await;
        end.unwrap();
        events.into_iter().collect()
    }

    /// Has all of them look for messages at the same time, until nobody has written a note in two rounds. Returns in how
    /// many rounds before that somebody has.
    async fn all_told(relay: &str, people: &[&Person]) -> usize {
        let (mut before, mut rounds, mut quiet) = (notes(relay).await, 0, 0);
        while quiet < 2 {
            all_told_once(people).await;
            let now = notes(relay).await;
            quiet = if now == before { quiet + 1 } else { 0 };
            (before, rounds) = (now, rounds + 1);
            assert!(rounds < 20, "it does not come to an end");
        }
        rounds - 2
    }

    async fn all_told_once(people: &[&Person]) {
        for report in join_all(people.iter().map(|person| sync_inbox(&person.config, &person.roster))).await {
            assert_eq!(report.unwrap().tribe_not_told, None);
        }
    }

    #[tokio::test]
    async fn a_newcomer_who_knows_one_member_gets_to_know_everybody_and_then_all_are_quiet() {
        let (_relay, up) = relay(LocalRelayBuilder::default).await;
        let names = ["Alice", "Bob", "Carol", "Dave", "Erin"];
        let tribe = Tribe::of(&names, &[&up]).await;
        for person in &tribe.people {
            person.publishes(&[], &[]).await;
        }
        let everybody: Vec<&Person> = tribe.people.iter().collect();
        let [alice, .., erin] = &everybody[..] else { unreachable!() };
        joins(alice, 1, &[]).await;
        for (number, person) in (2..).zip(&everybody[1..4]) {
            joins(person, number, &[alice]).await;
        }
        all_told(&up, &everybody).await;
        assert!(knows(erin).is_empty(), "she has not joined");
        for person in &everybody[..4] {
            assert_eq!(knows(person).len(), 3, "{:?}", knows(person));
        }

        // Alice hears her hello, she the answer, then the others her hellos, and she theirs.
        assert_eq!(joins(erin, 5, &[alice]).await.others, 0);
        let rounds = all_told(&up, &everybody).await;
        assert!((2..=5).contains(&rounds), "{rounds}");
        for (person, name) in everybody.iter().zip(names) {
            let others = names.into_iter().filter(|other| *other != name).map(|other| format!("{other} (tribe)"));
            assert_eq!(knows(person), others.collect::<Vec<_>>());
        }

        // A message to the tribe goes to all of them, and an answer to one by the name of their character.
        erin.send(None, "hello, all").await.unwrap();
        for person in &everybody[..4] {
            assert_eq!((person.syncs().await, person.inbox().await), (1, vec!["hello, all".to_owned()]));
            let (records, _) = read_inbox_records(&cfg(person).inbox_path).unwrap();
            assert_eq!((records[0].alias.as_str(), records[0].by_chain), ("Erin (tribe)", true));
            assert!(records[0].missing.is_empty() && records[0].strangers.is_empty(), "{records:?}");
        }
        alice.send(Some("erin"), "welcome").await.unwrap();
        assert_eq!(erin.syncs().await, 1);
        let (records, _) = read_inbox_records(&cfg(erin).inbox_path).unwrap();
        let by_chain: Vec<(MessageDirection, bool)> =
            records.iter().map(|record| (record.direction, record.by_chain)).collect();
        assert_eq!(by_chain, [(MessageDirection::Out, false), (MessageDirection::In, true)]);
    }

    #[tokio::test]
    async fn a_newcomer_gets_a_big_tribe_in_parts() {
        let (_relay, up) = relay(LocalRelayBuilder::default).await;
        let tribe = Tribe::of(&["Alice", "Bob"], &[&up]).await;
        let [alice, bob] = &tribe.people[..] else { unreachable!() };
        for person in &tribe.people {
            person.publishes(&[], &[]).await;
        }
        joins(alice, 1, &[]).await;
        // Twelve others who are away.
        let others: Vec<Proof> = (100..112)
            .map(|number| {
                tribe.node.has(number, &format!("Pilot {number}"), TRIBE);
                proof(number, 100, vec![key(Keys::generate().public_key(), PeerKind::Human, "")])
            })
            .collect();
        assert_eq!(takes_in(alice, &others.iter().collect::<Vec<_>>()).await, 12);

        joins(bob, 2, &[alice]).await;
        let mut known = Vec::new();
        for _ in 0..3 {
            all_told_once(&[alice]).await;
            all_told_once(&[bob]).await;
            known.push(joined(&bob.config, &bob.roster).unwrap().unwrap().others);
        }
        assert_eq!(known, [9, 13, 13], "Alice and eight others, then the rest");
    }

    #[test]
    fn the_largest_note_is_one_that_every_relay_takes() {
        let [us, them] = std::array::from_fn(|_| Keys::generate());
        // Signs without any order, so that they cannot be packed: as many as the longest claim and a signature have.
        let signs = |count: usize| {
            let random = std::iter::repeat_with(|| STANDARD.encode(&Keys::generate().secret_key().as_secret_bytes()[..30]));
            random.take(count.div_ceil(40)).collect::<String>()
        };
        let label = "x".repeat(20);
        let keys = (0..8).map(|n| key(Keys::generate().public_key(), PeerKind::Human, &format!("{n}{}", &label[1..])));
        let longest = proof(u64::MAX, 100, keys.collect());
        let proof = || Proof { bytes: signs(longest.bytes.len()), signature: signs(1_400) };
        let note = Note { proof: proof(), knows: None, others: (0..PER_NOTE).map(|_| proof()).collect() };
        let event = Letter { to: them.public_key(), at: now_unix_secs(), note }.seal(&us).unwrap();
        let size = serde_json::to_string(&event).unwrap().len();
        assert!((30_000..64 * 1024).contains(&size), "{size}");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_watcher_lets_a_newcomer_in_and_gets_what_they_wrote_before() {
        let (_relay, up) = relay(LocalRelayBuilder::default).await;
        let tribe = Tribe::of(&["Alice"], &[&up]).await;
        let alice = &tribe.people[0];
        alice.publishes(&[], &[]).await;
        joins(alice, 1, &[]).await;
        // The node that Bob asks answers, and the one of the watcher does not at first.
        let another = Tribe::of(&["Nobody", "Bob"], &[&up]).await;
        let bob = &another.people[1];
        another.node.has(1, "Alice", TRIBE);
        tribe.node.has(2, "Bob", TRIBE);
        bob.publishes(&[], &[]).await;
        tribe.node.state.lock().unwrap().is_silent = true;

        let mut config = cfg(alice);
        config.wake.mode = WakeMode::Always;
        config.save(&alice.config).unwrap();
        let [hook, woken] = ["hook.sh", "woken"].map(|name| tribe.dir.path().join(name));
        let script = format!("echo \"$GMIND_COMMS_ALIAS|$GMIND_COMMS_BY_CHAIN\" >> \"{}\"\n", woken.display());
        std::fs::write(&hook, script).unwrap();
        // Send Bob's pre-join message strictly before watch_inbox starts so rec.created_at < started_s
        // deterministically exercises waking on a newcomer's pre-join message with wake_on_backfill=false.
        bob.send(Some(&alice.npub), "let me in").await.unwrap();
        tokio::time::sleep(Duration::from_millis(1_100)).await;
        let watcher = tokio::spawn(watch_inbox(WatchOptions {
            roster_path: alice.roster.clone(),
            config_path: alice.config.clone(),
            inbox_override: None,
            hook_cmd: Some(format!("sh \"{}\"", hook.display())),
            hook_timeout: Duration::from_secs(5),
            wake_on_backfill: false,
            max_duration: None,
        }));
        joins(bob, 2, &[alice]).await;
        while !tribe.node.was_refused() {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(alice.inbox().await.is_empty(), "nobody gets in without an answer");
        tribe.node.state.lock().unwrap().is_silent = false;
        alice.gets(1).await;
        assert_eq!((alice.inbox().await, knows(alice)), (vec!["let me in".to_owned()], vec!["Bob (tribe)".to_owned()]));

        // He has an answer, so he can write to the tribe.
        while knows(bob).is_empty() {
            bob.syncs().await;
        }
        bob.send(None, "hello, all").await.unwrap();
        alice.gets(2).await;
        let hooks = async {
            while std::fs::read_to_string(&woken).unwrap_or_default().lines().count() < 2 {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        };
        tokio::time::timeout(Duration::from_secs(20), hooks).await.expect("both wake the agent");
        assert_eq!(std::fs::read_to_string(&woken).unwrap(), "Bob (tribe)|1\nBob (tribe)|1\n");
        assert!(!watcher.is_finished());
        watcher.abort();
    }

    #[tokio::test]
    async fn a_note_is_for_its_receiver_alone_and_says_for_certain_who_wrote_it() {
        let [alice, bob, eve] = std::array::from_fn(|_| Keys::generate());
        let mine = proof(1, 50, vec![key(alice.public_key(), PeerKind::Agent, "")]);
        let knows = BTreeSet::from(["0123456789abcdef".to_owned()]);
        let note = Note { proof: mine, knows: Some(knows), others: Vec::new() };
        let to = |to: &Keys, knows| {
            Letter { to: to.public_key(), at: 1_800_000_000, note: Note { knows, ..note.clone() } }
        };
        let hello = to(&bob, note.knows.clone()).seal(&alice).unwrap();
        let heard = Heard::open(&bob, &hello).unwrap();
        assert_eq!((heard.from, heard.at, heard.note.knows), (alice.public_key(), 1_800_000_000, note.knows.clone()));
        assert!(is_note(&hello) && Heard::open(&eve, &hello).is_none() && Heard::open(&alice, &hello).is_none());
        // A relay does not learn who writes, but it keeps only the newest of each.
        assert_ne!(hello.pubkey, alice.public_key());
        let answer = to(&bob, None).seal(&alice).unwrap();
        assert_eq!((answer.pubkey, answer.tags.identifier().as_deref()), (hello.pubkey, Some(ANSWER)));

        // Eve puts what she got from Alice into a note to Bob, or writes one in the name of Alice.
        let hers = to(&eve, note.knows.clone()).seal(&alice).unwrap();
        let once = Keys::generate();
        let pass_on = |whole: Vec<u8>| {
            let content = nip44::encrypt(once.secret_key(), &bob.public_key(), whole, nip44::Version::V2).unwrap();
            ship::addressed(&once, &bob.public_key(), HELLO, content, 1_800_000_000, KEPT_S).unwrap()
        };
        let got = nip44::decrypt_to_bytes(eve.secret_key(), &hers.pubkey, &hers.content).unwrap();
        let text = serde_json::to_string(&note).unwrap();
        let sealed = ship::sealed_text(&eve, &bob.public_key(), &text).unwrap();
        let forged = [alice.public_key().as_bytes(), sealed.as_bytes()].concat();
        for whole in [got, forged, vec![0; 20], b"x".repeat(40)] {
            assert!(Heard::open(&bob, &pass_on(whole)).is_none());
        }
        let right = [eve.public_key().as_bytes(), sealed.as_bytes()].concat();
        assert_eq!(Heard::open(&bob, &pass_on(right)).unwrap().from, eve.public_key());
    }

    #[tokio::test]
    async fn whoever_is_not_in_the_tribe_gets_no_answer_and_hears_nothing_of_us() {
        let (_relay, up) = relay(LocalRelayBuilder::default).await;
        let tribe = Tribe::of(&["Alice", "Bob", "Eve"], &[&up]).await;
        let [alice, bob, eve] = &tribe.people[..] else { unreachable!() };
        for person in &tribe.people {
            person.publishes(&[], &[]).await;
        }
        tribe.node.has(3, "Eve", 98_000_002);
        joins(alice, 1, &[]).await;
        // She stands on the roster, which does not make her one of the tribe.
        alice.knows(&[("eve", eve)]);
        joins(eve, 3, &[alice]).await;
        let after_hers = notes(&up).await;
        assert_eq!(after_hers.len(), 1);
        all_told(&up, &[alice, eve]).await;
        assert_eq!(notes(&up).await, after_hers);

        // She passes on what Bob has signed, and a note of hers comes with his proof.
        let bobs = proof(2, 50, vec![agent(bob)]);
        let note = Note { proof: bobs, knows: Some(BTreeSet::new()), others: Vec::new() };
        let eves = Heard { from: eve.keys().public_key(), at: now_unix_secs(), note };
        let (is_new, went) = keep_up(&cfg(alice), &alice.roster, &alice.keys(), &mut vec![eves]).await;
        went.unwrap();
        assert!(is_new && knows(alice) == ["Bob (tribe)"], "it is his proof, whoever brings it");
        let to_bob = notes(&up).await;
        assert_eq!(to_bob.len(), 2, "one hello for him, and nothing for her");
        all_told(&up, &[alice, eve]).await;
        assert_eq!((notes(&up).await, knows(eve)), (to_bob, Vec::new()));
    }

    #[tokio::test]
    async fn what_the_chain_could_not_tell_is_looked_at_again() {
        let (_relay, up) = relay(LocalRelayBuilder::default).await;
        let tribe = Tribe::of(&["Alice", "Bob"], &[&up]).await;
        let [alice, bob] = &tribe.people[..] else { unreachable!() };
        for person in &tribe.people {
            person.publishes(&[], &[]).await;
        }
        joins(alice, 1, &[]).await;
        joins(bob, 2, &[alice]).await;
        let silent = |is_silent| tribe.node.state.lock().unwrap().is_silent = is_silent;
        silent(true);
        let report = sync_inbox(&alice.config, &alice.roster).await.unwrap();
        let why = report.tribe_not_told.unwrap();
        assert!(why.contains("asking the chain at http://127.0.0.1:") && why.contains("503"), "{why}");
        assert!(knows(alice).is_empty(), "nobody gets in without an answer");
        // The same for the notes that a watcher keeps.
        let hers = |heard: &[Heard]| heard.iter().map(|heard| heard.from).collect::<Vec<_>>();
        let his = Known::load(&cfg(bob)).own().unwrap().proof.clone();
        let note = Note { proof: his, knows: Some(BTreeSet::new()), others: Vec::new() };
        let mut heard = vec![Heard { from: bob.keys().public_key(), at: now_unix_secs(), note }];
        assert!(keep_up(&cfg(alice), &alice.roster, &alice.keys(), &mut heard).await.1.is_err());
        assert_eq!(hers(&heard), [bob.keys().public_key()]);
        silent(false);
        assert_eq!(all_told(&up, &[alice, bob]).await, 1);
        assert_eq!((knows(alice), knows(bob)), (vec!["Bob (tribe)".into()], vec!["Alice (tribe)".into()]));
        let (is_new, went) = keep_up(&cfg(alice), &alice.roster, &alice.keys(), &mut heard).await;
        assert!(went.is_ok() && !is_new && heard.is_empty());
    }

    #[tokio::test]
    async fn whoever_cannot_be_reached_is_named_and_gets_our_hello_once_they_can() {
        let (_relay, up) = relay(LocalRelayBuilder::default).await;
        let tribe = Tribe::of(&["Alice", "Bob"], &[&up]).await;
        let [alice, bob] = &tribe.people[..] else { unreachable!() };
        let bobs_key = bob.keys().public_key();
        let (_strict, strict) = relay(|| LocalRelayBuilder::default().write_policy(Refuses(bobs_key))).await;
        let mut ours = Some(proof(1, 100, vec![agent(alice)]));
        let mut tells_bob = async || {
            let went = join(&alice.config, &alice.roster, ours.take(), std::slice::from_ref(&bob.npub)).await;
            (went.map(drop).map_err(|why| why.to_string()), notes(&up).await.len())
        };
        let why = format!("you are in, but {} cannot be reached now: no relay has a relay list of theirs, or none on it \
            took the note", bob.npub);
        assert_eq!(tells_bob().await, (Err(why.clone()), 0), "he has published no list");
        bob.publishes(&[&strict], &[&up]).await;
        assert_eq!(tells_bob().await, (Err(why), 0), "the relay on his list takes nothing for him");
        bob.publishes(&[&up], &[&strict]).await;
        assert_eq!(tells_bob().await, (Ok(()), 1));
    }

    #[tokio::test]
    async fn whoever_hears_that_they_lack_somebody_asks_for_them_ten_minutes_after_their_last_note() {
        let (_relay, up) = relay(LocalRelayBuilder::default).await;
        let tribe = Tribe::of(&["Alice", "Bob", "Carol"], &[&up]).await;
        let [alice, bob, carol] = &tribe.people[..] else { unreachable!() };
        for person in &tribe.people {
            person.publishes(&[], &[]).await;
        }
        joins(alice, 1, &[]).await;
        joins(bob, 2, &[alice]).await;
        all_told(&up, &[alice, bob]).await;
        // Bob gets to know Carol, who is away, and it is time for his next hello.
        assert_eq!(takes_in(bob, &[&proof(3, 50, vec![agent(carol)])]).await, 1);
        let sooner = |person: &Person, by_s: u64| {
            let sooner = |contact: &mut Contact| contact.hello_due = contact.hello_due.saturating_sub(by_s);
            Known::change(&cfg(person), |known| known.contacts.values_mut().for_each(sooner)).unwrap();
        };
        sooner(bob, HELLO_EVERY_S + 60);
        all_told(&up, &[alice, bob]).await;
        assert_eq!(knows(alice), ["Bob (tribe)"]);
        sooner(alice, 11 * 60);
        all_told(&up, &[alice, bob]).await;
        assert_eq!(knows(alice), ["Bob (tribe)", "Carol (tribe)"]);
    }

    #[tokio::test]
    async fn a_claim_that_is_signed_again_gets_to_the_members_other_gminds_and_to_the_others() {
        let (_relay, up) = relay(LocalRelayBuilder::default).await;
        let tribe = Tribe::of(&["Alice", "Bob"], &[&up]).await;
        let [alice, bob] = &tribe.people[..] else { unreachable!() };
        let laptop = tribe.gmind("laptop", &[&up]).await;
        for person in [alice, bob, &laptop] {
            person.publishes(&[], &[]).await;
        }
        let of_laptop = || key(laptop.keys().public_key(), PeerKind::Agent, "laptop");
        let both = proof(1, 90, vec![agent(alice), of_laptop()]);
        for gmind in [alice, &laptop] {
            join(&gmind.config, &gmind.roster, Some(both.clone()), &[]).await.unwrap();
        }
        joins(bob, 2, &[alice]).await;
        let everybody = [alice, bob, &laptop];
        all_told(&up, &everybody).await;
        assert_eq!(knows(bob), ["Alice (tribe)", "Alice/laptop (tribe)"]);
        assert_eq!(knows(alice), ["Alice/laptop (tribe)", "Bob (tribe)"]);
        assert_eq!(knows(&laptop), ["Alice (tribe)", "Bob (tribe)"]);

        let newer = proof(1, 80, vec![agent(alice), of_laptop()]);
        join(&alice.config, &alice.roster, Some(newer.clone()), &[]).await.unwrap();
        all_told(&up, &everybody).await;
        for gmind in everybody {
            assert!(Known::load(&cfg(gmind)).has(&newer.id()) && !Known::load(&cfg(gmind)).has(&both.id()));
        }
        let without = proof(1, 70, vec![agent(alice)]);
        join(&alice.config, &alice.roster, Some(without), &[]).await.unwrap();
        all_told(&up, &everybody).await;
        assert_eq!(knows(bob), ["Alice (tribe)"]);
        let told = joined(&laptop.config, &laptop.roster).unwrap().unwrap().sign_again;
        assert!(told.is_none() && knows(&laptop).len() == 2, "nobody has told it, so it goes on with what it has");
    }

    #[tokio::test]
    async fn somebody_whom_only_the_other_side_lets_in_does_not_keep_two_gminds_talking() {
        let (_relay, up) = relay(LocalRelayBuilder::default).await;
        let tribe = Tribe::of(&["Alice", "Bob", "Carol", "Dave"], &[&up]).await;
        let [alice, bob, carol, dave] = &tribe.people[..] else { unreachable!() };
        for person in &tribe.people {
            person.publishes(&[], &[]).await;
        }
        joins(alice, 1, &[]).await;
        for (number, person) in [(2, bob), (3, carol), (4, dave)] {
            joins(person, number, &[alice]).await;
        }
        all_told(&up, &[alice, bob, carol, dave]).await;
        assert_eq!(knows(alice).len() + knows(bob).len(), 6);
        shut_out(&alice.config, &alice.roster, "carol").unwrap().unwrap();
        shut_out(&bob.config, &bob.roster, "dave").unwrap().unwrap();
        // It is time for everybody's next hello.
        for person in [alice, bob, carol, dave] {
            let is_due = |known: &mut Known| known.contacts.values_mut().for_each(|contact| contact.hello_due = 0);
            Known::change(&cfg(person), is_due).unwrap();
        }
        tribe.node.was_asked();
        assert!(all_told(&up, &[alice, bob, carol, dave]).await <= 2);
        assert_eq!(knows(alice), ["Bob (tribe)", "Dave (tribe)"]);
        assert_eq!(knows(bob), ["Alice (tribe)", "Carol (tribe)"]);
        assert!(!tribe.node.was_asked().contains(&Asked::Logins), "there is nothing new to look at");
    }
}

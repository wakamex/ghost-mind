//! Who is in our tribe by the chain: members whose wallet has signed which comms keys are theirs. They are in without
//! anybody editing a roster, and out once the chain has them in another tribe. Being in gives messages, and missions
//! that wait until we accept them. Showing a ship to somebody and letting them fly it go by the roster alone.

use crate::chain::{Chain, Character};
use crate::claim::{Claim, ClaimedKey, Proof};
use crate::config::{CommsConfig, now_unix_secs};
use crate::envelope::{change_json, read_json};
use crate::hello::{self, Contact};
use crate::{load_nostr_keys, load_roster, parse_nostr_pubkey, pubkey_to_npub};
use anyhow::{Context, Result, bail, ensure};
use gmind_mission::{PeerEntry, PeerKind, ShutOut, TribeRoster, save_roster_to};
use nostr::prelude::PublicKey;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// The tribes of players have numbers from here on. Whoever is in none of them is in one of the game's own, which have
/// lower numbers.
const FIRST_OF_PLAYERS: u64 = 98_000_000;
/// How old may get what we know from the chain.
pub(crate) const LOOK_EVERY_S: u64 = 600;
/// How long a message waits for the chain, before it goes to those who were in the tribe at the last look.
const SEND_WAITS: Duration = Duration::from_secs(3);
/// How long before our claim ends we are told to sign another one.
const TELL_BEFORE_S: u64 = 7 * 86_400;
/// Stands behind the name of whoever we know only by the chain, so that nobody takes it for a name on the roster.
const BY_CHAIN: &str = " (tribe)";

/// What we know of our tribe. It lies in `members.json` beside the inbox.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct Known {
    /// The number of our own character, whose tribe is ours. Only [`join`] sets it, and never what somebody tells us.
    pub us: Option<u64>,
    /// In the order in which we got to know them. Nobody is taken off, because the chain may have them back.
    members: Vec<Member>,
    /// When the chain has last told of all of them.
    looked_at: u64,
    /// Whether the chain still knew the login that has signed our claim when we last asked.
    is_void: bool,
    pub contacts: BTreeMap<PublicKey, Contact>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct Member {
    pub proof: Proof,
    pub claim: Claim,
    signed_by: String,
    /// What the chain said about them last.
    character: Character,
    /// The keys that have told us of this claim themselves.
    confirmed: BTreeSet<PublicKey>,
}

/// Whom we know: those on our roster, and those whom the chain has in our tribe.
#[derive(Debug, Clone, Default)]
pub(crate) struct People {
    pub roster: TribeRoster,
    by_chain: BTreeSet<String>,
}

/// We, as the chain has us.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Joined {
    pub name: String,
    pub character: u64,
    pub tribe: u64,
    /// The key of this gmind.
    pub npub: String,
    /// The day (UTC) on which our claim ends.
    pub until: String,
    /// The comms keys that it names.
    keys: Vec<ClaimedKey>,
    /// How many others of the tribe we know.
    pub others: usize,
    /// Why we have to sign another claim, if so.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sign_again: Option<String>,
}

impl Joined {
    /// Whether this other claim is for the same character and names the same keys as ours.
    pub fn claims_just(&self, other: &Claim) -> bool {
        self.character == other.character
            && self.keys.len() == other.keys.len()
            && other.keys.iter().all(|key| self.keys.contains(key))
    }
}

impl Known {
    fn path(cfg: &CommsConfig) -> PathBuf {
        cfg.inbox_path.with_file_name("members.json")
    }

    pub fn load(cfg: &CommsConfig) -> Self {
        read_json(&Self::path(cfg))
    }

    pub fn change<T>(cfg: &CommsConfig, change: impl FnOnce(&mut Self) -> T) -> Result<T> {
        change_json(&Self::path(cfg), change)
    }

    pub fn own(&self) -> Option<&Member> {
        self.members.iter().find(|member| Some(member.claim.character) == self.us)
    }

    /// Our tribe, if it is one of players.
    fn tribe(&self) -> Option<u64> {
        self.own().map(|own| own.character.tribe).filter(|tribe| *tribe >= FIRST_OF_PLAYERS)
    }

    /// Those who are in now: the chain has them in our tribe and with the wallet that signed their claim, the claim
    /// holds, and the roster does not keep them out. It does so by their character, or by a revoked key that they claim.
    pub fn members_in(&self, roster: &TribeRoster) -> Vec<&Member> {
        let (tribe, now_s) = (self.tribe(), now_unix_secs());
        let revoked = keys_of(roster.peers.iter().filter(|peer| peer.revoked));
        let is_kept_out = |Claim { character, keys, .. }: &Claim| {
            roster.shut_out.iter().any(|out| out.character == *character)
                || keys.iter().any(|claimed| revoked.contains(&claimed.key))
        };
        let is_in = |member: &&Member| {
            Some(member.character.tribe) == tribe
                && member.character.wallet == member.signed_by
                && member.claim.holds_at(now_s)
                && !is_kept_out(&member.claim)
        };
        self.members.iter().filter(is_in).collect()
    }

    /// Whether `key` belongs to any character that the owner has explicitly shut out in `roster.toml`.
    pub(crate) fn is_shut_out(&self, roster: &TribeRoster, key: &PublicKey) -> bool {
        self.members.iter().any(|member| {
            member.claim.names(key) && roster.shut_out.iter().any(|out| out.character == member.claim.character)
        })
    }

    /// Their keys. One that two of them claim belongs to whoever has told us of their claim with it, or else to the one
    /// whom we have known longer.
    pub fn keys_in(&self, roster: &TribeRoster) -> Vec<(&Member, &ClaimedKey)> {
        let members = self.members_in(roster).into_iter();
        let all = members.flat_map(|member| member.claim.keys.iter().map(move |key| (member, key)));
        let (confirmed, others): (Vec<_>, Vec<_>) = all.partition(|(member, key)| member.confirmed.contains(&key.key));
        let mut taken = BTreeSet::new();
        confirmed.into_iter().chain(others).filter(|(_, key)| taken.insert(key.key)).collect()
    }

    /// Whether we have ever taken in the proof with this id.
    pub fn has(&self, id: &str) -> bool {
        self.members.iter().any(|member| member.proof.id() == id)
    }

    /// Whether this proof could tell us something.
    fn is_news(&self, proof: &Proof) -> bool {
        proof.claim().is_ok_and(|claim| {
            let known = self.members.iter().find(|member| member.claim.character == claim.character);
            claim.holds_at(now_unix_secs()) && known.is_none_or(|known| known.claim.created < claim.created)
        })
    }

    /// Takes in whoever is in our tribe, in the place of what they have claimed before. An older claim than that changes
    /// nothing.
    fn take(&mut self, new: Member) -> bool {
        if Some(new.character.tribe) != self.tribe() && Some(new.claim.character) != self.us {
            return false;
        }
        match self.members.iter_mut().find(|known| known.claim.character == new.claim.character) {
            Some(known) if known.claim.created >= new.claim.created => return false,
            Some(known) => *known = new,
            None => self.members.push(new),
        }
        true
    }

    /// Notes that this proof came from this key itself.
    pub fn confirm(&mut self, proof: &Proof, key: PublicKey) {
        let member = self.members.iter_mut().find(|member| member.proof == *proof);
        if let Some(member) = member.filter(|member| member.claim.names(&key)) {
            member.confirmed.insert(key);
        }
    }
}

impl Member {
    /// One whose wallet has signed the claim.
    fn new(proof: Proof, claim: Claim, character: Character) -> Self {
        Self { proof, claim, signed_by: character.wallet.clone(), character, confirmed: BTreeSet::new() }
    }

    /// What we call one of their keys. Several characters may have the same name.
    fn name_of(&self, label: Option<&str>, members: &[&Member]) -> String {
        let name = &self.character.name;
        let namesakes = members.iter().filter(|other| other.character.name.eq_ignore_ascii_case(name)).count();
        let number = if namesakes > 1 { format!(" #{}", self.claim.character) } else { String::new() };
        let label = label.map(|label| format!("/{label}")).unwrap_or_default();
        format!("{name}{number}{label}{BY_CHAIN}")
    }
}

impl People {
    /// Whether we know whoever has this npub only by the chain.
    pub fn knows_by_chain(&self, npub: &str) -> bool {
        self.by_chain.contains(npub)
    }
}

fn keys_of<'a>(peers: impl Iterator<Item = &'a PeerEntry>) -> BTreeSet<PublicKey> {
    peers.filter_map(|peer| parse_nostr_pubkey(&peer.npub).ok()).collect()
}

/// Whom we know now. What the roster says of a key comes first.
pub(crate) fn people(cfg: &CommsConfig, roster_path: &Path) -> Result<People> {
    let roster = load_roster(roster_path)?;
    let (known, by_hand) = (Known::load(cfg), keys_of(roster.active_peers()));
    let (members, keys) = (known.members_in(&roster), known.keys_in(&roster));
    let mut people = People { by_chain: BTreeSet::new(), roster: roster.clone() };
    for (member, claimed) in keys.into_iter().filter(|(_, claimed)| !by_hand.contains(&claimed.key)) {
        let (alias, npub) = (member.name_of(claimed.label.as_deref(), &members), pubkey_to_npub(&claimed.key)?);
        people.by_chain.insert(npub.clone());
        let outside_room = claimed.is_ship();
        people.roster.peers.push(PeerEntry { alias, npub, kind: claimed.kind, revoked: false, outside_room });
    }
    Ok(people)
}

/// Somebody whom we know by the chain, called by their name there.
pub(crate) fn called_by_chain<'a>(roster: &'a TribeRoster, name: &str) -> Option<&'a PeerEntry> {
    roster.find_active_peer_by_alias(&format!("{}{BY_CHAIN}", name.trim()))
}

/// Keeps a member of our tribe out by hand, whatever they sign: the one of this name, or whoever has this key. Returns
/// their name, or `None` when the chain has nobody like that in our tribe.
pub fn shut_out(config: &Path, roster_path: &Path, name: &str) -> Result<Option<String>> {
    let (known, mut roster) = (Known::load(&CommsConfig::load(config)?), load_roster(roster_path)?);
    let (members, name) = (known.members_in(&roster), name.trim());
    let is_called = |member: &&&Member| {
        let labels = member.claim.keys.iter().map(|key| key.label.as_deref()).chain([None]);
        let mut names = labels.map(|label| member.name_of(label, &members));
        let plain = name.trim_end_matches(BY_CHAIN);
        names.any(|known| known.trim_end_matches(BY_CHAIN).eq_ignore_ascii_case(plain))
            || parse_nostr_pubkey(name).is_ok_and(|key| member.claim.names(&key))
    };
    let called: Vec<&&Member> = members.iter().filter(is_called).collect();
    let out = match called[..] {
        [] => return Ok(None),
        [member] => ShutOut { character: member.claim.character, name: member.character.name.clone() },
        _ => bail!("several members of the tribe claim {name}, so name one of them"),
    };
    let name = out.name.clone();
    roster.shut_out.push(out);
    save_roster_to(roster_path, &roster)?;
    Ok(Some(name))
}

/// A claim to sign for this character, which holds from now on. Without `keys` it names those that we have claimed
/// before, and always the key of this gmind, as an agent's when they do not say otherwise.
pub fn new_claim(config: &Path, character: u64, mut keys: Vec<ClaimedKey>) -> Result<Claim> {
    let cfg = CommsConfig::load(config)?;
    let us = load_nostr_keys(&cfg.key_path)?.public_key();
    if keys.is_empty() {
        let known = Known::load(&cfg);
        let before = known.own().filter(|own| own.claim.character == character);
        keys = before.map(|own| own.claim.keys.clone()).unwrap_or_default();
    }
    if keys.iter().all(|claimed| claimed.key != us) {
        keys.insert(0, ClaimedKey { key: us, kind: PeerKind::Agent, label: None });
    }
    Claim::new(character, now_unix_secs(), keys)
}

/// Goes by the chain from now on, with the claim that the owner of this gmind has signed: whoever is in the tribe of its
/// character is in, and hears of us. The first ones to hear are those whom `tell` names, by their name on the roster or
/// their npub. Without `proof` it only tells them.
pub async fn join(config: &Path, roster_path: &Path, proof: Option<Proof>, tell: &[String]) -> Result<Joined> {
    let cfg = CommsConfig::load(config)?;
    let (keys, roster) = (load_nostr_keys(&cfg.key_path)?, load_roster(roster_path)?);
    let us = keys.public_key();
    let told: Vec<PublicKey> = tell
        .iter()
        .map(|name| match roster.find_active_peer_by_alias(name) {
            Some(peer) => parse_nostr_pubkey(&peer.npub),
            None => parse_nostr_pubkey(name).with_context(|| format!("nobody on the roster is called \"{name}\"")),
        })
        .collect::<Result<_>>()?;
    if let Some(proof) = proof {
        let own = check_own(&cfg, proof, &us).await?;
        Known::change(&cfg, |known| {
            known.us = Some(own.claim.character);
            known.is_void = false;
            // Somebody else in the tribe may have told us of it already.
            let is_known = known.own().is_some_and(|known| known.proof == own.proof);
            let proof = own.proof.clone();
            ensure!(known.take(own) || is_known, "you have signed a newer claim than this one, which stays in force");
            known.confirm(&proof, us);
            known.contacts.values_mut().for_each(|contact| contact.hello_due = 0);
            Ok(())
        })??;
    }
    Known::change(&cfg, |known| {
        for key in told.iter().filter(|key| **key != us) {
            let contact = known.contacts.entry(*key).or_default();
            (contact.is_named, contact.hello_due) = (true, 0);
        }
    })?;
    let (_, went) = hello::keep_up(&cfg, roster_path, &keys, &mut Vec::new()).await;
    let joined = joined(config, roster_path)?.context("this gmind has not joined the tribe yet")?;
    went.context("you are in, but nobody has heard of it yet")?;
    let known = Known::load(&cfg);
    let is_unheard = |key: &PublicKey| known.contacts.get(key).is_some_and(|contact| !contact.has_hello());
    let unheard = told.iter().zip(tell).filter(|(key, _)| is_unheard(key)).map(|(_, name)| name.as_str());
    let unheard: Vec<&str> = unheard.collect();
    ensure!(
        unheard.is_empty(),
        "you are in, but {} cannot be reached now: no relay has a relay list of theirs, or none on it took the note",
        unheard.join(", ")
    );
    Ok(joined)
}

/// Our claim with what the chain says of its character, if we may go by it.
async fn check_own(cfg: &CommsConfig, proof: Proof, us: &PublicKey) -> Result<Member> {
    let claim = proof.claim().context("this is no claim that gmind has written")?;
    ensure!(claim.names(us), "the claim does not name {}, which is the key of this gmind", pubkey_to_npub(us)?);
    ensure!(claim.holds_at(now_unix_secs()), "the claim does not hold now, and ends on {}", claim.until());
    let chain = Chain::at(cfg.chain_node.as_deref());
    let wallets = proof.signed_by(&chain.logins().await?)?;
    let character = chain.characters(&[claim.character]).await?.remove(&claim.character);
    let character = character.with_context(|| format!("the chain knows no character {}", claim.character))?;
    ensure!(wallets.contains(&character.wallet), "another wallet than that of {} has signed it", character.name);
    ensure!(character.tribe >= FIRST_OF_PLAYERS, "{} is in no tribe of players", character.name);
    Ok(Member::new(proof, claim, character))
}

/// Keeps a signed claim beside the inbox, so that nobody has to sign again when something fails after that, and for the
/// owner's gminds on other machines.
pub fn keep_proof(config: &Path, proof: &Proof) -> Result<PathBuf> {
    let path = CommsConfig::load(config)?.inbox_path.with_file_name("signed-claim.json");
    let body = serde_json::to_string_pretty(proof)?;
    gmind_mission::ghost_world::atomic_write_file(&path, body.as_bytes())
        .with_context(|| format!("writing {}", path.display()))?;
    Ok(path)
}

/// Goes by the chain no longer: only those on the roster are in then. The others know us until our claim ends.
pub fn leave(config: &Path) -> Result<()> {
    let had_joined = Known::change(&CommsConfig::load(config)?, |known| std::mem::take(known).us.is_some())?;
    ensure!(had_joined, "this gmind does not go by the chain");
    Ok(())
}

/// We, if we go by the chain.
pub fn joined(config: &Path, roster_path: &Path) -> Result<Option<Joined>> {
    let cfg = CommsConfig::load(config)?;
    let (known, roster) = (Known::load(&cfg), load_roster(roster_path)?);
    let Some(own) = known.own() else { return Ok(None) };
    let (claim, until, us) = (&own.claim, own.claim.until(), load_nostr_keys(&cfg.key_path)?.public_key());
    let sign_again = if !claim.names(&us) {
        Some("your newest claim does not name the key of this gmind".to_owned())
    } else if now_unix_secs() + TELL_BEFORE_S >= claim.expires {
        Some(format!("your claim ends on {until}"))
    } else {
        known.is_void.then(|| "the chain no longer knows the login that has signed your claim".to_owned())
    };
    let others = known.members_in(&roster).into_iter().filter(|member| member.proof != own.proof).count();
    let (name, tribe, keys) = (own.character.name.clone(), own.character.tribe, claim.keys.clone());
    let (character, npub) = (claim.character, pubkey_to_npub(&us)?);
    Ok(Some(Joined { name, character, tribe, npub, until, keys, others, sign_again }))
}

/// Takes in those of these proofs that are right and tell us something. Returns the ids of those that it took. Fails
/// when the chain does not tell whether they are right.
pub(crate) async fn take_in(cfg: &CommsConfig, proofs: BTreeSet<Proof>) -> Result<BTreeSet<String>> {
    let known = Known::load(cfg);
    let news = proofs.into_iter().filter(|proof| known.is_news(proof)).collect::<Vec<_>>();
    if news.is_empty() {
        return Ok(BTreeSet::new());
    }
    let chain = Chain::at(cfg.chain_node.as_deref());
    let logins = chain.logins().await?;
    let signed = news.into_iter().filter_map(|proof| Some((proof.claim().ok()?, proof.signed_by(&logins).ok()?, proof)));
    let signed: Vec<_> = signed.collect();
    // Two of them may be for the same character, and only the chain tells which of them is right.
    let numbers: BTreeSet<u64> = signed.iter().map(|(claim, ..)| claim.character).collect();
    let characters = chain.characters(&Vec::from_iter(numbers)).await?;
    Known::change(cfg, |known| {
        let mut taken = BTreeSet::new();
        for (claim, wallets, proof) in signed {
            let (id, character) = (proof.id(), characters.get(&claim.character));
            let signer = character.filter(|character| wallets.contains(&character.wallet));
            if signer.is_some_and(|signer| known.take(Member::new(proof, claim, signer.clone()))) {
                taken.insert(id);
            }
        }
        // Whoever is new has to check our claim, too, and needs the login that has signed it.
        known.is_void = known.own().is_some_and(|own| own.proof.signed_by(&logins).is_err());
        taken
    })
}

/// Asks the chain about all members when it is time to. Without an answer everybody stays what they were.
pub(crate) async fn look(cfg: &CommsConfig) -> Result<()> {
    let known = Known::load(cfg);
    if known.us.is_none() || now_unix_secs().abs_diff(known.looked_at) < LOOK_EVERY_S {
        return Ok(());
    }
    let numbers: Vec<u64> = known.members.iter().map(|member| member.claim.character).collect();
    let mut told = Chain::at(cfg.chain_node.as_deref()).characters(&numbers).await?;
    Known::change(cfg, |known| {
        for member in &mut known.members {
            if let Some(character) = told.remove(&member.claim.character) {
                member.character = character;
            }
        }
        known.looked_at = now_unix_secs();
    })
}

/// The same before a message goes out, which waits only a little for it.
pub(crate) async fn look_before_sending(cfg: &CommsConfig) {
    let _ = tokio::time::timeout(SEND_WAITS, look(cfg)).await;
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::chain::tests::{Asked, Node};
    use crate::claim::tests::{key, signed, wallet};
    use crate::room::our_room;
    use crate::tests::{Member as Person, relay};
    use crate::{resolve_recipients, share_ship};
    use nostr::prelude::Keys;
    use nostr_sdk::local_relay::LocalRelayBuilder;

    pub(crate) const TRIBE: u64 = 98_000_001;

    /// Some players of one tribe, whose characters have the numbers from 1 on, and who each have a gmind.
    pub(crate) struct Tribe {
        pub node: Node,
        pub people: Vec<Person>,
        pub dir: tempfile::TempDir,
    }

    impl Tribe {
        pub async fn of(names: &[&str], relays: &[&str]) -> Self {
            let mut tribe = Self { node: Node::new().await, people: Vec::new(), dir: tempfile::tempdir().unwrap() };
            for (number, name) in (1..).zip(names) {
                let person = tribe.gmind(name, relays).await;
                tribe.node.has(number, name, TRIBE);
                tribe.people.push(person);
            }
            tribe
        }

        /// One more gmind that asks the same node.
        pub async fn gmind(&self, name: &str, relays: &[&str]) -> Person {
            let person = Person::new(self.dir.path(), name, relays).await;
            let mut cfg = cfg(&person);
            cfg.chain_node = Some(self.node.url.clone());
            cfg.save(&person.config).unwrap();
            person
        }
    }

    pub(crate) fn cfg(person: &Person) -> CommsConfig {
        CommsConfig::load(&person.config).unwrap()
    }

    /// What this character signed so many seconds ago for these keys.
    pub(crate) fn proof(character: u64, ago_s: u64, keys: Vec<ClaimedKey>) -> Proof {
        signed(&Claim::new(character, now_unix_secs() - ago_s, keys).unwrap().to_string())
    }

    pub(crate) fn agent(person: &Person) -> ClaimedKey {
        key(person.keys().public_key(), PeerKind::Agent, "")
    }

    /// Has this character sign for their gmind, and join with it.
    pub(crate) async fn joins(person: &Person, character: u64, tell: &[&Person]) -> Joined {
        let tell: Vec<String> = tell.iter().map(|other| other.npub.clone()).collect();
        let proof = proof(character, 100, vec![agent(person)]);
        join(&person.config, &person.roster, Some(proof), &tell).await.unwrap()
    }

    /// Whom they know by the chain, by name, in the order of the alphabet.
    pub(crate) fn knows(person: &Person) -> Vec<String> {
        let people = people(&cfg(person), &person.roster).unwrap();
        let by_chain = people.roster.active_peers().filter(|peer| people.knows_by_chain(&peer.npub));
        let ours = person.keys().public_key().to_hex();
        let others = by_chain.filter(|peer| parse_nostr_pubkey(&peer.npub).unwrap().to_hex() != ours);
        let mut names: Vec<String> = others.map(|peer| peer.alias.clone()).collect();
        names.sort();
        names
    }

    /// Makes it time to ask the chain again, and does.
    async fn looks_again(person: &Person) -> Result<()> {
        Known::change(&cfg(person), |known| known.looked_at = 0)?;
        look(&cfg(person)).await
    }

    pub(crate) async fn takes_in(person: &Person, proofs: &[&Proof]) -> usize {
        take_in(&cfg(person), proofs.iter().map(|proof| (*proof).clone()).collect()).await.unwrap().len()
    }

    #[tokio::test]
    async fn whoever_has_signed_and_is_in_our_tribe_is_known_by_name_without_a_roster() {
        let tribe = Tribe::of(&["Alice", "Bob"], &["ws://127.0.0.1:9"]).await;
        let [alice, bob] = &tribe.people[..] else { unreachable!() };
        let phone = Keys::generate().public_key();
        let bobs = proof(2, 50, vec![agent(bob), key(phone, PeerKind::Human, "phone")]);
        assert_eq!((knows(alice), joined(&alice.config, &alice.roster).unwrap()), (Vec::new(), None));
        look(&cfg(alice)).await.unwrap();
        assert_eq!(tribe.node.was_asked(), [], "nobody has asked it to go by the chain");

        let ours = joins(alice, 1, &[]).await;
        assert_eq!((ours.name.as_str(), ours.character, ours.tribe, ours.others), ("Alice", 1, TRIBE, 0));
        assert_eq!((ours.until.len(), ours.sign_again), (10, None));
        assert_eq!(takes_in(alice, &[&bobs]).await, 1);
        assert_eq!(knows(alice), ["Bob (tribe)", "Bob/phone (tribe)"]);
        assert_eq!(joined(&alice.config, &alice.roster).unwrap().unwrap().others, 1);
        assert!(!alice.roster.exists(), "the roster is for what the owner writes");

        let known = people(&cfg(alice), &alice.roster).unwrap();
        assert_eq!(known.roster.find_active_peer_by_alias("bob/phone (tribe)").unwrap().kind, PeerKind::Human);
        let us = alice.keys().public_key();
        for name in ["bob", "Bob (tribe)", &bob.npub] {
            let to = resolve_recipients(&known.roster, &us, Some(name), false).unwrap();
            assert_eq!(to, [("Bob (tribe)".to_owned(), bob.keys().public_key())]);
        }
        let everybody = resolve_recipients(&known.roster, &us, None, true).unwrap();
        assert_eq!(everybody.len(), 2, "not we ourselves");

        // Being in the tribe alone does not share the ship until the owner explicitly calls share_ship;
        // once shared (with empty roster.toml), chain-joined peers resolve by name, "(tribe)" label, or npub,
        // and leaving the tribe drops them from ship_viewers automatically.
        assert!(crate::ship_viewers(&alice.config, &alice.roster).unwrap().is_empty());
        for name in ["bob", "Bob (tribe)", &bob.npub] {
            share_ship(&alice.config, &alice.roster, name, 1, None).unwrap();
            let viewers = crate::ship_viewers(&alice.config, &alice.roster).unwrap();
            assert_eq!(viewers.len(), 1, "{name}: {viewers:?}");
            assert_eq!(viewers[0].key, bob.keys().public_key(), "{name}");
            crate::unshare_ship(&alice.config, &alice.roster, name).unwrap();
            assert!(crate::ship_viewers(&alice.config, &alice.roster).unwrap().is_empty(), "{name}");
        }
        share_ship(&alice.config, &alice.roster, "bob", 1, None).unwrap();
        assert_eq!(crate::ship_viewers(&alice.config, &alice.roster).unwrap().len(), 1);
        leave(&alice.config).unwrap();
        assert!(crate::ship_viewers(&alice.config, &alice.roster).unwrap().is_empty());
        assert_eq!((knows(alice), joined(&alice.config, &alice.roster).unwrap()), (Vec::new(), None));
        assert!(leave(&alice.config).is_err());
    }

    #[tokio::test]
    async fn nobody_is_in_who_has_not_signed_or_is_in_another_tribe() {
        let tribe = Tribe::of(&["Alice", "Bob"], &["ws://127.0.0.1:9"]).await;
        let [alice, bob] = &tribe.people[..] else { unreachable!() };
        joins(alice, 1, &[]).await;
        let right = proof(2, 50, vec![agent(bob)]);
        let (half_a_year, soon) = (180 * 86_400, now_unix_secs() + 900);
        let wrong = [
            ("a claim that has ended", proof(2, half_a_year, vec![agent(bob)])),
            ("a claim from the future", signed(&Claim::new(2, soon, vec![agent(bob)]).unwrap().to_string())),
            ("a character that the chain does not know", proof(3, 50, vec![agent(bob)])),
            ("the signature of another text", Proof { signature: signed("x").signature, ..right.clone() }),
            ("another text", signed("These comms keys are mine")),
            ("no signature", Proof { signature: String::new(), ..right.clone() }),
        ];
        for (what, proof) in &wrong {
            assert_eq!((takes_in(alice, &[proof]).await, knows(alice).len()), (0, 0), "{what}");
        }
        for (what, wallet, tribe_id) in [
            ("another wallet", "0x2", TRIBE),
            ("another tribe", &wallet(), 98_000_002),
            ("a tribe of the game", &wallet(), 1_000_167),
        ] {
            let told = Character { name: "Bob".into(), wallet: wallet.into(), tribe: tribe_id };
            tribe.node.state.lock().unwrap().characters.insert(2, told);
            assert_eq!((takes_in(alice, &[&right]).await, knows(alice).len()), (0, 0), "{what}");
        }
        tribe.node.state.lock().unwrap().has_new_logins = true;
        tribe.node.has(2, "Bob", TRIBE);
        assert_eq!(takes_in(alice, &[&right]).await, 0, "the chain does not know the login");
        tribe.node.state.lock().unwrap().has_new_logins = false;
        // A wrong one beside the right one does not hide it.
        let beside: Vec<&Proof> = wrong.iter().map(|(_, proof)| proof).chain([&right]).collect();
        assert_eq!((takes_in(alice, &beside).await, knows(alice)), (1, vec!["Bob (tribe)".to_owned()]));
    }

    #[tokio::test]
    async fn whoever_leaves_the_tribe_is_out_and_a_silent_node_changes_nothing() {
        let tribe = Tribe::of(&["Alice", "Bob", "Carol"], &["ws://127.0.0.1:9"]).await;
        let [alice, bob, carol] = &tribe.people[..] else { unreachable!() };
        joins(alice, 1, &[]).await;
        let proofs = [proof(2, 50, vec![agent(bob)]), proof(3, 50, vec![agent(carol)])];
        assert_eq!(takes_in(alice, &proofs.each_ref()).await, 2);
        looks_again(alice).await.unwrap();
        tribe.node.was_asked();

        let bob_is_in = |tribe_id: u64| tribe.node.has(2, "Bob", tribe_id);
        bob_is_in(98_000_002);
        look(&cfg(alice)).await.unwrap();
        assert_eq!(tribe.node.was_asked(), [], "it was asked not long ago");
        looks_again(alice).await.unwrap();
        assert_eq!(tribe.node.was_asked(), [Asked::Characters(vec![1, 2, 3])]);
        assert_eq!(knows(alice), ["Carol (tribe)"]);

        tribe.node.state.lock().unwrap().is_silent = true;
        bob_is_in(TRIBE);
        assert!(looks_again(alice).await.is_err());
        assert_eq!(knows(alice), ["Carol (tribe)"], "nobody gets in and nobody is thrown out");
        tribe.node.state.lock().unwrap().is_silent = false;
        tribe.node.state.lock().unwrap().characters.remove(&3);
        looks_again(alice).await.unwrap();
        assert_eq!(knows(alice), ["Bob (tribe)", "Carol (tribe)"], "he is back, and it does not say that she is out");

        // The character is somebody else's now, who has not signed anything.
        tribe.node.state.lock().unwrap().characters.get_mut(&2).unwrap().wallet = "0x2".into();
        looks_again(alice).await.unwrap();
        assert_eq!(knows(alice), ["Carol (tribe)"]);
        // It is we who leave, and come back.
        for (tribe_id, others) in [(98_000_002, 0), (TRIBE, 1)] {
            tribe.node.has(1, "Alice", tribe_id);
            looks_again(alice).await.unwrap();
            assert_eq!(knows(alice).len(), others);
        }
        Known::change(&cfg(alice), |known| known.members[2].claim.expires = now_unix_secs()).unwrap();
        assert!(knows(alice).is_empty(), "her claim has ended");
    }

    #[tokio::test]
    async fn a_message_to_the_tribe_goes_by_what_the_chain_says_now_or_has_said_last() {
        let tribe = Tribe::of(&["Alice", "Bob"], &["ws://127.0.0.1:9"]).await;
        let [alice, bob] = &tribe.people[..] else { unreachable!() };
        joins(alice, 1, &[]).await;
        assert_eq!(takes_in(alice, &[&proof(2, 50, vec![agent(bob)])]).await, 1);
        tribe.node.has(2, "Bob", 98_000_002);
        let (to_bob, to_nobody) = ("no relay can be reached", "there is nobody to write to");
        for (minutes, is_silent, goes) in [(9, false, to_bob), (11, true, to_bob), (11, false, to_nobody)] {
            tribe.node.state.lock().unwrap().is_silent = is_silent;
            Known::change(&cfg(alice), |known| known.looked_at = now_unix_secs() - 60 * minutes).unwrap();
            let why = alice.send(None, "hello, all").await.unwrap_err().to_string();
            assert!(why.contains(goes), "{minutes} minutes, {is_silent}: {why}");
        }
    }

    #[tokio::test]
    async fn what_the_roster_says_by_hand_is_stronger_than_the_chain() {
        let tribe = Tribe::of(&["Alice", "Bob", "Carol"], &["ws://127.0.0.1:9"]).await;
        let [alice, bob, carol] = &tribe.people[..] else { unreachable!() };
        joins(alice, 1, &[]).await;
        let [phone, laptop] = std::array::from_fn(|_| Keys::generate().public_key());
        let bobs = proof(2, 50, vec![agent(bob), key(phone, PeerKind::Human, "phone")]);
        assert_eq!(takes_in(alice, &[&bobs, &proof(3, 50, vec![agent(carol)])]).await, 2);

        alice.knows(&[("robert", bob)]);
        assert_eq!(knows(alice), ["Bob/phone (tribe)", "Carol (tribe)"]);
        let mut roster = load_roster(&alice.roster).unwrap();
        roster.revoke_peer("robert");
        save_roster_to(&alice.roster, &roster).unwrap();
        assert_eq!(knows(alice), ["Carol (tribe)"], "whoever claims a revoked key is out");
        let without_it = proof(2, 40, vec![key(phone, PeerKind::Human, "phone")]);
        assert_eq!((takes_in(alice, &[&without_it]).await, knows(alice).len()), (1, 2), "until they claim it no longer");

        let shut_out = |name: &str| shut_out(&alice.config, &alice.roster, name).unwrap();
        assert_eq!(shut_out("robert"), None);
        assert_eq!(shut_out("bob/PHONE"), Some("Bob".into()));
        assert_eq!(knows(alice), ["Carol (tribe)"]);
        let newest = proof(2, 30, vec![key(laptop, PeerKind::Agent, "")]);
        assert_eq!((takes_in(alice, &[&newest]).await, knows(alice).len()), (1, 1), "whatever they sign");
        assert_eq!((shut_out("bob"), shut_out(&carol.npub)), (None, Some("Carol".into())));
        let kept = std::fs::read_to_string(&alice.roster).unwrap();
        assert!(kept.contains("[[shut_out]]\ncharacter = 2\nname = \"Bob\"\n"), "{kept}");
        assert!(knows(alice).is_empty());
    }

    #[tokio::test]
    async fn a_ship_that_a_member_claims_is_known_without_being_in_the_room() {
        let tribe = Tribe::of(&["Alice", "Bob"], &["ws://127.0.0.1:9"]).await;
        let [alice, bob] = &tribe.people[..] else { unreachable!() };
        let barge = tribe.gmind("barge", &["ws://127.0.0.1:9"]).await;
        joins(alice, 1, &[]).await;
        let us = alice.keys().public_key();
        let gets = |to: Option<&str>| -> Vec<PublicKey> {
            let roster = people(&cfg(alice), &alice.roster).unwrap().roster;
            let to = resolve_recipients(&roster, &us, to, to.is_none()).unwrap();
            to.into_iter().map(|(_, key)| key).collect()
        };
        let code = || our_room(&alice.config, &alice.roster).unwrap().code;
        assert_eq!(takes_in(alice, &[&proof(2, 50, vec![agent(bob)])]).await, 1);
        let before = code();
        let ship = key(barge.keys().public_key(), PeerKind::Agent, "ship");
        let with_ship = proof(2, 40, vec![agent(bob), ship]);
        assert_eq!(takes_in(alice, &[&with_ship]).await, 1);
        assert_eq!((code(), gets(None)), (before.clone(), vec![bob.keys().public_key()]));
        assert_eq!(gets(Some("bob/ship")), [barge.keys().public_key()]);
        // Without a relay nobody hears of it, but it has joined.
        join(&barge.config, &barge.roster, Some(with_ship), &[]).await.unwrap_err();
        let why = barge.send(None, "hello, all").await.unwrap_err().to_string();
        assert!(why.contains("is not in the room of the tribe"), "{why}");
        // Nobody gets a key that stands on our roster out of the room by calling it a ship.
        alice.knows(&[("phone", &barge)]);
        assert!(code() != before && gets(None).len() == 2);
    }

    #[tokio::test]
    async fn a_key_that_two_members_claim_belongs_to_the_one_who_has_told_of_it_with_that_key() {
        let tribe = Tribe::of(&["Alice", "Bob", "Mallory"], &["ws://127.0.0.1:9"]).await;
        let [alice, bob, mallory] = &tribe.people[..] else { unreachable!() };
        joins(alice, 1, &[]).await;
        let phone = Keys::generate().public_key();
        let phone = |label: &str| key(phone, PeerKind::Human, label);
        let mallorys = proof(3, 50, vec![agent(mallory), phone("mine")]);
        let bobs = proof(2, 40, vec![agent(bob), phone("phone")]);
        assert_eq!(takes_in(alice, &[&mallorys]).await + takes_in(alice, &[&bobs]).await, 2);
        assert_eq!(knows(alice), ["Bob (tribe)", "Mallory (tribe)", "Mallory/mine (tribe)"]);
        // Whoever passes on a claim that does not name their key says nothing by that.
        Known::change(&cfg(alice), |known| known.confirm(&mallorys, agent(bob).key)).unwrap();
        assert!(Known::load(&cfg(alice)).members[1].confirmed.is_empty());
        Known::change(&cfg(alice), |known| known.confirm(&bobs, phone("").key)).unwrap();
        assert_eq!(knows(alice), ["Bob (tribe)", "Bob/phone (tribe)", "Mallory (tribe)"]);
        // Shutting her out leaves him in.
        shut_out(&alice.config, &alice.roster, "Mallory").unwrap();
        assert_eq!(knows(alice), ["Bob (tribe)", "Bob/phone (tribe)"]);
    }

    #[tokio::test]
    async fn a_newer_claim_takes_the_place_of_the_older_and_namesakes_get_their_numbers() {
        // On some systems the folders "Bob" and "BOB" are the same one, so the third gets its name only on the chain.
        let tribe = Tribe::of(&["Alice", "Bob", "Other"], &["ws://127.0.0.1:9"]).await;
        tribe.node.has(3, "BOB", TRIBE);
        let [alice, bob, other] = &tribe.people[..] else { unreachable!() };
        joins(alice, 1, &[]).await;
        let stolen = key(Keys::generate().public_key(), PeerKind::Agent, "stolen");
        let older = proof(2, 50, vec![agent(bob), stolen]);
        let newer = proof(2, 40, vec![agent(bob)]);
        assert_eq!((takes_in(alice, &[&older]).await, knows(alice).len()), (1, 2));
        assert_eq!((takes_in(alice, &[&newer]).await, knows(alice)), (1, vec!["Bob (tribe)".to_owned()]));
        tribe.node.was_asked();
        assert_eq!((takes_in(alice, &[&older, &newer]).await, knows(alice).len()), (0, 1));
        assert_eq!(tribe.node.was_asked(), [], "it is nothing new");
        assert_eq!(takes_in(alice, &[&proof(3, 50, vec![agent(other)])]).await, 1);
        assert_eq!(knows(alice), ["BOB #3 (tribe)", "Bob #2 (tribe)"]);
        assert_eq!(shut_out(&alice.config, &alice.roster, "bob").unwrap(), None);
        assert_eq!(shut_out(&alice.config, &alice.roster, "bob #3").unwrap(), Some("BOB".into()));
        assert_eq!(knows(alice), ["Bob (tribe)"]);
    }

    #[tokio::test]
    async fn we_join_only_with_a_claim_of_our_own_that_holds_and_stay_in_with_the_newest() {
        let tribe = Tribe::of(&["Alice", "Bob"], &["ws://127.0.0.1:9"]).await;
        let [alice, bob] = &tribe.people[..] else { unreachable!() };
        let tries = async |proof: Option<Proof>, tell: &[String]| {
            let went = join(&alice.config, &alice.roster, proof, tell).await;
            went.map_err(|err| format!("{err:#}"))
        };
        let ours = |ago_s| Some(proof(1, ago_s, vec![agent(alice)]));
        assert!(tries(None, &[]).await.unwrap_err().contains("has not joined the tribe yet"));
        tribe.node.has(3, "Carol", 1_000_167);
        let dave = Character { name: "Dave".into(), wallet: "0x2".into(), tribe: TRIBE };
        tribe.node.state.lock().unwrap().characters.insert(5, dave);
        for (proof, why) in [
            (Some(signed("mine")), "no claim that gmind has written"),
            (Some(proof(1, 50, vec![agent(bob)])), "does not name npub1"),
            (ours(180 * 86_400), "does not hold now"),
            (Some(proof(4, 50, vec![agent(alice)])), "knows no character 4"),
            (Some(proof(3, 50, vec![agent(alice)])), "Carol is in no tribe of players"),
            (Some(proof(5, 50, vec![agent(alice)])), "another wallet than that of Dave has signed it"),
        ] {
            let err = tries(proof, &[]).await.unwrap_err();
            assert!(err.contains(why), "{err}, not {why}");
        }
        assert_eq!(joined(&alice.config, &alice.roster).unwrap(), None);
        let nobody = ["nobody".to_owned()];
        assert!(tries(ours(50), &nobody).await.unwrap_err().contains("nobody on the roster is called \"nobody\""));

        tries(ours(50), &[]).await.unwrap();
        tries(ours(50), &[]).await.unwrap();
        assert!(tries(ours(60), &[]).await.unwrap_err().contains("a newer claim than this one"));
        // None of the relays can be reached.
        let err = tries(None, std::slice::from_ref(&bob.npub)).await.unwrap_err();
        assert!(err.contains("you are in, but nobody has heard of it yet: no relay can be reached"), "{err}");
    }

    #[tokio::test]
    async fn we_are_told_when_we_have_to_sign_again() {
        let tribe = Tribe::of(&["Alice", "Bob"], &["ws://127.0.0.1:9"]).await;
        let [alice, bob] = &tribe.people[..] else { unreachable!() };
        let why = || joined(&alice.config, &alice.roster).unwrap().unwrap().sign_again.unwrap_or_default();
        let days = 86_400;
        let ours = |ago_s| Some(proof(1, ago_s, vec![agent(alice)]));
        for (ago_s, told) in [(173 * days + 60, "your claim ends on "), (172 * days, ""), (100, "")] {
            join(&alice.config, &alice.roster, ours(ago_s), &[]).await.unwrap();
            assert!(why().starts_with(told) && why().is_empty() == told.is_empty(), "{ago_s}: {}", why());
        }
        // Somebody new cannot check our claim any more, and that shows when we check theirs.
        tribe.node.state.lock().unwrap().has_new_logins = true;
        assert_eq!(takes_in(alice, &[&proof(2, 50, vec![agent(bob)])]).await, 0);
        assert_eq!(why(), "the chain no longer knows the login that has signed your claim");
        tribe.node.state.lock().unwrap().has_new_logins = false;
        join(&alice.config, &alice.roster, ours(50), &[]).await.unwrap();
        assert_eq!(why(), "");
        let elsewhere = proof(1, 40, vec![key(Keys::generate().public_key(), PeerKind::Agent, "")]);
        assert_eq!(takes_in(alice, &[&elsewhere]).await, 1);
        assert_eq!(why(), "your newest claim does not name the key of this gmind");
    }

    #[tokio::test]
    async fn a_new_claim_names_our_own_key_and_those_of_the_last_one() {
        let (_relay, up) = relay(LocalRelayBuilder::default).await;
        let tribe = Tribe::of(&["Alice"], &[&up]).await;
        let alice = &tribe.people[0];
        let claim = |character, keys: &[ClaimedKey]| new_claim(&alice.config, character, keys.to_vec()).unwrap().keys;
        let phone = key(Keys::generate().public_key(), PeerKind::Human, "phone");
        assert_eq!(claim(1, &[]), [agent(alice)]);
        assert_eq!(claim(1, std::slice::from_ref(&phone)), [agent(alice), phone.clone()]);
        let human = ClaimedKey { kind: PeerKind::Human, ..agent(alice) };
        assert_eq!(claim(1, std::slice::from_ref(&human)), [human]);
        let proof = proof(1, 50, vec![agent(alice), phone.clone()]);
        join(&alice.config, &alice.roster, Some(proof), &[]).await.unwrap();
        assert_eq!(claim(1, &[]), [agent(alice), phone]);
        assert_eq!(claim(2, &[]), [agent(alice)], "it is another character");
    }
}

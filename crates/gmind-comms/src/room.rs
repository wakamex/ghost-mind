//! The room of `gmind comms send --tribe`: everybody whom we know, and we. A phone app opens a room of its own for each
//! set of people that a message names, so what goes to others than ours stands somewhere else there, with its answers.
//! That is why the key of a gmind that only flies a ship can be known without being in it.

use crate::config::CommsConfig;
use crate::envelope::{InboxRecord, read_inbox_records};
use crate::{is_outside_room, load_nostr_keys, parse_nostr_pubkey, tribe};
use anyhow::Result;
use gmind_mission::{PeerKind, TribeRoster};
use nostr::prelude::{PublicKey, ToBech32};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Our room as it is now.
#[derive(Debug, Clone, Serialize)]
pub struct Room {
    /// Whoever has the same people in their room has the same code.
    pub code: String,
    /// We are the first, unless we are outside.
    pub members: Vec<Member>,
    /// Whom we know, but not in the room.
    pub outside: Vec<Member>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Member {
    pub alias: String,
    pub npub: String,
    /// `None` for ourselves.
    pub kind: Option<PeerKind>,
    /// When they wrote their last message to several people that we know of, in Unix time.
    pub wrote_at: Option<u64>,
    /// Who of the room did not get it, by name.
    pub missing: Vec<String>,
    /// Who got it that is not in the room, by npub.
    pub strangers: Vec<String>,
}

/// Our room, and what we know of who has written to it.
pub fn our_room(config: &Path, roster: &Path) -> Result<Room> {
    let cfg = CommsConfig::load(config)?;
    let roster = tribe::people(&cfg, roster)?.roster;
    let us = load_nostr_keys(&cfg.key_path)?.public_key();
    let (people, outside) = everybody(&roster, cfg.name.as_deref().unwrap_or("self"), &us);
    let (messages, _) = read_inbox_records(&cfg.inbox_path)?;
    let mut last: BTreeMap<&str, &InboxRecord> = BTreeMap::new();
    for message in messages.iter().filter(|message| is_to_several(message) || is_to_all(message, &people)) {
        let known = last.entry(&message.npub).or_insert(message);
        if message.created_at >= known.created_at {
            *known = message;
        }
    }
    let member = |(alias, npub, kind): &Person| {
        let message = last.get(npub.as_str());
        let (missing, strangers) = message.map(|message| apart(message, &people)).unwrap_or_default();
        let wrote_at = message.map(|message| message.created_at);
        Member { alias: alias.clone(), npub: npub.clone(), kind: *kind, wrote_at, missing, strangers }
    };
    let code = code_of(people.iter().map(|(_, npub, _)| npub.as_str()));
    Ok(Room { code, members: people.iter().map(member).collect(), outside: outside.iter().map(member).collect() })
}

/// Notes in a message to several who of our room did not get it, and who else did.
pub(crate) fn compare(message: &mut InboxRecord, roster: &TribeRoster, our_alias: &str, us: &PublicKey) {
    if is_to_several(message) {
        (message.missing, message.strangers) = apart(message, &everybody(roster, our_alias, us).0);
    }
}

/// The name of somebody whom we know, their npub, and what they are, which we do not say of ourselves.
type Person = (String, String, Option<PeerKind>);

/// Who is in the room, and whom we know outside it. We come first.
fn everybody(roster: &TribeRoster, our_alias: &str, us: &PublicKey) -> (Vec<Person>, Vec<Person>) {
    let (mut room, mut outside): (Vec<Person>, Vec<Person>) = (Vec::new(), Vec::new());
    let we = (our_alias, Some(*us), None, is_outside_room(roster, us));
    // The roster may have a key in another form.
    let others = roster.active_peers().map(|peer| {
        (peer.alias.as_str(), parse_nostr_pubkey(&peer.npub).ok(), Some(peer.kind), peer.outside_room)
    });
    for (alias, key, kind, is_outside) in [we].into_iter().chain(others) {
        let Some(npub) = key.and_then(|key| key.to_bech32().ok()) else { continue };
        if room.iter().chain(&outside).all(|(_, known, _)| *known != npub) {
            let side = if is_outside { &mut outside } else { &mut room };
            side.push((alias.to_owned(), npub, kind));
        }
    }
    (room, outside)
}

/// The npubs of those whom a message names, and of its sender, whom older versions do not name.
fn named(message: &InboxRecord) -> BTreeSet<&str> {
    message.participants.iter().chain([&message.npub]).map(String::as_str).collect()
}

fn is_to_several(message: &InboxRecord) -> bool {
    named(message).len() > 2
}

fn is_to_all(message: &InboxRecord, people: &[Person]) -> bool {
    named(message) == people.iter().map(|(_, npub, _)| npub.as_str()).collect()
}

/// Who of these people did not get the message, by name, and who else did, by npub.
fn apart(message: &InboxRecord, people: &[Person]) -> (Vec<String>, Vec<String>) {
    let mut others = named(message);
    let missing = people.iter().filter(|(_, npub, _)| !others.remove(npub.as_str())).map(|(alias, ..)| alias.clone());
    let missing = missing.collect();
    (missing, others.into_iter().map(str::to_owned).collect())
}

/// Five signs that cannot be taken for one another. Of 33 million other sets of people one has the same.
fn code_of<'a>(npubs: impl Iterator<Item = &'a str>) -> String {
    const SIGNS: &[u8; 32] = b"0123456789ABCDEFGHJKMNPQRSTVWXYZ";
    let sorted: Vec<&str> = npubs.collect::<BTreeSet<_>>().into_iter().collect();
    let hash = Sha256::digest(sorted.join("\n"));
    hash[..5].iter().map(|byte| char::from(SIGNS[usize::from(byte % 32)])).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::load_roster;
    use crate::config::now_unix_secs;
    use crate::tests::Member as Person;
    use crate::{build_private_message_rumor, record, resolve_recipients};
    use nostr::prelude::Timestamp;

    /// Whoever has the same people in the room has the same code, by whatever names and in whatever order.
    #[tokio::test]
    async fn the_code_of_a_room_goes_by_its_people() {
        let dir = tempfile::tempdir().unwrap();
        let mut people = Vec::new();
        for name in ["alice", "bob", "carol", "dave"] {
            people.push(Person::new(dir.path(), name, &["ws://127.0.0.1:1"]).await);
        }
        let [alice, bob, carol, dave] = &people[..] else { unreachable!() };
        let code = |person: &Person| our_room(&person.config, &person.roster).unwrap().code;
        let alone = code(alice);
        alice.knows(&[("bob", bob), ("carol", carol)]);
        bob.knows(&[("carol", carol), ("the boss", alice)]);
        carol.knows(&[("bob", bob), ("alice", alice), ("dave", dave)]);
        assert_eq!(code(alice), code(bob));
        assert!(code(alice).len() == 5 && code(alice) != alone && code(alice) != code(carol));
        // Nobody counts twice, and somebody who is revoked does not count.
        let mut roster = load_roster(&carol.roster).unwrap();
        roster.revoke_peer("dave");
        roster.peers.push(gmind_mission::PeerEntry {
            alias: "myself".into(),
            npub: carol.keys().public_key().to_hex(),
            kind: PeerKind::Agent,
            revoked: false,
            outside_room: false,
        });
        gmind_mission::save_roster_to(&carol.roster, &roster).unwrap();
        assert_eq!(code(alice), code(carol));
        assert_eq!(our_room(&carol.config, &carol.roster).unwrap().members.len(), 3);
        assert_eq!(code_of(["b", "a"].into_iter()), "YRQQH");
    }

    #[tokio::test]
    async fn a_key_outside_the_room_is_known_and_changes_nothing_there() {
        let dir = tempfile::tempdir().unwrap();
        let mut people = Vec::new();
        for name in ["alice", "bob", "barge"] {
            people.push(Person::new(dir.path(), name, &["ws://127.0.0.1:1"]).await);
        }
        let [alice, bob, barge] = &people[..] else { unreachable!() };
        let room = |person: &Person| {
            let room = our_room(&person.config, &person.roster).unwrap();
            let names = |members: &[Member]| members.iter().map(|member| &*member.alias).collect::<Vec<_>>().join(" ");
            (room.code, names(&room.members), names(&room.outside))
        };
        // Whom a message goes to, by name.
        let gets = |person: &Person, to: Option<&str>| {
            let (roster, us) = (load_roster(&person.roster).unwrap(), person.keys().public_key());
            let to = resolve_recipients(&roster, &us, to, to.is_none())?;
            anyhow::Ok(to.into_iter().map(|(alias, _)| alias).collect::<Vec<_>>().join(" "))
        };
        alice.knows(&[("bob", bob)]);
        let (code, ..) = room(alice);
        for person in [alice, barge] {
            person.knows(&[("barge", barge), ("bob", bob), ("alice", alice)]);
            assert_ne!(room(person).0, code);
            let mut roster = load_roster(&person.roster).unwrap();
            roster.peers[0].outside_room = true;
            gmind_mission::save_roster_to(&person.roster, &roster).unwrap();
        }
        assert_eq!(room(alice), (code.clone(), "alice bob".into(), "barge".into()));
        assert_eq!((gets(alice, None).unwrap(), gets(alice, Some("barge")).unwrap()), ("bob".into(), "barge".into()));
        // The gmind that has the key knows that it is not in the room itself.
        assert_eq!(room(barge), (code, "bob alice".into(), "barge".into()));
        assert_eq!(gets(barge, Some("bob")).unwrap(), "bob");
        assert!(gets(barge, None).unwrap_err().to_string().contains("is not in the room of the tribe"));
    }

    /// A message to several that went to others than those in our room says who is missing, and who else got it.
    #[tokio::test]
    async fn a_message_tells_who_of_the_room_did_not_get_it() {
        let dir = tempfile::tempdir().unwrap();
        let mut people = Vec::new();
        for name in ["alice", "bob", "carol", "dave"] {
            people.push(Person::new(dir.path(), name, &["ws://127.0.0.1:1"]).await);
        }
        let [alice, bob, carol, dave] = &people[..] else { unreachable!() };
        alice.knows(&[("bob", bob), ("carol", carol)]);
        let cfg = CommsConfig::load(&alice.config).unwrap();
        let people = tribe::people(&cfg, &alice.roster).unwrap();
        let us = alice.keys().public_key();
        let gets = |from: &Person, to: &[&Person], ago_s: u64| {
            let to: Vec<PublicKey> = to.iter().map(|member| member.keys().public_key()).collect();
            let mut rumor = build_private_message_rumor(from.keys().public_key(), &to, "hello", None, None).unwrap();
            rumor.created_at = Timestamp::from(now_unix_secs() - ago_s);
            rumor.id = None;
            rumor.ensure_id();
            let mut new = record(&cfg, &cfg.inbox_path, &people, &us, vec![rumor], vec![]).unwrap();
            let message = new.remove(0);
            (message.missing, message.strangers)
        };
        let nobody = || (Vec::<String>::new(), Vec::<String>::new());
        assert_eq!(gets(bob, &[alice, carol], 500), nobody());
        assert_eq!(gets(bob, &[alice], 100), nobody(), "a private message");
        assert_eq!(gets(carol, &[alice, dave], 300), (vec!["bob".into()], vec![dave.npub.clone()]));
        assert_eq!(gets(alice, &[bob, carol, dave], 200), (vec![], vec![dave.npub.clone()]));

        let told = || {
            let room = our_room(&alice.config, &alice.roster).unwrap();
            let now = now_unix_secs();
            let told = |member: Member| {
                let ago = member.wrote_at.map(|at| (now - at) / 100);
                (member.alias, member.kind, ago, member.missing.join(" "), member.strangers.len())
            };
            room.members.into_iter().map(told).collect::<Vec<_>>()
        };
        let agent = Some(PeerKind::Agent);
        let is = |name: &str, kind, ago, missing: &str, strangers| {
            (name.to_owned(), kind, ago, missing.to_owned(), strangers)
        };
        assert_eq!(told(), [
            is("alice", None, Some(2), "", 1),
            is("bob", agent, Some(5), "", 0),
            is("carol", agent, Some(3), "bob", 1),
        ]);
        // An older message that comes later changes nothing, and once Dave is in the room, others are missing.
        gets(carol, &[alice, bob], 900);
        alice.knows(&[("bob", bob), ("carol", carol), ("dave", dave)]);
        assert_eq!(told(), [
            is("alice", None, Some(2), "", 0),
            is("bob", agent, Some(5), "dave", 0),
            is("carol", agent, Some(3), "bob", 0),
            is("dave", agent, None, "", 0),
        ]);
        // Between two people every message goes to all.
        alice.knows(&[("bob", bob)]);
        assert_eq!(told()[1], is("bob", agent, Some(1), "", 0));
    }
}

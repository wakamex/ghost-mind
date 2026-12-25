//! Missions that people whom we know have sent, until we accept or decline them. One that arrives changes nothing on
//! the ship, and one that is accepted becomes a mission file like any other.

use crate::config::{CommsConfig, DEFAULT_MAX_SEEN_RUMORS, now_unix_secs};
use crate::envelope::{InboxRecord, MessageDirection, SeenRumors, read_inbox_records};
use crate::{find_active_peer_for_pubkey, parse_nostr_pubkey, tribe};
use anyhow::{Context, Result, ensure};
use gmind_mission::{
    LintOptions, Mission, PeerKind, TribeRoster, lint_mission, parse_mission_doc_str, sanitize_pack_name,
};
use serde::Serialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// How long a mission waits for an answer after it was written.
const WAITS_S: u64 = 24 * 3_600;
/// So many missions of one sender count, the latest, whether they are answered or not. More would fill the queue.
const PER_SENDER: usize = 5;

/// A mission that waits for an answer.
#[derive(Debug, Clone, Serialize)]
pub struct Offer {
    /// The id of its message, a SHA-256 of who wrote it, when, to whom, and every byte of its text.
    pub id: String,
    pub from: String,
    pub npub: String,
    pub sender_kind: PeerKind,
    pub written_at: u64,
    pub lapses_at: u64,
    pub untrusted_text: String,
    #[serde(skip)]
    pub mission: Mission,
}

impl Offer {
    /// The mission in a message that somebody we know wrote and that holds nothing else. A text that does not
    /// declare what its steps may do is none, because nothing would fly it.
    fn of(message: InboxRecord, roster: &TribeRoster) -> Option<Self> {
        let peer = find_active_peer_for_pubkey(roster, &parse_nostr_pubkey(&message.npub).ok()?)?;
        let mission = parse_mission_doc_str(&message.untrusted_body).ok().filter(|mission| mission.allow.is_some())?;
        // A sender can date a message as they like.
        let written_at = message.created_at.min(message.received_at);
        Some(Self {
            id: message.rumor_id,
            from: peer.alias.clone(),
            npub: message.npub,
            sender_kind: peer.kind,
            written_at,
            lapses_at: written_at + WAITS_S,
            untrusted_text: message.untrusted_body,
            mission,
        })
    }
}

/// Those of these messages that are missions and still wait for an answer, the oldest first.
fn waiting(messages: Vec<InboxRecord>, roster: &TribeRoster, answered: &SeenRumors, now_s: u64) -> Vec<Offer> {
    let mut of_sender: HashMap<String, usize> = HashMap::new();
    let mut offers = Vec::new();
    for message in messages.into_iter().rev().filter(|message| message.direction == MessageDirection::In) {
        let Some(offer) = Offer::of(message, roster).filter(|offer| offer.lapses_at > now_s) else { continue };
        let count = of_sender.entry(offer.npub.clone()).or_default();
        *count += 1;
        if *count <= PER_SENDER && !answered.contains(&offer.id) {
            offers.push(offer);
        }
    }
    offers.reverse();
    offers
}

/// The file of the ids of those that were accepted or declined, beside the inbox.
fn answers_path(cfg: &CommsConfig) -> PathBuf {
    cfg.inbox_path.with_extension("answered.json")
}

fn waiting_in(cfg: &CommsConfig, roster_path: &Path, answered: &SeenRumors) -> Result<Vec<Offer>> {
    let (messages, _) = read_inbox_records(&cfg.inbox_path)?;
    Ok(waiting(messages, &tribe::people(cfg, roster_path)?.roster, answered, now_unix_secs()))
}

/// The missions in our inbox that wait for an answer, the oldest first.
pub fn waiting_offers(config_path: &Path, roster_path: &Path) -> Result<Vec<Offer>> {
    let cfg = CommsConfig::load(config_path)?;
    let answered = SeenRumors::load(&answers_path(&cfg), DEFAULT_MAX_SEEN_RUMORS)?;
    waiting_in(&cfg, roster_path, &answered)
}

/// Accepts the mission with this id: saves exactly its text as a mission file in the pack `received` under
/// `missions_dir` and returns where. Nothing flies it yet. One in which the strict lint finds an error is refused.
pub fn accept_offer(config_path: &Path, roster_path: &Path, id: &str, missions_dir: &Path) -> Result<PathBuf> {
    answer(config_path, roster_path, id, |offer| {
        lint_mission(&offer.mission, LintOptions { strict: true }).refuse_errors().context("not accepted")?;
        let kind = if offer.untrusted_text.trim_start().starts_with('{') { "json" } else { "gmind" };
        let start_of_id: String = offer.id.chars().take(16).collect();
        let name = format!("{}-{start_of_id}.{kind}", sanitize_pack_name(&offer.from)?);
        let path = missions_dir.join("received").join(name);
        ensure!(!path.exists(), "{} is there already", path.display());
        // Its name goes to a whole file only: one that is cut off could still be a mission.
        let part = path.with_extension("part");
        std::fs::create_dir_all(missions_dir.join("received"))
            .and_then(|()| std::fs::write(&part, &offer.untrusted_text))
            .and_then(|()| std::fs::rename(&part, &path))
            .with_context(|| format!("saving {}", path.display()))?;
        Ok(path)
    })
}

/// Turns the mission with this id down.
pub fn decline_offer(config_path: &Path, roster_path: &Path, id: &str) -> Result<()> {
    answer(config_path, roster_path, id, |_| Ok(()))
}

/// Gives the mission with this id to `take`. Unless that fails it waits no longer, and nobody else gets it.
fn answer<T>(
    config_path: &Path,
    roster_path: &Path,
    id: &str,
    take: impl FnOnce(&Offer) -> Result<T>,
) -> Result<T> {
    let cfg = CommsConfig::load(config_path)?;
    SeenRumors::update(&answers_path(&cfg), DEFAULT_MAX_SEEN_RUMORS, |answered| {
        let offers = waiting_in(&cfg, roster_path, answered)?;
        let offer = offers.iter().find(|offer| offer.id == id);
        let offer = offer.with_context(|| format!("no mission with the id {id} waits for an answer"))?;
        let taken = take(offer)?;
        answered.insert(offer.id.clone());
        Ok(taken)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::envelope::append_inbox_record;
    use crate::tribe::tests::{Tribe, agent, cfg, joins, proof, takes_in};
    use gmind_mission::PeerEntry;
    use nostr::prelude::{Keys, ToBech32};

    const NOW_S: u64 = 1_800_000_000;
    const HOUR_S: u64 = 3_600;
    const MISSION: &str = "mission \"Gate\"\nformat 1\nallow scopes observe\nallow actions wait\n---\nwait 10\n";

    fn roster(names: &[&str]) -> TribeRoster {
        let mut roster = TribeRoster::default();
        for name in names {
            let npub = Keys::generate().public_key().to_bech32().unwrap();
            let alias = (*name).into();
            let peer = PeerEntry { alias, npub, kind: PeerKind::Agent, revoked: false, outside_room: false };
            roster.upsert_peer(peer);
        }
        roster
    }

    /// The message with this id that the member at `from` on the roster wrote and that arrived a second later.
    fn message(id: &str, roster: &TribeRoster, from: usize, text: &str, written_at: u64) -> InboxRecord {
        InboxRecord {
            schema: 1,
            sender_verified: true,
            alias: "as it was then".into(),
            npub: roster.peers[from].npub.clone(),
            sender_kind: PeerKind::Human,
            direction: MessageDirection::In,
            rumor_id: id.into(),
            created_at: written_at,
            received_at: written_at + 1,
            thread: None,
            subject: None,
            participants: Vec::new(),
            missing: Vec::new(),
            strangers: Vec::new(),
            by_chain: false,
            untrusted_body: text.into(),
        }
    }

    fn ids(offers: &[Offer]) -> Vec<&str> {
        offers.iter().map(|offer| offer.id.as_str()).collect()
    }

    #[tokio::test]
    async fn a_mission_waits_as_well_when_only_the_chain_lets_its_sender_in() {
        let tribe = Tribe::of(&["Alice", "Bob"], &["ws://127.0.0.1:9"]).await;
        let [alice, bob] = &tribe.people[..] else { unreachable!() };
        let bobs = message("m", &roster(&["anybody"]), 0, MISSION, now_unix_secs());
        let bobs = InboxRecord { npub: bob.npub.clone(), ..bobs };
        append_inbox_record(&cfg(alice).inbox_path, &bobs).unwrap();
        let waiting = || waiting_offers(&alice.config, &alice.roster).unwrap();
        joins(alice, 1, &[]).await;
        assert!(waiting().is_empty(), "nobody knows him");
        assert_eq!(takes_in(alice, &[&proof(2, 50, vec![agent(bob)])]).await, 1);
        let offers = waiting();
        assert_eq!((ids(&offers), offers[0].from.as_str()), (vec!["m"], "Bob (tribe)"));
    }

    #[test]
    fn only_a_whole_and_fresh_mission_from_the_roster_waits() {
        let mut roster = roster(&["alice", "bob"]);
        roster.peers[1].revoked = true;
        let json = r#"{"allow": {"scopes": ["observe"], "actions": ["wait"]}, "steps": [{"do": "wait", "seconds": 5}]}"#;
        let said = |text: &str| message("m", &roster, 0, text, NOW_S - HOUR_S);
        let at = |created_at, received_at| InboxRecord { created_at, received_at, ..said(MISSION) };
        for (case, message, written_at) in [
            ("a mission", said(MISSION), Some(NOW_S - HOUR_S)),
            ("one in JSON", said(json), Some(NOW_S - HOUR_S)),
            ("a step that declares nothing", said("wait 10"), None),
            ("words", said("gate is clear"), None),
            ("a mission with words before it", said(&format!("please fly this:\n{MISSION}")), None),
            ("our own", InboxRecord { direction: MessageDirection::Out, ..said(MISSION) }, None),
            ("one of a revoked member", InboxRecord { npub: roster.peers[1].npub.clone(), ..said(MISSION) }, None),
            ("almost a day old", at(NOW_S - 24 * HOUR_S + 1, NOW_S), Some(NOW_S - 24 * HOUR_S + 1)),
            ("a day old, and just here", at(NOW_S - 24 * HOUR_S, NOW_S), None),
            ("dated next week, and just here", at(NOW_S + 168 * HOUR_S, NOW_S), Some(NOW_S)),
            ("dated next week, and here for a day", at(NOW_S + 168 * HOUR_S, NOW_S - 24 * HOUR_S), None),
        ] {
            let offers = waiting(vec![message], &roster, &SeenRumors::default(), NOW_S);
            assert_eq!(offers.first().map(|offer| offer.written_at), written_at, "{case}");
            for offer in &offers {
                // As the roster says now.
                assert_eq!((offer.from.as_str(), offer.sender_kind), ("alice", PeerKind::Agent));
                assert_eq!(offer.lapses_at, offer.written_at + 24 * HOUR_S);
            }
        }
    }

    #[test]
    fn only_the_last_five_of_a_sender_count_also_when_they_are_answered() {
        let roster = roster(&["alice", "bob"]);
        let of_alice = |n: u64| message(&format!("a{n}"), &roster, 0, MISSION, NOW_S - 100 + n);
        let mut messages: Vec<_> = (0..7).map(of_alice).collect();
        messages.insert(1, message("b0", &roster, 1, MISSION, NOW_S - 100));
        let mut answered = SeenRumors::default();
        let now = |answered: &SeenRumors| waiting(messages.clone(), &roster, answered, NOW_S);
        assert_eq!(ids(&now(&answered)), ["b0", "a2", "a3", "a4", "a5", "a6"]);
        for id in ["a2", "a4", "a6"] {
            answered.insert(id.into());
        }
        assert_eq!(ids(&now(&answered)), ["b0", "a3", "a5"]);
    }

    #[test]
    fn an_answer_holds_once_and_for_the_exact_text() {
        let dir = tempfile::tempdir().unwrap();
        let files = ["comms.toml", "roster.toml", "missions"];
        let [config, roster_path, missions] = files.map(|name| dir.path().join(name));
        let cfg = CommsConfig::default_in(dir.path(), None, Vec::new());
        cfg.save(&config).unwrap();
        let roster = roster(&["al/ice"]);
        gmind_mission::save_roster_to(&roster_path, &roster).unwrap();
        let commented = format!("# fly this\r\n{MISSION}\n\n");
        let json = r#" {"allow":{"scopes":["observe"],"actions":["wait"]},"steps":[{"do":"wait","seconds":5}]}"#;
        let raw = r#"{"allow":{"scopes":["observe","nav"],"actions":["call"]},"steps":[{"do":"call","command":"stop"}]}"#;
        let texts = [&commented, MISSION, json, raw];
        for (n, text) in texts.iter().enumerate() {
            let message = message(&format!("{n}23456789abcdefXYZ"), &roster, 0, text, now_unix_secs());
            crate::append_inbox_record(&cfg.inbox_path, &message).unwrap();
        }
        let first_digits = || -> String {
            let left = waiting_offers(&config, &roster_path).unwrap();
            left.iter().map(|offer| offer.id.chars().next().unwrap()).collect()
        };
        let accept = |id: &str| accept_offer(&config, &roster_path, id, &missions);
        assert_eq!(first_digits(), "0123");

        std::fs::write(&missions, "no folder").unwrap();
        assert!(accept("023456789abcdefXYZ").is_err());
        assert_eq!(first_digits(), "0123", "what cannot be saved is not accepted");
        std::fs::remove_file(&missions).unwrap();
        let path = accept("023456789abcdefXYZ").unwrap();
        assert_eq!(path, missions.join("received").join("al-ice-023456789abcdefX.gmind"));
        assert_eq!(std::fs::read(&path).unwrap(), commented.as_bytes());
        assert_eq!(first_digits(), "123");

        decline_offer(&config, &roster_path, "123456789abcdefXYZ").unwrap();
        assert!(accept("223456789abcdefXYZ").unwrap().ends_with("al-ice-223456789abcdefX.json"));
        let error = format!("{:#}", accept("323456789abcdefXYZ").unwrap_err());
        assert!(error.starts_with("not accepted: the lint finds 1 error(s): [step 1] raw_call"), "{error}");
        assert_eq!(first_digits(), "3", "nobody has answered it");

        for id in ["023456789abcdefXYZ", "123456789abcdefXYZ", "323456789abcdefXY", ""] {
            let error = format!("no mission with the id {id} waits for an answer");
            assert_eq!(accept(id).unwrap_err().to_string(), error);
            assert_eq!(decline_offer(&config, &roster_path, id).unwrap_err().to_string(), error);
        }
        assert_eq!(std::fs::read_dir(missions.join("received")).unwrap().count(), 2);

        // Without the list of answers they all wait again, but the pilot may have changed what is saved.
        std::fs::remove_file(answers_path(&cfg)).unwrap();
        std::fs::write(&path, "changed").unwrap();
        assert!(accept("023456789abcdefXYZ").unwrap_err().to_string().ends_with("is there already"));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "changed");
    }
}

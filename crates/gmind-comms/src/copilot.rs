//! A co-pilot: somebody on the roster whose missions the owner's daemon flies without asking the owner.
//!
//! The owner grants that in `[[shares]]` of the local `comms.toml`, for a time, and ends it there. An order holds a
//! mission or takes missions off, and all that it changes is the stack of the daemon. The mission has to pass the strict
//! lint and may do only what was granted. The daemon flies it like any other: by the owner's overlay, and with an eye on
//! danger and escapes of its own, for which it needs no relay.

use crate::config::{CommsConfig, now_unix_ms};
use crate::ship::{NOW, ORDER, ORDER_HOLDS_S, Post, Viewer, open, peer_called, sealed_for, ship_viewers};
use crate::{connect_client, load_nostr_keys, load_roster, parse_nostr_pubkey, pubkey_to_npub};
use anyhow::{Context, Result, ensure};
use gmind_mission::{
    LintOptions, NewMission, PeerEntry, Right, SavedWork, StackFileEntry, add_to_stack, lint_mission, load_stack_file,
    lock_stack_file, parse_mission_doc_file, parse_mission_doc_str, printable, sanitize_pack_name, take_off_stack,
};
use nostr::prelude::{Event, Keys};
use nostr_sdk::prelude::{ClientNotification, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::time::Duration;
use tokio::time::Instant;

/// How often the settings are read for who may fly.
const LOOK_EVERY: Duration = Duration::from_secs(1);
/// After so long, whoever was writing them is done.
const WRITTEN_WITHIN: Duration = Duration::from_millis(200);
/// How long a co-pilot waits for the next reports of the ship to tell what came of an order.
const ANSWERED_WITHIN: Duration = Duration::from_secs(if cfg!(test) { 6 } else { 60 });
/// The folder among the pilot's missions that holds those of the co-pilots, each in a folder of their npub.
const FOLDER: &str = "copilot";
/// The record in the daemon's log that tells what came of an order.
const ANSWER: &str = "copilot_order";

/// What a co-pilot wants the ship to do.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Order {
    /// To fly the mission in this text.
    Fly(String),
    /// To fly this mission no longer, or none at all.
    Stop(Option<String>),
}

/// An order on its way. Its time stands inside, where a relay cannot change it, and tells it from every other one.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Given {
    at_ms: u64,
    order: Order,
}

/// What came of an order.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Answer {
    /// Who gave it, as the owner calls them.
    pub from: String,
    pub at_ms: u64,
    /// The id of the mission that is on the stack for it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flies: Option<String>,
    /// The ids of the missions that are off the stack for it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub took_off: Vec<String>,
    /// Why nothing came of it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refused: Option<String>,
}

impl fmt::Display for Answer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let flies = self.flies.iter().map(|id| format!("\"{id}\" is on the stack"));
        let off = (!self.took_off.is_empty()).then(|| format!("off the stack: {}", self.took_off.join(", ")));
        let refused = self.refused.iter().map(|why| format!("refused: {why}"));
        let parts: Vec<String> = flies.chain(off).chain(refused).collect();
        // Either side reads what the other has written.
        f.write_str(&if parts.is_empty() { "the stack was empty".into() } else { printable(&parts.join("; ")) })
    }
}

/// What the mission in this text needs of the ship's owner besides leave to fly. One that no co-pilot can fly is an
/// error.
fn rights_for(text: &str) -> Result<Vec<Right>> {
    let mission = parse_mission_doc_str(text)?;
    lint_mission(&mission, LintOptions { strict: true }).refuse_errors()?;
    Ok(Right::needed_by(&mission.steps))
}

/// Gives an order to the ship of somebody who lets us fly it, and returns what came of it.
pub async fn order_ship(config: &Path, roster: &Path, name: &str, order: Order) -> Result<Answer> {
    if let Order::Fly(text) = &order {
        rights_for(text)?;
    }
    let (cfg, roster) = (CommsConfig::load(config)?, load_roster(roster)?);
    let (keys, owner) = (load_nostr_keys(&cfg.key_path)?, peer_called(&roster, name)?);
    let theirs = parse_nostr_pubkey(&owner.npub)?;

    let ears = connect_client(&keys, &cfg.relays).await?;
    let mut heard = ears.notifications();
    ears.subscribe(sealed_for(keys.public_key(), &[NOW])).await.context("listening for reports of the ship")?;
    let post = Post::open(&cfg, vec![theirs]).await?;
    let given = Given { at_ms: now_unix_ms(), order };
    let sent = post.send(&owner.alias, &theirs, ORDER, &serde_json::to_string(&given)?).await;
    post.close().await;
    let answered = async {
        while let Some(notification) = heard.next().await {
            let ClientNotification::Event { event, .. } = notification else { continue };
            let answer = answer_in(open(&keys, &roster, &event), owner, given.at_ms);
            if answer.is_some() {
                return answer;
            }
        }
        None
    };
    let answer = match sent {
        Ok(()) => Ok(tokio::time::timeout(ANSWERED_WITHIN, answered).await.ok().flatten()),
        Err(why) => Err(why),
    };
    ears.shutdown().await;
    answer?.with_context(|| {
        format!(
            "the relays of {} have the order, but no answer came within {} s: `gmind daemon run --log FILE` may be off \
             there, or you may not fly the ship. The order lapses {} min after it was given",
            owner.alias,
            ANSWERED_WITHIN.as_secs(),
            ORDER_HOLDS_S / 60
        )
    })
}

/// What this owner answers to the order from this time, if it is in the report that came.
fn answer_in(report: Option<(&PeerEntry, String)>, owner: &PeerEntry, at_ms: u64) -> Option<Answer> {
    let (_, records) = report.filter(|(from, _)| from.npub == owner.npub)?;
    records.lines().find_map(|line| {
        let mut record: Value = serde_json::from_str(line).ok().filter(|record: &Value| record["name"] == ANSWER)?;
        serde_json::from_value(record["payload"].take()).ok().filter(|answer: &Answer| answer.at_ms == at_ms)
    })
}

/// Where the orders of co-pilots go on the owner's side.
#[derive(Debug, Clone)]
pub struct Cockpit {
    pub config: PathBuf,
    pub roster: PathBuf,
    /// The stack file of the daemon, and its status file, beside which it saves how far it is.
    pub stack: PathBuf,
    pub status: PathBuf,
    /// The folder of the owner's missions.
    pub missions: PathBuf,
    /// Whether the daemon writes a log. Without one nobody sees the ship, and nobody flies one that they cannot see.
    pub is_seen: bool,
}

impl Cockpit {
    /// Who may fly now. Settings that cannot be read let nobody.
    fn crew(&self) -> Vec<Viewer> {
        let mut crew = ship_viewers(&self.config, &self.roster).unwrap_or_default();
        crew.retain(|viewer| self.is_seen && viewer.fly.is_some());
        crew
    }

    /// Takes the missions of co-pilots off the stack that they may no longer fly. `tell` gets a record of that for the
    /// daemon's log, by its name, and the same in words.
    pub async fn take_off_lapsed(&self, tell: &impl Fn(&str, Value, &str)) -> Result<()> {
        let goes = |crew: Vec<Viewer>| move |entry: &StackFileEntry| !may_stay(&self.stack, entry, &crew);
        // The daemon flies nothing from a stack file that it cannot read.
        let Ok(stack) = load_stack_file(&self.stack) else { return Ok(()) };
        if !stack.missions.iter().any(goes(self.crew())) {
            return Ok(());
        }
        // Settings that are being written at this moment can look empty.
        tokio::time::sleep(WRITTEN_WITHIN).await;
        let gone = take_off_stack(&self.stack, goes(self.crew()))?;
        if !gone.is_empty() {
            let words = format!("off the stack, since whoever ordered them may no longer fly them: {}", gone.join(", "));
            tell("copilot_ended", json!({"took_off": gone}), &printable(&words));
        }
        Ok(())
    }

    /// Takes the orders of co-pilots, and their missions off the stack once they may no longer fly them. `tell` gets
    /// records of that as in [`Self::take_off_lapsed`].
    pub async fn take_orders(self, tell: impl Fn(&str, Value, &str)) {
        loop {
            self.look(&tell).await;
            // Whoever may fly also sees the ship, and the owner hears from there when the relays cannot be used.
            if self.crew().is_empty() || self.listen(&tell).await.is_err() {
                tokio::time::sleep(LOOK_EVERY).await;
            }
        }
    }

    async fn look(&self, tell: &impl Fn(&str, Value, &str)) {
        if let Err(why) = self.take_off_lapsed(tell).await {
            let words = format!("a mission that has lapsed is still on the stack: {why:#}");
            tell("copilot_ended", json!({"error": format!("{why:#}")}), &words);
        }
    }

    /// Takes orders while anybody may give them and the relays stay the same.
    async fn listen(&self, tell: &impl Fn(&str, Value, &str)) -> Result<()> {
        let cfg = CommsConfig::load(&self.config)?;
        let keys = load_nostr_keys(&cfg.key_path)?;
        let ears = connect_client(&keys, &cfg.relays).await?;
        let mut heard = ears.notifications();
        ears.subscribe(sealed_for(keys.public_key(), &[ORDER])).await?;
        let mut next_look = Instant::now() + LOOK_EVERY;
        loop {
            match tokio::time::timeout_at(next_look, heard.next()).await {
                Ok(Some(ClientNotification::Event { event, .. })) => {
                    if let Some(answer) = self.take(&cfg, &keys, &event) {
                        let words = format!("{}'s order: {answer}", printable(&answer.from));
                        tell(ANSWER, json!(answer), &words);
                    }
                }
                Ok(None) => break,
                Ok(Some(_)) | Err(_) => {}
            }
            if Instant::now() >= next_look {
                self.look(tell).await;
                let is_same = CommsConfig::load(&self.config).is_ok_and(|now| now.relays == cfg.relays);
                if self.crew().is_empty() || !is_same {
                    break;
                }
                next_look = Instant::now() + LOOK_EVERY;
            }
        }
        ears.shutdown().await;
        Ok(())
    }

    /// Does what an order says. `None` for anything else: what somebody sent who may not fly, and an order that is not
    /// newer than the last one of the same co-pilot, such as one that a relay hands over again.
    fn take(&self, cfg: &CommsConfig, keys: &Keys, event: &Event) -> Option<Answer> {
        let roster = load_roster(&self.roster).ok()?;
        let (from, text) = open(keys, &roster, event)?;
        let given: Given = serde_json::from_str(&text).ok()?;
        let key = parse_nostr_pubkey(&from.npub).ok()?;
        let pilot = self.crew().into_iter().find(|viewer| viewer.key == key)?;
        let npub = pubkey_to_npub(&key).ok()?;
        let mut answer = Answer { from: pilot.alias.clone(), at_ms: given.at_ms, ..Answer::default() };
        let done = match is_new(&cfg.inbox_path.with_file_name("orders.json"), &npub, given.at_ms) {
            Ok(false) => return None,
            Ok(true) => self.carry_out(&pilot, &npub, given),
            Err(why) => Err(why),
        };
        match done {
            Ok((flies, took_off)) => (answer.flies, answer.took_off) = (flies, took_off),
            Err(why) => answer.refused = Some(format!("{why:#}")),
        }
        Some(answer)
    }

    /// Returns the id of the mission that is on the stack for it, and the ids that are off the stack.
    fn carry_out(&self, pilot: &Viewer, npub: &str, given: Given) -> Result<(Option<String>, Vec<String>)> {
        let text = match given.order {
            Order::Fly(text) => text,
            Order::Stop(id) => {
                let gone = take_off_stack(&self.stack, |entry| id.as_ref().is_none_or(|id| *id == entry.id))?;
                ensure!(id.is_none() || !gone.is_empty(), "no mission on the stack has this id");
                return Ok((None, gone));
            }
        };
        let lacks: Vec<&str> = rights_for(&text)?.iter().filter(|r| !pilot.has(**r)).map(|r| r.as_str()).collect();
        ensure!(lacks.is_empty(), "it needs what the owner has not granted: {}", lacks.join(", "));

        let kind = if text.trim_start().starts_with('{') { "json" } else { "gmind" };
        let folder = self.missions.join(FOLDER).join(npub);
        let path = folder.join(format!("{}-{}.{kind}", sanitize_pack_name(&pilot.alias)?, given.at_ms));
        std::fs::create_dir_all(&folder)
            .and_then(|()| std::fs::write(&path, text))
            .with_context(|| format!("saving {}", path.display()))?;
        let _locked = lock_stack_file(&self.stack)?;
        let saved = SavedWork::load(&self.status)?;
        let (id, gone) = add_to_stack(&self.stack, &saved, NewMission { path, ..NewMission::default() })?;
        Ok((Some(id), gone))
    }
}

/// Whether a mission on this stack is the owner's own, or that of a co-pilot who still may fly it.
fn may_stay(stack: &Path, entry: &StackFileEntry, crew: &[Viewer]) -> bool {
    let Some(npub) = co_pilot_of(&entry.path) else { return true };
    let is_theirs = |viewer: &&Viewer| pubkey_to_npub(&viewer.key).is_ok_and(|theirs| theirs == npub);
    let Some(pilot) = crew.iter().find(is_theirs) else { return false };
    let mission = parse_mission_doc_file(&entry.file(stack), &entry.params);
    mission.is_ok_and(|mission| Right::needed_by(&mission.steps).into_iter().all(|right| pilot.has(right)))
}

/// The npub of the co-pilot whose mission is in this file.
fn co_pilot_of(path: &str) -> Option<&str> {
    let mut folders = Path::new(path).parent()?.iter().rev();
    let npub = folders.next()?.to_str()?;
    (folders.next()? == FOLDER).then_some(npub)
}

/// Whether an order from this time is newer than all that this co-pilot has given before, which is noted in the file at
/// `path`. One that lapsed on its way, or that comes from a clock far ahead of ours, is an error.
fn is_new(path: &Path, npub: &str, at_ms: u64) -> Result<bool> {
    let known = if path.exists() { std::fs::read_to_string(path)? } else { "{}".into() };
    let mut last: BTreeMap<String, u64> =
        serde_json::from_str(&known).with_context(|| format!("reading {}", path.display()))?;
    if last.get(npub).is_some_and(|last| at_ms <= *last) {
        return Ok(false);
    }
    let (now_ms, holds_ms) = (now_unix_ms(), ORDER_HOLDS_S * 1_000);
    ensure!(at_ms <= now_ms + holds_ms, "it was given {} min ahead of this clock", (at_ms - now_ms) / 60_000);
    last.insert(npub.to_owned(), at_ms);
    let part = path.with_extension("json.tmp");
    std::fs::write(&part, serde_json::to_vec(&last)?)
        .and_then(|()| std::fs::rename(&part, path))
        .with_context(|| format!("writing {}", path.display()))?;
    ensure!(at_ms + holds_ms >= now_ms, "it was given {} min ago", (now_ms - at_ms) / 60_000);
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ship::{reports_for, seal, share_ship, show_ship, unshare_ship};
    use crate::tests::{Member, relay};
    use gmind_mission::{LogSink, derive_mission_permissions, parse_mission_values};
    use nostr::prelude::{Filter, MatchEventOptions};
    use nostr_sdk::local_relay::LocalRelayBuilder;
    use std::cell::RefCell;

    /// A mission file of these steps that declares what they need.
    fn mission(name: &str, steps: Value) -> String {
        let parsed = parse_mission_values(steps.as_array().unwrap()).unwrap();
        let (scopes, actions) = derive_mission_permissions(&parsed);
        json!({"format": 1, "name": name, "allow": {"scopes": scopes, "actions": actions}, "steps": steps}).to_string()
    }

    fn wait() -> Value {
        json!([{"do": "wait", "seconds": 5}])
    }

    /// Alice, whose ship it is, and Bob, who may fly it.
    struct Crew {
        alice: Member,
        bob: Member,
        cockpit: Cockpit,
        dir: tempfile::TempDir,
    }

    impl Crew {
        async fn with(relay: &str) -> Self {
            let dir = tempfile::tempdir().unwrap();
            let alice = Member::new(dir.path(), "alice", &[relay]).await;
            let bob = Member::new(dir.path(), "bob", &[relay]).await;
            alice.knows(&[("bob", &bob)]);
            bob.knows(&[("Alice", &alice)]);
            let folder = dir.path().join("daemon");
            std::fs::create_dir(&folder).unwrap();
            let cockpit = Cockpit {
                config: alice.config.clone(),
                roster: alice.roster.clone(),
                stack: folder.join("stack.toml"),
                status: folder.join("status.json"),
                missions: folder.join("missions"),
                is_seen: true,
            };
            let crew = Self { alice, bob, cockpit, dir };
            crew.grants(&[]);
            crew
        }

        async fn new() -> Self {
            Self::with("ws://127.0.0.1:1").await
        }

        fn grants(&self, rights: &[Right]) {
            share_ship(&self.alice.config, &self.alice.roster, "bob", 1, Some(rights.to_vec())).unwrap();
        }

        /// What Alice makes of an order that Bob gave then.
        fn gets(&self, order: Order, at_ms: u64) -> Option<Answer> {
            self.opens(&self.gives(order, at_ms))
        }

        fn gives(&self, order: Order, at_ms: u64) -> Event {
            self.gives_as(&self.bob, order, at_ms)
        }

        fn gives_as(&self, member: &Member, order: Order, at_ms: u64) -> Event {
            let text = serde_json::to_string(&Given { at_ms, order }).unwrap();
            seal(&member.keys(), &self.alice.keys().public_key(), ORDER, &text).unwrap()
        }

        fn opens(&self, event: &Event) -> Option<Answer> {
            let cfg = CommsConfig::load(&self.alice.config).unwrap();
            // Each time as a daemon that has just begun.
            self.cockpit.clone().take(&cfg, &self.alice.keys(), event)
        }

        fn stack(&self) -> Vec<String> {
            let stack = self.cockpit.stack.exists().then(|| load_stack_file(&self.cockpit.stack).unwrap());
            stack.into_iter().flat_map(|stack| stack.missions).map(|entry| entry.id).collect()
        }

        /// Puts a mission of Alice's own on the stack.
        fn flies_her_own(&self, name: &str) {
            let path = self.cockpit.stack.with_file_name(format!("{name}.json"));
            std::fs::write(&path, mission(name, wait())).unwrap();
            let saved = SavedWork::load(&self.cockpit.status).unwrap();
            let new = NewMission { path, priority: Some(9), ..NewMission::default() };
            add_to_stack(&self.cockpit.stack, &saved, new).unwrap();
        }
    }

    #[tokio::test]
    async fn a_co_pilots_mission_flies_when_it_passes_the_strict_lint_and_does_only_what_was_granted() {
        let jump = json!({"do": "jump", "gate_to": "SYS-B"});
        let circle = json!({"do": "kite_drill", "unarmed": true, "ship": "Bench", "moves": ["otherwise: keep 4 km, circle"]});
        let shield = json!({"do": "shield", "up": false});
        let undeclared = json!([{"do": "wait", "seconds": 5}]).to_string();
        for (tag, text, granted, refused) in [
            ("a wait", mission("a wait", wait()), &[][..], None),
            ("circle", mission("circle", json!([circle])), &[][..], None),
            ("a jump", mission("a jump", json!([jump])), &[], Some("has not granted: leave-system")),
            ("a jump with leave", mission("a jump with leave", json!([jump])), &[Right::LeaveSystem], None),
            ("both", mission("both", json!([jump, {"do": "kite_drill"}])), &[Right::Fire], Some("granted: leave-system")),
            ("none", mission("none", json!([jump, {"do": "loot_nearby"}])), &[], Some(": leave-system, jettison")),
            ("a shield", mission("a shield", json!([shield])), &[Right::Jettison], Some("has not granted: shield")),
            ("a shield with leave", mission("a shield with leave", json!([shield])), &[Right::Shield], None),
            ("undeclared", undeclared, &Right::ALL, Some("allow")),
            ("raw", mission("raw", json!([{"do": "call", "command": "stop"}])), &Right::ALL, Some("raw")),
            ("path", mission("path", json!([{"do": "backtrack", "log_path": "x"}])), &Right::ALL, Some("log_path")),
            ("nonsense", "fly me home".into(), &Right::ALL, Some("")),
        ] {
            let crew = Crew::new().await;
            crew.grants(granted);
            let at_ms = now_unix_ms();
            let answer = crew.gets(Order::Fly(text.clone()), at_ms).unwrap();
            assert_eq!((&*answer.from, answer.at_ms), ("bob", at_ms), "{tag}");
            let Some(why) = refused else {
                assert_eq!((answer.flies.as_deref(), answer.refused), (Some(tag), None));
                assert_eq!(crew.stack(), [tag]);
                continue;
            };
            let told = answer.refused.unwrap();
            assert!(told.contains(why) && crew.stack().is_empty() && answer.flies.is_none(), "{tag}: {told}");
            // Who gives the order hears the same without asking anybody, but for what only the owner knows.
            assert_eq!(rights_for(&text).is_err(), !told.contains("granted"), "{tag}: {told}");
        }
    }

    #[tokio::test]
    async fn an_order_counts_once_and_only_while_it_is_new() {
        let crew = Crew::new().await;
        let now_ms = now_unix_ms();
        let fly = |name: &str| Order::Fly(mission(name, wait()));
        let first = crew.gives(fly("first"), now_ms - 5_000);
        assert_eq!(first.tags.expiration().unwrap().as_secs() - first.created_at.as_secs(), ORDER_HOLDS_S);
        // It does not go into the log of a ship that we see.
        let is_heard_by = |filter: Filter| filter.match_event(&first, MatchEventOptions::new());
        let alice = crew.alice.keys().public_key();
        assert!(is_heard_by(sealed_for(alice, &[ORDER])) && !is_heard_by(reports_for(alice)));
        assert_eq!(crew.opens(&first).unwrap().flies.as_deref(), Some("first"));
        // A relay hands the last one over again at each connection.
        assert_eq!(crew.opens(&first), None);
        assert_eq!(crew.gets(Order::Stop(None), now_ms - 4_000).unwrap().took_off, ["first"]);
        // The same one again, the same in another wrapping, and one from before it that comes late.
        assert_eq!(crew.opens(&first), None);
        assert_eq!(crew.gets(fly("first"), now_ms - 5_000), None);
        assert_eq!(crew.gets(fly("late"), now_ms - 6_000), None);

        let holds_ms = ORDER_HOLDS_S * 1_000;
        let ahead = crew.gets(fly("ahead"), now_ms + holds_ms + 60_000).unwrap().refused.unwrap();
        assert!(ahead.contains("ahead of this clock"), "{ahead}");
        assert_eq!(crew.stack(), [""; 0]);
        // That one does not keep those with the right time out.
        assert_eq!(crew.gets(fly("second"), now_ms - 3_000).unwrap().flies.as_deref(), Some("second"));

        let crew = Crew::new().await;
        let old = crew.gets(fly("old"), now_ms - holds_ms - 60_000).unwrap().refused.unwrap();
        assert!(old.contains("was given 11 min ago") && crew.stack().is_empty(), "{old}");
    }

    #[tokio::test]
    async fn a_co_pilot_takes_missions_off_the_stack_one_or_all() {
        let crew = Crew::new().await;
        let mut at_ms = now_unix_ms() - 60_000;
        let mut gets = |order: Order| {
            at_ms += 1_000;
            crew.gets(order, at_ms).unwrap()
        };
        let empty = gets(Order::Stop(None));
        assert_eq!((&*empty.to_string(), crew.stack()), ("the stack was empty", vec![]));
        crew.flies_her_own("hers");
        gets(Order::Fly(mission("his", wait())));
        assert_eq!(crew.stack().len(), 2);
        let unknown = gets(Order::Stop(Some("theirs".into())));
        assert!(unknown.refused.unwrap().contains("no mission on the stack has this id"));
        assert_eq!(gets(Order::Stop(Some("hers".into()))).to_string(), "off the stack: hers");
        assert_eq!(crew.stack(), ["his"]);
        crew.flies_her_own("hers");
        let mut all = gets(Order::Stop(None)).took_off;
        all.sort();
        assert_eq!((all, crew.stack()), (vec!["hers".to_owned(), "his".to_owned()], vec![]));
    }

    #[tokio::test]
    async fn nobody_else_gives_orders() {
        let crew = Crew::new().await;
        let (config, roster) = (&crew.alice.config, &crew.alice.roster);
        let mut at_ms = now_unix_ms() - 60_000;
        let mut gets = || {
            at_ms += 1_000;
            crew.gets(Order::Fly(mission("his", wait())), at_ms)
        };
        let only_sees = || share_ship(config, roster, "bob", 1, None).unwrap();
        let is_not_named = || unshare_ship(config, roster, "bob").unwrap();
        let time_is_over = || {
            let mut cfg = CommsConfig::load(config).unwrap();
            cfg.shares[0].until_s = 1;
            cfg.save(config).unwrap();
        };
        let is_unknown = || crew.alice.knows(&[]);
        for (tag, change) in [
            ("only sees", &only_sees as &dyn Fn()),
            ("not named", &is_not_named),
            ("over", &time_is_over),
            ("unknown", &is_unknown),
        ] {
            crew.alice.knows(&[("bob", &crew.bob)]);
            crew.grants(&[]);
            assert!(gets().unwrap().flies.is_some(), "{tag}: before");
            take_off_stack(&crew.cockpit.stack, |_| true).unwrap();
            change();
            assert_eq!((gets(), crew.stack()), (None, vec![]), "{tag}");
        }

        // Nor somebody else who sees the ship while Bob flies it.
        let eve = Member::new(crew.dir.path(), "eve", &["ws://127.0.0.1:1"]).await;
        crew.alice.knows(&[("bob", &crew.bob), ("eve", &eve)]);
        crew.grants(&[]);
        share_ship(config, roster, "eve", 1, None).unwrap();
        let hers = crew.gives_as(&eve, Order::Fly(mission("eve", wait())), now_unix_ms());
        assert_eq!((crew.opens(&hers), crew.stack()), (None, vec![]));

        // Nobody flies a ship that they cannot see.
        let cockpit = Cockpit { is_seen: false, ..crew.cockpit.clone() };
        let event = crew.gives(Order::Fly(mission("his", wait())), now_unix_ms());
        assert_eq!(cockpit.take(&CommsConfig::load(config).unwrap(), &crew.alice.keys(), &event), None);
    }

    #[tokio::test]
    async fn a_co_pilots_missions_leave_the_stack_with_the_right_to_fly_them() {
        let (jumps, waits) = (mission("jumps", json!([{"do": "jump", "gate_to": "SYS-B"}])), mission("waits", wait()));
        let ends = |crew: &Crew| unshare_ship(&crew.alice.config, &crew.alice.roster, "bob").unwrap();
        let narrows = |crew: &Crew| crew.grants(&[]);
        let revokes = |crew: &Crew| crew.alice.knows(&[]);
        let breaks = |crew: &Crew| std::fs::write(&crew.alice.config, "relays = ").unwrap();
        let keeps = |crew: &Crew| crew.grants(&[Right::LeaveSystem, Right::Fire]);
        for (tag, change, is_seen, gone) in [
            ("ends", &ends as &dyn Fn(&Crew), true, &["jumps", "waits"][..]),
            ("narrows", &narrows, true, &["jumps"]),
            ("revokes", &revokes, true, &["jumps", "waits"]),
            ("breaks", &breaks, true, &["jumps", "waits"]),
            ("without a log", &keeps, false, &["jumps", "waits"]),
            ("keeps", &keeps, true, &[]),
        ] {
            let mut crew = Crew::new().await;
            crew.flies_her_own("hers");
            crew.grants(&[Right::LeaveSystem]);
            for (n, text) in [&jumps, &waits].into_iter().enumerate() {
                assert!(crew.gets(Order::Fly(text.clone()), now_unix_ms() - 5_000 + n as u64).unwrap().flies.is_some());
            }
            let told = RefCell::new(Vec::new());
            let tell = |name: &str, record: Value, words: &str| {
                told.borrow_mut().push((name.to_owned(), record, words.to_owned()));
            };
            crew.cockpit.take_off_lapsed(&tell).await.unwrap();
            assert_eq!((crew.stack().len(), told.borrow().len()), (3, 0), "{tag}: before");

            change(&crew);
            crew.cockpit.is_seen = is_seen;
            crew.cockpit.take_off_lapsed(&tell).await.unwrap();
            let mut left = crew.stack();
            left.sort();
            let expected: Vec<&str> = ["hers", "jumps", "waits"].into_iter().filter(|id| !gone.contains(id)).collect();
            assert_eq!(left, expected, "{tag}");
            let told = told.into_inner();
            assert_eq!(told.len(), usize::from(!gone.is_empty()), "{tag}: {told:?}");
            for (name, record, words) in told {
                let is_told = gone.iter().all(|id| words.contains(id) && record["took_off"].to_string().contains(id));
                assert!(name == "copilot_ended" && is_told, "{tag}: {words}");
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn settings_that_are_just_being_written_take_nothing_off_the_stack() {
        let crew = Crew::new().await;
        crew.gets(Order::Fly(mission("his", wait())), now_unix_ms()).unwrap();
        let whole = std::fs::read(&crew.alice.config).unwrap();
        std::fs::write(&crew.alice.config, "").unwrap();
        let writes = async {
            tokio::time::sleep(WRITTEN_WITHIN / 2).await;
            std::fs::write(&crew.alice.config, whole).unwrap();
        };
        let tell = |_: &str, _: Value, words: &str| panic!("{words}");
        let (looked, ()) = tokio::join!(crew.cockpit.take_off_lapsed(&tell), writes);
        looked.unwrap();
        assert_eq!(crew.stack(), ["his"]);
    }

    #[tokio::test]
    async fn an_answer_comes_from_the_owner_of_the_ship_and_is_to_this_order() {
        let crew = Crew::new().await;
        let eve = Member::new(crew.dir.path(), "eve", &["ws://127.0.0.1:1"]).await;
        crew.bob.knows(&[("Alice", &crew.alice), ("eve", &eve)]);
        let roster = load_roster(&crew.bob.roster).unwrap();
        let owner = peer_called(&roster, "alice").unwrap();
        let record = |name: &str, id: &str, at_ms: u64| {
            let answer = Answer { from: "bob".into(), at_ms, flies: Some(id.into()), ..Answer::default() };
            json!({"v": 1, "kind": "decision", "name": name, "payload": answer}).to_string()
        };
        let report = [record("arbiter", "none", 5), record(ANSWER, "before", 4), record(ANSWER, "this", 5)].join("\n");
        for (from, at_ms, answered) in
            [(&crew.alice, 5, Some("this")), (&crew.alice, 4, Some("before")), (&crew.alice, 6, None), (&eve, 5, None)]
        {
            let event = seal(&from.keys(), &crew.bob.keys().public_key(), NOW, &report).unwrap();
            let answer = answer_in(open(&crew.bob.keys(), &roster, &event), owner, at_ms);
            assert_eq!(answer.and_then(|answer| answer.flies).as_deref(), answered);
        }
    }

    #[tokio::test]
    async fn a_co_pilot_gives_an_order_over_the_relays_and_hears_what_came_of_it() {
        let (_relay, url) = relay(LocalRelayBuilder::default).await;
        let crew = Crew::with(&url).await;
        for member in [&crew.alice, &crew.bob] {
            member.publishes(&[], &[]).await;
        }
        let gives = |order| order_ship(&crew.bob.config, &crew.bob.roster, "alice", order);
        let fly = |name: &str| Order::Fly(mission(name, wait()));
        // It takes no relay to refuse what nobody could fly.
        let raw = gives(Order::Fly(mission("raw", json!([{"do": "call", "command": "stop"}])))).await.unwrap_err();
        assert!(format!("{raw:#}").contains("raw"), "{raw:#}");
        let unheard = gives(fly("unheard")).await.unwrap_err().to_string();
        assert!(unheard.contains("the relays of Alice have the order, but no answer came"), "{unheard}");

        let log = crew.cockpit.stack.with_file_name("watch.ndjson");
        let sink = LogSink::spawn(&log, "daemon").unwrap();
        let writes = sink.clone();
        let tell = move |name: &str, record: Value, _: &str| writes.write("decision", name, record);
        let takes = tokio::spawn(crew.cockpit.clone().take_orders(tell));
        let (config, roster) = (crew.alice.config.clone(), crew.alice.roster.clone());
        let every = Duration::from_millis(1_200);
        let shows = tokio::spawn(show_ship(config, roster, log, every, |_: &str, _: Option<&str>| {}));

        assert_eq!(gives(fly("heard")).await.unwrap().to_string(), "\"heard\" is on the stack");
        // The relay had kept the order from before, and the daemon took it up as well, because it still held.
        let mut stack = crew.stack();
        stack.sort();
        assert!(stack == ["heard"] || stack == ["heard", "unheard"], "{stack:?}");
        let jump = Order::Fly(mission("jump", json!([{"do": "jump", "gate_to": "SYS-B"}])));
        assert_eq!(gives(jump).await.unwrap().refused.unwrap(), "it needs what the owner has not granted: leave-system");
        assert_eq!(gives(Order::Stop(Some("heard".into()))).await.unwrap().took_off, ["heard"]);

        // Alice goes to another relay, and her daemon with her.
        let (_other, other_url) = relay(LocalRelayBuilder::default).await;
        crew.alice.publishes(&[&other_url], &[&url]).await;
        assert_eq!(gives(fly("last")).await.unwrap().flies.as_deref(), Some("last"));

        // What is his ends within moments of the grant, without a word over the relays.
        unshare_ship(&crew.alice.config, &crew.alice.roster, "bob").unwrap();
        let off = async {
            while !crew.stack().is_empty() {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        };
        tokio::time::timeout(3 * LOOK_EVERY, off).await.expect("off the stack within 3 s");
        assert!(gives(fly("after")).await.is_err() && crew.stack().is_empty());
        assert!(!takes.is_finished() && !shows.is_finished());
        sink.flush();
    }
}

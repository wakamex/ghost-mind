//! A co-pilot: somebody on the roster whose missions the owner's daemon flies without asking the owner.
//!
//! The owner grants that in `[[shares]]` of the local `comms.toml`, for a time, and ends it there. An order holds a
//! mission or takes missions off, and all that it changes is the stack of the daemon. The mission has to pass the strict
//! lint and may do only what was granted. The daemon flies it like any other: by the owner's overlay, and with an eye on
//! danger and escapes of its own, for which it needs no relay.

use crate::config::{CommsConfig, now_unix_ms};
use crate::ship::{
    NOW, ORDER, ORDER_HOLDS_S, Post, SHIELDS, SHIELDS_HOLDS_S, Viewer, effective_ship_roster, open, resolve_ship_peer,
    sealed_for, ship_viewers,
};
use crate::{connect_client, load_nostr_keys, parse_nostr_pubkey, pubkey_to_npub};
use anyhow::{Context, Result, bail, ensure};
use gmind_mission::ghost_world::{atomic_write_file, lock_sibling_file};
use gmind_mission::{
    LintOptions, NewMission, Right, SavedWork, StackFile, StackFileEntry, add_to_stack, lint_mission, load_stack_file,
    lock_stack_file, parse_mission_doc_file, parse_mission_doc_str, parse_shield_readings, printable,
    sanitize_pack_name, single_step_mission_json, take_off_stack,
};
use nostr::prelude::{Event, Keys, PublicKey};
use nostr_sdk::prelude::{ClientNotification, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::path::{Path, PathBuf};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::sync::watch;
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
    /// Queue the mission in this text next in line after the currently running mission.
    FlyNext(String),
    /// To execute one typed step immediately without writing a mission file (allows live numeric object/module IDs
    /// while still enforcing strict consent, declared scopes, and safety limits).
    Step(String),
    /// To fly this mission no longer, or none at all.
    Stop(Option<String>),
}

/// Terminal outcome of an ordered mission or single step reported by the remote ship's daemon.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepResult {
    pub goal_id: String,
    pub completed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub payload: Value,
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
    Ok(mission.needed_rights())
}

/// Validates one single-step order and returns its canonical mission JSON, required rights, and whether it passes
/// full strict mission lint (allowing backwards-compatible `Order::Fly` delivery).
fn prepare_step_order(step_input: &str, at_ms: u64) -> Result<(String, Vec<Right>, bool)> {
    let (preview_json, _) = single_step_mission_json(step_input, None)?;
    let preview = parse_mission_doc_str(&preview_json)?;
    let action = preview.steps[0].step.action().to_owned();
    let unique_name = format!("step-{action}-{at_ms}");
    let (mission_json, passes_strict) = single_step_mission_json(step_input, Some(&unique_name))?;
    let mission = parse_mission_doc_str(&mission_json)?;
    Ok((mission_json, mission.needed_rights(), passes_strict))
}

/// Gives an order to the ship of somebody who lets us fly it, and returns what came of it.
pub async fn order_ship(config: &Path, roster: &Path, name: &str, order: Order) -> Result<Answer> {
    Ok(order_ship_waiting(config, roster, name, order, None).await?.0)
}

/// Gives an order to a shared ship and, when `wait` is `Some(timeout)`, waits on the same relay subscription until
/// the remote daemon reports `mission_done` or `goal_failed` for the queued goal.
pub async fn order_ship_waiting(
    config: &Path,
    roster: &Path,
    name: &str,
    order: Order,
    wait: Option<Duration>,
) -> Result<(Answer, Option<StepResult>)> {
    let at_ms = now_unix_ms();
    match &order {
        Order::Fly(text) | Order::FlyNext(text) => {
            rights_for(text)?;
        }
        Order::Step(step_input) => {
            prepare_step_order(step_input, at_ms)?;
        }
        Order::Stop(_) => {}
    }
    send_order_waiting(config, roster, name, Given { at_ms, order }, wait).await
}

/// Sends a single typed step (JSON object or `.gmind` line) to a shared ship without requiring a mission file.
/// Uses `Order::Fly` when the synthesized mission passes full strict lint (compatible with older daemons) and
/// `Order::Step` when live numeric object/module IDs are used.
pub async fn order_step(
    config: &Path,
    roster: &Path,
    name: &str,
    step_input: &str,
    wait: Option<Duration>,
) -> Result<(Answer, Option<StepResult>)> {
    let at_ms = now_unix_ms();
    let (mission_json, _rights, passes_strict) = prepare_step_order(step_input, at_ms)?;
    let order = if passes_strict {
        Order::Fly(mission_json)
    } else {
        Order::Step(step_input.to_owned())
    };
    send_order_waiting(config, roster, name, Given { at_ms, order }, wait).await
}

async fn send_order_waiting(
    config: &Path,
    roster: &Path,
    name: &str,
    given: Given,
    wait: Option<Duration>,
) -> Result<(Answer, Option<StepResult>)> {
    let cfg = CommsConfig::load(config)?;
    let keys = load_nostr_keys(&cfg.key_path)?;
    let (owner_alias, theirs, _) = resolve_ship_peer(&cfg, roster, name)?;
    let owner_npub = pubkey_to_npub(&theirs)?;
    let mut eff_roster = effective_ship_roster(&cfg, roster)?;
    if eff_roster
        .active_peers()
        .all(|peer| parse_nostr_pubkey(&peer.npub).ok() != Some(theirs))
    {
        eff_roster.peers.push(gmind_mission::PeerEntry {
            alias: owner_alias.clone(),
            npub: owner_npub.clone(),
            kind: gmind_mission::PeerKind::Agent,
            revoked: false,
            outside_room: true,
        });
    }

    let ears = connect_client(&keys, &cfg.relays).await?;
    let mut heard = ears.notifications();
    ears.subscribe(sealed_for(keys.public_key(), &[NOW])).await.context("listening for reports of the ship")?;
    let post = Post::open(&cfg, vec![theirs]).await?;
    let sent = post.send(&owner_alias, &theirs, ORDER, &serde_json::to_string(&given)?).await;
    post.close().await;

    let mut last_records: Option<String> = None;
    let answered = async {
        while let Some(notification) = heard.next().await {
            let ClientNotification::Event { event, .. } = notification else { continue };
            let Some((from, records)) = open(&keys, &eff_roster, &event) else { continue };
            if parse_nostr_pubkey(&from.npub).ok() != Some(theirs) {
                continue;
            }
            if let Some(answer) = answer_in_records(&records, given.at_ms) {
                last_records = Some(records);
                return Some(answer);
            }
        }
        None
    };
    let answer = match sent {
        Ok(()) => Ok(tokio::time::timeout(ANSWERED_WITHIN, answered).await.ok().flatten()),
        Err(why) => Err(why),
    };
    let answer = match answer {
        Ok(Some(ans)) => ans,
        Ok(None) => {
            ears.shutdown().await;
            bail!(
                "the relays of {} have the order, but no answer came within {} s: `gmind daemon run --log FILE` may be off \
                 there, or you may not fly the ship. The order lapses {} min after it was given",
                owner_alias,
                ANSWERED_WITHIN.as_secs(),
                ORDER_HOLDS_S / 60
            );
        }
        Err(why) => {
            ears.shutdown().await;
            return Err(why);
        }
    };

    let outcome = if let (Some(wait_for), None, Some(goal_id)) = (wait, &answer.refused, &answer.flies) {
        if let Some(found) = last_records.as_deref().and_then(|rec| outcome_in_records(rec, goal_id, given.at_ms)) {
            Some(found)
        } else {
            let waited = async {
                while let Some(notification) = heard.next().await {
                    let ClientNotification::Event { event, .. } = notification else { continue };
                    let Some((from, records)) = open(&keys, &eff_roster, &event) else { continue };
                    if parse_nostr_pubkey(&from.npub).ok() != Some(theirs) {
                        continue;
                    }
                    if let Some(found) = outcome_in_records(&records, goal_id, given.at_ms) {
                        return Some(found);
                    }
                }
                None
            };
            let found = tokio::time::timeout(wait_for, waited).await.ok().flatten();
            if found.is_none() {
                ears.shutdown().await;
                bail!(
                    "{}'s ship accepted \"{goal_id}\", but did not report completion within {} s",
                    owner_alias,
                    wait_for.as_secs()
                );
            }
            found
        }
    } else {
        None
    };

    ears.shutdown().await;
    Ok((answer, outcome))
}

/// What this owner answers to the order from this time, if it is in these report records.
fn answer_in_records(records: &str, at_ms: u64) -> Option<Answer> {
    records.lines().find_map(|line| {
        let mut record: Value = serde_json::from_str(line).ok().filter(|record: &Value| record["name"] == ANSWER)?;
        serde_json::from_value(record["payload"].take()).ok().filter(|answer: &Answer| answer.at_ms == at_ms)
    })
}

/// Terminal `mission_done` or `goal_failed` outcome for `goal_id` in these report records.
fn outcome_in_records(records: &str, goal_id: &str, at_ms: u64) -> Option<StepResult> {
    let min_ts = at_ms.saturating_sub(5_000);
    records.lines().rev().find_map(|line| {
        let record: Value = serde_json::from_str(line).ok()?;
        let name = record["name"].as_str()?;
        if name != "mission_done" && name != "goal_failed" {
            return None;
        }
        if record["ts_ms"].as_u64().is_some_and(|ts| ts < min_ts) {
            return None;
        }
        let payload = record.get("payload")?.clone();
        if payload["goal_id"].as_str() != Some(goal_id) {
            return None;
        }
        let completed = name == "mission_done";
        let error = (!completed).then(|| {
            payload["error"]
                .as_str()
                .unwrap_or("goal failed")
                .to_owned()
        });
        Some(StepResult { goal_id: goal_id.to_owned(), completed, error, payload })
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
    /// Where validated `ghost.shields.v1` readings pushed by co-pilots are atomically written.
    pub shields_out: Option<PathBuf>,
    /// Whether the daemon writes a log. Without one nobody sees the ship, and nobody flies one that they cannot see.
    pub is_seen: bool,
}

impl Cockpit {
    /// Who may fly now, propagating read/parse errors from comms settings or roster.
    fn try_crew(&self) -> Result<Vec<Viewer>> {
        let mut crew = ship_viewers(&self.config, &self.roster)?;
        crew.retain(|viewer| self.is_seen && viewer.fly.is_some());
        Ok(crew)
    }

    /// Who may fly now. Settings that cannot be read let nobody.
    fn crew(&self) -> Vec<Viewer> {
        self.try_crew().unwrap_or_default()
    }

    /// Takes the missions of co-pilots off the stack that they may no longer fly. `tell` gets a record of that for the
    /// daemon's log, by its name, and the same in words.
    pub async fn take_off_lapsed(&self, tell: &impl Fn(&str, Value, &str)) -> Result<()> {
        const ERROR_RETRIES: usize = 5;
        // The daemon flies nothing from a stack file that it cannot read.
        let Ok(stack) = load_stack_file(&self.stack) else { return Ok(()) };
        let check = |stack: &StackFile, viewers: &Result<Vec<Viewer>>| -> Vec<(String, String)> {
            stack
                .missions
                .iter()
                .filter_map(|entry| {
                    lapse_reason(&self.stack, entry, self.is_seen, viewers)
                        .map(|why| (entry.id.clone(), why))
                })
                .collect()
        };
        let initial_viewers = ship_viewers(&self.config, &self.roster);
        if check(&stack, &initial_viewers).is_empty() {
            return Ok(());
        }
        // Settings or mission files being written or momentarily locked (e.g. on Windows) can look
        // empty or unreadable. Wait briefly once on any apparent revocation, and retry up to
        // ERROR_RETRIES times when settings/files hit read/parse errors before failing closed.
        let mut viewers = initial_viewers;
        for attempt in 0..ERROR_RETRIES {
            tokio::time::sleep(WRITTEN_WITHIN).await;
            viewers = ship_viewers(&self.config, &self.roster);
            let Ok(latest_stack) = load_stack_file(&self.stack) else { return Ok(()) };
            let reasons = check(&latest_stack, &viewers);
            if reasons.is_empty() {
                return Ok(());
            }
            let transient_io = viewers.is_err()
                || reasons.iter().any(|(_, why)| why.starts_with("mission_unreadable:"));
            if !transient_io || attempt + 1 >= ERROR_RETRIES {
                break;
            }
        }
        let reason_by_id = std::cell::RefCell::new(BTreeMap::<String, String>::new());
        let gone = take_off_stack(&self.stack, |entry| {
            if let Some(why) = lapse_reason(&self.stack, entry, self.is_seen, &viewers) {
                reason_by_id.borrow_mut().insert(entry.id.clone(), why);
                true
            } else {
                false
            }
        })?;
        let reason_by_id = reason_by_id.into_inner();
        if !gone.is_empty() {
            let summary: Vec<String> = gone
                .iter()
                .map(|id| match reason_by_id.get(id) {
                    Some(why) => format!("{id} ({why})"),
                    None => id.clone(),
                })
                .collect();
            let words = format!(
                "off the stack, since whoever ordered them may no longer fly them: {}",
                summary.join(", ")
            );
            tell(
                "copilot_ended",
                json!({"took_off": gone, "reasons": reason_by_id}),
                &printable(&words),
            );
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

    /// Takes orders and target shield readings while anybody may give them and the relays stay the same.
    async fn listen(&self, tell: &impl Fn(&str, Value, &str)) -> Result<()> {
        let mut relay_job: Option<tokio::task::JoinHandle<Result<crate::RelayMaintenanceReport>>> = None;
        self.spawn_relay_maintenance_if_due(&mut relay_job, false);
        let cfg = CommsConfig::load(&self.config)?;
        let keys = load_nostr_keys(&cfg.key_path)?;
        let ears = connect_client(&keys, &cfg.relays).await?;
        let mut heard = ears.notifications();
        ears.subscribe(sealed_for(keys.public_key(), &[ORDER, SHIELDS])).await?;
        let mut next_look = Instant::now() + LOOK_EVERY;
        let mut next_relay_check = Instant::now() + Duration::from_secs(60);
        let mut last_shields_ms = self
            .shields_out
            .as_deref()
            .and_then(|out| std::fs::read_to_string(out).ok())
            .and_then(|text| parse_shield_readings(&text).ok())
            .map_or(0, |f| f.written_ms);
        let mut shields_told: HashSet<String> = HashSet::new();
        loop {
            match tokio::time::timeout_at(next_look, heard.next()).await {
                Ok(Some(ClientNotification::Event { event, .. })) => {
                    if event.tags.identifier().as_deref() == Some(SHIELDS) {
                        self.take_shields(&keys, &event, &mut last_shields_ms, &mut shields_told, tell);
                    } else if let Some(answer) = self.take(&cfg, &keys, &event) {
                        let words = format!("{}'s order: {answer}", printable(&answer.from));
                        tell(ANSWER, json!(answer), &words);
                    }
                }
                Ok(None) => break,
                Ok(Some(_)) | Err(_) => {}
            }
            if Instant::now() >= next_look {
                self.look(tell).await;
                self.poll_relay_maintenance(&mut relay_job, tell).await;
                if Instant::now() >= next_relay_check {
                    let connected = ears
                        .relays()
                        .await
                        .values()
                        .filter(|r| r.status() == nostr_sdk::prelude::RelayStatus::Connected)
                        .count();
                    self.spawn_relay_maintenance_if_due(&mut relay_job, connected < 2);
                    next_relay_check = Instant::now() + Duration::from_secs(60);
                }
                let is_same = CommsConfig::load(&self.config).map_or(true, |now| now.relays == cfg.relays);
                if self.try_crew().is_ok_and(|c| c.is_empty()) || !is_same {
                    break;
                }
                next_look = Instant::now() + LOOK_EVERY;
            }
        }
        if let Some(job) = relay_job {
            job.abort();
        }
        ears.shutdown().await;
        Ok(())
    }

    fn spawn_relay_maintenance_if_due(
        &self,
        slot: &mut Option<tokio::task::JoinHandle<Result<crate::RelayMaintenanceReport>>>,
        degraded_hint: bool,
    ) {
        if slot.is_some() {
            return;
        }
        let Ok(cfg) = CommsConfig::load(&self.config) else {
            return;
        };
        if !crate::relay_health::is_maintenance_due(&cfg, degraded_hint) {
            return;
        }
        let path = self.config.clone();
        *slot = Some(tokio::spawn(async move {
            crate::relay_health::maintain_relays(&path, false, degraded_hint).await
        }));
    }

    async fn poll_relay_maintenance(
        &self,
        slot: &mut Option<tokio::task::JoinHandle<Result<crate::RelayMaintenanceReport>>>,
        tell: &impl Fn(&str, Value, &str),
    ) {
        if !slot.as_ref().is_some_and(|h| h.is_finished()) {
            return;
        }
        let Some(handle) = slot.take() else {
            return;
        };
        match handle.await {
            Ok(Ok(rep)) if rep.changed => {
                let words = format!(
                    "updated managed comms relays to {} (removed: {}) and republished kind 10050",
                    rep.relays.join(", "),
                    rep.removed.join(", ")
                );
                tell("comms_relays_updated", json!(rep), &words);
            }
            Ok(Ok(_)) => {}
            Ok(Err(err)) => {
                let words = format!("automatic comms relay check failed: {err:#}");
                tell("comms_relays_check_error", json!({"error": format!("{err:#}")}), &words);
            }
            Err(_) => {}
        }
    }

    /// Validates and atomically writes a `ghost.shields.v1` snapshot pushed by an authorized co-pilot.
    fn take_shields(
        &self,
        keys: &Keys,
        event: &Event,
        last_written_ms: &mut u64,
        told: &mut HashSet<String>,
        tell: &impl Fn(&str, Value, &str),
    ) -> bool {
        let Some(out) = &self.shields_out else {
            return false;
        };
        let Ok(cfg) = CommsConfig::load(&self.config) else {
            return false;
        };
        let Ok(roster) = effective_ship_roster(&cfg, &self.roster) else {
            return false;
        };
        let Some((from, text)) = open(keys, &roster, event) else {
            return false;
        };
        let Ok(key) = parse_nostr_pubkey(&from.npub) else {
            return false;
        };
        let Some(pilot) = self.crew().into_iter().find(|viewer| viewer.key == key) else {
            return false;
        };
        let Ok(npub) = pubkey_to_npub(&key) else {
            return false;
        };
        let Ok(parsed) = parse_shield_readings(&text) else {
            return false;
        };
        let oldest_allowed = now_unix_ms().saturating_sub(SHIELDS_HOLDS_S * 1_000);
        if parsed.written_ms < oldest_allowed {
            return false;
        }
        let disk_ms = std::fs::read_to_string(out)
            .ok()
            .and_then(|existing| parse_shield_readings(&existing).ok())
            .map_or(0, |f| f.written_ms);
        let watermark = (*last_written_ms).max(disk_ms);
        if parsed.written_ms <= watermark {
            *last_written_ms = watermark;
            return false;
        }
        if let Some(parent) = out.parent()
            && !parent.as_os_str().is_empty()
            && let Err(err) = std::fs::create_dir_all(parent)
        {
            let words = format!("could not create directory for {}: {err}", out.display());
            tell("shields_write_error", json!({"from": pilot.alias, "error": err.to_string()}), &words);
            return false;
        }
        if let Err(err) = atomic_write_file(out, text.as_bytes()) {
            let words = format!("could not write shield readings to {}: {err}", out.display());
            tell("shields_write_error", json!({"from": pilot.alias, "error": err.to_string()}), &words);
            return false;
        }
        *last_written_ms = parsed.written_ms;
        if told.insert(npub) {
            let words = format!(
                "receiving shield readings from {} into {}",
                printable(&pilot.alias),
                out.display()
            );
            tell(
                "shields_received",
                json!({"from": pilot.alias, "written_ms": parsed.written_ms, "ships": parsed.ships.len()}),
                &words,
            );
        }
        true
    }

    /// Does what an order says. `None` for anything else: what somebody sent who may not fly, and an order that is not
    /// newer than the last one of the same co-pilot, such as one that a relay hands over again.
    fn take(&self, cfg: &CommsConfig, keys: &Keys, event: &Event) -> Option<Answer> {
        let live_cfg = CommsConfig::load(&self.config).unwrap_or_else(|_| cfg.clone());
        let roster = effective_ship_roster(&live_cfg, &self.roster).ok()?;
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
        let (text, needed, queue_next) = match given.order {
            Order::Fly(text) => {
                let needed = rights_for(&text)?;
                (text, needed, false)
            }
            Order::FlyNext(text) => {
                let needed = rights_for(&text)?;
                (text, needed, true)
            }
            Order::Step(step_input) => {
                let (mission_json, needed, _strict) = prepare_step_order(&step_input, given.at_ms)?;
                (mission_json, needed, false)
            }
            Order::Stop(id) => {
                let gone = take_off_stack(&self.stack, |entry| id.as_ref().is_none_or(|id| *id == entry.id))?;
                ensure!(id.is_none() || !gone.is_empty(), "no mission on the stack has this id");
                return Ok((None, gone));
            }
        };
        let lacks: Vec<&str> = needed.iter().filter(|r| !pilot.has(**r)).map(|r| r.as_str()).collect();
        ensure!(lacks.is_empty(), "it needs what the owner has not granted: {}", lacks.join(", "));

        let kind = if text.trim_start().starts_with('{') { "json" } else { "gmind" };
        let folder = self.missions.join(FOLDER).join(npub);
        let path = folder.join(format!("{}-{}.{kind}", sanitize_pack_name(&pilot.alias)?, given.at_ms));
        std::fs::create_dir_all(&folder)
            .and_then(|()| std::fs::write(&path, text))
            .with_context(|| format!("saving {}", path.display()))?;
        let _locked = lock_stack_file(&self.stack)?;
        let saved = SavedWork::load(&self.status)?;
        let (id, gone) = add_to_stack(
            &self.stack,
            &saved,
            NewMission { path, queue_next, ..NewMission::default() },
        )?;
        Ok((Some(id), gone))
    }
}

/// Returns `Some(reason)` when a co-pilot mission on `stack` may no longer stay, or `None` when it
/// is the owner's own mission or the co-pilot still holds all required rights.
fn lapse_reason(
    stack: &Path,
    entry: &StackFileEntry,
    is_seen: bool,
    viewers: &Result<Vec<Viewer>>,
) -> Option<String> {
    let npub = co_pilot_of(&entry.path)?;
    if !is_seen {
        return Some("not_seen".into());
    }
    let viewers = match viewers {
        Ok(list) => list,
        Err(err) => return Some(format!("config_unreadable: {err:#}")),
    };
    let is_theirs = |viewer: &&Viewer| pubkey_to_npub(&viewer.key).is_ok_and(|theirs| theirs == npub);
    let Some(pilot) = viewers.iter().find(is_theirs) else {
        return Some("not_in_crew".into());
    };
    if pilot.fly.is_none() {
        return Some("view_only".into());
    }
    let mission = match parse_mission_doc_file(&entry.file(stack), &entry.params) {
        Ok(doc) => doc,
        Err(err) => return Some(format!("mission_unreadable: {err:#}")),
    };
    let missing: Vec<&str> = mission
        .needed_rights()
        .into_iter()
        .filter(|right| !pilot.has(*right))
        .map(Right::as_str)
        .collect();
    if !missing.is_empty() {
        return Some(format!("missing_rights:{}", missing.join(",")));
    }
    None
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
    let _locked = lock_sibling_file(path).with_context(|| format!("locking {}", path.display()))?;
    let known = if path.exists() { std::fs::read_to_string(path)? } else { "{}".into() };
    let mut last: BTreeMap<String, u64> =
        serde_json::from_str(&known).with_context(|| format!("reading {}", path.display()))?;
    if last.get(npub).is_some_and(|last| at_ms <= *last) {
        return Ok(false);
    }
    let (now_ms, holds_ms) = (now_unix_ms(), ORDER_HOLDS_S * 1_000);
    ensure!(at_ms <= now_ms + holds_ms, "it was given {} min ahead of this clock", (at_ms - now_ms) / 60_000);
    last.insert(npub.to_owned(), at_ms);
    let bytes = serde_json::to_vec(&last)?;
    atomic_write_file(path, &bytes).with_context(|| format!("writing {}", path.display()))?;
    ensure!(at_ms + holds_ms >= now_ms, "it was given {} min ago", (now_ms - at_ms) / 60_000);
    Ok(true)
}

/// Minimum pacing between two consecutive replaceable `shields` events so each gets a strictly
/// newer `created_at` second on relays.
const SHIELDS_SEND_PACE: Duration = Duration::from_millis(1_100);

/// Persistent encrypted non-chat sender for `ghost.shields.v1` target shield readings.
pub struct ShieldSender {
    config: PathBuf,
    roster: PathBuf,
    targets: Vec<String>,
    post: Option<Post>,
    peers: Vec<(String, PublicKey)>,
    last_sent: Option<Instant>,
}

impl ShieldSender {
    pub fn new(config: PathBuf, roster: PathBuf, targets: Vec<String>) -> Result<Self> {
        ensure!(!targets.is_empty(), "name at least one recipient with --to");
        Ok(Self {
            config,
            roster,
            targets,
            post: None,
            peers: Vec::new(),
            last_sent: None,
        })
    }

    /// Validates `text` as `ghost.shields.v1` and pushes it to every configured recipient over a
    /// persistent relay connection (NIP-78 replaceable event, NIP-44 encrypted, outside chat limits).
    pub async fn send(&mut self, text: &str) -> Result<()> {
        parse_shield_readings(text)?;
        if let Some(prev) = self.last_sent {
            let elapsed = prev.elapsed();
            if elapsed < SHIELDS_SEND_PACE {
                tokio::time::sleep(SHIELDS_SEND_PACE - elapsed).await;
            }
        }
        if !self.post.as_ref().is_some_and(Post::is_fresh) {
            if let Some(old) = self.post.take() {
                old.close().await;
            }
            let cfg = CommsConfig::load(&self.config)?;
            let mut peers = Vec::with_capacity(self.targets.len());
            for name in &self.targets {
                let (alias, pk, _) = resolve_ship_peer(&cfg, &self.roster, name)?;
                peers.push((alias, pk));
            }
            let keys: Vec<PublicKey> = peers.iter().map(|(_, k)| *k).collect();
            self.post = Some(Post::open(&cfg, keys).await?);
            self.peers = peers;
        }
        let post = self.post.as_ref().expect("opened above");
        let mut errors = Vec::new();
        for (alias, key) in &self.peers {
            if let Err(err) = post.send(alias, key, SHIELDS, text).await {
                errors.push(format!("{alias}: {err:#}"));
            }
        }
        if !errors.is_empty() {
            if let Some(old) = self.post.take() {
                old.close().await;
            }
            bail!("{}", errors.join("; "));
        }
        self.last_sent = Some(Instant::now());
        Ok(())
    }

    pub async fn close(mut self) {
        if let Some(old) = self.post.take() {
            old.close().await;
        }
    }
}

/// Sends one `ghost.shields.v1` JSON payload to the named peers.
pub async fn send_shields(config: &Path, roster: &Path, to: &[String], text: &str) -> Result<()> {
    let mut sender = ShieldSender::new(config.to_path_buf(), roster.to_path_buf(), to.to_vec())?;
    let res = sender.send(text).await;
    sender.close().await;
    res
}

/// Reads newline-delimited `ghost.shields.v1` JSON snapshots from stdin until EOF, coalescing to
/// the latest line whenever snapshots arrive faster than [`SHIELDS_SEND_PACE`], and sends them over
/// one persistent relay connection.
pub async fn stream_shields_stdin(config: &Path, roster: &Path, to: &[String]) -> Result<()> {
    let mut sender = ShieldSender::new(config.to_path_buf(), roster.to_path_buf(), to.to_vec())?;
    let (tx, mut rx) = watch::channel::<Option<String>>(None);
    let reader = tokio::spawn(async move {
        let mut lines = BufReader::new(tokio::io::stdin()).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            let trimmed = line.trim();
            if !trimmed.is_empty() && tx.send(Some(trimmed.to_owned())).is_err() {
                break;
            }
        }
    });
    while rx.changed().await.is_ok() {
        let latest = rx.borrow_and_update().clone();
        if let Some(text) = latest
            && let Err(err) = sender.send(&text).await
        {
            eprintln!("gmind comms shields: send failed: {err:#}");
        }
    }
    let _ = reader.await;
    sender.close().await;
    Ok(())
}

/// Watches `file` for changes and pushes each new `ghost.shields.v1` payload over one persistent
/// relay connection.
pub async fn watch_shields_file(config: &Path, roster: &Path, to: &[String], file: &Path) -> Result<()> {
    let mut sender = ShieldSender::new(config.to_path_buf(), roster.to_path_buf(), to.to_vec())?;
    let mut last_sent_text: Option<String> = None;
    loop {
        if let Ok(text) = std::fs::read_to_string(file) {
            let trimmed = text.trim();
            if !trimmed.is_empty() && last_sent_text.as_deref() != Some(trimmed) {
                match sender.send(trimmed).await {
                    Ok(()) => last_sent_text = Some(trimmed.to_owned()),
                    Err(err) => eprintln!("gmind comms shields: send failed: {err:#}"),
                }
            }
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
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
                shields_out: Some(folder.join("shields.json")),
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
            (
                "fight settings need attack-player",
                serde_json::json!({
                    "format": 1,
                    "name": "Hunt Transit",
                    "allow": {"scopes": ["observe"], "actions": ["wait"]},
                    "when_attacked": "fight",
                    "max_death_chance": 1.0,
                    "steps": [{"do": "wait", "seconds": 1}]
                })
                .to_string(),
                &[Right::Fire],
                Some("has not granted: attack-player"),
            ),
            (
                "fight settings allowed with fire and attack-player",
                serde_json::json!({
                    "format": 1,
                    "name": "fight settings allowed with fire and attack-player",
                    "allow": {"scopes": ["observe"], "actions": ["wait"]},
                    "when_attacked": "fight",
                    "max_death_chance": 1.0,
                    "steps": [{"do": "wait", "seconds": 1}]
                })
                .to_string(),
                &[Right::Fire, Right::AttackPlayer],
                None,
            ),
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
                let is_told = gone.iter().all(|id| {
                    words.contains(id)
                        && record["took_off"].to_string().contains(id)
                        && record["reasons"][id].as_str().is_some_and(|r| !r.is_empty())
                });
                assert!(name == "copilot_ended" && is_told, "{tag}: {words} ({record})");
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
            // Even a 500 ms write/lock glitch (> WRITTEN_WITHIN) must not drop co-pilot missions.
            tokio::time::sleep(Duration::from_millis(500)).await;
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
        let roster = crate::load_roster(&crew.bob.roster).unwrap();
        let owner = roster.find_active_peer_by_alias("alice").unwrap();
        let record = |name: &str, id: &str, at_ms: u64| {
            let answer = Answer { from: "bob".into(), at_ms, flies: Some(id.into()), ..Answer::default() };
            json!({"v": 1, "kind": "decision", "name": name, "payload": answer}).to_string()
        };
        let report = [record("arbiter", "none", 5), record(ANSWER, "before", 4), record(ANSWER, "this", 5)].join("\n");
        for (from, at_ms, answered) in
            [(&crew.alice, 5, Some("this")), (&crew.alice, 4, Some("before")), (&crew.alice, 6, None), (&eve, 5, None)]
        {
            let event = seal(&from.keys(), &crew.bob.keys().public_key(), NOW, &report).unwrap();
            let answer = open(&crew.bob.keys(), &roster, &event)
                .filter(|(sender, _)| sender.npub == owner.npub)
                .and_then(|(_, records)| answer_in_records(&records, at_ms));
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

    #[tokio::test]
    async fn co_pilot_pushes_shield_readings_over_non_chat_replaceable_events() {
        let (_relay, url) = relay(LocalRelayBuilder::default).await;
        let crew = Crew::with(&url).await;
        let eve = Member::new(crew.dir.path(), "eve", &[&url]).await;
        crew.alice.knows(&[("bob", &crew.bob), ("eve", &eve)]);
        eve.knows(&[("Alice", &crew.alice)]);
        for member in [&crew.alice, &crew.bob, &eve] {
            member.publishes(&[], &[]).await;
        }
        let out_path = crew.cockpit.shields_out.clone().unwrap();
        assert!(!out_path.exists());

        let log = crew.cockpit.stack.with_file_name("watch.ndjson");
        let sink = LogSink::spawn(&log, "daemon").unwrap();
        let writes = sink.clone();
        let tell = move |name: &str, record: Value, _: &str| writes.write("decision", name, record);
        let takes = tokio::spawn(crew.cockpit.clone().take_orders(tell));
        tokio::time::sleep(Duration::from_millis(150)).await;

        let now = now_unix_ms();
        let first = json!({
            "schema": "ghost.shields.v1",
            "written_ms": now,
            "ships": [{
                "pilot_id": 42001,
                "ship": "Assembly #9E-D754",
                "item_id": null,
                "shield": "raised",
                "read_ms": now.saturating_sub(1_000),
                "power_until_ms": now + 3_600_000
            }]
        })
        .to_string();
        send_shields(&crew.bob.config, &crew.bob.roster, &["alice".into()], &first).await.unwrap();

        let arrived = async {
            while !out_path.exists() {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        };
        tokio::time::timeout(Duration::from_secs(5), arrived)
            .await
            .expect("shields.json written from authorized co-pilot");
        assert_eq!(std::fs::read_to_string(&out_path).unwrap(), first);

        // Unauthorized peer (eve) cannot overwrite shields.json.
        let spoof = json!({
            "schema": "ghost.shields.v1",
            "written_ms": now + 5_000,
            "ships": []
        })
        .to_string();
        send_shields(&eve.config, &eve.roster, &["alice".into()], &spoof).await.unwrap();
        tokio::time::sleep(Duration::from_millis(250)).await;
        assert_eq!(std::fs::read_to_string(&out_path).unwrap(), first);

        // Older written_ms from bob (even after reconnect watermark reset) and snapshots older than SHIELDS_HOLDS_S are ignored.
        let older = json!({"schema": "ghost.shields.v1", "written_ms": now - 100, "ships": []}).to_string();
        let mut last = 0u64;
        let mut told = HashSet::new();
        let old_ev = crate::ship::seal(&crew.bob.keys(), &crew.alice.keys().public_key(), SHIELDS, &older).unwrap();
        assert_eq!(old_ev.kind, crate::ship::REPORT);
        assert_eq!(old_ev.tags.identifier().as_deref(), Some(SHIELDS));
        assert!(!crew.cockpit.take_shields(&crew.alice.keys(), &old_ev, &mut last, &mut told, &|_, _, _| {}));

        let stale = json!({"schema": "ghost.shields.v1", "written_ms": now.saturating_sub(200_000), "ships": []}).to_string();
        let stale_ev = crate::ship::seal(&crew.bob.keys(), &crew.alice.keys().public_key(), SHIELDS, &stale).unwrap();
        assert!(!crew.cockpit.take_shields(&crew.alice.keys(), &stale_ev, &mut 0u64, &mut told, &|_, _, _| {}));

        let newer = json!({
            "schema": "ghost.shields.v1",
            "written_ms": now + 2_000,
            "ships": [{
                "pilot_id": 42001,
                "ship": "Assembly #9E-D754",
                "item_id": null,
                "shield": "lowered",
                "read_ms": now + 1_900,
                "power_until_ms": now + 3_600_000
            }]
        })
        .to_string();
        let new_ev = crate::ship::seal(&crew.bob.keys(), &crew.alice.keys().public_key(), SHIELDS, &newer).unwrap();
        assert!(crew.cockpit.take_shields(&crew.alice.keys(), &new_ev, &mut last, &mut told, &|_, _, _| {}));
        assert_eq!(std::fs::read_to_string(&out_path).unwrap(), newer);

        takes.abort();
        sink.flush();
    }

    #[test]
    fn single_step_order_enforces_rights_allows_live_ids_and_rejects_raw_calls() {
        let dir = tempfile::tempdir().unwrap();
        let stack = dir.path().join("stack.toml");
        let status = dir.path().join("status.json");
        let missions = dir.path().join("missions");
        let cockpit = Cockpit {
            config: dir.path().join("comms.toml"),
            roster: dir.path().join("roster.toml"),
            stack: stack.clone(),
            status,
            missions,
            shields_out: None,
            is_seen: true,
        };
        let key = Keys::generate().public_key();
        let npub = pubkey_to_npub(&key).unwrap();
        let pilot = |rights: Vec<Right>| Viewer {
            alias: "pilot".into(),
            key,
            until_s: u64::MAX,
            fly: Some(rights),
        };

        // 1. Live numeric module_id on set_module_online is accepted via Order::Step with no extra rights.
        let step_id = r#"{"do": "set_module_online", "module": 700001, "online": false}"#;
        let (_, _, strict) = prepare_step_order(step_id, 100).unwrap();
        assert!(!strict, "numeric module_id should route via Order::Step");
        let (flies, _) = cockpit
            .carry_out(&pilot(vec![]), &npub, Given { at_ms: 100, order: Order::Step(step_id.into()) })
            .unwrap();
        assert_eq!(flies.as_deref(), Some("step-set_module_online-100"));

        // 2. can_put requires Right::Jettison: refused without it, accepted with it (and passes strict lint).
        let can_put = r#"{"do": "can_put", "items": {"Water": 500}}"#;
        let (_, _, strict) = prepare_step_order(can_put, 200).unwrap();
        assert!(strict, "portable can_put should route via Order::Fly for backwards compatibility");
        let denied = cockpit
            .carry_out(&pilot(vec![]), &npub, Given { at_ms: 200, order: Order::Step(can_put.into()) })
            .unwrap_err()
            .to_string();
        assert!(denied.contains("jettison"), "{denied}");
        let (flies, _) = cockpit
            .carry_out(&pilot(vec![Right::Jettison]), &npub, Given { at_ms: 201, order: Order::Step(can_put.into()) })
            .unwrap();
        assert_eq!(flies.as_deref(), Some("step-can_put-201"));

        // 3. board_ship, detach_section, and merge_section require Right::OtherShips.
        let board = r#"{"do": "board_ship", "target": "9000000000000000001"}"#;
        let denied = cockpit
            .carry_out(&pilot(vec![]), &npub, Given { at_ms: 300, order: Order::Step(board.into()) })
            .unwrap_err()
            .to_string();
        assert!(denied.contains("other-ships"), "{denied}");
        assert!(cockpit
            .carry_out(&pilot(vec![Right::OtherShips]), &npub, Given { at_ms: 301, order: Order::Step(board.into()) })
            .is_ok());

        let detach = r#"{"do": "detach_section", "section_id": 200, "connector_id": 2, "expected_sections_leaving": 1}"#;
        let denied = cockpit
            .carry_out(&pilot(vec![]), &npub, Given { at_ms: 310, order: Order::Step(detach.into()) })
            .unwrap_err()
            .to_string();
        assert!(denied.contains("other-ships"), "{denied}");
        assert!(cockpit
            .carry_out(&pilot(vec![Right::OtherShips]), &npub, Given { at_ms: 311, order: Order::Step(detach.into()) })
            .is_ok());

        let merge = r#"{"do": "merge_section"}"#;
        let denied = cockpit
            .carry_out(&pilot(vec![]), &npub, Given { at_ms: 320, order: Order::Step(merge.into()) })
            .unwrap_err()
            .to_string();
        assert!(denied.contains("other-ships"), "{denied}");
        assert!(cockpit
            .carry_out(&pilot(vec![Right::OtherShips]), &npub, Given { at_ms: 321, order: Order::Step(merge.into()) })
            .is_ok());

        let move_cargo = r#"{"do": "move_cargo", "type": "Thruster", "container_id": 802}"#;
        let denied = cockpit
            .carry_out(&pilot(vec![]), &npub, Given { at_ms: 330, order: Order::Step(move_cargo.into()) })
            .unwrap_err()
            .to_string();
        assert!(denied.contains("jettison"), "{denied}");
        assert!(cockpit
            .carry_out(&pilot(vec![Right::Jettison]), &npub, Given { at_ms: 331, order: Order::Step(move_cargo.into()) })
            .is_ok());

        // 4. Raw call steps and multi-step payloads are still strictly refused.
        let raw = r#"{"do": "call", "command": "jettison", "arguments": {}}"#;
        assert!(prepare_step_order(raw, 400).is_err());
        let two = r#"[{"do": "undock"}, {"do": "refuel"}]"#;
        assert!(prepare_step_order(two, 401).is_err());
    }

    #[test]
    fn outcome_in_records_matches_goal_id_and_ignores_stale_records() {
        let stale = json!({"kind": "decision", "name": "mission_done", "ts_ms": 1_000, "seq": 1, "payload": {"goal_id": "g1"}});
        let done = json!({"kind": "decision", "name": "mission_done", "ts_ms": 20_500, "seq": 2, "payload": {"goal_id": "g1", "steps": 1}});
        let failed = json!({"kind": "decision", "name": "goal_failed", "ts_ms": 21_000, "seq": 3, "payload": {"goal_id": "g2", "error": "no can in reach"}});
        let records = format!("{stale}\n{done}\n{failed}");
        assert!(outcome_in_records(&stale.to_string(), "g1", 20_000).is_none());
        let r1 = outcome_in_records(&records, "g1", 20_000).unwrap();
        assert!(r1.completed && r1.error.is_none());
        let r2 = outcome_in_records(&records, "g2", 20_000).unwrap();
        assert!(!r2.completed && r2.error.as_deref() == Some("no can in reach"));
    }

    #[tokio::test]
    async fn zero_roster_share_and_copilot_work_for_chain_joined_members_and_direct_keys() {
        use crate::tribe::tests::{Tribe, agent, joins, proof, takes_in};

        // 1. Chain-joined members (empty roster.toml) can share by name, "(tribe)", npub, or 64-char hex,
        //    accept orders in Cockpit, and unshare cleanly.
        let tribe = Tribe::of(&["Alice", "Bob"], &["ws://127.0.0.1:1"]).await;
        let [alice, bob] = &tribe.people[..] else { unreachable!() };
        joins(alice, 1, &[]).await;
        let bobs = proof(2, 50, vec![agent(bob)]);
        assert_eq!(takes_in(alice, &[&bobs]).await, 1);

        let folder = tribe.dir.path().join("cockpit");
        std::fs::create_dir_all(&folder).unwrap();
        let cockpit = Cockpit {
            config: alice.config.clone(),
            roster: alice.roster.clone(),
            stack: folder.join("stack.toml"),
            status: folder.join("status.json"),
            missions: folder.join("missions"),
            shields_out: None,
            is_seen: true,
        };
        let bob_hex = bob.keys().public_key().to_hex();
        for selector in ["bob", "Bob (tribe)", &bob.npub, &bob_hex] {
            share_ship(&alice.config, &alice.roster, selector, 1, Some(vec![])).unwrap();
            let viewers = ship_viewers(&alice.config, &alice.roster).unwrap();
            assert_eq!(viewers.len(), 1, "{selector}: {viewers:?}");
            assert_eq!(viewers[0].alias, "Bob (tribe)");
            unshare_ship(&alice.config, &alice.roster, selector).unwrap();
            assert!(ship_viewers(&alice.config, &alice.roster).unwrap().is_empty());
        }

        share_ship(&alice.config, &alice.roster, "bob", 1, Some(vec![])).unwrap();
        let given = Given { at_ms: now_unix_ms(), order: Order::Fly(mission("chain-fly", wait())) };
        let event = crate::ship::seal(&bob.keys(), &alice.keys().public_key(), ORDER, &serde_json::to_string(&given).unwrap()).unwrap();
        let ans = cockpit.take(&CommsConfig::load(&alice.config).unwrap(), &alice.keys(), &event).unwrap();
        assert_eq!(ans.flies.as_deref(), Some("chain-fly"));
        unshare_ship(&alice.config, &alice.roster, "bob").unwrap();

        // 2. Direct npub / 64-char hex share works even with empty roster.toml and empty members.json,
        //    is accepted by Cockpit, and is immediately blocked when revoked in roster.toml.
        let fc = Member::new(tribe.dir.path(), "fc", &["ws://127.0.0.1:1"]).await;
        let fc_hex = fc.keys().public_key().to_hex();
        for selector in [&fc.npub, &fc_hex] {
            share_ship(&alice.config, &alice.roster, selector, 1, Some(vec![])).unwrap();
            let viewers = ship_viewers(&alice.config, &alice.roster).unwrap();
            assert_eq!(viewers.len(), 1, "{selector}: {viewers:?}");
            assert_eq!(viewers[0].key, fc.keys().public_key());
            unshare_ship(&alice.config, &alice.roster, selector).unwrap();
            assert!(ship_viewers(&alice.config, &alice.roster).unwrap().is_empty());
        }

        share_ship(&alice.config, &alice.roster, &fc.npub, 1, Some(vec![])).unwrap();
        let given_fc = Given { at_ms: now_unix_ms() + 1_000, order: Order::Fly(mission("direct-fly", wait())) };
        let event_fc = crate::ship::seal(&fc.keys(), &alice.keys().public_key(), ORDER, &serde_json::to_string(&given_fc).unwrap()).unwrap();
        let ans_fc = cockpit.take(&CommsConfig::load(&alice.config).unwrap(), &alice.keys(), &event_fc).unwrap();
        assert_eq!(ans_fc.flies.as_deref(), Some("direct-fly"));

        // Revoking the direct key in roster.toml immediately drops ship_viewers and blocks Cockpit::take.
        let mut roster = gmind_mission::TribeRoster::default();
        roster.peers.push(gmind_mission::PeerEntry {
            alias: "fc".into(),
            npub: fc.npub.clone(),
            kind: gmind_mission::PeerKind::Agent,
            revoked: true,
            outside_room: false,
        });
        gmind_mission::save_roster_to(&alice.roster, &roster).unwrap();
        assert!(ship_viewers(&alice.config, &alice.roster).unwrap().is_empty());
        let given_after = Given { at_ms: now_unix_ms() + 2_000, order: Order::Fly(mission("revoked-fly", wait())) };
        let event_after = crate::ship::seal(&fc.keys(), &alice.keys().public_key(), ORDER, &serde_json::to_string(&given_after).unwrap()).unwrap();
        assert!(cockpit.take(&CommsConfig::load(&alice.config).unwrap(), &alice.keys(), &event_after).is_none());
        assert!(share_ship(&alice.config, &alice.roster, &fc.npub, 1, None).is_err());
    }
}

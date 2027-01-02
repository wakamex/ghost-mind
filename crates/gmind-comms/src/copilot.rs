//! A co-pilot: somebody on the roster whose missions the owner's daemon flies without asking the owner.
//!
//! The owner grants that in `[[shares]]` of the local `comms.toml`, for a time, and ends it there. An order holds a
//! mission or takes missions off, and all that it changes is the stack of the daemon. The mission has to pass the strict
//! lint and may do only what was granted. The daemon flies it like any other: by the owner's overlay, and with an eye on
//! danger and escapes of its own, for which it needs no relay.

use crate::config::{CommsConfig, now_unix_ms, now_unix_secs};
use crate::ship::{
    NOW, ORDER, ORDER_HOLDS_S, Post, SHIELDS, SHIELDS_HOLDS_S, Viewer, effective_ship_roster, open, resolve_ship_peer,
    sealed_for, ship_viewers,
};
use crate::{ClientGuard, connect_client, load_nostr_keys, parse_nostr_pubkey, pubkey_to_npub};
use anyhow::{Context, Result, bail, ensure};
use gmind_mission::ghost_world::{atomic_write_file, lock_sibling_file};
use gmind_mission::{
    ClaimMode, FlyOptions, HeartbeatStatus, LintOptions, NewMission, OrderOutcome, Right,
    SEE_TOPICS, SavedWork, ScriptIpcPaths, ScriptRequest, ScriptResponse, ScriptTransport,
    StackFile, StackFileEntry, add_to_stack, lint_live_order_steps, lint_mission, load_stack_file,
    lock_stack_file, parse_kept_mission_file, parse_mission_doc_str, parse_shield_readings,
    printable, sanitize_pack_name, single_step_mission_json, take_off_stack,
};
use nostr::prelude::{Event, Keys, PublicKey};
use nostr_sdk::prelude::{ClientNotification, RelayStatus, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::sync::{Mutex, watch};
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
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[allow(clippy::large_enum_variant)]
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
    /// A typed script request (`fly`, `poll`, `heartbeat`, `release`, `see`) from a remote
    /// `gmind run SCRIPT --ship NAME` process. Only typed steps and queries cross comms; Python
    /// code never runs on the ship's machine.
    Script(ScriptRequest),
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
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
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
    /// Structured response to an [`Order::Script`] request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub script_response: Option<ScriptResponse>,
    /// Non-blocking lint or preflight warnings surfaced for the order (for example `unshaded_end`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

impl fmt::Display for Answer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let flies = self.flies.iter().map(|id| format!("\"{id}\" is on the stack"));
        let off = (!self.took_off.is_empty()).then(|| format!("off the stack: {}", self.took_off.join(", ")));
        let refused = self.refused.iter().map(|why| format!("refused: {why}"));
        let script = self.script_response.as_ref().map(|r| match r {
            ScriptResponse::Accepted { order_id, .. } => format!("script order \"{order_id}\" accepted"),
            ScriptResponse::Pending { order_id, .. } => format!("script order \"{order_id}\" in flight"),
            ScriptResponse::Queued { holder } => format!("script order queued behind \"{holder}\""),
            ScriptResponse::Outcome { outcome, .. } => {
                format!("script order \"{}\" {}", outcome.order_id, outcome.state.as_str())
            }
            ScriptResponse::Switching { order_id, until_ms, .. } => {
                format!("script order \"{order_id}\" switching until {until_ms}")
            }
            ScriptResponse::SafePointOk { switch_requested, .. } => {
                if *switch_requested {
                    "script safe point: switch requested".to_owned()
                } else {
                    "script safe point ok".to_owned()
                }
            }
            ScriptResponse::HeartbeatOk { .. } => "script heartbeat ok".to_owned(),
            ScriptResponse::ProgressOk { .. } => "script progress recorded".to_owned(),
            ScriptResponse::StuckAck { reason, safe_action } => {
                format!("script stuck ({safe_action}): {reason}")
            }
            ScriptResponse::Released => "script claim released".to_owned(),
            ScriptResponse::Seen { .. } => "script see answered".to_owned(),
            ScriptResponse::Evicted { reason } => format!("script evicted: {reason}"),
            ScriptResponse::Error { reason, text } => format!("script error ({reason}): {text}"),
        });
        let warnings = (!self.warnings.is_empty())
            .then(|| format!("warnings: {}", self.warnings.join("; ")));
        let parts: Vec<String> = flies.chain(off).chain(refused).chain(script).chain(warnings).collect();
        // Either side reads what the other has written.
        f.write_str(&if parts.is_empty() { "the stack was empty".into() } else { printable(&parts.join("; ")) })
    }
}

fn format_lint_warnings(report: &gmind_mission::LintReport) -> Vec<String> {
    report
        .diagnostics
        .iter()
        .filter(|d| d.severity == gmind_mission::Severity::Warning)
        .map(|d| format!("[{}] {}", d.code, d.message))
        .collect()
}

#[cfg(test)]
fn rights_for(text: &str) -> Result<Vec<Right>> {
    Ok(rights_and_warnings_for(text, &gmind_mission::LocalOverlay::default())?.0)
}

/// What the mission in this text needs of the ship's owner besides leave to fly, plus any lint
/// warnings (such as `unshaded_end`). One that no co-pilot can fly is an error.
fn rights_and_warnings_for(
    text: &str,
    overlay: &gmind_mission::LocalOverlay,
) -> Result<(Vec<Right>, Vec<String>)> {
    let mission = parse_mission_doc_str(text)?;
    let report = lint_mission(&mission, LintOptions { strict: true });
    let warnings = format_lint_warnings(&report);
    report.refuse_errors()?;
    Ok((mission.needed_rights_for_overlay(overlay), warnings))
}

/// Validates one single-step order and returns its canonical mission JSON, required rights,
/// whether it passes full strict mission lint, and any non-blocking lint warnings.
fn prepare_step_order(
    step_input: &str,
    at_ms: u64,
    overlay: &gmind_mission::LocalOverlay,
) -> Result<(String, Vec<Right>, bool, Vec<String>)> {
    let (preview_json, _) = single_step_mission_json(step_input, None)?;
    let preview = parse_mission_doc_str(&preview_json)?;
    let action = preview.steps[0].step.action().to_owned();
    let unique_name = format!("step-{action}-{at_ms}");
    let (mission_json, passes_strict) = single_step_mission_json(step_input, Some(&unique_name))?;
    let mission = parse_mission_doc_str(&mission_json)?;
    let report = lint_mission(&mission, LintOptions { strict: true });
    let warnings = format_lint_warnings(&report);
    Ok((mission_json, mission.needed_rights_for_overlay(overlay), passes_strict, warnings))
}

struct EarsLink {
    epoch: u64,
    cfg_relays: Vec<String>,
    keys: Keys,
    client: ClientGuard,
}

struct PostLink {
    epoch: u64,
    cfg_relays: Vec<String>,
    pubkey: PublicKey,
    post: Arc<Post>,
}

#[derive(Default)]
struct OrderLink {
    next_epoch: u64,
    ears: Option<EarsLink>,
    post: Option<PostLink>,
    last_at_ms: u64,
    /// Last `created_at` Unix second stamped per recipient so rapid or concurrent replaceable `order`
    /// events strictly advance `created_at` instead of colliding on NIP-33 tie-breaking.
    last_created_at: HashMap<PublicKey, u64>,
}

/// Persistent relay link for giving co-pilot orders to one or more shared ships.
///
/// Holds one listening client and one `Post`, picks up roster or config changes and stale relay lists
/// (`Post::is_fresh`) without a restart, and reconnects automatically after a lost connection.
/// Multiple orders (including concurrent orders to different ships) share the same connections and
/// each receives only its own answer.
pub struct OrderSender {
    config: PathBuf,
    roster: PathBuf,
    state: Arc<Mutex<OrderLink>>,
}

impl OrderSender {
    /// Creates a new `OrderSender` that reads `config` and `roster` and opens relay connections on first use.
    pub fn new(config: PathBuf, roster: PathBuf) -> Self {
        Self {
            config,
            roster,
            state: Arc::new(Mutex::new(OrderLink::default())),
        }
    }

    async fn next_at_ms(&self) -> u64 {
        let mut link = self.state.lock().await;
        let now = now_unix_ms();
        let next = now.max(link.last_at_ms.saturating_add(1));
        link.last_at_ms = next;
        next
    }

    async fn invalidate_ears(&self, epoch: u64) {
        let mut link = self.state.lock().await;
        if link.ears.as_ref().is_some_and(|e| e.epoch == epoch) {
            link.ears.take();
        }
    }

    async fn invalidate_post(&self, epoch: u64) {
        let mut link = self.state.lock().await;
        if link.post.as_ref().is_some_and(|p| p.epoch == epoch) {
            link.post.take();
        }
    }

    /// Gives an order to the ship of somebody who lets us fly it, and returns what came of it.
    pub async fn order(&self, name: &str, order: Order) -> Result<Answer> {
        Ok(self.order_waiting(name, order, None).await?.0)
    }

    /// Gives an order to a shared ship and, when `wait` is `Some(timeout)`, waits on the same relay subscription
    /// until the remote daemon reports `mission_done` or `goal_failed` for the queued goal.
    pub async fn order_waiting(
        &self,
        name: &str,
        order: Order,
        wait: Option<Duration>,
    ) -> Result<(Answer, Option<StepResult>)> {
        let at_ms = self.next_at_ms().await;
        let default_overlay = gmind_mission::LocalOverlay::default();
        let pre_warnings = match &order {
            Order::Fly(text) | Order::FlyNext(text) => rights_and_warnings_for(text, &default_overlay)?.1,
            Order::Step(step_input) => prepare_step_order(step_input, at_ms, &default_overlay)?.3,
            Order::Stop(_) => Vec::new(),
            Order::Script(req) => {
                validate_remote_script_request(req)?;
                Vec::new()
            }
        };
        for warn in &pre_warnings {
            eprintln!("warning: {}", printable(warn));
        }
        self.send_given_waiting(name, Given { at_ms, order }, wait).await
    }

    async fn send_given_waiting(
        &self,
        name: &str,
        given: Given,
        wait: Option<Duration>,
    ) -> Result<(Answer, Option<StepResult>)> {
        let (owner_alias, theirs, keys, eff_roster, ears_gen, mut heard, post_gen, post, at_s) = {
            let mut link = self.state.lock().await;
            let cfg = CommsConfig::load(&self.config)?;
            let keys = load_nostr_keys(&cfg.key_path)?;
            let (owner_alias, theirs, _) = resolve_ship_peer(&cfg, &self.roster, name)?;
            let owner_npub = pubkey_to_npub(&theirs)?;
            let mut eff_roster = effective_ship_roster(&cfg, &self.roster)?;
            if eff_roster
                .active_peers()
                .all(|peer| parse_nostr_pubkey(&peer.npub).ok() != Some(theirs))
            {
                eff_roster.peers.push(gmind_mission::PeerEntry {
                    alias: owner_alias.clone(),
                    npub: owner_npub,
                    kind: gmind_mission::PeerKind::Agent,
                    revoked: false,
                    outside_room: true,
                });
            }

            let ears_ok = match link.ears.as_ref() {
                Some(e) if e.cfg_relays == cfg.relays && e.keys.public_key() == keys.public_key() => {
                    let relays = e.client.relays().await;
                    !relays.is_empty()
                        && relays
                            .values()
                            .any(|r| matches!(r.status(), RelayStatus::Connected | RelayStatus::Connecting))
                }
                _ => false,
            };
            if !ears_ok {
                link.ears.take();
                let ears = connect_client(&keys, &cfg.relays).await?;
                ears.subscribe(sealed_for(keys.public_key(), &[NOW]))
                    .await
                    .context("listening for reports of the ship")?;
                link.next_epoch = link.next_epoch.wrapping_add(1);
                link.ears = Some(EarsLink {
                    epoch: link.next_epoch,
                    cfg_relays: cfg.relays.clone(),
                    keys: keys.clone(),
                    client: ears,
                });
            }

            let post_ok = link.post.as_ref().is_some_and(|p| {
                p.cfg_relays == cfg.relays
                    && p.pubkey == keys.public_key()
                    && p.post.is_fresh()
                    && p.post.has_recipient(&theirs)
            });
            if !post_ok {
                let mut receivers = BTreeSet::new();
                receivers.insert(theirs);
                if let Some(old) = link.post.as_ref()
                    && old.cfg_relays == cfg.relays
                    && old.pubkey == keys.public_key()
                    && old.post.is_fresh()
                {
                    receivers.extend(old.post.recipients());
                }
                let receivers: Vec<PublicKey> = receivers.into_iter().collect();
                if let Some(old) = link.post.take()
                    && let Ok(post) = Arc::try_unwrap(old.post)
                {
                    post.close().await;
                }
                let post = Arc::new(Post::open(&cfg, receivers).await?);
                link.next_epoch = link.next_epoch.wrapping_add(1);
                link.post = Some(PostLink {
                    epoch: link.next_epoch,
                    cfg_relays: cfg.relays.clone(),
                    pubkey: keys.public_key(),
                    post,
                });
            }

            let entry = link.last_created_at.entry(theirs).or_insert(0);
            let at_s = now_unix_secs().max(entry.saturating_add(1));
            *entry = at_s;

            let ears_ref = link.ears.as_ref().expect("opened above");
            let post_ref = link.post.as_ref().expect("opened above");
            (
                owner_alias,
                theirs,
                ears_ref.keys.clone(),
                eff_roster,
                ears_ref.epoch,
                ears_ref.client.notifications(),
                post_ref.epoch,
                Arc::clone(&post_ref.post),
                at_s,
            )
        };

        let payload = serde_json::to_string(&given)?;
        if let Err(why) = post.send_bounded(&owner_alias, &theirs, ORDER, &payload, at_s, None).await {
            self.invalidate_post(post_gen).await;
            return Err(why);
        }

        let mut last_records: Option<String> = None;
        let answered = async {
            while let Some(notification) = heard.next().await {
                if matches!(notification, ClientNotification::Shutdown) {
                    return (None, true);
                }
                let ClientNotification::Event { event, .. } = notification else { continue };
                let Some((from, records)) = open(&keys, &eff_roster, &event) else { continue };
                if parse_nostr_pubkey(&from.npub).ok() != Some(theirs) {
                    continue;
                }
                if let Some(answer) = answer_in_records(&records, given.at_ms) {
                    last_records = Some(records);
                    return (Some(answer), false);
                }
            }
            (None, true)
        };
        let (answer, stream_ended) = tokio::time::timeout(ANSWERED_WITHIN, answered)
            .await
            .unwrap_or((None, false));
        if stream_ended {
            self.invalidate_ears(ears_gen).await;
        }
        let Some(answer) = answer else {
            bail!(
                "the relays of {} have the order, but no answer came within {} s: `gmind daemon run --log FILE` may be off \
                 there, or you may not fly the ship. The order lapses {} min after it was given",
                owner_alias,
                ANSWERED_WITHIN.as_secs(),
                ORDER_HOLDS_S / 60
            );
        };

        let outcome = if let (Some(wait_for), None, Some(goal_id)) = (wait, &answer.refused, &answer.flies) {
            if let Some(found) = last_records.as_deref().and_then(|rec| outcome_in_records(rec, goal_id, given.at_ms)) {
                Some(found)
            } else {
                let waited = async {
                    while let Some(notification) = heard.next().await {
                        if matches!(notification, ClientNotification::Shutdown) {
                            return (None, true);
                        }
                        let ClientNotification::Event { event, .. } = notification else { continue };
                        let Some((from, records)) = open(&keys, &eff_roster, &event) else { continue };
                        if parse_nostr_pubkey(&from.npub).ok() != Some(theirs) {
                            continue;
                        }
                        if let Some(found) = outcome_in_records(&records, goal_id, given.at_ms) {
                            return (Some(found), false);
                        }
                    }
                    (None, true)
                };
                let (found, stream_ended) = tokio::time::timeout(wait_for, waited)
                    .await
                    .unwrap_or((None, false));
                if stream_ended {
                    self.invalidate_ears(ears_gen).await;
                }
                if found.is_none() {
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

        Ok((answer, outcome))
    }

    /// Shuts down the listening client and the post cleanly.
    pub async fn close(self) {
        let (ears, post) = {
            let mut link = self.state.lock().await;
            (link.ears.take(), link.post.take())
        };
        if let Some(ears) = ears {
            ears.client.shutdown().await;
        }
        if let Some(post_link) = post
            && let Ok(post) = Arc::try_unwrap(post_link.post)
        {
            post.close().await;
        }
    }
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
    let sender = OrderSender::new(config.to_path_buf(), roster.to_path_buf());
    let res = sender.order_waiting(name, order, wait).await;
    sender.close().await;
    res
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
    let (mission_json, _rights, passes_strict, pre_warnings) =
        prepare_step_order(step_input, at_ms, &gmind_mission::LocalOverlay::default())?;
    for warn in &pre_warnings {
        eprintln!("warning: {}", printable(warn));
    }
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
    let sender = OrderSender::new(config.to_path_buf(), roster.to_path_buf());
    let res = sender.send_given_waiting(name, given, wait).await;
    sender.close().await;
    res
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

/// Last successfully loaded [`gmind_mission::LocalOverlay`] shared by [`Cockpit`] across checks so
/// a corrupt `overlay.toml` keeps the same last-good settings as the daemon instead of revoking
/// accepted missions.
#[derive(Debug, Clone, Default)]
pub struct OverlayCache(std::sync::Arc<std::sync::Mutex<Option<gmind_mission::LocalOverlay>>>);

impl OverlayCache {
    pub fn seeded(overlay: gmind_mission::LocalOverlay) -> Self {
        Self(std::sync::Arc::new(std::sync::Mutex::new(Some(overlay))))
    }

    fn get(&self) -> Option<gmind_mission::LocalOverlay> {
        self.0.lock().ok().and_then(|guard| guard.clone())
    }

    fn store(&self, overlay: gmind_mission::LocalOverlay) {
        if let Ok(mut guard) = self.0.lock() {
            *guard = Some(overlay);
        }
    }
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
    /// Optional path to the owner's local `overlay.toml` (supplies standing `when_attacked` and
    /// `fight_risk_rights_above` for rights checks; falls back to `LocalOverlay::default()` when
    /// `None` or absent).
    pub overlay: Option<PathBuf>,
    /// Last successfully loaded overlay kept in sync with the daemon so a broken `overlay.toml`
    /// keeps judging by the last good settings instead of taking accepted missions off the stack.
    pub overlay_cache: OverlayCache,
    /// Where validated `ghost.shields.v1` readings pushed by co-pilots are atomically written.
    pub shields_out: Option<PathBuf>,
    /// Whether the daemon writes a log. Without one nobody sees the ship, and nobody flies one that they cannot see.
    pub is_seen: bool,
}

impl Cockpit {
    /// Loads the owner's local overlay using the same sibling-preserving parser and fuel mission
    /// validation as the daemon's `reload_files`. Updates `overlay_cache` on every good read (and
    /// when the file is absent); when `overlay.toml` fails to parse or validate, keeps the last
    /// good overlay if one was ever loaded, and propagates the error only when no good overlay has
    /// been seen yet.
    fn resolve_overlay(&self) -> Result<gmind_mission::LocalOverlay> {
        let Some(path) = self.overlay.as_deref() else {
            return Ok(gmind_mission::LocalOverlay::default());
        };
        if !path.exists() {
            let default = gmind_mission::LocalOverlay::default();
            self.overlay_cache.store(default.clone());
            return Ok(default);
        }
        match gmind_mission::overlay::load_overlay_preserving_never_attack(path, &[])
            .and_then(|(ov, _never_err)| ov.fuel.validate_missions().map(|()| ov))
        {
            Ok(ov) => {
                self.overlay_cache.store(ov.clone());
                Ok(ov)
            }
            Err(err) => {
                if let Some(cached) = self.overlay_cache.get() {
                    Ok(cached)
                } else {
                    Err(err)
                }
            }
        }
    }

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

    /// Takes the missions of co-pilots off the stack (and evicts any active remote script claim
    /// or orders in `daemon_state.json`) that they may no longer fly. `tell` gets a record of that
    /// for the daemon's log, by its name, and the same in words.
    pub async fn take_off_lapsed(&self, tell: &impl Fn(&str, Value, &str)) -> Result<()> {
        const ERROR_RETRIES: usize = 5;
        let state_path = self.status.with_file_name("daemon_state.json");
        let stack_opt = load_stack_file(&self.stack).ok();
        let state_opt = gmind_mission::ArbiterState::load(&state_path).ok();
        if stack_opt.is_none() && state_opt.is_none() {
            return Ok(());
        }
        let check_stack = |stack: Option<&StackFile>,
                           viewers: &Result<Vec<Viewer>>,
                           overlay: &Result<gmind_mission::LocalOverlay>|
         -> Vec<(String, String)> {
            stack
                .map(|s| {
                    s.missions
                        .iter()
                        .filter_map(|entry| {
                            lapse_reason(&self.stack, entry, self.is_seen, viewers, overlay)
                                .map(|why| (entry.id.clone(), why))
                        })
                        .collect()
                })
                .unwrap_or_default()
        };
        let check_scripts =
            |state: Option<&gmind_mission::ArbiterState>, viewers: &Result<Vec<Viewer>>| -> BTreeMap<String, String> {
                state
                    .map(|st| lapsed_remote_script_npubs(st, self.is_seen, viewers))
                    .unwrap_or_default()
            };
        let initial_viewers = ship_viewers(&self.config, &self.roster);
        let initial_overlay = self.resolve_overlay();
        if check_stack(stack_opt.as_ref(), &initial_viewers, &initial_overlay).is_empty()
            && check_scripts(state_opt.as_ref(), &initial_viewers).is_empty()
        {
            return Ok(());
        }
        // Settings or mission files being written or momentarily locked (e.g. on Windows) can look
        // empty or unreadable. Wait briefly once on any apparent revocation, and retry up to
        // ERROR_RETRIES times when settings/files hit read/parse errors before failing closed.
        let mut viewers = initial_viewers;
        let mut overlay = initial_overlay;
        for attempt in 0..ERROR_RETRIES {
            tokio::time::sleep(WRITTEN_WITHIN).await;
            viewers = ship_viewers(&self.config, &self.roster);
            overlay = self.resolve_overlay();
            let latest_stack = load_stack_file(&self.stack).ok();
            let latest_state = gmind_mission::ArbiterState::load(&state_path).ok();
            let stack_reasons = check_stack(latest_stack.as_ref(), &viewers, &overlay);
            let script_reasons = check_scripts(latest_state.as_ref(), &viewers);
            if stack_reasons.is_empty() && script_reasons.is_empty() {
                return Ok(());
            }
            let transient_io = viewers.is_err()
                || stack_reasons.iter().any(|(_, why)| why.starts_with("mission_unreadable:"));
            if !transient_io || attempt + 1 >= ERROR_RETRIES {
                break;
            }
        }
        let mut reason_by_id = BTreeMap::<String, String>::new();
        let mut gone = Vec::<String>::new();
        if self.stack.exists() {
            let reason_cell = std::cell::RefCell::new(BTreeMap::<String, String>::new());
            let stack_gone = take_off_stack(&self.stack, |entry| {
                if let Some(why) = lapse_reason(&self.stack, entry, self.is_seen, &viewers, &overlay) {
                    reason_cell.borrow_mut().insert(entry.id.clone(), why);
                    true
                } else {
                    false
                }
            })?;
            gone.extend(stack_gone);
            reason_by_id.extend(reason_cell.into_inner());
        }
        if let Ok(latest_state) = gmind_mission::ArbiterState::load(&state_path) {
            let lapsed_npubs = lapsed_remote_script_npubs(&latest_state, self.is_seen, &viewers);
            if !lapsed_npubs.is_empty() {
                let ipc = ScriptIpcPaths::from_status_file(&self.status);
                let ts = now_unix_ms();
                for (idx, (npub, why)) in lapsed_npubs.into_iter().enumerate() {
                    let prefix = remote_script_prefix(&npub);
                    let req_id = format!("comms-evict-{ts}-{idx}");
                    let req = ScriptRequest::EvictPrefix {
                        prefix,
                        reason: "owner_stopped".to_owned(),
                        text: format!("co-pilot share lapsed or revoked ({why})"),
                    };
                    let _ = ipc.round_trip(&req_id, req, Duration::from_secs(5)).await;
                    let label = format!("script:{npub}");
                    gone.push(label.clone());
                    reason_by_id.insert(label, why);
                }
            }
        }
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
                    } else if let Some(answer) = self.take(&cfg, &keys, &event).await {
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
    async fn take(&self, cfg: &CommsConfig, keys: &Keys, event: &Event) -> Option<Answer> {
        let live_cfg = CommsConfig::load(&self.config).unwrap_or_else(|_| cfg.clone());
        let roster = effective_ship_roster(&live_cfg, &self.roster).ok()?;
        let (from, text) = open(keys, &roster, event)?;
        let given: Given = serde_json::from_str(&text).ok()?;
        let key = parse_nostr_pubkey(&from.npub).ok()?;
        let pilot = self.crew().into_iter().find(|viewer| viewer.key == key)?;
        let npub = pubkey_to_npub(&key).ok()?;
        let mut answer = Answer { from: pilot.alias.clone(), at_ms: given.at_ms, ..Answer::default() };
        match is_new(&cfg.inbox_path.with_file_name("orders.json"), &npub, given.at_ms) {
            Ok(false) => return None,
            Ok(true) => match given.order {
                Order::Script(req) => match self.carry_out_script(&pilot, &npub, given.at_ms, req).await {
                    Ok(resp) => answer.script_response = Some(resp),
                    Err(why) => answer.refused = Some(format!("{why:#}")),
                },
                other => match self.carry_out(&pilot, &npub, Given { at_ms: given.at_ms, order: other }) {
                    Ok((flies, took_off, warnings)) => {
                        answer.flies = flies;
                        answer.took_off = took_off;
                        answer.warnings = warnings;
                    }
                    Err(why) => answer.refused = Some(format!("{why:#}")),
                },
            },
            Err(why) => answer.refused = Some(format!("{why:#}")),
        }
        Some(answer)
    }

    /// Validates a remote [`ScriptRequest`] against strict lint and the owner's `[[shares]]`
    /// grants, clamps `allow_rights` strictly to what `pilot` holds, namespaces `script_id` and
    /// `order_id` under the verified `npub` so co-pilots cannot spoof or release another holder's
    /// claim, and forwards the request to the local daemon over `script_ipc`.
    async fn carry_out_script(
        &self,
        pilot: &Viewer,
        npub: &str,
        at_ms: u64,
        mut req: ScriptRequest,
    ) -> Result<ScriptResponse> {
        validate_remote_script_request(&req)?;
        if let ScriptRequest::Fly {
            ref order_id,
            ref steps,
            when_attacked,
            max_death_chance,
            shield_on_failure,
            ref mut allow_rights,
            ..
        } = req
        {
            let overlay = self.resolve_overlay()?;
            let mut needed = gmind_mission::mission::needed_rights_for(
                steps,
                when_attacked,
                max_death_chance,
                &overlay,
            );
            if shield_on_failure && !needed.contains(&Right::Shield) {
                needed.push(Right::Shield);
            }
            let lacks: Vec<&str> = needed
                .iter()
                .filter(|r| !pilot.has(**r))
                .map(|r| r.as_str())
                .collect();
            if !lacks.is_empty() {
                let outcome = OrderOutcome::refused(
                    order_id,
                    "missing_right",
                    format!("it needs what the owner has not granted: {}", lacks.join(", ")),
                    0,
                );
                return Ok(ScriptResponse::Outcome { outcome, claim_seq: None });
            }
            // Clamp allow_rights strictly to the intersection of what the caller requested and what
            // the owner granted in [[shares]]. Require Right::Fire alongside Right::AttackPlayer so
            // a remote co-pilot without both rights cannot engage players via on_stranger/on_escape.
            allow_rights.retain(|r| pilot.has(*r));
            if !pilot.has(Right::Fire) {
                allow_rights.retain(|r| *r != Right::AttackPlayer);
            }
        }

        let prefix = remote_script_prefix(npub);
        namespace_script_request(&prefix, &mut req);

        let ipc = ScriptIpcPaths::from_status_file(&self.status);
        let mut resp = if let ScriptRequest::Poll { ref script_id, ref order_id, .. } = req
            && let Some(peeked) = ipc.peek_poll_state(script_id, order_id)
        {
            peeked
        } else {
            let req_id = format!("comms-{}-{at_ms}", sanitize_pack_name(&pilot.alias)?);
            ipc.round_trip(&req_id, req, Duration::from_secs(15)).await?
        };
        strip_prefix_from_response(&prefix, &mut resp);
        Ok(resp)
    }

    /// Returns the id of the mission that is on the stack for it, and the ids that are off the stack.
    fn carry_out(
        &self,
        pilot: &Viewer,
        npub: &str,
        given: Given,
    ) -> Result<(Option<String>, Vec<String>, Vec<String>)> {
        if let Order::Stop(id) = given.order {
            let gone = take_off_stack(&self.stack, |entry| id.as_ref().is_none_or(|id| *id == entry.id))?;
            ensure!(id.is_none() || !gone.is_empty(), "no mission on the stack has this id");
            return Ok((None, gone, Vec::new()));
        }
        let overlay = self.resolve_overlay()?;
        let (text, needed, queue_next, warnings) = match given.order {
            Order::Fly(text) => {
                let (needed, warnings) = rights_and_warnings_for(&text, &overlay)?;
                (text, needed, false, warnings)
            }
            Order::FlyNext(text) => {
                let (needed, warnings) = rights_and_warnings_for(&text, &overlay)?;
                (text, needed, true, warnings)
            }
            Order::Step(step_input) => {
                let (mission_json, needed, _strict, warnings) =
                    prepare_step_order(&step_input, given.at_ms, &overlay)?;
                (mission_json, needed, false, warnings)
            }
            Order::Stop(_) => unreachable!(),
            Order::Script(_) => bail!("script orders are handled asynchronously"),
        };
        let lacks: Vec<&str> = needed.iter().filter(|r| !pilot.has(**r)).map(|r| r.as_str()).collect();
        ensure!(lacks.is_empty(), "it needs what the owner has not granted: {}", lacks.join(", "));

        let kind = "json";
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
        Ok((Some(id), gone, warnings))
    }
}

/// Returns `Some(reason)` when a co-pilot mission on `stack` may no longer stay, or `None` when it
/// is the owner's own mission or the co-pilot still holds all required rights.
fn lapse_reason(
    stack: &Path,
    entry: &StackFileEntry,
    is_seen: bool,
    viewers: &Result<Vec<Viewer>>,
    overlay: &Result<gmind_mission::LocalOverlay>,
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
    let mission = match parse_kept_mission_file(&entry.file(stack)) {
        Ok(doc) => doc,
        Err(err) => return Some(format!("mission_unreadable: {err:#}")),
    };
    let needed = match overlay {
        Ok(ov) => mission.needed_rights_for_overlay(ov),
        // Only reachable when no good overlay has ever been loaded and overlay.toml is currently
        // unreadable: still enforce step-level and share revocations without stripping accepted
        // missions because of an overlay parse error.
        Err(_) => Right::needed_by(&mission.steps),
    };
    let missing: Vec<&str> = needed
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

/// Validates a remote [`ScriptRequest`] before sending or before handing it to the local daemon.
pub fn validate_remote_script_request(req: &ScriptRequest) -> Result<()> {
    match req {
        ScriptRequest::Fly {
            steps,
            check_in_every_s,
            stuck_after_check_ins,
            switch_wait_s,
            max_online_leaps,
            raider_outlook_s,
            max_gear_loss_chance,
            ..
        } => {
            gmind_mission::script_ipc::validate_check_in_settings(
                *check_in_every_s,
                *stuck_after_check_ins,
            )?;
            gmind_mission::script_ipc::validate_switch_wait_s(*switch_wait_s)?;
            gmind_mission::script_ipc::validate_max_online_leaps(*max_online_leaps)?;
            gmind_mission::script_ipc::validate_raider_outlook_s(*raider_outlook_s)?;
            gmind_mission::script_ipc::validate_max_gear_loss_chance(*max_gear_loss_chance)?;
            lint_live_order_steps(steps.clone()).refuse_errors()?;
            Ok(())
        }
        ScriptRequest::See { what } => {
            ensure!(
                SEE_TOPICS.contains(&what.as_str()),
                "unknown see() topic \"{what}\"; valid topics: {}",
                SEE_TOPICS.join(", ")
            );
            Ok(())
        }
        ScriptRequest::Progress { counts, .. } => {
            ensure!(!counts.is_empty(), "progress() requires at least one numeric count");
            for (k, v) in counts {
                ensure!(!k.trim().is_empty(), "progress() count names must not be empty");
                ensure!(v.is_finite(), "progress() count `{k}` must be finite");
            }
            Ok(())
        }
        ScriptRequest::Stuck { reason, .. } => {
            let trimmed = reason.trim();
            ensure!(!trimmed.is_empty(), "stuck() reason must not be empty");
            ensure!(!trimmed.eq_ignore_ascii_case("unknown"), "stuck() reason must not be \"unknown\"");
            Ok(())
        }
        ScriptRequest::Poll { .. }
        | ScriptRequest::CancelOrder { .. }
        | ScriptRequest::SwitchOrder { .. }
        | ScriptRequest::SafePoint { .. }
        | ScriptRequest::Heartbeat { .. }
        | ScriptRequest::Release { .. } => Ok(()),
        ScriptRequest::EvictPrefix { .. } => {
            bail!("evict_prefix is an internal daemon request and cannot be sent remotely")
        }
    }
}

fn remote_script_prefix(npub: &str) -> String {
    format!("remote:{npub}:")
}

fn remote_npub_of_id(id: &str) -> Option<&str> {
    let rest = id.strip_prefix("remote:")?;
    let (npub, _) = rest.split_once(':')?;
    (!npub.is_empty()).then_some(npub)
}

fn namespace_script_request(prefix: &str, req: &mut ScriptRequest) {
    match req {
        ScriptRequest::Fly { script_id, order_id, .. }
        | ScriptRequest::Poll { script_id, order_id, .. }
        | ScriptRequest::CancelOrder { script_id, order_id, .. }
        | ScriptRequest::SwitchOrder { script_id, order_id, .. } => {
            *script_id = format!("{prefix}{script_id}");
            *order_id = format!("{prefix}{order_id}");
        }
        ScriptRequest::SafePoint { script_id, order_id, .. } => {
            *script_id = format!("{prefix}{script_id}");
            if let Some(oid) = order_id.as_mut() {
                *oid = format!("{prefix}{oid}");
            }
        }
        ScriptRequest::Heartbeat { script_id, .. }
        | ScriptRequest::Progress { script_id, .. }
        | ScriptRequest::Stuck { script_id, .. }
        | ScriptRequest::Release { script_id, .. } => {
            *script_id = format!("{prefix}{script_id}");
        }
        ScriptRequest::See { .. } | ScriptRequest::EvictPrefix { .. } => {}
    }
}

fn strip_prefix_from_response(prefix: &str, resp: &mut ScriptResponse) {
    match resp {
        ScriptResponse::Accepted { order_id, .. }
        | ScriptResponse::Pending { order_id, .. }
        | ScriptResponse::Switching { order_id, .. } => {
            if let Some(stripped) = order_id.strip_prefix(prefix) {
                *order_id = stripped.to_owned();
            }
        }
        ScriptResponse::Outcome { outcome, .. } => {
            if let Some(stripped) = outcome.order_id.strip_prefix(prefix) {
                outcome.order_id = stripped.to_owned();
            }
        }
        _ => {}
    }
}

fn lapsed_remote_script_npubs(
    state: &gmind_mission::ArbiterState,
    is_seen: bool,
    viewers: &Result<Vec<Viewer>>,
) -> BTreeMap<String, String> {
    let mut npubs = std::collections::BTreeSet::<String>::new();
    if let Some(claim) = &state.script_claim
        && let Some(npub) = remote_npub_of_id(&claim.script_id)
    {
        npubs.insert(npub.to_owned());
    }
    for goal in &state.goals {
        if let Some(npub) = goal
            .script_id
            .as_deref()
            .and_then(remote_npub_of_id)
            .or_else(|| goal.order_id.as_deref().and_then(remote_npub_of_id))
        {
            npubs.insert(npub.to_owned());
        }
    }
    let mut out = BTreeMap::new();
    for npub in npubs {
        if !is_seen {
            out.insert(npub, "ship_sharing_disabled".to_owned());
            continue;
        }
        let Ok(list) = viewers else {
            out.insert(npub, "share_config_unreadable".to_owned());
            continue;
        };
        let Ok(key) = parse_nostr_pubkey(&npub) else {
            out.insert(npub, "invalid_copilot_key".to_owned());
            continue;
        };
        let Some(viewer) = list.iter().find(|v| v.key == key) else {
            out.insert(npub, "share_expired_or_revoked".to_owned());
            continue;
        };
        if viewer.fly.is_none() {
            out.insert(npub, "fly_right_revoked".to_owned());
        }
    }
    out
}

/// [`ScriptTransport`] backed by encrypted Nostr comms orders (`Order::Script`) to a remote ship.
///
/// The Python script executes locally on the caller's machine; only typed step lists, status
/// queries, heartbeats, and polls cross comms, enforced on the owner's machine against strict lint
/// and `[[shares]]` grants. On link loss or relay timeout, the transport reconnects and retries
/// under the exact same `order_id` so the remote ship finishes its order under guard and never
/// flies an order twice.
#[derive(Debug, Clone)]
pub struct CommsScriptTransport {
    pub config: PathBuf,
    pub roster: PathBuf,
    pub ship_name: String,
    pub script_id: String,
    pub claim_seq: Option<u64>,
    pub mode: ClaimMode,
    pub allow_rights: Vec<Right>,
    pub poll_interval: Duration,
    pub retry_delay: Duration,
    pub max_link_retries: usize,
    last_at_ms: u64,
}

impl CommsScriptTransport {
    pub fn new(
        config: PathBuf,
        roster: PathBuf,
        ship_name: impl Into<String>,
        script_id: impl Into<String>,
        mode: ClaimMode,
        allow_rights: Vec<Right>,
    ) -> Self {
        Self {
            config,
            roster,
            ship_name: ship_name.into(),
            script_id: script_id.into(),
            claim_seq: None,
            mode,
            allow_rights,
            poll_interval: Duration::from_secs(2),
            retry_delay: Duration::from_secs(3),
            max_link_retries: 20,
            last_at_ms: 0,
        }
    }

    fn next_at_ms(&mut self) -> u64 {
        let now = now_unix_ms();
        let next = now.max(self.last_at_ms.saturating_add(1));
        self.last_at_ms = next;
        next
    }

    async fn round_trip(&mut self, request: ScriptRequest) -> Result<ScriptResponse> {
        validate_remote_script_request(&request)?;
        let mut last_err = None;
        for attempt in 0..=self.max_link_retries {
            if attempt > 0 {
                tokio::time::sleep(self.retry_delay).await;
            }
            let at_ms = self.next_at_ms();
            let given = Given { at_ms, order: Order::Script(request.clone()) };
            match send_order_waiting(&self.config, &self.roster, &self.ship_name, given, None).await {
                Ok((answer, _)) => {
                    if let Some(resp) = answer.script_response {
                        return Ok(resp);
                    }
                    if let Some(why) = answer.refused {
                        return Ok(ScriptResponse::Error {
                            reason: gmind_mission::classify_reason(&why).to_owned(),
                            text: why,
                        });
                    }
                    bail!(
                        "{}'s ship answered without a script_response (it may need an updated gmind daemon)",
                        answer.from
                    );
                }
                Err(err) => {
                    last_err = Some(err);
                }
            }
        }
        Err(last_err.unwrap_or_else(|| anyhow::anyhow!("remote comms link lost")))
    }
}

impl ScriptTransport for CommsScriptTransport {
    async fn fly(
        &mut self,
        order_id: &str,
        steps: Vec<gmind_mission::MissionStep>,
        opts: FlyOptions,
    ) -> Result<OrderOutcome> {
        let mut advisory: Option<String> = None;
        loop {
            let req = ScriptRequest::Fly {
                script_id: self.script_id.clone(),
                claim_seq: self.claim_seq,
                order_id: order_id.to_owned(),
                steps: steps.clone(),
                requires: Box::new(opts.requires.clone()),
                when_attacked: opts.when_attacked,
                max_death_chance: opts.max_death_chance,
                raider_outlook_s: opts.raider_outlook_s,
                loot_kills: opts.loot_kills.map(Box::new),
                max_gear_loss_chance: opts.max_gear_loss_chance,
                avoid_zones: opts.avoid_zones.clone(),
                override_escape: opts.override_escape,
                shield_on_failure: opts.shield_on_failure,
                fuel_reserve_kg: opts.fuel_reserve_kg,
                return_casts: opts.return_casts,
                max_shell_injuries: opts.max_shell_injuries,
                on_stranger: opts.on_stranger.clone().map(Box::new),
                on_escape: opts.on_escape.clone().map(Box::new),
                check_in_every_s: opts.check_in_every_s,
                stuck_after_check_ins: opts.stuck_after_check_ins,
                switch_wait_s: opts.switch_wait_s,
                max_online_leaps: opts.max_online_leaps,
                allow_rights: self.allow_rights.clone(),
                mode: self.mode,
            };
            match self.round_trip(req).await? {
                ScriptResponse::Accepted { claim_seq, advisory: note, .. } => {
                    if claim_seq.is_some() {
                        self.claim_seq = claim_seq;
                    }
                    advisory = note;
                    break;
                }
                ScriptResponse::Queued { .. } => {
                    tokio::time::sleep(self.poll_interval).await;
                }
                ScriptResponse::Outcome { mut outcome, claim_seq } => {
                    if claim_seq.is_some() {
                        self.claim_seq = claim_seq;
                    }
                    if let Some(note) = advisory.as_deref().filter(|s| !s.is_empty())
                        && !outcome.text.contains(note)
                    {
                        if outcome.text.is_empty() {
                            outcome.text = note.to_owned();
                        } else {
                            outcome.text.push_str("; ");
                            outcome.text.push_str(note);
                        }
                    }
                    return Ok(outcome);
                }
                ScriptResponse::Evicted { reason } => {
                    return Ok(OrderOutcome::refused(order_id, "claim_lost", reason, -1));
                }
                ScriptResponse::Error { reason, text } => {
                    return Ok(OrderOutcome::refused(order_id, &reason, text, -1));
                }
                other => bail!("unexpected remote response to fly: {other:?}"),
            }
        }

        loop {
            tokio::time::sleep(self.poll_interval).await;
            let req = ScriptRequest::Poll {
                script_id: self.script_id.clone(),
                claim_seq: self.claim_seq,
                order_id: order_id.to_owned(),
            };
            match self.round_trip(req).await? {
                ScriptResponse::Pending { claim_seq, .. } => {
                    if claim_seq.is_some() {
                        self.claim_seq = claim_seq;
                    }
                }
                ScriptResponse::Outcome { mut outcome, claim_seq } => {
                    if claim_seq.is_some() {
                        self.claim_seq = claim_seq;
                    }
                    if let Some(note) = advisory.as_deref().filter(|s| !s.is_empty())
                        && !outcome.text.contains(note)
                    {
                        if outcome.text.is_empty() {
                            outcome.text = note.to_owned();
                        } else {
                            outcome.text.push_str("; ");
                            outcome.text.push_str(note);
                        }
                    }
                    return Ok(outcome);
                }
                ScriptResponse::Evicted { reason } => {
                    return Ok(OrderOutcome::refused(order_id, "claim_lost", reason, -1));
                }
                ScriptResponse::Error { reason, text } => {
                    return Ok(OrderOutcome::refused(order_id, &reason, text, -1));
                }
                other => bail!("unexpected remote response to poll: {other:?}"),
            }
        }
    }

    async fn see(&mut self, what: &str) -> Result<Value> {
        let req = ScriptRequest::See { what: what.to_owned() };
        match self.round_trip(req).await? {
            ScriptResponse::Seen { data } => Ok(data),
            ScriptResponse::Error { text, .. } => bail!("{text}"),
            other => bail!("unexpected remote response to see({what}): {other:?}"),
        }
    }

    async fn heartbeat(&mut self) -> Result<HeartbeatStatus> {
        let req = ScriptRequest::Heartbeat {
            script_id: self.script_id.clone(),
            claim_seq: self.claim_seq,
            sleep: None,
        };
        match self.round_trip(req).await? {
            ScriptResponse::HeartbeatOk { claim_seq } => {
                if claim_seq.is_some() {
                    self.claim_seq = claim_seq;
                }
                Ok(HeartbeatStatus::Alive)
            }
            ScriptResponse::Evicted { reason } => Ok(HeartbeatStatus::Evicted(reason)),
            ScriptResponse::Error { text, .. } => bail!("{text}"),
            other => bail!("unexpected remote response to heartbeat: {other:?}"),
        }
    }

    async fn progress(
        &mut self,
        counts: std::collections::BTreeMap<String, f64>,
    ) -> Result<HeartbeatStatus> {
        let req = ScriptRequest::Progress {
            script_id: self.script_id.clone(),
            claim_seq: self.claim_seq,
            counts,
        };
        match self.round_trip(req).await? {
            ScriptResponse::ProgressOk { claim_seq } => {
                if claim_seq.is_some() {
                    self.claim_seq = claim_seq;
                }
                Ok(HeartbeatStatus::Alive)
            }
            ScriptResponse::Evicted { reason } => Ok(HeartbeatStatus::Evicted(reason)),
            ScriptResponse::Error { text, .. } => bail!("{text}"),
            other => bail!("unexpected remote response to progress: {other:?}"),
        }
    }

    async fn safe_point(
        &mut self,
        order_id: Option<&str>,
    ) -> Result<gmind_mission::SafePointStatus> {
        let req = ScriptRequest::SafePoint {
            script_id: self.script_id.clone(),
            claim_seq: self.claim_seq,
            order_id: order_id.map(str::to_owned),
        };
        match self.round_trip(req).await? {
            ScriptResponse::SafePointOk { switch_requested, to_job, reason, claim_seq } => {
                if claim_seq.is_some() {
                    self.claim_seq = claim_seq;
                }
                if switch_requested {
                    Ok(gmind_mission::SafePointStatus::SwitchRequested { to_job, reason })
                } else {
                    Ok(gmind_mission::SafePointStatus::Continue)
                }
            }
            ScriptResponse::Evicted { reason } => Ok(gmind_mission::SafePointStatus::Evicted(reason)),
            ScriptResponse::Error { text, .. } => bail!("{text}"),
            other => bail!("unexpected remote response to safe_point: {other:?}"),
        }
    }

    async fn stuck(&mut self, reason: &str) -> Result<gmind_mission::StuckOutcome> {
        let req = ScriptRequest::Stuck {
            script_id: self.script_id.clone(),
            claim_seq: self.claim_seq,
            reason: reason.to_owned(),
        };
        match self.round_trip(req).await? {
            ScriptResponse::StuckAck { reason, safe_action } => {
                self.claim_seq = None;
                Ok(gmind_mission::StuckOutcome::Accepted { reason, safe_action })
            }
            ScriptResponse::Evicted { reason } => {
                self.claim_seq = None;
                Ok(gmind_mission::StuckOutcome::Evicted(reason))
            }
            ScriptResponse::Error { text, .. } => bail!("{text}"),
            other => bail!("unexpected remote response to stuck: {other:?}"),
        }
    }

    async fn release(&mut self) -> Result<()> {
        let req = ScriptRequest::Release {
            script_id: self.script_id.clone(),
            claim_seq: self.claim_seq,
        };
        let _ = self.round_trip(req).await;
        self.claim_seq = None;
        Ok(())
    }

    fn has_claim(&self) -> bool {
        self.claim_seq.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ship::{reports_for, seal, share_ship, show_ship, unshare_ship};
    use crate::tests::{Member, relay};
    use gmind_mission::LogSink;
    use nostr::prelude::{Filter, MatchEventOptions};
    use nostr_sdk::local_relay::LocalRelayBuilder;
    use std::cell::RefCell;

    /// A format-1 JSON mission file wrapping these steps.
    fn mission(name: &str, steps: Value) -> String {
        json!({"format": 1, "name": name, "steps": steps}).to_string()
    }

    fn wait() -> Value {
        json!([{"do": "wait", "seconds": 5, "reason": "hold_in_shade", "until": "timer_elapsed"}])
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
                overlay: Some(folder.join("overlay.toml")),
                overlay_cache: OverlayCache::default(),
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
        async fn gets(&self, order: Order, at_ms: u64) -> Option<Answer> {
            self.opens(&self.gives(order, at_ms)).await
        }

        fn gives(&self, order: Order, at_ms: u64) -> Event {
            self.gives_as(&self.bob, order, at_ms)
        }

        fn gives_as(&self, member: &Member, order: Order, at_ms: u64) -> Event {
            let text = serde_json::to_string(&Given { at_ms, order }).unwrap();
            seal(&member.keys(), &self.alice.keys().public_key(), ORDER, &text).unwrap()
        }

        async fn opens(&self, event: &Event) -> Option<Answer> {
            let cfg = CommsConfig::load(&self.alice.config).unwrap();
            // Each time as a daemon that has just begun.
            self.cockpit.clone().take(&cfg, &self.alice.keys(), event).await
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
        let legacy_allow = json!({"format": 1, "allow": {"scopes": ["observe"]}, "steps": [{"do": "wait", "seconds": 5, "reason": "hold_in_shade", "until": "timer_elapsed"}]}).to_string();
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
                    "when_attacked": "fight",
                    "max_death_chance": 1.0,
                    "steps": [{"do": "wait", "seconds": 1, "reason": "hold_in_shade", "until": "timer_elapsed"}]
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
                    "when_attacked": "fight",
                    "max_death_chance": 1.0,
                    "steps": [{"do": "wait", "seconds": 1, "reason": "hold_in_shade", "until": "timer_elapsed"}]
                })
                .to_string(),
                &[Right::Fire, Right::AttackPlayer],
                None,
            ),
            ("bare wait", mission("bare wait", json!([{"do": "wait", "seconds": 5}])), &Right::ALL, Some("bare_wait")),
            ("legacy allow", legacy_allow, &Right::ALL, Some("allow")),
            ("raw", mission("raw", json!([{"do": "call", "command": "stop"}])), &Right::ALL, Some("raw")),
            ("path", mission("path", json!([{"do": "backtrack", "log_path": "x"}])), &Right::ALL, Some("log_path")),
            ("nonsense", "fly me home".into(), &Right::ALL, Some("")),
        ] {
            let crew = Crew::new().await;
            crew.grants(granted);
            let at_ms = now_unix_ms();
            let answer = crew.gets(Order::Fly(text.clone()), at_ms).await.unwrap();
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
        assert_eq!(crew.opens(&first).await.unwrap().flies.as_deref(), Some("first"));
        // A relay hands the last one over again at each connection.
        assert_eq!(crew.opens(&first).await, None);
        assert_eq!(crew.gets(Order::Stop(None), now_ms - 4_000).await.unwrap().took_off, ["first"]);
        // The same one again, the same in another wrapping, and one from before it that comes late.
        assert_eq!(crew.opens(&first).await, None);
        assert_eq!(crew.gets(fly("first"), now_ms - 5_000).await, None);
        assert_eq!(crew.gets(fly("late"), now_ms - 6_000).await, None);

        let holds_ms = ORDER_HOLDS_S * 1_000;
        let ahead = crew.gets(fly("ahead"), now_ms + holds_ms + 60_000).await.unwrap().refused.unwrap();
        assert!(ahead.contains("ahead of this clock"), "{ahead}");
        assert_eq!(crew.stack(), [""; 0]);
        // That one does not keep those with the right time out.
        assert_eq!(crew.gets(fly("second"), now_ms - 3_000).await.unwrap().flies.as_deref(), Some("second"));

        let crew = Crew::new().await;
        let old = crew.gets(fly("old"), now_ms - holds_ms - 60_000).await.unwrap().refused.unwrap();
        assert!(old.contains("was given 11 min ago") && crew.stack().is_empty(), "{old}");
    }

    #[tokio::test]
    async fn a_co_pilot_takes_missions_off_the_stack_one_or_all() {
        let crew = Crew::new().await;
        let mut at_ms = now_unix_ms() - 60_000;
        let empty = {
            at_ms += 1_000;
            crew.gets(Order::Stop(None), at_ms).await.unwrap()
        };
        assert_eq!((&*empty.to_string(), crew.stack()), ("the stack was empty", vec![]));
        crew.flies_her_own("hers");
        at_ms += 1_000;
        crew.gets(Order::Fly(mission("his", wait())), at_ms).await.unwrap();
        assert_eq!(crew.stack().len(), 2);
        at_ms += 1_000;
        let unknown = crew.gets(Order::Stop(Some("theirs".into())), at_ms).await.unwrap();
        assert!(unknown.refused.unwrap().contains("no mission on the stack has this id"));
        at_ms += 1_000;
        assert_eq!(crew.gets(Order::Stop(Some("hers".into())), at_ms).await.unwrap().to_string(), "off the stack: hers");
        assert_eq!(crew.stack(), ["his"]);
        crew.flies_her_own("hers");
        at_ms += 1_000;
        let mut all = crew.gets(Order::Stop(None), at_ms).await.unwrap().took_off;
        all.sort();
        assert_eq!((all, crew.stack()), (vec!["hers".to_owned(), "his".to_owned()], vec![]));
    }

    #[tokio::test]
    async fn nobody_else_gives_orders() {
        let crew = Crew::new().await;
        let (config, roster) = (&crew.alice.config, &crew.alice.roster);
        let mut at_ms = now_unix_ms() - 60_000;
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
            at_ms += 1_000;
            assert!(crew.gets(Order::Fly(mission("his", wait())), at_ms).await.unwrap().flies.is_some(), "{tag}: before");
            take_off_stack(&crew.cockpit.stack, |_| true).unwrap();
            change();
            at_ms += 1_000;
            assert_eq!((crew.gets(Order::Fly(mission("his", wait())), at_ms).await, crew.stack()), (None, vec![]), "{tag}");
        }

        // Nor somebody else who sees the ship while Bob flies it.
        let eve = Member::new(crew.dir.path(), "eve", &["ws://127.0.0.1:1"]).await;
        crew.alice.knows(&[("bob", &crew.bob), ("eve", &eve)]);
        crew.grants(&[]);
        share_ship(config, roster, "eve", 1, None).unwrap();
        let hers = crew.gives_as(&eve, Order::Fly(mission("eve", wait())), now_unix_ms());
        assert_eq!((crew.opens(&hers).await, crew.stack()), (None, vec![]));

        // Nobody flies a ship that they cannot see.
        let cockpit = Cockpit { is_seen: false, ..crew.cockpit.clone() };
        let event = crew.gives(Order::Fly(mission("his", wait())), now_unix_ms());
        assert_eq!(cockpit.take(&CommsConfig::load(config).unwrap(), &crew.alice.keys(), &event).await, None);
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
                assert!(crew.gets(Order::Fly(text.clone()), now_unix_ms() - 5_000 + n as u64).await.unwrap().flies.is_some());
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
        crew.gets(Order::Fly(mission("his", wait())), now_unix_ms()).await.unwrap();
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

        let heard = gives(fly("heard")).await.unwrap();
        assert_eq!(heard.flies.as_deref(), Some("heard"));
        assert!(
            heard.to_string().starts_with("\"heard\" is on the stack"),
            "{heard}"
        );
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
            overlay: None,
            overlay_cache: OverlayCache::default(),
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

        let default_overlay = gmind_mission::LocalOverlay::default();
        // 1. Live numeric module_id on set_module_online is accepted via Order::Step with no extra rights.
        let step_id = r#"{"do": "set_module_online", "module": 700001, "online": false}"#;
        let (_, _, strict, _) = prepare_step_order(step_id, 100, &default_overlay).unwrap();
        assert!(!strict, "numeric module_id should route via Order::Step");
        let (flies, _, _) = cockpit
            .carry_out(&pilot(vec![]), &npub, Given { at_ms: 100, order: Order::Step(step_id.into()) })
            .unwrap();
        assert_eq!(flies.as_deref(), Some("step-set_module_online-100"));

        // 2. can_put requires Right::Jettison: refused without it, accepted with it (and passes strict lint).
        let can_put = r#"{"do": "can_put", "items": {"Water": 500}}"#;
        let (_, _, strict, _) = prepare_step_order(can_put, 200, &default_overlay).unwrap();
        assert!(strict, "portable can_put should route via Order::Fly for backwards compatibility");
        let denied = cockpit
            .carry_out(&pilot(vec![]), &npub, Given { at_ms: 200, order: Order::Step(can_put.into()) })
            .unwrap_err()
            .to_string();
        assert!(denied.contains("jettison"), "{denied}");
        let (flies, _, _) = cockpit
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
        assert!(prepare_step_order(raw, 400, &default_overlay).is_err());
        let two = r#"[{"do": "undock"}, {"do": "refuel"}]"#;
        assert!(prepare_step_order(two, 401, &default_overlay).is_err());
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
            overlay: None,
            overlay_cache: OverlayCache::default(),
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
        let ans = cockpit.take(&CommsConfig::load(&alice.config).unwrap(), &alice.keys(), &event).await.unwrap();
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
        let ans_fc = cockpit.take(&CommsConfig::load(&alice.config).unwrap(), &alice.keys(), &event_fc).await.unwrap();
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
        assert!(cockpit.take(&CommsConfig::load(&alice.config).unwrap(), &alice.keys(), &event_after).await.is_none());
        assert!(share_ship(&alice.config, &alice.roster, &fc.npub, 1, None).is_err());
    }

    #[tokio::test]
    async fn remote_script_order_enforces_owner_rights_and_strict_lint() {
        let crew = Crew::new().await;
        // Bob is allowed to fly, but NOT granted AttackPlayer.
        crew.grants(&[Right::Fire]);
        let attack_req = ScriptRequest::Fly {
            script_id: "remote-1".into(),
            claim_seq: None,
            order_id: "remote-1:1".into(),
            steps: gmind_mission::parse_mission_str(r#"[{"do": "kite_drill", "pilot": 42}]"#).unwrap(),
            requires: Default::default(),
            when_attacked: None,
            max_death_chance: None, raider_outlook_s: None, loot_kills: None, max_gear_loss_chance: None,
            avoid_zones: Vec::new(),
            override_escape: false,
            shield_on_failure: false,
            fuel_reserve_kg: None,
            return_casts: None,
            max_shell_injuries: None,
            on_stranger: None,
            on_escape: None,
            check_in_every_s: None,
            stuck_after_check_ins: None,
            switch_wait_s: None,
            max_online_leaps: None,
            // Even if caller claims AttackPlayer, owner Cockpit refuses because [[shares]] lacks it.
            allow_rights: vec![Right::AttackPlayer],
            mode: ClaimMode::Normal,
        };
        let ans = crew.gets(Order::Script(attack_req), now_unix_ms()).await.unwrap();
        let ScriptResponse::Outcome { outcome, .. } = ans.script_response.unwrap() else {
            panic!("expected refused Outcome for missing AttackPlayer right");
        };
        assert_eq!(outcome.state, gmind_mission::OrderState::Refused);
        assert_eq!(outcome.reason, "missing_right");

        // Raw call is rejected by strict lint before reaching daemon IPC.
        let raw_req = ScriptRequest::Fly {
            script_id: "remote-2".into(),
            claim_seq: None,
            order_id: "remote-2:1".into(),
            steps: gmind_mission::parse_mission_str(r#"[{"do": "call", "command": "stop"}]"#).unwrap(),
            requires: Default::default(),
            when_attacked: None,
            max_death_chance: None, raider_outlook_s: None, loot_kills: None, max_gear_loss_chance: None,
            avoid_zones: Vec::new(),
            override_escape: false,
            shield_on_failure: false,
            fuel_reserve_kg: None,
            return_casts: None,
            max_shell_injuries: None,
            on_stranger: None,
            on_escape: None,
            check_in_every_s: None,
            stuck_after_check_ins: None,
            switch_wait_s: None,
            max_online_leaps: None,
            allow_rights: Vec::new(),
            mode: ClaimMode::Normal,
        };
        let ans_raw = crew.gets(Order::Script(raw_req), now_unix_ms() + 1_000).await.unwrap();
        assert!(ans_raw.refused.as_deref().is_some_and(|r| r.contains("raw_call")), "{ans_raw:?}");

        // Internal EvictPrefix is refused remotely.
        let evict_req = ScriptRequest::EvictPrefix {
            prefix: "remote:any:".into(),
            reason: "owner_stopped".into(),
            text: "spoof".into(),
        };
        let ans_evict = crew.gets(Order::Script(evict_req), now_unix_ms() + 2_000).await.unwrap();
        assert!(ans_evict.refused.as_deref().is_some_and(|r| r.contains("internal")), "{ans_evict:?}");
    }

    #[tokio::test]
    async fn remote_scripts_are_isolated_by_npub_and_evicted_on_share_revocation() {
        let crew = Crew::new().await;
        let carol = Member::new(crew.dir.path(), "carol", &["ws://127.0.0.1:1"]).await;
        crew.alice.knows(&[("bob", &crew.bob), ("carol", &carol)]);
        carol.knows(&[("alice", &crew.alice)]);
        share_ship(&crew.alice.config, &crew.alice.roster, "bob", 1, Some(vec![])).unwrap();
        share_ship(&crew.alice.config, &crew.alice.roster, "carol", 1, Some(vec![])).unwrap();

        let state_path = crew.cockpit.status.with_file_name("daemon_state.json");
        let ipc = ScriptIpcPaths::from_status_file(&crew.cockpit.status);
        let bob_prefix = remote_script_prefix(&crew.bob.npub);
        let carol_prefix = remote_script_prefix(&carol.npub);

        // Minimal local daemon IPC loop exercising claim namespace isolation and EvictPrefix.
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_bg = std::sync::Arc::clone(&stop);
        let ipc_bg = ipc.clone();
        let state_bg = state_path.clone();
        let daemon_loop = tokio::spawn(async move {
            let mut state = gmind_mission::ArbiterState::load(&state_bg).unwrap_or_default();
            state.file = Some(state_bg);
            let mut active_orders: std::collections::HashMap<String, String> = std::collections::HashMap::new();
            while !stop_bg.load(std::sync::atomic::Ordering::Relaxed) {
                for env in ipc_bg.drain_requests() {
                    let resp = match env.request {
                        ScriptRequest::Fly { script_id, order_id, .. } => {
                            if let Some(claim) = &state.script_claim
                                && claim.script_id != script_id
                            {
                                ScriptResponse::Outcome {
                                    outcome: OrderOutcome::refused(&order_id, "ship_claimed", "held by another", -1),
                                    claim_seq: None,
                                }
                            } else {
                                state.claim_epoch += 1;
                                let seq = state.claim_epoch;
                                active_orders.insert(order_id.clone(), script_id.clone());
                                state.script_claim = Some(gmind_mission::ScriptClaim {
                                    script_id,
                                    claim_seq: seq,
                                    last_seen_ms: now_unix_ms(),
                                    has_active_order: true,
                                });
                                let _ = state.save();
                                ScriptResponse::Accepted {
                                    order_id,
                                    claim_seq: Some(seq),
                                    advisory: None,
                                }
                            }
                        }
                        ScriptRequest::CancelOrder { script_id, claim_seq, order_id } => {
                            let outcome = if active_orders.get(&order_id).is_some_and(|owner| owner == &script_id) {
                                active_orders.remove(&order_id);
                                OrderOutcome::refused(&order_id, "cancelled", "order cancelled by script", 0)
                            } else {
                                OrderOutcome::refused(&order_id, "order_unknown", "no order recorded with this id", -1)
                            };
                            let seq = state
                                .script_claim
                                .as_ref()
                                .filter(|c| c.script_id == script_id)
                                .map(|c| c.claim_seq)
                                .or(claim_seq);
                            ScriptResponse::Outcome { outcome, claim_seq: seq }
                        }
                        ScriptRequest::SwitchOrder { script_id, claim_seq, order_id, .. } => {
                            let seq = state
                                .script_claim
                                .as_ref()
                                .filter(|c| c.script_id == script_id)
                                .map(|c| c.claim_seq)
                                .or(claim_seq);
                            if active_orders.get(&order_id).is_some_and(|owner| owner == &script_id) {
                                ScriptResponse::Switching {
                                    order_id,
                                    until_ms: now_unix_ms() + 300_000,
                                    claim_seq: seq,
                                }
                            } else {
                                ScriptResponse::Outcome {
                                    outcome: OrderOutcome::refused(&order_id, "order_unknown", "no order recorded with this id", -1),
                                    claim_seq: seq,
                                }
                            }
                        }
                        ScriptRequest::Release { script_id, .. } => {
                            if state.script_claim.as_ref().is_some_and(|c| c.script_id == script_id) {
                                state.script_claim = None;
                                let _ = state.save();
                            }
                            ScriptResponse::Released
                        }
                        ScriptRequest::EvictPrefix { prefix, .. } => {
                            if state.script_claim.as_ref().is_some_and(|c| c.script_id.starts_with(&prefix)) {
                                state.script_claim = None;
                                let _ = state.save();
                            }
                            ScriptResponse::Released
                        }
                        _ => ScriptResponse::Released,
                    };
                    let _ = ipc_bg.write_response(&env.req_id, &resp);
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            state
        });

        // 1. Bob claims the ship under script_id "shared-name".
        let bob_fly = ScriptRequest::Fly {
            script_id: "shared-name".into(),
            claim_seq: None,
            order_id: "shared-name:1".into(),
            steps: gmind_mission::parse_mission_str(
                r#"[{"do": "wait", "seconds": 5, "reason": "hold_in_shade", "until": "timer_elapsed"}]"#,
            )
            .unwrap(),
            requires: Default::default(),
            when_attacked: None,
            max_death_chance: None, raider_outlook_s: None, loot_kills: None, max_gear_loss_chance: None,
            avoid_zones: Vec::new(),
            override_escape: false,
            shield_on_failure: false,
            fuel_reserve_kg: None,
            return_casts: None,
            max_shell_injuries: None,
            on_stranger: None,
            on_escape: None,
            check_in_every_s: None,
            stuck_after_check_ins: None,
            switch_wait_s: None,
            max_online_leaps: None,
            allow_rights: Vec::new(),
            mode: ClaimMode::Normal,
        };
        let bob_ans = crew.gets(Order::Script(bob_fly.clone()), now_unix_ms()).await.unwrap();
        let ScriptResponse::Accepted { order_id, claim_seq: Some(bob_seq), .. } = bob_ans.script_response.unwrap() else {
            panic!("Bob's script order should be accepted");
        };
        // Returned order_id has the internal remote:<npub>: prefix stripped cleanly.
        assert_eq!(order_id, "shared-name:1");

        // 2. Carol attempts to spoof Bob's script_id with Release (claim_seq: None), CancelOrder, and Fly.
        let cfg = CommsConfig::load(&crew.alice.config).unwrap();
        let carol_release = Given {
            at_ms: now_unix_ms() + 100,
            order: Order::Script(ScriptRequest::Release {
                script_id: "shared-name".into(),
                claim_seq: None,
            }),
        };
        let ev_rel = seal(&carol.keys(), &crew.alice.keys().public_key(), ORDER, &serde_json::to_string(&carol_release).unwrap()).unwrap();
        let _ = crew.cockpit.take(&cfg, &crew.alice.keys(), &ev_rel).await.unwrap();
        // Bob's claim must still be intact under Bob's npub prefix.
        let saved = gmind_mission::ArbiterState::load(&state_path).unwrap();
        assert_eq!(
            saved.script_claim.as_ref().map(|c| c.script_id.as_str()),
            Some(format!("{bob_prefix}shared-name").as_str()),
            "Carol must not be able to release Bob's claim (carol prefix={carol_prefix})"
        );

        let carol_cancel = Given {
            at_ms: now_unix_ms() + 150,
            order: Order::Script(ScriptRequest::CancelOrder {
                script_id: "shared-name".into(),
                claim_seq: None,
                order_id: "shared-name:1".into(),
            }),
        };
        let ev_cancel = seal(&carol.keys(), &crew.alice.keys().public_key(), ORDER, &serde_json::to_string(&carol_cancel).unwrap()).unwrap();
        let carol_cancel_ans = crew.cockpit.take(&cfg, &crew.alice.keys(), &ev_cancel).await.unwrap();
        let ScriptResponse::Outcome { outcome, .. } = carol_cancel_ans.script_response.as_ref().unwrap() else {
            panic!("Carol's CancelOrder should get order_unknown, got {carol_cancel_ans:?}");
        };
        assert_eq!(outcome.reason, "order_unknown");
        assert_eq!(outcome.order_id, "shared-name:1");

        // Carol cannot switch Bob's order either (namespaced per npub -> order_unknown).
        let carol_switch = Given {
            at_ms: now_unix_ms() + 160,
            order: Order::Script(ScriptRequest::SwitchOrder {
                script_id: "shared-name".into(),
                claim_seq: None,
                order_id: "shared-name:1".into(),
                to_job: Some("job-x".into()),
                reason: Some("spoof".into()),
            }),
        };
        let ev_switch = seal(&carol.keys(), &crew.alice.keys().public_key(), ORDER, &serde_json::to_string(&carol_switch).unwrap()).unwrap();
        let carol_switch_ans = crew.cockpit.take(&cfg, &crew.alice.keys(), &ev_switch).await.unwrap();
        let ScriptResponse::Outcome { outcome, .. } = carol_switch_ans.script_response.as_ref().unwrap() else {
            panic!("Carol's SwitchOrder should get order_unknown, got {carol_switch_ans:?}");
        };
        assert_eq!(outcome.reason, "order_unknown");
        assert_eq!(outcome.order_id, "shared-name:1");

        // Bob can request a switch on his own order, getting Switching with the stripped order_id.
        let bob_switch = crew
            .gets(
                Order::Script(ScriptRequest::SwitchOrder {
                    script_id: "shared-name".into(),
                    claim_seq: Some(bob_seq),
                    order_id: "shared-name:1".into(),
                    to_job: Some("job-x".into()),
                    reason: Some("higher priority".into()),
                }),
                now_unix_ms() + 165,
            )
            .await
            .unwrap();
        let ScriptResponse::Switching { order_id, until_ms, claim_seq } = bob_switch.script_response.as_ref().unwrap() else {
            panic!("Bob's SwitchOrder should return Switching, got {bob_switch:?}");
        };
        assert_eq!(order_id, "shared-name:1");
        assert!(*until_ms > 0);
        assert_eq!(*claim_seq, Some(bob_seq));

        // Bob can cancel his own order by id without dropping his claim.
        let bob_cancel = crew
            .gets(
                Order::Script(ScriptRequest::CancelOrder {
                    script_id: "shared-name".into(),
                    claim_seq: Some(bob_seq),
                    order_id: "shared-name:1".into(),
                }),
                now_unix_ms() + 175,
            )
            .await
            .unwrap();
        let ScriptResponse::Outcome { outcome, claim_seq } = bob_cancel.script_response.as_ref().unwrap() else {
            panic!("Bob's CancelOrder should return Outcome, got {bob_cancel:?}");
        };
        assert_eq!(outcome.reason, "cancelled");
        assert_eq!(outcome.order_id, "shared-name:1");
        assert_eq!(*claim_seq, Some(bob_seq));

        let carol_fly = Given { at_ms: now_unix_ms() + 200, order: Order::Script(bob_fly) };
        let ev_fly = seal(&carol.keys(), &crew.alice.keys().public_key(), ORDER, &serde_json::to_string(&carol_fly).unwrap()).unwrap();
        let carol_ans = crew.cockpit.take(&cfg, &crew.alice.keys(), &ev_fly).await.unwrap();
        let ScriptResponse::Outcome { outcome, .. } = carol_ans.script_response.as_ref().unwrap() else {
            panic!("Carol must be refused with ship_claimed, got {carol_ans:?}");
        };
        assert_eq!(outcome.reason, "ship_claimed");
        assert_eq!(outcome.order_id, "shared-name:1");

        // 3. Owner revokes Bob's share -> take_off_lapsed evicts Bob's active remote script claim.
        unshare_ship(&crew.alice.config, &crew.alice.roster, "bob").unwrap();
        let ended = RefCell::new(Vec::<String>::new());
        crew.cockpit
            .take_off_lapsed(&|name, payload, _| {
                if name == "copilot_ended" {
                    ended.borrow_mut().push(payload.to_string());
                }
            })
            .await
            .unwrap();
        let after = gmind_mission::ArbiterState::load(&state_path).unwrap();
        assert!(after.script_claim.is_none(), "revoking Bob's share must evict Bob's active script claim");
        assert!(!ended.borrow().is_empty(), "take_off_lapsed should emit copilot_ended");

        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        let _ = daemon_loop.await;
    }

    #[test]
    fn step_order_surfaces_unshaded_end_warning_in_prepare_and_answer_display() {
        let (_json, _rights, _strict, warnings) = prepare_step_order(
            r#"{"do":"flight", "to":"point","point":[1000.0,0.0,0.0]}"#,
            1_800_000_000_000,
            &gmind_mission::LocalOverlay::default(),
        )
        .unwrap();
        assert!(
            warnings.iter().any(|w| w.contains("unshaded_end")),
            "expected unshaded_end warning, got {warnings:?}"
        );
        let ans = Answer {
            from: "co".into(),
            at_ms: 1_800_000_000_000,
            flies: Some("step-travel-1".into()),
            warnings,
            ..Answer::default()
        };
        let rendered = ans.to_string();
        assert!(rendered.contains("warnings:") && rendered.contains("unshaded_end"), "{rendered}");
    }

    #[tokio::test]
    async fn copilot_allows_higher_death_chance_on_leave_only_and_honors_fight_risk_threshold() {
        let crew = Crew::new().await;
        // Bob has LeaveSystem + Shield only (no Fire, no AttackPlayer).
        crew.grants(&[Right::LeaveSystem, Right::Shield]);
        let overlay_path = crew.cockpit.overlay.clone().unwrap();

        let ipc = ScriptIpcPaths::from_status_file(&crew.cockpit.status);
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_bg = std::sync::Arc::clone(&stop);
        let ipc_bg = ipc.clone();
        let daemon_loop = tokio::spawn(async move {
            let mut seq = 0u64;
            while !stop_bg.load(std::sync::atomic::Ordering::Relaxed) {
                for env in ipc_bg.drain_requests() {
                    let resp = match env.request {
                        ScriptRequest::Fly { order_id, .. } => {
                            seq += 1;
                            ScriptResponse::Accepted { order_id, claim_seq: Some(seq), advisory: None }
                        }
                        _ => ScriptResponse::Released,
                    };
                    let _ = ipc_bg.write_response(&env.req_id, &resp);
                }
                tokio::time::sleep(Duration::from_millis(15)).await;
            }
        });

        let mut ts = now_unix_ms();
        let mut next_ts = || {
            ts += 1_000;
            ts
        };

        // 1. Flight-only order with when_attacked = leave and max_death_chance = 0.15 is accepted
        //    on both Order::Fly and ScriptRequest::Fly without Fire or AttackPlayer.
        let leave_home_json = serde_json::json!({
            "format": 1,
            "name": "Leave Home 15",
            "when_attacked": "leave",
            "max_death_chance": 0.15,
            "steps": [
                {"do": "shield", "up": false},
                {"do": "flight", "to": "home"},
                {"do": "shield", "up": true}
            ]
        })
        .to_string();
        let ans_fly = crew.gets(Order::Fly(leave_home_json), next_ts()).await.unwrap();
        assert_eq!((ans_fly.flies.as_deref(), ans_fly.refused.as_deref()), (Some("Leave Home 15"), None));

        let leave_steps = gmind_mission::parse_mission_str(
            r#"[{"do": "shield", "up": false}, {"do": "flight", "to": "home"}, {"do": "shield", "up": true}]"#,
        )
        .unwrap();
        let mk_req = |order_id: &str,
                      steps: Vec<gmind_mission::MissionStep>,
                      when_attacked: Option<gmind_mission::WhenAttacked>,
                      max_death_chance: Option<f64>| ScriptRequest::Fly {
            script_id: "risk-script".into(),
            claim_seq: None,
            order_id: order_id.into(),
            steps,
            requires: Default::default(),
            when_attacked,
            max_death_chance,
            raider_outlook_s: None, loot_kills: None, max_gear_loss_chance: None,
            avoid_zones: Vec::new(),
            override_escape: false,
            shield_on_failure: false,
            fuel_reserve_kg: None,
            return_casts: None,
            max_shell_injuries: None,
            on_stranger: None,
            on_escape: None,
            check_in_every_s: None,
            stuck_after_check_ins: None,
            switch_wait_s: None,
            max_online_leaps: None,
            allow_rights: Vec::new(),
            mode: ClaimMode::Normal,
        };
        let ans_script = crew
            .gets(
                Order::Script(mk_req(
                    "risk-script:1",
                    leave_steps.clone(),
                    Some(gmind_mission::WhenAttacked::Leave),
                    Some(0.15),
                )),
                next_ts(),
            )
            .await
            .unwrap();
        assert!(
            matches!(ans_script.script_response, Some(ScriptResponse::Accepted { .. })),
            "leave-only script order with 0.15 must be accepted: {ans_script:?}"
        );

        // 2. Same 0.15 limit with when_attacked = defend or an attack step is refused without
        //    Fire and AttackPlayer (even when Fire alone is granted for the NPC drill).
        let ans_defend = crew
            .gets(
                Order::Script(mk_req(
                    "risk-script:2",
                    leave_steps,
                    Some(gmind_mission::WhenAttacked::Defend),
                    Some(0.15),
                )),
                next_ts(),
            )
            .await
            .unwrap();
        assert!(
            matches!(
                ans_defend.script_response,
                Some(ScriptResponse::Outcome { ref outcome, .. }) if outcome.reason == "missing_right"
            ),
            "when_attacked=defend with 0.15 must be refused: {ans_defend:?}"
        );

        crew.grants(&[Right::Fire]);
        let drill_steps = gmind_mission::parse_mission_str(r#"[{"do": "kite_drill"}]"#).unwrap();
        let ans_drill_default = crew
            .gets(
                Order::Script(mk_req(
                    "risk-script:3",
                    drill_steps.clone(),
                    Some(gmind_mission::WhenAttacked::Leave),
                    Some(0.15),
                )),
                next_ts(),
            )
            .await
            .unwrap();
        assert!(
            matches!(
                ans_drill_default.script_response,
                Some(ScriptResponse::Outcome { ref outcome, .. }) if outcome.reason == "missing_right"
            ),
            "NPC drill with 0.15 must be refused under default 0.10 threshold: {ans_drill_default:?}"
        );

        // 3. Raising fight_risk_rights_above = 0.25 in owner overlay.toml lets 0.15 pass with Fire
        //    alone, while 0.30 still requires AttackPlayer.
        std::fs::write(&overlay_path, "fight_risk_rights_above = 0.25\n").unwrap();
        let ans_drill_raised = crew
            .gets(
                Order::Script(mk_req(
                    "risk-script:4",
                    drill_steps.clone(),
                    Some(gmind_mission::WhenAttacked::Leave),
                    Some(0.15),
                )),
                next_ts(),
            )
            .await
            .unwrap();
        assert!(
            matches!(ans_drill_raised.script_response, Some(ScriptResponse::Accepted { .. })),
            "NPC drill with 0.15 must pass when fight_risk_rights_above=0.25: {ans_drill_raised:?}"
        );
        let ans_drill_over = crew
            .gets(
                Order::Script(mk_req(
                    "risk-script:5",
                    drill_steps.clone(),
                    Some(gmind_mission::WhenAttacked::Leave),
                    Some(0.30),
                )),
                next_ts(),
            )
            .await
            .unwrap();
        assert!(
            matches!(
                ans_drill_over.script_response,
                Some(ScriptResponse::Outcome { ref outcome, .. }) if outcome.reason == "missing_right"
            ),
            "NPC drill with 0.30 must be refused when fight_risk_rights_above=0.25: {ans_drill_over:?}"
        );

        // 4. Lowering fight_risk_rights_above = 0.05 refuses 0.08 without AttackPlayer.
        std::fs::write(&overlay_path, "fight_risk_rights_above = 0.05\n").unwrap();
        let ans_drill_low = crew
            .gets(
                Order::Script(mk_req(
                    "risk-script:6",
                    drill_steps,
                    Some(gmind_mission::WhenAttacked::Leave),
                    Some(0.08),
                )),
                next_ts(),
            )
            .await
            .unwrap();
        assert!(
            matches!(
                ans_drill_low.script_response,
                Some(ScriptResponse::Outcome { ref outcome, .. }) if outcome.reason == "missing_right"
            ),
            "NPC drill with 0.08 must be refused when fight_risk_rights_above=0.05: {ans_drill_low:?}"
        );

        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        let _ = daemon_loop.await;
    }

    #[tokio::test(start_paused = true)]
    async fn broken_overlay_or_never_attack_keeps_accepted_missions_and_stop_and_uses_last_good_overlay() {
        // 1. Corrupt overlay.toml or corrupt sibling never-attack.json takes no accepted routine
        //    mission off the stack in take_off_lapsed.
        for (tag, file, text) in [
            ("overlay.toml", "overlay.toml", "[fuel]\n[fuel]\n"),
            ("never-attack.json", "never-attack.json", "{\"never_"),
        ] {
            let crew = Crew::new().await;
            let overlay = crew.cockpit.overlay.clone().unwrap();
            std::fs::write(&overlay, "min_player_clearance_m = 1000.0\n").unwrap();
            crew.gets(Order::Fly(mission("his", wait())), now_unix_ms()).await.unwrap();
            assert_eq!(crew.stack(), ["his"], "{tag}: before");
            std::fs::write(overlay.with_file_name(file), text).unwrap();
            let told = std::cell::RefCell::new(Vec::new());
            let tell = |_: &str, _: Value, words: &str| told.borrow_mut().push(words.to_owned());
            crew.cockpit.take_off_lapsed(&tell).await.unwrap();
            assert_eq!(crew.stack(), ["his"], "{tag}: accepted mission must stay on stack");
            assert!(told.borrow().is_empty(), "{tag}: expected no lapse notice, got {:?}", told.borrow());
        }

        // 2. Corrupt overlay.toml leaves Order::Stop working and keeps judging new orders by the
        //    last good overlay (same as the daemon).
        {
            let crew = Crew::new().await;
            let overlay = crew.cockpit.overlay.clone().unwrap();
            crew.gets(Order::Fly(mission("his", wait())), now_unix_ms()).await.unwrap();
            std::fs::write(&overlay, "[fuel]\n[fuel]\n").unwrap();
            let stop_ans = crew.gets(Order::Stop(Some("his".into())), now_unix_ms() + 1_000).await.unwrap();
            assert!(stop_ans.refused.is_none(), "Stop must succeed with broken overlay: {stop_ans:?}");
            assert_eq!(stop_ans.took_off, vec!["his".to_owned()]);
            assert!(crew.stack().is_empty(), "Stop must remove mission from stack");

            let fly_ans = crew.gets(Order::Fly(mission("next", wait())), now_unix_ms() + 2_000).await.unwrap();
            assert!(fly_ans.refused.is_none(), "routine Fly should use last-good overlay: {fly_ans:?}");
            assert_eq!(fly_ans.flies.as_deref(), Some("next"));
        }

        // 3. Last-good overlay rights threshold stays enforced while overlay.toml is broken, and
        //    refreshes once overlay.toml is repaired.
        {
            let crew = Crew::new().await;
            crew.grants(&[Right::Fire]);
            let overlay = crew.cockpit.overlay.clone().unwrap();
            std::fs::write(&overlay, "fight_risk_rights_above = 0.05\n").unwrap();
            let drill_08 = json!({
                "format": 1,
                "name": "Drill 08",
                "when_attacked": "leave",
                "max_death_chance": 0.08,
                "steps": [{"do": "kite_drill", "types": ["Raider"]}]
            })
            .to_string();
            let first = crew.gets(Order::Fly(drill_08.clone()), now_unix_ms()).await.unwrap();
            assert!(first.refused.as_deref().is_some_and(|r| r.contains("attack-player")), "{first:?}");

            // Break overlay.toml: last-good threshold 0.05 still refuses 0.08 without AttackPlayer,
            // while a leave-only mission with 0.15 still passes.
            std::fs::write(&overlay, "[fuel]\n[fuel]\n").unwrap();
            let still_refused = crew.gets(Order::Fly(drill_08.clone()), now_unix_ms() + 1_000).await.unwrap();
            assert!(still_refused.refused.as_deref().is_some_and(|r| r.contains("attack-player")), "{still_refused:?}");
            let leave_15 = json!({
                "format": 1,
                "name": "Leave 15",
                "when_attacked": "leave",
                "max_death_chance": 0.15,
                "steps": [{"do": "wait", "seconds": 10, "reason": "hold_in_shade", "until": "timer_elapsed"}]
            })
            .to_string();
            let leave_ok = crew.gets(Order::Fly(leave_15), now_unix_ms() + 2_000).await.unwrap();
            assert!(leave_ok.refused.is_none(), "leave-only 0.15 must still pass: {leave_ok:?}");

            // Repair overlay.toml to 0.25: 0.08 drill is now accepted.
            std::fs::write(&overlay, "fight_risk_rights_above = 0.25\n").unwrap();
            let after_fix = crew.gets(Order::Fly(drill_08), now_unix_ms() + 3_000).await.unwrap();
            assert!(after_fix.refused.is_none(), "repaired overlay must refresh cache: {after_fix:?}");
        }

        // 4. Even if overlay.toml was broken before any good read (empty cache), Stop still works,
        //    take_off_lapsed strips no accepted routine mission, and a new Fly fails closed.
        {
            let crew = Crew::new().await;
            let overlay = crew.cockpit.overlay.clone().unwrap();
            crew.gets(Order::Fly(mission("pre", wait())), now_unix_ms()).await.unwrap();
            std::fs::write(&overlay, "[fuel]\n[fuel]\n").unwrap();
            // Simulate a fresh Cockpit with an empty overlay_cache.
            let fresh = Cockpit {
                overlay_cache: OverlayCache::default(),
                ..crew.cockpit.clone()
            };
            let told = std::cell::RefCell::new(Vec::new());
            let tell = |_: &str, _: Value, words: &str| told.borrow_mut().push(words.to_owned());
            fresh.take_off_lapsed(&tell).await.unwrap();
            assert_eq!(crew.stack(), ["pre"], "fresh cockpit with broken overlay must not drop accepted mission");
            assert!(told.borrow().is_empty(), "{:?}", told.borrow());

            let cfg = CommsConfig::load(&crew.alice.config).unwrap();
            let fly_ev = crew.gives(Order::Fly(mission("blocked", wait())), now_unix_ms() + 1_000);
            let fly_ans = fresh.take(&cfg, &crew.alice.keys(), &fly_ev).await.unwrap();
            assert!(fly_ans.refused.is_some(), "new Fly with no cached overlay and broken overlay.toml should fail closed: {fly_ans:?}");

            let stop_ev = crew.gives(Order::Stop(Some("pre".into())), now_unix_ms() + 2_000);
            let stop_ans = fresh.take(&cfg, &crew.alice.keys(), &stop_ev).await.unwrap();
            assert!(stop_ans.refused.is_none(), "Stop must work even with empty overlay cache: {stop_ans:?}");
            assert_eq!(stop_ans.took_off, vec!["pre".to_owned()]);
            assert!(crew.stack().is_empty());
        }
    }

    #[tokio::test]
    async fn remote_fly_with_shield_on_failure_requires_shield_right() {
        // Bob is allowed to fly, but NOT granted Right::Shield.
        let crew = Crew::new().await;
        crew.grants(&[]);
        let req = ScriptRequest::Fly {
            script_id: "s".into(),
            claim_seq: None,
            mode: ClaimMode::Normal,
            order_id: "s:1".into(),
            steps: gmind_mission::parse_mission_str(
                r#"[{"do": "wait", "seconds": 5, "reason": "hold_in_shade", "until": "timer_elapsed"}]"#,
            )
            .unwrap(),
            requires: Default::default(),
            when_attacked: None,
            max_death_chance: None, raider_outlook_s: None, loot_kills: None, max_gear_loss_chance: None,
            avoid_zones: Vec::new(),
            override_escape: false,
            shield_on_failure: true,
            allow_rights: Vec::new(),
            fuel_reserve_kg: None,
            return_casts: None,
            max_shell_injuries: None,
            on_stranger: None,
            on_escape: None,
            check_in_every_s: None,
            stuck_after_check_ins: None,
            switch_wait_s: None,
            max_online_leaps: None,
        };
        let ans = crew.gets(Order::Script(req), now_unix_ms()).await.unwrap();
        let ScriptResponse::Outcome { outcome, .. } = ans.script_response.as_ref().unwrap() else {
            panic!("expected refusal Outcome without Right::Shield, got {ans:?}");
        };
        assert_eq!(outcome.state, gmind_mission::OrderState::Refused);
        assert_eq!(outcome.reason, "missing_right");
        assert!(outcome.text.contains("shield"), "{outcome:?}");
    }

    #[tokio::test]
    async fn remote_script_fly_allows_live_target_id_and_refuses_strict_errors() {
        let crew = Crew::new().await;
        crew.grants(&[]);
        let ipc = ScriptIpcPaths::from_status_file(&crew.cockpit.status);
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_bg = std::sync::Arc::clone(&stop);
        let ipc_bg = ipc.clone();
        let daemon_loop = tokio::spawn(async move {
            let mut seq = 0u64;
            while !stop_bg.load(std::sync::atomic::Ordering::Relaxed) {
                for env in ipc_bg.drain_requests() {
                    let resp = match env.request {
                        ScriptRequest::Fly { order_id, .. } => {
                            seq += 1;
                            ScriptResponse::Accepted { order_id, claim_seq: Some(seq), advisory: None }
                        }
                        _ => ScriptResponse::Released,
                    };
                    let _ = ipc_bg.write_response(&env.req_id, &resp);
                }
                tokio::time::sleep(Duration::from_millis(15)).await;
            }
        });
        let mk_req = |order_id: &str, steps: Vec<gmind_mission::MissionStep>| ScriptRequest::Fly {
            script_id: "survey-script".into(),
            claim_seq: None,
            mode: ClaimMode::Normal,
            order_id: order_id.into(),
            steps,
            requires: Default::default(),
            when_attacked: Some(gmind_mission::WhenAttacked::Leave),
            max_death_chance: None, raider_outlook_s: None, loot_kills: None, max_gear_loss_chance: None,
            avoid_zones: Vec::new(),
            override_escape: false,
            shield_on_failure: false,
            allow_rights: Vec::new(),
            fuel_reserve_kg: None,
            return_casts: None,
            max_shell_injuries: None,
            on_stranger: None,
            on_escape: None,
            check_in_every_s: None,
            stuck_after_check_ins: None,
            switch_wait_s: None,
            max_online_leaps: None,
        };
        let mut ts = now_unix_ms();
        let mut next_ts = || {
            ts += 1_000;
            ts
        };

        // 1. Live cast(target_id=..., refuel=true) + look() passes both validate_remote_script_request
        //    and Cockpit::carry_out_script (non_portable_id downgraded to warning like lint_single_order).
        let live_steps = gmind_mission::parse_mission_str(
            r#"[{"do": "cast", "target_id": 700001, "refuel": true}, {"do": "look"}]"#,
        )
        .unwrap();
        let live_req = mk_req("survey-script:1", live_steps);
        validate_remote_script_request(&live_req).unwrap();
        let ans_ok = crew.gets(Order::Script(live_req), next_ts()).await.unwrap();
        assert!(
            matches!(ans_ok.script_response, Some(ScriptResponse::Accepted { .. })),
            "remote ScriptRequest::Fly with live cast target_id must be accepted: {ans_ok:?}"
        );

        // 2. raw_call, risk_override, and non_portable_path remain strictly refused on both
        //    validate_remote_script_request and Cockpit::carry_out_script.
        for (idx, (steps_json, expected_code)) in [
            (r#"[{"do": "call", "command": "stop_ship", "arguments": {}}]"#, "raw_call"),
            (
                r#"[{"do": "wait", "seconds": 5, "reason": "hold_in_shade", "until": "timer_elapsed", "accept_risk": true}]"#,
                "risk_override",
            ),
            (
                r#"[{"do": "backtrack", "log_path": "/tmp/example.ndjson"}]"#,
                "non_portable_path",
            ),
        ]
        .into_iter()
        .enumerate()
        {
            let bad_steps = gmind_mission::parse_mission_str(steps_json).unwrap();
            let bad_req = mk_req(&format!("survey-script:bad-{idx}"), bad_steps);
            let err = validate_remote_script_request(&bad_req)
                .unwrap_err()
                .to_string();
            assert!(
                err.contains(expected_code),
                "expected {expected_code} from validate_remote_script_request, got: {err}"
            );
            let ans_bad = crew.gets(Order::Script(bad_req), next_ts()).await.unwrap();
            assert!(
                ans_bad
                    .refused
                    .as_deref()
                    .is_some_and(|r| r.contains(expected_code)),
                "expected {expected_code} refusal from Cockpit::carry_out_script, got: {ans_bad:?}"
            );
        }

        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        let _ = daemon_loop.await;
    }

    struct CountingProxy {
        url: String,
        active: Arc<std::sync::atomic::AtomicUsize>,
        accepted: Arc<std::sync::atomic::AtomicUsize>,
        task: tokio::task::JoinHandle<()>,
    }

    impl CountingProxy {
        async fn start(backend_url: &str, handshake_delay: Duration) -> Self {
            let backend_addr = backend_url.trim_start_matches("ws://").to_owned();
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let url = format!("ws://{addr}");
            let active = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let accepted = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let active_loop = Arc::clone(&active);
            let accepted_loop = Arc::clone(&accepted);
            let task = tokio::spawn(async move {
                struct ActiveGuard(Arc<std::sync::atomic::AtomicUsize>);
                impl Drop for ActiveGuard {
                    fn drop(&mut self) {
                        self.0.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                    }
                }
                while let Ok((mut client, _)) = listener.accept().await {
                    accepted_loop.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    active_loop.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    let guard = ActiveGuard(Arc::clone(&active_loop));
                    let backend = backend_addr.clone();
                    tokio::spawn(async move {
                        let _guard = guard;
                        if !handshake_delay.is_zero() {
                            tokio::time::sleep(handshake_delay).await;
                        }
                        let Ok(mut upstream) = tokio::net::TcpStream::connect(&backend).await else {
                            return;
                        };
                        let _ = tokio::io::copy_bidirectional(&mut client, &mut upstream).await;
                    });
                }
            });
            Self { url, active, accepted, task }
        }

        fn active(&self) -> usize {
            self.active.load(std::sync::atomic::Ordering::SeqCst)
        }

        fn accepted(&self) -> usize {
            self.accepted.load(std::sync::atomic::Ordering::SeqCst)
        }
    }

    impl Drop for CountingProxy {
        fn drop(&mut self) {
            self.task.abort();
        }
    }

    #[tokio::test]
    async fn order_sender_reuses_connections_for_50_orders_and_closes_cleanly() {
        let (_relay, backend_url) = relay(LocalRelayBuilder::default).await;
        let ears_proxy = CountingProxy::start(&backend_url, Duration::ZERO).await;
        let post_proxy = CountingProxy::start(&backend_url, Duration::ZERO).await;

        let dir = tempfile::tempdir().unwrap();
        let alice = Member::new(dir.path(), "alice", &[&post_proxy.url]).await;
        let carol = Member::new(dir.path(), "carol", &[&post_proxy.url]).await;
        let dave = Member::new(dir.path(), "dave", &[&post_proxy.url]).await;
        let bob = Member::new(dir.path(), "bob", &[&backend_url]).await;
        alice.knows(&[("bob", &bob)]);
        carol.knows(&[("bob", &bob)]);
        bob.knows(&[("Alice", &alice), ("Carol", &carol), ("Dave", &dave)]);
        for member in [&alice, &carol, &dave, &bob] {
            member.publishes(&[], &[]).await;
        }
        // Keep ship daemons directly on `backend_url` while their published kind 10050 points Bob's
        // `Post` at `post_proxy`, and route Bob's local `ears` client through `ears_proxy`.
        for member in [&alice, &carol, &dave] {
            crate::update_relays(
                &member.config,
                std::slice::from_ref(&backend_url),
                std::slice::from_ref(&post_proxy.url),
                false,
                None,
            )
            .await
            .unwrap();
        }
        crate::update_relays(
            &bob.config,
            std::slice::from_ref(&ears_proxy.url),
            std::slice::from_ref(&backend_url),
            false,
            None,
        )
        .await
        .unwrap();
        share_ship(&alice.config, &alice.roster, "bob", 1, Some(vec![])).unwrap();
        share_ship(&carol.config, &carol.roster, "bob", 1, Some(vec![])).unwrap();

        let spawn_daemon = |dir: &Path, name: &str, member: &Member| {
            let folder = dir.join(format!("daemon-{name}"));
            std::fs::create_dir(&folder).unwrap();
            let cockpit = Cockpit {
                config: member.config.clone(),
                roster: member.roster.clone(),
                stack: folder.join("stack.toml"),
                status: folder.join("status.json"),
                missions: folder.join("missions"),
                overlay: Some(folder.join("overlay.toml")),
                overlay_cache: OverlayCache::default(),
                shields_out: None,
                is_seen: true,
            };
            let log = folder.join("watch.ndjson");
            let sink = LogSink::spawn(&log, "daemon").unwrap();
            let writes = sink.clone();
            let tell = move |kind: &str, record: Value, _: &str| writes.write("decision", kind, record);
            let takes = tokio::spawn(cockpit.take_orders(tell));
            let shows = tokio::spawn(show_ship(
                member.config.clone(),
                member.roster.clone(),
                log,
                Duration::from_millis(1_200),
                |_: &str, _: Option<&str>| {},
            ));
            (takes, shows, sink)
        };
        let (a_takes, a_shows, _a_sink) = spawn_daemon(dir.path(), "alice", &alice);
        let (c_takes, c_shows, _c_sink) = spawn_daemon(dir.path(), "carol", &carol);
        tokio::time::sleep(Duration::from_millis(150)).await;

        let fly = |id: &str| Order::Fly(mission(id, wait()));
        let jump = |id: &str| Order::Fly(mission(id, json!([{"do": "jump", "gate_to": "SYS-B"}])));

        let sender = OrderSender::new(bob.config.clone(), bob.roster.clone());
        let first = sender.order("alice", fly("first")).await.unwrap();
        assert_eq!(first.flies.as_deref(), Some("first"));
        tokio::time::sleep(Duration::from_millis(200)).await;
        let ears_baseline = ears_proxy.active();
        let post_baseline = post_proxy.active();
        assert!(ears_baseline > 0, "expected active ears proxy connection after first order");
        assert!(post_baseline > 0, "expected active post proxy connection after first order");

        // Concurrent orders to two different ships share the same connections and keep answers separate.
        let (a_ans, c_ans) = tokio::join!(
            sender.order("alice", fly("conc-alice")),
            sender.order("carol", fly("conc-carol")),
        );
        assert_eq!(a_ans.unwrap().flies.as_deref(), Some("conc-alice"));
        assert_eq!(c_ans.unwrap().flies.as_deref(), Some("conc-carol"));

        // 2 refused orders + 2 unanswered orders (to dave, who has no daemon) + 43 accepted orders = 50 total.
        let refused_out = futures_util::future::join_all([
            sender.order("alice", jump("refused-1")),
            sender.order("carol", jump("refused-2")),
        ])
        .await;
        for ans in refused_out {
            assert!(ans.unwrap().refused.is_some());
        }

        let unanswered = futures_util::future::join_all([
            sender.order("dave", fly("unanswered-1")),
            sender.order("dave", fly("unanswered-2")),
        ])
        .await;
        for res in unanswered {
            let err = res.unwrap_err().to_string();
            assert!(err.contains("no answer came within"), "{err}");
        }

        for batch_start in (0..43).step_by(10) {
            let batch_end = (batch_start + 10).min(43);
            let futs = (batch_start..batch_end).map(|idx| {
                let target = if idx % 2 == 0 { "alice" } else { "carol" };
                let id = format!("bulk-{idx}");
                let sender = &sender;
                async move {
                    let ans = sender.order(target, fly(&id)).await.unwrap();
                    assert_eq!(ans.flies.as_deref(), Some(id.as_str()));
                }
            });
            futures_util::future::join_all(futs).await;
        }

        tokio::time::sleep(Duration::from_millis(200)).await;
        let ears_after = ears_proxy.active();
        let post_after = post_proxy.active();
        assert!(
            ears_after <= ears_baseline,
            "expected no more ears connections after 50 orders ({ears_after}) than after one ({ears_baseline})"
        );
        assert!(
            post_after <= post_baseline,
            "expected no more post connections after 50 orders ({post_after}) than after one ({post_baseline})"
        );

        sender.close().await;
        let closed = tokio::time::timeout(Duration::from_secs(3), async {
            while ears_proxy.active() > 0 || post_proxy.active() > 0 {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await;
        assert!(
            closed.is_ok(),
            "expected 0 open proxy connections after close, got ears={} post={}",
            ears_proxy.active(),
            post_proxy.active()
        );

        a_takes.abort();
        a_shows.abort();
        c_takes.abort();
        c_shows.abort();
    }

    #[tokio::test]
    async fn order_ship_with_slow_handshake_relay_leaks_no_connections() {
        let (_fast_relay, fast_backend_url) = relay(LocalRelayBuilder::default).await;
        let (_slow_relay, slow_backend_url) = relay(LocalRelayBuilder::default).await;
        let fast_proxy = CountingProxy::start(&fast_backend_url, Duration::ZERO).await;
        let post_proxy = CountingProxy::start(&fast_backend_url, Duration::ZERO).await;
        let slow_proxy = CountingProxy::start(&slow_backend_url, Duration::from_millis(1_500)).await;

        let dir = tempfile::tempdir().unwrap();
        let bob = Member::new(dir.path(), "bob", &[&fast_backend_url]).await;
        let mut ships = Vec::new();
        for s in 0..5 {
            let name = format!("ship-{s}");
            let member = Member::new(dir.path(), &name, &[&post_proxy.url, &slow_proxy.url]).await;
            member.knows(&[("bob", &bob)]);
            member.publishes(&[], &[]).await;
            // Keep ship daemons on `fast_backend_url` while their kind 10050 routes Bob's `Post`
            // through both `post_proxy` and `slow_proxy`.
            crate::update_relays(
                &member.config,
                std::slice::from_ref(&fast_backend_url),
                &[post_proxy.url.clone(), slow_proxy.url.clone()],
                false,
                None,
            )
            .await
            .unwrap();
            share_ship(&member.config, &member.roster, "bob", 1, Some(vec![])).unwrap();
            ships.push((name, member));
        }
        let bob_peers: Vec<(&str, &Member)> = ships.iter().map(|(n, m)| (n.as_str(), m)).collect();
        bob.knows(&bob_peers);
        bob.publishes(&[], &[]).await;
        // Route only Bob's local client through `fast_proxy` and `slow_proxy` so ship daemons stay on `fast_backend_url`.
        crate::update_relays(
            &bob.config,
            &[fast_proxy.url.clone(), slow_proxy.url.clone()],
            std::slice::from_ref(&fast_backend_url),
            false,
            None,
        )
        .await
        .unwrap();

        let mut tasks = Vec::new();
        let mut sinks = Vec::new();
        for (name, member) in &ships {
            let folder = dir.path().join(format!("daemon-{name}"));
            std::fs::create_dir(&folder).unwrap();
            let cockpit = Cockpit {
                config: member.config.clone(),
                roster: member.roster.clone(),
                stack: folder.join("stack.toml"),
                status: folder.join("status.json"),
                missions: folder.join("missions"),
                overlay: Some(folder.join("overlay.toml")),
                overlay_cache: OverlayCache::default(),
                shields_out: None,
                is_seen: true,
            };
            let log = folder.join("watch.ndjson");
            let sink = LogSink::spawn(&log, "daemon").unwrap();
            let writes = sink.clone();
            let tell = move |kind: &str, record: Value, _: &str| writes.write("decision", kind, record);
            tasks.push(tokio::spawn(cockpit.take_orders(tell)));
            tasks.push(tokio::spawn(show_ship(
                member.config.clone(),
                member.roster.clone(),
                log,
                Duration::from_millis(1_200),
                |_: &str, _: Option<&str>| {},
            )));
            sinks.push(sink);
        }
        tokio::time::sleep(Duration::from_millis(150)).await;

        let fly = |id: &str| Order::Fly(mission(id, wait()));
        // 10 rounds x 5 distinct ships = 50 order_ship calls, spaced by >1s per ship so NIP-33
        // replaceable `order` events get strictly newer `created_at` seconds on each ship.
        for round in 0u64..10 {
            let round_start = Instant::now();
            let calls = (0usize..5).map(|s| {
                let idx = round * 5 + s as u64;
                let config = bob.config.clone();
                let roster = bob.roster.clone();
                let target = format!("ship-{s}");
                let id = format!("slow-{idx}");
                async move {
                    let ans = order_ship(&config, &roster, &target, fly(&id)).await.unwrap();
                    assert_eq!(ans.flies.as_deref(), Some(id.as_str()));
                }
            });
            futures_util::future::join_all(calls).await;
            let elapsed = round_start.elapsed();
            if round < 9 && elapsed < Duration::from_millis(1_100) {
                tokio::time::sleep(Duration::from_millis(1_100) - elapsed).await;
            }
        }

        // Wait longer than handshake_delay so any leaked connecting task would complete and remain open.
        tokio::time::sleep(Duration::from_millis(2_000)).await;
        assert!(slow_proxy.accepted() > 0, "expected slow relay to be dialed");
        assert!(post_proxy.accepted() > 0, "expected post relay to be dialed");
        assert_eq!(slow_proxy.active(), 0, "slow relay connections leaked");
        assert_eq!(fast_proxy.active(), 0, "fast relay connections leaked");
        assert_eq!(post_proxy.active(), 0, "post relay connections leaked");

        for task in tasks {
            task.abort();
        }
    }
}

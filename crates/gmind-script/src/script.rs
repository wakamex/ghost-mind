//! Embedded Python (`monty` 1.7.0) script runner executed in a separate `gmind run` process beside
//! the daemon.
//!
//! Exposes host bindings to scripts:
//! - `fly(*steps, requires=..., when_attacked=..., max_death_chance=..., avoid_zones=...)`
//! - `see(what)` for `"ship"`, `"hold"`, `"surroundings"`, `"machines"`, or `"sections"`
//! - `progress(counts=None, **kw)` (reports script-owned progress counts to daemon telemetry)
//! - `stuck(reason)` (ends the script as stuck with its own reason and asks gmind to get the ship safe)
//! - `sleep(seconds)` (sends daemon heartbeats while sleeping so a long sleep keeps the claim)
//! - `plan_tour(targets, start=None, return_home=False, edges=None)` (Graph TSP over Stargate links)
//! - `plan_sweep(sites, entry=None, exit=None, star=None, min_standoff_m=None)` (1-cone standoff set-cover)
//! - `args` (parsed caller JSON/key=value dictionary)
//!
//! Plus one step-builder function per typed step kind in [`STEP_DOCS`].

use gmind_spec::duel::WhenAttacked;
use gmind_spec::mission::Requirements;
use gmind_spec::overlay::AvoidZone;
use gmind_spec::policy_fn::PolicyFn;
use gmind_spec::resolve::parse_vec3;
use gmind_spec::script_ipc::{
    ClaimMode, OrderOutcome, ScriptIpcPaths, ScriptRequest, ScriptResponse,
};
use gmind_spec::step::{MissionStep, Right, STEP_DOCS, Step, mission_json_schema};
use anyhow::{Context, Result, anyhow, bail};
use monty::{MontyRun, RunProgress};
use monty_types::{
    CompileOptions, ExtFunctionResult, MontyObject, NameLookupResult, PrintWriter, ResourceLimits,
    ResourceTracker,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::OnceLock;
use std::time::Duration;

/// Default per-turn CPU/wall compute budget between host calls (`fly` / `see` / `sleep`).
/// Waiting inside host calls does not count against this limit.
pub const DEFAULT_MAX_TURN_DURATION: Duration = Duration::from_secs(5);
/// Default Python call-stack recursion limit.
pub const DEFAULT_MAX_RECURSION_DEPTH: usize = 64;
/// Default memory ceiling (64 MiB; enforced when `monty-alloc` is armed or by OS limits).
pub const DEFAULT_MAX_MEMORY_BYTES: usize = 64 * 1024 * 1024;
/// How often `sleep()` sends a heartbeat to keep the script's ship claim alive.
pub const DEFAULT_HEARTBEAT_INTERVAL: Duration = Duration::from_secs(15);
/// How often `fly()` polls the daemon for a running order's outcome.
pub const DEFAULT_POLL_INTERVAL: Duration = Duration::from_millis(200);
/// Default per-IPC round-trip timeout (tolerates a multi-minute safety escape or daemon restart/swap).
pub const DEFAULT_IPC_TIMEOUT: Duration = Duration::from_secs(300);

/// Options attached to a single `fly(...)` call from a script.
#[derive(Debug, Clone, Default)]
pub struct FlyOptions {
    pub requires: Requirements,
    pub when_attacked: Option<WhenAttacked>,
    pub max_death_chance: Option<f64>,
    pub raider_outlook_s: Option<f64>,
    pub loot_kills: Option<gmind_spec::kills::LootKills>,
    pub max_gear_loss_chance: Option<f64>,
    pub avoid_zones: Vec<AvoidZone>,
    pub override_escape: bool,
    pub shield_on_failure: bool,
    pub fuel_reserve_kg: Option<f64>,
    pub return_casts: Option<u32>,
    pub max_shell_injuries: Option<f64>,
    pub on_stranger: Option<PolicyFn>,
    pub on_escape: Option<PolicyFn>,
    pub check_in_every_s: Option<f64>,
    pub stuck_after_check_ins: Option<u32>,
    pub switch_wait_s: Option<f64>,
    pub max_online_leaps: Option<usize>,
}

/// Result of a heartbeat sent by a sleeping or active script.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HeartbeatStatus {
    Alive,
    Evicted(String),
}

/// Result of a script-marked `safe_point()` check against the daemon.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SafePointStatus {
    Continue,
    SwitchRequested {
        to_job: Option<String>,
        reason: Option<String>,
    },
    Evicted(String),
}

/// Daemon acknowledgement after a script ends itself via `stuck(reason)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StuckOutcome {
    Accepted { reason: String, safe_action: String },
    Evicted(String),
}

/// Transport backing a running script (local daemon IPC spool or remote `comms` relay).
#[allow(async_fn_in_trait)]
pub trait ScriptTransport {
    async fn fly(
        &mut self,
        order_id: &str,
        steps: Vec<MissionStep>,
        opts: FlyOptions,
    ) -> Result<OrderOutcome>;
    async fn see(&mut self, what: &str) -> Result<Value>;
    async fn heartbeat(&mut self) -> Result<HeartbeatStatus>;
    async fn heartbeat_sleeping(
        &mut self,
        _sleep: Option<gmind_spec::script_ipc::ScriptSleepInfo>,
    ) -> Result<HeartbeatStatus> {
        self.heartbeat().await
    }
    async fn progress(&mut self, _counts: BTreeMap<String, f64>) -> Result<HeartbeatStatus> {
        self.heartbeat().await
    }
    async fn safe_point(&mut self, _order_id: Option<&str>) -> Result<SafePointStatus> {
        match self.heartbeat().await? {
            HeartbeatStatus::Alive => Ok(SafePointStatus::Continue),
            HeartbeatStatus::Evicted(why) => Ok(SafePointStatus::Evicted(why)),
        }
    }
    async fn stuck(&mut self, reason: &str) -> Result<StuckOutcome> {
        let _ = self.release().await;
        Ok(StuckOutcome::Accepted {
            reason: reason.to_owned(),
            safe_action: "already_safe".to_owned(),
        })
    }
    async fn release(&mut self) -> Result<()>;
    /// True when the daemon has granted this transport an active ship claim (`claim_seq.is_some()`).
    fn has_claim(&self) -> bool;
}

/// Local daemon transport backed by the cross-platform atomic-file spool in `<daemon_dir>/script_ipc`.
pub struct LocalDaemonTransport {
    pub ipc: ScriptIpcPaths,
    pub script_id: String,
    pub claim_seq: Option<u64>,
    pub mode: ClaimMode,
    pub allow_rights: Vec<Right>,
    pub poll_interval: Duration,
    pub ipc_timeout: Duration,
    req_counter: u64,
}

impl LocalDaemonTransport {
    pub fn new(
        ipc: ScriptIpcPaths,
        script_id: String,
        mode: ClaimMode,
        allow_rights: Vec<Right>,
    ) -> Self {
        Self {
            ipc,
            script_id,
            claim_seq: None,
            mode,
            allow_rights,
            poll_interval: DEFAULT_POLL_INTERVAL,
            ipc_timeout: DEFAULT_IPC_TIMEOUT,
            req_counter: 0,
        }
    }

    fn next_req_id(&mut self) -> String {
        self.req_counter += 1;
        format!("{}-r{}", self.script_id, self.req_counter)
    }
}

impl ScriptTransport for LocalDaemonTransport {
    async fn fly(
        &mut self,
        order_id: &str,
        steps: Vec<MissionStep>,
        opts: FlyOptions,
    ) -> Result<OrderOutcome> {
        let mut advisory: Option<String> = None;
        loop {
            let req_id = self.next_req_id();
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
            match self.ipc.round_trip(&req_id, req, self.ipc_timeout).await? {
                ScriptResponse::Accepted { claim_seq, advisory: adv, .. } => {
                    if claim_seq.is_some() {
                        self.claim_seq = claim_seq;
                    }
                    advisory = adv;
                    break;
                }
                ScriptResponse::Queued { .. } => {
                    // Bounded backoff while waiting in `--next` queue for the current holder to release.
                    #[allow(clippy::disallowed_methods)]
                    tokio::time::sleep(self.poll_interval).await;
                }
                ScriptResponse::Outcome { mut outcome, claim_seq } => {
                    if outcome.reason == "ship_lost" {
                        self.claim_seq = None;
                    } else if claim_seq.is_some() {
                        self.claim_seq = claim_seq;
                    }
                    append_advisory(&mut outcome, advisory.as_deref());
                    return Ok(outcome);
                }
                ScriptResponse::Evicted { reason } => {
                    return Ok(OrderOutcome::refused(order_id, "claim_lost", reason, -1));
                }
                ScriptResponse::Error { reason, text } => {
                    return Ok(OrderOutcome::refused(order_id, &reason, text, -1));
                }
                other => {
                    bail!("unexpected daemon response to fly: {other:?}");
                }
            }
        }

        // Poll until the daemon records a terminal outcome (survives daemon restarts/swaps and
        // multi-minute steps inside `carry_out` without tripping IPC timeouts). Fast commands
        // often finish in the same daemon tick that wrote `Accepted`, so check `daemon_state.json`
        // once immediately and poll at 25 ms for the first 2 s before backing off to `poll_interval`.
        let fast_poll = Duration::from_millis(25).min(self.poll_interval);
        let fast_until = tokio::time::Instant::now() + Duration::from_secs(2);
        let mut first_poll = true;
        loop {
            if !first_poll {
                let sleep_for = if tokio::time::Instant::now() < fast_until {
                    fast_poll
                } else {
                    self.poll_interval
                };
                #[allow(clippy::disallowed_methods)]
                tokio::time::sleep(sleep_for).await;
            }
            let peeked = self.ipc.peek_poll_state(&self.script_id, order_id);
            let resp = if first_poll {
                first_poll = false;
                if let Some(resp @ ScriptResponse::Outcome { .. }) = peeked {
                    resp
                } else {
                    continue;
                }
            } else if let Some(peeked) = peeked {
                peeked
            } else {
                let req_id = self.next_req_id();
                let req = ScriptRequest::Poll {
                    script_id: self.script_id.clone(),
                    claim_seq: self.claim_seq,
                    order_id: order_id.to_owned(),
                };
                self.ipc.round_trip(&req_id, req, self.ipc_timeout).await?
            };
            match resp {
                ScriptResponse::Pending { claim_seq, .. } => {
                    if claim_seq.is_some() {
                        self.claim_seq = claim_seq;
                    }
                }
                ScriptResponse::Outcome { mut outcome, claim_seq } => {
                    if outcome.reason == "ship_lost" {
                        self.claim_seq = None;
                    } else if claim_seq.is_some() {
                        self.claim_seq = claim_seq;
                    }
                    append_advisory(&mut outcome, advisory.as_deref());
                    return Ok(outcome);
                }
                ScriptResponse::Evicted { reason } => {
                    return Ok(OrderOutcome::refused(order_id, "claim_lost", reason, -1));
                }
                ScriptResponse::Error { reason, text } => {
                    return Ok(OrderOutcome::refused(order_id, &reason, text, -1));
                }
                other => {
                    bail!("unexpected daemon response to poll: {other:?}");
                }
            }
        }
    }

    async fn see(&mut self, what: &str) -> Result<Value> {
        let req_id = self.next_req_id();
        let req = ScriptRequest::See { what: what.to_owned() };
        match self.ipc.round_trip(&req_id, req, self.ipc_timeout).await? {
            ScriptResponse::Seen { data } => Ok(data),
            ScriptResponse::Error { text, .. } => bail!("{text}"),
            other => bail!("unexpected daemon response to see({what}): {other:?}"),
        }
    }

    async fn heartbeat(&mut self) -> Result<HeartbeatStatus> {
        self.heartbeat_sleeping(None).await
    }

    async fn heartbeat_sleeping(
        &mut self,
        sleep: Option<gmind_spec::script_ipc::ScriptSleepInfo>,
    ) -> Result<HeartbeatStatus> {
        let req_id = self.next_req_id();
        let req = ScriptRequest::Heartbeat {
            script_id: self.script_id.clone(),
            claim_seq: self.claim_seq,
            sleep,
        };
        match self.ipc.round_trip(&req_id, req, self.ipc_timeout).await? {
            ScriptResponse::HeartbeatOk { claim_seq } => {
                if claim_seq.is_some() {
                    self.claim_seq = claim_seq;
                }
                Ok(HeartbeatStatus::Alive)
            }
            ScriptResponse::Evicted { reason } => Ok(HeartbeatStatus::Evicted(reason)),
            ScriptResponse::Error { text, .. } => bail!("{text}"),
            other => bail!("unexpected daemon response to heartbeat: {other:?}"),
        }
    }

    async fn progress(&mut self, counts: BTreeMap<String, f64>) -> Result<HeartbeatStatus> {
        let req_id = self.next_req_id();
        let req = ScriptRequest::Progress {
            script_id: self.script_id.clone(),
            claim_seq: self.claim_seq,
            counts,
        };
        match self.ipc.round_trip(&req_id, req, self.ipc_timeout).await? {
            ScriptResponse::ProgressOk { claim_seq } => {
                if claim_seq.is_some() {
                    self.claim_seq = claim_seq;
                }
                Ok(HeartbeatStatus::Alive)
            }
            ScriptResponse::Evicted { reason } => Ok(HeartbeatStatus::Evicted(reason)),
            ScriptResponse::Error { text, .. } => bail!("{text}"),
            other => bail!("unexpected daemon response to progress: {other:?}"),
        }
    }

    async fn safe_point(&mut self, order_id: Option<&str>) -> Result<SafePointStatus> {
        let req_id = self.next_req_id();
        let req = ScriptRequest::SafePoint {
            script_id: self.script_id.clone(),
            claim_seq: self.claim_seq,
            order_id: order_id.map(str::to_owned),
        };
        match self.ipc.round_trip(&req_id, req, self.ipc_timeout).await? {
            ScriptResponse::SafePointOk { switch_requested, to_job, reason, claim_seq } => {
                if claim_seq.is_some() {
                    self.claim_seq = claim_seq;
                }
                if switch_requested {
                    Ok(SafePointStatus::SwitchRequested { to_job, reason })
                } else {
                    Ok(SafePointStatus::Continue)
                }
            }
            ScriptResponse::Evicted { reason } => Ok(SafePointStatus::Evicted(reason)),
            ScriptResponse::Error { text, .. } => bail!("{text}"),
            other => bail!("unexpected daemon response to safe_point: {other:?}"),
        }
    }

    async fn stuck(&mut self, reason: &str) -> Result<StuckOutcome> {
        let req_id = self.next_req_id();
        let req = ScriptRequest::Stuck {
            script_id: self.script_id.clone(),
            claim_seq: self.claim_seq,
            reason: reason.to_owned(),
        };
        match self.ipc.round_trip(&req_id, req, self.ipc_timeout).await? {
            ScriptResponse::StuckAck { reason, safe_action } => {
                self.claim_seq = None;
                Ok(StuckOutcome::Accepted { reason, safe_action })
            }
            ScriptResponse::Evicted { reason } => {
                self.claim_seq = None;
                Ok(StuckOutcome::Evicted(reason))
            }
            ScriptResponse::Error { text, .. } => bail!("{text}"),
            other => bail!("unexpected daemon response to stuck: {other:?}"),
        }
    }

    async fn release(&mut self) -> Result<()> {
        let req_id = self.next_req_id();
        let req = ScriptRequest::Release {
            script_id: self.script_id.clone(),
            claim_seq: self.claim_seq,
        };
        let _ = self
            .ipc
            .round_trip(&req_id, req, Duration::from_secs(5))
            .await;
        self.claim_seq = None;
        Ok(())
    }

    fn has_claim(&self) -> bool {
        self.claim_seq.is_some()
    }
}

fn append_advisory(outcome: &mut OrderOutcome, advisory: Option<&str>) {
    let Some(note) = advisory.filter(|s| !s.is_empty()) else {
        return;
    };
    if !outcome.text.contains(note) {
        if outcome.text.is_empty() {
            outcome.text = note.to_owned();
        } else {
            outcome.text.push_str("; ");
            outcome.text.push_str(note);
        }
    }
}

/// Configuration for executing one Python script through `monty`.
#[derive(Debug, Clone)]
pub struct ScriptRunConfig {
    pub script_id: String,
    pub filename: String,
    pub args: Value,
    /// Optional loaded spatial atlas providing remembered Stargate links for `plan_tour()`.
    pub atlas: Option<ghost_world::Atlas>,
    pub max_turn_duration: Duration,
    pub max_recursion_depth: usize,
    pub max_memory_bytes: Option<usize>,
    pub heartbeat_interval: Duration,
}

impl Default for ScriptRunConfig {
    fn default() -> Self {
        Self {
            script_id: format!("script-{}", gmind_spec::telemetry::unique_id()),
            filename: "script.py".to_owned(),
            args: json!({}),
            atlas: None,
            max_turn_duration: DEFAULT_MAX_TURN_DURATION,
            max_recursion_depth: DEFAULT_MAX_RECURSION_DEPTH,
            max_memory_bytes: Some(DEFAULT_MAX_MEMORY_BYTES),
            heartbeat_interval: DEFAULT_HEARTBEAT_INTERVAL,
        }
    }
}

/// Summary returned when a script finishes or terminates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScriptReport {
    pub script_id: String,
    pub orders_sent: u64,
    pub completed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evicted_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stuck_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub safe_action: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub progress: Vec<BTreeMap<String, f64>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outcomes: Vec<OrderOutcome>,
}

/// Valid argument names for `see(what)`.
pub const SEE_TOPICS: &[&str] = &["ship", "hold", "surroundings", "machines", "sections", "recipes"];

fn valid_step_names() -> String {
    STEP_DOCS
        .iter()
        .map(|d| d.kind)
        .collect::<Vec<_>>()
        .join(", ")
}

fn build_prelude() -> String {
    let mut prelude = String::from(
        r#"import json

class Trip:
    def __init__(self, state, reason="", text="", step=-1, order_id="", detail=None):
        self.state = state
        self.reason = reason
        self.text = text
        self.step = step
        self.order_id = order_id
        self.detail = detail
        self.done = state == "done"

def _make_step(_name, **fields):
    res = json.loads(_check_step(_name, json.dumps(fields)))
    if "error" in res:
        raise ValueError(res["error"])
    return res["step"]

def _encode_policy(fn, kind):
    if fn is None:
        return None
    if isinstance(fn, str):
        return {"kind": "source", "value": fn}
    if isinstance(fn, dict):
        return {"kind": "object", "value": fn}
    r = repr(fn)
    if r.startswith("<function ") and " at 0x" in r:
        name = r[len("<function "):r.index(" at 0x")]
        if name == "<lambda>":
            raise ValueError(f"{kind} must be a named def function or Python source string, not a lambda")
        return {"kind": "name", "value": name}
    raise ValueError(f"{kind} must be a named def function, Python source string, or None")

def fly(*steps, **options):
    flat = []
    for s in steps:
        if isinstance(s, list):
            for item in s:
                flat.append(item)
        else:
            flat.append(s)
    if "on_stranger" in options:
        options["on_stranger"] = _encode_policy(options["on_stranger"], "on_stranger")
    if "on_escape" in options:
        options["on_escape"] = _encode_policy(options["on_escape"], "on_escape")
    o = json.loads(_fly(json.dumps({"steps": flat, **options})))
    return Trip(o["state"], o.get("reason", ""), o.get("text", ""), o.get("step", -1), o.get("order_id", ""), o.get("detail"))

def see(what):
    res = json.loads(_see(str(what)))
    if isinstance(res, dict) and "__gmind_error__" in res:
        raise ValueError(res["__gmind_error__"])
    return res

def progress(counts=None, **kw):
    """Report progress as a dict of name -> number, e.g. progress({"engines": 3})."""
    merged = {}
    if counts is not None:
        if not isinstance(counts, dict):
            raise ValueError("progress() counts must be a dict of name -> number")
        merged.update(counts)
    merged.update(kw)
    res = json.loads(_progress(json.dumps(merged)))
    if isinstance(res, dict) and "__gmind_error__" in res:
        raise ValueError(res["__gmind_error__"])
    return res

def stuck(reason):
    res = json.loads(_stuck(json.dumps({"reason": reason})))
    if isinstance(res, dict) and "__gmind_error__" in res:
        raise ValueError(res["__gmind_error__"])
    return None

def safe_point(order_id=None):
    res = json.loads(_safe_point(json.dumps({"order_id": order_id})))
    if isinstance(res, dict) and "__gmind_error__" in res:
        raise ValueError(res["__gmind_error__"])
    return bool(res.get("switch_requested", False))

def sleep(seconds, reason=None, until=None):
    res = json.loads(_sleep(json.dumps({
        "seconds": seconds,
        "reason": reason,
        "until": until,
    })))
    if isinstance(res, dict) and "__gmind_error__" in res:
        raise RuntimeError(res["__gmind_error__"])
    return None

def plan_tour(targets, start=None, return_home=False, edges=None):
    res = json.loads(_plan_tour(json.dumps({
        "targets": targets,
        "start": start,
        "return_home": bool(return_home),
        "edges": edges,
    })))
    if isinstance(res, dict) and "__gmind_error__" in res:
        raise ValueError(res["__gmind_error__"])
    return res

def plan_sweep(sites, entry=None, exit=None, star=None, min_standoff_m=None):
    res = json.loads(_plan_sweep(json.dumps({
        "sites": sites,
        "entry": entry,
        "exit": exit,
        "star": star,
        "min_standoff_m": min_standoff_m,
    })))
    if isinstance(res, dict) and "__gmind_error__" in res:
        raise ValueError(res["__gmind_error__"])
    return res

args = json.loads(_args())
"#,
    );
    for doc in STEP_DOCS {
        prelude.push_str(&format!(
            "def {kind}(**fields):\n    return _make_step(\"{kind}\", **fields)\n",
            kind = doc.kind
        ));
    }
    prelude
}

/// Validates a single step constructor call from Python (`kind` + kwargs JSON) against the typed
/// `Step` enum and returns either `{"step": {...}}` or `{"error": "..."}`.
pub fn validate_step_call(kind: &str, fields_json: &str) -> Value {
    let Some(doc) = STEP_DOCS.iter().find(|d| d.kind == kind) else {
        return json!({
            "error": format!("unknown step `{kind}`; valid steps: {}", valid_step_names())
        });
    };
    let mut obj = match serde_json::from_str::<Value>(fields_json) {
        Ok(Value::Object(map)) => map,
        Ok(_) => return json!({"error": format!("step `{kind}` arguments must be keyword fields")}),
        Err(err) => return json!({"error": format!("step `{kind}` invalid JSON arguments: {err}")}),
    };
    obj.insert("do".to_owned(), Value::String(kind.to_owned()));
    let val = Value::Object(obj);
    match serde_json::from_value::<Step>(val.clone()) {
        Ok(_) => json!({"step": val}),
        Err(err) => json!({
            "error": format!("invalid `{kind}` step ({err}); valid fields: {}", doc.fields)
        }),
    }
}

const HOST_FUNCTIONS: &[&str] = &[
    "_fly",
    "_see",
    "_progress",
    "_stuck",
    "_safe_point",
    "_sleep",
    "_args",
    "_check_step",
    "_plan_tour",
    "_plan_sweep",
];

/// Compiles `source` with the `gmind` prelude under `monty` to verify Python syntax without
/// executing any code.
pub fn check_script_syntax(source: &str, filename: &str) -> Result<()> {
    let prelude = build_prelude();
    let full_source = format!("{prelude}\n{source}\n");
    let input_names: Vec<String> = HOST_FUNCTIONS.iter().map(|s| (*s).to_owned()).collect();
    MontyRun::new(full_source, filename, input_names, CompileOptions::default())
        .map_err(|e| anyhow!("script syntax error: {e}"))?;
    Ok(())
}

/// Verifies Python syntax, checks `sleep(...)` / `wait(...)` calls for explicit `reason` and
/// `until` wait metadata, reports calls to names that are neither host calls, builtins, nor
/// names defined or imported in the script (with the `flight(...)` replacement for the old
/// flight steps), checks the number and names of arguments of known host calls, and points out
/// scripts that have no `stuck(...)` check without judging the check's condition or thresholds.
pub fn lint_script(source: &str, filename: &str) -> Result<Vec<gmind_spec::lint::Diagnostic>> {
    check_script_syntax(source, filename)?;
    let mut diagnostics = lint_script_waits(source);
    diagnostics.extend(lint_script_calls(source));
    if !script_has_stuck_call(source) {
        diagnostics.push(gmind_spec::lint::Diagnostic {
            severity: gmind_spec::lint::Severity::Warning,
            step: None,
            code: "missing_stuck_check".into(),
            message: "script has no stuck() check; check ship/hold facts and call stuck(reason) if progress stops".into(),
        });
    }
    Ok(diagnostics)
}

/// Returns true when `source` contains at least one direct `stuck(...)` call outside comments,
/// string literals, attribute accesses (`.stuck(`), and function definitions (`def stuck(`).
fn script_has_stuck_call(source: &str) -> bool {
    let bytes = source.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let is_ident_char = |b: u8| b.is_ascii_alphanumeric() || b == b'_';

    while i < len {
        match bytes[i] {
            b'#' => {
                while i < len && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            b'\'' | b'"' => {
                let (next, _) = skip_py_string(bytes, i);
                i = next;
            }
            b if b.is_ascii_alphabetic() || b == b'_' => {
                let start = i;
                while i < len && is_ident_char(bytes[i]) {
                    i += 1;
                }
                if &source[start..i] != "stuck" {
                    continue;
                }
                let mut prev = start;
                while prev > 0 && bytes[prev - 1].is_ascii_whitespace() {
                    prev -= 1;
                }
                if prev > 0 && bytes[prev - 1] == b'.' {
                    continue;
                }
                if prev >= 3
                    && &source[prev - 3..prev] == "def"
                    && (prev == 3 || !is_ident_char(bytes[prev - 4]))
                {
                    continue;
                }
                let mut j = i;
                while j < len && matches!(bytes[j], b' ' | b'\t') {
                    j += 1;
                }
                if j < len && bytes[j] == b'(' {
                    return true;
                }
            }
            _ => i += 1,
        }
    }
    false
}

/// Scans Python script source for bare `sleep(...)` and `wait(...)` calls missing `reason` or
/// `until`, skipping comments and string literals.
fn lint_script_waits(source: &str) -> Vec<gmind_spec::lint::Diagnostic> {
    use gmind_spec::lint::{Diagnostic, Severity};

    let bytes = source.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut diagnostics = Vec::new();

    let is_ident_char = |b: u8| b.is_ascii_alphanumeric() || b == b'_';

    while i < len {
        match bytes[i] {
            b'\n' => {
                line += 1;
                i += 1;
            }
            b'#' => {
                while i < len && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            b'\'' | b'"' => {
                let (next, nl) = skip_py_string(bytes, i);
                i = next;
                line += nl;
            }
            b if b.is_ascii_alphabetic() || b == b'_' => {
                let start = i;
                while i < len && is_ident_char(bytes[i]) {
                    i += 1;
                }
                let ident = &source[start..i];
                if ident != "sleep" && ident != "wait" {
                    continue;
                }
                // Skip attribute access (`.sleep(`) and function definitions (`def sleep(`).
                let mut prev = start;
                while prev > 0 && bytes[prev - 1].is_ascii_whitespace() {
                    prev -= 1;
                }
                if prev > 0 && bytes[prev - 1] == b'.' {
                    continue;
                }
                if prev >= 3
                    && &source[prev - 3..prev] == "def"
                    && (prev == 3 || !is_ident_char(bytes[prev - 4]))
                {
                    continue;
                }
                let mut j = i;
                while j < len && matches!(bytes[j], b' ' | b'\t') {
                    j += 1;
                }
                if j >= len || bytes[j] != b'(' {
                    continue;
                }
                let call_line = line;
                let (args_end, nl) = find_matching_paren(bytes, j);
                let inner = &source[j + 1..args_end];
                let args = split_top_level_args(inner);
                let mut has_reason = false;
                let mut has_until = false;
                let mut positional = 0usize;
                for raw_arg in &args {
                    let arg = raw_arg.trim();
                    if arg.is_empty() {
                        continue;
                    }
                    if let Some((kw, val)) = split_kwarg(arg) {
                        if kw == "reason" {
                            has_reason = true;
                            check_py_wait_field(val, "reason", ident, call_line, &mut diagnostics);
                        } else if kw == "until" {
                            has_until = true;
                            check_py_wait_field(val, "until", ident, call_line, &mut diagnostics);
                        }
                    } else if !arg.starts_with('*') {
                        positional += 1;
                        if positional == 2 {
                            has_reason = true;
                            check_py_wait_field(arg, "reason", ident, call_line, &mut diagnostics);
                        } else if positional == 3 {
                            has_until = true;
                            check_py_wait_field(arg, "until", ident, call_line, &mut diagnostics);
                        }
                    }
                }
                if !has_reason || !has_until {
                    diagnostics.push(Diagnostic {
                        severity: Severity::Error,
                        step: Some(call_line),
                        code: if ident == "sleep" { "bare_sleep" } else { "bare_wait" }.into(),
                        message: format!(
                            "line {call_line}: {ident}() must state reason (what it waits for) and until (how to tell it is over) alongside seconds (longest time)"
                        ),
                    });
                }
                i = (args_end + 1).min(len);
                line += nl;
            }
            _ => {
                i += 1;
            }
        }
    }
    diagnostics
}

/// Builtins Monty provides, so lint accepts them without checking their arguments.
const BUILTIN_NAMES: &[&str] = &[
    "abs", "all", "any", "ascii", "bin", "bool", "bytes", "callable", "chr", "dict", "divmod",
    "enumerate", "filter", "float", "format", "frozenset", "getattr", "hasattr", "hex", "id",
    "int", "isinstance", "iter", "len", "list", "map", "max", "min", "next", "oct", "object",
    "ord", "pow", "print", "range", "repr", "reversed", "round", "set", "slice", "sorted",
    "str", "sum", "tuple", "type", "zip",
    // Built-in exceptions, so `raise ValueError(...)` and friends lint clean.
    "ArithmeticError", "AssertionError", "AttributeError", "BaseException", "BlockingIOError",
    "ConnectionError", "EOFError", "Exception", "FileNotFoundError", "FloatingPointError",
    "ImportError", "IndexError", "IndentationError", "IsADirectoryError", "KeyError", "LookupError",
    "MemoryError", "ModuleNotFoundError", "NameError", "NotADirectoryError", "NotImplementedError",
    "OSError", "OverflowError", "PermissionError", "RecursionError", "RuntimeError", "StopIteration",
    "SyntaxError", "SystemError", "TimeoutError", "TypeError", "UnboundLocalError", "ValueError",
    "ZeroDivisionError",
];

/// Python keywords that can be followed by `(` without being a call.
const PY_KEYWORDS: &[&str] = &[
    "and", "as", "assert", "async", "await", "break", "class", "continue", "def", "del", "elif",
    "else", "except", "finally", "for", "from", "global", "if", "import", "in", "is", "lambda",
    "nonlocal", "not", "or", "pass", "raise", "return", "try", "while", "with", "yield",
    "True", "False", "None",
];

/// `flight(...)` replacement for an old flight step name, or `None` when the name is not one.
/// `kw_names` refines `travel` / `route`: a `target` goes to an object, `outside` to outside.
fn flight_replacement_hint(name: &str, kw_names: &[String]) -> Option<String> {
    let to = match name {
        "travel" => {
            if kw_names.iter().any(|k| k == "target") { "object" } else { "point" }
        }
        "route" => {
            if kw_names.iter().any(|k| k == "outside") { "outside" }
            else if kw_names.iter().any(|k| k == "target") { "object" }
            else { "point" }
        }
        "shade" => "shade",
        "dock" => "dock",
        "home" | "go_home" => "home",
        _ => return None,
    };
    Some(format!("flight(to=\"{to}\", ...)"))
}

#[derive(Clone, Debug)]
struct ParamInfo {
    name: String,
    has_default: bool,
}

#[derive(Clone, Debug, Default)]
struct CallSignature {
    params: Vec<ParamInfo>,
    var_args: bool,
    var_kwargs: bool,
}

/// Signatures of the functions the runtime prelude defines, parsed from `build_prelude()` so
/// lint and runtime cannot disagree about a host call's arguments.
fn prelude_signatures() -> BTreeMap<String, CallSignature> {
    let mut out = BTreeMap::new();
    for line in build_prelude().lines() {
        let Some(rest) = line.strip_prefix("def ") else { continue };
        let Some(open) = rest.find('(') else { continue };
        let name = &rest[..open];
        if name.is_empty() || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
            continue;
        }
        let Some(close) = rest.rfind(')') else { continue };
        let mut sig = CallSignature::default();
        for raw in split_top_level_args(&rest[open + 1..close]) {
            let param = raw.trim();
            if param.is_empty() {
                continue;
            }
            if param.starts_with("**") {
                sig.var_kwargs = true;
            } else if param.starts_with('*') {
                sig.var_args = true;
            } else {
                let (pname, has_default) = match param.split_once('=') {
                    Some((n, _)) => (n, true),
                    None => (param, false),
                };
                let pname = pname.split(':').next().unwrap_or("").trim();
                if !pname.is_empty() {
                    sig.params.push(ParamInfo { name: pname.to_owned(), has_default });
                }
            }
        }
        out.insert(name.to_owned(), sig);
    }
    out
}

/// Names a script may call without lint complaining: prelude functions, classes and imports,
/// the host functions the runtime supplies, step kinds, and builtins.
fn known_script_names() -> BTreeSet<String> {
    let mut names: BTreeSet<String> = prelude_signatures().keys().cloned().collect();
    names.extend(HOST_FUNCTIONS.iter().map(|s| (*s).to_owned()));
    names.extend(STEP_DOCS.iter().map(|d| d.kind.to_owned()));
    names.extend(BUILTIN_NAMES.iter().map(|s| (*s).to_owned()));
    for line in build_prelude().lines() {
        if let Some(rest) = line.strip_prefix("import ") {
            for part in rest.split(',') {
                let part = part.trim();
                let name = part.split(" as ").last().unwrap_or(part);
                names.insert(name.split('.').next().unwrap_or("").to_owned());
            }
        } else if let Some(rest) = line.strip_prefix("class ") {
            names.insert(rest.split([' ', '(', ':']).next().unwrap_or("").to_owned());
        } else if let Some((name, _)) = line.split_once(" =")
            && !name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
        {
            names.insert(name.to_owned());
        }
    }
    names
}

/// Field names a step builder accepts, from the JSON Schema the runtime types produce
/// (the exact serde field set per kind, including common risk fields and `note`).
fn step_field_names(kind: &str) -> BTreeSet<String> {
    static CACHE: OnceLock<BTreeMap<String, BTreeSet<String>>> = OnceLock::new();
    let map = CACHE.get_or_init(|| {
        let mut out: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        if let Some(kinds) = mission_json_schema()["$defs"]["Step"]["oneOf"].as_array() {
            for entry in kinds {
                if let Some(name) = entry["properties"]["do"]["const"].as_str() {
                    let fields: BTreeSet<String> = entry["properties"]
                        .as_object()
                        .map(|props| props.keys().filter(|f| *f != "do").map(|f| f.to_owned()).collect())
                        .unwrap_or_default();
                    out.entry(name.to_owned()).or_default().extend(fields);
                }
            }
        }
        out
    });
    map.get(kind).cloned().unwrap_or_default()
}

/// Names the script itself defines: `def` / `class` names, their parameters, imports, `for`
/// targets, `as` bindings, and assignment targets. Strings and comments are skipped.
fn script_defined_names(source: &str) -> BTreeSet<String> {
    let bytes = source.as_bytes();
    let len = bytes.len();
    let mut names = BTreeSet::new();
    let mut i = 0usize;
    let mut depth = 0usize;
    let mut in_for_target = false;
    let is_ident_char = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let next_ident = |from: usize| -> Option<(String, usize)> {
        let mut j = from;
        while j < len && matches!(bytes[j], b' ' | b'\t') { j += 1; }
        let start = j;
        while j < len && is_ident_char(bytes[j]) { j += 1; }
        if j > start { Some((source[start..j].to_owned(), j)) } else { None }
    };
    while i < len {
        match bytes[i] {
            b'\n' => { in_for_target = false; i += 1; }
            b'#' => { while i < len && bytes[i] != b'\n' { i += 1; } }
            b'\'' | b'"' => { i = skip_py_string(bytes, i).0; }
            b'(' | b'[' | b'{' => { depth += 1; i += 1; }
            b')' | b']' | b'}' => { depth = depth.saturating_sub(1); i += 1; }
            b'=' if (i + 1 >= len || bytes[i + 1] != b'=') && depth == 0 => {
                // Assignment target(s) before `=`: walk back over `name, name`.
                // Inside `()`/`[]`/`{}` an `=` is a keyword argument or dict entry, not an
                // assignment, and `obj.name = ...` assigns an attribute, not a name.
                let mut j = i;
                loop {
                    while j > 0 && matches!(bytes[j - 1], b' ' | b'\t') { j -= 1; }
                    let end = j;
                    while j > 0 && is_ident_char(bytes[j - 1]) { j -= 1; }
                    if end == j { break; }
                    // A name preceded by `.` or `]` is an attribute or subscript, not a target.
                    if j == 0 || !matches!(bytes[j - 1], b'.' | b']') {
                        names.insert(source[j..end].to_owned());
                    }
                    while j > 0 && matches!(bytes[j - 1], b' ' | b'\t') { j -= 1; }
                    if j > 0 && bytes[j - 1] == b',' { j -= 1; continue; }
                    break;
                }
                i += 1;
            }
            b if b.is_ascii_alphabetic() || b == b'_' => {
                let start = i;
                while i < len && is_ident_char(bytes[i]) { i += 1; }
                let ident = &source[start..i];
                if in_for_target {
                    if ident == "in" { in_for_target = false; } else { names.insert(ident.to_owned()); }
                    continue;
                }
                match ident {
                    "def" | "class" => {
                        if let Some((name, after)) = next_ident(i) {
                            names.insert(name);
                            if ident == "def" {
                                let mut j = after;
                                while j < len && matches!(bytes[j], b' ' | b'\t') { j += 1; }
                                if j < len && bytes[j] == b'(' {
                                    let (end, _) = find_matching_paren(bytes, j);
                                    for raw in split_top_level_args(&source[j + 1..end]) {
                                        let param = raw.trim().trim_start_matches("*").trim();
                                        let pname = param.split('=').next().unwrap_or("")
                                            .split(':').next().unwrap_or("").trim();
                                        if !pname.is_empty() { names.insert(pname.to_owned()); }
                                    }
                                }
                            }
                        }
                    }
                    "import" => {
                        let mut j = i;
                        while j < len && bytes[j] != b'\n' {
                            if bytes[j] == b',' || bytes[j] == b' ' || bytes[j] == b'\t' { j += 1; continue; }
                            let s = j;
                            while j < len && is_ident_char(bytes[j]) { j += 1; }
                            if j == s { j += 1; continue; }
                            // `import a.b as c` keeps only `c`; plain `a.b` keeps `a`.
                            if j < len && bytes[j] == b'.' { while j < len && (is_ident_char(bytes[j]) || bytes[j] == b'.') { j += 1; } }
                            if let Some((alias, after)) = next_ident(j) {
                                if alias == "as" {
                                    if let Some((name, _)) = next_ident(after) { names.insert(name); }
                                } else { names.insert(source[s..j].split('.').next().unwrap_or("").to_owned()); }
                            } else { names.insert(source[s..j].split('.').next().unwrap_or("").to_owned()); }
                        }
                        i = j;
                    }
                    "from" => {
                        let mut j = i;
                        while j < len && bytes[j] != b'\n' {
                            if bytes[j] == b' ' || bytes[j] == b'\t' { j += 1; continue; }
                            let s = j;
                            while j < len && is_ident_char(bytes[j]) { j += 1; }
                            if j == s { j += 1; continue; }
                            if &source[s..j] == "import" {
                                // Remaining tokens on the line are imported names.
                                while j < len && bytes[j] != b'\n' {
                                    if bytes[j] == b'#' {
                                        while j < len && bytes[j] != b'\n' { j += 1; }
                                        break;
                                    }
                                    if bytes[j] == b',' || bytes[j] == b' ' || bytes[j] == b'\t' || bytes[j] == b'\r' { j += 1; continue; }
                                    let t = j;
                                    while j < len && is_ident_char(bytes[j]) { j += 1; }
                                    if j == t { j += 1; continue; }
                                    if let Some((alias, after)) = next_ident(j) {
                                        if alias == "as" {
                                            if let Some((name, _)) = next_ident(after) { names.insert(name); }
                                            j = after;
                                        } else { names.insert(source[t..j].to_owned()); }
                                    } else { names.insert(source[t..j].to_owned()); }
                                }
                                break;
                            }
                        }
                        i = j;
                    }
                    "for" => in_for_target = true,
                    "as" => {
                        if let Some((name, _)) = next_ident(i) { names.insert(name); }
                    }
                    _ => {}
                }
            }
            _ => i += 1,
        }
    }
    names
}

/// Scans for bare calls (not attribute accesses or `def` names), reports unknown names, and
/// checks the arguments of known host calls against the prelude signature.
fn lint_script_calls(source: &str) -> Vec<gmind_spec::lint::Diagnostic> {
    let signatures = prelude_signatures();
    let known = known_script_names();
    let defined = script_defined_names(source);
    let bytes = source.as_bytes();
    let len = bytes.len();
    let mut diagnostics = Vec::new();
    let mut i = 0usize;
    let mut line = 1usize;
    let is_ident_char = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    while i < len {
        match bytes[i] {
            b'\n' => { line += 1; i += 1; }
            b'#' => { while i < len && bytes[i] != b'\n' { i += 1; } }
            b'\'' | b'"' => { let (next, nl) = skip_py_string(bytes, i); i = next; line += nl; }
            b if b.is_ascii_alphabetic() || b == b'_' => {
                let start = i;
                while i < len && is_ident_char(bytes[i]) { i += 1; }
                let name = &source[start..i];
                if PY_KEYWORDS.contains(&name) { continue; }
                let mut prev = start;
                while prev > 0 && bytes[prev - 1].is_ascii_whitespace() { prev -= 1; }
                if prev > 0 && bytes[prev - 1] == b'.' { continue; }
                if prev >= 3 && &source[prev - 3..prev] == "def"
                    && (prev == 3 || !is_ident_char(bytes[prev - 4])) { continue; }
                let mut j = i;
                while j < len && matches!(bytes[j], b' ' | b'\t') { j += 1; }
                if j >= len || bytes[j] != b'(' { continue; }
                let (args_end, _) = find_matching_paren(bytes, j);
                check_call(name, &source[j + 1..args_end], line, &signatures, &known, &defined, &mut diagnostics);
                // Step just past `(` so nested calls in the arguments are checked too.
                i = j + 1;
            }
            _ => i += 1,
        }
    }
    diagnostics
}

fn check_call(
    name: &str,
    inner: &str,
    line: usize,
    signatures: &BTreeMap<String, CallSignature>,
    known: &BTreeSet<String>,
    defined: &BTreeSet<String>,
    diagnostics: &mut Vec<gmind_spec::lint::Diagnostic>,
) {
    use gmind_spec::lint::{Diagnostic, Severity};
    let mut positionals: Vec<&str> = Vec::new();
    let mut kwargs: Vec<(String, &str)> = Vec::new();
    let mut unpacked = false;
    let cleaned: Vec<String> = split_top_level_args(inner).iter().map(|raw| strip_py_comment(raw)).collect();
    for raw in &cleaned {
        let arg = raw.trim();
        if arg.is_empty() { continue; }
        if arg.starts_with("**") || arg.starts_with('*') { unpacked = true; }
        else if let Some((kw, val)) = split_kwarg(arg) { kwargs.push((kw.to_owned(), val)); }
        else { positionals.push(arg); }
    }
    if !known.contains(name) && !defined.contains(name) {
        let kw_names: Vec<String> = kwargs.iter().map(|(k, _)| k.clone()).collect();
        let message = match flight_replacement_hint(name, &kw_names) {
            Some(hint) => format!("line {line}: unknown host call `{name}`; use {hint} instead"),
            None => format!("line {line}: unknown host call `{name}`"),
        };
        diagnostics.push(Diagnostic { severity: Severity::Error, step: Some(line), code: "unknown_host_call".into(), message });
        return;
    }
    let Some(sig) = signatures.get(name) else { return };
    if unpacked { return; }
    check_call_arguments(name, &positionals, &kwargs, sig, line, diagnostics);
}

fn check_call_arguments(
    name: &str,
    positionals: &[&str],
    kwargs: &[(String, &str)],
    sig: &CallSignature,
    line: usize,
    diagnostics: &mut Vec<gmind_spec::lint::Diagnostic>,
) {
    use gmind_spec::lint::{Diagnostic, Severity};
    let mut push = |code: &str, message: String| {
        diagnostics.push(Diagnostic { severity: Severity::Error, step: Some(line), code: code.into(), message });
    };
    if name == "progress" {
        if let Some(first) = positionals.first() {
            let t = first.trim();
            if !t.starts_with('{') && t != "None" {
                push("invalid_progress_counts", format!(
                    "line {line}: progress() first argument must be a dict of name -> number, e.g. progress({{\"engines\": 3}}) or progress(engines=3); got `{t}`"));
            }
        }
        for (kw, val) in kwargs {
            if kw == "counts" {
                let t = val.trim();
                if !t.starts_with('{') && t != "None" {
                    push("invalid_progress_counts", format!(
                        "line {line}: progress() counts must be a dict of name -> number, e.g. progress({{\"engines\": 3}}); got `{t}`"));
                }
            }
        }
    }
    if !sig.var_args && positionals.len() > sig.params.len() {
        let required = sig.params.iter().filter(|p| !p.has_default).count();
        push("too_many_arguments", format!(
            "line {line}: {name}() takes from {required} to {} positional arguments but {} were given",
            sig.params.len(), positionals.len()));
        return;
    }
    // Missing required parameters not supplied by keyword.
    let kw_names: Vec<&str> = kwargs.iter().map(|(k, _)| k.as_str()).collect();
    let mut missing: Vec<&str> = Vec::new();
    for (idx, param) in sig.params.iter().enumerate() {
        if !param.has_default && idx >= positionals.len() && !kw_names.contains(&param.name.as_str()) {
            missing.push(param.name.as_str());
        }
    }
    if !missing.is_empty() {
        push("missing_argument", format!(
            "line {line}: {name}() missing required argument(s): {}", missing.join(", ")));
    }
    // Keyword names and duplicates.
    let mut seen: Vec<&str> = Vec::new();
    for (kw, _) in kwargs {
        if seen.contains(&kw.as_str()) {
            push("duplicate_argument", format!("line {line}: {name}() got multiple values for argument `{kw}`"));
            continue;
        }
        seen.push(kw.as_str());
        if let Some(idx) = sig.params.iter().position(|p| p.name == *kw) {
            if idx < positionals.len() {
                push("duplicate_argument", format!("line {line}: {name}() got multiple values for argument `{kw}`"));
            }
            continue;
        }
        if sig.var_kwargs {
            let allowed: Option<BTreeSet<String>> = match name {
                "fly" => Some(FLY_OPTIONS.iter().map(|s| (*s).to_owned()).collect()),
                _ if STEP_DOCS.iter().any(|d| d.kind == name) => {
                    let mut fields = step_field_names(name);
                    fields.insert("note".to_owned());
                    Some(fields)
                }
                _ => None,
            };
            if let Some(allowed) = allowed && !allowed.contains(kw) {
                let valid: Vec<&str> = allowed.iter().map(String::as_str).collect();
                push("unknown_argument", format!(
                    "line {line}: {name}() got an unexpected keyword argument `{kw}`; valid arguments: {}",
                    valid.join(", ")));
            }
        } else {
            push("unknown_argument", format!("line {line}: {name}() got an unexpected keyword argument `{kw}`"));
        }
    }
}

fn skip_py_string(bytes: &[u8], start: usize) -> (usize, usize) {
    let quote = bytes[start];
    let len = bytes.len();
    let triple = start + 2 < len && bytes[start + 1] == quote && bytes[start + 2] == quote;
    let mut i = start + if triple { 3 } else { 1 };
    let mut nl = 0usize;
    while i < len {
        if bytes[i] == b'\\' {
            if i + 1 < len && bytes[i + 1] == b'\n' {
                nl += 1;
            }
            i = (i + 2).min(len);
            continue;
        }
        if bytes[i] == b'\n' {
            nl += 1;
        }
        if triple {
            if i + 2 < len && bytes[i] == quote && bytes[i + 1] == quote && bytes[i + 2] == quote {
                return (i + 3, nl);
            }
        } else if bytes[i] == quote {
            return (i + 1, nl);
        }
        i += 1;
    }
    (len, nl)
}

/// Drops `# ...` comments up to the end of each line, leaving `#` inside string literals
/// untouched and keeping arguments on following lines in the same slice.
fn strip_py_comment(arg: &str) -> String {
    let bytes = arg.as_bytes();
    let mut out = String::with_capacity(arg.len());
    let mut seg = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'#' => {
                out.push_str(&arg[seg..i]);
                while i < bytes.len() && bytes[i] != b'\n' { i += 1; }
                seg = i;
            }
            b'\'' | b'"' => { i = skip_py_string(bytes, i).0; }
            _ => i += 1,
        }
    }
    out.push_str(&arg[seg..]);
    out
}

fn find_matching_paren(bytes: &[u8], open: usize) -> (usize, usize) {
    let len = bytes.len();
    let mut i = open + 1;
    let mut depth = 1usize;
    let mut nl = 0usize;
    while i < len {
        match bytes[i] {
            b'\n' => {
                nl += 1;
                i += 1;
            }
            b'#' => {
                while i < len && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            b'\'' | b'"' => {
                let (next, s_nl) = skip_py_string(bytes, i);
                i = next;
                nl += s_nl;
            }
            b'(' | b'[' | b'{' => {
                depth += 1;
                i += 1;
            }
            b')' | b']' | b'}' => {
                depth -= 1;
                if depth == 0 {
                    return (i, nl);
                }
                i += 1;
            }
            _ => i += 1,
        }
    }
    (len, nl)
}

fn split_top_level_args(inner: &str) -> Vec<&str> {
    let bytes = inner.as_bytes();
    let len = bytes.len();
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    let mut depth = 0usize;
    while i < len {
        match bytes[i] {
            b'#' => {
                while i < len && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            b'\'' | b'"' => {
                let (next, _) = skip_py_string(bytes, i);
                i = next;
            }
            b'(' | b'[' | b'{' => {
                depth += 1;
                i += 1;
            }
            b')' | b']' | b'}' => {
                depth = depth.saturating_sub(1);
                i += 1;
            }
            b',' if depth == 0 => {
                out.push(&inner[start..i]);
                i += 1;
                start = i;
            }
            _ => i += 1,
        }
    }
    if start < len {
        out.push(&inner[start..len]);
    }
    out
}

fn split_kwarg(arg: &str) -> Option<(&str, &str)> {
    let (lhs, rhs) = arg.split_once('=')?;
    if rhs.starts_with('=') {
        return None;
    }
    let key = lhs.trim();
    if !key.is_empty() && key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        Some((key, rhs.trim()))
    } else {
        None
    }
}

fn check_py_wait_field(
    expr: &str,
    field: &str,
    ident: &str,
    call_line: usize,
    diagnostics: &mut Vec<gmind_spec::lint::Diagnostic>,
) {
    let t = expr.trim();
    if t.len() >= 2
        && ((t.starts_with('"') && t.ends_with('"')) || (t.starts_with('\'') && t.ends_with('\'')))
    {
        let inner = t[1..t.len() - 1].trim();
        if inner.is_empty() {
            diagnostics.push(gmind_spec::lint::Diagnostic {
                severity: gmind_spec::lint::Severity::Error,
                step: Some(call_line),
                code: "empty_wait_field".into(),
                message: format!("line {call_line}: {ident}() {field} must not be empty"),
            });
        } else if field == "reason" && inner.eq_ignore_ascii_case("unknown") {
            diagnostics.push(gmind_spec::lint::Diagnostic {
                severity: gmind_spec::lint::Severity::Error,
                step: Some(call_line),
                code: "invalid_wait_reason".into(),
                message: format!("line {call_line}: {ident}() reason must not be \"unknown\""),
            });
        }
    }
}

fn parse_sleep_payload(
    raw: &str,
) -> std::result::Result<(f64, Option<gmind_spec::script_ipc::ScriptSleepInfo>), String> {
    let trimmed = raw.trim();
    if let Ok(v) = serde_json::from_str::<Value>(trimmed)
        && let Some(obj) = v.as_object()
    {
        let secs = obj
            .get("seconds")
            .and_then(|s| s.as_f64().or_else(|| s.as_str()?.trim().parse().ok()))
            .filter(|s| s.is_finite() && *s >= 0.0)
            .ok_or_else(|| {
                format!(
                    "sleep() requires a non-negative finite number of seconds, got `{}`",
                    obj.get("seconds").cloned().unwrap_or(Value::Null)
                )
            })?;
        let parse_opt = |key: &str| -> std::result::Result<Option<String>, String> {
            match obj.get(key) {
                None | Some(Value::Null) => Ok(None),
                Some(Value::String(s)) => {
                    let t = s.trim();
                    if t.is_empty() {
                        Err(format!("sleep() `{key}` must be a non-empty string"))
                    } else if key == "reason" && t.eq_ignore_ascii_case("unknown") {
                        Err("sleep() `reason` must not be `unknown`".into())
                    } else {
                        Ok(Some(t.to_owned()))
                    }
                }
                Some(other) => Err(format!("sleep() `{key}` must be a string, got `{other}`")),
            }
        };
        let reason = parse_opt("reason")?;
        let until = parse_opt("until")?;
        let info = if reason.is_some() || until.is_some() {
            Some(gmind_spec::script_ipc::ScriptSleepInfo {
                reason,
                until,
                max_s: secs,
            })
        } else {
            None
        };
        return Ok((secs, info));
    }
    let secs: f64 = trimmed.parse::<f64>().map_err(|_| {
        format!("sleep() requires a non-negative finite number of seconds, got `{raw}`")
    })?;
    if !secs.is_finite() || secs < 0.0 {
        return Err(format!(
            "sleep() requires a non-negative finite number of seconds, got `{raw}`"
        ));
    }
    Ok((secs, None))
}

fn parse_progress_payload(raw: &str) -> std::result::Result<BTreeMap<String, f64>, String> {
    let val: Value = serde_json::from_str(raw)
        .map_err(|e| format!("progress() invalid JSON counts: {e}"))?;
    let Some(obj) = val.as_object() else {
        return Err("progress() requires a dict or keyword counts of name -> number".into());
    };
    if obj.is_empty() {
        return Err("progress() requires at least one numeric count".into());
    }
    let mut counts = BTreeMap::new();
    for (k, v) in obj {
        let key = k.trim();
        if key.is_empty() {
            return Err("progress() count names must not be empty".into());
        }
        let Some(num) = v.as_f64().filter(|n| n.is_finite()) else {
            return Err(format!("progress() count `{key}` must be a finite number, got `{v}`"));
        };
        counts.insert(key.to_owned(), num);
    }
    Ok(counts)
}

fn parse_stuck_payload(raw: &str) -> std::result::Result<String, String> {
    let val: Value = serde_json::from_str(raw)
        .map_err(|e| format!("stuck() invalid JSON payload: {e}"))?;
    let Some(reason) = val.get("reason").and_then(Value::as_str) else {
        return Err("stuck() requires a non-empty string reason".into());
    };
    let trimmed = reason.trim();
    if trimmed.is_empty() {
        return Err("stuck() reason must not be empty".into());
    }
    if trimmed.eq_ignore_ascii_case("unknown") {
        return Err("stuck() reason must not be `unknown`".into());
    }
    Ok(trimmed.to_owned())
}

/// Runs a Python script source under `monty` 1.7.0 with strict resource limits, dispatching host
/// calls (`fly`, `see`, `progress`, `stuck`, `sleep`, `plan_tour`, `plan_sweep`, `args`) through `transport`.
pub async fn run_script<T: ScriptTransport>(
    source: &str,
    config: &ScriptRunConfig,
    transport: &mut T,
) -> Result<ScriptReport> {
    let prelude = build_prelude();
    let full_source = format!("{prelude}\n{source}\n");
    let input_names: Vec<String> = HOST_FUNCTIONS.iter().map(|s| (*s).to_owned()).collect();
    let runner = MontyRun::new(
        full_source,
        &config.filename,
        input_names,
        CompileOptions::default(),
    )
    .map_err(|e| anyhow!("script syntax error: {e}"))?;

    let limits = ResourceLimits {
        max_turn_duration: Some(config.max_turn_duration),
        max_recursion_depth: config.max_recursion_depth,
        max_memory: config.max_memory_bytes,
        ..Default::default()
    };
    let inputs: Vec<MontyObject> = HOST_FUNCTIONS
        .iter()
        .map(|n| MontyObject::function((*n).to_owned(), None))
        .collect();
    let mut progress = runner.start(inputs, ResourceTracker::new(limits), PrintWriter::Stdout);

    let mut report = ScriptReport {
        script_id: config.script_id.clone(),
        orders_sent: 0,
        completed: false,
        evicted_reason: None,
        stuck_reason: None,
        safe_action: None,
        error: None,
        progress: Vec::new(),
        outcomes: Vec::new(),
    };

    loop {
        let call = match progress {
            Ok(RunProgress::Complete(_)) => {
                report.completed = true;
                break;
            }
            Err(exc) => {
                let msg = format!("{exc}");
                report.error = Some(if msg.contains("NameError") {
                    format!("{msg} (valid steps: {})", valid_step_names())
                } else {
                    msg
                });
                break;
            }
            Ok(RunProgress::NameLookup(lookup)) => {
                progress = lookup.resume(NameLookupResult::Undefined, PrintWriter::Stdout);
                continue;
            }
            Ok(RunProgress::FunctionCall(call)) => call,
            Ok(_) => {
                report.error = Some("script requested an unsupported host operation".to_owned());
                break;
            }
        };

        let arg0 = call
            .args
            .args()
            .next()
            .and_then(|v| v.as_str().map(str::to_owned))
            .unwrap_or_default();
        let arg1 = call
            .args
            .args()
            .nth(1)
            .and_then(|v| v.as_str().map(str::to_owned))
            .unwrap_or_default();

        let reply: String = match call.function_name.as_str() {
            "_args" => serde_json::to_string(&config.args)?,
            "_check_step" => serde_json::to_string(&validate_step_call(&arg0, &arg1))?,
            "_plan_tour" => handle_plan_tour(&arg0, config.atlas.as_ref(), transport).await?,
            "_plan_sweep" => handle_plan_sweep(&arg0)?,
            "_see" => {
                if !SEE_TOPICS.contains(&arg0.as_str()) {
                    json!({
                        "__gmind_error__": format!(
                            "unknown see() topic `{arg0}`; valid topics: {}",
                            SEE_TOPICS.join(", ")
                        )
                    })
                    .to_string()
                } else {
                    match transport.see(&arg0).await {
                        Ok(val) => serde_json::to_string(&val)?,
                        Err(err) => json!({"__gmind_error__": format!("{err:#}")}).to_string(),
                    }
                }
            }
            "_progress" => match parse_progress_payload(&arg0) {
                Err(msg) => json!({"__gmind_error__": msg}).to_string(),
                Ok(counts) => match transport.progress(counts.clone()).await {
                    Ok(HeartbeatStatus::Alive) => {
                        report.progress.push(counts.clone());
                        serde_json::to_string(&counts)?
                    }
                    Ok(HeartbeatStatus::Evicted(why)) => {
                        report.evicted_reason = Some(why);
                        break;
                    }
                    Err(err) => json!({"__gmind_error__": format!("{err:#}")}).to_string(),
                },
            },
            "_stuck" => match parse_stuck_payload(&arg0) {
                Err(msg) => json!({"__gmind_error__": msg}).to_string(),
                Ok(reason) => match transport.stuck(&reason).await? {
                    StuckOutcome::Accepted { reason, safe_action } => {
                        report.stuck_reason = Some(reason);
                        report.safe_action = Some(safe_action);
                        break;
                    }
                    StuckOutcome::Evicted(why) => {
                        report.evicted_reason = Some(why);
                        break;
                    }
                },
            },
            "_safe_point" => {
                let order_id = serde_json::from_str::<Value>(&arg0)
                    .ok()
                    .and_then(|v| v["order_id"].as_str().map(str::to_owned));
                match transport.safe_point(order_id.as_deref()).await {
                    Ok(SafePointStatus::Continue) => {
                        json!({"switch_requested": false}).to_string()
                    }
                    Ok(SafePointStatus::SwitchRequested { to_job, reason }) => json!({
                        "switch_requested": true,
                        "to_job": to_job,
                        "reason": reason,
                    })
                    .to_string(),
                    Ok(SafePointStatus::Evicted(why)) => {
                        report.evicted_reason = Some(why);
                        break;
                    }
                    Err(err) => json!({"__gmind_error__": format!("{err:#}")}).to_string(),
                }
            }
            "_sleep" => {
                let (secs, sleep_info) = match parse_sleep_payload(&arg0) {
                    Ok(parsed) => parsed,
                    Err(msg) => {
                        let err = json!({"__gmind_error__": msg}).to_string();
                        progress = call.resume(ExtFunctionResult::Return(MontyObject::string(err)), PrintWriter::Stdout);
                        continue;
                    }
                };
                let mut remaining = Duration::from_secs_f64(secs);
                let chunk = config.heartbeat_interval.max(Duration::from_millis(10));
                let mut evicted: Option<String> = None;
                let mut sent_sleep_meta = false;
                while !remaining.is_zero() {
                    if !sent_sleep_meta && transport.has_claim() && sleep_info.is_some() {
                        sent_sleep_meta = true;
                        match transport.heartbeat_sleeping(sleep_info.clone()).await {
                            Ok(HeartbeatStatus::Alive) => {}
                            Ok(HeartbeatStatus::Evicted(why)) => {
                                evicted = Some(why);
                                break;
                            }
                            Err(_) => {}
                        }
                    }
                    let wait = remaining.min(chunk);
                    // Script-requested sleep(seconds) chunked at heartbeat_interval to keep claim alive.
                    #[allow(clippy::disallowed_methods)]
                    tokio::time::sleep(wait).await;
                    remaining = remaining.saturating_sub(wait);
                    if transport.has_claim() {
                        match transport.heartbeat_sleeping(sleep_info.clone()).await {
                            Ok(HeartbeatStatus::Alive) => {}
                            Ok(HeartbeatStatus::Evicted(why)) => {
                                evicted = Some(why);
                                break;
                            }
                            Err(_) => {
                                // Daemon may be mid-restart/swap; keep sleeping and retry next beat.
                            }
                        }
                    }
                }
                if sent_sleep_meta
                    && evicted.is_none()
                    && transport.has_claim()
                    && let Ok(HeartbeatStatus::Evicted(why)) = transport.heartbeat().await
                {
                    evicted = Some(why);
                }
                if let Some(why) = evicted {
                    // Plan item 4: "the script is ended there, not told, and never flies over somebody else."
                    report.evicted_reason = Some(why);
                    break;
                }
                "{}".to_owned()
            }
            "_fly" => {
                report.orders_sent += 1;
                let order_id = format!("{}:{}", config.script_id, report.orders_sent);
                match parse_fly_payload(&arg0, source, &config.args) {
                    Err((reason, text)) => {
                        let outcome = OrderOutcome::refused(&order_id, reason, text, -1);
                        report.outcomes.push(outcome.clone());
                        serde_json::to_string(&outcome)?
                    }
                    Ok((steps, opts)) => {
                        let outcome = transport.fly(&order_id, steps, opts).await?;
                        if outcome.reason == "claim_lost" || outcome.reason == "owner_stopped" {
                            report.evicted_reason = Some(outcome.text.clone());
                            report.outcomes.push(outcome);
                            break;
                        }
                        if outcome.reason == "ship_lost"
                            && report
                                .outcomes
                                .last()
                                .is_some_and(|prev| prev.reason == "ship_lost")
                        {
                            report.evicted_reason = Some(outcome.text.clone());
                            report.outcomes.push(outcome);
                            break;
                        }
                        report.outcomes.push(outcome.clone());
                        serde_json::to_string(&outcome)?
                    }
                }
            }
            other => {
                report.error = Some(match flight_replacement_hint(other, &[]) {
                    Some(hint) => format!("unknown host call `{other}`; use {hint} instead"),
                    None => format!("unknown host call `{other}`"),
                });
                break;
            }
        };

        progress = call.resume(
            ExtFunctionResult::Return(MontyObject::string(reply)),
            PrintWriter::Stdout,
        );
    }

    if transport.has_claim() && report.evicted_reason.is_none() && report.stuck_reason.is_none() {
        let _ = transport.release().await;
    }
    Ok(report)
}

/// Keyword options `fly(...)` accepts, as `parse_fly_payload` validates them.
const FLY_OPTIONS: &[&str] = &[
    "requires", "when_attacked", "max_death_chance", "raider_outlook_s", "loot_kills",
    "max_gear_loss_chance", "avoid_zones", "override_escape", "shield_on_failure",
    "fuel_reserve_kg", "return_casts", "max_shell_injuries", "on_stranger", "on_escape",
    "check_in_every_s", "stuck_after_check_ins", "switch_wait_s", "max_online_leaps",
];

fn parse_fly_payload(
    raw: &str,
    script_source: &str,
    script_args: &Value,
) -> std::result::Result<(Vec<MissionStep>, FlyOptions), (&'static str, String)> {
    let val: Value = serde_json::from_str(raw)
        .map_err(|e| ("invalid_step", format!("invalid fly() payload: {e}")))?;
    let Some(obj) = val.as_object() else {
        return Err(("invalid_step", "fly() payload must be an object".to_owned()));
    };
    let Some(steps_arr) = obj.get("steps").and_then(Value::as_array) else {
        return Err(("invalid_step", "fly() requires at least one step".to_owned()));
    };
    if steps_arr.is_empty() {
        return Err(("invalid_step", "fly() requires at least one step".to_owned()));
    }
    let mut steps = Vec::with_capacity(steps_arr.len());
    for (idx, item) in steps_arr.iter().enumerate() {
        let kind = item
            .get("do")
            .and_then(Value::as_str)
            .unwrap_or("<missing do>");
        if !STEP_DOCS.iter().any(|d| d.kind == kind) {
            return Err((
                "invalid_step",
                format!(
                    "step {idx}: unknown step `{kind}`; valid steps: {}",
                    valid_step_names()
                ),
            ));
        }
        let step: Step = serde_json::from_value(item.clone()).map_err(|e| {
            let fields = STEP_DOCS
                .iter()
                .find(|d| d.kind == kind)
                .map_or("", |d| d.fields);
            (
                "invalid_step",
                format!("step {idx} (`{kind}`): {e}; valid fields: {fields}"),
            )
        })?;
        steps.push(MissionStep::new(step));
    }
    let mut opts = FlyOptions::default();
    for (key, value) in obj {
        match key.as_str() {
            "steps" => {}
            "requires" => {
                opts.requires = serde_json::from_value(value.clone())
                    .map_err(|e| ("invalid_step", format!("invalid requires: {e}")))?;
            }
            "when_attacked" => {
                opts.when_attacked = serde_json::from_value(value.clone())
                    .map_err(|e| ("invalid_step", format!("invalid when_attacked: {e}")))?;
            }
            "max_death_chance" => {
                opts.max_death_chance = serde_json::from_value(value.clone())
                    .map_err(|e| ("invalid_step", format!("invalid max_death_chance: {e}")))?;
            }
            "raider_outlook_s" => {
                let secs: Option<f64> = serde_json::from_value(value.clone())
                    .map_err(|e| ("invalid_step", format!("invalid raider_outlook_s: {e}")))?;
                if let Err(err) = gmind_spec::script_ipc::validate_raider_outlook_s(secs) {
                    return Err(("invalid_step", format!("{err:#}")));
                }
                opts.raider_outlook_s = secs;
            }
            "loot_kills" => {
                opts.loot_kills = serde_json::from_value(value.clone())
                    .map_err(|e| ("invalid_step", format!("invalid loot_kills: {e}")))?;
            }
            "max_gear_loss_chance" => {
                let chance: Option<f64> = serde_json::from_value(value.clone())
                    .map_err(|e| ("invalid_step", format!("invalid max_gear_loss_chance: {e}")))?;
                if let Err(err) = gmind_spec::script_ipc::validate_max_gear_loss_chance(chance) {
                    return Err(("invalid_step", format!("{err:#}")));
                }
                opts.max_gear_loss_chance = chance;
            }
            "avoid_zones" => {
                opts.avoid_zones = serde_json::from_value(value.clone())
                    .map_err(|e| ("invalid_step", format!("invalid avoid_zones: {e}")))?;
            }
            "override_escape" => {
                opts.override_escape = serde_json::from_value(value.clone())
                    .map_err(|e| ("invalid_step", format!("invalid override_escape: {e}")))?;
            }
            "shield_on_failure" => {
                opts.shield_on_failure = serde_json::from_value(value.clone())
                    .map_err(|e| ("invalid_step", format!("invalid shield_on_failure: {e}")))?;
            }
            "fuel_reserve_kg" => {
                let kg: Option<f64> = serde_json::from_value(value.clone())
                    .map_err(|e| ("invalid_step", format!("invalid fuel_reserve_kg: {e}")))?;
                if let Some(v) = kg
                    && (!v.is_finite() || v < 0.0)
                {
                    return Err((
                        "invalid_step",
                        format!("invalid fuel_reserve_kg: expected finite >= 0.0, got {v}"),
                    ));
                }
                opts.fuel_reserve_kg = kg;
            }
            "return_casts" => {
                opts.return_casts = serde_json::from_value(value.clone())
                    .map_err(|e| ("invalid_step", format!("invalid return_casts: {e}")))?;
            }
            "max_shell_injuries" => {
                let inj: Option<f64> = serde_json::from_value(value.clone())
                    .map_err(|e| ("invalid_step", format!("invalid max_shell_injuries: {e}")))?;
                if let Some(v) = inj
                    && (!v.is_finite() || v < 0.0)
                {
                    return Err((
                        "invalid_step",
                        format!("invalid max_shell_injuries: expected finite >= 0.0, got {v}"),
                    ));
                }
                opts.max_shell_injuries = inj;
            }
            "on_stranger" => {
                opts.on_stranger = resolve_policy_option("on_stranger", value, script_source, script_args)
                    .map_err(|msg| ("invalid_step", msg))?;
            }
            "on_escape" => {
                opts.on_escape = resolve_policy_option("on_escape", value, script_source, script_args)
                    .map_err(|msg| ("invalid_step", msg))?;
            }
            "check_in_every_s" => {
                let secs: Option<f64> = serde_json::from_value(value.clone())
                    .map_err(|e| ("invalid_step", format!("invalid check_in_every_s: {e}")))?;
                if let Err(err) = gmind_spec::script_ipc::validate_check_in_settings(secs, None) {
                    return Err(("invalid_step", format!("{err:#}")));
                }
                opts.check_in_every_s = secs;
            }
            "stuck_after_check_ins" => {
                let count: Option<u32> = serde_json::from_value(value.clone())
                    .map_err(|e| ("invalid_step", format!("invalid stuck_after_check_ins: {e}")))?;
                if let Err(err) = gmind_spec::script_ipc::validate_check_in_settings(None, count) {
                    return Err(("invalid_step", format!("{err:#}")));
                }
                opts.stuck_after_check_ins = count;
            }
            "switch_wait_s" => {
                let secs: Option<f64> = serde_json::from_value(value.clone())
                    .map_err(|e| ("invalid_step", format!("invalid switch_wait_s: {e}")))?;
                if let Err(err) = gmind_spec::script_ipc::validate_switch_wait_s(secs) {
                    return Err(("invalid_step", format!("{err:#}")));
                }
                opts.switch_wait_s = secs;
            }
            "max_online_leaps" => {
                let count: Option<usize> = serde_json::from_value(value.clone())
                    .map_err(|e| ("invalid_step", format!("invalid max_online_leaps: {e}")))?;
                if let Err(err) = gmind_spec::script_ipc::validate_max_online_leaps(count) {
                    return Err(("invalid_step", format!("{err:#}")));
                }
                opts.max_online_leaps = count;
            }
            other => {
                return Err((
                    "invalid_step",
                    format!("unknown fly() option `{other}`; valid options: {}", FLY_OPTIONS.join(", ")),
                ));
            }
        }
    }
    Ok((steps, opts))
}

fn resolve_policy_option(
    option_name: &str,
    value: &Value,
    script_source: &str,
    script_args: &Value,
) -> std::result::Result<Option<PolicyFn>, String> {
    if value.is_null() {
        return Ok(None);
    }
    let policy = match value {
        Value::String(src) => PolicyFn::from_source(src.clone(), script_args.clone())?,
        Value::Object(map) => match map.get("kind").and_then(Value::as_str) {
            Some("name") => {
                let name = map
                    .get("value")
                    .and_then(Value::as_str)
                    .ok_or_else(|| format!("invalid {option_name}: missing function name"))?;
                let extracted = crate::policy_eval::extract_script_definitions(script_source);
                PolicyFn {
                    source: extracted,
                    entry: name.to_owned(),
                    args: script_args.clone(),
                }
            }
            Some("source") => {
                let src = map
                    .get("value")
                    .and_then(Value::as_str)
                    .ok_or_else(|| format!("invalid {option_name}: missing Python source"))?;
                PolicyFn::from_source(src.to_owned(), script_args.clone())?
            }
            Some("object") => {
                let obj = map
                    .get("value")
                    .ok_or_else(|| format!("invalid {option_name}: missing policy object"))?;
                serde_json::from_value::<PolicyFn>(obj.clone())
                    .map_err(|e| format!("invalid {option_name}: {e}"))?
            }
            _ => serde_json::from_value::<PolicyFn>(value.clone())
                .map_err(|e| format!("invalid {option_name}: {e}"))?,
        },
        other => {
            return Err(format!(
                "invalid {option_name}: expected a named def function, Python source string, or None; got {other}"
            ));
        }
    };
    crate::policy_eval::CompiledPolicyFn::compile(&policy)
        .map_err(|e| format!("invalid {option_name}: {e}"))?;
    Ok(Some(policy))
}

/// Loads a script file from disk (`.py`) or wraps a `.json` step list / mission file in a one-line
/// Python script calling `fly(...)` with its `steps` and `requires`.
pub fn load_script_or_json(path: &Path) -> Result<(String, Value)> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("reading script {}", path.display()))?;
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);
    if ext.as_deref() == Some("json") {
        let val: Value = serde_json::from_str(&raw)
            .with_context(|| format!("parsing JSON mission {}", path.display()))?;
        let (
            steps,
            requires,
            when_attacked,
            max_death_chance,
            raider_outlook_s,
            loot_kills,
            max_gear_loss_chance,
            avoid_zones,
            override_escape,
            shield_on_failure,
            fuel_reserve_kg,
            return_casts,
            max_shell_injuries,
            on_stranger,
            on_escape,
            check_in_every_s,
            stuck_after_check_ins,
            switch_wait_s,
            max_online_leaps,
        ) = match val {
            Value::Array(steps) => (
                Value::Array(steps),
                Value::Null,
                Value::Null,
                Value::Null,
                Value::Null,
                Value::Null,
                Value::Null,
                Value::Null,
                Value::Null,
                Value::Null,
                Value::Null,
                Value::Null,
                Value::Null,
                Value::Null,
                Value::Null,
                Value::Null,
                Value::Null,
                Value::Null,
                Value::Null,
            ),
            Value::Object(mut map) => {
                if map.contains_key("allow") {
                    bail!(
                        "legacy `allow` block in {} was removed in the script switch; drop `allow` or wrap the steps in a script",
                        path.display()
                    );
                }
                if map.contains_key("params") || map.contains_key("repeat") {
                    bail!(
                        "legacy `params`/`repeat` in {} were removed in the script switch; use a Python script with `args` and loops",
                        path.display()
                    );
                }
                let steps = map
                    .remove("steps")
                    .context("JSON mission object missing `steps` array")?;
                let requires = map.remove("requires").unwrap_or(Value::Null);
                let when_attacked = map.remove("when_attacked").unwrap_or(Value::Null);
                let max_death_chance = map.remove("max_death_chance").unwrap_or(Value::Null);
                let raider_outlook_s = map.remove("raider_outlook_s").unwrap_or(Value::Null);
                let loot_kills = map.remove("loot_kills").unwrap_or(Value::Null);
                let max_gear_loss_chance = map.remove("max_gear_loss_chance").unwrap_or(Value::Null);
                let avoid_zones = map.remove("avoid_zones").unwrap_or(Value::Null);
                let override_escape = map.remove("override_escape").unwrap_or(Value::Null);
                let shield_on_failure = map.remove("shield_on_failure").unwrap_or(Value::Null);
                let fuel_reserve_kg = map.remove("fuel_reserve_kg").unwrap_or(Value::Null);
                let return_casts = map.remove("return_casts").unwrap_or(Value::Null);
                let max_shell_injuries = map.remove("max_shell_injuries").unwrap_or(Value::Null);
                let on_stranger = map.remove("on_stranger").unwrap_or(Value::Null);
                let on_escape = map.remove("on_escape").unwrap_or(Value::Null);
                let check_in_every_s = map.remove("check_in_every_s").unwrap_or(Value::Null);
                let stuck_after_check_ins = map.remove("stuck_after_check_ins").unwrap_or(Value::Null);
                let switch_wait_s = map.remove("switch_wait_s").unwrap_or(Value::Null);
                let max_online_leaps = map.remove("max_online_leaps").unwrap_or(Value::Null);
                (
                    steps,
                    requires,
                    when_attacked,
                    max_death_chance,
                    raider_outlook_s,
                    loot_kills,
                    max_gear_loss_chance,
                    avoid_zones,
                    override_escape,
                    shield_on_failure,
                    fuel_reserve_kg,
                    return_casts,
                    max_shell_injuries,
                    on_stranger,
                    on_escape,
                    check_in_every_s,
                    stuck_after_check_ins,
                    switch_wait_s,
                    max_online_leaps,
                )
            }
            _ => bail!("{} must be a JSON step list or object with `steps`", path.display()),
        };
        let mut args = serde_json::Map::new();
        args.insert("steps".to_owned(), steps);
        let mut kwargs = Vec::new();
        for (key, val) in [
            ("requires", requires),
            ("when_attacked", when_attacked),
            ("max_death_chance", max_death_chance),
            ("raider_outlook_s", raider_outlook_s),
            ("loot_kills", loot_kills),
            ("max_gear_loss_chance", max_gear_loss_chance),
            ("avoid_zones", avoid_zones),
            ("override_escape", override_escape),
            ("shield_on_failure", shield_on_failure),
            ("fuel_reserve_kg", fuel_reserve_kg),
            ("return_casts", return_casts),
            ("max_shell_injuries", max_shell_injuries),
            ("on_stranger", on_stranger),
            ("on_escape", on_escape),
            ("check_in_every_s", check_in_every_s),
            ("stuck_after_check_ins", stuck_after_check_ins),
            ("switch_wait_s", switch_wait_s),
            ("max_online_leaps", max_online_leaps),
        ] {
            if !val.is_null() {
                args.insert(key.to_owned(), val);
                kwargs.push(format!("{key}=args[\"{key}\"]"));
            }
        }
        let call = if kwargs.is_empty() {
            "t = fly(args[\"steps\"])".to_owned()
        } else {
            format!("t = fly(args[\"steps\"], {})", kwargs.join(", "))
        };
        let source = format!("{call}\nif not t.done:\n    raise RuntimeError(f\"{{t.reason}}: {{t.text}}\")\n");
        return Ok((source, Value::Object(args)));
    }
    if ext.as_deref() == Some("gmind") {
        bail!(
            "the `.gmind` plain-text format ({}) was removed in the script switch; convert to a `.py` script or `.json` step list",
            path.display()
        );
    }
    Ok((raw, json!({})))
}

fn script_err_json(msg: impl Into<String>) -> String {
    json!({"__gmind_error__": msg.into()}).to_string()
}

async fn handle_plan_tour<T: ScriptTransport>(
    payload_json: &str,
    atlas: Option<&ghost_world::Atlas>,
    transport: &mut T,
) -> Result<String> {
    let payload: Value = match serde_json::from_str(payload_json) {
        Ok(v) => v,
        Err(err) => return Ok(script_err_json(format!("plan_tour invalid JSON: {err}"))),
    };
    let Some(target_arr) = payload["targets"].as_array() else {
        return Ok(script_err_json("plan_tour `targets` must be a list of system IDs"));
    };
    let mut targets = Vec::with_capacity(target_arr.len());
    for item in target_arr {
        if let Some(id) = item.as_u64() {
            targets.push(id);
        } else {
            return Ok(script_err_json(format!(
                "plan_tour target `{item}` must be an integer solar_system_id"
            )));
        }
    }
    let return_home = payload["return_home"].as_bool().unwrap_or(false);
    let start = match payload.get("start") {
        Some(v) if !v.is_null() => match v.as_u64() {
            Some(id) => id,
            None => {
                return Ok(script_err_json(format!(
                    "plan_tour `start` must be an integer solar_system_id, got `{v}`"
                )));
            }
        },
        _ => match transport.see("ship").await {
            Ok(ship) => match ship["solar_system_id"].as_u64() {
                Some(id) => id,
                None => {
                    return Ok(script_err_json(
                        "plan_tour could not determine `start` from see(\"ship\"); pass start=<solar_system_id>",
                    ));
                }
            },
            Err(err) => {
                return Ok(script_err_json(format!(
                    "plan_tour failed to read current system via see(\"ship\"): {err:#}"
                )));
            }
        },
    };

    let tour = if let Some(edge_arr) = payload.get("edges").and_then(Value::as_array) {
        let mut edges = Vec::with_capacity(edge_arr.len());
        for pair in edge_arr {
            let Some(arr) = pair.as_array() else {
                return Ok(script_err_json("plan_tour `edges` entries must be [u, v] pairs"));
            };
            if arr.len() != 2 {
                return Ok(script_err_json("plan_tour `edges` entries must be [u, v] pairs"));
            }
            let (Some(u), Some(v)) = (arr[0].as_u64(), arr[1].as_u64()) else {
                return Ok(script_err_json("plan_tour `edges` endpoints must be integer system IDs"));
            };
            edges.push((u, v));
        }
        ghost_world::plan_graph_tour(&edges, start, &targets, return_home)
    } else if let Some(atlas) = atlas {
        ghost_world::plan_system_tour(atlas, start, &targets, return_home)
    } else {
        return Ok(script_err_json(
            "plan_tour requires either an explicit `edges` list or a loaded local atlas",
        ));
    };

    Ok(serde_json::to_string(&tour)?)
}

fn handle_plan_sweep(payload_json: &str) -> Result<String> {
    let payload: Value = match serde_json::from_str(payload_json) {
        Ok(v) => v,
        Err(err) => return Ok(script_err_json(format!("plan_sweep invalid JSON: {err}"))),
    };
    let Some(site_arr) = payload["sites"].as_array() else {
        return Ok(script_err_json(
            "plan_sweep `sites` must be a list of [x, y, z] points or site dicts with `position`",
        ));
    };
    let mut sites = Vec::with_capacity(site_arr.len());
    for (idx, item) in site_arr.iter().enumerate() {
        if let Some(pos) = parse_vec3(item) {
            sites.push(ghost_world::SweepSite {
                id: format!("site-{idx}"),
                position: pos,
                radius_m: 0.0,
            });
        } else if let Some(obj) = item.as_object() {
            let pos_val = obj
                .get("position")
                .or_else(|| obj.get("point"))
                .or_else(|| obj.get("center"));
            let Some(pos) = pos_val.and_then(parse_vec3) else {
                return Ok(script_err_json(format!(
                    "plan_sweep site #{idx} missing finite 3D `position`"
                )));
            };
            let id = obj
                .get("id")
                .or_else(|| obj.get("ball_id"))
                .or_else(|| obj.get("name"))
                .and_then(|v| v.as_str().map(str::to_owned).or_else(|| v.as_u64().map(|n| n.to_string())))
                .unwrap_or_else(|| format!("site-{idx}"));
            let radius_m = obj
                .get("radius_m")
                .and_then(Value::as_f64)
                .filter(|r| r.is_finite() && *r >= 0.0)
                .unwrap_or(0.0);
            sites.push(ghost_world::SweepSite { id, position: pos, radius_m });
        } else {
            return Ok(script_err_json(format!(
                "plan_sweep site #{idx} must be [x, y, z] or a dict with `position`"
            )));
        }
    }
    let entry = match payload.get("entry") {
        Some(v) if !v.is_null() => match parse_vec3(v) {
            Some(p) => Some(p),
            None => return Ok(script_err_json("plan_sweep `entry` must be a finite [x, y, z] point")),
        },
        _ => None,
    };
    let exit = match payload.get("exit") {
        Some(v) if !v.is_null() => match parse_vec3(v) {
            Some(p) => Some(p),
            None => return Ok(script_err_json("plan_sweep `exit` must be a finite [x, y, z] point")),
        },
        _ => None,
    };
    let star = match payload.get("star") {
        Some(v) if !v.is_null() => match parse_vec3(v) {
            Some(p) => p,
            None => return Ok(script_err_json("plan_sweep `star` must be a finite [x, y, z] point")),
        },
        _ => [0.0, 0.0, 0.0],
    };
    let min_standoff_m = match payload.get("min_standoff_m") {
        Some(v) if !v.is_null() => match v.as_f64().filter(|x| x.is_finite() && *x >= 0.0) {
            Some(m) => Some(m),
            None => {
                return Ok(script_err_json(
                    "plan_sweep `min_standoff_m` must be a non-negative finite number",
                ));
            }
        },
        _ => None,
    };

    let plan = ghost_world::plan_cluster_sweep(&sites, entry, exit, star, min_standoff_m);
    Ok(serde_json::to_string(&plan)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct StubTransport {
        ship: Value,
        flown: Vec<Vec<MissionStep>>,
        fly_opts: Vec<FlyOptions>,
        safe_point_replies: std::collections::VecDeque<SafePointStatus>,
    }

    impl ScriptTransport for StubTransport {
        async fn fly(
            &mut self,
            order_id: &str,
            steps: Vec<MissionStep>,
            opts: FlyOptions,
        ) -> Result<OrderOutcome> {
            self.flown.push(steps);
            self.fly_opts.push(opts);
            Ok(OrderOutcome::done(order_id, "", 0, None))
        }

        async fn see(&mut self, what: &str) -> Result<Value> {
            match what {
                "ship" => Ok(self.ship.clone()),
                _ => Ok(json!({})),
            }
        }

        async fn heartbeat(&mut self) -> Result<HeartbeatStatus> {
            Ok(HeartbeatStatus::Alive)
        }

        async fn safe_point(&mut self, _order_id: Option<&str>) -> Result<SafePointStatus> {
            Ok(self
                .safe_point_replies
                .pop_front()
                .unwrap_or(SafePointStatus::Continue))
        }

        async fn release(&mut self) -> Result<()> {
            Ok(())
        }

        fn has_claim(&self) -> bool {
            true
        }
    }

    #[tokio::test]
    async fn monty_plan_tour_and_plan_sweep_drive_aimed_scan_steps() {
        let mut atlas = ghost_world::Atlas::default();
        atlas.record_gate_link(100, Some("SYS-A"), 200, Some("SYS-B"), 1);
        atlas.record_gate_link(100, Some("SYS-A"), 300, Some("SYS-C"), 1);
        atlas.record_gate_link(300, Some("SYS-C"), 400, Some("SYS-D"), 1);

        let src = r#"
tour = plan_tour([400, 200], return_home=False)
assert tour["visited_targets"] == [200, 400], f"got {tour}"
assert tour["total_hops"] == 4, f"got {tour}"

graph_tour = plan_tour([2, 3, 4], start=1, return_home=False, edges=[[1, 2], [2, 3], [3, 4], [4, 1], [1, 3]])
assert graph_tour["total_hops"] == 3, f"got {graph_tour}"

au = 149597870700.0
sweep = plan_sweep(
    [
        {"id": "belt-1", "position": [au, 0.0, 0.0]},
        {"id": "belt-2", "position": [au + 1000000.0, 0.0, 0.0]},
        {"id": "belt-3", "position": [0.0, 0.0, au]},
    ],
    entry=[au * 0.8, 0.0, -au * 0.4],
    exit=[-au * 0.8, 0.0, -au * 0.4],
)
assert sweep["total_scans"] == 2, f"got {sweep}"
assert sweep["sun_doglegs"] == 0, f"got {sweep}"
for stop in sweep["stops"]:
    t = fly(
        cast(point=stop["standoff"]),
        scan_around(point=stop["center"], angle_deg=stop["angle_deg"]),
    )
    assert t.done
"#;
        check_script_syntax(src, "scout.py").unwrap();
        let cfg = ScriptRunConfig {
            script_id: "scout-test".into(),
            atlas: Some(atlas),
            ..Default::default()
        };
        let mut transport = StubTransport {
            ship: json!({"solar_system_id": 100}),
            flown: Vec::new(),
            fly_opts: Vec::new(),
            safe_point_replies: Default::default(),
        };
        let rep = run_script(src, &cfg, &mut transport).await.unwrap();
        assert!(rep.completed, "script failed: {:?}", rep.error);
        assert_eq!(transport.flown.len(), 2);
        assert!(matches!(
            transport.flown[0][1].step,
            Step::ScanAround { point: Some(_), angle_deg: Some(45.0), .. }
        ));
    }

    /// The examples in "When raiders come" of `docs/missions.md`, as a mission writer would copy them.
    #[tokio::test]
    async fn the_documented_examples_for_raiders_are_accepted() {
        let docs = include_str!("../../../docs/missions.md");
        let section = docs.split("\n### ").find(|section| section.starts_with("When raiders come")).unwrap();
        let examples: Vec<&str> =
            section.split("```python\n").skip(1).map(|rest| rest.split("```").next().unwrap()).collect();
        assert_eq!(examples.len(), 2);
        let mut transport = StubTransport {
            ship: json!({"solar_system_id": 100}),
            flown: Vec::new(),
            fly_opts: Vec::new(),
            safe_point_replies: Default::default(),
        };
        for example in examples {
            let cfg = ScriptRunConfig { script_id: "documented".into(), ..Default::default() };
            let rep = run_script(example, &cfg, &mut transport).await.unwrap();
            assert!(rep.completed, "{example}: {:?}", rep.error);
        }
        assert_eq!(transport.flown.len(), 1);
        assert!(matches!(&transport.flown[0][0].step, Step::Harvest { kind, .. } if kind == "Spar"));
        assert!(transport.fly_opts[0].on_escape.is_some());
        assert_eq!(transport.fly_opts[0].max_death_chance, Some(0.02));
    }

    #[test]
    fn lint_script_flags_bare_sleep_and_wait_and_accepts_structured_waits() {
        let bare = r#"
# sleep(10) in comment is ignored
msg = "wait(seconds=5)"
sleep(15)
fly(wait(seconds=30))
"#;
        let diags = lint_script(bare, "bare.py").unwrap();
        let error_codes: Vec<&str> = diags
            .iter()
            .filter(|d| d.severity == gmind_spec::lint::Severity::Error)
            .map(|d| d.code.as_str())
            .collect();
        assert_eq!(error_codes, vec!["bare_sleep", "bare_wait"], "{diags:?}");
        assert!(
            diags.iter().any(|d| d.code == "missing_stuck_check" && d.severity == gmind_spec::lint::Severity::Warning),
            "script without stuck() must warn missing_stuck_check: {diags:?}"
        );

        let blank = r#"
sleep(5, reason="", until="timer_elapsed")
"#;
        let diags_blank = lint_script(blank, "blank.py").unwrap();
        assert!(
            diags_blank
                .iter()
                .any(|d| d.code == "empty_wait_field" && d.severity == gmind_spec::lint::Severity::Error),
            "{diags_blank:?}"
        );

        let unknown = r#"
sleep(5, reason="unknown", until="timer_elapsed")
"#;
        let diags_unknown = lint_script(unknown, "unknown.py").unwrap();
        assert!(
            diags_unknown
                .iter()
                .any(|d| d.code == "invalid_wait_reason" && d.severity == gmind_spec::lint::Severity::Error),
            "{diags_unknown:?}"
        );

        let clean = r#"
sleep(15, reason="cool_in_shade", until="timer_elapsed")
fly(wait(seconds=30, reason="hold_in_shade", until="timer_elapsed"))
obj.sleep(5)
if False:
    stuck("no progress")
"#;
        let diags_clean = lint_script(clean, "clean.py").unwrap();
        assert!(diags_clean.is_empty(), "expected 0 diagnostics, got {diags_clean:?}");

        let (secs, info) = parse_sleep_payload(
            r#"{"seconds": 12.5, "reason": "cooldown", "until": "shield_ready"}"#,
        )
        .unwrap();
        assert_eq!(secs, 12.5);
        let info = info.expect("expected ScriptSleepInfo");
        assert_eq!(info.reason.as_deref(), Some("cooldown"));
        assert_eq!(info.until.as_deref(), Some("shield_ready"));
        assert_eq!(info.max_s, 12.5);
        assert!(parse_sleep_payload(r#"{"seconds": 5, "reason": "   ", "until": "done"}"#).is_err());
        assert!(parse_sleep_payload(r#"{"seconds": 5, "reason": "unknown", "until": "done"}"#).is_err());
        assert_eq!(parse_sleep_payload("7.5").unwrap(), (7.5, None));
    }

    #[test]
    fn lint_script_points_out_missing_stuck_check_without_judging_content() {
        let missing = r#"
# stuck("comment does not count")
s = "stuck('string does not count')"
def stuck(why):
    return why
obj.stuck("attr does not count")
r = fly(wait(seconds=5, reason="hold_in_shade", until="timer_elapsed"))
"#;
        let diags = lint_script(missing, "missing.py").unwrap();
        assert_eq!(diags.len(), 1, "{diags:?}");
        assert_eq!(diags[0].code, "missing_stuck_check");
        assert_eq!(diags[0].severity, gmind_spec::lint::Severity::Warning);

        // Any script calling stuck(...) passes regardless of its condition or helper shape.
        let custom = r#"
def warn():
    s = see("ship")
    if not s["moving"] and not s["casting"]:
        stuck("custom reason")
r = fly(wait(seconds=5, reason="hold_in_shade", until="timer_elapsed"))
warn()
"#;
        let diags_ok = lint_script(custom, "custom.py").unwrap();
        assert!(diags_ok.is_empty(), "expected no diagnostics with stuck() check: {diags_ok:?}");
    }

    #[test]
    fn lint_script_flags_unknown_calls_with_line_and_flight_replacement() {
        let top = "r = fly(route(point=[1, 2, 3]))\nstuck(\"x\")\n";
        let diags = lint_script(top, "top.py").unwrap();
        let unknown: Vec<_> = diags.iter().filter(|d| d.code == "unknown_host_call").collect();
        assert_eq!(unknown.len(), 1, "{diags:?}");
        assert_eq!(unknown[0].step, Some(1));
        assert!(unknown[0].message.contains("line 1"), "{}", unknown[0].message);
        assert!(unknown[0].message.contains("flight(to=\"point\", ...)"), "{}", unknown[0].message);

        let nested = "def go():\n    return fly(route(point=[1, 2, 3]))\ngo()\nstuck(\"x\")\n";
        let diags = lint_script(nested, "nested.py").unwrap();
        let unknown: Vec<_> = diags.iter().filter(|d| d.code == "unknown_host_call").collect();
        assert_eq!(unknown.len(), 1, "{diags:?}");
        assert_eq!(unknown[0].step, Some(2));
        assert!(unknown[0].message.contains("line 2"), "{}", unknown[0].message);
        assert!(unknown[0].message.contains("flight(to=\"point\", ...)"), "{}", unknown[0].message);

        // A call used only in a branch counts too.
        let branched = "if args.get(\"go\", False):\n    fly(travel(target=\"x\"))\nstuck(\"x\")\n";
        let diags = lint_script(branched, "branched.py").unwrap();
        let unknown: Vec<_> = diags.iter().filter(|d| d.code == "unknown_host_call").collect();
        assert_eq!(unknown.len(), 1, "{diags:?}");
        assert_eq!(unknown[0].step, Some(2));
        assert!(unknown[0].message.contains("flight(to=\"object\", ...)"), "{}", unknown[0].message);

        let shade = "fly(shade())\nstuck(\"x\")\n";
        let diags = lint_script(shade, "shade.py").unwrap();
        assert!(diags.iter().any(|d| d.code == "unknown_host_call" && d.message.contains("flight(to=\"shade\", ...)" )), "{diags:?}");

        let unknown_plain = "frobnicate(1)\nstuck(\"x\")\n";
        let diags = lint_script(unknown_plain, "plain.py").unwrap();
        assert!(diags.iter().any(|d| d.code == "unknown_host_call" && d.message.contains("`frobnicate`")), "{diags:?}");
    }

    #[test]
    fn lint_script_accepts_defined_functions_builtins_and_flight() {
        let src = r#"
def helper(n):
    return len([n])
helper(1)
import json as js
js.dumps({"a": 1})
print(str(int(2)))
r = fly(flight(to="point", point=[1, 2, 3]))
if not r.done:
    stuck("x")
"#;
        let diags = lint_script(src, "ok.py").unwrap();
        assert!(diags.is_empty(), "{diags:?}");
    }

    #[test]
    fn lint_script_checks_known_call_arguments() {
        let too_many = "progress(\"text\", 2)\nstuck(\"x\")\n";
        let diags = lint_script(too_many, "many.py").unwrap();
        assert!(diags.iter().any(|d| d.code == "too_many_arguments" && d.message.contains("progress() takes from 0 to 1 positional arguments but 2 were given")), "{diags:?}");

        let bad_kw = "see(\"ship\", bogus=1)\nstuck(\"x\")\n";
        let diags = lint_script(bad_kw, "kw.py").unwrap();
        assert!(diags.iter().any(|d| d.code == "unknown_argument" && d.message.contains("`bogus`")), "{diags:?}");

        let missing = "see()\nstuck(\"x\")\n";
        let diags = lint_script(missing, "missing.py").unwrap();
        assert!(diags.iter().any(|d| d.code == "missing_argument" && d.message.contains("what")), "{diags:?}");

        let bad_step_kw = "fly(flight(to=\"point\", pont=[1, 2, 3]))\nstuck(\"x\")\n";
        let diags = lint_script(bad_step_kw, "stepkw.py").unwrap();
        assert!(diags.iter().any(|d| d.code == "unknown_argument" && d.message.contains("`pont`")), "{diags:?}");

        let bare_progress = "engines = 3\nprogress(engines)\nstuck(\"x\")\n";
        let diags = lint_script(bare_progress, "bare_progress.py").unwrap();
        let bad: Vec<_> = diags.iter().filter(|d| d.code == "invalid_progress_counts").collect();
        assert_eq!(bad.len(), 1, "{diags:?}");
        assert!(bad[0].message.contains("progress({\"engines\": 3})"), "{}", bad[0].message);

        let sum_progress = "progress(1 + 2)\nstuck(\"x\")\n";
        let diags = lint_script(sum_progress, "sum_progress.py").unwrap();
        assert!(diags.iter().any(|d| d.code == "invalid_progress_counts"), "{diags:?}");

        let good_progress = "progress({\"engines\": 3})\nprogress(engines=3)\nprogress()\nstuck(\"x\")\n";
        let diags = lint_script(good_progress, "good_progress.py").unwrap();
        assert!(diags.is_empty(), "{diags:?}");
    }

    #[test]
    fn lint_accepts_every_bundled_example_script() {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent().unwrap().parent().unwrap().join("missions");
        let mut checked = 0;
        for entry in std::fs::read_dir(&root).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().and_then(|e| e.to_str()) != Some("py") { continue; }
            let source = std::fs::read_to_string(&path).unwrap();
            let diags = lint_script(&source, &path.display().to_string()).unwrap();
            assert!(diags.is_empty(), "{}: {diags:?}", path.display());
            checked += 1;
        }
        assert!(checked >= 5, "expected bundled example scripts, checked {checked}");
    }

    #[test]
    fn lint_script_accepts_python_keywords_and_exception_builtins() {
        let src = r#"
if (args.get("a", 0) or args.get("b", 0)):
    pass
if args.get("mission") not in ("strip", "swap"):
    pass
x = not (1 and 2)
y = 1 and (2 or 3)
assert (x > 0)
try:
    raise RuntimeError("boom")
except (ValueError, KeyError):
    pass
def pair():
    return (1, 2)
raise ValueError("bad")
"#;
        // `raise` after the try/except is unreachable in practice, but lint only needs the
        // names to be known; the script still has a stuck check below.
        let src = format!("{src}stuck(\"x\")\n");
        let diags = lint_script(&src, "keywords.py").unwrap();
        assert!(diags.is_empty(), "{diags:?}");
    }

    #[test]
    fn lint_script_accepts_inline_comments_in_multiline_calls() {
        let src = r#"
flight(
    to="point",
    point=[1, 2, 3], # safe spot
)
fly(flight(
    to="object", # target kind
    target={"category": "Asteroid"},
))
see("ship", # look around
)
fly(flight(to="point", point=[1, 2, 3], note="a # b"))
stuck("x")
"#;
        let diags = lint_script(src, "comments.py").unwrap();
        assert!(diags.is_empty(), "{diags:?}");
    }

    #[test]
    fn lint_script_keeps_arguments_after_comments() {
        let src = "see(\n    # check ship state\n    \"ship\",\n)\nstuck(\"x\")\n";
        let diags = lint_script(src, "see_comment.py").unwrap();
        assert!(diags.is_empty(), "{diags:?}");

        let src = "flight(\n    to=\"point\", # destination\n    pont=[1, 2, 3],\n)\nstuck(\"x\")\n";
        let diags = lint_script(src, "pont_comment.py").unwrap();
        assert!(
            diags.iter().any(|d| d.code == "unknown_argument" && d.message.contains("`pont`")),
            "{diags:?}"
        );
    }

    #[test]
    fn lint_script_handles_from_import_forms() {
        for (label, src) in [
            ("paren", "from math import (sqrt, floor)\nsqrt(4)\nstuck(\"x\")\n"),
            ("comment", "from math import sqrt # note\nsqrt(4)\nstuck(\"x\")\n"),
            ("crlf", "from math import sqrt\r\nsqrt(4)\r\nstuck(\"x\")\r\n"),
            ("star", "from math import *\nstuck(\"x\")\n"),
            ("alias", "from math import sqrt as s\ns(4)\nstuck(\"x\")\n"),
            ("semicolon", "from math import sqrt; sqrt(4)\nstuck(\"x\")\n"),
        ] {
            let diags = lint_script(src, &format!("{label}.py")).unwrap();
            assert!(diags.is_empty(), "{label}: {diags:?}");
        }
    }

    #[test]
    fn lint_script_keyword_arguments_do_not_hide_unknown_calls() {
        let src = "r = fly(flight(to=\"object\", target={\"category\": \"Asteroid\"}, shade=True))\nfly(shade())\nstuck(\"x\")\n";
        let diags = lint_script(src, "shade_kwarg.py").unwrap();
        let unknown: Vec<_> = diags.iter().filter(|d| d.code == "unknown_host_call").collect();
        assert_eq!(unknown.len(), 1, "{diags:?}");
        assert!(unknown[0].message.contains("flight(to=\"shade\", ...)"), "{}", unknown[0].message);

        let src = "obj.route = 1\nroute()\nstuck(\"x\")\n";
        let diags = lint_script(src, "attr_assign.py").unwrap();
        assert!(diags.iter().any(|d| d.code == "unknown_host_call" && d.message.contains("`route`")), "{diags:?}");
    }

    #[tokio::test]
    async fn runtime_unknown_route_names_flight_replacement() {
        let src = "r = fly(route(point=[1, 2, 3]))\n";
        let cfg = ScriptRunConfig { script_id: "route-unit".into(), ..Default::default() };
        let mut transport = StubTransport {
            ship: json!({"solar_system_id": 100}),
            flown: Vec::new(),
            fly_opts: Vec::new(),
            safe_point_replies: Default::default(),
        };
        let rep = run_script(src, &cfg, &mut transport).await.unwrap();
        assert!(!rep.completed);
        let err = rep.error.expect("runtime error");
        assert!(err.contains("unknown host call `route`"), "{err}");
        assert!(err.contains("flight(to=\"point\", ...)"), "{err}");
    }

    #[tokio::test]
    async fn script_progress_and_stuck_end_execution_immediately() {
        let src = r#"
progress(mined=2, left=8)
progress({"mined": 5, "left": 5})
stuck("not moving or casting for 3 checks")
fly(wait(seconds=5, reason="never_reached", until="timer_elapsed"))
"#;
        let cfg = ScriptRunConfig {
            script_id: "stuck-unit".into(),
            ..Default::default()
        };
        let mut transport = StubTransport {
            ship: json!({"solar_system_id": 100}),
            flown: Vec::new(),
            fly_opts: Vec::new(),
            safe_point_replies: Default::default(),
        };
        let rep = run_script(src, &cfg, &mut transport).await.unwrap();
        assert!(!rep.completed);
        assert_eq!(
            rep.stuck_reason.as_deref(),
            Some("not moving or casting for 3 checks")
        );
        assert_eq!(rep.progress.len(), 2);
        assert_eq!(rep.progress[0].get("mined"), Some(&2.0));
        assert_eq!(rep.progress[0].get("left"), Some(&8.0));
        assert_eq!(rep.progress[1].get("mined"), Some(&5.0));
        assert!(
            transport.flown.is_empty(),
            "steps after stuck() must never execute"
        );
    }

    #[tokio::test]
    async fn script_safe_point_and_switch_wait_s_option() {
        let src = r#"
assert safe_point() is False
t = fly(
    wait(seconds=5, reason="hold_in_shade", until="timer_elapsed"),
    switch_wait_s=90.0,
)
assert t.done
assert safe_point() is True
"#;
        let cfg = ScriptRunConfig {
            script_id: "safe-point-unit".into(),
            ..Default::default()
        };
        let mut transport = StubTransport {
            ship: json!({"solar_system_id": 100}),
            flown: Vec::new(),
            fly_opts: Vec::new(),
            safe_point_replies: std::collections::VecDeque::from([
                SafePointStatus::Continue,
                SafePointStatus::SwitchRequested {
                    to_job: Some("job-x".into()),
                    reason: Some("higher priority".into()),
                },
            ]),
        };
        let rep = run_script(src, &cfg, &mut transport).await.unwrap();
        assert!(rep.completed, "script failed: {:?}", rep.error);
        assert_eq!(transport.fly_opts.len(), 1);
        assert_eq!(transport.fly_opts[0].switch_wait_s, Some(90.0));

        // Invalid switch_wait_s <= 0 must be refused cleanly.
        let bad_src = r#"
t = fly(
    wait(seconds=5, reason="hold_in_shade", until="timer_elapsed"),
    switch_wait_s=0.0,
)
assert not t.done
assert t.reason == "invalid_step"
"#;
        let mut bad_transport = StubTransport {
            ship: json!({"solar_system_id": 100}),
            flown: Vec::new(),
            fly_opts: Vec::new(),
            safe_point_replies: Default::default(),
        };
        let bad_rep = run_script(bad_src, &cfg, &mut bad_transport).await.unwrap();
        assert!(bad_rep.completed, "bad switch_wait_s script failed: {:?}", bad_rep.error);
        assert!(bad_transport.flown.is_empty());
    }

    #[tokio::test]
    async fn fly_forwards_shield_on_failure_option() {
        let src = r#"
fly(wait(seconds=5, reason="hold_in_shade", until="timer_elapsed"))
fly(wait(seconds=5, reason="hold_in_shade", until="timer_elapsed"), shield_on_failure=True)
"#;
        let cfg = ScriptRunConfig {
            script_id: "shield-opt".into(),
            ..Default::default()
        };
        let mut transport = StubTransport {
            ship: json!({"solar_system_id": 100}),
            flown: Vec::new(),
            fly_opts: Vec::new(),
            safe_point_replies: Default::default(),
        };
        let rep = run_script(src, &cfg, &mut transport).await.unwrap();
        assert!(rep.completed, "script failed: {:?}", rep.error);
        assert_eq!(transport.fly_opts.len(), 2);
        assert!(!transport.fly_opts[0].shield_on_failure);
        assert!(transport.fly_opts[1].shield_on_failure);
    }
}

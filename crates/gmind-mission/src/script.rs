//! Embedded Python (`monty` 1.7.0) script runner executed in a separate `gmind run` process beside
//! the daemon.
//!
//! Exposes exactly four host bindings to scripts:
//! - `fly(*steps, requires=..., when_attacked=..., max_death_chance=..., avoid_zones=...)`
//! - `see(what)` for `"ship"`, `"hold"`, `"surroundings"`, or `"machines"`
//! - `sleep(seconds)` (sends daemon heartbeats while sleeping so a long sleep keeps the claim)
//! - `args` (parsed caller JSON/key=value dictionary)
//!
//! Plus one step-builder function per typed step kind in [`STEP_DOCS`].

use crate::duel::WhenAttacked;
use crate::mission::Requirements;
use crate::overlay::AvoidZone;
use crate::script_ipc::{
    ClaimMode, OrderOutcome, ScriptIpcPaths, ScriptRequest, ScriptResponse,
};
use crate::step::{MissionStep, Right, STEP_DOCS, Step};
use anyhow::{Context, Result, anyhow, bail};
use monty::{MontyRun, RunProgress};
use monty_types::{
    CompileOptions, ExtFunctionResult, MontyObject, NameLookupResult, PrintWriter, ResourceLimits,
    ResourceTracker,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::Path;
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
    pub avoid_zones: Vec<AvoidZone>,
}

/// Result of a heartbeat sent by a sleeping or active script.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HeartbeatStatus {
    Alive,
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
                requires: opts.requires.clone(),
                when_attacked: opts.when_attacked,
                max_death_chance: opts.max_death_chance,
                avoid_zones: opts.avoid_zones.clone(),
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
                    if claim_seq.is_some() {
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
        // multi-minute steps inside `carry_out` without tripping IPC timeouts).
        loop {
            // Bounded poll interval for order outcome; avoids waking daemon game-observe ticks early.
            #[allow(clippy::disallowed_methods)]
            tokio::time::sleep(self.poll_interval).await;
            let resp = if let Some(peeked) = self.ipc.peek_poll_state(&self.script_id, order_id) {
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
                    if claim_seq.is_some() {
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
        let req_id = self.next_req_id();
        let req = ScriptRequest::Heartbeat {
            script_id: self.script_id.clone(),
            claim_seq: self.claim_seq,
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
    pub max_turn_duration: Duration,
    pub max_recursion_depth: usize,
    pub max_memory_bytes: Option<usize>,
    pub heartbeat_interval: Duration,
}

impl Default for ScriptRunConfig {
    fn default() -> Self {
        Self {
            script_id: format!("script-{}", crate::telemetry::unique_id()),
            filename: "script.py".to_owned(),
            args: json!({}),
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
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outcomes: Vec<OrderOutcome>,
}

/// Valid argument names for `see(what)`.
pub const SEE_TOPICS: &[&str] = &["ship", "hold", "surroundings", "machines"];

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
    def __init__(self, state, reason="", text="", step=-1, order_id=""):
        self.state = state
        self.reason = reason
        self.text = text
        self.step = step
        self.order_id = order_id
        self.done = state == "done"

def _make_step(_name, **fields):
    res = json.loads(_check_step(_name, json.dumps(fields)))
    if "error" in res:
        raise ValueError(res["error"])
    return res["step"]

def fly(*steps, **options):
    flat = []
    for s in steps:
        if isinstance(s, list):
            for item in s:
                flat.append(item)
        else:
            flat.append(s)
    o = json.loads(_fly(json.dumps({"steps": flat, **options})))
    return Trip(o["state"], o.get("reason", ""), o.get("text", ""), o.get("step", -1), o.get("order_id", ""))

def see(what):
    res = json.loads(_see(str(what)))
    if isinstance(res, dict) and "__gmind_error__" in res:
        raise ValueError(res["__gmind_error__"])
    return res

def sleep(seconds):
    res = json.loads(_sleep(str(seconds)))
    if isinstance(res, dict) and "__gmind_error__" in res:
        raise RuntimeError(res["__gmind_error__"])
    return None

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

/// Compiles `source` with the `gmind` prelude under `monty` to verify Python syntax without
/// executing any code.
pub fn check_script_syntax(source: &str, filename: &str) -> Result<()> {
    let prelude = build_prelude();
    let full_source = format!("{prelude}\n{source}\n");
    let host_names = ["_fly", "_see", "_sleep", "_args", "_check_step"];
    let input_names: Vec<String> = host_names.iter().map(|s| (*s).to_owned()).collect();
    MontyRun::new(full_source, filename, input_names, CompileOptions::default())
        .map_err(|e| anyhow!("script syntax error: {e}"))?;
    Ok(())
}

/// Runs a Python script source under `monty` 1.7.0 with strict resource limits, dispatching host
/// calls (`fly`, `see`, `sleep`, `args`) through `transport`.
pub async fn run_script<T: ScriptTransport>(
    source: &str,
    config: &ScriptRunConfig,
    transport: &mut T,
) -> Result<ScriptReport> {
    let prelude = build_prelude();
    let full_source = format!("{prelude}\n{source}\n");
    let host_names = ["_fly", "_see", "_sleep", "_args", "_check_step"];
    let input_names: Vec<String> = host_names.iter().map(|s| (*s).to_owned()).collect();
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
    let inputs: Vec<MontyObject> = host_names
        .iter()
        .map(|n| MontyObject::function((*n).to_owned(), None))
        .collect();
    let mut progress = runner.start(inputs, ResourceTracker::new(limits), PrintWriter::Stdout);

    let mut report = ScriptReport {
        script_id: config.script_id.clone(),
        orders_sent: 0,
        completed: false,
        evicted_reason: None,
        error: None,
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
            "_sleep" => {
                let secs: f64 = match arg0.trim().parse::<f64>() {
                    Ok(s) if s.is_finite() && s >= 0.0 => s,
                    _ => {
                        let err = json!({"__gmind_error__": format!("sleep() requires a non-negative finite number of seconds, got `{arg0}`")}).to_string();
                        progress = call.resume(ExtFunctionResult::Return(MontyObject::string(err)), PrintWriter::Stdout);
                        continue;
                    }
                };
                let mut remaining = Duration::from_secs_f64(secs);
                let chunk = config.heartbeat_interval.max(Duration::from_millis(10));
                let mut evicted: Option<String> = None;
                while !remaining.is_zero() {
                    let wait = remaining.min(chunk);
                    // Script-requested sleep(seconds) chunked at heartbeat_interval to keep claim alive.
                    #[allow(clippy::disallowed_methods)]
                    tokio::time::sleep(wait).await;
                    remaining = remaining.saturating_sub(wait);
                    if transport.has_claim() {
                        match transport.heartbeat().await {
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
                match parse_fly_payload(&arg0) {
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
                        report.outcomes.push(outcome.clone());
                        serde_json::to_string(&outcome)?
                    }
                }
            }
            other => {
                report.error = Some(format!("unknown host call `{other}`"));
                break;
            }
        };

        progress = call.resume(
            ExtFunctionResult::Return(MontyObject::string(reply)),
            PrintWriter::Stdout,
        );
    }

    if transport.has_claim() && report.evicted_reason.is_none() {
        let _ = transport.release().await;
    }
    Ok(report)
}

fn parse_fly_payload(raw: &str) -> std::result::Result<(Vec<MissionStep>, FlyOptions), (&'static str, String)> {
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
            "avoid_zones" => {
                opts.avoid_zones = serde_json::from_value(value.clone())
                    .map_err(|e| ("invalid_step", format!("invalid avoid_zones: {e}")))?;
            }
            other => {
                return Err((
                    "invalid_step",
                    format!(
                        "unknown fly() option `{other}`; valid options: requires, when_attacked, max_death_chance, avoid_zones"
                    ),
                ));
            }
        }
    }
    Ok((steps, opts))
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
        let (steps, requires, when_attacked, max_death_chance, avoid_zones) = match val {
            Value::Array(steps) => (Value::Array(steps), Value::Null, Value::Null, Value::Null, Value::Null),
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
                let avoid_zones = map.remove("avoid_zones").unwrap_or(Value::Null);
                (steps, requires, when_attacked, max_death_chance, avoid_zones)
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
            ("avoid_zones", avoid_zones),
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

//! Operational facts for the watch stream. State belongs to the controller.
//! The heartbeat thread can only sample it, never advance it.
use super::*;
use crate::arbiter::{
    ActiveGoal, ArbiterWorld, CommandProposal, GoalKind, GoalTick, IndustryJobState, ResourceSlot, ShipCommand,
};
use crate::step::{Step, StepResource};
use serde::Serialize;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU8};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Wait {
    PlannedRest,
    NoAssignment,
    CommandResponse,
    GameEvent,
    Cooldown,
    ShieldCooldown,
    CastCharging,
    ModuleWork,
    ProductionCompletion,
    MissingResources,
    InsufficientCargoSpace,
    AnotherAsset,
    WriterLease,
    NavigationProgress,
    ThermalRecovery,
    SafetyIntervention,
    ManualOperatorHold,
    SchedulerDelay,
    Disconnection,
    RetryingAction,
}

impl Wait {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::PlannedRest => "planned_rest",
            Self::NoAssignment => "no_assignment",
            Self::CommandResponse => "command_response",
            Self::GameEvent => "game_event",
            Self::Cooldown => "cooldown",
            Self::ShieldCooldown => "shield_cooldown",
            Self::CastCharging => "cast_charging",
            Self::ModuleWork => "module_work",
            Self::ProductionCompletion => "production_completion",
            Self::MissingResources => "missing_resources",
            Self::InsufficientCargoSpace => "insufficient_cargo_space",
            Self::AnotherAsset => "another_asset",
            Self::WriterLease => "writer_lease",
            Self::NavigationProgress => "navigation_progress",
            Self::ThermalRecovery => "thermal_recovery",
            Self::SafetyIntervention => "safety_intervention",
            Self::ManualOperatorHold => "manual_operator_hold",
            Self::SchedulerDelay => "scheduler_delay",
            Self::Disconnection => "disconnection",
            Self::RetryingAction => "retrying_action",
        }
    }

    /// True for explicit, stated wait reasons (excluding generic RPC/event polls, navigation
    /// progress, and generic retries that must not mask an unexplained stop).
    pub(crate) fn is_stated_wait(self) -> bool {
        !matches!(
            self,
            Self::NavigationProgress | Self::CommandResponse | Self::GameEvent | Self::RetryingAction
        )
    }
}

/// Top-level ship activity class reported in `operation/activity_changed`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ActivityClass {
    Active,
    Waiting,
    Unexplained,
    NoMission,
    NoShip,
}

/// Maps an in-step `ExecContext::watch` description to a concrete stated wait reason (never `"unknown"`).
pub(crate) fn classify_watch_reason(doing: &str) -> &'static str {
    let lower = doing.to_ascii_lowercase();
    if lower.contains("shield") {
        "shield_cooldown"
    } else if lower.contains("cast") || lower.contains("jump") {
        "cast_charging"
    } else if lower.contains("module")
        || lower.contains("assembly")
        || lower.contains("generator")
        || lower.contains("scanning")
        || lower.contains("looting")
        || lower.contains("cargo")
        || lower.contains("stack")
        || lower.contains("reeling")
    {
        "module_work"
    } else if lower.contains("cool") || lower.contains("shade") {
        "thermal_recovery"
    } else if lower.contains("refine") || lower.contains("collecting") || lower.contains("print") {
        "production_completion"
    } else if lower.contains("peer") || lower.contains("partner") {
        "another_asset"
    } else if lower.contains("jettison")
        || lower.contains("rate limit")
        || lower.contains("recharging")
        || lower.contains("cloak")
        || lower.contains("cooldown")
    {
        "cooldown"
    } else {
        "planned_rest"
    }
}

fn is_module_work_step(step: &str) -> bool {
    matches!(
        step,
        "install"
            | "install_exterior"
            | "uninstall"
            | "move_module"
            | "link_modules"
            | "unlink_modules"
            | "set_module_online"
            | "merge_section"
            | "detach_section"
            | "deliver_section"
    )
}

#[derive(Default, Clone)]
pub(crate) struct FlightWatch {
    pub speed_mps: Option<f64>,
    pub max_speed_mps: Option<f64>,
    pub external_k: Option<f64>,
    pub in_space: bool,
    pub has_ship: Option<bool>,
    pub last_ship_poll_ms: u64,
    pub cast_busy_until_ms: u64,
    pub module_work_until_ms: u64,
    pub creche_stage: Option<String>,
    pub shield_up: bool,
    pub shield_cooldown: bool,
    pub docked: bool,
    pub planned_wait_active: bool,
    pub planned_wait_reason: Option<&'static str>,
}

#[derive(Default)]
pub(super) struct Health {
    activity: Mutex<Activity>,
    flight: Mutex<FlightWatch>,
    planned_wait_reasons: Mutex<Vec<(u64, &'static str)>>,
    planned_wait_seq: AtomicU64,
    connected: AtomicBool,
    ever_connected: AtomicBool,
    pub(super) controller_ms: AtomicU64,
    observation_us: AtomicU64,
    pub(super) action_us: AtomicU64,
    lease: AtomicU8,
    // A writer only swaps an Arc, never waits for the sampler. The next tick refreshes a missed sample.
    snapshot: Mutex<Option<Arc<Value>>>,
    pending: Mutex<BTreeMap<String, std::sync::Weak<Mutex<Value>>>>,
}

#[derive(Default, Clone, PartialEq)]
struct Activity {
    motion: bool,
    mining: bool,
    contact: bool,
    repair: bool,
    machines: Vec<String>,
}

impl Activity {
    fn machines(&mut self, industry: &HashMap<String, crate::arbiter::IndustrySlot>) {
        self.machines = industry
            .values()
            .filter(|m| m.state == IndustryJobState::Running)
            .map(|m| m.module_id.to_string())
            .collect();
        self.machines.sort();
        self.machines.dedup();
    }

    fn slots(&self) -> Vec<Value> {
        let mut slots = Vec::new();
        if self.motion {
            slots.push(json!({"slot":"hull_motion","activity":"motion"}));
        }
        if self.mining {
            slots.push(json!({"slot":"miner_or_weapon","activity":"mining"}));
        }
        if self.contact {
            slots.push(json!({"slot":"miner_or_weapon","activity":"combat_contact"}));
        }
        if self.repair {
            slots.push(json!({"slot":"repair_unit","activity":"repair"}));
        }
        slots.extend(self.machines.iter().map(|key| json!({"slot":"printer","key":key,"activity":"production"})));
        slots
    }
}

const LEASE: [&str; 5] = ["unknown", "held", "released", "lost", "refused"];

// Weak entries disappear even when a future is cancelled while the sampler reads the list.
type Live = Arc<Mutex<Value>>;

impl LogSink {
    fn activity(&self, change: impl FnOnce(&mut Activity)) {
        let Ok(mut current) = self.source.health.activity.try_lock() else { return };
        change(&mut current);
    }

    pub(crate) fn current_activity_slots(&self) -> Vec<Value> {
        self.source
            .health
            .activity
            .lock()
            .map(|a| a.slots())
            .unwrap_or_default()
    }

    // Long-running executors can own the main loop for minutes. Keep these readings current between ticks.
    pub(super) fn activity_poll(&self, at: u64, name: &str, reply: &Value) {
        let at_ms = at / 1000;
        match name {
            "get_ship_state" => {
                if let Some(speed) = reply["speed"].as_f64() {
                    self.activity(|a| a.motion = speed >= 0.5);
                }
                let has_ship = reply["in_space"].as_bool() == Some(true)
                    || reply["docked"].as_bool() == Some(true)
                    || reply
                        .get("ship_item_id")
                        .is_some_and(|v| !v.is_null() && v.as_u64() != Some(0))
                    || reply
                        .get("ball_id")
                        .is_some_and(|v| !v.is_null() && v.as_str() != Some(""));
                if let Ok(mut w) = self.source.health.flight.try_lock() {
                    w.speed_mps = reply["speed"].as_f64();
                    w.max_speed_mps = reply["max_speed"].as_f64();
                    w.in_space = reply["in_space"].as_bool().unwrap_or(true);
                    w.has_ship = Some(has_ship);
                    w.last_ship_poll_ms = at_ms;
                }
            }
            "get_cast_status" => {
                let busy = ghost_world::cast::parse_cast_status(reply)
                    .is_some_and(|c| c.under_way() || c.phase_left_s.is_some_and(|s| s > 0.0))
                    || reply["charging"].as_bool() == Some(true)
                    || reply["plotted"].as_bool() == Some(true)
                    || reply["in_transit"].as_bool() == Some(true);
                if busy && let Ok(mut w) = self.source.health.flight.try_lock() {
                    w.cast_busy_until_ms = w.cast_busy_until_ms.max(at_ms.saturating_add(25_000));
                }
            }
            "cast_plot" | "cast_commit" | "deploy_cast" | "jump" => {
                if let Ok(mut w) = self.source.health.flight.try_lock() {
                    w.cast_busy_until_ms = w.cast_busy_until_ms.max(at_ms.saturating_add(30_000));
                }
            }
            "install_module"
            | "install_exterior_module"
            | "uninstall_module"
            | "move_module"
            | "link_modules"
            | "unlink_modules"
            | "set_module_online"
            | "merge_section"
            | "detach_section"
            | "deliver_section"
            | "set_ship_power" => {
                if let Ok(mut w) = self.source.health.flight.try_lock() {
                    w.module_work_until_ms =
                        w.module_work_until_ms.max(at_ms.saturating_add(15_000));
                }
            }
            "get_dock_status" => {
                if let Some(docked) = reply["docked"].as_bool()
                    && let Ok(mut w) = self.source.health.flight.try_lock()
                {
                    w.docked = docked;
                }
            }
            "get_temperature" => {
                if let Some(ext_k) = reply["external"]
                    .as_f64()
                    .or_else(|| reply["external_k"].as_f64())
                    && let Ok(mut w) = self.source.health.flight.try_lock()
                {
                    w.external_k = Some(ext_k);
                }
            }
            "get_beam_state" => {
                if let Some(firing) = reply["firing"].as_bool() {
                    self.activity(|a| a.mining = firing);
                }
            }
            "list_abilities" => {
                let shield_up = crate::exec::shield::is_up(reply);
                let shield_cooldown = crate::exec::shield::is_cooling(reply);
                if let Ok(mut w) = self.source.health.flight.try_lock() {
                    w.shield_up = shield_up;
                    w.shield_cooldown = shield_cooldown;
                }
                self.activity(|a| a.repair = crate::exec::repair::running_repair_unit(reply).is_some())
            }
            "list_industry" => {
                let machines = crate::arbiter::parse_industry_slots(reply);
                self.activity(|a| a.machines(&machines));
            }
            _ => {}
        }
    }

    pub(super) fn observe_flight_signal(&self, at_ms: u64, kind: &str, name: &str, fields: &Value) {
        let payload = &fields["payload"];
        match (kind, name) {
            ("decision", "creche_exit") => {
                if let Some(stage) = payload["stage"].as_str()
                    && let Ok(mut w) = self.source.health.flight.try_lock()
                {
                    w.creche_stage = Some(stage.to_owned());
                }
            }
            ("decision", "cast_quote" | "cast_waiting" | "duo_cast_waiting" | "cast_completed" | "gate_jump")
            | ("event", "cast_arrived" | "jumped") => {
                if let Ok(mut w) = self.source.health.flight.try_lock() {
                    let window_ms = if name == "cast_waiting" {
                        let wait_s = payload["wait_s"]
                            .as_f64()
                            .filter(|s| s.is_finite() && *s > 0.0)
                            .unwrap_or(15.0);
                        ((wait_s.clamp(15.0, 300.0) + 15.0) * 1_000.0) as u64
                    } else if matches!(name, "cast_completed" | "gate_jump" | "cast_arrived" | "jumped") {
                        15_000
                    } else {
                        30_000
                    };
                    w.cast_busy_until_ms = w.cast_busy_until_ms.max(at_ms.saturating_add(window_ms));
                }
            }
            ("event", "dock_changed") => {
                if let Some(docked) = payload["docked"].as_bool()
                    && let Ok(mut w) = self.source.health.flight.try_lock()
                {
                    w.docked = docked;
                }
            }
            _ => {}
        }
    }

    pub(crate) fn planned_wait_for(&self, reason: &'static str) -> PlannedWaitGuard {
        let token = self.source.health.planned_wait_seq.fetch_add(1, Ordering::AcqRel);
        if let Ok(mut stack) = self.source.health.planned_wait_reasons.lock() {
            stack.push((token, reason));
        }
        PlannedWaitGuard { log: self.clone(), token, wait_id: None, reason }
    }

    /// Marks an intentional in-step wait and records `operation/wait_entered` + `wait_exited`
    /// with what it waits for (`reason`), how gmind tells it is over (`until`), and longest time (`max_ms`).
    pub(crate) fn planned_wait_with(
        &self,
        reason: &'static str,
        until: &str,
        max_ms: Option<u64>,
    ) -> PlannedWaitGuard {
        let token = self.source.health.planned_wait_seq.fetch_add(1, Ordering::AcqRel);
        if let Ok(mut stack) = self.source.health.planned_wait_reasons.lock() {
            stack.push((token, reason));
        }
        let wait_id = unique_id();
        let mut payload = json!({
            "scope": "step",
            "wait_id": wait_id,
            "reason": reason,
            "until": until,
        });
        if let Some(ms) = max_ms {
            payload["expected_duration_ms"] = json!(ms);
        }
        self.write("operation", "wait_entered", payload);
        PlannedWaitGuard { log: self.clone(), token, wait_id: Some(wait_id), reason }
    }

    pub(crate) fn flight_watch(&self) -> FlightWatch {
        let mut w = self.source.health.flight.lock().map(|w| w.clone()).unwrap_or_default();
        if let Ok(stack) = self.source.health.planned_wait_reasons.lock() {
            w.planned_wait_active = !stack.is_empty();
            w.planned_wait_reason = stack.last().map(|(_, r)| *r);
        }
        w
    }

    fn track(&self, id: &str, fields: Value) -> Live {
        let live = Arc::new(Mutex::new(fields));
        if let Ok(mut p) = self.source.health.pending.try_lock() {
            p.retain(|_, entry| entry.strong_count() != 0);
            p.insert(id.to_owned(), Arc::downgrade(&live));
        }
        live
    }

    pub fn connected(&self, controller: &str) {
        let health = &self.source.health;
        if let Ok(mut slots) = health.activity.try_lock() {
            *slots = Activity::default();
        }
        if let Ok(mut position) = self.source.position.try_lock() {
            *position = Default::default();
        }
        let again = health.ever_connected.swap(true, Ordering::Relaxed);
        if again {
            self.write("operation", "wait_exited", json!({"reason":Wait::Disconnection,"scope":"connection"}));
            self.source.session.store(IDS.fetch_add(1, Ordering::Relaxed), Ordering::Relaxed);
        }
        health.lease.store(0, Ordering::Relaxed);
        health.observation_us.store(0, Ordering::Relaxed);
        health.controller_ms.store(0, Ordering::Relaxed);
        health.connected.store(true, Ordering::Release);
        if let Ok(mut snapshot) = health.snapshot.try_lock() {
            *snapshot = None;
        }
        self.write("operation", if again { "reconnected" } else { "connected" }, json!({"controller_id":controller}));
    }

    pub fn disconnected(&self) {
        let health = &self.source.health;
        if health.connected.swap(false, Ordering::AcqRel) {
            self.write("operation", "disconnected", json!({}));
            self.write(
                "operation",
                "wait_entered",
                json!({"reason":Wait::Disconnection,"scope":"connection","until":"connected"}),
            );
        }
    }

    pub fn lease(&self, state: &str, controller: &str) {
        let Some(code) = LEASE.iter().position(|s| *s == state) else { return };
        let old = self.source.health.lease.swap(code as u8, Ordering::Relaxed);
        if old as usize != code {
            self.write(
                "operation",
                "lease_changed",
                json!({"from":LEASE[old as usize],"to":state,"controller_id":controller}),
            );
            if state == "held" || old == 1 {
                self.write(
                    "operation",
                    "controller_handover",
                    json!({"controller_id":controller,"controlling":state=="held"}),
                );
            }
        }
    }

    pub(crate) fn pulse(&self) {
        self.source.health.controller_ms.store(now_ms(), Ordering::Relaxed);
    }

    pub(super) fn observed(&self, at: u64) {
        self.source.health.observation_us.fetch_max(at, Ordering::Relaxed);
    }

    pub(crate) fn ship(&self, id: u64) {
        if id == 0 {
            return;
        }
        let old = self.source.asset.swap(id, Ordering::Relaxed);
        if old != id {
            if let Ok(mut slots) = self.source.health.activity.try_lock() {
                *slots = Activity::default();
            }
            self.write(
                "operation",
                "ship_changed",
                json!({"previous_asset_id":(old!=0).then(||old.to_string()),"asset_id":id.to_string()}),
            );
        }
    }

    pub(super) fn heartbeat(&self) {
        let s = &self.source;
        let h = &s.health;
        let at = now_us();
        let last = h.controller_ms.load(Ordering::Relaxed);
        let connected = h.connected.load(Ordering::Acquire);
        let age = (last != 0).then(|| (at / 1000).saturating_sub(last));
        let status = match age {
            _ if !connected => "offline",
            None => "unknown",
            Some(ms) if Duration::from_millis(ms) >= crate::daemon::LEASE_HEARTBEAT_MAX_AGE => "stale",
            _ => "running",
        };
        let cached = h.snapshot.lock().ok().and_then(|v| v.clone());
        let live =
            h.pending.lock().map(|p| p.values().filter_map(|v| v.upgrade()).collect::<Vec<_>>()).unwrap_or_default();
        let pending: Vec<_> = live.iter().filter_map(|v| v.try_lock().ok().map(|v| v.clone())).collect();
        let mut view = cached
            .as_deref()
            .cloned()
            .unwrap_or_else(|| json!({"mode":null,"missions":[],"active_slots":[],"waiting_reason":null}));
        if !connected {
            view = json!({"mode":null,"missions":[],"active_slots":[],"waiting_reason":Wait::Disconnection});
        } else {
            let activity = h.activity.lock().ok().map(|a| a.clone()).unwrap_or_default();
            view["active_slots"] = json!(activity.slots());
            for item in &pending {
                if let Some(reason) = item["payload"].get("reason") {
                    view["waiting_reason"] = reason.clone();
                }
                if let Some(slot) = item.get("resource_slot")
                    && let Some(slots) = view["active_slots"].as_array_mut()
                {
                    let mut claim = slot.clone();
                    claim["action_id"] = item["action_id"].clone();
                    claim["activity"] = item["command"].clone();
                    slots.push(claim);
                }
                if let Some(missions) = view["missions"].as_array_mut()
                    && let Some(m) =
                        missions.iter_mut().find(|m| m["step_id"] == item["step_id"] && !item["step_id"].is_null())
                {
                    if let Some(progress) = item.get("progress") {
                        m["progress"] = progress.clone();
                    }
                    if let Some(reason) = item["payload"].get("reason") {
                        m["waiting_reason"] = reason.clone();
                    }
                }
            }
        }
        let seen = h.observation_us.load(Ordering::Relaxed);
        let action = h.action_us.load(Ordering::Relaxed);
        let writer = s.last_write.load(Ordering::Relaxed);
        let payload = json!({
            "version":crate::BUILD_VERSION,"pid":std::process::id(),
            "connected":connected,"controller_status":status,"controller_age_ms":age,
            "lease":LEASE[h.lease.load(Ordering::Relaxed) as usize],
            "last_observation_us":(seen!=0).then_some(seen),"last_action_us":(action!=0).then_some(action),
            "writer_last_success_ms":(writer!=0).then_some(writer),
            "writer_status":if writer==0 {"unknown"} else if (at/1000).saturating_sub(writer)>3000 {"stale"} else {"writing"},
            "queue_depth":self.tx.max_capacity()-self.tx.capacity(),"dropped":self.dropped_count(),
            "skipped_looks":s.skipped_looks.load(Ordering::Relaxed),
            "critical_dropped":s.critical_dropped.load(Ordering::Relaxed),"write_errors":s.write_errors.load(Ordering::Relaxed),
            "in_flight":pending,"state":view,
        });
        self.send_at(at, "operation", "heartbeat", json!({"payload":payload}));
    }
}

// Scoped to the future being polled, including a machine order flying beside the controller.
// Propagating a global "current step" would misattribute calls from other tasks.
tokio::task_local! { static CURRENT: Action; }

pub(super) fn correlate(fields: &mut Value) {
    let _ = CURRENT.try_with(|a| {
        fields["action_id"] = json!(a.id);
        if let Some(ids) = &a.mission {
            ids.attach(fields);
        }
    });
}

#[derive(Clone)]
pub(crate) struct Action {
    id: String,
    log: LogSink,
    mission: Option<Identity>,
    step: &'static str,
    slot: ResourceSlot,
    live: Live,
    ended: Arc<AtomicBool>,
}

impl Action {
    pub(crate) async fn scope<T>(action: Option<Self>, future: impl Future<Output = T>) -> T {
        match action {
            Some(action) => CURRENT.scope(action, future).await,
            None => future.await,
        }
    }

    fn emit(&self, name: &str, payload: Value) {
        let mut fields = json!({"action_id":self.id,"resource_slot":self.slot,"payload":payload});
        if let Some(ids) = &self.mission {
            ids.attach(&mut fields);
        }
        self.log.send_at(now_us(), "operation", name, fields);
    }

    pub(crate) fn progress(value: &Value) {
        let _ = CURRENT.try_with(|a| {
            if let Ok(mut live) = a.live.try_lock() {
                live["progress"] = compact(value);
            }
            let mut payload = json!({"progress": value});
            if let Some(ids) = &a.mission {
                payload["goal_id"] = json!(ids.mission);
                if let Some(idx) = ids.index {
                    payload["step_index"] = json!(idx);
                }
            }
            if !a.step.is_empty() {
                payload["do"] = json!(a.step);
            }
            a.emit("progress_changed", payload);
        });
    }

    pub(crate) fn finish(&self, result: &Result<Value>) {
        self.ended.store(true, Ordering::Release);
        match result {
            Ok(_) => {
                self.log.source.health.action_us.store(now_us(), Ordering::Relaxed);
                self.emit("action_succeeded", json!({}));
            }
            Err(err) => self.emit("action_failed", json!({"failure_code":failure_code(&format!("{err:#}"))})),
        }
    }
}

impl Drop for Action {
    fn drop(&mut self) {
        if Arc::strong_count(&self.ended) == 1 && !self.ended.swap(true, Ordering::AcqRel) {
            self.emit("action_cancelled", json!({}));
        }
    }
}

fn compact(progress: &Value) -> Value {
    if let Some(object) = progress.as_object() {
        Value::Object(
            object
                .iter()
                .filter(|(_, v)| v.is_number() || v.is_boolean())
                .take(12)
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
        )
    } else if progress.is_number() {
        progress.clone()
    } else {
        Value::Null
    }
}

/// RAII guard marking an intentional in-step wait (cooling, shield cooldown, cast charging,
/// module work, partner rendezvous) with its stated reason so `activity_changed` and
/// `step_mismatch` classify legitimate parked phases accurately.
pub(crate) struct PlannedWaitGuard {
    log: LogSink,
    token: u64,
    wait_id: Option<String>,
    reason: &'static str,
}

impl Drop for PlannedWaitGuard {
    fn drop(&mut self) {
        if let Ok(mut stack) = self.log.source.health.planned_wait_reasons.lock()
            && let Some(pos) = stack.iter().rposition(|(t, _)| *t == self.token)
        {
            stack.remove(pos);
        }
        if let Some(ref wait_id) = self.wait_id {
            self.log.write(
                "operation",
                "wait_exited",
                json!({"scope": "step", "wait_id": wait_id, "reason": self.reason}),
            );
        }
    }
}

pub(crate) struct Interval {
    _live: Live,
    _planned_wait: Option<PlannedWaitGuard>,
    log: LogSink,
    id: String,
    reason: Wait,
}

impl Interval {
    pub(super) fn id(&self) -> &str {
        &self.id
    }
    pub(crate) fn new(log: &LogSink, reason: Wait, mut detail: Value) -> Self {
        let id = unique_id();
        detail["reason"] = json!(reason);
        detail["wait_id"] = json!(id);
        if let Some(command) = detail["command"].as_str() {
            let activity = match command {
                "start_mining" | "stop_mining" | "aim_mining" => Some("mining"),
                _ => gmind_client::scope_of(command),
            };
            detail["activity"] = json!(activity);
        }
        let mut fields = json!({"payload":detail});
        if let Some(activity) = fields["payload"].get("activity").and_then(Value::as_str) {
            let slot = match activity {
                "cargo" => Some(ResourceSlot::CargoTransfer),
                "combat" | "mining" => Some(ResourceSlot::MinerOrWeapon),
                "nav" => Some(ResourceSlot::HullMotion),
                _ => None,
            };
            if let Some(slot) = slot {
                fields["resource_slot"] = json!(slot);
                fields["command"] = fields["payload"]["command"].clone();
            }
        }
        correlate(&mut fields);
        let live = log.track(&id, fields.clone());
        log.send_at(now_us(), "operation", "wait_entered", fields);
        let _planned_wait = reason
            .is_stated_wait()
            .then(|| log.planned_wait_for(reason.as_str()));
        Self { _live: live, _planned_wait, log: log.clone(), id, reason }
    }
}

impl Drop for Interval {
    fn drop(&mut self) {
        self.log.write("operation", "wait_exited", json!({"wait_id":self.id,"reason":self.reason}));
    }
}

fn failure_code(error: &str) -> &'static str {
    crate::script_ipc::classify_reason(error)
}

#[derive(Clone)]
struct Identity {
    mission: String,
    execution: String,
    assignment: String,
    index: Option<usize>,
}

impl Identity {
    fn attach(&self, fields: &mut Value) {
        fields["mission"] = json!(self.mission);
        fields["mission_execution_id"] = json!(self.execution);
        fields["assignment_id"] = json!(self.assignment);
        if let Some(i) = self.index {
            fields["step_id"] = json!(format!("{}/{i}", self.execution));
            fields["step_index"] = json!(i);
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Hold {
    Waiting,
    Blocked,
    Paused,
}

struct Execution {
    log: LogSink,
    ids: Identity,
    hold: Option<(Wait, Hold)>,
    progress: Value,
    step: &'static str,
    started: bool,
    contested: Option<Value>,
}

impl Execution {
    fn emit(&self, name: &str, mut payload: Value) {
        if matches!(
            name,
            "step_entered"
                | "step_waiting"
                | "step_blocked"
                | "step_resumed"
                | "step_failed"
                | "step_timed_out"
                | "step_cancelled"
                | "step_completed"
                | "progress_changed"
        ) && let Some(obj) = payload.as_object_mut()
        {
            obj.entry("goal_id").or_insert_with(|| json!(self.ids.mission));
            if let Some(idx) = self.ids.index {
                obj.entry("step_index").or_insert_with(|| json!(idx));
            }
            if !self.step.is_empty() {
                obj.entry("do").or_insert_with(|| json!(self.step));
            }
        }
        let mut fields = json!({"payload":payload});
        self.ids.attach(&mut fields);
        self.log.send_at(now_us(), "operation", name, fields);
    }

    fn resume(&mut self, continues: bool) {
        if let Some((reason, kind)) = self.hold.take() {
            let why = json!({"reason":reason});
            if let Some(resource) = self.contested.take()
                && continues
            {
                self.emit("resource_resumed", json!({"resource_slot":resource}));
            }
            self.emit("wait_exited", why.clone());
            if continues {
                match kind {
                    Hold::Blocked => self.emit("mission_unblocked", why.clone()),
                    Hold::Paused => self.emit("mission_resumed", why.clone()),
                    Hold::Waiting => {}
                }
                if self.ids.index.is_some() {
                    self.emit("step_resumed", why);
                }
            }
        }
    }

    fn hold(&mut self, reason: Wait, kind: Hold, mut detail: Value) {
        if self.hold == Some((reason, kind)) {
            return;
        }
        self.resume(true);
        self.hold = Some((reason, kind));
        if let Some(resource) = detail.get("resource_slot") {
            self.contested = Some(resource.clone());
            self.emit("resource_contended", detail.clone());
        }
        detail["reason"] = json!(reason);
        match kind {
            Hold::Blocked => self.emit("mission_blocked", detail.clone()),
            Hold::Paused => {
                if reason == Wait::SafetyIntervention {
                    self.emit("mission_preempted_by_safety", detail.clone());
                }
                self.emit("mission_paused", detail.clone());
            }
            Hold::Waiting => {}
        }
        if self.ids.index.is_some() {
            self.emit(if kind == Hold::Blocked { "step_blocked" } else { "step_waiting" }, detail.clone());
        }
        self.emit("wait_entered", detail);
    }

    fn enter(&mut self, index: usize, step: &GoalKind, world: &ArbiterWorld) {
        if self.ids.index == Some(index) {
            return;
        }
        self.resume(true);
        if !self.started {
            self.emit("mission_started", json!({}));
            self.started = true;
        }
        self.ids.index = Some(index);
        self.progress = Value::Null;
        let (kind, slot, expected) = match step {
            GoalKind::RechargeCap { target_mj, .. } => ("recharge", None, json!({"capacitor_mj_at_least":target_mj})),
            GoalKind::WaitUntil { duration_ms, until_ms, reason, until } => {
                let mut exp = json!({"duration_ms": duration_ms, "until_ms": until_ms});
                if let Some(r) = reason {
                    exp["reason"] = json!(r);
                }
                if let Some(u) = until {
                    exp["until"] = json!(u);
                }
                ("wait", None, exp)
            }
            GoalKind::FinishOrders { .. } => ("finish_orders", None, json!({"all_machines_idle":true})),
            GoalKind::CraftOrder { machine_key, recipe_id, target_batches, .. } => (
                "craft",
                world.find_printer(machine_key).map(|p| p.resource()),
                json!({"machine":machine_key,"recipe_id":recipe_id,"target_batches":target_batches}),
            ),
            GoalKind::DelegatedStep { step, .. } => {
                let slot = match step.resource() {
                    StepResource::HullMotion => ResourceSlot::HullMotion,
                    StepResource::CastSlot => ResourceSlot::CastSlot,
                    StepResource::CargoTransfer => ResourceSlot::CargoTransfer,
                    StepResource::ShipSystem => ResourceSlot::ShipSystem,
                };
                let expected = match step.as_ref() {
                    Step::Call { command, .. } => json!({"condition":"command_response","command":command}),
                    Step::Travel { point, gap, shade, .. } => {
                        json!({"condition":"arrival","point":point,"gap_m":gap,"shade":shade})
                    }
                    Step::Route { point, outside, gap } => {
                        json!({"condition":"arrival","point":point,"outside":outside,"gap_m":gap})
                    }
                    Step::Harvest { stock, max_cuts, max_rock_s, .. } => {
                        json!({"condition":"harvest","target_stock":stock,"max_cuts":max_cuts,"max_rock_s":max_rock_s})
                    }
                    Step::Extract { want, seconds, .. } => {
                        json!({"condition":"extract","quantity":want,"duration_s":seconds})
                    }
                    Step::Refuel { to_kg, floor_kg, .. } => {
                        json!({"condition":"fuel","target_kg":to_kg,"minimum_kg":floor_kg})
                    }
                    Step::Jump { .. } => json!({"condition":"system_changed","from":world.snap.solar_system_id}),
                    _ => json!({"condition":"executor_success","executor":step.kind()}),
                };
                (step.kind(), Some(slot), expected)
            }
            GoalKind::Sequence { .. } => ("sequence", None, json!({"all_steps":true})),
        };
        self.step = kind;
        self.emit("step_entered", json!({"step":kind,"resource_slot":slot,"expected":expected}));
    }

    fn update(&mut self, progress: Value) {
        if !progress.is_null() && progress != self.progress {
            self.emit("progress_changed", json!({"progress":progress}));
            self.progress = progress;
        }
    }

    fn complete_step(&mut self) {
        self.resume(false);
        self.emit("step_completed",json!({"step":self.step,"basis":if self.step=="call" {"command_response"} else if matches!(self.step,"craft"|"recharge"|"wait"|"finish_orders") {"condition_met"} else {"executor_success"}}));
        self.ids.index = None;
    }
}

/// Grace window (ms) before an unstated pause on a mission is emitted as `class: "unexplained"`.
/// When emitted, `since_ms` is dated back to when the unexplained pause began.
const UNEXPLAINED_GRACE_MS: u64 = 5_000;

#[derive(Clone, PartialEq)]
struct EmittedActivity {
    class: ActivityClass,
    reason: Option<&'static str>,
    goal_id: Option<String>,
    since_ms: u64,
    active_slots: Vec<Value>,
}

#[derive(Default)]
pub(crate) struct Operations {
    active: BTreeMap<String, Execution>,
    idle: Option<Wait>,
    last_activity: Option<EmittedActivity>,
    unexplained_since_ms: Option<u64>,
    unexplained_reported: bool,
}

impl Operations {
    pub(crate) fn sync(&mut self, goals: &mut [ActiveGoal], sink: Option<&LogSink>, restore: bool) {
        let Some(log) = sink else { return };
        let removed: Vec<_> = self
            .active
            .iter()
            .filter(|(id, e)| !goals.iter().any(|g| g.id == **id && g.execution_id.as_ref() == Some(&e.ids.execution)))
            .map(|(id, _)| id.clone())
            .collect();
        for id in removed {
            self.cancel(&id, "removed");
        }
        for goal in goals {
            if self.active.contains_key(&goal.id) {
                continue;
            }
            let restored = goal.execution_id.is_some();
            let execution = goal.execution_id.get_or_insert_with(unique_id).clone();
            let assignment = goal.assignment_id.get_or_insert_with(|| goal.id.clone()).clone();
            let ids = Identity { mission: goal.id.clone(), execution, assignment, index: None };
            let e = Execution {
                log: log.clone(),
                ids,
                hold: None,
                progress: Value::Null,
                step: "",
                started: restore && restored,
                contested: None,
            };
            let details = json!({"priority":goal.priority,"template_sha256":goal.mission_sha256,"steps":goal.steps().len(),"cursor":goal.steps_done()});
            if restore {
                e.emit(if restored { "mission_restored" } else { "mission_restarted" }, details);
                if restored {
                    e.emit("mission_resumed", json!({"after":"restore"}));
                }
            } else {
                e.emit("mission_accepted", details);
                e.emit("mission_queued", json!({}));
            }
            self.active.insert(goal.id.clone(), e);
        }
    }

    pub(crate) fn cancel(&mut self, id: &str, reason: &str) {
        if let Some(mut e) = self.active.remove(id) {
            e.resume(false);
            if e.ids.index.is_some() {
                e.emit("step_cancelled", json!({"reason":reason}));
            }
            e.emit("mission_cancelled", json!({"reason":reason}));
        }
    }

    pub(crate) fn fail(&mut self, id: &str, error: &str) {
        if let Some(mut e) = self.active.remove(id) {
            e.resume(false);
            let code = failure_code(error);
            let why = json!({"failure_code":code,"error":error});
            if e.ids.index.is_some() {
                e.emit(if code == "timeout" { "step_timed_out" } else { "step_failed" }, why.clone());
            }
            e.emit("mission_failed", why);
        }
    }

    pub(crate) fn retry(&mut self, id: &str, error: &str, attempt: u32) {
        if let Some(e) = self.active.get_mut(id) {
            let code = failure_code(error);
            let reason = match code {
                "insufficient_cargo_space" => Wait::InsufficientCargoSpace,
                "missing_resources" => Wait::MissingResources,
                "cooldown" => Wait::Cooldown,
                _ => Wait::RetryingAction,
            };
            let detail = json!({"failure_code":code,"attempt":attempt,"until":"next_attempt"});
            e.emit("action_retry_scheduled", detail.clone());
            e.hold(reason, Hold::Waiting, detail);
        }
    }

    pub(crate) fn pause(&mut self, goals: &[ActiveGoal], reason: Wait) {
        for goal in goals {
            if (reason != Wait::SafetyIntervention || goal.needs_ship())
                && let Some(e) = self.active.get_mut(&goal.id)
            {
                e.hold(reason, Hold::Paused, json!({}));
            }
        }
    }

    pub(crate) fn block(&mut self, id: &str, reason: Wait, detail: Value) {
        if let Some(e) = self.active.get_mut(id) {
            e.hold(reason, Hold::Blocked, detail);
        }
    }

    pub(crate) fn tick(&mut self, goal: &ActiveGoal, before: usize, told: &GoalTick, world: &ArbiterWorld) {
        let Some(e) = self.active.get_mut(&goal.id) else { return };
        let done = matches!(told, GoalTick::Done);
        let end = if done { goal.steps().len() } else { goal.steps_done() };
        for index in before..end {
            e.enter(index, &goal.steps()[index], world);
            e.complete_step();
        }
        if done {
            e.emit("mission_completed", json!({}));
            self.active.remove(&goal.id);
            return;
        }
        let Some(step) = goal.steps().get(end) else { return };
        if world.ship_is_busy
            && matches!(told, GoalTick::Blocked(_))
            && !matches!(step, GoalKind::CraftOrder { .. } | GoalKind::FinishOrders { .. })
        {
            e.hold(
                Wait::SchedulerDelay,
                Hold::Blocked,
                json!({"resource_slot":{"slot":"hull_motion"},"requires":"hull_motion"}),
            );
            return;
        }
        e.enter(end, step, world);
        match step {
            GoalKind::RechargeCap { .. } => e.update(json!({"capacitor_mj":world.snap.capacitor})),
            GoalKind::CraftOrder { completed_batches, batch_started, .. } => {
                e.update(json!({"completed_batches":completed_batches,"batch_started":batch_started}))
            }
            GoalKind::DelegatedStep { progress, .. } => e.update(progress.clone()),
            _ => {}
        }
        match told {
            GoalTick::Blocked(_) if !goal.requires.is_empty() => {
                e.hold(Wait::MissingResources, Hold::Blocked, json!({"requires":goal.requires}))
            }
            GoalTick::Blocked(_) => match step {
                GoalKind::WaitUntil { duration_ms, until_ms, reason, until } => {
                    let mut detail = json!({"expected_duration_ms": duration_ms, "until_ms": until_ms});
                    if let Some(r) = reason {
                        detail["wait_for"] = json!(r);
                    }
                    if let Some(u) = until {
                        detail["until"] = json!(u);
                    }
                    e.hold(Wait::PlannedRest, Hold::Waiting, detail)
                }
                GoalKind::RechargeCap { target_mj, .. } => {
                    e.hold(Wait::Cooldown, Hold::Waiting, json!({"capacitor_mj_at_least":target_mj}))
                }
                GoalKind::FinishOrders { .. } | GoalKind::CraftOrder { .. } => {
                    e.hold(Wait::ProductionCompletion, Hold::Waiting, json!({"until":"job_ready"}))
                }
                _ => e.resume(false),
            },
            GoalTick::Held(why) => e.hold(Wait::SafetyIntervention, Hold::Blocked, json!({"detail":why})),
            GoalTick::Failed(why) => {
                let wait = match failure_code(why) {
                    "hold_full" => Wait::InsufficientCargoSpace,
                    "missing_materials" | "missing_requirement" => Wait::MissingResources,
                    "cooldown" => Wait::Cooldown,
                    _ => Wait::RetryingAction,
                };
                e.hold(wait, Hold::Blocked, json!({"detail":why}));
            }
            GoalTick::Propose(_) => {
                if let Some(due) = goal.rests_until(Some(world.snap.solar_system_id)) {
                    e.hold(Wait::SchedulerDelay, Hold::Waiting, json!({"until_ms":due}));
                }
            }
            GoalTick::Done => {}
        }
    }

    pub(crate) fn is_waiting(&self, goal_id: &str) -> bool {
        self.active
            .get(goal_id)
            .is_some_and(|e| e.hold.is_some_and(|(w, _)| w.is_stated_wait()))
    }

    pub(crate) fn begin(&mut self, win: &CommandProposal, log: &LogSink) -> Action {
        let (mission, step) = match self.active.get_mut(&win.goal_id) {
            Some(e) => {
                e.resume(true);
                (Some(e.ids.clone()), e.step)
            }
            None => (None, ""),
        };
        let id = unique_id();
        let command = match &win.command {
            ShipCommand::ExecuteStep { step, .. } => json!(step.kind()),
            other => json!(other)["cmd"].take(),
        };
        let mut fields = json!({"action_id":id,"resource_slot":win.resource,"command":command});
        if let Some(m) = &mission {
            m.attach(&mut fields);
        }
        let live = log.track(&id, fields);
        let a = Action { log: log.clone(), id, mission, step, slot: win.resource.clone(), live, ended: Arc::default() };
        a.emit("action_started", json!({"goal_id":win.goal_id,"command":command,"priority":win.priority}));
        a
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sample(
        &mut self,
        log: &LogSink,
        mode: &str,
        world: &ArbiterWorld,
        park: bool,
        mining: bool,
        repair: bool,
        sunlit_k: f64,
    ) {
        let idle = if park {
            Some(Wait::ManualOperatorHold)
        } else if mode == "Escape" {
            Some(Wait::SafetyIntervention)
        } else if self.active.is_empty() {
            Some(Wait::NoAssignment)
        } else {
            None
        };
        if self.idle != idle {
            if let Some(reason) = self.idle {
                log.write("operation", "wait_exited", json!({"scope":"controller","reason":reason}));
            }
            if let Some(reason) = idle {
                log.write("operation", "wait_entered", json!({"scope":"controller","reason":reason}));
            }
            self.idle = idle;
        }
        log.activity(|a| {
            a.motion = world.snap.speed >= 0.5 || world.ws.leaping;
            a.mining = mining;
            a.contact =
                world.active_feral_fight.as_ref().is_some_and(|fight| fight.fight) || !world.snap.aggressors.is_empty();
            a.repair = repair;
            a.machines(&world.industry);
        });
        let now = now_us();
        let at_ms = now / 1_000;
        let active_slots = log.current_activity_slots();
        let fw = log.flight_watch();
        let shaded = world.snap.is_shaded(sunlit_k);
        let goal_id = self
            .active
            .iter()
            .find(|(_, e)| e.hold.is_none())
            .or_else(|| self.active.iter().next())
            .map(|(id, _)| id.clone());
        self.update_activity_class(
            log,
            now,
            at_ms,
            mode,
            park,
            goal_id,
            active_slots,
            &fw,
            shaded,
        );
        self.snapshot(log, mode, world, idle);
    }

    /// Samples activity class during long-running delegated steps inside `MachineWork::beside`
    /// so shield cooldowns, cast charging, module work, active printers, and unexplained stops
    /// emit `activity_changed` transitions promptly without waiting for the step to return.
    pub(crate) fn sample_beside(
        &mut self,
        log: &LogSink,
        goal_id: &str,
        owner_held: bool,
        sunlit_k: f64,
        at_ms: u64,
    ) {
        let active_slots = log.current_activity_slots();
        let fw = log.flight_watch();
        let shaded = fw.external_k.is_some_and(|k| k < sunlit_k);
        self.update_activity_class(
            log,
            at_ms.saturating_mul(1_000),
            at_ms,
            "Mission",
            owner_held,
            Some(goal_id.to_owned()),
            active_slots,
            &fw,
            shaded,
        );
    }

    /// Emits `activity_changed` with class `no_ship` and clears any stale waiting reason in the
    /// heartbeat snapshot when the character currently has no ship (e.g. `auto_respawn_wait` or
    /// `get_ship_state` reporting null `ball_id` / `ship_item_id`).
    pub(crate) fn report_no_ship(&mut self, log: &LogSink, at_ms: u64) {
        let fw = FlightWatch {
            has_ship: Some(false),
            ..FlightWatch::default()
        };
        self.update_activity_class(
            log,
            at_ms.saturating_mul(1_000),
            at_ms,
            "Respawn",
            false,
            None,
            Vec::new(),
            &fw,
            false,
        );
        let view = Arc::new(json!({
            "mode": "Respawn",
            "missions": [],
            "waiting_reason": Value::Null,
            "speed_mps": 0.0,
            "tick": 0,
        }));
        if let Ok(mut snapshot) = log.source.health.snapshot.try_lock() {
            *snapshot = Some(view);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn update_activity_class(
        &mut self,
        log: &LogSink,
        at_us: u64,
        at_ms: u64,
        mode: &str,
        park: bool,
        goal_id: Option<String>,
        active_slots: Vec<Value>,
        fw: &FlightWatch,
        shaded: bool,
    ) {
        let step_name = goal_id
            .as_deref()
            .and_then(|id| self.active.get(id))
            .map(|e| e.step)
            .unwrap_or("");
        let stated_goal_wait = goal_id
            .as_deref()
            .and_then(|id| self.active.get(id))
            .and_then(|e| e.hold.map(|(w, _)| w))
            .filter(|w| w.is_stated_wait());

        let no_ship = fw.has_ship == Some(false) || mode == "Respawn";
        let (class, reason, since_override) = if no_ship {
            self.unexplained_since_ms = None;
            self.unexplained_reported = false;
            (ActivityClass::NoShip, None, None)
        } else if !active_slots.is_empty() {
            self.unexplained_since_ms = None;
            self.unexplained_reported = false;
            (ActivityClass::Active, None, None)
        } else if park {
            self.unexplained_since_ms = None;
            self.unexplained_reported = false;
            (ActivityClass::Waiting, Some(Wait::ManualOperatorHold.as_str()), None)
        } else if mode == "Escape" {
            self.unexplained_since_ms = None;
            self.unexplained_reported = false;
            (ActivityClass::Waiting, Some(Wait::SafetyIntervention.as_str()), None)
        } else if goal_id.is_none() {
            self.unexplained_since_ms = None;
            self.unexplained_reported = false;
            (ActivityClass::NoMission, None, None)
        } else if fw.shield_cooldown
            && (step_name == "shield" || goal_id.as_deref() == Some("P1:shield"))
        {
            self.unexplained_since_ms = None;
            self.unexplained_reported = false;
            (ActivityClass::Waiting, Some(Wait::ShieldCooldown.as_str()), None)
        } else if at_ms < fw.cast_busy_until_ms {
            self.unexplained_since_ms = None;
            self.unexplained_reported = false;
            (ActivityClass::Waiting, Some(Wait::CastCharging.as_str()), None)
        } else if at_ms < fw.module_work_until_ms || is_module_work_step(step_name) {
            self.unexplained_since_ms = None;
            self.unexplained_reported = false;
            (ActivityClass::Waiting, Some(Wait::ModuleWork.as_str()), None)
        } else if let Some(pw) = fw.planned_wait_reason {
            self.unexplained_since_ms = None;
            self.unexplained_reported = false;
            (ActivityClass::Waiting, Some(pw), None)
        } else if let Some(w) = stated_goal_wait {
            self.unexplained_since_ms = None;
            self.unexplained_reported = false;
            (ActivityClass::Waiting, Some(w.as_str()), None)
        } else if step_name == "shield" {
            self.unexplained_since_ms = None;
            self.unexplained_reported = false;
            (ActivityClass::Waiting, Some(Wait::ShieldCooldown.as_str()), None)
        } else if step_name == "shade" && shaded {
            self.unexplained_since_ms = None;
            self.unexplained_reported = false;
            (ActivityClass::Waiting, Some(Wait::ThermalRecovery.as_str()), None)
        } else if step_name == "wait" {
            self.unexplained_since_ms = None;
            self.unexplained_reported = false;
            (ActivityClass::Waiting, Some(Wait::PlannedRest.as_str()), None)
        } else {
            let started = *self.unexplained_since_ms.get_or_insert(at_ms);
            if self.last_activity.is_some()
                && at_ms.saturating_sub(started) < UNEXPLAINED_GRACE_MS
            {
                return;
            }
            (ActivityClass::Unexplained, None, Some(started))
        };

        let (goal_id, step_name, active_slots) = if class == ActivityClass::NoShip {
            (None, "", Vec::new())
        } else {
            (goal_id, step_name, active_slots)
        };
        let same_class_group = self.last_activity.as_ref().is_some_and(|prev| {
            prev.class == class && prev.reason == reason && prev.goal_id == goal_id
        });
        let since_ms = if same_class_group {
            self.last_activity
                .as_ref()
                .map_or(at_ms, |prev| prev.since_ms)
        } else {
            since_override.unwrap_or(at_ms)
        };
        let next = EmittedActivity {
            class,
            reason,
            goal_id: goal_id.clone(),
            since_ms,
            active_slots: active_slots.clone(),
        };
        if self.last_activity.as_ref() != Some(&next) {
            self.last_activity = Some(next);
            let mut payload = json!({
                "class": class,
                "since_ms": since_ms,
                "active_slots": active_slots,
            });
            if let Some(r) = reason {
                payload["reason"] = json!(r);
            }
            if let Some(id) = goal_id.as_ref() {
                payload["goal_id"] = json!(id);
            }
            if !step_name.is_empty() {
                payload["step"] = json!(step_name);
            }
            log.send_at(at_us, "operation", "activity_changed", json!({"payload": payload}));
        }
        if class == ActivityClass::Unexplained
            && !self.unexplained_reported
            && at_ms.saturating_sub(since_ms) >= UNEXPLAINED_GRACE_MS
        {
            self.unexplained_reported = true;
            log.send_at(
                at_us,
                "decision",
                "unexplained_stop",
                json!({"payload": {
                    "goal_id": goal_id,
                    "step": step_name,
                    "since_ms": since_ms,
                    "duration_ms": at_ms.saturating_sub(since_ms),
                }}),
            );
        }
    }

    pub(crate) fn snapshot(&self, log: &LogSink, mode: &str, world: &ArbiterWorld, idle: Option<Wait>) {
        let missions: Vec<_> = self
            .active
            .values()
            .map(|e| {
                let mut m = json!({"step":e.step,"progress":compact(&e.progress),"waiting_reason":e.hold.map(|h|h.0)});
                e.ids.attach(&mut m);
                m
            })
            .collect();
        let view = Arc::new(json!({"mode":mode,"missions":missions,
            "waiting_reason":idle.or_else(||self.active.values().find_map(|e|e.hold.map(|h|h.0))),
            "speed_mps":world.snap.speed,"tick":world.tick}));
        if let Ok(mut snapshot) = log.source.health.snapshot.try_lock() {
            *snapshot = Some(view);
        }
    }
}

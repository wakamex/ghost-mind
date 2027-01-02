//! Operational facts for the watch stream. State belongs to the controller.
//! The heartbeat thread can only sample it, never advance it.
use super::*;
use crate::industry_types::{IndustryJobState, ResourceSlot};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU8};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Wait {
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
    pub fn as_str(self) -> &'static str {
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
    pub fn is_stated_wait(self) -> bool {
        !matches!(
            self,
            Self::NavigationProgress | Self::CommandResponse | Self::GameEvent | Self::RetryingAction
        )
    }
}

/// Top-level ship activity class reported in `operation/activity_changed`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ActivityClass {
    Active,
    Waiting,
    Unexplained,
    NoMission,
    NoShip,
}

/// Maps an in-step `ExecContext::watch` description to a concrete stated wait reason (never `"unknown"`).
pub fn classify_watch_reason(doing: &str) -> &'static str {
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

pub fn is_module_work_step(step: &str) -> bool {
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
pub struct FlightWatch {
    pub position: Option<[f64; 3]>,
    pub solar_system_id: Option<u64>,
    pub speed_mps: Option<f64>,
    pub max_speed_mps: Option<f64>,
    pub external_k: Option<f64>,
    pub internal_k: Option<f64>,
    pub in_space: bool,
    pub has_ship: Option<bool>,
    pub last_ship_poll_ms: u64,
    pub cast_busy_until_ms: u64,
    pub cast_plotted: bool,
    pub cast_under_way: bool,
    pub cast_phase_left_s: Option<f64>,
    /// The last look that showed a cast plotted or under way, and when that was.
    pub last_cast: Option<(u64, ghost_world::cast::CastStatus)>,
    /// What the last quote, asked for or of a plot, told of whether the cast can go, and when that was.
    pub last_cast_quote: Option<(u64, Value)>,
    pub casts_completed: u64,
    pub leap_active: bool,
    pub flight_target: Option<[f64; 3]>,
    pub flight_target_arrival_m: f64,
    pub flight_target_seq: u64,
    pub latest_cargo: Option<Arc<Value>>,
    pub latest_industry: Option<Arc<Value>>,
    pub mining_active: bool,
    pub module_work_until_ms: u64,
    pub creche_stage: Option<String>,
    pub shield_up: bool,
    pub shield_cooldown: bool,
    pub docked: bool,
    pub planned_wait_active: bool,
    pub planned_wait_reason: Option<&'static str>,
    pub planned_wait_started_ms: Option<u64>,
    pub planned_wait_max_ms: Option<u64>,
}

struct PlannedWaitEntry {
    token: u64,
    reason: &'static str,
    started_ms: u64,
    max_ms: Option<u64>,
}

/// Breadcrumb naming the active goal, step, and computation inside the control loop.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoopBreadcrumb {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub goal_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<String>,
    pub computation: String,
}

/// Marker written beside `daemon_state.json` when the heartbeat thread terminates a hung daemon.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HungStepMarker {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub goal_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<String>,
    pub computation: String,
    pub controller_age_ms: u64,
    pub timeout_ms: u64,
    pub ts_ms: u64,
    pub pid: u32,
}

struct LoopWatchdog {
    timeout: Duration,
    marker_path: Option<PathBuf>,
    exit_code: i32,
    fired: AtomicBool,
}

pub fn write_hung_marker(path: &Path, marker: &HungStepMarker) -> std::io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("json.tmp");
    let body = serde_json::to_vec(marker)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    std::fs::write(&tmp, body)?;
    std::fs::rename(&tmp, path)
}

pub fn take_hung_marker(path: &Path) -> Option<HungStepMarker> {
    let raw = std::fs::read(path).ok()?;
    let _ = std::fs::remove_file(path);
    serde_json::from_slice(&raw).ok()
}

#[derive(Default)]
pub struct Health {
    activity: Mutex<Activity>,
    flight: Mutex<FlightWatch>,
    planned_wait_reasons: Mutex<Vec<PlannedWaitEntry>>,
    planned_wait_seq: AtomicU64,
    connected: AtomicBool,
    ever_connected: AtomicBool,
    pub(super) controller_ms: AtomicU64,
    last_pulse: Mutex<Option<std::time::Instant>>,
    breadcrumb: Mutex<LoopBreadcrumb>,
    watchdog: Mutex<Option<Arc<LoopWatchdog>>>,
    observation_us: AtomicU64,
    pub(super) action_us: AtomicU64,
    lease: AtomicU8,
    // A writer only swaps an Arc, never waits for the sampler. The next tick refreshes a missed sample.
    pub snapshot: Mutex<Option<Arc<Value>>>,
    pending: Mutex<BTreeMap<String, std::sync::Weak<Mutex<Value>>>>,
}

#[derive(Default, Clone, PartialEq)]
pub struct Activity {
    pub motion: bool,
    pub mining: bool,
    pub contact: bool,
    pub repair: bool,
    machines: Vec<String>,
}

impl Activity {
    pub fn machines(&mut self, industry: &HashMap<String, crate::industry_types::IndustrySlot>) {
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
    pub fn activity(&self, change: impl FnOnce(&mut Activity)) {
        let Ok(mut current) = self.source.health.activity.try_lock() else { return };
        change(&mut current);
    }

    pub fn current_activity_slots(&self) -> Vec<Value> {
        self.source
            .health
            .activity
            .lock()
            .map(|a| a.slots())
            .unwrap_or_default()
    }

    // Long-running executors can own the main loop for minutes. Keep these readings current between ticks.
    #[doc(hidden)]
    pub fn activity_poll(&self, at: u64, name: &str, reply: &Value) {
        self.activity_poll_with_args(at, name, &Value::Null, reply);
    }

    pub(super) fn activity_poll_with_args(&self, at: u64, name: &str, args: &Value, reply: &Value) {
        let at_ms = at / 1000;
        let quote = match name {
            "get_cast_quote" => reply,
            "cast_plot" | "get_cast_status" => &reply["plot"]["quote"],
            _ => &Value::Null,
        };
        if quote.is_object()
            && let Ok(mut w) = self.source.health.flight.try_lock()
        {
            let told = json!({
                "why_not": quote["why_not"],
                "payload_kg": quote["payload_kg"],
                "capacity_kg": quote["capacity_kg"],
                "arrival": quote["arrival"],
            });
            w.last_cast_quote = Some((at_ms, told));
        }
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
                    let pos = crate::resolve::parse_vec3(&reply["position"]);
                    let sys = reply["solar_system_id"].as_u64();
                    if let (Some(prev_sys), Some(new_sys)) = (w.solar_system_id, sys)
                        && prev_sys != new_sys
                    {
                        w.casts_completed = w.casts_completed.saturating_add(1);
                        w.flight_target = None;
                        w.cast_plotted = false;
                        w.cast_under_way = false;
                    }
                    if pos.is_some() {
                        w.position = pos;
                    }
                    if sys.is_some() {
                        w.solar_system_id = sys;
                    }
                    let speed = reply["speed"].as_f64();
                    let max_speed = reply["max_speed"].as_f64();
                    w.speed_mps = speed;
                    w.max_speed_mps = max_speed;
                    w.leap_active = reply["leap_active"].as_bool() == Some(true)
                        || reply["leaping"].as_bool() == Some(true)
                        || matches!(
                            (speed, max_speed),
                            (Some(s), Some(ms)) if ms > 1.0 && s > ms * 1.5
                        );
                    w.in_space = reply["in_space"].as_bool().unwrap_or(true);
                    w.has_ship = Some(has_ship);
                    w.last_ship_poll_ms = at_ms;
                }
            }
            "fly_to" => {
                if let (Some(x), Some(y), Some(z)) = (
                    args["x"].as_f64(),
                    args["y"].as_f64(),
                    args["z"].as_f64(),
                ) && x.is_finite()
                    && y.is_finite()
                    && z.is_finite()
                    && let Ok(mut w) = self.source.health.flight.try_lock()
                {
                    let next = [x, y, z];
                    let arrival_m = args["distance"]
                        .as_f64()
                        .filter(|d| d.is_finite() && *d >= 0.0)
                        .unwrap_or(100.0)
                        .max(100.0);
                    let advance_seq = match w.flight_target {
                        None => true,
                        Some(prev) => {
                            let shift = ghost_world::shapes::norm(ghost_world::shapes::sub(prev, next));
                            shift > 500.0
                                && w.position.is_some_and(|p| {
                                    ghost_world::shapes::norm(ghost_world::shapes::sub(p, prev))
                                        <= w.flight_target_arrival_m + 1_000.0
                                })
                        }
                    };
                    if advance_seq {
                        w.flight_target_seq = w.flight_target_seq.saturating_add(1);
                    }
                    w.flight_target = Some(next);
                    w.flight_target_arrival_m = arrival_m;
                }
            }
            "stop" | "dock" => {
                if let Ok(mut w) = self.source.health.flight.try_lock() {
                    w.flight_target = None;
                    w.leap_active = false;
                }
            }
            "get_cast_status" => {
                let parsed = ghost_world::cast::parse_cast_status(reply);
                let under_way = parsed.as_ref().is_some_and(|c| c.under_way())
                    || reply["charging"].as_bool() == Some(true)
                    || reply["in_transit"].as_bool() == Some(true);
                let plotted = parsed.as_ref().is_some_and(|c| c.plotted)
                    || reply["plotted"].as_bool() == Some(true);
                let phase_left_s = parsed
                    .as_ref()
                    .and_then(|c| c.phase_left_s)
                    .filter(|s| s.is_finite() && *s > 0.0);
                let busy = under_way || plotted || phase_left_s.is_some();
                if let Ok(mut w) = self.source.health.flight.try_lock() {
                    w.cast_plotted = plotted;
                    w.cast_under_way = under_way;
                    w.cast_phase_left_s = phase_left_s;
                    if busy {
                        let extra_ms = phase_left_s
                            .map(|s| ((s.clamp(5.0, 300.0) + 15.0) * 1_000.0) as u64)
                            .unwrap_or(25_000);
                        w.cast_busy_until_ms = w.cast_busy_until_ms.max(at_ms.saturating_add(extra_ms));
                    }
                    if let Some(cast) = parsed.filter(|_| under_way || plotted) {
                        w.last_cast = Some((at_ms, cast));
                    }
                }
            }
            "cast_plot" | "cast_commit" | "deploy_cast" | "jump" => {
                if let Ok(mut w) = self.source.health.flight.try_lock() {
                    w.cast_busy_until_ms = w.cast_busy_until_ms.max(at_ms.saturating_add(30_000));
                    if name == "cast_plot" {
                        w.cast_plotted = true;
                    } else {
                        w.cast_under_way = true;
                    }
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
                let ext_k = reply["external"]
                    .as_f64()
                    .or_else(|| reply["external_k"].as_f64());
                let int_k = reply["internal"]
                    .as_f64()
                    .or_else(|| reply["internal_k"].as_f64());
                if (ext_k.is_some() || int_k.is_some())
                    && let Ok(mut w) = self.source.health.flight.try_lock()
                {
                    if let Some(v) = ext_k {
                        w.external_k = Some(v);
                    }
                    if let Some(v) = int_k {
                        w.internal_k = Some(v);
                    }
                }
            }
            "get_beam_state" => {
                if let Some(firing) = reply["firing"].as_bool() {
                    self.activity(|a| a.mining = firing);
                    if let Ok(mut w) = self.source.health.flight.try_lock() {
                        w.mining_active = firing;
                    }
                }
            }
            "list_cargo" => {
                if let Ok(mut w) = self.source.health.flight.try_lock() {
                    w.latest_cargo = Some(Arc::new(reply.clone()));
                }
            }
            "list_abilities" => {
                let shield_up = crate::industry_types::shield_is_up(reply);
                let shield_cooldown = crate::industry_types::shield_is_cooling(reply);
                if let Ok(mut w) = self.source.health.flight.try_lock() {
                    w.shield_up = shield_up;
                    w.shield_cooldown = shield_cooldown;
                }
                self.activity(|a| a.repair = crate::industry_types::running_repair_unit(reply).is_some())
            }
            "list_industry" => {
                let machines = crate::industry_types::parse_industry_slots(reply);
                self.activity(|a| a.machines(&machines));
                if let Ok(mut w) = self.source.health.flight.try_lock() {
                    w.latest_industry = Some(Arc::new(reply.clone()));
                }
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
                    if matches!(name, "cast_completed" | "gate_jump" | "cast_arrived" | "jumped") {
                        w.casts_completed = w.casts_completed.saturating_add(1);
                        w.cast_plotted = false;
                        w.cast_under_way = false;
                        w.cast_phase_left_s = None;
                        w.flight_target = None;
                    }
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

    pub fn planned_wait_for(&self, reason: &'static str) -> PlannedWaitGuard {
        let token = self.source.health.planned_wait_seq.fetch_add(1, Ordering::AcqRel);
        let started_ms = crate::daemon_core::now_ms();
        if let Ok(mut stack) = self.source.health.planned_wait_reasons.lock() {
            stack.push(PlannedWaitEntry { token, reason, started_ms, max_ms: None });
        }
        PlannedWaitGuard { log: self.clone(), token, wait_id: None, reason }
    }

    /// Marks an intentional in-step wait and records `operation/wait_entered` + `wait_exited`
    /// with what it waits for (`reason`), how gmind tells it is over (`until`), and longest time (`max_ms`).
    pub fn planned_wait_with(
        &self,
        reason: &'static str,
        until: &str,
        max_ms: Option<u64>,
    ) -> PlannedWaitGuard {
        let token = self.source.health.planned_wait_seq.fetch_add(1, Ordering::AcqRel);
        let started_ms = crate::daemon_core::now_ms();
        if let Ok(mut stack) = self.source.health.planned_wait_reasons.lock() {
            stack.push(PlannedWaitEntry { token, reason, started_ms, max_ms });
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

    pub fn flight_watch(&self) -> FlightWatch {
        let mut w = self.source.health.flight.lock().map(|w| w.clone()).unwrap_or_default();
        if let Ok(stack) = self.source.health.planned_wait_reasons.lock() {
            w.planned_wait_active = !stack.is_empty();
            if let Some(entry) = stack.last() {
                w.planned_wait_reason = Some(entry.reason);
                w.planned_wait_started_ms = Some(entry.started_ms);
                w.planned_wait_max_ms = entry.max_ms;
            }
        }
        w
    }

    pub fn track(&self, id: &str, fields: Value) -> Live {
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
        if let Ok(mut last_pulse) = health.last_pulse.lock() {
            *last_pulse = None;
        }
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

    pub fn pulse(&self) {
        self.source.health.controller_ms.store(now_ms(), Ordering::Relaxed);
        if let Ok(mut last_pulse) = self.source.health.last_pulse.lock() {
            *last_pulse = Some(std::time::Instant::now());
        }
    }

    pub fn set_loop_computation(&self, computation: impl Into<String>) {
        if let Ok(mut b) = self.source.health.breadcrumb.lock() {
            b.goal_id = None;
            b.step = None;
            b.computation = computation.into();
        }
    }

    pub fn set_loop_step(
        &self,
        goal_id: impl Into<String>,
        step: impl Into<String>,
        computation: impl Into<String>,
    ) {
        if let Ok(mut b) = self.source.health.breadcrumb.lock() {
            b.goal_id = Some(goal_id.into());
            b.step = Some(step.into());
            b.computation = computation.into();
        }
    }

    pub fn arm_loop_watchdog(
        &self,
        timeout: Duration,
        marker_path: Option<PathBuf>,
        exit_code: i32,
    ) {
        if let Ok(mut wd) = self.source.health.watchdog.lock() {
            *wd = Some(Arc::new(LoopWatchdog {
                timeout,
                marker_path,
                exit_code,
                fired: AtomicBool::new(false),
            }));
        }
    }

    pub fn disarm_loop_watchdog(&self) {
        if let Ok(mut wd) = self.source.health.watchdog.lock() {
            *wd = None;
        }
    }

    fn handle_control_loop_hang(
        &self,
        wd: &LoopWatchdog,
        elapsed: Duration,
        controller_age_ms: Option<u64>,
    ) {
        let crumb = self
            .source
            .health
            .breadcrumb
            .try_lock()
            .ok()
            .map(|b| b.clone())
            .unwrap_or_default();
        let age_ms = elapsed.as_millis() as u64;
        let timeout_ms = wd.timeout.as_millis() as u64;
        let marker = HungStepMarker {
            goal_id: crumb.goal_id.clone(),
            step: crumb.step.clone(),
            computation: if crumb.computation.is_empty() {
                "unknown".to_owned()
            } else {
                crumb.computation.clone()
            },
            controller_age_ms: controller_age_ms.unwrap_or(age_ms),
            timeout_ms,
            ts_ms: crate::daemon_core::wall_clock_ms(),
            pid: std::process::id(),
        };
        if let Some(path) = &wd.marker_path {
            let _ = write_hung_marker(path, &marker);
        }
        let step_label = marker.step.as_deref().unwrap_or("none");
        let goal_label = marker.goal_id.as_deref().unwrap_or("none");
        let _ = writeln!(
            std::io::stderr(),
            "control loop hung for {age_ms} ms (limit {timeout_ms} ms) in goal={goal_label} step={step_label} computation={}; exiting with code {}",
            marker.computation,
            wd.exit_code
        );
        self.write(
            "decision",
            "control_loop_hung",
            json!({
                "goal_id": marker.goal_id,
                "step": marker.step,
                "computation": marker.computation,
                "controller_age_ms": marker.controller_age_ms,
                "elapsed_ms": age_ms,
                "timeout_ms": timeout_ms,
                "exit_code": wd.exit_code,
            }),
        );
        self.flush_within(Duration::from_secs(2));
        std::process::exit(wd.exit_code);
    }

    pub(super) fn observed(&self, at: u64) {
        self.source.health.observation_us.fetch_max(at, Ordering::Relaxed);
    }

    pub fn ship(&self, id: u64) {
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
            Some(ms) if Duration::from_millis(ms) >= crate::daemon_core::LEASE_HEARTBEAT_MAX_AGE => "stale",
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
        let wd = h.watchdog.lock().ok().and_then(|w| w.clone());
        if let Some(wd) = wd {
            let stalled = h.last_pulse.try_lock().ok().and_then(|p| *p).map(|t| t.elapsed());
            if let Some(elapsed) = stalled
                && elapsed >= wd.timeout
                && !wd.fired.swap(true, Ordering::AcqRel)
            {
                self.handle_control_loop_hang(&wd, elapsed, age);
            }
        }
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
pub struct Action {
    pub id: String,
    pub log: LogSink,
    pub mission: Option<Identity>,
    pub step: &'static str,
    pub slot: ResourceSlot,
    pub live: Live,
    pub ended: Arc<AtomicBool>,
}

impl Action {
    pub async fn scope<T>(action: Option<Self>, future: impl Future<Output = T>) -> T {
        match action {
            Some(action) => CURRENT.scope(action, future).await,
            None => future.await,
        }
    }

    pub fn emit(&self, name: &str, payload: Value) {
        let mut fields = json!({"action_id":self.id,"resource_slot":self.slot,"payload":payload});
        if let Some(ids) = &self.mission {
            ids.attach(&mut fields);
        }
        self.log.send_at(now_us(), "operation", name, fields);
    }

    pub fn progress(value: &Value) {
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

    pub fn finish(&self, result: &Result<Value>) {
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

pub fn compact(progress: &Value) -> Value {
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
pub struct PlannedWaitGuard {
    log: LogSink,
    token: u64,
    wait_id: Option<String>,
    reason: &'static str,
}

impl Drop for PlannedWaitGuard {
    fn drop(&mut self) {
        if let Ok(mut stack) = self.log.source.health.planned_wait_reasons.lock()
            && let Some(pos) = stack.iter().rposition(|e| e.token == self.token)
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

pub struct Interval {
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
    pub fn new(log: &LogSink, reason: Wait, mut detail: Value) -> Self {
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

pub fn failure_code(error: &str) -> &'static str {
    crate::script_ipc::classify_reason(error)
}

#[derive(Clone)]
pub struct Identity {
    pub mission: String,
    pub execution: String,
    pub assignment: String,
    pub index: Option<usize>,
}

impl Identity {
    pub fn attach(&self, fields: &mut Value) {
        fields["mission"] = json!(self.mission);
        fields["mission_execution_id"] = json!(self.execution);
        fields["assignment_id"] = json!(self.assignment);
        if let Some(i) = self.index {
            fields["step_id"] = json!(format!("{}/{i}", self.execution));
            fields["step_index"] = json!(i);
        }
    }
}


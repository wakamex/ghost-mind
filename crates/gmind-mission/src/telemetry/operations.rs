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
    Unknown,
}

#[derive(Default)]
pub(super) struct Health {
    activity: Mutex<Activity>,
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
    fn activity(&self, at: u64, change: impl FnOnce(&mut Activity)) {
        let Ok(mut current) = self.source.health.activity.try_lock() else { return };
        let mut next = current.clone();
        change(&mut next);
        if next != *current {
            *current = next.clone();
            drop(current);
            self.send_at(at, "operation", "activity_changed", json!({"payload":{"active_slots":next.slots()}}));
        }
    }

    // Long-running executors can own the main loop for minutes. Keep these readings current between ticks.
    pub(super) fn activity_poll(&self, at: u64, name: &str, reply: &Value) {
        match name {
            "get_ship_state" => {
                if let Some(speed) = reply["speed"].as_f64() {
                    self.activity(at, |a| a.motion = speed >= 0.5);
                }
            }
            "get_beam_state" => {
                if let Some(firing) = reply["firing"].as_bool() {
                    self.activity(at, |a| a.mining = firing);
                }
            }
            "list_abilities" => {
                self.activity(at, |a| a.repair = crate::exec::repair::running_repair_unit(reply).is_some())
            }
            "list_industry" => {
                let machines = crate::arbiter::parse_industry_slots(reply);
                self.activity(at, |a| a.machines(&machines));
            }
            _ => {}
        }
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
            a.emit("progress_changed", json!({"progress":value}));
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

pub(crate) struct Interval {
    _live: Live,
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
        Self { _live: live, log: log.clone(), id, reason }
    }
}

impl Drop for Interval {
    fn drop(&mut self) {
        self.log.write("operation", "wait_exited", json!({"wait_id":self.id,"reason":self.reason}));
    }
}

fn failure_code(error: &str) -> &'static str {
    let error = error.to_ascii_lowercase();
    if error.contains("gave no answer")
        || error.contains("timeout")
        || error.contains("timed out")
        || error.contains("deadline")
    {
        "timeout"
    } else if error.contains("cooldown") {
        "cooldown"
    } else if error.contains("cargo") && (error.contains("space") || error.contains("room")) {
        "insufficient_cargo_space"
    } else if error.contains("fuel") || error.contains("requires") {
        "missing_resources"
    } else if error.contains("invalid_params") {
        "invalid_params"
    } else {
        "execution_error"
    }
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
    fn emit(&self, name: &str, payload: Value) {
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
            GoalKind::WaitUntil { duration_ms, until_ms } => {
                ("wait", None, json!({"duration_ms":duration_ms,"until_ms":until_ms}))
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

#[derive(Default)]
pub(crate) struct Operations {
    active: BTreeMap<String, Execution>,
    idle: Option<Wait>,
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
                GoalKind::WaitUntil { duration_ms, until_ms } => e.hold(
                    Wait::PlannedRest,
                    Hold::Waiting,
                    json!({"expected_duration_ms":duration_ms,"until_ms":until_ms}),
                ),
                GoalKind::RechargeCap { target_mj, .. } => {
                    e.hold(Wait::Cooldown, Hold::Waiting, json!({"capacitor_mj_at_least":target_mj}))
                }
                GoalKind::FinishOrders { .. } | GoalKind::CraftOrder { .. } => {
                    e.hold(Wait::ProductionCompletion, Hold::Waiting, json!({"until":"job_ready"}))
                }
                _ => e.hold(Wait::Unknown, Hold::Blocked, json!({})),
            },
            GoalTick::Held(why) => e.hold(Wait::SafetyIntervention, Hold::Blocked, json!({"detail":why})),
            GoalTick::Failed(why) => e.hold(
                if matches!(step, GoalKind::CraftOrder { .. }) { Wait::MissingResources } else { Wait::Unknown },
                Hold::Blocked,
                json!({"detail":why}),
            ),
            GoalTick::Propose(_) => {
                if let Some(due) = goal.rests_until(Some(world.snap.solar_system_id)) {
                    e.hold(Wait::SchedulerDelay, Hold::Waiting, json!({"until_ms":due}));
                }
            }
            GoalTick::Done => {}
        }
    }

    pub(crate) fn begin(&mut self, win: &CommandProposal, log: &LogSink) -> Action {
        let mission = self.active.get_mut(&win.goal_id).map(|e| {
            e.resume(true);
            e.ids.clone()
        });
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
        let a = Action { log: log.clone(), id, mission, slot: win.resource.clone(), live, ended: Arc::default() };
        a.emit("action_started", json!({"goal_id":win.goal_id,"command":command,"priority":win.priority}));
        a
    }

    pub(crate) fn sample(
        &mut self,
        log: &LogSink,
        mode: &str,
        world: &ArbiterWorld,
        park: bool,
        mining: bool,
        repair: bool,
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
        log.activity(now_us(), |a| {
            a.motion = world.snap.speed >= 0.5 || world.ws.leaping;
            a.mining = mining;
            a.contact =
                world.active_feral_fight.as_ref().is_some_and(|fight| fight.fight) || !world.snap.aggressors.is_empty();
            a.repair = repair;
            a.machines(&world.industry);
        });
        self.snapshot(log, mode, world, idle);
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

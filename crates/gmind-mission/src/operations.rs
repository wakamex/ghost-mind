//! Session-level operation & health tracker built over `gmind_spec::telemetry::operations`.

use crate::arbiter::{
    ActiveGoal, ArbiterWorld, CommandProposal, GoalKind, GoalTick, ResourceSlot, ShipCommand,
};
use crate::step::{FlightTo, Step, StepResource};
use crate::telemetry::operations::*;
use crate::telemetry::{LogSink, now_us, unique_id};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::sync::Arc;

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
    seeks_shade: bool,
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
            GoalKind::WaitUntil { duration_ms, until_ms, reason, until, .. } => {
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
                    Step::Flight(FlightTo::Point { point, gap, .. }) => {
                        json!({"condition":"arrival","point":point,"gap_m":gap})
                    }
                    Step::Flight(FlightTo::Object { gap, shade, .. }) => {
                        json!({"condition":"arrival","gap_m":gap,"shade":shade})
                    }
                    Step::Flight(FlightTo::Outside { gap, .. }) => {
                        json!({"condition":"arrival","outside":true,"gap_m":gap})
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
                    _ => json!({"condition":"executor_success","executor":step.label()}),
                };
                (step.kind(), Some(slot), expected)
            }
            GoalKind::Sequence { .. } => ("sequence", None, json!({"all_steps":true})),
        };
        self.step = kind;
        self.seeks_shade = matches!(step, GoalKind::DelegatedStep { step, .. } if matches!(**step, Step::Flight(FlightTo::Shade { .. })));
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
pub struct Operations {
    active: BTreeMap<String, Execution>,
    idle: Option<Wait>,
    last_activity: Option<EmittedActivity>,
    unexplained_since_ms: Option<u64>,
    unexplained_reported: bool,
}

impl Operations {
    pub fn sync(&mut self, goals: &mut [ActiveGoal], sink: Option<&LogSink>, restore: bool) {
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
                seeks_shade: false,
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

    pub fn cancel(&mut self, id: &str, reason: &str) {
        if let Some(mut e) = self.active.remove(id) {
            e.resume(false);
            if e.ids.index.is_some() {
                e.emit("step_cancelled", json!({"reason":reason}));
            }
            e.emit("mission_cancelled", json!({"reason":reason}));
        }
    }

    pub fn fail(&mut self, id: &str, error: &str) {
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

    pub fn retry(&mut self, id: &str, error: &str, attempt: u32) {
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

    pub fn pause(&mut self, goals: &[ActiveGoal], reason: Wait) {
        for goal in goals {
            if (reason != Wait::SafetyIntervention || goal.needs_ship())
                && let Some(e) = self.active.get_mut(&goal.id)
            {
                e.hold(reason, Hold::Paused, json!({}));
            }
        }
    }

    pub fn block(&mut self, id: &str, reason: Wait, detail: Value) {
        if let Some(e) = self.active.get_mut(id) {
            e.hold(reason, Hold::Blocked, detail);
        }
    }

    /// Emits `step_completed` (and `mission_completed` when `done`) immediately after a step
    /// finishes booking, without waiting for the next daemon tick.
    pub fn complete_finished_step(
        &mut self,
        goal: &ActiveGoal,
        before: usize,
        done: bool,
        world: &ArbiterWorld,
    ) {
        let Some(e) = self.active.get_mut(&goal.id) else { return };
        let end = if done { goal.steps().len() } else { goal.steps_done() };
        for index in before..end {
            e.enter(index, &goal.steps()[index], world);
            e.complete_step();
        }
        if done {
            e.emit("mission_completed", json!({}));
            self.active.remove(&goal.id);
        }
    }

    pub fn tick(&mut self, goal: &ActiveGoal, before: usize, told: &GoalTick, world: &ArbiterWorld) {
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
                GoalKind::WaitUntil { duration_ms, until_ms, reason, until, .. } => {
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

    pub fn is_waiting(&self, goal_id: &str) -> bool {
        self.active
            .get(goal_id)
            .is_some_and(|e| e.hold.is_some_and(|(w, _)| w.is_stated_wait()))
    }

    pub fn begin(&mut self, win: &CommandProposal, log: &LogSink) -> Action {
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
    pub fn sample(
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
    pub fn sample_beside(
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
    pub fn report_no_ship(&mut self, log: &LogSink, at_ms: u64) {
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
        let seeks_shade = goal_id.as_deref().and_then(|id| self.active.get(id)).is_some_and(|e| e.seeks_shade);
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
        } else if seeks_shade && shaded {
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

    pub fn snapshot(&self, log: &LogSink, mode: &str, world: &ArbiterWorld, idle: Option<Wait>) {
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

#[cfg(test)]
mod reliability_tests {
    use super::*;
    use crate::telemetry::{Interval, Wait};
    use serde_json::json;

#[test]
fn lease_hold_and_safety_preemption_resume_before_a_terminal_timeout() {
    use crate::arbiter::tests::{goal_of, ship_at_rest, world_of};
    let (log, mut rx) = crate::telemetry::test_paused_writer(256);
    let world = world_of(ship_at_rest());
    let mut goals = [goal_of(r#"[{"do":"undock"}]"#)];
    let mut state = Operations::default();
    state.sync(&mut goals, Some(&log), false);
    let proposal = goals[0].tick(&world);
    state.tick(&goals[0], 0, &proposal, &world);
    state.block("mission", Wait::WriterLease, json!({"requires":"writer_lease"}));
    state.pause(&goals, Wait::SafetyIntervention);
    let crate::arbiter::GoalTick::Propose(orders) = proposal else { panic!("expected undock") };
    let action = state.begin(&orders[0], &log);
    action.finish(&Err(anyhow::anyhow!("timed out")));
    state.fail("mission", "timed out");
    let rows = rx.drain();
    for name in [
        "mission_blocked",
        "mission_unblocked",
        "mission_preempted_by_safety",
        "mission_paused",
        "mission_resumed",
        "step_blocked",
        "step_resumed",
        "step_timed_out",
        "mission_failed",
    ] {
        assert!(rows.iter().any(|r| r.1 == name), "{name}");
    }
    assert_eq!(rows.last().unwrap().2["payload"]["failure_code"], "timeout");
}

#[test]
fn a_ship_that_has_flown_to_shade_cools_there() {
    use crate::arbiter::tests::{goal_of, ship_at_rest, world_of};

    for (step, reason) in [
        (r#"[{"do":"flight","to":"shade"}]"#, json!("thermal_recovery")),
        (r#"[{"do":"flight","to":"point","point":[1000.0,0.0,0.0]}]"#, Value::Null),
    ] {
        let (log, mut rx) = crate::telemetry::test_paused_writer(256);
        let (mut ops, world) = (Operations::default(), world_of(ship_at_rest()));
        let mut goals = [goal_of(step)];
        goals[0].id = "m-1".into();
        ops.sync(&mut goals, Some(&log), false);
        let proposal = goals[0].tick(&world);
        ops.tick(&goals[0], 0, &proposal, &world);
        log.activity_poll(300_000_000, "get_temperature", &json!({"external": 40.0}));
        for at_ms in [300_000, 310_000] {
            ops.sample_beside(&log, "m-1", false, 50.0, at_ms);
        }
        let rows = rx.drain();
        let last = rows.iter().rfind(|row| row.1 == "activity_changed").unwrap();
        assert_eq!(last.2["payload"]["reason"], reason, "{step}: {last:?}");
    }
}

#[test]
fn activity_changed_emits_at_start_names_waits_and_dates_back_unexplained_stops() {
    use crate::arbiter::tests::{goal_of, ship_at_rest, world_of};

    let (log, mut rx) = crate::telemetry::test_paused_writer(256);
    let mut ops = Operations::default();
    let mut world = world_of(ship_at_rest());
    world.now_ms = 100_000;

    // 1. Right after start with no mission -> emits activity_changed class=no_mission immediately.
    ops.sample(&log, "Rest", &world, false, false, false, 50.0);
    let r1: Vec<_> = rx.drain()
        .into_iter()
        .filter(|r| r.1 == "activity_changed")
        .collect();
    assert_eq!(r1.len(), 1);
    assert_eq!(r1[0].2["payload"]["class"], "no_mission");
    assert!(r1[0].2["payload"].get("reason").is_none());
    assert!(r1[0].2["payload"].get("goal_id").is_none());
    assert!(r1[0].2["payload"]["since_ms"].is_u64());

    // 2. Running printer on hull counts as active even when speed is 0.
    world.industry.insert(
        "Emergency Printer".into(),
        crate::arbiter::IndustrySlot {
            module_id: json!(501),
            type_name: "Emergency Printer".into(),
            state: crate::arbiter::IndustryJobState::Running,
            recipe_id: Some(69),
            is_refiner: false,
            online: true,
            started_by_you: true,
            job_product: None,
        },
    );
    ops.sample(&log, "Rest", &world, false, false, false, 50.0);
    let r2: Vec<_> = rx.drain()
        .into_iter()
        .filter(|r| r.1 == "activity_changed")
        .collect();
    assert_eq!(r2.len(), 1);
    assert_eq!(r2[0].2["payload"]["class"], "active");
    assert_eq!(r2[0].2["payload"]["active_slots"][0]["slot"], "printer");
    world.industry.clear();
    log.activity_poll(150_000_000, "list_industry", &json!({"modules": []}));

    // 3. On a mission with CommandResponse / GameEvent intervals: NOT counted as planned waits!
    let mut goals = [goal_of(r#"[{"do":"flight", "to":"point","point":[1000.0,0.0,0.0]}]"#)];
    goals[0].id = "m-1".into();
    ops.sync(&mut goals, Some(&log), false);
    let _cmd_iv = Interval::new(&log, Wait::CommandResponse, json!({"command": "get_ship_state"}));
    let _ev_iv = Interval::new(&log, Wait::GameEvent, json!({"events": ["collision"]}));
    assert!(
        !log.flight_watch().planned_wait_active,
        "CommandResponse and GameEvent must not set planned_wait_active"
    );

    // 4. Shield cooldown via P1:shield (or planned_wait_for("shield_cooldown")) -> waiting with reason=shield_cooldown.
    log.activity_poll(
        200_000_000,
        "list_abilities",
        &json!({"modules": [{"module_id": 91, "name": "Displacement Shield", "active": false, "cooldown": true}]}),
    );
    ops.sample_beside(&log, "P1:shield", false, 50.0, 200_000);
    let r3: Vec<_> = rx.drain()
        .into_iter()
        .filter(|r| r.1 == "activity_changed")
        .collect();
    assert_eq!(r3.last().unwrap().2["payload"]["class"], "waiting");
    assert_eq!(r3.last().unwrap().2["payload"]["reason"], "shield_cooldown");
    assert_eq!(r3.last().unwrap().2["payload"]["goal_id"], "P1:shield");

    // Clear shield cooldown, trigger cast charging -> waiting with reason=cast_charging.
    log.activity_poll(
        201_000_000,
        "list_abilities",
        &json!({"modules": [{"module_id": 91, "name": "Displacement Shield", "active": false, "cooldown": false}]}),
    );
    log.activity_poll(201_000_000, "get_cast_status", &json!({"charging": true}));
    ops.sample_beside(&log, "m-1", false, 50.0, 201_000);
    let r4: Vec<_> = rx.drain()
        .into_iter()
        .filter(|r| r.1 == "activity_changed")
        .collect();
    assert_eq!(r4.last().unwrap().2["payload"]["class"], "waiting");
    assert_eq!(r4.last().unwrap().2["payload"]["reason"], "cast_charging");
    assert_eq!(r4.last().unwrap().2["payload"]["goal_id"], "m-1");

    // Module work RPC -> waiting with reason=module_work.
    log.activity_poll(240_000_000, "install_exterior_module", &json!({"ok": true}));
    ops.sample_beside(&log, "m-1", false, 50.0, 240_000);
    let r5: Vec<_> = rx.drain()
        .into_iter()
        .filter(|r| r.1 == "activity_changed")
        .collect();
    assert_eq!(r5.last().unwrap().2["payload"]["class"], "waiting");
    assert_eq!(r5.last().unwrap().2["payload"]["reason"], "module_work");

    // 5. After module_work window expires, parked on a non-shield step (even if shield is on post-drop
    //    cooldown) -> stays quiet during 5 s grace (260_000 -> 264_000), then emits class=unexplained
    //    at 266_000 with since_ms dated back to 260_000 and no reason field.
    log.activity_poll(
        259_000_000,
        "list_abilities",
        &json!({"modules": [{"module_id": 91, "name": "Displacement Shield", "active": false, "cooldown": true}]}),
    );
    ops.sample_beside(&log, "m-1", false, 50.0, 260_000);
    ops.sample_beside(&log, "m-1", false, 50.0, 264_000);
    let during_grace: Vec<_> = rx.drain()
        .into_iter()
        .filter(|r| r.1 == "activity_changed")
        .collect();
    assert!(
        during_grace.is_empty(),
        "must not flicker unexplained before grace: got {} records",
        during_grace.len()
    );

    ops.sample_beside(&log, "m-1", false, 50.0, 266_000);
    let r6_all = rx.drain();
    let r6: Vec<_> = r6_all
        .iter()
        .filter(|r| r.1 == "activity_changed")
        .collect();
    assert_eq!(r6.len(), 1);
    assert_eq!(r6[0].2["payload"]["class"], "unexplained");
    assert_eq!(r6[0].2["payload"]["since_ms"], 260_000);
    assert_eq!(r6[0].2["payload"]["goal_id"], "m-1");
    assert!(r6[0].2["payload"].get("reason").is_none());
    let stops: Vec<_> = r6_all
        .iter()
        .filter(|r| r.0 == "decision" && r.1 == "unexplained_stop")
        .collect();
    assert_eq!(stops.len(), 1, "entering unexplained must emit one unexplained_stop diagnostic");
    assert_eq!(stops[0].2["payload"]["goal_id"], "m-1");
    assert_eq!(stops[0].2["payload"]["since_ms"], 260_000);

    // 6. planned_wait_with records paired wait_entered and wait_exited with reason, until, and
    //    expected_duration_ms, and classifies the ship as waiting while held.
    {
        let _guard = log.planned_wait_with("cooldown", "shield_ready", Some(66_000));
        ops.sample_beside(&log, "m-1", false, 50.0, 270_000);
    }
    let r7 = rx.drain();
    let entered = r7
        .iter()
        .find(|r| r.0 == "operation" && r.1 == "wait_entered")
        .expect("planned_wait_with must emit operation/wait_entered");
    assert_eq!(entered.2["payload"]["reason"], "cooldown");
    assert_eq!(entered.2["payload"]["until"], "shield_ready");
    assert_eq!(entered.2["payload"]["expected_duration_ms"], 66_000);
    let exited = r7
        .iter()
        .find(|r| r.0 == "operation" && r.1 == "wait_exited")
        .expect("dropping PlannedWaitGuard must emit operation/wait_exited");
    assert_eq!(exited.2["payload"]["wait_id"], entered.2["payload"]["wait_id"]);
    assert_eq!(exited.2["payload"]["reason"], "cooldown");
}

}

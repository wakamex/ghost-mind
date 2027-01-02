//! The ship's printers and refineries while a step has the ship.
//!
//! Missions that only craft share the stack with one that flies. A step can keep the daemon's loop for minutes, and a
//! job that is done meanwhile would wait that long to be collected, and the next one to be started. [`MachineWork`]
//! does both beside the step, and has [Debris refined](crate::refine) while the step only waits.

use crate::arbiter::{
    ActiveGoal, ArbiterState, ArbiterWorld, CollectMode, GoalFailure, GoalKind, GoalTick,
    IndustryJobState, IndustrySlot, Outcome, ShipCommand, StackWatch, arbitrate, book_craft,
    book_jobs_gone, clear_goal_in_flight, current_step, ends_behind_shield, log_order, mark_goal_in_flight,
    parse_industry_slots, retire, skip_oversized_finish_orders, log_other_character_finish_orders,
};
use crate::daemon::{DaemonStatus, EventSignals, now_ms};
use crate::exec::dock::{free_room_m3, room_needed_m3};
use crate::exec::pace::Refusals;
use crate::fuel::compute_fuel_headroom;
use crate::fuel_print::{FUEL_PRINT, RecipeCache, ensure_mission_recipes, fuel_printer_module_id, fuel_printing};
use crate::refine::{REFINING, REFUSED_FOR, refining};
use crate::runner::RunOptions;
use crate::safety::{SafetySnapshot, read_safety_snapshot};
use crate::under_way::{FailedOrders, Order, UnderWay, danger_meanwhile, usual_s};
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::future::{Future, pending, poll_fn};
use std::pin::pin;
use std::task::Poll;
use std::time::Duration;
use tokio::time::{Instant, sleep, sleep_until, timeout};

// Periodic FOLLOW_STACK watcher tick inside tokio::select! alongside event/machine branches.
#[allow(clippy::disallowed_methods)]
async fn follow_stack_tick() {
    sleep(FOLLOW_STACK).await;
}

/// The event that tells of a finished job.
const JOB_READY: &str = "industry_job_ready";
/// The event that tells of the end of a cast.
const LANDED: &str = "cast_arrived";
/// Time after which the machines are looked at without that event, and an order that was refused is tried again.
pub(crate) const LOOK_AGAIN: Duration = Duration::from_secs(30);
/// How often the stack file is looked at for a change.
const FOLLOW_STACK: Duration = Duration::from_secs(1);

/// The goals and the machines while a step has the ship.
pub(crate) struct MachineWork<'a> {
    pub operations: &'a mut crate::telemetry::Operations,
    pub state: &'a mut ArbiterState,
    pub failures: &'a mut HashMap<String, GoalFailure>,
    /// What the log has of the daemon's own orders that failed.
    pub failed_orders: &'a mut FailedOrders,
    pub slots: &'a mut HashMap<String, IndustrySlot>,
    pub stack: &'a mut StackWatch,
    pub status: &'a mut DaemonStatus,
    pub outcome: Option<&'a mut Outcome>,
    /// The goal that the step belongs to.
    pub flying: &'a str,
    /// True when `flying` is a script order, so owner stack eviction inside `beside` cancels it promptly.
    pub flying_is_script: bool,
    /// What the daemon saw before the step.
    pub world: &'a ArbiterWorld,
    /// Whether the daemon wants the Emergency Printer for fuel.
    pub wants_fuel: bool,
    /// Whether this loop is the daemon (not a one-shot `gmind run`), so background fuel stock runs.
    pub daemon: bool,
    /// Cached mission craft recipes so stock fuel printing preserves their inputs.
    pub recipes: &'a mut RecipeCache,
    /// What the game has refused to refine or print.
    pub refusals: &'a mut Refusals,
    pub options: &'a RunOptions,
    pub signals: &'a EventSignals,
    /// How many stacks were in the hold before the step.
    pub stacks: usize,
    /// Optional script IPC spool so `CancelOrder`, `Heartbeat`, `Poll`, and cached `See("ship")`
    /// requests are answered promptly while a foreground step runs.
    pub script_ipc: Option<&'a crate::script_ipc::ScriptIpcPaths>,
    /// Pre-built `see("ship")` snapshot from the last observe tick.
    pub see_ship: Option<Value>,
    /// Shared expected-state mismatch tracker (`decision/step_mismatch`) checked every second
    /// while a foreground step runs.
    pub step_mismatch: &'a mut crate::session::StepMismatchTracker,
    /// Latest cached `list_modules` snapshot for diagnosing thruster/beam mismatches.
    pub cached_modules: Option<&'a Value>,
    /// Latest cached `list_cargo` snapshot for Timer 1 harvest progress measurement.
    pub cached_cargo: Option<&'a Value>,
    /// Latest cached `list_industry` snapshot for Timer 1 craft wait measurement.
    pub cached_industry: Option<&'a Value>,
    /// Shared Timer 1 coordinator check-in runtime so check-ins and stuck detection run during
    /// delegated steps as well as main loop ticks.
    pub check_in: &'a mut crate::check_in::CheckInRuntime,
}

/// Refusal message returned to callers when the owner holds control of the ship.
pub(crate) fn owner_held_refusal_message(reason: Option<&str>) -> String {
    let why = reason.unwrap_or("owner holds the ship");
    format!(
        "owner holds the ship ({why}); click Hand Back to Fleet in ghub, or run gmind daemon hand-back"
    )
}

/// Validates and enqueues a `ScriptRequest::Fly` order (whose `requires` are already satisfied or
/// empty) into `state`, returning `(ScriptResponse, state_changed)`. Shared between the main
/// arbiter tick (`Session::service_script_ipc`) and the beside loop (`service_beside_script_ipc`)
/// so incoming script orders are answered immediately even while a foreground step or `P1:shield`
/// runs.
#[allow(clippy::too_many_arguments)]
pub(crate) fn accept_script_fly_state(
    state: &mut ArbiterState,
    options: &RunOptions,
    sys_id: u64,
    current_ms: u64,
    advisory: Option<String>,
    script_id: String,
    claim_seq: Option<u64>,
    order_id: String,
    steps: Vec<crate::step::MissionStep>,
    requires: crate::mission::Requirements,
    when_attacked: Option<crate::duel::WhenAttacked>,
    max_death_chance: Option<f64>,
    raider_outlook_s: Option<f64>,
    loot_kills: Option<gmind_spec::kills::LootKills>,
    max_gear_loss_chance: Option<f64>,
    avoid_zones: Vec<crate::overlay::AvoidZone>,
    override_escape: bool,
    shield_on_failure: bool,
    fuel_reserve_kg: Option<f64>,
    return_casts: Option<u32>,
    max_shell_injuries: Option<f64>,
    on_stranger: Option<crate::policy_fn::PolicyFn>,
    on_escape: Option<crate::policy_fn::PolicyFn>,
    check_in_every_s: Option<f64>,
    stuck_after_check_ins: Option<u32>,
    switch_wait_s: Option<f64>,
    max_online_leaps: Option<usize>,
    allow_rights: Vec<crate::step::Right>,
    mode: crate::script_ipc::ClaimMode,
) -> (crate::script_ipc::ScriptResponse, bool) {
    use crate::script_ipc::{
        CLAIM_LAPSE_MS, ClaimMode, OrderOutcome, ScriptClaim, ScriptResponse,
        record_outcome_tracked, remember_evicted,
    };
    use crate::step::{FlightTo, Step};
    use ghost_world::shapes::Vec3;

    if let Some(outcome) = state.order_outcomes.get(&order_id).cloned() {
        let seq = state
            .script_claim
            .as_ref()
            .filter(|c| c.script_id == script_id)
            .map(|c| c.claim_seq)
            .or(claim_seq);
        return (ScriptResponse::Outcome { outcome, claim_seq: seq }, false);
    }
    if state.pruned_order_ids.contains(&order_id) {
        let seq = state
            .script_claim
            .as_ref()
            .filter(|c| c.script_id == script_id)
            .map(|c| c.claim_seq)
            .or(claim_seq);
        let outcome = OrderOutcome::refused(
            &order_id,
            "order_pruned",
            "order was previously recorded and its outcome was pruned past retention cap",
            -1,
        );
        return (ScriptResponse::Outcome { outcome, claim_seq: seq }, false);
    }
    if state
        .goals
        .iter()
        .any(|g| g.order_id.as_deref() == Some(order_id.as_str()))
    {
        let seq = state
            .script_claim
            .as_ref()
            .filter(|c| c.script_id == script_id)
            .map(|c| c.claim_seq)
            .or(claim_seq);
        return (
            ScriptResponse::Accepted {
                order_id,
                claim_seq: seq,
                advisory: None,
            },
            false,
        );
    }
    if state.evicted_scripts.contains(&script_id) {
        return (
            ScriptResponse::Evicted {
                reason: "script claim was evicted".to_owned(),
            },
            false,
        );
    }

    if let Some(kg) = fuel_reserve_kg
        && (!kg.is_finite() || kg < 0.0)
    {
        let outcome = OrderOutcome::refused(
            &order_id,
            "invalid_step",
            format!("invalid fuel_reserve_kg: expected finite >= 0.0, got {kg}"),
            0,
        );
        record_outcome_tracked(&mut state.order_outcomes, &mut state.pruned_order_ids, outcome.clone());
        return (ScriptResponse::Outcome { outcome, claim_seq }, true);
    }
    if let Some(inj) = max_shell_injuries
        && (!inj.is_finite() || inj < 0.0)
    {
        let outcome = OrderOutcome::refused(
            &order_id,
            "invalid_step",
            format!("invalid max_shell_injuries: expected finite >= 0.0, got {inj}"),
            0,
        );
        record_outcome_tracked(&mut state.order_outcomes, &mut state.pruned_order_ids, outcome.clone());
        return (ScriptResponse::Outcome { outcome, claim_seq }, true);
    }
    if let Err(err) =
        crate::script_ipc::validate_check_in_settings(check_in_every_s, stuck_after_check_ins)
            .and_then(|()| crate::script_ipc::validate_switch_wait_s(switch_wait_s))
            .and_then(|()| crate::script_ipc::validate_max_online_leaps(max_online_leaps))
            .and_then(|()| crate::script_ipc::validate_raider_outlook_s(raider_outlook_s))
            .and_then(|()| crate::script_ipc::validate_max_gear_loss_chance(max_gear_loss_chance))
    {
        let outcome = OrderOutcome::refused(&order_id, "invalid_step", format!("{err:#}"), 0);
        record_outcome_tracked(&mut state.order_outcomes, &mut state.pruned_order_ids, outcome.clone());
        return (ScriptResponse::Outcome { outcome, claim_seq }, true);
    }
    for (label, policy) in [("on_stranger", &on_stranger), ("on_escape", &on_escape)] {
        if let Some(p) = policy
            && let Err(err) = crate::policy_eval::CompiledPolicyFn::compile(p)
        {
            let outcome = OrderOutcome::refused(
                &order_id,
                "invalid_step",
                format!("invalid {label} function: {err}"),
                -1,
            );
            record_outcome_tracked(&mut state.order_outcomes, &mut state.pruned_order_ids, outcome.clone());
            return (ScriptResponse::Outcome { outcome, claim_seq }, true);
        }
    }

    let lint = crate::lint::lint_steps(steps.clone(), crate::lint::LintOptions::default());
    if let Err(err) = lint.refuse_errors() {
        let outcome = OrderOutcome::refused(&order_id, "invalid_step", format!("{err:#}"), 0);
        record_outcome_tracked(&mut state.order_outcomes, &mut state.pruned_order_ids, outcome.clone());
        return (ScriptResponse::Outcome { outcome, claim_seq }, true);
    }
    let needed_rights = crate::mission::needed_rights_for(
        &steps,
        when_attacked,
        max_death_chance,
        &options.overlay,
    );
    if needed_rights.contains(&crate::step::Right::AttackPlayer)
        && !allow_rights.contains(&crate::step::Right::AttackPlayer)
    {
        let outcome = OrderOutcome::refused(
            &order_id,
            "missing_right",
            "attacking a player requires --allow attack-player (or an owner grant)",
            0,
        );
        record_outcome_tracked(&mut state.order_outcomes, &mut state.pruned_order_ids, outcome.clone());
        return (ScriptResponse::Outcome { outcome, claim_seq }, true);
    }
    for (idx, ms) in steps.iter().enumerate() {
        let points: Vec<Vec3> = match &ms.step {
            Step::Flight(FlightTo::Point { point: p, .. })
            | Step::Cast { point: Some(p), .. } => vec![*p],
            Step::WreckRound { lookouts: Some(l), .. } => l.iter().map(|lo| lo.point).collect(),
            _ => Vec::new(),
        };
        for pt in points {
            if let Err(err) = options.check_destination(sys_id, pt) {
                let outcome = OrderOutcome::refused(
                    &order_id,
                    "avoid_zone",
                    format!("{err:#}"),
                    idx as i64,
                );
                record_outcome_tracked(&mut state.order_outcomes, &mut state.pruned_order_ids, outcome.clone());
                return (ScriptResponse::Outcome { outcome, claim_seq }, true);
            }
        }
    }

    let is_repeating_wreck_round = steps.len() == 1
        && matches!(steps[0].step, Step::WreckRound { repeat: Some(true), .. });
    let background = steps.iter().all(|ms| ms.step.is_background())
        && when_attacked.is_none()
        && max_death_chance.is_none()
        && raider_outlook_s.is_none()
        && max_gear_loss_chance.is_none()
        && !override_escape
        && on_stranger.is_none()
        && on_escape.is_none();

    let mut granted_seq = claim_seq;
    if !background && state.owner_held {
        let outcome = OrderOutcome::refused(
            &order_id,
            "owner_stopped",
            owner_held_refusal_message(state.owner_held_reason.as_deref()),
            -1,
        );
        record_outcome_tracked(&mut state.order_outcomes, &mut state.pruned_order_ids, outcome.clone());
        return (ScriptResponse::Outcome { outcome, claim_seq: None }, true);
    }
    if !background && !is_repeating_wreck_round {
        let existing_holder: Option<(String, bool)> = state
            .script_claim
            .as_ref()
            .filter(|c| !c.is_lapsed(current_ms, CLAIM_LAPSE_MS))
            .map(|c| (c.script_id.clone(), true))
            .or_else(|| {
                state
                    .goals
                    .iter()
                    .find(|g| {
                        !g.background
                            && g.script_id.as_deref() != Some(script_id.as_str())
                            && g.rests_until(Some(sys_id)).is_none()
                    })
                    .map(|g| (g.id.clone(), false))
            });

        if let Some((holder, is_script)) = existing_holder {
            if is_script && holder == script_id {
                if let Some(claim) = &mut state.script_claim {
                    claim.last_seen_ms = current_ms;
                    claim.has_active_order = true;
                    granted_seq = Some(claim.claim_seq);
                }
            } else {
                match mode {
                    ClaimMode::Normal => {
                        let outcome = OrderOutcome::refused(
                            &order_id,
                            "ship_claimed",
                            format!("another script or flight ({holder}) holds the ship"),
                            -1,
                        );
                        record_outcome_tracked(&mut state.order_outcomes, &mut state.pruned_order_ids, outcome.clone());
                        return (ScriptResponse::Outcome { outcome, claim_seq: None }, true);
                    }
                    ClaimMode::Next => {
                        return (ScriptResponse::Queued { holder }, false);
                    }
                    ClaimMode::Replace => {
                        if is_script {
                            state.evict_script_claim(
                                "claim_lost",
                                "replaced by another script (--replace)",
                            );
                        } else {
                            state.goals.retain(|g| g.background || g.id != holder);
                            state.claim_epoch = state.claim_epoch.saturating_add(1);
                        }
                        let seq = state.claim_epoch.max(1);
                        state.claim_epoch = seq;
                        state.script_claim = Some(ScriptClaim {
                            script_id: script_id.clone(),
                            claim_seq: seq,
                            last_seen_ms: current_ms,
                            has_active_order: true,
                        });
                        granted_seq = Some(seq);
                    }
                }
            }
        } else {
            if let Some(prev_seq) = claim_seq
                && prev_seq != state.claim_epoch
            {
                remember_evicted(&mut state.evicted_scripts, script_id);
                return (
                    ScriptResponse::Evicted {
                        reason: "another holder flew the ship while claim was lapsed".to_owned(),
                    },
                    true,
                );
            }
            if let Some(lapsed) = state.script_claim.take()
                && lapsed.script_id != script_id
            {
                remember_evicted(&mut state.evicted_scripts, lapsed.script_id);
            }
            let seq = if claim_seq == Some(state.claim_epoch) && state.claim_epoch > 0 {
                state.claim_epoch
            } else {
                state.claim_epoch = state.claim_epoch.saturating_add(1);
                state.claim_epoch
            };
            state.script_claim = Some(ScriptClaim {
                script_id: script_id.clone(),
                claim_seq: seq,
                last_seen_ms: current_ms,
                has_active_order: true,
            });
            granted_seq = Some(seq);
        }
    }

    let sha = format!("order-{order_id}");
    let priority = if is_repeating_wreck_round { 5 } else { 2 };
    let Some(mut goal) = crate::arbiter::mission_to_active_goal(&order_id, priority, &sha, &steps)
    else {
        let outcome = OrderOutcome::refused(&order_id, "invalid_step", "empty step list", 0);
        record_outcome_tracked(&mut state.order_outcomes, &mut state.pruned_order_ids, outcome.clone());
        return (ScriptResponse::Outcome { outcome, claim_seq: granted_seq }, true);
    };
    if let Some(why) =
        crate::session::goal_missing_go_home_destination(&goal.goal, &options.overlay.fuel)
    {
        let outcome = OrderOutcome::refused(&order_id, "missing_requirement", why, 0);
        record_outcome_tracked(&mut state.order_outcomes, &mut state.pruned_order_ids, outcome.clone());
        if !background {
            state.refresh_script_claim_after_order(&script_id);
        }
        return (ScriptResponse::Outcome { outcome, claim_seq: granted_seq }, true);
    }
    goal.order_id = Some(order_id.clone());
    goal.script_id = (!is_repeating_wreck_round).then(|| script_id.clone());
    goal.background = background;
    goal.requires = requires;
    goal.when_attacked = when_attacked;
    goal.max_death_chance = max_death_chance;
    goal.raider_outlook_s = raider_outlook_s;
    goal.loot_kills = loot_kills;
    goal.max_gear_loss_chance = max_gear_loss_chance;
    goal.avoid_zones = avoid_zones;
    goal.override_escape = override_escape;
    goal.shield_on_failure = shield_on_failure;
    goal.fuel_reserve_kg = fuel_reserve_kg;
    goal.return_casts = return_casts;
    goal.max_shell_injuries = max_shell_injuries;
    goal.on_stranger = on_stranger;
    goal.on_escape = on_escape;
    goal.check_in_every_s = check_in_every_s;
    goal.stuck_after_check_ins = stuck_after_check_ins;
    goal.switch_wait_s = switch_wait_s;
    goal.max_online_leaps = max_online_leaps;
    goal.allow_attack_player = allow_rights.contains(&crate::step::Right::AttackPlayer);
    if options.log.is_some() {
        goal.execution_id = Some(crate::telemetry::unique_id());
    }
    // An accepted new order supersedes any prior deferred failure of this script.
    state.pending_script_failures.remove(&script_id);
    state.goals.push(goal);
    state.goals.sort_by_key(|g| g.priority);

    if is_repeating_wreck_round {
        let outcome = OrderOutcome::done(
            &order_id,
            advisory
                .as_deref()
                .unwrap_or("repeating wreck_round queued on stack"),
            0,
            None,
        );
        record_outcome_tracked(&mut state.order_outcomes, &mut state.pruned_order_ids, outcome.clone());
        return (ScriptResponse::Outcome { outcome, claim_seq: None }, true);
    }

    (
        ScriptResponse::Accepted {
            order_id,
            claim_seq: granted_seq,
            advisory,
        },
        true,
    )
}

/// Answers non-blocking script IPC requests (`CancelOrder`, `Heartbeat`, `Poll`, `Release`, `Fly`
/// with empty `requires`, and cached `See("ship")`) without waiting for a foreground step or
/// safety escape to finish. Returns true if `state` changed and was saved.
pub(crate) fn service_beside_script_ipc(
    ipc: &crate::script_ipc::ScriptIpcPaths,
    state: &mut ArbiterState,
    failures: &mut HashMap<String, GoalFailure>,
    see_ship: Option<&Value>,
    under_way: Option<&mut Option<UnderWay>>,
    options: Option<&RunOptions>,
    mut check_in: Option<&mut crate::check_in::CheckInRuntime>,
) -> bool {
    use crate::script_ipc::{OrderOutcome, ScriptRequest, ScriptResponse};
    let envelopes = ipc.drain_beside_requests();
    if envelopes.is_empty() {
        return false;
    }
    let current_ms = now_ms();
    let default_opts = RunOptions::default();
    let eff_opts = options.unwrap_or(&default_opts);
    let sys_id = see_ship
        .and_then(|v| v["solar_system_id"].as_u64())
        .unwrap_or(0);
    let mut dirty = false;
    let mut under_way = under_way;
    for env in envelopes {
        let resp = match env.request {
            ScriptRequest::See { .. } => match see_ship {
                Some(data) => ScriptResponse::Seen { data: data.clone() },
                None => ScriptResponse::Error {
                    reason: "execution_error".to_owned(),
                    text: "ship snapshot not yet available".to_owned(),
                },
            },
            ScriptRequest::Heartbeat { script_id, claim_seq, sleep } => {
                if let Some(claim) = state.script_claim.as_mut()
                    && claim.script_id == script_id
                    && claim_seq.is_none_or(|s| s == claim.claim_seq)
                {
                    claim.last_seen_ms = current_ms;
                    dirty = true;
                    if let Some(ci) = check_in.as_deref_mut() {
                        ci.record_script_sleep(&script_id, sleep, eff_opts.log.as_ref());
                    }
                    ScriptResponse::HeartbeatOk { claim_seq: Some(claim.claim_seq) }
                } else if state.evicted_scripts.contains(&script_id) {
                    ScriptResponse::Evicted {
                        reason: "script claim was evicted".to_owned(),
                    }
                } else {
                    ScriptResponse::HeartbeatOk { claim_seq: None }
                }
            }
            ScriptRequest::Progress { script_id, claim_seq, counts } => {
                use crate::script_ipc::{CLAIM_LAPSE_MS, remember_evicted};
                if state.evicted_scripts.contains(&script_id) {
                    ScriptResponse::Evicted {
                        reason: "script claim was taken over".to_owned(),
                    }
                } else {
                    let mut resp_seq = claim_seq;
                    if let Some(claim) = state.script_claim.as_mut() {
                        if claim.script_id == script_id {
                            claim.last_seen_ms = current_ms;
                            resp_seq = Some(claim.claim_seq);
                            dirty = true;
                        } else if !claim.is_lapsed(current_ms, CLAIM_LAPSE_MS)
                            && claim_seq.is_some()
                        {
                            remember_evicted(&mut state.evicted_scripts, script_id);
                            dirty = true;
                            let _ = ipc.write_response(
                                &env.req_id,
                                &ScriptResponse::Evicted {
                                    reason: "another script holds the ship".to_owned(),
                                },
                            );
                            continue;
                        }
                    }
                    if let Some(ci) = check_in.as_deref_mut() {
                        ci.record_script_progress(&script_id, &counts);
                    }
                    if let Some(log) = &eff_opts.log {
                        log.write(
                            "operation",
                            "progress_changed",
                            json!({
                                "scope": "script",
                                "script_id": script_id,
                                "counts": counts,
                            }),
                        );
                    }
                    ScriptResponse::ProgressOk { claim_seq: resp_seq }
                }
            }
            ScriptRequest::Stuck { reason, .. } => ScriptResponse::Error {
                reason: "busy".to_owned(),
                text: format!("stuck({reason}) deferred to main daemon tick"),
            },
            ScriptRequest::Release { script_id, claim_seq } => {
                if let Some(ci) = check_in.as_deref_mut() {
                    ci.clear_script(&script_id, eff_opts.log.as_ref());
                }
                if let Some(pf) = state.pending_script_failures.remove(&script_id) {
                    eff_opts.log_decision("goal_failed", pf.payload);
                    dirty = true;
                }
                if let Some(claim) = &state.script_claim
                    && claim.script_id == script_id
                    && claim_seq.is_none_or(|seq| seq == claim.claim_seq)
                {
                    state.script_claim = None;
                    dirty = true;
                }
                ScriptResponse::Released
            }
            ScriptRequest::Fly {
                script_id,
                claim_seq,
                order_id,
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
                allow_rights,
                mode,
            } => {
                if let Some(ci) = check_in.as_deref_mut() {
                    ci.clear_script_sleep(&script_id, eff_opts.log.as_ref());
                }
                let (resp, changed) = accept_script_fly_state(
                    state,
                    eff_opts,
                    sys_id,
                    current_ms,
                    None,
                    script_id,
                    claim_seq,
                    order_id,
                    steps,
                    *requires,
                    when_attacked,
                    max_death_chance,
                    raider_outlook_s,
                    loot_kills.map(|set| *set),
                    max_gear_loss_chance,
                    avoid_zones,
                    override_escape,
                    shield_on_failure,
                    fuel_reserve_kg,
                    return_casts,
                    max_shell_injuries,
                    on_stranger.map(|b| *b),
                    on_escape.map(|b| *b),
                    check_in_every_s,
                    stuck_after_check_ins,
                    switch_wait_s,
                    max_online_leaps,
                    allow_rights,
                    mode,
                );
                dirty |= changed;
                resp
            }
            ScriptRequest::Poll { script_id, claim_seq, order_id } => {
                if let Some(claim) = state.script_claim.as_mut()
                    && claim.script_id == script_id
                    && claim_seq.is_none_or(|s| s == claim.claim_seq)
                {
                    claim.last_seen_ms = current_ms;
                    dirty = true;
                }
                let seq = state
                    .script_claim
                    .as_ref()
                    .filter(|c| c.script_id == script_id)
                    .map(|c| c.claim_seq);
                if let Some(outcome) = state.order_outcomes.get(&order_id).cloned() {
                    ScriptResponse::Outcome { outcome, claim_seq: seq }
                } else if let Some(goal) = state
                    .goals
                    .iter()
                    .find(|g| g.order_id.as_deref() == Some(order_id.as_str()))
                {
                    ScriptResponse::Pending {
                        order_id,
                        step: goal.steps_done(),
                        claim_seq: seq,
                        reason: goal.cancelling.then(|| "cast_goes_on".to_owned()),
                    }
                } else if state.pruned_order_ids.contains(&order_id) {
                    ScriptResponse::Outcome {
                        outcome: OrderOutcome::refused(
                            order_id,
                            "order_pruned",
                            "order was previously recorded and its outcome was pruned past retention cap",
                            -1,
                        ),
                        claim_seq: None,
                    }
                } else if state.evicted_scripts.contains(&script_id) {
                    ScriptResponse::Evicted {
                        reason: "script claim was evicted".to_owned(),
                    }
                } else {
                    ScriptResponse::Outcome {
                        outcome: OrderOutcome::refused(
                            order_id,
                            "order_unknown",
                            "daemon has never seen this order_id",
                            -1,
                        ),
                        claim_seq: None,
                    }
                }
            }
            ScriptRequest::CancelOrder { script_id, claim_seq, order_id } => {
                let cast_live = state
                    .goals
                    .iter()
                    .find(|g| {
                        g.order_id.as_deref() == Some(order_id.as_str())
                            && g.script_id.as_deref() == Some(script_id.as_str())
                            && !g.background
                    })
                    .is_some_and(|g| state.own_cast_active || g.current_step_may_cast());
                let seq = state
                    .script_claim
                    .as_ref()
                    .filter(|c| c.script_id == script_id)
                    .map(|c| c.claim_seq)
                    .or(claim_seq);
                if cast_live
                    && let Some((step, _)) =
                        state.mark_script_order_cancelling(&script_id, &order_id)
                {
                    dirty = true;
                    state.own_cast_active = true;
                    if let Some(uw) = under_way.as_mut()
                        && uw.as_ref().is_some_and(|u| u.order.win.goal_id == order_id)
                    {
                        **uw = None;
                    }
                    ScriptResponse::Pending {
                        order_id,
                        step,
                        claim_seq: seq,
                        reason: Some("cast_goes_on".to_owned()),
                    }
                } else {
                    let (cancel_outcome, _was_fg, changed) =
                        state.cancel_script_order(&script_id, &order_id);
                    if changed {
                        dirty = true;
                        failures.retain(|id, _| state.goals.iter().any(|g| g.id == *id));
                        if let Some(uw) = under_way.as_mut()
                            && uw.as_ref().is_some_and(|u| {
                                u.order.options.is_script_order
                                    && !state.goals.iter().any(|g| g.id == u.order.win.goal_id)
                            })
                        {
                            **uw = None;
                        }
                    }
                    ScriptResponse::Outcome {
                        outcome: cancel_outcome,
                        claim_seq: seq,
                    }
                }
            }
            ScriptRequest::SwitchOrder {
                script_id,
                claim_seq,
                order_id,
                to_job,
                reason,
            } => {
                let switch_ms = check_in
                    .as_deref()
                    .map(|c| c.clock_ms())
                    .unwrap_or(current_ms);
                let (resp, changed) = state.request_switch_order(
                    &script_id,
                    claim_seq,
                    &order_id,
                    to_job,
                    reason,
                    switch_ms,
                );
                if changed {
                    dirty = true;
                }
                resp
            }
            ScriptRequest::SafePoint { script_id, claim_seq, order_id } => {
                use crate::script_ipc::{CLAIM_LAPSE_MS, remember_evicted};
                if state.evicted_scripts.contains(&script_id) {
                    ScriptResponse::Evicted {
                        reason: "script claim was taken over".to_owned(),
                    }
                } else {
                    let mut resp_seq = claim_seq;
                    if let Some(claim) = state.script_claim.as_mut() {
                        if claim.script_id == script_id {
                            claim.last_seen_ms = current_ms;
                            resp_seq = Some(claim.claim_seq);
                            dirty = true;
                        } else if !claim.is_lapsed(current_ms, CLAIM_LAPSE_MS)
                            && claim_seq.is_some()
                        {
                            remember_evicted(&mut state.evicted_scripts, script_id);
                            dirty = true;
                            let _ = ipc.write_response(
                                &env.req_id,
                                &ScriptResponse::Evicted {
                                    reason: "another script holds the ship".to_owned(),
                                },
                            );
                            continue;
                        }
                    }
                    let mark =
                        state.mark_script_safe_point(&script_id, order_id.as_deref());
                    if mark.changed {
                        dirty = true;
                    }
                    ScriptResponse::SafePointOk {
                        switch_requested: mark.switch_requested,
                        to_job: mark.to_job,
                        reason: mark.reason,
                        claim_seq: resp_seq,
                    }
                }
            }
            ScriptRequest::EvictPrefix { prefix, reason, text } => {
                if let Some(ci) = check_in.as_deref_mut() {
                    ci.clear_script_prefix(&prefix, eff_opts.log.as_ref());
                }
                let evicted_pending: Vec<String> = state
                    .pending_script_failures
                    .keys()
                    .filter(|sid| sid.starts_with(&prefix))
                    .cloned()
                    .collect();
                for sid in evicted_pending {
                    if let Some(pf) = state.pending_script_failures.remove(&sid) {
                        eff_opts.log_decision("goal_failed", pf.payload);
                        dirty = true;
                    }
                }
                if state
                    .script_claim
                    .as_ref()
                    .is_some_and(|c| c.script_id.starts_with(&prefix))
                {
                    let _ = state.evict_script_claim(&reason, &text);
                    dirty = true;
                }
                let mut evicted_goals = Vec::new();
                state.goals.retain(|g| {
                    let matches = g
                        .script_id
                        .as_deref()
                        .is_some_and(|s| s.starts_with(&prefix))
                        || g.order_id
                            .as_deref()
                            .is_some_and(|o| o.starts_with(&prefix));
                    if matches {
                        evicted_goals.push(g.clone());
                        false
                    } else {
                        true
                    }
                });
                for g in evicted_goals {
                    dirty = true;
                    if !g.background {
                        state.own_cast_active = true;
                    }
                    if let Some(sid) = g.script_id.clone() {
                        crate::script_ipc::remember_evicted(&mut state.evicted_scripts, sid);
                    }
                    if let Some(oid) = g.order_id.as_deref() {
                        crate::script_ipc::record_outcome_tracked(
                            &mut state.order_outcomes,
                            &mut state.pruned_order_ids,
                            OrderOutcome::refused(oid, &reason, text.clone(), g.steps_done() as i64),
                        );
                    }
                }
                if let Some(uw) = under_way.as_mut()
                    && uw.as_ref().is_some_and(|u| {
                        u.order.options.is_script_order
                            && !state.goals.iter().any(|g| g.id == u.order.win.goal_id)
                    })
                {
                    **uw = None;
                }
                ScriptResponse::Released
            }
        };
        let _ = ipc.write_response(&env.req_id, &resp);
    }
    if dirty {
        let _ = state.save();
    }
    dirty
}

/// Answers all script IPC requests while the ship is in a confirmed death/respawn phase
/// (`dying`, `death_screen`, `choosing_location`):
/// - `See("ship")` returns the cached dead-ship snapshot (`ship_lost: true`, `respawn_phase`).
/// - `Poll` returns the recorded `ship_lost` outcome (or `order_unknown`).
/// - `Fly` is immediately refused with `ship_lost` instead of hanging until IPC timeout.
/// - `Heartbeat` evicts any sleeping script that still thinks it holds the dead ship's claim.
/// - `Release` / `CancelOrder` succeed immediately.
pub(crate) fn service_dead_ship_script_ipc(
    ipc: &crate::script_ipc::ScriptIpcPaths,
    state: &mut ArbiterState,
    failures: &mut HashMap<String, GoalFailure>,
    see_ship: Option<&Value>,
    phase: &str,
) -> bool {
    use crate::script_ipc::{OrderOutcome, ScriptRequest, ScriptResponse, record_outcome_tracked};
    let envelopes = ipc.drain_requests();
    if envelopes.is_empty() {
        return false;
    }
    let mut dirty = false;
    for env in envelopes {
        let resp = match env.request {
            ScriptRequest::See { what } if what == "ship" => match see_ship {
                Some(data) => ScriptResponse::Seen { data: data.clone() },
                None => ScriptResponse::Seen {
                    data: json!({
                        "in_space": false,
                        "docked": false,
                        "ship_lost": true,
                        "respawn_phase": phase,
                        "mode": "Respawn",
                        "escaping": false,
                    }),
                },
            },
            ScriptRequest::See { what } => ScriptResponse::Error {
                reason: "ship_lost".to_owned(),
                text: format!("ship_lost: cannot see({what}) while ship is lost (respawn phase: {phase})"),
            },
            ScriptRequest::Heartbeat { claim_seq, .. } => {
                if claim_seq.is_some() {
                    ScriptResponse::Evicted {
                        reason: format!("ship_lost: ship lost (respawn phase: {phase})"),
                    }
                } else {
                    ScriptResponse::HeartbeatOk { claim_seq: None }
                }
            }
            ScriptRequest::Progress { claim_seq, .. } => {
                if claim_seq.is_some() {
                    ScriptResponse::Evicted {
                        reason: format!("ship_lost: ship lost (respawn phase: {phase})"),
                    }
                } else {
                    ScriptResponse::ProgressOk { claim_seq: None }
                }
            }
            ScriptRequest::Stuck { script_id, reason, .. } => {
                if state
                    .script_claim
                    .as_ref()
                    .is_some_and(|c| c.script_id == script_id)
                {
                    state.script_claim = None;
                    dirty = true;
                }
                ScriptResponse::StuckAck {
                    reason,
                    safe_action: "ship_lost".to_owned(),
                }
            }
            ScriptRequest::Release { script_id, .. } => {
                if state
                    .script_claim
                    .as_ref()
                    .is_some_and(|c| c.script_id == script_id)
                {
                    state.script_claim = None;
                    dirty = true;
                }
                ScriptResponse::Released
            }
            ScriptRequest::Poll { order_id, .. } => {
                if let Some(outcome) = state.order_outcomes.get(&order_id).cloned() {
                    ScriptResponse::Outcome { outcome, claim_seq: None }
                } else if state.pruned_order_ids.contains(&order_id) {
                    ScriptResponse::Outcome {
                        outcome: OrderOutcome::refused(
                            order_id,
                            "order_pruned",
                            "order was previously recorded and its outcome was pruned past retention cap",
                            -1,
                        ),
                        claim_seq: None,
                    }
                } else {
                    ScriptResponse::Outcome {
                        outcome: OrderOutcome::refused(
                            order_id,
                            "ship_lost",
                            format!("ship lost (respawn phase: {phase})"),
                            -1,
                        ),
                        claim_seq: None,
                    }
                }
            }
            ScriptRequest::CancelOrder { script_id, order_id, .. } => {
                let (cancel_outcome, _was_fg, changed) =
                    state.cancel_script_order(&script_id, &order_id);
                if changed {
                    dirty = true;
                    failures.retain(|id, _| state.goals.iter().any(|g| g.id == *id));
                }
                ScriptResponse::Outcome {
                    outcome: cancel_outcome,
                    claim_seq: None,
                }
            }
            ScriptRequest::SwitchOrder {
                script_id,
                claim_seq,
                order_id,
                to_job,
                reason,
            } => {
                let (resp, changed) = state.request_switch_order(
                    &script_id,
                    claim_seq,
                    &order_id,
                    to_job,
                    reason,
                    now_ms(),
                );
                if changed {
                    dirty = true;
                }
                resp
            }
            ScriptRequest::SafePoint { .. } => ScriptResponse::SafePointOk {
                switch_requested: false,
                to_job: None,
                reason: None,
                claim_seq: None,
            },
            ScriptRequest::Fly { order_id, .. } => {
                if let Some(outcome) = state.order_outcomes.get(&order_id).cloned() {
                    ScriptResponse::Outcome { outcome, claim_seq: None }
                } else {
                    let outcome = OrderOutcome::refused(
                        &order_id,
                        "ship_lost",
                        format!("ship lost (respawn phase: {phase})"),
                        -1,
                    );
                    record_outcome_tracked(
                        &mut state.order_outcomes,
                        &mut state.pruned_order_ids,
                        outcome.clone(),
                    );
                    dirty = true;
                    ScriptResponse::Outcome { outcome, claim_seq: None }
                }
            }
            ScriptRequest::EvictPrefix { prefix, reason, text } => {
                let evicted_pending: Vec<String> = state
                    .pending_script_failures
                    .keys()
                    .filter(|sid| sid.starts_with(&prefix))
                    .cloned()
                    .collect();
                for sid in evicted_pending {
                    crate::script_ipc::remember_evicted(&mut state.evicted_scripts, sid);
                    dirty = true;
                }
                if state
                    .script_claim
                    .as_ref()
                    .is_some_and(|c| c.script_id.starts_with(&prefix))
                {
                    let _ = state.evict_script_claim(&reason, &text);
                    dirty = true;
                }
                let mut evicted_goals = Vec::new();
                state.goals.retain(|g| {
                    let matches = g
                        .script_id
                        .as_deref()
                        .is_some_and(|s| s.starts_with(&prefix))
                        || g.order_id
                            .as_deref()
                            .is_some_and(|o| o.starts_with(&prefix));
                    if matches {
                        evicted_goals.push(g.clone());
                        false
                    } else {
                        true
                    }
                });
                for g in evicted_goals {
                    dirty = true;
                    if let Some(sid) = g.script_id.clone() {
                        crate::script_ipc::remember_evicted(&mut state.evicted_scripts, sid);
                    }
                    if let Some(oid) = g.order_id.as_deref() {
                        record_outcome_tracked(
                            &mut state.order_outcomes,
                            &mut state.pruned_order_ids,
                            OrderOutcome::refused(oid, &reason, text.clone(), g.steps_done() as i64),
                        );
                    }
                }
                ScriptResponse::Released
            }
        };
        let _ = ipc.write_response(&env.req_id, &resp);
    }
    if dirty {
        let _ = state.save();
    }
    dirty
}

/// How a step ended, and what the machines did meanwhile.
pub(crate) struct Flown<T> {
    /// `None` when a script step was evicted by an owner stack takeover while running.
    pub step: Option<T>,
    /// The goals that got nothing done, because the game refused their order or a connection for it.
    pub refused: HashSet<String>,
    /// What the hooks are to be told of the goals that were finished. A hook would hold up the step.
    pub done: Vec<Value>,
    /// The order that the game has not answered yet.
    pub under_way: Option<UnderWay>,
}

impl MachineWork<'_> {
    /// Sees `step` through, and meanwhile gives the machines their orders, one at a time and each on a connection that is
    /// opened for it beside `other`, because the step needs its own and the game closes one that is idle for 30 s. The
    /// game's client holds an order to fly back until one to a machine is answered, which can take seconds, so none goes
    /// out while a Leap or an escape is under way, once something has attacked the ship until a cast has taken it away
    /// from there, or while the players around it could kill it before it got away after that. What the stack file gains
    /// or loses meanwhile counts at once, but for the step's own goal.
    pub async fn beside<T>(self, step: impl Future<Output = T>, other: Option<&impl GhostClient>) -> Flown<T> {
        let Self {
            operations, state, failures, failed_orders, slots, stack, status, mut outcome, flying, flying_is_script, world, wants_fuel, daemon, recipes, refusals,
            options, signals, stacks, script_ipc, see_ship, step_mismatch, cached_modules, cached_cargo, cached_industry, check_in,
        } = self;
        let mut step = pin!(step);
        // The step looks out for other ships itself, and a job goes on wherever the ship goes.
        let mut world = ArbiterWorld { ship_is_busy: true, craft_held_reason: None, ..world.clone() };
        let mut refused: HashMap<String, Instant> = HashMap::new();
        let (mut attacked, mut done, mut seen) = (false, Vec::new(), 0);
        // Only what happens from now on counts.
        let _ = timeout(Duration::ZERO, signals.feed.next(&mut seen, &[])).await;
        let (mut under_way, mut look_at) = (None::<UnderWay>, Instant::now());
        let throws_out = state.goals.iter().any(|goal| goal.id == flying && goal.throws_out());
        let keeps_fuel = daemon
            && options.overlay.fuel.effective_auto_print()
            && options.overlay.fuel.effective_keep_ready_kg().is_some();
        let (mut refines, mut stocks_fuel, mut last_free_m3) = (false, false, None);
        let ended = loop {
            let may_refine = refusals.waits_for_room(REFINING) || refusals.allow(REFINING, REFUSED_FOR, last_free_m3);
            let is_time = throws_out && signals.only_waits() && may_refine;
            let may_fuel = refusals.waits_for_room(FUEL_PRINT) || refusals.allow(FUEL_PRINT, REFUSED_FOR, last_free_m3);
            let is_fuel_time = keeps_fuel && signals.only_waits() && may_fuel;
            // Something can have come aboard since the last time.
            if (is_time && !refines) || (is_fuel_time && !stocks_fuel) {
                look_at = Instant::now();
            }
            (refines, stocks_fuel) = (is_time, is_fuel_time);
            let is_wanted = under_way.is_none()
                && !attacked
                && (refines || stocks_fuel || state.goals.iter().any(needs_only_a_machine));
            let is_due = async {
                sleep_until(look_at).await;
                // Only the step changes this, and whenever the step goes on, this is looked at again.
                poll_fn(|_| if signals.needs_answers() { Poll::Pending } else { Poll::Ready(()) }).await;
            };
            let answer = async {
                match &mut under_way {
                    Some(out) => out.answer().await,
                    None => pending().await,
                }
            };
            tokio::select! {
                biased;
                ended = &mut step => break Some(ended),
                event = signals.feed.next(&mut seen, &[JOB_READY, LANDED]) => {
                    match event["event"].as_str() {
                        Some(JOB_READY) => {}
                        // Whoever attacked the ship has stayed behind.
                        Some(LANDED) => attacked = false,
                        _ => attacked = true,
                    }
                    look_at = Instant::now();
                    continue;
                }
                answer = answer => {
                    let Some(UnderWay { order: Order { win, action, started_ms, .. }, .. }) = under_way.take() else { continue };
                    clear_goal_in_flight(&mut state.goals, &win.goal_id);
                    if let Some(action) = action { action.finish(&answer); }
                    match answer {
                        Ok(found) => {
                            if let Some(outcome) = &mut outcome {
                                outcome.found(&win.goal_id, &found);
                            }
                            book_craft(state, slots, &win, &found, options);
                            failures.remove(&win.goal_id);
                            if matches!(win.goal_id.as_str(), REFINING | FUEL_PRINT) {
                                refusals.forget(&win.goal_id);
                            }
                        }
                        Err(error) => {
                            let text = format!("{error:#}");
                            failed_orders.log(&win, &text, started_ms, options);
                            if let Some(sink) = &options.log {
                                let what = json!({"goal_id": win.goal_id, "error": text});
                                sink.write("decision", "craft_refused", what);
                            }
                            if matches!(win.goal_id.as_str(), REFINING | FUEL_PRINT) {
                                let needs = matches!(win.command, ShipCommand::CollectCraft { .. })
                                    .then(|| room_needed_m3(&text))
                                    .flatten();
                                match needs {
                                    Some(needs_m3) => refusals.note_room(&win.goal_id, needs_m3, last_free_m3),
                                    None => refusals.note(&win.goal_id),
                                }
                                if !state.goals.iter().any(needs_only_a_machine) {
                                    let _ = state.save();
                                    look_at = Instant::now() + LOOK_AGAIN;
                                    continue;
                                }
                            } else if let ShipCommand::CollectCraft {
                                ref machine_key,
                                collect_mode: CollectMode::DeliverSection,
                                ..
                            } = win.command
                                && skip_oversized_finish_orders(
                                    state,
                                    slots,
                                    &win.goal_id,
                                    machine_key,
                                    &text,
                                    options,
                                )
                            {
                                failures.remove(&win.goal_id);
                            } else {
                                operations.retry(&win.goal_id, &text, 1);
                                refused.insert(win.goal_id, Instant::now());
                            }
                        }
                    }
                    let _ = state.save();
                    look_at = Instant::now();
                    continue;
                }
                () = is_due, if is_wanted => {}
                () = follow_stack_tick() => {
                    let changes = stack.follow(state, failures, status, Some(flying), options);
                    if let Some(ipc) = script_ipc {
                        service_beside_script_ipc(
                            ipc,
                            state,
                            failures,
                            see_ship.as_ref(),
                            Some(&mut under_way),
                            Some(options),
                            Some(&mut *check_in),
                        );
                    }
                    operations.sync(&mut state.goals, options.log.as_ref(), false);
                    let live_fw = options.log.as_ref().map(|log| log.flight_watch());
                    if let Some(log) = &options.log {
                        let now = now_ms();
                        operations.sample_beside(
                            log,
                            flying,
                            state.owner_held,
                            options.limits.sunlit_k,
                            now,
                        );
                        if let Some(goal) = state.goals.iter().find(|g| g.id == flying)
                            && let Some(fw) = live_fw.as_ref()
                        {
                            let last_err = failures.get(flying).map(|f| f.error.as_str());
                            if let Some(payload) = step_mismatch.observe_beside(
                                goal,
                                fw,
                                now,
                                options.limits.sunlit_k,
                                operations.is_waiting(flying),
                                signals.is_cloaked(),
                                state.owner_held,
                                cached_modules,
                                last_err,
                                Instant::now(),
                            ) {
                                options.log_decision("step_mismatch", payload);
                            }
                        }
                    }
                    // Timer 1: tick coordinator check-ins and stuck detection during delegated steps.
                    let switch_clock_ms = check_in.clock_ms();
                    if let Some((gid, to_job, reason)) = check_in.reap_in_flight(options).await
                        && state
                            .request_switch_for_goal(&gid, to_job, reason, switch_clock_ms)
                            .is_some_and(|(_, changed)| changed)
                    {
                        let _ = state.save();
                    }
                    check_in.evaluate_and_dispatch(
                        &state.goals,
                        &world,
                        false,
                        cached_cargo,
                        cached_industry,
                        live_fw.as_ref(),
                        options,
                    );
                    let now_clock = check_in.clock_ms();
                    let in_leap_or_cast = signals.needs_answers()
                        || world.ws.cast_plotted
                        || live_fw.as_ref().is_some_and(|w| {
                            w.leap_active
                                || w.cast_plotted
                                || w.cast_under_way
                                || w.cast_busy_until_ms > now_clock
                        });
                    if !in_leap_or_cast && check_in.has_pending_stuck(flying) {
                        if under_way.as_ref().is_some_and(|u| u.order.win.goal_id == flying) {
                            under_way = None;
                        }
                        break None;
                    }
                    let switch_break = (!in_leap_or_cast && !state.owner_held)
                        .then(|| {
                            let goal = state.goals.iter().find(|g| g.id == flying)?;
                            let sw = goal.pending_switch.as_ref()?;
                            if let Some(ref stopped) = sw.stopped_at {
                                Some(stopped.clone())
                            } else if sw.script_safe_point {
                                Some("safe_point".to_owned())
                            } else if now_clock >= sw.until_ms {
                                Some("limit".to_owned())
                            } else {
                                None
                            }
                        })
                        .flatten();
                    if let Some(stopped_at) = switch_break {
                        if let Some(goal) = state.goals.iter_mut().find(|g| g.id == flying)
                            && let Some(sw) = goal.pending_switch.as_mut()
                            && sw.stopped_at.is_none()
                        {
                            sw.stopped_at = Some(stopped_at);
                            let _ = state.save();
                        }
                        if under_way.as_ref().is_some_and(|u| u.order.win.goal_id == flying) {
                            under_way = None;
                        }
                        break None;
                    }
                    if !changes.is_empty() {
                        look_at = Instant::now();
                    }
                    if let Some(outcome) = &mut outcome {
                        outcome.reloads.extend(changes);
                    }
                    if flying_is_script
                        && !state.goals.iter().any(|g| g.id == flying && !g.cancelling)
                    {
                        // Evicted by owner stack takeover or cancelled by CancelOrder; cancel promptly.
                        if under_way.as_ref().is_some_and(|u| u.order.win.goal_id == flying) {
                            under_way = None;
                        }
                        break None;
                    }
                    continue;
                }
            }
            let looked = tokio::select! {
                biased;
                ended = &mut step => break Some(ended),
                looked = look_at_machines(other, refines || stocks_fuel, options) => looked,
            };
            look_at = Instant::now() + LOOK_AGAIN;
            let Some((mut client, now, hold, snap)) = looked else {
                let goals = state.goals.iter().filter(|goal| needs_only_a_machine(goal));
                refused.extend(goals.map(|goal| (goal.id.clone(), Instant::now())));
                continue;
            };
            *slots = now;
            book_jobs_gone(state, slots, options);
            (world.industry, world.now_ms) = (slots.clone(), now_ms());
            if wants_fuel && let Some(own_id) = fuel_printer_module_id(state, slots) {
                for slot in world.industry.values_mut().filter(|slot| &slot.module_id == own_id) {
                    slot.state = IndustryJobState::Running;
                }
            }
            let (mut orders, mut finished) = (Vec::new(), Vec::new());
            // The step may have gone on during the look.
            if (refines || stocks_fuel) && signals.only_waits() {
                last_free_m3 = free_room_m3(&hold);
            }
            if refines && signals.only_waits() {
                let mut wanted = refining(state, slots, &hold);
                for order in &wanted {
                    if !matches!(order.command, ShipCommand::CollectCraft { .. }) {
                        refusals.forget_room(REFINING);
                    }
                }
                wanted.retain(|_| refusals.allow(REFINING, REFUSED_FOR, last_free_m3));
                orders.extend(wanted);
            }
            if stocks_fuel && signals.only_waits() && let Some(fuel_kg) = snap.fuel {
                ensure_mission_recipes(&mut client, state, slots, &hold, recipes).await;
                let policy = &options.overlay.fuel;
                let casts = policy.estimate_return_casts(options.atlas.as_ref(), snap.solar_system_id, snap.position);
                let headroom = compute_fuel_headroom(
                    fuel_kg,
                    Some(&hold),
                    policy.effective_per_cast_kg(),
                    casts,
                    policy.effective_escape_reserve_kg(),
                );
                if let Some(order) = fuel_printing(state, slots, fuel_kg, &hold, &headroom, policy, recipes, true, None, None, false) {
                    if !matches!(order.command, ShipCommand::CollectCraft { .. }) {
                        refusals.forget_room(FUEL_PRINT);
                    }
                    if refusals.allow(FUEL_PRINT, REFUSED_FOR, last_free_m3) {
                        orders.push(order);
                    }
                }
            }
            for (idx, goal) in state.goals.iter_mut().enumerate() {
                // The loop looks at the shield before such a mission is done.
                if ends_behind_shield(goal) && matches!(goal.clone().tick(&world), GoalTick::Done) {
                    continue;
                }
                let previous = goal.steps_done();
                let told = match &mut outcome {
                    Some(outcome) => outcome.tick(goal, &world),
                    None => goal.tick(&world),
                };
                log_other_character_finish_orders(goal, previous, &world, options);
                if goal.id != flying { operations.tick(goal, previous, &told, &world); }
                match told {
                    GoalTick::Propose(wanted) => {
                        if refused.get(&goal.id).is_none_or(|at| at.elapsed() >= LOOK_AGAIN) {
                            orders.extend(wanted);
                        }
                    }
                    GoalTick::Done => finished.push(idx),
                    GoalTick::Blocked(_) | GoalTick::Held(_) | GoalTick::Failed(_) => {}
                }
            }
            if !finished.is_empty() {
                done.extend(finished.into_iter().rev().map(|idx| retire(state, idx, status, options)));
                let _ = state.save();
            }
            if let Some(log) = &options.log {
                operations.snapshot(log, "Mission", &world, None);
            }
            let mut held = Vec::new();
            let win = arbitrate(orders, &HashSet::new()).into_iter().find(|win| {
                let mut eff_limits = options.limits.clone();
                if let Some(limit) = state
                    .goals
                    .iter()
                    .find(|g| g.id == win.goal_id)
                    .and_then(|g| g.max_death_chance)
                {
                    eff_limits.max_death_chance = limit;
                }
                let why = danger_meanwhile(&snap, &eff_limits, usual_s(win, stacks));
                held.extend(why.iter().map(|why| format!("{}: {why}", win.goal_id)));
                why.is_none()
            });
            if !held.is_empty() {
                options.log_decision("held", json!({"goals": held}));
            }
            let Some(win) = win else { continue };
            look_at = Instant::now();
            // A Leap can have begun since.
            if !signals.needs_answers() {
                log_order(&state.goals, &win, options);
                mark_goal_in_flight(&mut state.goals, &win);
                let _ = state.save();
                let action = options.log.as_ref().map(|log| operations.begin(&win, log));
                under_way = Some(UnderWay::new(Order::new(win, options.clone(), action), &world, 0.0, client));
            }
        };
        Flown { step: ended, refused: refused.into_keys().collect(), done, under_way }
    }
}

/// Whether a goal is at a step that takes nothing but a machine.
pub(crate) fn needs_only_a_machine(goal: &ActiveGoal) -> bool {
    matches!(current_step(&goal.goal), Some(GoalKind::CraftOrder { .. } | GoalKind::FinishOrders { .. }))
}

/// Looks at the machines, into the hold if asked to, and at the ship, because the step may have brought it near others,
/// on a connection of its own, which an order can then go out on.
async fn look_at_machines<C: GhostClient>(
    other: Option<&C>,
    into_the_hold: bool,
    options: &RunOptions,
) -> Option<(C::Beside, HashMap<String, IndustrySlot>, Value, SafetySnapshot)> {
    let mut client = other?.beside().await.ok()?;
    let machines = client.call("list_industry", json!({})).await.ok()?;
    let hold = if into_the_hold { client.call("list_cargo", json!({})).await.ok()? } else { Value::Null };
    let snap = read_safety_snapshot(&mut client, &options.limits).await.ok()?;
    Some((client, parse_industry_slots(&machines), hold, snap))
}

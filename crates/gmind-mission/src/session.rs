//! The daemon's loop: what a session keeps from tick to tick, and the phases that each tick goes through.
//!
//! [`Session::run`] has the phases in their order. After a look at the game the escape decides before everything else,
//! then come a request to park, the fuel, the hull, and the goals. A phase only adds orders to the [`Tick`]. When all of
//! them are in, [`Session::act`] carries out the one that wins each slot, so a print goes on beside a flight, and the
//! more urgent of two flights is the one that is flown.
//!
//! A tick lasts at most `tick_interval`, and an event ends it at once. The daemon holds the writer lease only while
//! something is under way, and keeps what cannot be seen in the game in `daemon_state.json` for the next session.
//!
//! An order that the game takes long to answer goes on beside the loop ([`UnderWay`]), which looks at the game all the
//! while and can get the ship away.
//!
//! `gmind run` flies in the same loop ([`fly`]), so that an escape, a second try and each step are the same in both. It has
//! none of the daemon's files and duties, and ends with its missions.

use gmind_spec::run_options::{EscapePlace, LossForecastSnapshot, LossForecastTracker};
use crate::telemetry::{Action, Look, Operations, Wait};
use crate::arbiter::{
    ActiveGoal, ArbiterState, ArbiterWorld, CommandProposal, ESCAPE_POWER, EscapeMode, EscapeTick,
    GoalFailure, GoalKind, GoalTick, IndustrySlot, Outcome, PolicyTickOverride, ResourceSlot,
    ShipCommand, StackWatch,
    active_step_beside_parked, active_step_parked_ok, arbitrate, assess_live_duel, book_craft, book_jobs_gone, book_round, breaks_off_from,
    current_step, ends_behind_shield, execute_arbiter_command, fight_moves, first_step, flees_locks, flees_raiders, flies_drill, flies_on,
    goal_contains_craft, is_armed_player_fight, is_indoors, is_safe_but_hurt, leave_lookout, leaves_shield, log_order, mark_goal_in_flight,
    mark_mission_completed, mark_one_shot_goal_completed, clear_goal_in_flight,
    mission_to_active_goal, note_shield_left, parse_industry_slots, partner, pilot_target_for, progress_of, raise_again, raises_again, retire, send_miner_back, should_use_leap, spars_with,
    stands_raiders, want_ship, wants_power_off,
};
use crate::daemon::{
    AutoUpdateConfig, CHARACTER_SHEET_POLL_INTERVAL, CharacterSheetTracker, ContactTracker,
    DAEMON_CONTROLLER_ID, DAEMON_LEASE_TTL_S, DaemonConfig, DaemonReport, DaemonStatus, EventSignals,
    LeaseHeartbeat, MIN_AUTO_UPDATE_INTERVAL_S, SWAP_RELAUNCH_EXIT_CODE, StagedAutoUpdate,
    clear_control_file, dispatch_hooks, is_incoming_combat_hit,
    hand_back_requested, load_auto_update, now_ms, park_requested, passive_cast,
    spawn_detached_process, stop_requested,
    swap_request_full, write_daemon_status,
};
use crate::duel::{DuelAssessment, DuelPolicy, InFightLensTracker, WhenAttacked, evaluate_duel_gate};
use crate::policy_eval::CompiledPolicyFn;
use crate::policy_fn::{EscapeTo, PolicyDecision, PolicyFn};
use crate::exec::Progress;
use crate::exec::cast::CAUGHT_BY_OTHERS;
use crate::exec::combat::helm::{self, Helm};
use crate::exec::combat::{FightMoves, FightTrack, NO_SHIP, NO_TARGET, REFUSED_SHIP, helm_of};
use crate::exec::dock::{THROWS, THROWS_PER, drop_stacks, free_room_m3, room_needed_m3};
use crate::exec::fit::execute_rename_ship;
use crate::exec::gun_power::{Duty, gun_switch};
use crate::exec::harvest::summarize_harvest_site_snapshot;
use crate::exec::laid_cast::LEFT_BEHIND;
use crate::exec::leap::{LEAPING_MPS, LeapLeg, LegState};
use crate::exec::nav::{DetourQuery, DetourReply, flight_end};
use crate::exec::pace::{Refusals, SOON};
use crate::exec::pickup::NOTHING_THERE;
use crate::exec::repair::{
    has_repair_unit, idle_repair_unit, is_damaged, running_repair_unit, wants_repair,
};
use crate::exec::route::{Turn, missed_m, turns};
use crate::exec::shell::{INOCULATION, wants_inoculation};
use crate::exec::shield;
use crate::exec::wreck::visits_by_then;
use crate::exec::wreck_clock::chance_of_exchange;
use crate::exec::wreck_fields::wreck_table_beside;
use crate::friends::Partner;
use crate::fuel::{
    BINGO_FUEL, FUEL_HEADROOM_LOG_INTERVAL, FuelHeadroom, FuelMaterialKind, MIN_LOADABLE_FUEL_STACK_KG, ReactorFlip,
    TANK_FULL_FRAC, compute_fuel_headroom_for_family, detached_fuel_kg, dual_reactor_step,
    emergency_generator_c_fuel_conflict, estimate_goal_trip_fuel_kg, has_d_reactor, is_way_home, steps_left,
};
use crate::fuel_print::{FUEL_PRINT, RecipeCache, ensure_mission_recipes, fuel_printing, is_own_print};
use crate::slug_print::{
    SLUG_PRINT, collect_own_slug_job, count_slugs_aboard, is_own_slug_print, slug_printing,
};
use crate::guard::{close_armed_attacker_needs_leap_first, should_cast_out_of_heat};
use crate::machines::{MachineWork, needs_only_a_machine};
use crate::mission::{Requirements, mission_sha256};
#[cfg(test)]
use crate::overlay::load_overlay_from;
use crate::overlay::overlay_written;
use crate::plan::{UNMET, check_requirements, what_is_lacking};
use crate::raid::{
    AUTO_FIGHT_LEAVE_HULL_FRAC, FeralDecision, FeralFightInput, FeralProfile, Raid, is_armed,
    is_peaceful,
};
use crate::refine::{REFINING, REFUSED_FOR, is_refining, refining};
use crate::resolve::SHADE_GAP_M;
use crate::runner::RunOptions;
use crate::safety::{
    CRAFT_PARKED_SPEED_MPS, CRAFT_VERIFIED_SHADE_K, Fight, LiveTickExtras, SafetyLimits, SafetySnapshot,
    StaggeredPollCache, build_live_world_state_from_tick, craft_player_hold_with_limits, evaluate_backup_decision, fight_so_far,
    hull_base, is_cast_plotted, is_system_loading, leap_from_left, mark_raid, place_ships, read_live_tick_batch,
};
use crate::step::{FlightTo, MissionStep, RiskOverrides, Step};
use crate::under_way::{
    FailedOrders, HoldBlocker, HoldStuckTracker, Order, UnderWay, danger_meanwhile_detail, drive, is_cast,
    is_for_machine, refuels, takes_long, usual_s,
};
use anyhow::{Result, anyhow};
use ghost_world::atlas::{Atlas, AtlasShade, WreckVisit};
use ghost_world::cast::ESCAPE_LEAP_MIN_CAP_MJ;
use ghost_world::safety_filter::{
    BackupPrimitive, ChainState, RECENT_ESCAPE_MEMORY_S, RiskEnvelope, SafetyCalibration, WorldState, chain,
};
use ghost_world::shapes::{Vec3, norm, sub};
use gmind_client::{GhostClient, HullSince, KillLeft};
use gmind_spec::dock_types::{DropGoods, Keep};
use gmind_spec::kills::LootKills;
use serde_json::{Value, json};
use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::ops::RangeInclusive;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, SystemTime};
use tokio::time::Instant;

/// Fuel in the bays (kg) below which the daemon refuels from the hold.
const FUEL_GUARD_LOW_KG: f64 = 150.0;
/// Fuel in the bays and the hold (kg), with what can be made of the hold, below which `decision/fuel_low` goes out.
const FUEL_CAST_RESERVE_KG: f64 = 500.0;
/// Failures in a row after which a goal is given up. It is given up sooner when another try cannot go better.
const MAX_GOAL_CONSECUTIVE_FAILURES: u32 = 5;
/// How often a flight without the daemon looks at the game at least.
const RUN_TICK: Duration = Duration::from_secs(1);
/// So long before a tick at which a gun may fire, the helm of a fight lets go of its Leap: a look and the time that the game
/// takes for the order.
const HOLDS_BEFORE_TICK: Duration = Duration::from_millis(300);
/// Why a mission has ended that neither failed nor was stopped.
const CALLED_OFF: &str = "called off";
/// How far the place of a flight may move until it is another flight. Where a body stands is read better the
/// slower the ship gets, and each new order starts the flight anew.
const SAME_FLIGHT_M: f64 = 5.0;
/// How often the loop looks for a repair unit that was left on. One that is told to stop still ends its run of up to 13 s.
const STOP_REPAIR_TICKS: u64 = 16;
/// Initial backoff pause when the game refuses a goal with `WalletAddressMissing` after login.
const SESSION_LOADING_MIN_PAUSE: Duration = Duration::from_secs(5);
/// Maximum backoff pause while waiting for the session wallet to finish loading.
const SESSION_LOADING_MAX_PAUSE: Duration = Duration::from_secs(30);
/// Maximum time after the first `WalletAddressMissing` refusal before it counts as an ordinary failure.
const SESSION_LOADING_GRACE: Duration = Duration::from_secs(300);

struct WatchdogGuard(Option<crate::telemetry::LogSink>);

impl Drop for WatchdogGuard {
    fn drop(&mut self) {
        if let Some(log) = &self.0 {
            log.disarm_loop_watchdog();
        }
    }
}

fn command_step_name(command: &ShipCommand) -> String {
    match command {
        ShipCommand::ExecuteStep { step, .. } => step.kind().to_owned(),
        other => json!(other)["cmd"].as_str().unwrap_or("command").to_owned(),
    }
}

pub(crate) fn recover_hung_step(
    state: &mut ArbiterState,
    hung: &gmind_spec::telemetry::operations::HungStepMarker,
    log: Option<&crate::telemetry::LogSink>,
) -> bool {
    let mut failed = false;
    if let Some(goal_id) = hung.goal_id.as_deref()
        && let Some(pos) = state.goals.iter().position(|g| g.id == goal_id)
    {
        let dropped = state.goals.remove(pos);
        state.remember_failed(dropped, crate::daemon::HUNG_STEP_REASON);
        let _ = state.save();
        failed = true;
        if let Some(log) = log {
            log.write(
                "decision",
                "goal_failed",
                json!({
                    "goal_id": goal_id,
                    "attempts": 1,
                    "error": crate::daemon::HUNG_STEP_REASON,
                    "step": hung.step,
                    "computation": hung.computation,
                    "controller_age_ms": hung.controller_age_ms,
                    "hung": true,
                }),
            );
        }
    }
    if let Some(log) = log {
        log.write(
            "decision",
            "daemon_hung_recovered",
            json!({
                "goal_id": hung.goal_id,
                "step": hung.step,
                "computation": hung.computation,
                "controller_age_ms": hung.controller_age_ms,
                "timeout_ms": hung.timeout_ms,
                "failed_goal": failed,
            }),
        );
    }
    failed
}

#[derive(Debug, Clone, Copy)]
struct SessionLoadingWait {
    first_seen: Instant,
    retry_after: Instant,
    next_pause: Duration,
}

impl SessionLoadingWait {
    fn note(map: &mut HashMap<String, Self>, goal_id: &str, now: Instant) -> Option<Duration> {
        let entry = map.entry(goal_id.to_owned()).or_insert(Self {
            first_seen: now,
            retry_after: now,
            next_pause: SESSION_LOADING_MIN_PAUSE,
        });
        if now.saturating_duration_since(entry.first_seen) >= SESSION_LOADING_GRACE {
            map.remove(goal_id);
            return None;
        }
        let pause = entry.next_pause;
        entry.retry_after = now + pause;
        entry.next_pause = (pause * 2).min(SESSION_LOADING_MAX_PAUSE);
        Some(pause)
    }

    fn remaining(map: &HashMap<String, Self>, goal_id: &str, now: Instant) -> Option<Duration> {
        let wait = map.get(goal_id)?;
        (now < wait.retry_after).then(|| wait.retry_after.saturating_duration_since(now))
    }
}

/// Returns `true` when `error` is a transient `WalletAddressMissing` or `"still loading"` refusal
/// from a game session still finishing login or system transition.
/// Whether it is safe for an external watchdog (such as ghub) to restart a stuck game client:
/// requires not escaping, ship speed < 1.0 m/s, not charging a cast, and zero aggressors/locks.
/// Mode may be `Mission` when a goal is blocked waiting for the lease without flying the ship.
pub(crate) fn client_stuck_safe_to_restart(
    escape_active: bool,
    snap: &SafetySnapshot,
    cast_charging: bool,
    signals_under_threat: bool,
) -> bool {
    !escape_active
        && snap.speed < 1.0
        && !cast_charging
        && !signals_under_threat
        && snap.aggressors.is_empty()
        && snap.all_players.iter().all(|p| !p.attacking_me && !p.targeting_me)
        && snap.npcs.iter().all(|n| !n.attacking_me && !n.targeting_me)
}

/// Decides whether `claim_lease` should emit (or re-emit every 30 s) a `client_stuck` alert once
/// `control_draining` has persisted for at least 60 s.
pub(crate) fn should_emit_client_stuck(
    draining_since: Instant,
    last_alert: Option<Instant>,
    now: Instant,
) -> bool {
    let elapsed = now.saturating_duration_since(draining_since);
    elapsed >= Duration::from_secs(60)
        && last_alert.is_none_or(|t| now.saturating_duration_since(t) >= Duration::from_secs(30))
}

fn is_session_loading_refusal(error: &str) -> bool {
    let lower = error.to_ascii_lowercase();
    error.contains("WalletAddressMissing")
        || lower.contains("still loading")
        || lower.contains("performsessionchangeinprogress")
        || lower.contains("session change in progress")
}

#[cfg(test)]
mod session_loading_tests {
    use super::*;

    #[tokio::test(start_paused = true)]
    async fn wallet_address_missing_pauses_5s_to_30s_recovers_and_expires_after_5m() {
        assert!(is_session_loading_refusal("PerformSessionChangeInProgress"));
        assert!(is_session_loading_refusal(
            "game_error (-32000): The game refused it (WalletAddressMissing); the same call fails again until the situation changes"
        ));
        assert!(!is_session_loading_refusal("game_error (-32000): invalid_params"));

        let mut waits = HashMap::new();
        let t0 = Instant::now();
        // Attempt 1: 5s pause; held before 5s, ready at 5s.
        assert_eq!(SessionLoadingWait::note(&mut waits, "hunt", t0), Some(Duration::from_secs(5)));
        assert!(SessionLoadingWait::remaining(&waits, "hunt", t0 + Duration::from_secs(4)).is_some());
        assert!(SessionLoadingWait::remaining(&waits, "hunt", t0 + Duration::from_secs(5)).is_none());
        // Attempt 2..4: grows 10s -> 20s -> 30s cap.
        assert_eq!(SessionLoadingWait::note(&mut waits, "hunt", t0 + Duration::from_secs(5)), Some(Duration::from_secs(10)));
        assert_eq!(SessionLoadingWait::note(&mut waits, "hunt", t0 + Duration::from_secs(15)), Some(Duration::from_secs(20)));
        assert_eq!(SessionLoadingWait::note(&mut waits, "hunt", t0 + Duration::from_secs(35)), Some(Duration::from_secs(30)));
        // After 5 minutes of grace, returns None so fail_goal treats it as an ordinary failure.
        assert_eq!(SessionLoadingWait::note(&mut waits, "hunt", t0 + Duration::from_secs(300)), None);
        assert!(SessionLoadingWait::remaining(&waits, "hunt", t0 + Duration::from_secs(300)).is_none());
    }

    #[tokio::test]
    async fn pick_opportunistic_target_enforces_opt_in_roe_min_hours_solo_and_duel_policy() {
        use crate::duel::DuelPolicy;
        use crate::overlay::LocalOverlay;
        use gmind_client::MockClient;

        let policy = DuelPolicy::from_json_str(
            &json!({
                "schema": "ghost.duel_policy.v1",
                "generated_utc": "unix:1000",
                "valid_until_utc": "unix:5000",
                "us_pilot": "TestPilot",
                "us_hull_hp": 1000.0,
                "us_weapon_range_m": 45_000.0,
                "us_leap_speed_mps": 2_000.0,
                "gate": {"min_p10_win": 0.90, "max_p90_lose": 0.05},
                "strategies": {"orbit": ["otherwise: close to 4 km"]},
                "openings": {
                    "Striker": {
                        "pilot": "Pilot-42001",
                        "opens": [{
                            "max_range_m": 20_000.0,
                            "ways": [{
                                "way": "orbit",
                                "kills": [0.95, 0.95, 0.95],
                                "dies": [0.02, 0.02, 0.02],
                                "retreat_hp_frac": 0.40
                            }]
                        }]
                    }
                }
            })
            .to_string(),
        )
        .unwrap();

        let mut client = MockClient::new();
        client.set_default("get_ship_state", json!({"in_space": true, "solar_system_id": 30_000_001, "speed": 0.0}));
        client.set_default("get_vitals", json!({"hull_hp": 1000.0, "hull_damage": 0.0, "fuel": 1000.0}));
        client.set_default("get_temperature", json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}));
        client.set_default("get_shell_status", json!({"shell_points": 0.0}));
        client.set_default(
            "list_ships",
            json!({"ships": [{
                "ball_id": "b-42001",
                "pilot_name": "Pilot-42001",
                "name": "Striker",
                "pilot_id": 42001,
                "type_name": "Striker",
                "distance": 12_000.0,
                "speed": 100.0,
                "npc": false
            }]}),
        );
        let mut snap = crate::safety::read_safety_snapshot(&mut client, &crate::safety::SafetyLimits::default())
            .await
            .unwrap();

        // 1. Opt-in off by default -> None.
        let mut overlay = LocalOverlay::default();
        assert!(!overlay.opportunistic_attack);
        assert_eq!(pick_opportunistic_target(&snap, &overlay, &policy, Some(1), 2_000_000), None);

        // 2. Enabled -> picks qualifying solo target.
        overlay.opportunistic_attack = true;
        assert!(!snap.all_players.is_empty(), "all_players empty");
        policy
            .attack(
                2_000_000,
                &snap.all_players[0].ship_name,
                &snap.all_players[0].name,
                snap.all_players[0].distance_m,
            )
            .unwrap();
        assert_eq!(
            pick_opportunistic_target(&snap, &overlay, &policy, Some(1), 2_000_000),
            Some((42001, "Striker".to_owned(), 12_000.0))
        );

        // 3. never_attack skipped.
        overlay.never_attack = Some(vec![42001]);
        assert_eq!(pick_opportunistic_target(&snap, &overlay, &policy, Some(1), 2_000_000), None);
        overlay.never_attack = Some(vec![]);

        // 4. opportunistic_min_hours skips unknown or below-floor pilots.
        overlay.opportunistic_min_hours = Some(20.0);
        assert_eq!(pick_opportunistic_target(&snap, &overlay, &policy, Some(1), 2_000_000), None);
        overlay.pilot_hours.insert("42001".into(), 10.0);
        assert_eq!(pick_opportunistic_target(&snap, &overlay, &policy, Some(1), 2_000_000), None);
        overlay.pilot_hours.insert("42001".into(), 25.0);
        assert!(pick_opportunistic_target(&snap, &overlay, &policy, Some(1), 2_000_000).is_some());

        // 5. Explicit pilot_is_baby gating: baby == true refused, unknown refused when active, baby == false allowed.
        overlay.opportunistic_require_known_adult = true;
        assert_eq!(overlay.format_pilot_with_baby("Alpha", 42001), "Alpha (baby?)");
        assert_eq!(pick_opportunistic_target(&snap, &overlay, &policy, Some(1), 2_000_000), None);
        overlay.pilot_is_baby.insert("42001".into(), true);
        assert_eq!(overlay.format_pilot_with_baby("Alpha", 42001), "Alpha (baby)");
        assert_eq!(pick_opportunistic_target(&snap, &overlay, &policy, Some(1), 2_000_000), None);
        overlay.pilot_is_baby.insert("42001".into(), false);
        assert_eq!(overlay.format_pilot_with_baby("Alpha", 42001), "Alpha");
        assert!(pick_opportunistic_target(&snap, &overlay, &policy, Some(1), 2_000_000).is_some());

        // 6. hull_frac <= retreat_hp_frac (0.4) skipped.
        snap.hull_damage = 650.0;
        assert_eq!(pick_opportunistic_target(&snap, &overlay, &policy, Some(1), 2_000_000), None);
        snap.hull_damage = 0.0;

        // 6. >1 stranger on grid -> skipped (solo only).
        let mut second = snap.all_players[0].clone();
        second.pilot_id = Some(42002);
        snap.all_players.push(second);
        assert_eq!(pick_opportunistic_target(&snap, &overlay, &policy, Some(1), 2_000_000), None);
    }

    #[tokio::test(start_paused = true)]
    async fn client_stuck_reemits_every_30s_checks_safe_to_restart_and_clears_on_recovery() {
        let base_snap = || {
            crate::safety::snapshot_from_values(
                &json!({"in_space": true, "ball_id": "self", "position": [0.0, 0.0, 0.0], "speed": 0.0}),
                &json!({"external": 250.0, "internal": 280.0, "overheat_at": 500.0}),
                &json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
                &json!({"hull_hp": 1_000.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 800.0}),
                &json!({"ships": []}),
                &SafetyLimits::default(),
            )
        };
        // 1. safe_to_restart truth table: true when not escaping, speed < 1.0, not cast-charging,
        //    and zero aggressors/locks (including Mission mode when a goal is blocked on the lease).
        let safe = base_snap();
        assert!(client_stuck_safe_to_restart(false, &safe, false, false));
        assert!(!client_stuck_safe_to_restart(true, &safe, false, false));
        assert!(!client_stuck_safe_to_restart(false, &safe, true, false));
        assert!(!client_stuck_safe_to_restart(false, &safe, false, true));
        let mut moving = base_snap();
        moving.speed = 2.5;
        assert!(!client_stuck_safe_to_restart(false, &moving, false, false));
        let mut locked = base_snap();
        locked.all_players.push(crate::safety::NearbyShipSummary {
            ball_id: "hostile-1".into(),
            name: "Raider".into(),
            ship_name: "Raider".into(),
            type_name: "Assembly".into(),
            distance_m: 10_000.0,
            npc: false,
            empty_hull: false,
            friend: false,
            tribe_member: false,
            attacking_me: false,
            targeting_me: true,
            speed_mps: 0.0,
            speed_known: false,
            closing: false,
            attacks_from_afar: false,
            position: None,
            pilot_id: Some(99),
            target_shield: None,
        });
        assert!(!client_stuck_safe_to_restart(false, &locked, false, false));
        let mut attacked = base_snap();
        attacked.aggressors.push(locked.all_players[0].clone());
        assert!(!client_stuck_safe_to_restart(false, &attacked, false, false));

        // 2. End-to-end Session::claim_lease: re-emits client_stuck every 30 s after 60 s with
        //    safe_to_restart=true even in Mission mode when a goal is blocked waiting for the lease
        //    with the ship safely at rest, flips to false when moving/escaping, and clears on recovery.
        let dir = tempfile::tempdir().unwrap();
        let log_path = dir.path().join("watch.ndjson");
        let log = crate::telemetry::LogSink::spawn(&log_path, "test-stuck").unwrap();
        let mut client = gmind_client::MockClient::new();
        client.set_holds_lease(false);
        client.set_default("list_prompts", json!({"prompts": [{"title": "Set Quantity"}]}));
        let draining = || {
            gmind_client::GameError::new(
                -32001,
                "control_draining",
                "An earlier mutation is still finishing",
            )
        };
        for _ in 0..5 {
            client.push_error("try_claim", draining());
        }
        // 6th call succeeds (recovery after Escape / restart), 7th stays recovered.
        let options = RunOptions {
            log: Some(log),
            client_pid: Some(42424),
            ..RunOptions::default()
        };
        let signals = Arc::new(EventSignals::default());
        let heartbeat = Arc::new(LeaseHeartbeat::default());
        let mut session = Session::begin(
            &mut client,
            None,
            StackWatch::new(dir.path().join("stack.toml")),
            &options,
            0,
            signals,
            heartbeat,
        )
        .await;
        let steps = crate::step::parse_mission_str(r#"[{"do": "shield", "up": true}]"#).unwrap();
        session.state.goals.push(
            crate::arbiter::mission_to_active_goal("blocked-goal", 1, "sha", &steps).unwrap(),
        );
        let world = ArbiterWorld {
            tick: 1,
            now_ms: 0,
            snap: base_snap(),
            ws: ghost_world::safety_filter::WorldState::default(),
            chain_state: ghost_world::safety_filter::ChainState::Open {
                contact: ghost_world::safety_filter::SafetyContact::Cover,
                plan: None,
                reason: "test".into(),
            },
            industry: HashMap::new(),
            fitted_leap_id: None,
            fitted_weapon_id: None,
            fitted_weapon_range_m: 0.0,
            fitted_weapon_aimed: false,
            has_cast_gear: false,
            craft_held_reason: None,
            ship_is_busy: false,
            active_duel_assessment: None,
            active_feral_fight: None,
            feral_must_escape: false,
        };
        assert_eq!(session.current_mode(&world), "Mission");
        // t = 0: first control_draining sets lease_draining_since, no alert yet.
        assert!(!session.claim_lease(&world).await);
        // t = 59s: still < 60s, no alert yet.
        tokio::time::advance(Duration::from_secs(59)).await;
        assert!(!session.claim_lease(&world).await);
        // t = 60s: emits first client_stuck in Mission mode with ship at rest -> safe_to_restart=true, client_pid=42424.
        tokio::time::advance(Duration::from_secs(1)).await;
        assert!(!session.claim_lease(&world).await);
        // t = 75s: < 30s since last alert, suppressed.
        tokio::time::advance(Duration::from_secs(15)).await;
        assert!(!session.claim_lease(&world).await);
        // t = 90s: 30s since last alert, re-emits client_stuck (now with moving ship -> safe_to_restart=false).
        let mut moving_world = world.clone();
        moving_world.snap.speed = 12.0;
        tokio::time::advance(Duration::from_secs(15)).await;
        assert!(!session.claim_lease(&moving_world).await);
        // t = 105s: claim_lease succeeds -> clears lease_draining_since and stops emitting.
        tokio::time::advance(Duration::from_secs(15)).await;
        assert!(session.claim_lease(&world).await);
        assert!(session.lease_draining_since.is_none());
        assert!(session.lease_draining_last_alert.is_none());
        // t = 150s: still recovered, calling claim_lease emits no further client_stuck.
        tokio::time::advance(Duration::from_secs(45)).await;
        assert!(session.claim_lease(&world).await);
        options.log.as_ref().unwrap().flush();

        let lines: Vec<Value> = std::fs::read_to_string(&log_path)
            .unwrap()
            .lines()
            .filter_map(|l| serde_json::from_str(l).ok())
            .filter(|v: &Value| v["kind"] == "decision" && v["name"] == "client_stuck")
            .collect();
        assert_eq!(lines.len(), 2, "expected exactly 2 client_stuck alerts (at 60s and 90s), got {lines:?}");
        assert_eq!(lines[0]["payload"]["safe_to_restart"], true);
        assert_eq!(lines[0]["payload"]["client_pid"], 42424);
        assert_eq!(lines[0]["payload"]["prompts"], json!(["Set Quantity"]));
        assert_eq!(lines[1]["payload"]["safe_to_restart"], false);
        assert_eq!(lines[1]["payload"]["client_pid"], 42424);
    }

    #[test]
    fn compute_daemon_at_rest_requires_safe_parked_and_idle() {
        // Parked in shade or behind a raised Displacement Shield: true.
        assert!(compute_daemon_at_rest(false, 0.2, false, false, false, true));
        // Escaping, moving, cast charging, aggressor/lock, active flight order, or unshaded unshielded: false.
        assert!(!compute_daemon_at_rest(true, 0.0, false, false, false, true));
        assert!(!compute_daemon_at_rest(false, 1.5, false, false, false, true));
        assert!(!compute_daemon_at_rest(false, 0.0, true, false, false, true));
        assert!(!compute_daemon_at_rest(false, 0.0, false, true, false, true));
        assert!(!compute_daemon_at_rest(false, 0.0, false, false, true, true));
        assert!(!compute_daemon_at_rest(false, 0.0, false, false, false, false));
    }

    #[tokio::test]
    async fn own_predecessor_lease_does_not_set_owner_held_and_lease_taken_clears_when_free() {
        let dir = tempfile::tempdir().unwrap();
        let mut client = gmind_client::MockClient::new();
        client.set_holds_lease(false);
        // 1. Predecessor gmind-daemon holding the lease on restart must NOT trigger owner_held.
        client.push_error(
            "try_claim",
            gmind_client::GameError::new(
                -32001,
                "control_busy",
                "writer lease is held by \"gmind-daemon\": A writer already holds control",
            ),
        );
        // 2. External writer holding the lease DOES set owner_held ("lease_taken: ...").
        client.push_error(
            "try_claim",
            gmind_client::GameError::new(
                -32001,
                "control_busy",
                "writer lease is held by \"gmind-cli\": A writer already holds control",
            ),
        );
        // 3. control_status while external writer holds lease -> keeps owner_held.
        client.push_reply(
            "control_status",
            json!({"writer": {"controller_id": "gmind-cli", "seconds_left": 15.0}}),
        );
        // 4. control_status after external writer releases -> clears lease_taken automatically.
        client.push_reply("control_status", json!({"writer": null}));

        let options = RunOptions::default();
        let mut session = Session::begin(
            &mut client,
            None,
            StackWatch::new(dir.path().join("stack.toml")),
            &options,
            0,
            Arc::new(EventSignals::default()),
            Arc::new(LeaseHeartbeat::default()),
        )
        .await;
        let steps = crate::step::parse_mission_str(r#"[{"do": "wait", "seconds": 1}]"#).unwrap();
        let mut goal =
            crate::arbiter::mission_to_active_goal("script-flight", 2, "sha", &steps).unwrap();
        goal.script_id = Some("s1".into());
        goal.order_id = Some("o1".into());
        session.state.goals.push(goal);

        let snap = crate::safety::snapshot_from_values(
            &json!({"in_space": true, "solar_system_id": 30000001, "ball_id": "self", "position": [0.0, 0.0, 0.0]}),
            &json!({"internal": 150.0, "external": 100.0, "overheat_at": 500.0}),
            &json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 1000.0, "hull_damage": 0.0}),
            &json!({"ships": []}),
            &SafetyLimits::default(),
        );
        let world = ArbiterWorld {
            tick: 1,
            now_ms: 0,
            snap,
            ws: ghost_world::safety_filter::WorldState::default(),
            chain_state: ghost_world::safety_filter::ChainState::Open {
                contact: ghost_world::safety_filter::SafetyContact::Cover,
                plan: None,
                reason: "test".into(),
            },
            industry: HashMap::new(),
            fitted_leap_id: None,
            fitted_weapon_id: None,
            fitted_weapon_range_m: 0.0,
            fitted_weapon_aimed: false,
            has_cast_gear: false,
            craft_held_reason: None,
            ship_is_busy: false,
            active_duel_assessment: None,
            active_feral_fight: None,
            feral_must_escape: false,
        };

        // Restart collision with predecessor "gmind-daemon": fails claim, keeps mission, owner_held stays false.
        assert!(!session.claim_lease(&world).await);
        assert!(!session.state.owner_held);
        assert_eq!(session.state.goals.len(), 1);

        // External writer ("gmind-cli") takes lease: sets owner_held with lease_taken reason.
        assert!(!session.claim_lease(&world).await);
        assert!(session.state.owner_held);
        assert!(
            session
                .state
                .owner_held_reason
                .as_deref()
                .is_some_and(|r| r.starts_with("lease_taken"))
        );

        // While external writer still holds lease, maybe_clear_lease_taken_hold keeps owner_held.
        session.maybe_clear_lease_taken_hold().await;
        assert!(session.state.owner_held);

        // Once external writer releases lease, maybe_clear_lease_taken_hold clears owner_held even while idle.
        session.maybe_clear_lease_taken_hold().await;
        assert!(!session.state.owner_held);

        // Manual takeover (flown_by_hand) must NOT clear automatically when lease is reclaimed.
        assert!(session.state.set_owner_held("flown_by_hand"));
        assert!(session.claim_lease(&world).await);
        assert!(session.state.owner_held);
        assert_eq!(session.state.owner_held_reason.as_deref(), Some("flown_by_hand"));
    }

    #[tokio::test(start_paused = true)]
    async fn auto_respawn_wait_and_idle_hand_back_release_daemon_lease() {
        let dir = tempfile::tempdir().unwrap();
        let control_path = dir.path().join("daemon.control.json");
        let status_path = dir.path().join("daemon.status.json");
        let mut client = gmind_client::MockClient::new();
        client.set_holds_lease(true);
        let options = RunOptions {
            control_file: Some(control_path.clone()),
            ..RunOptions::default()
        };
        let cfg = DaemonConfig {
            stack_file: dir.path().join("stack.toml"),
            control_file: control_path.clone(),
            status_file: status_path,
            atlas_path: None,
            overlay_path: None,
            duel_policy_path: None,
            shields_path: None,
            auto_update_fetcher: None,
            hooks: Vec::new(),
            detour_hook: None,
            render_off: false,
            tick_interval: Duration::from_millis(10),
            max_ticks: 1,
        };
        let mut session = Session::begin(
            &mut client,
            Some(&cfg),
            StackWatch::new(cfg.stack_file.clone()),
            &options,
            0,
            Arc::new(EventSignals::default()),
            Arc::new(LeaseHeartbeat::default()),
        )
        .await;

        // 1. enter_auto_respawn_wait releases a held daemon lease immediately and emits
        //    activity_changed with class "no_ship" (never "waiting" / "safety_intervention").
        let log_path = dir.path().join("respawn.ndjson");
        let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-daemon").unwrap();
        session.options.log = Some(sink);
        assert!(session.client.holds_lease());
        session.enter_auto_respawn_wait().await;
        assert!(!session.client.holds_lease(), "auto_respawn_wait must release the writer lease");
        assert_eq!(session.status.last_event.as_deref(), Some("auto_respawn_wait"));
        if let Some(log) = session.options.log.take() {
            log.flush();
        }
        let log_text = std::fs::read_to_string(&log_path).unwrap_or_default();
        let activity_records: Vec<Value> = log_text
            .lines()
            .filter_map(|l| serde_json::from_str::<Value>(l).ok())
            .filter(|v| v["kind"] == "operation" && v["name"] == "activity_changed")
            .collect();
        assert!(
            activity_records.iter().any(|r| {
                r["payload"]["class"] == "no_ship"
                    && r["payload"].get("reason").is_none()
                    && r["payload"].get("goal_id").is_none()
            }),
            "enter_auto_respawn_wait must emit activity_changed class=no_ship without reason or goal_id: {activity_records:?}"
        );

        // 2. hand-back releases an idle daemon-held lease when no foreground work exists.
        session.client.set_holds_lease(true);
        std::fs::write(&control_path, r#"{"action":"hand_back","reason":"test"}"#).unwrap();
        // Run just the hand_back block by checking step_once? Use helper logic via observe returning None.
        let _ = session.step_once().await;
        assert!(!session.client.holds_lease(), "idle hand-back must release daemon-held lease");
    }
}

/// Pure predicate for `DaemonStatus::at_rest`: true only when the ship is safely parked (in shade,
/// docked, or behind a raised Displacement Shield), speed < 1 m/s, not escaping or charging a cast,
/// with no aggressors/locks and no active flight order.
pub(crate) fn compute_daemon_at_rest(
    escaping: bool,
    speed_mps: f64,
    cast_charging: bool,
    under_threat: bool,
    flight_active: bool,
    safe_parked: bool,
) -> bool {
    !escaping
        && speed_mps.is_finite()
        && speed_mps < 1.0
        && !cast_charging
        && !under_threat
        && !flight_active
        && safe_parked
}

/// Pure selector for overlay-driven `P0:opportunistic_attack`: picks the best qualifying solo
/// on-grid player target who passes ROE (`never_attack`, friends/tribe, `opportunistic_min_hours`,
/// unshielded, `avoid_systems`) and `duel_policy` good odds. Returns `None` if `opportunistic_attack`
/// is disabled, more than one non-friend player is on grid, or no player qualifies.
fn pick_opportunistic_target(
    snap: &SafetySnapshot,
    overlay: &crate::overlay::LocalOverlay,
    policy: &crate::duel::DuelPolicy,
    self_character_id: Option<u64>,
    at_ms: u64,
) -> Option<(u64, String, f64)> {
    if !overlay.opportunistic_attack || overlay.avoid_systems.contains(&snap.solar_system_id) {
        return None;
    }
    let hull_frac = if snap.hull_hp > 0.0 {
        ((snap.hull_hp - snap.hull_damage) / snap.hull_hp).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let mut strangers = 0usize;
    let mut best: Option<(f64, f64, f64, u64, String)> = None;
    for ship in &snap.all_players {
        let Some(pid) = ship.pilot_id else {
            strangers += 1;
            continue;
        };
        if self_character_id == Some(pid) || ship.friend || ship.tribe_member {
            continue;
        }
        strangers += 1;
        if overlay.is_never_attack(pid) {
            continue;
        }
        let baby_flag = overlay.pilot_is_baby.get(&pid.to_string()).copied();
        if baby_flag == Some(true) {
            continue;
        }
        if (overlay.opportunistic_require_known_adult || !overlay.pilot_is_baby.is_empty())
            && baby_flag != Some(false)
        {
            continue;
        }
        if let Some(min_h) = overlay.opportunistic_min_hours.filter(|&h| h > 0.0) {
            let hours = overlay.pilot_hours.get(&pid.to_string()).copied();
            if !hours.is_some_and(|h| h >= min_h) {
                continue;
            }
        }
        let Ok((way, _)) = policy.attack(at_ms, &ship.ship_name, &ship.name, ship.distance_m) else {
            continue;
        };
        if hull_frac <= way.retreat_hp_frac {
            continue;
        }
        let max_loss = way.dies.iter().copied().fold(0.0_f64, f64::max);
        let min_win = way.kills.iter().copied().fold(1.0_f64, f64::min);
        let better = best.as_ref().is_none_or(|(bl, bw, br, _, _)| {
            (max_loss, -min_win, ship.distance_m) < (*bl, -*bw, *br)
        });
        if better {
            best = Some((max_loss, min_win, ship.distance_m, pid, ship.ship_name.clone()));
        }
    }
    if strangers > 1 {
        return None;
    }
    best.map(|(_, _, range_m, pid, ship_name)| (pid, ship_name, range_m))
}

/// The goal ids of some orders of the daemon's own.
const PARKING: &str = "P1:park";
const HOLDING: &str = "P1:hold";
const SHIELDING: &str = "P1:shield";
const DROPPING: &str = "P1:drop";
/// What the ids of the orders that loot a kill begin with. The ball id of the kill follows, so that each is held back by
/// itself after a refusal.
const LOOTING: &str = "P1:loot:";
/// What a kill leaves may take so long to show. Where nothing lies later than that, there is nothing.
const SHOWS_WITHIN: Duration = Duration::from_secs(60);
const CHISTA_OFFLINE: &str = "P1:chista";
/// How long after it was switched on the loop looks for the gun at every tick until it is online. The game takes one to
/// two seconds.
const GUN_SHOWS: Duration = Duration::from_secs(10);
/// How long after a change to the fit a mission that ends behind the shield waits to see that the shield stays up. The game
/// stops one that lacks power 5 s after the change, and the loop looks at the modules every 5 s.
const SHIELD_SETTLES: Duration = Duration::from_secs(12);
/// How far back the loop looks for the game's message that the shield was stopped. A step can keep it for minutes.
const SHIELD_STOP_TOLD: Duration = Duration::from_secs(600);

/// Whether the shield is up at the end of a mission. `None` until that is known.
fn shield_holds(polls: &StaggeredPollCache, fit_changed: Option<Instant>) -> Option<bool> {
    let is_up = polls.cached_abilities().map(shield::is_up)?;
    let settles = fit_changed.is_some_and(|at| at.elapsed() < SHIELD_SETTLES);
    (!is_up || !settles).then_some(is_up)
}
/// Consecutive looks that omit a ship a drill broke off from after which it counts as gone.
const LEFT_MISSING_LOOKS: u8 = 3;

/// Runs the daemon on `client` until it is asked to stop or to hand over, or loses the connection or the lease.
///
/// Orders that change the hold go out on connections beside `client`. Where the game takes no more of them they go out on
/// `client`, and the daemon sees nothing until they are answered, or, while a step has `client`, wait for the end of that.
pub async fn run_arbiter_daemon_session(
    client: &mut impl GhostClient,
    config: &DaemonConfig,
    options: &RunOptions,
    reconnects: u64,
    signals: Arc<EventSignals>,
    heartbeat: Arc<LeaseHeartbeat>,
) -> Result<DaemonReport> {
    let beats = Arc::clone(&heartbeat);
    let owner = async {
        let stack = StackWatch::new(config.stack_file.clone());
        let mut session = gmind_spec::run_options::on_heap(|| {
            Session::begin(client, Some(config), stack, options, reconnects, signals, heartbeat)
        })
        .await;
        let res = gmind_spec::run_options::on_heap(|| session.run()).await;
        session.options.drain_pending_beam_stops(session.client).await;
        session.options.drain_pending_weapon_stops(session.client).await;
        res
    };
    beats.beat_while(owner).await
}

/// Flies missions without the daemon until none is left, and tells what has come of them. `stack` changes them as its
/// file changes. The caller has claimed the writer lease, and keeps it until this is over.
pub(crate) async fn fly(
    client: &mut impl GhostClient,
    goals: Vec<ActiveGoal>,
    stack: StackWatch,
    options: &RunOptions,
) -> Result<Outcome> {
    anyhow::ensure!(client.holds_lease(), "the writer lease is not held");
    let (signals, heartbeat) = (options.signals.clone().unwrap_or_default(), Arc::clone(&options.heartbeat));
    let mut session = Session::begin(client, None, stack, options, 0, signals, heartbeat).await;
    session.state.goals = goals;
    let ended = Box::pin(session.run()).await;
    session.options.drain_pending_beam_stops(session.client).await;
    session.options.drain_pending_weapon_stops(session.client).await;
    if session.state.goals.is_empty() && session.outcome.as_ref().is_some_and(|outcome| outcome.failed.is_empty()) {
        // The missions are done, but the ship may not be out of danger.
        ended.as_ref().map_err(|error| anyhow::anyhow!("{error:#}"))?;
    }
    let why = match ended {
        Ok(ended) => ended.stop_reason.unwrap_or_else(|| CALLED_OFF.into()),
        Err(error) => format!("{error:#}"),
    };
    session.give_up_all(&why);
    let mut outcome = session.outcome.unwrap_or_default();
    outcome.escapes = session.status.guard_escapes;
    Ok(outcome)
}




struct Session<'a, G: GhostClient> {
    operations: Operations,
    client: &'a mut G,
    /// The daemon's files, hooks and duties. Other flights have none.
    daemon: Option<&'a DaemonConfig>,
    tick_interval: Duration,
    /// What the goals, the escape and all steps are run with: what the caller gives, and what the overlay says now. The
    /// log is in here.
    options: RunOptions,
    /// What the caller allows, before the overlay tightens it.
    limits: SafetyLimits,
    signals: Arc<EventSignals>,
    heartbeat: Arc<LeaseHeartbeat>,
    started: Instant,
    ticks: u64,
    status: DaemonStatus,
    logged: Logged,

    duel_policy_path: Option<PathBuf>,
    duel_policy_written: Option<SystemTime>,
    /// Shared static `landmarks.json` path (beside `overlay.toml` or `atlas.json`) and last loaded mtime.
    landmarks_path: Option<PathBuf>,
    landmarks_written: Option<SystemTime>,
    /// Raw `DuelPolicy` loaded from disk before ship/fit identity verification.
    loaded_duel_policy: Option<Arc<DuelPolicy>>,
    /// Deduplication key for `duel_policy_mismatch` decision logs.
    duel_mismatch_key: Option<String>,
    /// When `claim_lease` first saw `control_draining`, plus timestamps of the last `client_stuck`
    /// alert (re-emitted every 30 s after 60 s) and last recovery probe (every ~15 s while stuck).
    lease_draining_since: Option<Instant>,
    lease_draining_last_alert: Option<Instant>,
    lease_draining_last_probe: Option<Instant>,

    state: ArbiterState,
    stack: StackWatch,
    failures: HashMap<String, GoalFailure>,
    /// What has come of the missions. The daemon tells its log only.
    outcome: Option<Outcome>,
    /// The goals that got nothing done beside the last step, because the game refused their order or a connection for it.
    refused_beside: HashSet<String>,
    /// The order that goes on beside the loop.
    under_way: Rc<RefCell<Option<UnderWay>>>,
    /// Whether a step has waited for the answer to it since the last orders went out.
    step_waits: bool,
    /// Why the ship is to find shade.
    seek_shade: Option<String>,
    /// Set when a `P1:park` escape cast fails during switch-pause securing so securing does not
    /// spin retrying refused casts without known shade.
    switch_park_cast_failed: bool,
    /// Cross-platform atomic-file IPC spool for separate `gmind run` script processes.
    script_ipc: Option<crate::script_ipc::ScriptIpcPaths>,

    atlas: Atlas,
    polls: StaggeredPollCache,
    last_stagger_at: Option<Instant>,
    woke_early_for_script: bool,
    script_wake_budget: ScriptWakeBudget,
    contacts: ContactTracker,
    lens_tracker: InFightLensTracker,
    sheet_tracker: CharacterSheetTracker,
    last_space_pos: Option<(u64, [f64; 3])>,
    /// Set when `solar_system_id` switches while `get_ship_state` still carries the previous
    /// system's position vector (observed for ~3 s after inter-system casts); clears once the
    /// position moves at least 1 km in the new system so stale coordinates never trigger a false
    /// star-heat escape or `loss_forecast`.
    stale_sys_pos: Option<(u64, [f64; 3])>,
    position_forecast_active: bool,
    sheet_seen: Option<Instant>,
    nest_seen: Option<Instant>,
    respawn_seen: Option<Instant>,
    overview_tick: u64,
    grid_look: GridLookTracker,
    opportunities: OpportunityTracker,
    /// The kills that are still to be looted.
    kills: Vec<KillToLoot>,
    /// Whether the client is still to be told not to draw the game world.
    stops_drawing: bool,

    ship: Aboard,
    /// A connection of its own for fight-back's looks at the ship it shoots at between the ticks, while it fights.
    fight_link: Option<G::Beside>,
    /// The attacker of the fight, the number from 0 to 1 by which it drew the strategy of the pilot's moves, and whether
    /// the helm could not fly that strategy, so that the fight goes on by the rules without moves.
    fight_draw: Option<(String, f64, bool)>,
    /// The helm by which the ship moves while it fights by a pilot's strategy, with the moves that it flies and a connection
    /// of its own for its orders, so that no order waits behind the questions of a tick during a Leap.
    fight_helm: Option<(FightMoves, Helm, G::Beside)>,
    /// The ship, by ball id, that the last step spars with, or has until the last look.
    spars_with: Option<String>,
    /// Consecutive looks that omitted `state.breaks_off_from`.
    left_missing: u8,
    was_powered: bool,
    /// Where the last guided flight goes, and whether it goes around things.
    ordered_flight: Option<(Vec3, bool)>,
    /// Target of the last raw script `fly_to` call, kept across gaps between script steps while
    /// the ship is still flying toward it so the safety filter compares continuing vs turning back.
    script_fly_target: Option<Vec3>,
    /// Active waypoint polyline planned through `detour_hook` for a sublight shade escape inside
    /// an enclosing structure.
    escape_route: Option<EscapeRoute>,
    /// Cached enclosing-structure collision surroundings reused across shade candidates in an
    /// escape so subsequent queries do not repeat rate-limited geometry sweeps.
    escape_surroundings: Option<crate::exec::route::CachedSurroundings>,
    /// Last live `ship_item_id` seen on an in-space or docked tick, used to detect unexpected hull
    /// replacement across a death/respawn so dead-ship orders never run on a new hull.
    last_live_ship_item_id: Option<u64>,
    /// Cached physical enclosing-structure check `(solar_system_id, pos, checked_at, inside)` so
    /// ships inside a Creche never fire a multi-km Company Leap into walls even on steps like
    /// `install_exterior` or `dock`.
    enclosing_structure: Option<(u64, Vec3, Instant, bool)>,
    /// Whether the ship was flown under the lease held now. The game ends such a flight with the lease.
    flown: bool,

    escape: EscapeMode,
    cast_plotted: bool,
    /// When `true`, check `get_cast_status` before starting any mission step and abort any
    /// unowned plotted/charging cast (set at startup/reconnect and whenever a mission is
    /// cancelled, replaced, removed, or fails mid-cast).
    check_orphan_cast: bool,
    /// True when `check_orphan_cast` was triggered by a mission cancel/removal/failure (so the
    /// check runs even when no goals remain on the stack).
    orphan_cast_from_cancel: bool,
    /// When the daemon first began waiting on an unabortable in-flight orphan cast (bounded at
    /// 60 s so a stale post-disconnect `formation` phase cannot wedge the daemon forever).
    orphan_cast_wait_since: Option<Instant>,
    /// The body in whose shade the escape under way is to end.
    escape_occluder: Option<String>,
    /// The bodies that the last escapes ended at, and where others were met, for the next one to go elsewhere.
    recent_escape_occluders: Vec<(String, Instant)>,
    recent_contacts: Vec<(Vec3, Instant)>,
    dodge: crate::exec::dodge::DodgeOverlay,
    dodge_fast_tick: bool,
    auto_update: AutoUpdateWatch,
    auto_respawn: crate::exec::shell::AutoRespawn,
    session_state: crate::exec::shell::SessionStateTracker,
    craft_checked: HashSet<(String, usize)>,
    cast_checked: HashSet<(String, usize)>,
    heat_checked: HashSet<(String, usize)>,
    stale_heat_triggered: bool,
    hold_stuck: HoldStuckTracker,
    step_mismatch: StepMismatchTracker,
    /// Cached `see("ship")` payload from the latest observe tick, served during active steps,
    /// escape casts, and respawn/loading waits so read-only `see("ship")` calls never time out.
    last_see_ship: Option<Value>,
    /// Timer 1 check-in runtime state (boxed to keep `Session` stack frames compact in debug builds).
    check_in: Box<crate::check_in::CheckInRuntime>,
    /// True after a disconnect/reconnect until the first live in-space `list_modules` poll checks
    /// and restores any pre-drop online modules that came back offline.
    rejoin_modules_pending: bool,
    /// True after a disconnect/reconnect until the ship stops coasting and raises its Displacement
    /// Shield (or confirms no shield raise is needed/safe) ahead of resuming missions.
    rejoin_shield_pending: bool,
    /// Compiled cache of mission-supplied `on_stranger` / `on_escape` Python policy functions.
    policy_cache: HashMap<(String, String, String), CompiledPolicyFn>,
    /// True on this tick when the active mission's `on_escape` policy chose `stay`, suppressing
    /// built-in escape and step-level thermal/danger cuts until the function says otherwise.
    policy_override_escape: bool,
    /// True on this tick when the active mission's `on_stranger` policy chose `stay` or `fight`,
    /// suppressing built-in stranger/combat step cuts while keeping thermal checks active.
    policy_suppress_stranger_escape: bool,
    /// Active script's last `on_stranger` / `on_escape` policy, held while that script keeps its
    /// `script_claim` so a step finishing, aborting, or failing cannot drop the rule between steps.
    script_policy_goal: Option<(String, ActiveGoal)>,
    /// Last logged `(goal_id, event, decision)` tuple to keep policy decision logs deduplicated.
    last_policy_log: Option<(String, String, String)>,
    /// When a step last changed the fit or switched a module, after which the game may stop the shield for lack of power.
    fit_changed: Option<Instant>,
    /// What the game said when it stopped the Displacement Shield by itself, until a step has raised or lowered it since.
    shield_stopped: Option<String>,
    /// Last observed `(shell_points, shell_points_cap, in_shade_or_cool, heat_triggered)` used as
    /// fallback when flushing a pending `flight_shell_injuries` comparison row on disconnect or
    /// shutdown.
    last_shell_status: (f64, f64, bool, bool),
}

/// Non-blocking waypoint route followed across daemon ticks during a sublight shade escape inside
/// an enclosing structure.
struct EscapeRoute {
    target: Vec3,
    waypoints: std::collections::VecDeque<Turn>,
    current: Option<Turn>,
    replans: u8,
}

impl EscapeRoute {
    /// How far it is from `here` along the points that are left.
    fn left_m(&self, here: Vec3) -> f64 {
        let points = self.current.iter().chain(&self.waypoints).map(|turn| turn.point);
        points.fold((0.0, here), |(left_m, at), point| (left_m + norm(sub(point, at)), point)).0
    }
}

/// Seconds a movement step may remain parked (< 1.0 m/s) with no valid wait before emitting
/// `decision/step_mismatch`.
const STEP_MISMATCH_PARKED_S: f64 = 25.0;
/// Minimum ship speed (m/s) that counts as moving and clears an active parked mismatch episode.
const STEP_MISMATCH_MOVING_MPS: f64 = 1.0;

/// Expected-state monitor for active mission steps. Emits `decision/step_mismatch` once per
/// mismatch episode (and again only after the expected state is satisfied in between).
#[derive(Default)]
pub(crate) struct StepMismatchTracker {
    key: Option<(String, usize, &'static str)>,
    parked_since: Option<Instant>,
    parked_emitted: bool,
    beam_emitted: bool,
}

fn active_delegated_step(goal: &ActiveGoal) -> Option<(usize, &Step)> {
    let idx = goal.steps_done();
    let kind = goal.steps().get(idx)?;
    match kind {
        GoalKind::DelegatedStep { step, completed: false, .. } => Some((idx, step.as_ref())),
        _ => None,
    }
}

fn step_expects_movement(step: &Step, shaded: bool, creche_stage: Option<&str>) -> bool {
    match step {
        Step::Flight(FlightTo::Shade { .. }) => !shaded,
        Step::Flight(FlightTo::Dock { .. }) => false,
        Step::Flight(_) | Step::Jump { .. } => true,
        Step::CrecheExit { .. } => creche_stage == Some("leave"),
        _ => false,
    }
}

fn has_online_thruster(modules: Option<&Value>) -> Option<bool> {
    let arr = modules
        .and_then(|v| v["modules"].as_array())
        .filter(|arr| !arr.is_empty())?;
    let online = arr.iter().any(|m| {
        let ty = m["type_name"].as_str().or_else(|| m["name"].as_str()).unwrap_or("");
        let grp = m["group_name"].as_str().unwrap_or("");
        let is_thruster = ty.eq_ignore_ascii_case("Thruster")
            || (grp.eq_ignore_ascii_case("Propulsion") && ty.to_ascii_lowercase().contains("thruster"));
        is_thruster && m["online"].as_bool().unwrap_or(true)
    });
    Some(online)
}

fn has_online_mining_beam(modules: Option<&Value>) -> Option<bool> {
    let arr = modules
        .and_then(|v| v["modules"].as_array())
        .filter(|arr| !arr.is_empty())?;
    let has = ghost_world::wire::parse_fitted_modules(&json!({"modules": arr}))
        .laser_module_id
        .is_some()
        || arr.iter().any(|m| {
            let grp = m["group_name"].as_str().unwrap_or("").to_ascii_lowercase();
            grp.contains("mining") && m["online"].as_bool().unwrap_or(true)
        });
    Some(has)
}

fn diagnose_parked_reason(
    docked: bool,
    shield_up: bool,
    flown_by_hand: bool,
    ship_powered: Option<bool>,
    max_speed_mps: Option<f64>,
    modules: Option<&Value>,
    last_error: Option<&str>,
) -> &'static str {
    if docked {
        "docked"
    } else if shield_up {
        "shield up"
    } else if flown_by_hand {
        "flown by hand"
    } else if ship_powered == Some(false) {
        "power off"
    } else if has_online_thruster(modules) == Some(false) {
        "no thruster online"
    } else if max_speed_mps.is_some_and(|m| m <= 0.5) {
        "max speed 0"
    } else if last_error.is_some() {
        "stopped after step error"
    } else {
        "parked with no movement"
    }
}

impl StepMismatchTracker {
    fn reset_if_changed(&mut self, goal_id: &str, step_idx: usize, do_kind: &'static str) {
        let same = self
            .key
            .as_ref()
            .is_some_and(|(id, idx, kind)| id == goal_id && *idx == step_idx && *kind == do_kind);
        if !same {
            self.key = Some((goal_id.to_owned(), step_idx, do_kind));
            self.parked_since = None;
            self.parked_emitted = false;
            self.beam_emitted = false;
        }
    }

    pub(crate) fn clear(&mut self) {
        self.key = None;
        self.parked_since = None;
        self.parked_emitted = false;
        self.beam_emitted = false;
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn observe(
        &mut self,
        goal: &ActiveGoal,
        in_space: bool,
        speed_mps: f64,
        max_speed_mps: Option<f64>,
        shaded: bool,
        docked: bool,
        shield_up: bool,
        flown_by_hand: bool,
        ship_powered: Option<bool>,
        valid_wait: bool,
        creche_stage: Option<&str>,
        modules: Option<&Value>,
        last_error: Option<&str>,
        now: Instant,
    ) -> Option<Value> {
        let Some((step_idx, step)) = active_delegated_step(goal) else {
            self.clear();
            return None;
        };
        let do_kind = step.kind();
        self.reset_if_changed(&goal.id, step_idx, do_kind);

        if matches!(step, Step::Harvest { .. } | Step::Extract { .. }) {
            if !in_space || docked || valid_wait {
                return None;
            }
            match has_online_mining_beam(modules) {
                Some(true) => {
                    self.beam_emitted = false;
                    return None;
                }
                Some(false) if !self.beam_emitted => {
                    self.beam_emitted = true;
                    return Some(json!({
                        "goal_id": goal.id,
                        "step": step_idx,
                        "do": do_kind,
                        "expected": "beam_online",
                        "seen": "no_beam_online",
                        "for_s": 0.0,
                        "reason": "no mining beam online",
                        "last_error": last_error,
                    }));
                }
                _ => return None,
            }
        }

        if !step_expects_movement(step, shaded, creche_stage) {
            self.parked_since = None;
            return None;
        }
        if !in_space || valid_wait {
            self.parked_since = None;
            return None;
        }
        if speed_mps >= STEP_MISMATCH_MOVING_MPS {
            self.parked_since = None;
            self.parked_emitted = false;
            return None;
        }
        let since = *self.parked_since.get_or_insert(now);
        let for_s = now.saturating_duration_since(since).as_secs_f64();
        if self.parked_emitted || for_s < STEP_MISMATCH_PARKED_S {
            return None;
        }
        self.parked_emitted = true;
        let reason = diagnose_parked_reason(
            docked,
            shield_up,
            flown_by_hand,
            ship_powered,
            max_speed_mps,
            modules,
            last_error,
        );
        Some(json!({
            "goal_id": goal.id,
            "step": step_idx,
            "do": do_kind,
            "expected": "moving",
            "seen": "parked",
            "for_s": (for_s * 10.0).round() / 10.0,
            "reason": reason,
            "last_error": last_error,
        }))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn observe_beside(
        &mut self,
        goal: &ActiveGoal,
        fw: &crate::telemetry::FlightWatch,
        now_ms: u64,
        sunlit_k: f64,
        operations_waiting: bool,
        cloaked: bool,
        owner_held: bool,
        modules: Option<&Value>,
        last_error: Option<&str>,
        now: Instant,
    ) -> Option<Value> {
        let speed_mps = fw.speed_mps?;
        // Skip advancing the parked clock when no fresh get_ship_state arrived recently (for
        // example while an external collision detour hook or slow RPC is solving).
        if fw.last_ship_poll_ms == 0 || now_ms.saturating_sub(fw.last_ship_poll_ms) > 5_000 {
            return None;
        }
        let cast_busy = now_ms < fw.cast_busy_until_ms;
        let valid_wait = operations_waiting || cloaked || owner_held || cast_busy || fw.planned_wait_active;
        let shaded = fw.external_k.is_some_and(|k| k < sunlit_k);
        self.observe(
            goal,
            fw.in_space,
            speed_mps,
            fw.max_speed_mps,
            shaded,
            fw.docked,
            fw.shield_up,
            false,
            None,
            valid_wait,
            fw.creche_stage.as_deref(),
            modules,
            last_error,
            now,
        )
    }
}

/// How often a daemon writes a compact `grid_look` summary to `watch.ndjson` even when no players enter or leave.
const GRID_LOOK_INTERVAL: Duration = Duration::from_secs(60);
/// Distance (m) beyond which a prior scan at a spot no longer counts as having scanned the current grid.
const GRID_SCAN_VALID_M: f64 = 50_000.0;

/// Tracks when to emit `grid_look` decisions (every 60 s, on player enter/leave, system change, or scan completion).
#[derive(Default)]
struct GridLookTracker {
    last_logged: Option<Instant>,
    last_pilots: BTreeSet<u64>,
    last_system: Option<u64>,
    last_scanned_at: Option<(u64, Vec3)>,
    last_emitted_scanned: bool,
}

impl GridLookTracker {
    fn clear_scan(&mut self) {
        self.last_scanned_at = None;
    }

    fn note_scan(&mut self, system: u64, pos: Option<Vec3>) {
        if system != 0
            && let Some(pos) = pos
        {
            self.last_scanned_at = Some((system, pos));
        }
    }

    fn maybe_record(&mut self, snap: &SafetySnapshot, self_character_id: Option<u64>, now: Instant) -> Option<Value> {
        if !snap.in_space || snap.solar_system_id == 0 {
            return None;
        }
        let pos = snap.position?;
        if let Some((scan_sys, scan_pos)) = self.last_scanned_at
            && (scan_sys != snap.solar_system_id || norm(sub(pos, scan_pos)) > GRID_SCAN_VALID_M)
        {
            self.last_scanned_at = None;
        }
        let scanned = self.last_scanned_at.is_some();

        let mut seen_balls: HashSet<&str> = HashSet::new();
        let mut contacts: Vec<(f64, u64, String, f64)> = Vec::new();
        for ship in snap.all_players.iter().chain(&snap.friends).chain(&snap.aggressors) {
            if ship.npc || ship.empty_hull {
                continue;
            }
            let Some(pid) = ship.pilot_id.filter(|&id| id != 0 && Some(id) != self_character_id) else {
                continue;
            };
            if !ship.ball_id.is_empty() && !seen_balls.insert(ship.ball_id.as_str()) {
                continue;
            }
            let ship_label = if !ship.type_name.is_empty() {
                ship.type_name.clone()
            } else {
                ship.ship_name.clone()
            };
            let distance_m = if ship.distance_m.is_finite() { ship.distance_m } else { 0.0 };
            let speed = if ship.speed_mps.is_finite() { ship.speed_mps } else { 0.0 };
            contacts.push((distance_m, pid, ship_label, speed));
        }
        contacts.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let current_pilots: BTreeSet<u64> = contacts.iter().map(|(_, pid, _, _)| *pid).collect();

        let system_changed = self.last_system != Some(snap.solar_system_id);
        let players_changed = current_pilots != self.last_pilots;
        let newly_scanned = scanned && !self.last_emitted_scanned;
        let interval_due = self.last_logged.is_none_or(|at| now.saturating_duration_since(at) >= GRID_LOOK_INTERVAL);
        if !interval_due && !players_changed && !system_changed && !newly_scanned {
            return None;
        }

        self.last_logged = Some(now);
        self.last_pilots = current_pilots;
        self.last_system = Some(snap.solar_system_id);
        self.last_emitted_scanned = scanned;
        let ships: Vec<Value> = contacts
            .into_iter()
            .map(|(distance_m, pilot_id, ship, speed)| {
                json!({
                    "pilot_id": pilot_id,
                    "ship": ship,
                    "distance_m": distance_m,
                    "speed": speed,
                })
            })
            .collect();
        Some(json!({
            "system": snap.solar_system_id,
            "x": pos[0],
            "y": pos[1],
            "z": pos[2],
            "scanned": scanned,
            "ships": ships,
        }))
    }
}

/// Minimum interval before re-announcing the same still-present qualifying target opportunity.
const OPPORTUNITY_REPEAT_INTERVAL: Duration = Duration::from_secs(120);

/// Tracks valid unshielded good-odds player targets in view so the pilot/co-pilot is alerted once
/// per presence without spamming on every tick.
#[derive(Default)]
struct OpportunityTracker {
    seen: HashMap<String, (u64, Instant)>,
}

impl OpportunityTracker {
    fn clear(&mut self) {
        self.seen.clear();
    }

    #[allow(clippy::too_many_arguments)]
    fn observe(
        &mut self,
        snap: &SafetySnapshot,
        limits: &SafetyLimits,
        policy: Option<&DuelPolicy>,
        overlay: &crate::overlay::LocalOverlay,
        active_pilot: Option<u64>,
        in_duel: bool,
        now_ms: u64,
        now: Instant,
    ) -> Vec<(Value, String)> {
        if !snap.in_space
            || snap.solar_system_id == 0
            || snap.danger.is_some()
            || !snap.stronger.is_empty()
            || overlay.avoid_systems.contains(&snap.solar_system_id)
        {
            self.seen.clear();
            return Vec::new();
        }
        let Some(policy) = policy else {
            self.seen.clear();
            return Vec::new();
        };
        let hull_frac = if snap.hull_hp > 0.0 {
            ((snap.hull_hp - snap.hull_damage) / snap.hull_hp).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let non_friend_players: Vec<&crate::safety::NearbyShipSummary> = snap
            .all_players
            .iter()
            .filter(|ship| {
                !ship.npc
                    && !ship.empty_hull
                    && !ship.friend
                    && !ship.tribe_member
                    && ship.pilot_id != limits.self_character_id
                    && snap.ship_ball_id.as_deref() != Some(ship.ball_id.as_str())
            })
            .collect();
        let total_non_friends = non_friend_players.len();
        let mut qualifying_balls: HashSet<String> = HashSet::new();
        let mut out: Vec<(Value, String)> = Vec::new();
        for ship in non_friend_players {
            let Some(pid) = ship.pilot_id.filter(|&id| id != 0) else {
                continue;
            };
            if ship.ball_id.is_empty()
                || !ship.distance_m.is_finite()
                || limits.is_partner(ship)
                || overlay.is_never_attack(pid)
                || (!ship.name.is_empty()
                    && limits
                        .avoid_pilots
                        .iter()
                        .any(|avoid| avoid.eq_ignore_ascii_case(&ship.name)))
                || ship.is_shielded_non_aggressor()
                || active_pilot == Some(pid)
                || (in_duel && ship.attacking_me)
            {
                continue;
            }
            let Ok((opening, _lines)) = policy.attack(now_ms, &ship.ship_name, &ship.name, ship.distance_m) else {
                continue;
            };
            if hull_frac <= opening.retreat_hp_frac {
                continue;
            }
            qualifying_balls.insert(ship.ball_id.clone());
            let already_fresh = self.seen.get(&ship.ball_id).is_some_and(|&(sys, at)| {
                sys == snap.solar_system_id && now.saturating_duration_since(at) < OPPORTUNITY_REPEAT_INTERVAL
            });
            if already_fresh {
                continue;
            }
            self.seen.insert(ship.ball_id.clone(), (snap.solar_system_id, now));
            let shield_str = ship
                .target_shield
                .as_ref()
                .map_or_else(|| "unknown".to_owned(), |r| r.summary());
            let other_players = total_non_friends.saturating_sub(1);
            let company = if other_players == 0 {
                "solo".to_owned()
            } else {
                format!("+{other_players} other player(s) in view")
            };
            let label = if !ship.name.is_empty() {
                format!("{} ({pid})", ship.name)
            } else {
                format!("pilot {pid}")
            };
            let summary = format!(
                "target opportunity: {label} in {} at {:.1} km, shield {shield_str}, {company}, way {} (hull {:.0}%)",
                ship.ship_name,
                ship.distance_m / 1_000.0,
                opening.way,
                hull_frac * 100.0
            );
            let payload = json!({
                "pilot_id": pid,
                "pilot_name": ship.name,
                "ship": ship.ship_name,
                "ball_id": ship.ball_id,
                "system_id": snap.solar_system_id,
                "distance_m": ship.distance_m.round(),
                "shield": shield_str,
                "other_players": other_players,
                "way": opening.way,
                "kills": opening.kills,
                "dies": opening.dies,
                "retreat_hp_frac": opening.retreat_hp_frac,
                "summary": summary,
            });
            out.push((payload, summary));
        }
        self.seen.retain(|ball_id, _| qualifying_balls.contains(ball_id));
        out
    }
}

/// Rolling opt-in self-update watcher state owned by a live daemon session.
#[derive(Default)]
struct AutoUpdateWatch {
    last_cfg_poll: Option<Instant>,
    cfg: Option<AutoUpdateConfig>,
    last_check: Option<Instant>,
    last_check_ms: Option<u64>,
    in_flight: Option<tokio::task::JoinHandle<Result<Option<StagedAutoUpdate>>>>,
    staged: Option<StagedAutoUpdate>,
    last_wait_reason: Option<String>,
    last_check_error: Option<String>,
    swap_spawned_at: Option<Instant>,
    swap_child: Option<std::process::Child>,
    mission_hold_logged: bool,
}

impl Drop for AutoUpdateWatch {
    fn drop(&mut self) {
        if let Some(old) = self.staged.take() {
            let _ = std::fs::remove_dir_all(&old.cleanup_dir);
        }
    }
}

#[derive(Clone, PartialEq, Eq)]
struct TripHeatLogState {
    ship_ball_id: Option<String>,
    solar_system_id: u64,
    shaded: bool,
    tau_heat_tenth: i64,
    tau_cool_tenth: i64,
    flight_off_tenth: i64,
    idle_off_tenth: i64,
    leap_off_tenth: i64,
    cast_off_tenth: i64,
    grace_hundredth: i64,
    triggered: bool,
    immune: bool,
    salves: u32,
    has_cast_gear: bool,
    shield_drop_tenth: i64,
    has_online_leap: bool,
    online_boosters: usize,
    leap_speed_int: i64,
    cruise_speed_tenth: i64,
    mass_tonnes_int: i64,
    agility_hundredth: i64,
    internal_k_int: i64,
    external_k_int: i64,
}

impl TripHeatLogState {
    fn from_snapshot(
        world: &ArbiterWorld,
        ship: &ghost_world::thermal::TripHeatShip,
        shaded: bool,
    ) -> Self {
        let q10 = |v: f64| (v * 10.0).round() as i64;
        let lp = &world.ws.ship_params;
        Self {
            ship_ball_id: world.snap.ship_ball_id.clone(),
            solar_system_id: world.snap.solar_system_id,
            shaded,
            tau_heat_tenth: q10(ship.thermal.tau_heat_s),
            tau_cool_tenth: q10(ship.thermal.tau_cool_s),
            flight_off_tenth: q10(ship.thermal.flight_offset_k),
            idle_off_tenth: q10(ship.thermal.idle_offset_k),
            leap_off_tenth: q10(ship.thermal.leap_offset_k),
            cast_off_tenth: q10(ship.thermal.cast_offset_k),
            grace_hundredth: (ship.heat_grace * 100.0).round() as i64,
            triggered: ship.heat_triggered,
            immune: ship.heat_immune,
            salves: ship.salves,
            has_cast_gear: ship.has_cast_gear,
            shield_drop_tenth: q10(ship.shield_drop_s),
            has_online_leap: lp.has_online_leap,
            online_boosters: lp.online_boosters,
            leap_speed_int: lp.leap_speed_mps.round() as i64,
            cruise_speed_tenth: q10(lp.cruise_speed_mps),
            mass_tonnes_int: (lp.mass_kg / 1_000.0).round() as i64,
            agility_hundredth: (lp.agility * 100.0).round() as i64,
            internal_k_int: ship.internal_k.round() as i64,
            external_k_int: world.snap.external_k.round() as i64,
        }
    }

    fn structural_changed(&self, other: &Self) -> bool {
        self.ship_ball_id != other.ship_ball_id
            || self.solar_system_id != other.solar_system_id
            || self.shaded != other.shaded
            || self.tau_heat_tenth != other.tau_heat_tenth
            || self.tau_cool_tenth != other.tau_cool_tenth
            || self.flight_off_tenth != other.flight_off_tenth
            || self.idle_off_tenth != other.idle_off_tenth
            || self.leap_off_tenth != other.leap_off_tenth
            || self.cast_off_tenth != other.cast_off_tenth
            || self.grace_hundredth != other.grace_hundredth
            || self.triggered != other.triggered
            || self.immune != other.immune
            || self.salves != other.salves
            || self.has_cast_gear != other.has_cast_gear
            || self.shield_drop_tenth != other.shield_drop_tenth
            || self.has_online_leap != other.has_online_leap
            || self.online_boosters != other.online_boosters
            || self.leap_speed_int != other.leap_speed_int
            || self.cruise_speed_tenth != other.cruise_speed_tenth
            || self.mass_tonnes_int != other.mass_tonnes_int
            || self.agility_hundredth != other.agility_hundredth
    }

    fn temp_changed(&self, other: &Self) -> bool {
        self.internal_k_int != other.internal_k_int || self.external_k_int != other.external_k_int
    }
}

/// Builds the ship's exact `TripHeatShip` snapshot shared across `Session::check_requirements`,
/// `see("ship")`, and the `trip_heat_ship` telemetry record so local and coordinator checks never diverge.
fn build_trip_heat_ship(world: &ArbiterWorld) -> ghost_world::thermal::TripHeatShip {
    ghost_world::thermal::TripHeatShip {
        internal_k: world.snap.internal_k,
        overheat_at_k: world.snap.overheat_at_k.max(100.0),
        heat_grace: world.snap.heat_grace,
        heat_triggered: world.snap.heat_triggered,
        heat_immune: world.snap.heat_immune,
        salve_immune_s: world.ws.salve_immune_s,
        thermal: world.ws.thermal_model(),
        salves: world.ws.thermal_salves,
        salve_duration_s: 30.0,
        shell_points: world.snap.shell_points,
        shell_points_cap: world.snap.shell_points_cap.max(1.0),
        shield_drop_s: if world.snap.cannot_move() {
            shield::DROPS_S
        } else {
            0.0
        },
        cast_settle_s: 20.0,
        cast_charge_s: 18.6,
        has_cast_gear: world.has_cast_gear,
        cast_heat_margin_k: None,
    }
}

/// What the log has already, because it is told of changes only.
struct Logged {
    mode: &'static str,
    chain: Option<String>,
    duel_gate: Option<String>,
    heat_guard: bool,
    park: bool,
    /// Whether the ship's power is off on purpose.
    power_off: bool,
    /// What an escape gets away from whose first order is still to go out.
    contact: Option<String>,
    /// Last emitted `trip_heat_ship` snapshot and timestamp.
    trip_heat_ship: Option<(Instant, TripHeatLogState)>,
    failed_orders: FailedOrders,
}

/// What holds for the ship that the pilot is aboard. Nothing of it holds for another one.
#[derive(Default)]
struct Aboard {
    system: Option<u64>,
    place: Option<Vec3>,
    hull_damage: Option<(f64, Instant)>,
    /// What [`hull_base`] keeps.
    base_hull: Option<(f64, f64)>,
    /// Whether a pilot has opened the throttle in the game's window, or a mission with a raw call. The ship then flies on,
    /// whatever window is in front.
    flown_by_hand: bool,
    /// Whether the ship has come to rest in shade, and nobody has flown it since.
    rested_in_shade: bool,
    fight: Fight,
    leap: Option<LeapUnderWay>,
    fitted: Fitted,
    machines: HashMap<String, IndustrySlot>,
    /// Raw latest `list_industry` payload (for job `seconds_left` in planned-wait check-ins).
    raw_industry: Option<Value>,
    /// Why the last look at the machines was refused.
    machines_refused: Option<String>,
    /// The tick of the last look at the machines.
    machines_tick: u64,
    /// Which of the daemon's own orders the game has refused.
    refusals: Refusals,
    /// Per-goal backoff while waiting for `WalletAddressMissing` to clear after login.
    session_loading_waits: HashMap<String, SessionLoadingWait>,
    /// Cached mission craft recipes so stock fuel printing preserves their inputs.
    recipes: RecipeCache,
    fuel: FuelWatch,
    slugs: SlugWatch,
    /// Timestamps of recent `P1:drop` jettisons (for the 5-in-5-min game rate limit).
    thrown: Vec<Instant>,
    /// When a gun was last switched for a fight that may come or for the ship's rest, and whether on, as of the last look
    /// for it.
    gun_switched: Option<(Instant, bool)>,
    /// State for autonomous feral fight-or-leave decisions and mid-fight hull-vs-kill pace tracking.
    feral_fight: FeralFightTrack,
    /// True while the ship is winning an active defensive player duel under `when_attacked = defend|fight`.
    in_duel: bool,
    /// Last logged `(shooter_ball_id, rounded_hull_damage)` for deduplicating `friendly_fire_graze` alerts.
    last_friendly_graze: Option<(String, i64)>,
    /// Stationary throttle tracker `(first_at, last_stuck_at, origin, stuck_ticks)` when
    /// throttle >= 0.1 produces zero motion (`speed < 0.25 m/s`) at the same position.
    immobile_since: Option<(Instant, Instant, Vec3, u32)>,
    /// Last timestamp a `ship_immobile` diagnostic (with `get_dock_status`) was logged.
    immobile_logged_at: Option<Instant>,
    /// Latched `(cargo_fuel_tenths_kg, docked, bay_fuel_tenths_kg)` after `P1:fuel_guard` failed
    /// on missing/incompatible fuel or loaded 0 kg, suppressing repeated lease-churning refuel
    /// retries until cargo fuel increases, dock state changes, or bay fuel rises by > 5 kg.
    fuel_guard_stalled: Option<(i64, bool, i64)>,
}

/// Tracks hull loss and kills during an autonomous feral fight so the daemon breaks off if hull
/// drops faster than ferals die, and deduplicates `fight_or_leave` announcements.
#[derive(Default)]
struct FeralFightTrack {
    start_hull_left: Option<f64>,
    seen_ids: HashSet<String>,
    killed: usize,
    /// Latched when an active feral fight breaks off above the hull floor so ticks do not
    /// oscillate back into fighting before the ship escapes the pack.
    broken_off: bool,
    logged_key: Option<String>,
}

/// The modules that the daemon itself works with.
#[derive(Default)]
struct Fitted {
    leap_id: Option<Value>,
    weapon_id: Option<Value>,
    weapon_range_m: f64,
    weapon_aimed: bool,
}

/// What the daemon has done about the fuel.
/// Cooldown after a failed fuel-resupply mission before retrying automatically.
const FUEL_RESUPPLY_RETRY_BACKOFF: Duration = Duration::from_secs(600);

#[derive(Default)]
struct FuelWatch {
    logged: Option<Instant>,
    was_below_bingo: Option<bool>,
    /// Whether it was below the reserve, and too low for the way home or a cast.
    was_low: [bool; 2],
    /// Last emitted `fuel_unsolved` stable key (material + blocker kind) so the hook fires once
    /// per distinct blocker without re-firing when fuel mass changes slightly.
    unsolved_key: Option<String>,
    /// Backoff timestamps after a failed resupply mission per material kind `[electrolysis, combustible]`.
    resupply_failed_at: [Option<Instant>; 2],
}

/// Last reported low-slug condition so `slugs_low` notifies on entry and blocker changes without spamming.
#[derive(Default)]
struct SlugWatch {
    last_status: Option<String>,
}

/// What a tick has seen, and the orders that come of it.
struct Tick {
    world: ArbiterWorld,
    /// The hull damage that is no new hit.
    base_hull: f64,
    /// Whether something has hit the ship or locked on to it since the last tick.
    is_attacked: bool,
    envelope: RiskEnvelope,
    headroom: Option<FuelHeadroom>,
    /// Whether the daemon wants the Emergency Printer for fuel.
    wants_fuel: bool,
    /// Outbound goal held for pre-departure fuel printing, refueling, or material resupply,
    /// paired with a short reason including the fuel shortfall.
    fuel_hold_goal: Option<(String, String)>,
    orders: Vec<CommandProposal>,
    /// The goals that have to wait until they may go on, each with the reason.
    held: Vec<String>,
    /// Goal IDs intentionally held by a `safety_intervention` condition on this tick
    /// (escape/combat preemption, `why_to_wait`, or `GoalTick::Held`).
    safety_held_goals: HashSet<String>,
    blocked_slots: HashSet<ResourceSlot>,
    /// Whether `hold_if_stuck` dropped a non-escape moving or casting order (such as `P1:park` or
    /// `bingo-home`), so `shield_at_rest` lowers the shield before it.
    held_own_move: bool,
    /// Whether `hold_if_stuck` dropped a P0 safety escape cast or flight order while shielded.
    held_escape_move: bool,
    /// Whether an order that takes long, or a step, has been seen through since the loop looked at the ship.
    is_out_of_date: bool,
}

/// Whether an order is the daemon's own, and not a goal's.
fn is_own(goal_id: &str) -> bool {
    ghost_world::ship_log::is_daemon_act(goal_id)
}

/// Whether a `P1:fuel_guard` refusal says cargo/dock lacks usable fuel (so retrying before cargo
/// or dock state changes can only churn the controller lease), rather than a transient error such
/// as a tripped breaker or timeout that should back off via `Refusals` and retry.
fn is_fuel_guard_resource_refusal(error: &str) -> bool {
    let low = error.to_ascii_lowercase();
    low.contains("missing_resources")
        || low.contains("not enough")
        || low.contains("incompatible")
        || low.contains("no matching")
        || low.contains("loaded 0 kg")
        || low.contains("bays full")
        || low.contains("no fuel")
}

/// How long an order of the daemon's own waits when the game has refused the last one. An escape goes on trying,
/// but for its order for power, which the game refuses as long as the generator is offline.
fn waits_for(goal_id: &str) -> RangeInclusive<Duration> {
    match goal_id {
        ESCAPE_POWER | PARKING | HOLDING | SHIELDING => Duration::ZERO..=Duration::from_secs(5),
        CHISTA_OFFLINE => Duration::from_secs(2)..=Duration::from_secs(30),
        REFINING => REFUSED_FOR,
        _ if goal_id.starts_with("P1:") => Duration::ZERO..=Duration::from_secs(60),
        _ => Duration::ZERO..=Duration::ZERO,
    }
}

/// Total cargo fuel mass (kg) reserved for upcoming `Step::CanPut` steps in `goal` before any
/// `Step::BoardShip` switches hulls (`f64::INFINITY` when `"all"` of a fuel item is slated).
fn upcoming_can_put_fuel_kg(goal: &GoalKind) -> f64 {
    fn step_fuel_kg(step: &Step) -> f64 {
        let Step::CanPut { items, .. } = step else {
            return 0.0;
        };
        let mut total = 0.0;
        for (name, amount) in items {
            if !crate::safety::StaggeredPollCache::is_cargo_fuel_item(&json!({"type_name": name})) {
                continue;
            }
            match amount {
                crate::step::CanAmount::All(_) => return f64::INFINITY,
                crate::step::CanAmount::Quantity(q) if q.is_finite() && *q > 0.0 => total += *q,
                _ => {}
            }
        }
        total
    }
    match goal {
        GoalKind::DelegatedStep { step, completed: false, .. } => step_fuel_kg(step),
        GoalKind::Sequence { steps, cursor } => {
            let mut total = 0.0f64;
            for sub in steps.get(*cursor..).into_iter().flatten() {
                if let GoalKind::DelegatedStep { step, .. } = sub
                    && matches!(step.as_ref(), Step::BoardShip { .. })
                {
                    break;
                }
                total += upcoming_can_put_fuel_kg(sub);
                if total.is_infinite() {
                    break;
                }
            }
            total
        }
        _ => 0.0,
    }
}

/// Returns an error string when any remaining step in `goal` is a flight home with no
/// destination in either the step itself or `fuel` overlay.
pub(crate) fn goal_missing_go_home_destination(
    goal: &GoalKind,
    fuel: &crate::fuel::FuelPolicy,
) -> Option<&'static str> {
    match goal {
        GoalKind::DelegatedStep { step, completed: false, .. } => {
            crate::exec::home::go_home_missing_destination(step, fuel)
        }
        GoalKind::Sequence { steps, cursor } => steps
            .get(*cursor..)
            .into_iter()
            .flatten()
            .find_map(|sub| goal_missing_go_home_destination(sub, fuel)),
        _ => None,
    }
}

/// Returns the asteroid/debris `kind` of the next upcoming `Step::Harvest` in `goal_id`'s
/// remaining sequence when no earlier step after the current cursor can change hold room or
/// switch ships. Used to refuse casts/transit before spending fuel when no accepting hold has room.
fn upcoming_unprepared_harvest_kind<'a>(goals: &'a [ActiveGoal], goal_id: &str) -> Option<&'a str> {
    let goal = goals.iter().find(|g| g.id == goal_id)?;
    let GoalKind::Sequence { steps, cursor } = &goal.goal else {
        return None;
    };
    for later in steps.get(*cursor + 1..).into_iter().flatten() {
        match later {
            GoalKind::DelegatedStep { step, .. } => {
                if let Step::Harvest { kind, .. } = step.as_ref() {
                    return Some(kind.as_str());
                }
                if crate::exec::harvest::step_may_change_hold_room(step) {
                    return None;
                }
            }
            GoalKind::CraftOrder { .. } | GoalKind::FinishOrders { .. } => return None,
            _ => {}
        }
    }
    None
}

/// Returns `true` when `goal_id` is about to start the first batch of a multi-batch `CraftOrder`
/// chain (`completed_batches == 0 && runs_made == 0 && !batch_started && !leave`). Used to merge
/// a badly split cargo hold once before the chain starts, never between batches.
fn goal_starts_multi_batch_craft_chain(goals: &[ActiveGoal], goal_id: &str) -> bool {
    let Some(goal) = goals.iter().find(|g| g.id == goal_id) else {
        return false;
    };
    let Some(GoalKind::CraftOrder {
        recipe_id,
        runs,
        requested_runs,
        target_batches,
        completed_batches: 0,
        runs_made: 0,
        batch_started: false,
        leave: false,
        ..
    }) = current_step(&goal.goal)
    else {
        return false;
    };
    let total_runs = if *requested_runs > 0 { *requested_runs } else { *runs };
    let single_batch_cap = crate::lint::known_recipe_max_runs(*recipe_id)
        .unwrap_or(25)
        .min(25) as u32;
    *target_batches > 1 || total_runs > single_batch_cap
}

/// Whether a mission step needs the post-gate-jump cloak ended before it can run.
fn step_needs_uncloaked(step: &Step) -> bool {
    matches!(
        step,
        Step::ScanAround { .. }
        | Step::Look { .. }
        | Step::CastQuote { .. }
            | Step::LootNearby { .. }
            | Step::TakeNearby { .. }
            | Step::CanPut { .. }
            | Step::CanTake { .. }
            | Step::WreckRound { .. }
            | Step::Acquire { .. }
            | Step::Harvest { .. }
            | Step::KiteDrill { .. }
            | Step::SetModuleOnline { .. }
            | Step::LoadCharge { .. }
            | Step::Install { .. }
            | Step::InstallExterior { .. }
            | Step::MoveModule { .. }
            | Step::DeliverSection { .. }
            | Step::DetachSection { .. }
            | Step::LinkModules { .. }
            | Step::UnlinkModules { .. }
            | Step::MoveCargo { .. }
            | Step::MergeSection { .. }
            | Step::Uninstall { .. }
            | Step::Shield { up: true, .. }
    )
}

/// Whether an order needs the Displacement Shield down before it can run.
fn order_needs_shield_down(order: &CommandProposal) -> bool {
    match &order.command {
        ShipCommand::FlyToPoint { .. } | ShipCommand::EscapeCast | ShipCommand::RepairHull => true,
        ShipCommand::ExecuteStep { step, .. } => step_needs_shield_down(step),
        _ => false,
    }
}

fn step_needs_shield_down(step: &Step) -> bool {
    !matches!(
        step,
        Step::Wait { .. }
            | Step::Recharge { .. }
            | Step::Shield { .. }
            | Step::Craft { .. }
            | Step::FinishOrders { .. }
            | Step::Use { .. }
            | Step::CreateCrown { .. }
            | Step::CrownShell { .. }
            | Step::Inspect { .. }
            | Step::Refuel { .. }
            | Step::Install { .. }
            | Step::InstallExterior { .. }
            | Step::MoveModule { .. }
            | Step::LinkModules { .. }
            | Step::UnlinkModules { .. }
            | Step::MoveCargo { .. }
            | Step::Uninstall { .. }
            | Step::SetModuleOnline { .. }
            | Step::LoadCharge { .. }
            | Step::RenameShip { .. }
            | Step::SetAssemblyPower { .. }
            | Step::SetAssemblyModuleOnline { .. }
    )
}

/// Whether the active step of `kind` needs the Displacement Shield down (moves/casts/etc. or
/// explicitly lowers the shield). Resting steps such as refuel, print/craft, and wait return false.
fn goal_kind_wants_shield_down(kind: &GoalKind) -> bool {
    match kind {
        GoalKind::RechargeCap { .. }
        | GoalKind::WaitUntil { .. }
        | GoalKind::CraftOrder { .. }
        | GoalKind::FinishOrders { .. } => false,
        GoalKind::DelegatedStep { step, completed, .. } => {
            !*completed && (step_needs_shield_down(step) || matches!(**step, Step::Shield { up: false, .. }))
        }
        GoalKind::Sequence { steps, cursor } => steps.get(*cursor).is_some_and(goal_kind_wants_shield_down),
    }
}

/// Whether any remaining step of `kind` (from its current cursor onward) needs the shield down.
fn goal_remaining_wants_shield_down(kind: &GoalKind) -> bool {
    match kind {
        GoalKind::Sequence { steps, cursor } => steps
            .get(*cursor..)
            .unwrap_or(&[])
            .iter()
            .any(goal_remaining_wants_shield_down),
        other => goal_kind_wants_shield_down(other),
    }
}

/// A kill of ours that the daemon is to loot, what the mission that flew then or the overlay says of that, since when it
/// has tried, and what stands in the way.
struct KillToLoot {
    kill: KillLeft,
    set: LootKills,
    since: Instant,
    why: String,
}

/// An order of the daemon itself that comes after an escape and before every goal.
fn own_order(goal_id: &str, resource: ResourceSlot, command: ShipCommand, reason: String) -> CommandProposal {
    CommandProposal { priority: 1, goal_id: goal_id.into(), resource, command, reason }
}

impl<'a, G: GhostClient> Session<'a, G> {
    async fn begin(
        client: &'a mut G,
        daemon: Option<&'a DaemonConfig>,
        stack: StackWatch,
        options: &RunOptions,
        reconnects: u64,
        signals: Arc<EventSignals>,
        heartbeat: Arc<LeaseHeartbeat>,
    ) -> Self {
        let mut options = options.clone();
        options.signals.get_or_insert_with(|| Arc::clone(&signals));
        options.stack_file = stack.path.clone();
        options.defer_beam_stops_on_escape = options.auto_escape;
        let mut state = ArbiterState::default();
        let mut atlas = options.atlas.take();
        if let Some(daemon) = daemon {
            let file = daemon.status_file.with_file_name("daemon_state.json");
            state = ArbiterState { file: Some(file.clone()), ..ArbiterState::load(&file).unwrap_or_default() };
            let hung_file = daemon.status_file.with_file_name("daemon_hung.json");
            if let Some(hung) = gmind_spec::telemetry::operations::take_hung_marker(&hung_file) {
                recover_hung_step(&mut state, &hung, options.log.as_ref());
            }
            options.escape_memory.seed(&state.recent_escape_points);
            options.control_file.get_or_insert_with(|| daemon.control_file.clone());
            atlas = daemon.atlas_path.as_deref().and_then(|path| Atlas::load(path).ok());
            options.wreck_table = daemon.atlas_path.as_deref().map(wreck_table_beside);
        }
        let tick_interval = daemon.map_or(options.poll_interval.min(RUN_TICK), |daemon| daemon.tick_interval);
        // Until it starts again, a picture that somebody turns on is theirs.
        let has_stopped_drawing = options.instance_id.is_some() && state.stopped_drawing == options.instance_id;
        let character_name = options.character_name.clone();
        let orphan_from_persisted_cast = state.own_cast_active;
        let rejoin_after_drop = daemon.is_some() && (reconnects > 0 || state.was_disconnected);
        let mut session = Self {
            operations: Operations::default(),
            client,
            daemon,
            tick_interval,
            // Those of the daemon's options are tight already, by an overlay that may change.
            limits: match daemon {
                Some(_) => SafetyLimits { self_character_id: options.limits.self_character_id, ..SafetyLimits::default() },
                None => options.limits.clone(),
            },
            options,
            signals,
            heartbeat,
            started: Instant::now(),
            ticks: 0,
            status: {
                let mut st = DaemonStatus::for_current_process("arbiter", reconnects, Some("started".into()));
                st.character_name = character_name;
                st
            },
            logged: Logged { mode: "Rest", chain: None, duel_gate: None, heat_guard: false, park: false, power_off: false, contact: None, trip_heat_ship: None, failed_orders: FailedOrders::default() },
            duel_policy_path: None,
            duel_policy_written: None,
            landmarks_path: None,
            landmarks_written: None,
            loaded_duel_policy: None,
            duel_mismatch_key: None,
            lease_draining_since: None,
            lease_draining_last_alert: None,
            lease_draining_last_probe: None,
            state,
            stack,
            failures: HashMap::new(),
            outcome: daemon.is_none().then(Outcome::default),
            refused_beside: HashSet::new(),
            under_way: Rc::default(),
            step_waits: false,
            seek_shade: None,
            switch_park_cast_failed: false,
            script_ipc: daemon.map(|d| crate::script_ipc::ScriptIpcPaths::from_status_file(&d.status_file)),
            atlas: atlas.unwrap_or_default(),
            polls: StaggeredPollCache::new(),
            last_stagger_at: None,
            woke_early_for_script: false,
            script_wake_budget: ScriptWakeBudget::new(),
            contacts: ContactTracker::default(),
            lens_tracker: InFightLensTracker::default(),
            sheet_tracker: CharacterSheetTracker::default(),
            last_space_pos: None,
            stale_sys_pos: None,
            position_forecast_active: false,
            sheet_seen: None,
            nest_seen: None,
            respawn_seen: None,
            overview_tick: 0,
            grid_look: GridLookTracker::default(),
            opportunities: OpportunityTracker::default(),
            kills: Vec::new(),
            stops_drawing: daemon.is_some_and(|daemon| daemon.render_off) && !has_stopped_drawing,
            ship: Aboard::default(),
            fight_link: None,
            fight_draw: None,
            fight_helm: None,
            spars_with: None,
            left_missing: 0,
            was_powered: true,
            ordered_flight: None,
            script_fly_target: None,
            escape_route: None,
            escape_surroundings: None,
            last_live_ship_item_id: None,
            enclosing_structure: None,
            flown: false,
            escape: EscapeMode::default(),
            cast_plotted: false,
            check_orphan_cast: daemon.is_some() || orphan_from_persisted_cast,
            orphan_cast_from_cancel: orphan_from_persisted_cast,
            orphan_cast_wait_since: None,
            escape_occluder: None,
            recent_escape_occluders: Vec::new(),
            recent_contacts: Vec::new(),
            dodge: crate::exec::dodge::DodgeOverlay::new(now_ms()),
            dodge_fast_tick: false,
            auto_update: AutoUpdateWatch::default(),
            auto_respawn: crate::exec::shell::AutoRespawn::default(),
            session_state: crate::exec::shell::SessionStateTracker::default(),
            craft_checked: HashSet::new(),
            cast_checked: HashSet::new(),
            heat_checked: HashSet::new(),
            stale_heat_triggered: false,
            hold_stuck: HoldStuckTracker::default(),
            step_mismatch: StepMismatchTracker::default(),
            last_see_ship: None,
            check_in: Box::new(crate::check_in::CheckInRuntime::new()),
            rejoin_modules_pending: rejoin_after_drop,
            rejoin_shield_pending: rejoin_after_drop,
            policy_cache: HashMap::new(),
            policy_override_escape: false,
            policy_suppress_stranger_escape: false,
            script_policy_goal: None,
            last_policy_log: None,
            fit_changed: None,
            shield_stopped: None,
            last_shell_status: (0.0, 100.0, true, false),
        };
        session.options.enable_session_flight_shell_watch();
        if session.limits.self_character_id.is_none()
            && let Some(sheet) = session.read_character_sheet().await
        {
            let id = &sheet["character_id"];
            session.limits.self_character_id = id.as_u64().or_else(|| id.as_str()?.parse().ok());
            session.sheet_seen = Some(Instant::now());
        }
        session.apply_overlay();
        session.reload_landmarks();
        if let Some(path) = &session.duel_policy_path
            && let Ok(policy) = DuelPolicy::load(path)
        {
            session.duel_policy_written = std::fs::metadata(path).and_then(|file| file.modified()).ok();
            let policy = Arc::new(policy);
            session.loaded_duel_policy = Some(policy.clone());
            // Tables carrying ship/fit identity labels stay inactive until verified against the
            // first live ship_item_id + list_modules poll.
            if !policy.has_identity_labels() {
                session.limits.duel_policy = Some(policy);
            }
            session.apply_overlay();
        }
        if let Some(sink) = &session.options.log {
            let start = json!({
                "mode": "arbiter",
                "version": crate::BUILD_VERSION,
                // Whoever gives orders goes by this: without it a ship knows only the steps before `flight`.
                "flight_step": true,
                "git_sha": crate::GIT_SHA,
                "pid": std::process::id(),
                "read_only": false,
                "character_id": session.options.limits.self_character_id,
            });
            sink.write("meta", "start", start);
        }
        if let Some(policy) = session.limits.duel_policy.clone() {
            session.log_left_out(&policy);
        }
        session.options.log_decision("mode", json!({"from": "Init", "to": session.logged.mode}));
        if daemon.is_some() {
            session.rename_ship().await;
        }
        session.write_status();
        session
    }

    fn note_computation(&self, computation: &str) {
        if let Some(log) = &self.options.log {
            log.set_loop_computation(computation);
        }
    }

    fn note_step(&self, goal_id: &str, step: &str, computation: &str) {
        if let Some(log) = &self.options.log {
            log.set_loop_step(goal_id, step, computation);
        }
    }

    /// Goes on tick after tick until it is asked to stop or to hand over, or its mission is over. A lost connection or
    /// lease is an error.
    async fn run(&mut self) -> Result<DaemonReport> {
        let (under_way, signals, tick) = (Rc::clone(&self.under_way), Arc::clone(&self.signals), self.tick_interval);
        // Boxed, because the futures of a debug build overflow a small stack.
        let log = self.options.log.clone();
        let _watchdog = if let (Some(daemon), Some(log)) = (self.daemon, log.as_ref()) {
            log.pulse();
            log.set_loop_computation("starting");
            log.arm_loop_watchdog(
                crate::daemon::CONTROL_LOOP_HANG_TIMEOUT,
                Some(daemon.status_file.with_file_name("daemon_hung.json")),
                crate::daemon::CONTROL_LOOP_HUNG_EXIT_CODE,
            );
            WatchdogGuard(Some(log.clone()))
        } else {
            WatchdogGuard(None)
        };
        self.operations.sync(&mut self.state.goals, log.as_ref(), self.daemon.is_some());
        let ended = {
            let mut flight = Box::pin(self.go_on());
            let owner = std::future::poll_fn(|cx| {
                if let Some(log) = &log { log.pulse(); }
                flight.as_mut().poll(cx)
            });
            drive(owner, &under_way, &signals, tick).await
        };
        // Only the answer tells what a machine does now. After an error the next session looks after the ship first, and then
        // at the machine.
        let last = under_way.take().filter(|last| ended.is_ok() && is_for_machine(&last.order.win));
        if let Some(mut last) = last {
            let answer = last.answer().await;
            self.book(&last.order, &last.world, answer).await;
        }
        if self.daemon.is_some() {
            if ended.is_err() {
                self.state.was_disconnected = true;
                self.fail_non_idempotent_in_flight_on_disconnect();
                self.save();
            }
            let reason = if ended.is_err() { Wait::Disconnection } else { Wait::ManualOperatorHold };
            self.operations.pause(&self.state.goals, reason);
        }
        if self.options.has_pending_flight_shell() {
            let (shell_now, shell_cap) = if ended.is_ok() {
                self.client
                    .call("get_shell_status", json!({}))
                    .await
                    .ok()
                    .and_then(|reply| {
                        let pts = reply["shell_points"].as_f64()?;
                        let cap = reply["shell_points_cap"].as_f64().unwrap_or(100.0).max(1.0);
                        Some((pts, cap))
                    })
                    .unwrap_or((self.last_shell_status.0, self.last_shell_status.1))
            } else {
                (self.last_shell_status.0, self.last_shell_status.1)
            };
            self.options.flush_flight_shell(
                shell_now,
                shell_cap,
                self.last_shell_status.2,
                ended.is_err() || self.last_shell_status.3,
            );
        }
        self.signals.flush_pending_loss(self.options.log.as_ref());
        ended
    }

    async fn go_on(&mut self) -> Result<DaemonReport> {
        loop {
            if let Some(report) = Box::pin(self.step_once()).await? {
                return Ok(report);
            }
        }
    }

    async fn step_once(&mut self) -> Result<Option<DaemonReport>> {
        self.note_computation("step_once");
        let answered = self.under_way.borrow_mut().take_if(|out| out.is_answered());
        if let Some(mut out) = answered {
            self.note_step(&out.order.win.goal_id, &command_step_name(&out.order.win.command), "book_under_way");
            let answer = out.answer().await;
            gmind_spec::run_options::on_heap(|| self.book(&out.order, &out.world, answer)).await;
        }
        let tick_ends = Instant::now() + self.tick_interval;
        self.note_computation("stop_if_asked");
        if let Some(report) = gmind_spec::run_options::on_heap(|| self.stop_if_asked()).await {
            return Ok(Some(report));
        }
        if let Some(reason) = self.is_asked(hand_back_requested) {
            let was_held = self.state.clear_owner_held();
            if was_held {
                self.save();
            }
            let lease_kept_reason = if self.escape.active {
                Some("escape_active")
            } else if self.ship.leap.is_some() {
                Some("leap_active")
            } else if self.is_order_out() {
                Some("order_in_flight")
            } else if self.state.has_live_script_claim() {
                Some("script_claim_active")
            } else if self.state.goals.iter().any(ActiveGoal::needs_ship) {
                Some("foreground_mission_active")
            } else {
                None
            };
            let released_lease = if self.client.holds_lease() && lease_kept_reason.is_none() {
                let _ = self.client.release().await;
                self.flown = false;
                true
            } else {
                false
            };
            self.has_done_as_asked();
            self.options.log_decision(
                "owner_hand_back",
                json!({
                    "reason": reason,
                    "was_held": was_held,
                    "released_lease": released_lease,
                    "lease_kept_reason": if self.client.holds_lease() { lease_kept_reason } else { None },
                }),
            );
            self.status.last_event = Some(format!("hand_back: {reason}"));
        }
        self.ticks += 1;
        self.note_computation("reload_files");
        self.reload_files();
        self.maybe_clear_lease_taken_hold().await;
        self.note_computation("observe");
        let Some(mut tick) = gmind_spec::run_options::on_heap(|| self.observe()).await? else {
            if let Some(ipc) = self.script_ipc.clone() {
                if let Some(phase) = self.auto_respawn.current_phase().filter(|_| self.auto_respawn.is_ship_lost()) {
                    crate::machines::service_dead_ship_script_ipc(
                        &ipc,
                        &mut self.state,
                        &mut self.failures,
                        self.last_see_ship.as_ref(),
                        phase,
                    );
                } else {
                    crate::machines::service_beside_script_ipc(
                        &ipc,
                        &mut self.state,
                        &mut self.failures,
                        self.last_see_ship.as_ref(),
                        None,
                        Some(&self.options),
                        Some(&mut self.check_in),
                    );
                }
            }
            if self.status.last_event.as_deref() == Some("auto_respawn_wait") {
                if let Some(report) = self.hand_over_if_asked(None).await {
                    return Ok(Some(report));
                }
                self.watch_auto_update(None).await;
                self.status.ticks = self.ticks;
                self.status.updated_ms = now_ms();
                self.status.safe_to_restart = Some(!self.is_order_out() && !self.auto_update_swapping_now());
                self.sync_auto_update_status();
                self.write_status();
            }
            self.flush_orphaned_script_failures();
            return Ok(None);
        };
        self.watch_shield_stop();
        self.last_see_ship = Some(self.build_script_see_ship(&tick.world));
        let had_craft_before_ipc = self.state.goals.iter().any(|g| goal_contains_craft(&g.goal));
        self.note_computation("service_script_ipc");
        gmind_spec::run_options::on_heap(|| self.service_script_ipc(&tick.world)).await;
        if !had_craft_before_ipc
            && self.ship.machines_tick == 0
            && !self.is_order_out()
            && self.state.goals.iter().any(|g| goal_contains_craft(&g.goal))
        {
            self.refresh_machines().await;
            tick.world.industry = self.ship.machines.clone();
        }
        self.flush_orphaned_script_failures();
        self.note_computation("shield");
        gmind_spec::run_options::on_heap(|| self.shield(&mut tick)).await;
        self.watch_dodge(&mut tick);
        gmind_spec::run_options::on_heap(|| self.free_ship_for_escape(&tick)).await;
        if let Some(report) = gmind_spec::run_options::on_heap(|| self.hand_over_if_asked(Some(&tick))).await {
            return Ok(Some(report));
        }
        self.note_computation("park");
        let is_parking = gmind_spec::run_options::on_heap(|| self.park(&mut tick)).await;
        self.note_power_off(&tick);
        let slug_print_active = self.watch_slugs(&mut tick);
        self.watch_fuel(&mut tick, slug_print_active);
        self.watch_debris(&mut tick);
        self.watch_drop(&mut tick);
        self.watch_shell(&mut tick);
        self.watch_hull(&mut tick);
        gmind_spec::run_options::on_heap(|| self.watch_gun(&mut tick)).await;
        self.watch_feral_fight(&mut tick, is_parking);
        self.watch_opportunistic_attack(&mut tick, is_parking);
        self.watch_kills(&mut tick, is_parking);
        self.hold_if_stuck(&mut tick);
        let feral_fighting = tick.orders.iter().any(|o| o.goal_id == "P0:feral_fight")
            || tick.world.active_feral_fight.as_ref().is_some_and(|f| f.fight);
        if feral_fighting || (self.escape.active && !self.escape.salves_only) {
            for goal in &self.state.goals {
                tick.safety_held_goals.insert(goal.id.clone());
                self.check_in.safety_held_goals.insert(goal.id.clone());
            }
        }
        if self.options.log.is_some() {
            self.operations.sync(&mut self.state.goals, self.options.log.as_ref(), false);
            if feral_fighting || (self.escape.active && !self.escape.salves_only) {
                self.operations.pause(&self.state.goals, Wait::SafetyIntervention);
            } else if is_parking {
                self.operations.pause(&self.state.goals, Wait::ThermalRecovery);
            }
        }
        let orphan_cast_active = gmind_spec::run_options::on_heap(|| self.clear_orphan_cast(&mut tick)).await;
        let rejoin_holding = gmind_spec::run_options::on_heap(|| self.watch_rejoin_recovery(&mut tick)).await;
        let swap_req_pre = self
            .options
            .control_file
            .as_deref()
            .and_then(swap_request_full);
        let swap_pending_pre = self.auto_update_swapping_now() || swap_req_pre.is_some();
        gmind_spec::run_options::on_heap(|| self.watch_check_in(&tick, is_parking)).await;
        gmind_spec::run_options::on_heap(|| self.watch_switch_pause(&tick)).await;
        if !is_parking && !feral_fighting && !orphan_cast_active && !rejoin_holding && !swap_pending_pre {
            self.note_computation("check_requirements");
            gmind_spec::run_options::on_heap(|| self.check_requirements(&tick.world)).await;
            self.note_computation("ask_goals");
            self.ask_goals(&mut tick);
        }
        gmind_spec::run_options::on_heap(|| self.hold_place(&mut tick)).await;
        gmind_spec::run_options::on_heap(|| self.watch_immobile(&tick)).await;
        self.watch_step_mismatch(&tick, is_parking, feral_fighting);
        self.watch_shield(&mut tick);
        if !is_parking && !feral_fighting && !orphan_cast_active && !rejoin_holding && !swap_pending_pre {
            self.watch_chista(&mut tick);
            gmind_spec::run_options::on_heap(|| self.trim_spare_leaps_at_rest(&tick.world)).await;
        }
        self.hold_without_power(&mut tick);
        self.hold_refused(&mut tick);
        self.log_mode(&tick.world);
        self.watch_loss_forecast(&tick);
        self.update_at_rest(&tick);
        gmind_spec::run_options::on_heap(|| self.watch_auto_update(Some(&tick))).await;
        self.sync_auto_update_status();
        self.status.safe_to_restart = Some(
            self.auto_swap_busy_reason(&tick).is_none()
                && !tick.world.ws.cast_plotted
                && !self.cast_plotted
                && !self.auto_update_swapping_now(),
        );
        let swap_req_post = self
            .options
            .control_file
            .as_deref()
            .and_then(swap_request_full);
        let swap_pending_post = self.auto_update_swapping_now() || swap_req_post.is_some();
        if swap_pending_post {
            tick.orders.retain(|o| o.priority < 2);
        }
        if swap_pending_pre || swap_pending_post {
            if !self.state.goals.is_empty() && !self.auto_update.mission_hold_logged {
                self.auto_update.mission_hold_logged = true;
                let reason = swap_req_post
                    .as_ref()
                    .or(swap_req_pre.as_ref())
                    .map(|(r, _, _)| r.as_str())
                    .unwrap_or("auto-update swap in progress");
                let goals: Vec<&str> = self.state.goals.iter().map(|g| g.id.as_str()).collect();
                self.options.log_decision(
                    "swap_holding_missions",
                    json!({"reason": reason, "goals": goals}),
                );
                self.options.say(&format!(
                    "holding mission steps while waiting for swap ({reason})"
                ));
            }
        } else {
            self.auto_update.mission_hold_logged = false;
        }
        let (speed_mps, stood_raiders, docked) =
            (tick.world.snap.speed, tick.world.snap.stands_raiders, tick.world.ws.docked);
        self.note_computation("act");
        gmind_spec::run_options::on_heap(|| self.act(tick)).await?;
        // Raiders whom the ship has put up with for its mission may be a reason to leave once that is over.
        if !is_parking && !stood_raiders && self.is_mission_over(speed_mps, docked) {
            return Ok(Some(self.end("done", None)));
        }
        self.note_computation("wait_until");
        self.wait_until(self.next_look(tick_ends)).await;
        Ok(None)
    }

    /// Whether a flight without the daemon has nothing more to do. A ship that has fled comes to rest first, since what
    /// it does ends with the lease.
    fn is_mission_over(&self, speed_mps: f64, docked: bool) -> bool {
        let Some(outcome) = &self.outcome else { return false };
        let is_at_rest = outcome.failed.is_empty() || speed_mps < CRAFT_PARKED_SPEED_MPS;
        let is_safe = !self.options.auto_escape || !self.escape.active && is_at_rest;
        // What a round has put into a processor last is still to come aboard, and its unwanted outputs dropped.
        let refines = !self.ship.refusals.has(REFINING) && is_refining(&self.state, &self.ship.machines);
        let shielded = self.polls.cached_abilities().is_some_and(shield::is_up);
        let drops = !docked && !shielded && self.drop_ready_now();
        // What keeps the ship from its last kills may pass, but not while it is docked or has only the fuel for the way home.
        let loots = !self.kills.is_empty() && !docked && self.ship.fuel.was_below_bingo != Some(true);
        self.state.goals.is_empty() && self.state.breaks_off_from.is_none() && is_safe && !refines && !drops && !loots
    }

    /// Ends the missions that are left.
    fn give_up_all(&mut self, why: &str) {
        for goal in self.state.goals.drain(..) {
            self.operations.cancel(&goal.id, why);
            if let Some(outcome) = &mut self.outcome {
                outcome.give_up(&goal, why);
            }
        }
    }

    /// When the next tick is due: when this one ends, or when a mission has waited for as long as it wants to.
    fn next_look(&self, tick_ends: Instant) -> Instant {
        let now = now_ms();
        let until = self.state.goals.iter().filter_map(|goal| match current_step(&goal.goal)? {
            GoalKind::WaitUntil { until_ms, .. } => until_ms.filter(|until| *until > now),
            _ => None,
        });
        let is_over = until.min().map(|until| Instant::now() + Duration::from_millis(until - now));
        let due = is_over.map_or(tick_ends, |is_over| is_over.min(tick_ends));
        if self.dodge_fast_tick {
            due.min(Instant::now() + Duration::from_millis(250))
        } else {
            due
        }
    }

    fn auto_update_swapping_now(&self) -> bool {
        self.auto_update
            .swap_spawned_at
            .is_some_and(|at| at.elapsed() < Duration::from_secs(90))
    }

    fn sync_auto_update_status(&mut self) {
        let state = if self.auto_update_swapping_now() {
            "swapping"
        } else if self.auto_update.in_flight.is_some() {
            "checking"
        } else if self.auto_update.staged.is_some() && self.auto_update.last_wait_reason.is_some() {
            "waiting"
        } else if self.auto_update.staged.is_some() {
            "staged"
        } else {
            "idle"
        };
        self.status.auto_update_state = Some(state.to_owned());
        self.status.auto_update_wait_reason = if state == "waiting" {
            self.auto_update.last_wait_reason.clone()
        } else {
            None
        };
        self.status.auto_update_checked_ms = self.auto_update.last_check_ms;
    }

    /// Updates `self.status.at_rest` and `safe_to_restart` for `daemon.status.json` so external
    /// supervisors know when the ship is safely parked (in shade, docked, or behind a raised
    /// Displacement Shield) vs flying.
    fn update_at_rest(&mut self, tick: &Tick) {
        let snap = &tick.world.snap;
        let ws = &tick.world.ws;
        let shielded = snap.cannot_move() || self.polls.cached_abilities().is_some_and(shield::is_up);
        let has_flight_order = tick
            .orders
            .iter()
            .any(|o| matches!(o.resource, ResourceSlot::HullMotion | ResourceSlot::CastSlot));
        self.status.at_rest = compute_daemon_at_rest(
            self.escape.active,
            snap.speed,
            ws.cast_plotted || self.cast_plotted,
            !snap.aggressors.is_empty() || ws.threats.targeting_me || ws.threats.attacking_me,
            has_flight_order || self.ship.leap.is_some() || self.is_order_out(),
            ws.docked || shielded || snap.is_shaded(self.options.limits.sunlit_k),
        );
        self.status.safe_to_restart = Some(
            self.auto_swap_busy_reason(tick).is_none()
                && !ws.cast_plotted
                && !self.cast_plotted
                && !self.auto_update_swapping_now(),
        );
    }

    /// Always-on projectile shot telemetry and dodging overlay (`P0:dodge`):
    /// - Logs every incoming non-feral shot from observer sightings (`incoming_shot`, including
    ///   when a raised Displacement Shield absorbs it).
    /// - Logs completed `slug_dodge` outcomes once tracked projectiles pass arrival.
    /// - Emits reactive perpendicular slug-evasion orders (or randomized +/-45 deg drunk-walk
    ///   weaves beyond our hull's cutoff when moving within a Railgun player's reach).
    fn watch_dodge(&mut self, tick: &mut Tick) {
        let snap = &tick.world.snap;
        let ws = &tick.world.ws;
        let now = tick.world.now_ms;
        let shielded = snap.cannot_move() || self.polls.cached_abilities().is_some_and(shield::is_up);
        let cloaked = self.signals.is_cloaked();
        let limits = &self.options.limits;

        if let Some(sightings) = &limits.sightings {
            let shots = sightings.drain_incoming_shots(
                snap.position,
                snap.ship_ball_id.as_deref(),
                &snap.all_players,
                &snap.npcs,
            );
            for shot in shots {
                let dist_str = shot
                    .distance_m
                    .map(|d| format!(" ({:.1} km)", d / 1_000.0))
                    .unwrap_or_default();
                let shield_note = if shielded { " [shield up]" } else { "" };
                self.options.log_decision(
                    "incoming_shot",
                    json!({
                        "at_ms": shot.at_ms,
                        "fired_ms": shot.fired_ms,
                        "shooter": shot.shooter_label,
                        "shooter_ball_id": shot.shooter_ball_id,
                        "distance_m": shot.distance_m.map(|d| (d * 10.0).round() / 10.0),
                        "miss_m": shot.miss_m.map(|m| (m * 10.0).round() / 10.0),
                        "shield_up": shielded,
                        "aimed_at_us": shot.aimed_at_us,
                        "feral": false,
                    }),
                );
                self.options.say(&format!(
                    "incoming shot from {}{dist_str}{shield_note}",
                    shot.shooter_label
                ));
            }
        }

        for outcome in self.dodge.drain_outcomes(snap, now) {
            self.options.log_decision("slug_dodge", outcome);
        }

        let order = self.dodge.evaluate(
            snap,
            ws,
            limits,
            now,
            shielded,
            cloaked,
            self.fight_helm.is_some(),
        );
        self.dodge_fast_tick = self.dodge.wants_fast_tick(snap, limits);

        if let Some(dodge) = order {
            let escape_casts = tick
                .orders
                .iter()
                .any(|o| matches!(o.command, ShipCommand::EscapeCast));
            if escape_casts {
                if dodge.mode == "weave" {
                    self.dodge.clear_weave();
                    self.dodge_fast_tick = self.dodge.wants_fast_tick(snap, limits);
                }
                return;
            }
            let has_p0_motion = tick
                .orders
                .iter()
                .any(|o| o.priority == 0 && o.resource == ResourceSlot::HullMotion);
            let yields_weave_to_goal = self.state.goals.is_empty()
                || matches!(
                    crate::arbiter::first_step(&self.state.goals, snap.solar_system_id),
                    Some(
                        Step::Flight(FlightTo::Shade { .. })
                            | Step::Shield { up: true, .. }
                            | Step::Flight(FlightTo::Dock { .. })
                            | Step::Flight(FlightTo::Object { shade: Some(true), .. })
                    )
                )
                || tick.orders.iter().any(|o| {
                    matches!(
                        &o.command,
                        ShipCommand::Stop | ShipCommand::FlyToPoint { into_shade: true, .. }
                    ) || matches!(
                        &o.command,
                        ShipCommand::ExecuteStep { step, .. }
                            if matches!(
                                **step,
                                Step::Flight(FlightTo::Shade { .. })
                                    | Step::Shield { up: true, .. }
                                    | Step::Flight(FlightTo::Dock { .. })
                            )
                    )
                });
            if dodge.mode == "weave"
                && (self.escape.active
                    || !tick.world.chain_state.is_closed()
                    || has_p0_motion
                    || yields_weave_to_goal)
            {
                self.dodge.clear_weave();
                self.dodge_fast_tick = self.dodge.wants_fast_tick(snap, limits);
                return;
            }
            if dodge.mode == "reactive" {
                tick.orders
                    .retain(|o| !(o.priority == 0 && o.resource == ResourceSlot::HullMotion));
                tick.blocked_slots.remove(&ResourceSlot::HullMotion);
            }
            tick.orders.push(CommandProposal {
                priority: 0,
                goal_id: "P0:dodge".into(),
                resource: ResourceSlot::HullMotion,
                command: ShipCommand::FlyToPoint {
                    point: dodge.point,
                    distance: 50.0,
                    go_around: dodge.go_around,
                    activate_leap: dodge.activate_leap,
                    into_shade: false,
                },
                reason: dodge.reason,
            });
        }
    }

    fn is_order_out(&self) -> bool {
        self.under_way.borrow().is_some()
    }

    fn save(&mut self) {
        if let Err(err) = self.state.save() {
            self.options.log_decision("state_save_error", json!({"kind": "daemon_state", "error": format!("{err:#}")}));
        }
    }

    fn save_atlas(&self) {
        if let Some(path) = self.daemon.and_then(|daemon| daemon.atlas_path.as_deref())
            && let Err(err) = self.atlas.save(path)
        {
            self.options.log_decision("state_save_error", json!({"kind": "atlas", "error": format!("{err:#}")}));
        }
    }

    fn write_status(&self) {
        if let Some(daemon) = self.daemon {
            write_daemon_status(&daemon.status_file, &self.status);
        }
    }

    fn tell_hooks(&self, event: &str, payload: &Value) {
        if let Some(daemon) = self.daemon {
            dispatch_hooks(&daemon.hooks, event, payload);
        }
    }

    /// The reason in the control file, if there is one and it asks for this: `stop_requested`, `swap_requested` or
    /// `park_requested`.
    fn is_asked(&self, to: fn(&Path) -> Option<String>) -> Option<String> {
        to(self.options.control_file.as_deref()?)
    }

    fn has_done_as_asked(&self) {
        if let Some(control) = &self.options.control_file {
            clear_control_file(control);
        }
    }

    /// Services pending script IPC requests (`fly`, `poll`, `heartbeat`, `release`, `see`) from
    /// separate `gmind run` processes (and `gmind-comms` `Cockpit` remote co-pilot orders).
    async fn service_script_ipc(&mut self, world: &ArbiterWorld) {
        let Some(ipc) = self.script_ipc.clone() else {
            return;
        };
        let envelopes = ipc.drain_requests();
        if envelopes.is_empty() {
            return;
        }
        let mut dirty = false;
        for env in envelopes {
            let (resp, changed) = self.handle_script_request(env.request, world).await;
            dirty |= changed;
            let _ = ipc.write_response(&env.req_id, &resp);
        }
        self.cancel_removed_under_way();
        if dirty {
            self.save();
        }
    }

    /// Services state-only script IPC requests (`Release`, `Heartbeat`, `Poll`) while waiting for
    /// the next tick, answering them immediately with zero game RPCs.
    fn service_state_only_script_ipc(&mut self) {
        let Some(ipc) = self.script_ipc.clone() else {
            return;
        };
        let envelopes = ipc.drain_state_only_requests();
        if envelopes.is_empty() {
            return;
        }
        let mut dirty = false;
        for env in envelopes {
            if let Ok((resp, changed)) = self.handle_state_only_script_request(env.request) {
                dirty |= changed;
                let _ = ipc.write_response(&env.req_id, &resp);
            }
        }
        if dirty {
            self.save();
        }
    }

    /// Answers `Heartbeat`, `Release`, and `Poll` directly from in-memory daemon state (zero game
    /// RPCs). Returns `Err(Box::new(request))` unchanged for variants that require a live `world`
    /// snapshot.
    fn handle_state_only_script_request(
        &mut self,
        request: crate::script_ipc::ScriptRequest,
    ) -> Result<(crate::script_ipc::ScriptResponse, bool), Box<crate::script_ipc::ScriptRequest>> {
        use crate::script_ipc::{
            CLAIM_LAPSE_MS, OrderOutcome, ScriptClaim, ScriptRequest, ScriptResponse,
            remember_evicted,
        };
        let current_ms = now_ms();
        match request {
            ScriptRequest::Heartbeat { script_id, claim_seq, sleep } => {
                if self.state.evicted_scripts.contains(&script_id) {
                    return Ok((
                        ScriptResponse::Evicted {
                            reason: "script claim was taken over".to_owned(),
                        },
                        false,
                    ));
                }
                if let Some(claim) = &mut self.state.script_claim {
                    if claim.script_id == script_id {
                        claim.last_seen_ms = current_ms;
                        let seq = claim.claim_seq;
                        self.check_in.record_script_sleep(
                            &script_id,
                            sleep,
                            self.options.log.as_ref(),
                        );
                        return Ok((ScriptResponse::HeartbeatOk { claim_seq: Some(seq) }, true));
                    }
                    if !claim.is_lapsed(current_ms, CLAIM_LAPSE_MS) {
                        if claim_seq.is_some() {
                            remember_evicted(&mut self.state.evicted_scripts, script_id);
                            return Ok((
                                ScriptResponse::Evicted {
                                    reason: "another script holds the ship".to_owned(),
                                },
                                true,
                            ));
                        }
                        return Ok((ScriptResponse::HeartbeatOk { claim_seq: None }, false));
                    }
                }
                if let Some(prev_seq) = claim_seq {
                    if prev_seq == self.state.claim_epoch {
                        self.check_in.record_script_sleep(
                            &script_id,
                            sleep,
                            self.options.log.as_ref(),
                        );
                        self.state.script_claim = Some(ScriptClaim {
                            script_id,
                            claim_seq: prev_seq,
                            last_seen_ms: current_ms,
                            has_active_order: false,
                        });
                        return Ok((
                            ScriptResponse::HeartbeatOk { claim_seq: Some(prev_seq) },
                            true,
                        ));
                    }
                    remember_evicted(&mut self.state.evicted_scripts, script_id);
                    return Ok((
                        ScriptResponse::Evicted {
                            reason: "another holder flew the ship while claim was lapsed".to_owned(),
                        },
                        true,
                    ));
                }
                Ok((ScriptResponse::HeartbeatOk { claim_seq: None }, false))
            }
            ScriptRequest::Progress { script_id, claim_seq, counts } => {
                if self.state.evicted_scripts.contains(&script_id) {
                    return Ok((
                        ScriptResponse::Evicted {
                            reason: "script claim was taken over".to_owned(),
                        },
                        false,
                    ));
                }
                let mut changed = false;
                let mut resp_seq = claim_seq;
                if let Some(claim) = &mut self.state.script_claim {
                    if claim.script_id == script_id {
                        claim.last_seen_ms = current_ms;
                        resp_seq = Some(claim.claim_seq);
                        changed = true;
                    } else if !claim.is_lapsed(current_ms, CLAIM_LAPSE_MS) && claim_seq.is_some() {
                        remember_evicted(&mut self.state.evicted_scripts, script_id);
                        return Ok((
                            ScriptResponse::Evicted {
                                reason: "another script holds the ship".to_owned(),
                            },
                            true,
                        ));
                    }
                }
                self.check_in.record_script_progress(&script_id, &counts);
                if let Some(log) = &self.options.log {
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
                Ok((ScriptResponse::ProgressOk { claim_seq: resp_seq }, changed))
            }
            ScriptRequest::Release { script_id, claim_seq } => {
                self.check_in.clear_script(&script_id, self.options.log.as_ref());
                let mut changed = false;
                if let Some(pf) = self.state.pending_script_failures.remove(&script_id) {
                    self.status.last_event = Some(format!("goal_failed: {}", pf.goal_id));
                    self.options.log_decision("goal_failed", pf.payload.clone());
                    self.tell_hooks("goal_failed", &pf.payload);
                    changed = true;
                }
                if let Some(claim) = &self.state.script_claim
                    && claim.script_id == script_id
                    && claim_seq.is_none_or(|seq| seq == claim.claim_seq)
                {
                    self.state.script_claim = None;
                    changed = true;
                }
                Ok((ScriptResponse::Released, changed))
            }
            ScriptRequest::Poll { script_id, claim_seq, order_id } => {
                if let Some(outcome) = self.state.order_outcomes.get(&order_id).cloned() {
                    let seq = self
                        .state
                        .script_claim
                        .as_ref()
                        .filter(|c| c.script_id == script_id)
                        .map(|c| c.claim_seq)
                        .or(claim_seq);
                    return Ok((ScriptResponse::Outcome { outcome, claim_seq: seq }, false));
                }
                if let Some(goal) = self
                    .state
                    .goals
                    .iter()
                    .find(|g| g.order_id.as_deref() == Some(order_id.as_str()))
                {
                    let step = goal.steps_done();
                    let reason = goal.cancelling.then(|| "cast_goes_on".to_owned());
                    let mut changed = false;
                    let mut seq = claim_seq;
                    if let Some(claim) = &mut self.state.script_claim
                        && claim.script_id == script_id
                    {
                        claim.last_seen_ms = current_ms;
                        seq = Some(claim.claim_seq);
                        changed = true;
                    }
                    return Ok((
                        ScriptResponse::Pending { order_id, step, claim_seq: seq, reason },
                        changed,
                    ));
                }
                if self.state.pruned_order_ids.contains(&order_id) {
                    return Ok((
                        ScriptResponse::Outcome {
                            outcome: OrderOutcome::refused(
                                order_id,
                                "order_pruned",
                                "order was previously recorded and its outcome was pruned past retention cap",
                                -1,
                            ),
                            claim_seq: None,
                        },
                        false,
                    ));
                }
                if self.state.evicted_scripts.contains(&script_id) {
                    return Ok((
                        ScriptResponse::Evicted {
                            reason: "script claim was evicted".to_owned(),
                        },
                        false,
                    ));
                }
                Ok((
                    ScriptResponse::Outcome {
                        outcome: OrderOutcome::refused(
                            order_id,
                            "order_unknown",
                            "daemon has never seen this order_id",
                            -1,
                        ),
                        claim_seq: None,
                    },
                    false,
                ))
            }
            other => Err(Box::new(other)),
        }
    }

    /// Brings the ship to a safe place when ending a stuck mission (seeking shade or escaping
    /// sunlight when unshaded in space, raising shield only when the mission requested
    /// `shield_on_failure`, or stopping motion).
    async fn get_ship_safe(
        &mut self,
        world: &ArbiterWorld,
        cause: &str,
        shield_on_failure: bool,
    ) -> &'static str {
        let shaded = world.snap.is_shaded(self.options.limits.sunlit_k);
        let shield_down = self
            .polls
            .cached_abilities()
            .is_some_and(|ab| shield::has_shield(ab) && !shield::is_up(ab));
        if world.snap.in_space && !world.ws.docked && !shaded {
            self.seek_shade = Some(cause.to_owned());
            if world.snap.overheat_at_k > 0.0
                && world.snap.external_k >= world.snap.overheat_at_k
            {
                self.escape.leave_sunlight = true;
                "escape_sunlight"
            } else {
                "seek_shade"
            }
        } else if shield_on_failure && shield_down {
            self.set_raise_shield(cause.to_owned());
            "raise_shield"
        } else if world.snap.in_space && !world.ws.docked && world.snap.speed >= 0.5 {
            let _ = self.client.call("stop", json!({})).await;
            "stop"
        } else {
            "already_safe"
        }
    }

    /// Ends a coordinator mission flagged as stuck by Timer 1: drops any in-flight step, brings
    /// the ship to a safe place, records a `"stuck"` `OrderOutcome`, and emits one `goal_failed`
    /// decision with the concrete reason.
    async fn end_goal_as_stuck(
        &mut self,
        goal_id: &str,
        stuck_reason: &str,
        world: &ArbiterWorld,
    ) {
        use crate::script_ipc::{OrderOutcome, record_outcome_tracked};

        let Some(pos) = self.state.goals.iter().position(|g| g.id == goal_id) else {
            self.check_in.tracker.remove(goal_id);
            return;
        };
        let goal = self.state.goals.remove(pos);
        self.check_in.tracker.remove(&goal.id);
        self.cancel_removed_under_way();
        let shield_on_failure = goal.shield_on_failure;
        self.operations.fail(&goal.id, stuck_reason);
        if let Some(outcome) = &mut self.outcome {
            outcome.give_up(&goal, stuck_reason);
        }
        self.failures.remove(&goal.id);
        if !goal.background {
            self.check_orphan_cast = true;
            self.orphan_cast_from_cancel = true;
        }
        if let Some(sid) = goal.script_id.as_deref() {
            self.state.pending_script_failures.remove(sid);
            self.check_in.script_progress_left.remove(sid);
            if !goal.background {
                self.state.refresh_script_claim_after_order(sid);
            }
        }
        if let Some(oid) = goal.order_id.as_deref() {
            let outcome = OrderOutcome::failed(oid, stuck_reason, goal.steps_done() as i64);
            record_outcome_tracked(
                &mut self.state.order_outcomes,
                &mut self.state.pruned_order_ids,
                outcome,
            );
        }
        let safe_action = self.get_ship_safe(world, stuck_reason, shield_on_failure).await;
        let payload = json!({
            "goal_id": goal.id,
            "order_id": goal.order_id,
            "script_id": goal.script_id,
            "reason": "stuck",
            "error": stuck_reason,
            "stuck": true,
            "safe_action": safe_action,
            "step": goal.steps_done(),
        });
        self.status.last_event = Some(format!("goal_failed: {}", goal.id));
        self.options.log_decision("goal_failed", payload.clone());
        self.tell_hooks("goal_failed", &payload);
        self.save();
    }

    /// Timer 1: periodic coordinator check-ins (default every 2 minutes) and stuck detection
    /// (default after 3 flat check-ins outside planned waits). Never blocks the flight loop and
    /// continues undisturbed when the coordinator does not answer.
    async fn watch_check_in(&mut self, tick: &Tick, is_parking: bool) {
        // 1. Reap any completed non-blocking check-in reply (no answer or error means carry on).
        let clock_ms = self.check_in.clock_ms();
        if let Some((gid, to_job, reason)) = self.check_in.reap_in_flight(&self.options).await
            && self
                .state
                .request_switch_for_goal(&gid, to_job, reason, clock_ms)
                .is_some_and(|(_, changed)| changed)
        {
            self.save();
        }

        // 2. Evaluate due check-ins across active coordinator goals.
        let live_fw = self.options.log.as_ref().map(|log| log.flight_watch());
        self.check_in.evaluate_and_dispatch(
            &self.state.goals,
            &tick.world,
            is_parking,
            self.polls.cached_cargo(),
            self.ship.raw_industry.as_ref(),
            live_fw.as_ref(),
            &self.options,
        );

        // 3. Drain any queued or deferred stuck terminations once a Leap or plotted cast has finished.
        let in_leap_or_cast =
            self.ship.leap.is_some() || self.cast_plotted || tick.world.ws.cast_plotted;
        if !in_leap_or_cast && !self.check_in.pending_stuck.is_empty() {
            let pending = std::mem::take(&mut self.check_in.pending_stuck);
            for (gid, why) in pending {
                Box::pin(self.end_goal_as_stuck(&gid, &why, &tick.world)).await;
            }
        }
    }

    /// True when the ship is safely parked and not overheating so a paused mission can emit
    /// `mission_paused` and hand off to the coordinator's next job.
    fn is_ship_safe_for_pause(&self, world: &ArbiterWorld, already_securing: bool) -> bool {
        let snap = &world.snap;
        if !snap.in_space || world.ws.docked {
            return true;
        }
        let parked = snap.speed < 5.0;
        let shaded = snap.is_shaded(self.options.limits.sunlit_k);
        let not_overheating = snap.heat_grace <= 0.0
            && !snap.heat_triggered
            && (snap.overheat_at_k <= 0.0 || snap.external_k < snap.overheat_at_k)
            && (snap.overheat_at_k <= 0.0 || snap.internal_k < snap.overheat_at_k);
        if parked && shaded && not_overheating {
            return true;
        }
        // In a cool system with no known shade, do not wait forever once park/stop finished.
        already_securing
            && self.seek_shade.is_none()
            && parked
            && not_overheating
            && world.place_to_rest(&self.options.limits).is_none()
    }

    /// Finalizes a coordinator switch pause for `goal_id` once the ship is verified safe:
    /// removes the goal, records a `"paused"` `OrderOutcome` carrying the 0-based resume step and
    /// structured `detail`, and emits one `mission_paused` decision (with no `goal_failed`).
    fn finalize_switch_pause(&mut self, goal_id: &str, stopped_at: &str, safe_action: &str) {
        use crate::script_ipc::{OrderOutcome, record_outcome_tracked};

        let Some(pos) = self.state.goals.iter().position(|g| g.id == goal_id) else {
            return;
        };
        let goal = self.state.goals.remove(pos);
        let sw = goal.pending_switch.as_ref();
        let to_job = sw.and_then(|s| s.to_job.clone());
        let sw_reason = sw.and_then(|s| s.reason.clone());
        self.check_in.tracker.remove(&goal.id);
        self.cancel_removed_under_way();
        self.failures.remove(&goal.id);
        if let Some(sid) = goal.script_id.as_deref() {
            self.state.pending_script_failures.remove(sid);
            self.check_in.script_progress_left.remove(sid);
            if !goal.background {
                self.state.refresh_script_claim_after_order(sid);
            }
        }
        let step = goal.completed_steps_count() as i64;
        let detail = json!({
            "to_job": to_job,
            "stopped_at": stopped_at,
            "safe_action": safe_action,
        });
        let mut text = match to_job.as_deref() {
            Some(job) => format!("paused to switch to {job} ({stopped_at})"),
            None => format!("paused for coordinator switch ({stopped_at})"),
        };
        if let Some(why) = sw_reason.as_deref().filter(|s| !s.is_empty()) {
            text.push_str(": ");
            text.push_str(why);
        }
        self.operations.cancel(&goal.id, &text);
        if let Some(outcome) = &mut self.outcome {
            outcome.give_up(&goal, &text);
        }
        if let Some(oid) = goal.order_id.as_deref() {
            let outcome = OrderOutcome::paused(oid, text.clone(), step, Some(detail.clone()));
            record_outcome_tracked(
                &mut self.state.order_outcomes,
                &mut self.state.pruned_order_ids,
                outcome,
            );
        }
        let payload = json!({
            "goal_id": goal.id,
            "order_id": goal.order_id,
            "script_id": goal.script_id,
            "reason": "paused",
            "error": text,
            "step": step,
            "detail": detail,
        });
        self.status.last_event = Some(format!("mission_paused: {}", goal.id));
        self.options.log_decision("mission_paused", payload.clone());
        self.tell_hooks("mission_paused", &payload);
        self.save();
    }

    /// True when the ship is already safe to pause here or has a verified way to get safe from
    /// here (shaded, cool sun below `overheat_at_k`, known rest shade, or available escape cast).
    /// A between-steps boundary in overheating sunlight with neither known shade nor cast
    /// capability is not a safe stopping point; letting the next step run lets the mission fly
    /// out of the sun itself.
    fn can_be_safe_for_pause(&self, world: &ArbiterWorld) -> bool {
        if self.is_ship_safe_for_pause(world, false) {
            return true;
        }
        let snap = &world.snap;
        if snap.is_shaded(self.options.limits.sunlit_k) {
            return true;
        }
        if world.place_to_rest(&self.options.limits).is_some() {
            return true;
        }
        if snap.overheat_at_k > 0.0 && snap.external_k < snap.overheat_at_k {
            return true;
        }
        !self.switch_park_cast_failed && world.can_cast_away()
    }

    /// Secures the ship (if needed) with a bounded time/stall limit and finalizes a coordinator
    /// switch pause on `goal_id` once safe or when securing cannot be reached.
    async fn begin_or_finish_switch_pause(&mut self, goal_id: &str, world: &ArbiterWorld) {
        const SWITCH_SECURE_MAX_MS: u64 = 90_000;
        const SWITCH_SECURE_STALL_MS: u64 = 15_000;
        const SWITCH_SECURE_HOT_MAX_MS: u64 = 25_000;

        let Some(goal) = self.state.goals.iter().find(|g| g.id == goal_id) else {
            return;
        };
        let Some(sw) = goal.pending_switch.as_ref() else {
            return;
        };
        let Some(stopped_at) = sw.stopped_at.clone() else {
            return;
        };
        let shield_on_failure = goal.shield_on_failure;
        let already_securing = sw.safe_action.is_some();
        let shield_down = self
            .polls
            .cached_abilities()
            .is_some_and(|ab| shield::has_shield(ab) && !shield::is_up(ab));
        let wants_shield_raise = shield_on_failure && shield_down;

        if self.is_ship_safe_for_pause(world, already_securing) {
            let mut action = sw
                .safe_action
                .clone()
                .unwrap_or_else(|| "already_safe".to_owned());
            if wants_shield_raise {
                self.set_raise_shield(format!("coordinator switch pause ({stopped_at})"));
                if action == "already_safe" {
                    action = "raise_shield".to_owned();
                }
            }
            self.switch_park_cast_failed = false;
            self.finalize_switch_pause(goal_id, &stopped_at, &action);
            return;
        }

        let clock_ms = self.check_in.clock_ms();
        let shade_dist_m = world
            .place_to_rest(&self.options.limits)
            .zip(world.snap.position)
            .map(|(shade, here)| norm(sub(shade, here)));
        let shade_dm = shade_dist_m.map(|m| (m * 10.0).round() as i64);

        let (elapsed_ms, stall_ms) = if let Some(goal) =
            self.state.goals.iter_mut().find(|g| g.id == goal_id)
            && let Some(sw) = goal.pending_switch.as_mut()
        {
            let since = *sw.securing_since_ms.get_or_insert(clock_ms);
            let prog_ms = match (shade_dm, sw.securing_best_shade_dm) {
                (Some(cur), Some(best)) if cur + 300 <= best => {
                    sw.securing_best_shade_dm = Some(cur);
                    sw.securing_progress_ms = Some(clock_ms);
                    clock_ms
                }
                (Some(cur), None) => {
                    sw.securing_best_shade_dm = Some(cur);
                    sw.securing_progress_ms = Some(clock_ms);
                    clock_ms
                }
                _ => *sw.securing_progress_ms.get_or_insert(since),
            };
            (clock_ms.saturating_sub(since), clock_ms.saturating_sub(prog_ms))
        } else {
            return;
        };

        let in_overheat_sun =
            world.snap.overheat_at_k > 0.0 && world.snap.external_k >= world.snap.overheat_at_k;
        let cast_blocked = self.switch_park_cast_failed && shade_dist_m.is_none();
        let shade_stalled = shade_dist_m.is_some() && stall_ms >= SWITCH_SECURE_STALL_MS;
        let hot_unsecured = in_overheat_sun
            && elapsed_ms >= SWITCH_SECURE_HOT_MAX_MS
            && (shade_dist_m.is_none() || stall_ms >= 10_000);
        let timed_out = elapsed_ms >= SWITCH_SECURE_MAX_MS;

        if cast_blocked || shade_stalled || hot_unsecured || timed_out {
            self.seek_shade = None;
            self.escape.leave_sunlight = false;
            self.switch_park_cast_failed = false;
            if world.snap.in_space && !world.ws.docked && world.snap.speed >= 0.5 {
                let _ = self.client.call("stop", json!({})).await;
            }
            if wants_shield_raise {
                self.set_raise_shield(format!("coordinator switch pause ({stopped_at})"));
            }
            self.finalize_switch_pause(goal_id, &stopped_at, "not_reached");
            return;
        }

        if !already_securing {
            self.switch_park_cast_failed = false;
            let action = self
                .get_ship_safe(
                    world,
                    &format!("coordinator switch pause ({stopped_at})"),
                    shield_on_failure,
                )
                .await;
            if let Some(goal) = self.state.goals.iter_mut().find(|g| g.id == goal_id)
                && let Some(sw) = goal.pending_switch.as_mut()
            {
                sw.safe_action = Some(action.to_owned());
            }
            self.save();
        } else if world.snap.in_space && !world.ws.docked {
            let shaded = world.snap.is_shaded(self.options.limits.sunlit_k);
            if shaded && world.snap.speed >= 5.0 {
                let _ = self.client.call("stop", json!({})).await;
            } else if !shaded
                && self.seek_shade.is_none()
                && world.place_to_rest(&self.options.limits).is_some()
            {
                self.seek_shade = Some(format!("coordinator switch pause ({stopped_at})"));
            }
        }
    }

    /// Advances any active coordinator switch requests: pauses cleanly at a script-marked
    /// `safe_point()`, between steps (when the ship is safe or can get safe there), or when
    /// `switch_wait_s` expires, never interrupting a Leap or cast, and emitting `mission_paused`
    /// once the ship is safely parked and not overheating (or securing times out / stalls).
    /// Yields to active escapes and owner takeovers.
    async fn watch_switch_pause(&mut self, tick: &Tick) {
        if self.escape.active || self.state.owner_held || self.ship.flown_by_hand {
            return;
        }
        let current_ms = self.check_in.clock_ms();
        let live_fw = self.options.log.as_ref().map(|log| log.flight_watch());
        let in_leap_or_cast = self.ship.leap.is_some()
            || self.cast_plotted
            || self.state.own_cast_active
            || tick.world.ws.cast_plotted
            || live_fw.as_ref().is_some_and(|w| {
                w.leap_active
                    || w.cast_plotted
                    || w.cast_under_way
                    || w.cast_busy_until_ms > current_ms
            });
        if in_leap_or_cast {
            return;
        }
        let boundary_can_be_safe = self.can_be_safe_for_pause(&tick.world);
        let mut defer_boundaries: Vec<(String, usize)> = Vec::new();
        let candidates: Vec<(String, String)> = self
            .state
            .goals
            .iter()
            .filter_map(|g| {
                if g.cancelling || g.completed_steps_count() >= g.steps().len() {
                    return None;
                }
                let sw = g.pending_switch.as_ref()?;
                if let Some(ref stopped_at) = sw.stopped_at {
                    return Some((g.id.clone(), stopped_at.clone()));
                }
                if sw.script_safe_point {
                    return Some((g.id.clone(), "safe_point".to_owned()));
                }
                let at_step_boundary = g.completed_steps_count() > sw.at_step
                    || matches!(
                        current_step(&g.goal),
                        Some(GoalKind::DelegatedStep { in_flight: false, completed: false, .. })
                    );
                if at_step_boundary {
                    if boundary_can_be_safe {
                        return Some((g.id.clone(), "between_steps".to_owned()));
                    }
                    if g.completed_steps_count() > sw.at_step {
                        defer_boundaries.push((g.id.clone(), g.completed_steps_count()));
                    }
                }
                if current_ms >= sw.until_ms {
                    return Some((g.id.clone(), "limit".to_owned()));
                }
                None
            })
            .collect();
        if !defer_boundaries.is_empty() {
            for (gid, step_idx) in defer_boundaries {
                if let Some(goal) = self.state.goals.iter_mut().find(|g| g.id == gid)
                    && let Some(sw) = goal.pending_switch.as_mut()
                {
                    sw.at_step = step_idx;
                }
            }
            self.save();
        }
        for (gid, stopped_at) in candidates {
            if let Some(goal) = self.state.goals.iter_mut().find(|g| g.id == gid)
                && let Some(sw) = goal.pending_switch.as_mut()
                && sw.stopped_at.is_none()
            {
                sw.stopped_at = Some(stopped_at);
                self.save();
            }
            Box::pin(self.begin_or_finish_switch_pause(&gid, &tick.world)).await;
        }
    }

    /// Emits `goal_failed` once for any deferred script order failure whose script has lost its
    /// claim (evicted, owner takeover, replaced, or lapsed past `CLAIM_LAPSE_MS`), persisting the
    /// cleared state so daemon restarts never drop or duplicate the notice.
    fn flush_orphaned_script_failures(&mut self) {
        let drained = self.state.drain_orphaned_script_failures(now_ms());
        if drained.is_empty() {
            return;
        }
        for pf in drained {
            self.status.last_event = Some(format!("goal_failed: {}", pf.goal_id));
            self.options.log_decision("goal_failed", pf.payload.clone());
            self.tell_hooks("goal_failed", &pf.payload);
        }
        self.save();
    }

    /// Drops an in-flight `under_way` task if its goal was removed from `self.state.goals`
    /// (for example by `--replace`, owner stack takeover, or share revocation).
    fn cancel_removed_under_way(&mut self) {
        let drop_it = self.under_way.borrow().as_ref().is_some_and(|out| {
            out.order.options.is_script_order
                && !self.state.goals.iter().any(|g| g.id == out.order.win.goal_id)
        });
        if drop_it {
            let _ = self.under_way.borrow_mut().take();
            self.check_orphan_cast = true;
            self.orphan_cast_from_cancel = true;
        }
    }

    async fn handle_script_request(
        &mut self,
        request: crate::script_ipc::ScriptRequest,
        world: &ArbiterWorld,
    ) -> (crate::script_ipc::ScriptResponse, bool) {
        let request = match self.handle_state_only_script_request(request) {
            Ok(answered) => return answered,
            Err(request) => *request,
        };
        use crate::script_ipc::{
            CLAIM_LAPSE_MS, ClaimMode, OrderOutcome, ScriptClaim, ScriptRequest, ScriptResponse,
            record_outcome_tracked, remember_evicted,
        };
        let current_ms = now_ms();
        match request {
            ScriptRequest::Heartbeat { .. }
            | ScriptRequest::Progress { .. }
            | ScriptRequest::Release { .. }
            | ScriptRequest::Poll { .. } => unreachable!("handled by handle_state_only_script_request"),
            ScriptRequest::Stuck { script_id, claim_seq, reason } => {
                if self.state.evicted_scripts.contains(&script_id) {
                    return (
                        ScriptResponse::Evicted {
                            reason: "script claim was taken over".to_owned(),
                        },
                        false,
                    );
                }
                if let Some(claim) = &self.state.script_claim
                    && claim.script_id != script_id
                    && !claim.is_lapsed(current_ms, CLAIM_LAPSE_MS)
                {
                    if claim_seq.is_some() {
                        remember_evicted(&mut self.state.evicted_scripts, script_id);
                        return (
                            ScriptResponse::Evicted {
                                reason: "another script holds the ship".to_owned(),
                            },
                            true,
                        );
                    }
                    return (
                        ScriptResponse::Error {
                            reason: "ship_claimed".to_owned(),
                            text: format!("another script holds the ship ({})", claim.script_id),
                        },
                        false,
                    );
                }
                self.check_in.script_progress_left.remove(&script_id);
                if let Some(prev) =
                    self.check_in.active_script_sleep.take_if(|cur| cur.script_id == script_id)
                    && let Some(log) = &self.options.log
                {
                    let mut exit = json!({"scope": "script", "script_id": prev.script_id});
                    if let Some(r) = prev.reason {
                        exit["reason"] = json!(r);
                    }
                    log.write("operation", "wait_exited", exit);
                }
                let mut stuck_goals = Vec::new();
                self.state.goals.retain(|g| {
                    if g.script_id.as_deref() == Some(script_id.as_str()) {
                        stuck_goals.push(g.clone());
                        false
                    } else {
                        true
                    }
                });
                let mut shield_on_failure = false;
                let mut stuck_goal_id = script_id.clone();
                for (idx, g) in stuck_goals.into_iter().enumerate() {
                    if idx == 0 {
                        stuck_goal_id = g.id.clone();
                    }
                    shield_on_failure |= g.shield_on_failure;
                    self.operations.fail(&g.id, &format!("stuck: {reason}"));
                    self.failures.remove(&g.id);
                    if !g.background {
                        self.check_orphan_cast = true;
                        self.orphan_cast_from_cancel = true;
                    }
                    if let Some(oid) = g.order_id.as_deref() {
                        let outcome = OrderOutcome::failed(
                            oid,
                            &format!("stuck: {reason}"),
                            g.steps_done() as i64,
                        );
                        record_outcome_tracked(
                            &mut self.state.order_outcomes,
                            &mut self.state.pruned_order_ids,
                            outcome,
                        );
                    }
                }
                if let Some(claim) = &self.state.script_claim
                    && claim.script_id == script_id
                    && claim_seq.is_none_or(|seq| seq == claim.claim_seq)
                {
                    self.state.script_claim = None;
                }
                // Get the ship safe when ending a stuck mission.
                let safe_action = self
                    .get_ship_safe(
                        world,
                        &format!("script stuck ({script_id}): {reason}"),
                        shield_on_failure,
                    )
                    .await;
                // Emit exactly one failure message with the script's own reason for the dispatcher.
                // If an order of this script just failed before stuck() ran, merge its reason code
                // into this single message instead of emitting two goal_failed notices.
                let prior = self.state.pending_script_failures.remove(&script_id);
                let final_goal_id = prior
                    .as_ref()
                    .map(|pf| pf.goal_id.clone())
                    .unwrap_or(stuck_goal_id);
                let final_reason = prior
                    .as_ref()
                    .map(|pf| pf.reason.clone())
                    .filter(|code| !code.is_empty() && code != "execution_error")
                    .unwrap_or_else(|| "stuck".to_owned());
                let mut payload = json!({
                    "goal_id": final_goal_id,
                    "script_id": script_id,
                    "reason": final_reason,
                    "error": reason,
                    "stuck": true,
                    "safe_action": safe_action,
                });
                if let Some(pf) = prior {
                    payload["order_reason"] = json!(pf.reason);
                    payload["order_error"] = json!(pf.error);
                    if let Some(detail) = pf.payload.get("detail").filter(|d| !d.is_null()) {
                        payload["detail"] = detail.clone();
                    }
                }
                self.status.last_event = Some(format!("goal_failed: {final_goal_id}"));
                self.options.log_decision("goal_failed", payload.clone());
                self.tell_hooks("goal_failed", &payload);
                (
                    ScriptResponse::StuckAck {
                        reason,
                        safe_action: safe_action.to_owned(),
                    },
                    true,
                )
            }
            ScriptRequest::See { what } => {
                let resp = self.answer_script_see(&what, world).await;
                (resp, false)
            }
            ScriptRequest::EvictPrefix { prefix, reason, text } => {
                let mut changed = false;
                if self
                    .state
                    .script_claim
                    .as_ref()
                    .is_some_and(|c| c.script_id.starts_with(&prefix))
                {
                    let _ = self.state.evict_script_claim(&reason, &text);
                    changed = true;
                }
                self.check_in.script_progress_left.retain(|sid, _| !sid.starts_with(&prefix));
                if let Some(prev) =
                    self.check_in.active_script_sleep.take_if(|cur| cur.script_id.starts_with(&prefix))
                    && let Some(log) = &self.options.log
                {
                    let mut exit = json!({"scope": "script", "script_id": prev.script_id});
                    if let Some(r) = prev.reason {
                        exit["reason"] = json!(r);
                    }
                    log.write("operation", "wait_exited", exit);
                }
                let evicted_pending: Vec<_> = self
                    .state
                    .pending_script_failures
                    .keys()
                    .filter(|sid| sid.starts_with(&prefix))
                    .cloned()
                    .collect();
                for sid in evicted_pending {
                    if let Some(pf) = self.state.pending_script_failures.remove(&sid) {
                        self.status.last_event = Some(format!("goal_failed: {}", pf.goal_id));
                        self.options.log_decision("goal_failed", pf.payload.clone());
                        self.tell_hooks("goal_failed", &pf.payload);
                        changed = true;
                    }
                }
                let mut evicted_goals = Vec::new();
                self.state.goals.retain(|g| {
                    let matches_prefix = g
                        .script_id
                        .as_deref()
                        .is_some_and(|s| s.starts_with(&prefix))
                        || g.order_id
                            .as_deref()
                            .is_some_and(|o| o.starts_with(&prefix));
                    if matches_prefix {
                        evicted_goals.push(g.clone());
                        false
                    } else {
                        true
                    }
                });
                for g in evicted_goals {
                    changed = true;
                    if !g.background {
                        self.check_orphan_cast = true;
                        self.orphan_cast_from_cancel = true;
                    }
                    if let Some(sid) = g.script_id.clone() {
                        remember_evicted(&mut self.state.evicted_scripts, sid);
                    }
                    if let Some(oid) = g.order_id.as_deref() {
                        let outcome = OrderOutcome::refused(oid, &reason, text.clone(), g.steps_done() as i64);
                        record_outcome_tracked(
                            &mut self.state.order_outcomes,
                            &mut self.state.pruned_order_ids,
                            outcome,
                        );
                    }
                }
                (ScriptResponse::Released, changed)
            }
            ScriptRequest::CancelOrder { script_id, claim_seq, order_id } => {
                let target_fg = self
                    .state
                    .goals
                    .iter()
                    .find(|g| {
                        g.order_id.as_deref() == Some(order_id.as_str())
                            && g.script_id.as_deref() == Some(script_id.as_str())
                            && !g.background
                    })
                    .cloned();
                let seq = self
                    .state
                    .script_claim
                    .as_ref()
                    .filter(|c| c.script_id == script_id)
                    .map(|c| c.claim_seq)
                    .or(claim_seq);
                if let Some(goal) = target_fg {
                    let was_in_flight = self
                        .under_way
                        .borrow()
                        .as_ref()
                        .is_some_and(|u| u.order.win.goal_id == order_id);
                    if was_in_flight {
                        let _ = self.under_way.borrow_mut().take();
                    }
                    let (plotted0, under_way0) = crate::safety::cast_activity(self.client).await;
                    let cast_relevant = self.state.own_cast_active
                        || goal.cancelling
                        || goal.current_step_may_cast()
                        || plotted0
                        || under_way0;
                    if cast_relevant
                        && !self.manual_owner_hold()
                        && (plotted0 || under_way0)
                        && self.claim_lease(world).await
                    {
                        let aborted = self.client.call("cast_abort", json!({})).await;
                        self.options.log_decision(
                            "orphan_cast_aborted",
                            json!({
                                "plotted": plotted0,
                                "under_way": under_way0,
                                "ok": aborted.is_ok(),
                                "error": aborted.err().map(|e| format!("{e:#}")),
                                "source": "cancel_order",
                                "order_id": order_id,
                            }),
                        );
                    }
                    if was_in_flight
                        || !self
                            .state
                            .goals
                            .iter()
                            .any(|g| !g.background && g.id != goal.id)
                    {
                        self.stop_own_flight().await;
                    }
                    let (plotted, under_way) = crate::safety::cast_activity(self.client).await;
                    if (plotted || under_way) && !self.manual_owner_hold() {
                        let (step, _) = self
                            .state
                            .mark_script_order_cancelling(&script_id, &order_id)
                            .unwrap_or((goal.steps_done(), false));
                        self.state.own_cast_active = true;
                        self.check_orphan_cast = true;
                        self.orphan_cast_from_cancel = true;
                        self.cast_plotted = true;
                        self.options.log_decision(
                            "script_order_cancelling_cast",
                            json!({
                                "script_id": script_id,
                                "order_id": order_id,
                                "plotted": plotted,
                                "under_way": under_way,
                            }),
                        );
                        return (
                            ScriptResponse::Pending {
                                order_id,
                                step,
                                claim_seq: seq,
                                reason: Some("cast_goes_on".to_owned()),
                            },
                            true,
                        );
                    }
                    let (outcome, _was_fg, changed) =
                        self.state.cancel_script_order(&script_id, &order_id);
                    if changed {
                        self.failures
                            .retain(|id, _| self.state.goals.iter().any(|g| g.id == *id));
                        self.cancel_removed_under_way();
                        self.state.own_cast_active = false;
                        self.check_orphan_cast = false;
                        self.orphan_cast_from_cancel = false;
                        self.orphan_cast_wait_since = None;
                        self.cast_plotted = false;
                        self.options.log_decision(
                            "script_order_cancelled",
                            json!({"script_id": script_id, "order_id": order_id}),
                        );
                    }
                    return (ScriptResponse::Outcome { outcome, claim_seq: seq }, changed);
                }
                let (outcome, _was_fg, changed) =
                    self.state.cancel_script_order(&script_id, &order_id);
                if changed {
                    self.failures
                        .retain(|id, _| self.state.goals.iter().any(|g| g.id == *id));
                    self.cancel_removed_under_way();
                    self.options.log_decision(
                        "script_order_cancelled",
                        json!({"script_id": script_id, "order_id": order_id}),
                    );
                }
                (ScriptResponse::Outcome { outcome, claim_seq: seq }, changed)
            }
            ScriptRequest::SwitchOrder {
                script_id,
                claim_seq,
                order_id,
                to_job,
                reason,
            } => {
                let switch_ms = self.check_in.clock_ms();
                self.state.request_switch_order(
                    &script_id,
                    claim_seq,
                    &order_id,
                    to_job,
                    reason,
                    switch_ms,
                )
            }
            ScriptRequest::SafePoint { script_id, claim_seq, order_id } => {
                if self.state.evicted_scripts.contains(&script_id) {
                    return (
                        ScriptResponse::Evicted {
                            reason: "script claim was taken over".to_owned(),
                        },
                        false,
                    );
                }
                let mut changed = false;
                let mut resp_seq = claim_seq;
                if let Some(claim) = &mut self.state.script_claim {
                    if claim.script_id == script_id {
                        claim.last_seen_ms = current_ms;
                        resp_seq = Some(claim.claim_seq);
                        changed = true;
                    } else if !claim.is_lapsed(current_ms, CLAIM_LAPSE_MS) && claim_seq.is_some() {
                        remember_evicted(&mut self.state.evicted_scripts, script_id);
                        return (
                            ScriptResponse::Evicted {
                                reason: "another script holds the ship".to_owned(),
                            },
                            true,
                        );
                    }
                }
                let mark =
                    self.state.mark_script_safe_point(&script_id, order_id.as_deref());
                changed |= mark.changed;
                (
                    ScriptResponse::SafePointOk {
                        switch_requested: mark.switch_requested,
                        to_job: mark.to_job,
                        reason: mark.reason,
                        claim_seq: resp_seq,
                    },
                    changed,
                )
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
                if let Some(prev) =
                    self.check_in.active_script_sleep.take_if(|cur| cur.script_id == script_id)
                    && let Some(log) = &self.options.log
                {
                    let mut exit = json!({"scope": "script", "script_id": prev.script_id});
                    if let Some(r) = prev.reason {
                        exit["reason"] = json!(r);
                    }
                    log.write("operation", "wait_exited", exit);
                }
                if let Some(outcome) = self.state.order_outcomes.get(&order_id).cloned() {
                    let seq = self
                        .state
                        .script_claim
                        .as_ref()
                        .filter(|c| c.script_id == script_id)
                        .map(|c| c.claim_seq)
                        .or(claim_seq);
                    return (ScriptResponse::Outcome { outcome, claim_seq: seq }, false);
                }
                if self.state.pruned_order_ids.contains(&order_id) {
                    let seq = self
                        .state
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
                if self
                    .state
                    .goals
                    .iter()
                    .any(|g| g.order_id.as_deref() == Some(order_id.as_str()))
                {
                    let seq = self
                        .state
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
                if self.state.evicted_scripts.contains(&script_id) {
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
                    record_outcome_tracked(
                        &mut self.state.order_outcomes,
                        &mut self.state.pruned_order_ids,
                        outcome.clone(),
                    );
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
                    record_outcome_tracked(
                        &mut self.state.order_outcomes,
                        &mut self.state.pruned_order_ids,
                        outcome.clone(),
                    );
                    return (ScriptResponse::Outcome { outcome, claim_seq }, true);
                }
                if let Err(err) = crate::script_ipc::validate_check_in_settings(
                    check_in_every_s,
                    stuck_after_check_ins,
                )
                .and_then(|()| crate::script_ipc::validate_switch_wait_s(switch_wait_s))
                .and_then(|()| crate::script_ipc::validate_max_online_leaps(max_online_leaps))
                .and_then(|()| crate::script_ipc::validate_raider_outlook_s(raider_outlook_s))
                .and_then(|()| crate::script_ipc::validate_max_gear_loss_chance(max_gear_loss_chance))
                {
                    let outcome = OrderOutcome::refused(&order_id, "invalid_step", format!("{err:#}"), 0);
                    record_outcome_tracked(
                        &mut self.state.order_outcomes,
                        &mut self.state.pruned_order_ids,
                        outcome.clone(),
                    );
                    return (ScriptResponse::Outcome { outcome, claim_seq }, true);
                }

                let lint = crate::lint::lint_steps(steps.clone(), crate::lint::LintOptions::default());
                if let Err(err) = lint.refuse_errors() {
                    let outcome = OrderOutcome::refused(&order_id, "invalid_step", format!("{err:#}"), 0);
                    record_outcome_tracked(&mut self.state.order_outcomes, &mut self.state.pruned_order_ids, outcome.clone());
                    return (ScriptResponse::Outcome { outcome, claim_seq }, true);
                }
                let needed_rights = crate::mission::needed_rights_for(
                    &steps,
                    when_attacked,
                    max_death_chance,
                    &self.options.overlay,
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
                    record_outcome_tracked(&mut self.state.order_outcomes, &mut self.state.pruned_order_ids, outcome.clone());
                    return (ScriptResponse::Outcome { outcome, claim_seq }, true);
                }
                let sys_id = world.snap.solar_system_id;
                for (idx, ms) in steps.iter().enumerate() {
                    let points: Vec<Vec3> = match &ms.step {
                        Step::Flight(FlightTo::Point { point: p, .. })
                        | Step::Cast { point: Some(p), .. } => vec![*p],
                        Step::WreckRound { lookouts: Some(l), .. } => {
                            l.iter().map(|lo| lo.point).collect()
                        }
                        _ => Vec::new(),
                    };
                    for pt in points {
                        if let Err(err) = self.options.check_destination(sys_id, pt) {
                            let outcome = OrderOutcome::refused(
                                &order_id,
                                "avoid_zone",
                                format!("{err:#}"),
                                idx as i64,
                            );
                            record_outcome_tracked(&mut self.state.order_outcomes, &mut self.state.pruned_order_ids, outcome.clone());
                            return (ScriptResponse::Outcome { outcome, claim_seq }, true);
                        }
                    }
                }
                if !requires.is_empty()
                    && let Err(err) = check_requirements(self.client, &requires).await
                {
                    let outcome = OrderOutcome::refused(
                        &order_id,
                        "missing_requirement",
                        format!("{err:#}"),
                        0,
                    );
                    record_outcome_tracked(&mut self.state.order_outcomes, &mut self.state.pruned_order_ids, outcome.clone());
                    return (ScriptResponse::Outcome { outcome, claim_seq }, true);
                }

                let suppress_fuel_advisory = !steps.is_empty()
                    && steps.iter().all(|ms| {
                        matches!(
                            ms.step,
                            Step::Flight(FlightTo::Object { .. } | FlightTo::Point { .. } | FlightTo::Outside { .. })
                                | Step::CrecheExit { .. }
                                | Step::CrecheBay {}
                                | Step::Flight(FlightTo::Dock { .. })
                                | Step::MergeSection { .. }
                                | Step::DetachSection { .. }
                                | Step::Install { .. }
                                | Step::InstallExterior { .. }
                                | Step::Uninstall { .. }
                                | Step::MoveModule { .. }
                                | Step::LinkModules { .. }
                                | Step::UnlinkModules { .. }
                                | Step::SetModuleOnline { .. }
                                | Step::Look { .. }
                                | Step::DeliverSection { .. }
                                | Step::LootNearby { .. }
                        )
                    });
                let advisory = (!suppress_fuel_advisory)
                    .then(|| self.fuel_headroom_with_overrides(&world.snap, fuel_reserve_kg, return_casts))
                    .flatten()
                    .and_then(|headroom| {
                        (headroom.ready_fuel_kg < headroom.bingo_floor_kg).then(|| {
                            format!(
                                "fuel advisory: {:.0} kg ready is below the {:.0} kg return-home reserve",
                                headroom.ready_fuel_kg, headroom.bingo_floor_kg
                            )
                        })
                    });

                let on_stranger = on_stranger.map(|b| *b);
                let on_escape = on_escape.map(|b| *b);
                for (label, policy) in [("on_stranger", &on_stranger), ("on_escape", &on_escape)] {
                    if let Some(p) = policy
                        && let Err(err) = CompiledPolicyFn::compile(p)
                    {
                        let outcome = OrderOutcome::refused(
                            &order_id,
                            "invalid_step",
                            format!("invalid {label} function: {err}"),
                            -1,
                        );
                        record_outcome_tracked(
                            &mut self.state.order_outcomes,
                            &mut self.state.pruned_order_ids,
                            outcome.clone(),
                        );
                        return (ScriptResponse::Outcome { outcome, claim_seq }, true);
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
                if !background && self.state.owner_held {
                    let outcome = OrderOutcome::refused(
                        &order_id,
                        "owner_stopped",
                        crate::machines::owner_held_refusal_message(
                            self.state.owner_held_reason.as_deref(),
                        ),
                        -1,
                    );
                    record_outcome_tracked(
                        &mut self.state.order_outcomes,
                        &mut self.state.pruned_order_ids,
                        outcome.clone(),
                    );
                    return (ScriptResponse::Outcome { outcome, claim_seq: None }, true);
                }
                if !background && !is_repeating_wreck_round {
                    let existing_holder: Option<(String, bool)> = self
                        .state
                        .script_claim
                        .as_ref()
                        .filter(|c| !c.is_lapsed(current_ms, CLAIM_LAPSE_MS))
                        .map(|c| (c.script_id.clone(), true))
                        .or_else(|| {
                            self.state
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
                            if let Some(claim) = &mut self.state.script_claim {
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
                                    record_outcome_tracked(
                        &mut self.state.order_outcomes,
                        &mut self.state.pruned_order_ids,
                        outcome.clone(),
                    );
                                    return (
                                        ScriptResponse::Outcome { outcome, claim_seq: None },
                                        true,
                                    );
                                }
                                ClaimMode::Next => {
                                    return (ScriptResponse::Queued { holder }, false);
                                }
                                ClaimMode::Replace => {
                                    if is_script {
                                        self.state.evict_script_claim(
                                            "claim_lost",
                                            "replaced by another script (--replace)",
                                        );
                                    } else {
                                        self.state.goals.retain(|g| g.background || g.id != holder);
                                        self.state.claim_epoch = self.state.claim_epoch.saturating_add(1);
                                    }
                                    let seq = self.state.claim_epoch.max(1);
                                    self.state.claim_epoch = seq;
                                    self.state.script_claim = Some(ScriptClaim {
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
                            && prev_seq != self.state.claim_epoch
                        {
                            remember_evicted(&mut self.state.evicted_scripts, script_id);
                            return (
                                ScriptResponse::Evicted {
                                    reason: "another holder flew the ship while claim was lapsed"
                                        .to_owned(),
                                },
                                true,
                            );
                        }
                        if let Some(lapsed) = self.state.script_claim.take()
                            && lapsed.script_id != script_id
                        {
                            remember_evicted(&mut self.state.evicted_scripts, lapsed.script_id);
                        }
                        let seq = if claim_seq == Some(self.state.claim_epoch) && self.state.claim_epoch > 0 {
                            self.state.claim_epoch
                        } else {
                            self.state.claim_epoch = self.state.claim_epoch.saturating_add(1);
                            self.state.claim_epoch
                        };
                        self.state.script_claim = Some(ScriptClaim {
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
                let Some(mut goal) = mission_to_active_goal(&order_id, priority, &sha, &steps) else {
                    let outcome = OrderOutcome::refused(&order_id, "invalid_step", "empty step list", 0);
                    record_outcome_tracked(
                        &mut self.state.order_outcomes,
                        &mut self.state.pruned_order_ids,
                        outcome.clone(),
                    );
                    return (ScriptResponse::Outcome { outcome, claim_seq: granted_seq }, true);
                };
                if let Some(why) = goal_missing_go_home_destination(&goal.goal, &self.options.overlay.fuel) {
                    let outcome = OrderOutcome::refused(&order_id, "missing_requirement", why, 0);
                    record_outcome_tracked(
                        &mut self.state.order_outcomes,
                        &mut self.state.pruned_order_ids,
                        outcome.clone(),
                    );
                    if !background {
                        self.state.refresh_script_claim_after_order(&script_id);
                    }
                    return (ScriptResponse::Outcome { outcome, claim_seq: granted_seq }, true);
                }
                if let Some(refusal) = crate::plan::check_cast_cap_for_goal(
                    self.client,
                    &goal.goal,
                    &world.snap,
                    Some(&self.atlas),
                    self.polls.cached_modules(),
                )
                .await
                {
                    let outcome = OrderOutcome::refused(
                        &order_id,
                        "low_capacitor",
                        refusal.message,
                        refusal.step_idx as i64,
                    );
                    record_outcome_tracked(
                        &mut self.state.order_outcomes,
                        &mut self.state.pruned_order_ids,
                        outcome.clone(),
                    );
                    if !background {
                        self.state.refresh_script_claim_after_order(&script_id);
                    }
                    return (ScriptResponse::Outcome { outcome, claim_seq: granted_seq }, true);
                }
                goal.order_id = Some(order_id.clone());
                goal.script_id = (!is_repeating_wreck_round).then(|| script_id.clone());
                goal.background = background;
                goal.requires = *requires;
                goal.when_attacked = when_attacked;
                goal.max_death_chance = max_death_chance;
                goal.raider_outlook_s = raider_outlook_s;
                goal.loot_kills = loot_kills.map(|set| *set);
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
                if self.options.log.is_some() {
                    goal.execution_id = Some(crate::telemetry::unique_id());
                }
                // An accepted new order supersedes any prior deferred failure of this script.
                self.state.pending_script_failures.remove(&script_id);
                self.state.goals.push(goal);
                self.state.goals.sort_by_key(|g| g.priority);

                if is_repeating_wreck_round {
                    let outcome = OrderOutcome::done(
                        &order_id,
                        advisory.as_deref().unwrap_or("repeating wreck_round queued on stack"),
                        0,
                        None,
                    );
                    record_outcome_tracked(
                        &mut self.state.order_outcomes,
                        &mut self.state.pruned_order_ids,
                        outcome.clone(),
                    );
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
        }
    }

    fn build_script_see_ship(&mut self, world: &ArbiterWorld) -> Value {
        let snap = &world.snap;
        let shield_up = self.polls.cached_abilities().is_some_and(shield::is_up);
        let at_home = self.options.overlay.fuel.is_at_home_point(
            snap.solar_system_id,
            snap.position,
        );
        let fitted = self
            .polls
            .cached_modules()
            .map(ghost_world::wire::parse_fitted_modules);
        let has_online_leap = fitted.as_ref().is_some_and(|f| f.has_online_leap);
        let measured_leap_mps = self
            .client
            .kept()
            .and_then(|k| k.leap.clone())
            .filter(|(id, _)| snap.ship_ball_id.as_deref() == Some(id.as_str()))
            .map(|(_, mps)| mps);
        let leap_max_speed_mps = if has_online_leap {
            measured_leap_mps
                .or_else(|| {
                    fitted
                        .as_ref()
                        .map(|f| f.estimated_leap_speed_mps)
                        .filter(|&s| s > 0.0)
                })
                .unwrap_or(0.0)
        } else {
            0.0
        };
        let shaded = snap.is_shaded(self.options.limits.sunlit_k);
        let moving = snap.speed >= 0.5 || world.ws.leaping;
        let casting = self.cast_plotted
            || self.state.own_cast_active
            || self
                .options
                .log
                .as_ref()
                .is_some_and(|l| world.now_ms < l.flight_watch().cast_busy_until_ms);
        let cool_floor_k = (snap.external_k + 25.0)
            .max(50.0)
            .min((snap.overheat_at_k - 100.0).max(50.0));
        let cooling = shaded
            && (snap.internal_k > cool_floor_k
                || snap.heat_grace > 0.0
                || snap.heat_triggered
                || self.escape.active
                || self.seek_shade.is_some());
        let recharging = (snap.capacitor_capacity > 0.0
            && snap.capacitor + 1.0 < snap.capacitor_capacity
            && snap.fuel.is_none_or(|f| f > 0.0))
            || self
                .state
                .goals
                .iter()
                .any(|g| matches!(g.steps().get(g.steps_done()), Some(GoalKind::RechargeCap { .. })));
        let hold = self.polls.cached_cargo().map(|cargo| {
            let containers = cargo["containers"]
                .as_array()
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let free_m3: f64 = containers
                .iter()
                .filter_map(|c| c["free"].as_f64())
                .map(|f| f.max(0.0))
                .sum();
            let capacity_m3: f64 = containers
                .iter()
                .filter_map(|c| c["capacity"].as_f64())
                .sum();
            let used_m3 = (capacity_m3 - free_m3).max(0.0);
            let item_count = cargo["items"].as_array().map_or(0, Vec::len);
            json!({
                "used_m3": (used_m3 * 100.0).round() / 100.0,
                "free_m3": (free_m3 * 100.0).round() / 100.0,
                "capacity_m3": (capacity_m3 * 100.0).round() / 100.0,
                "items": item_count,
            })
        });
        json!({
            "flight_step": true,
            "solar_system_id": snap.solar_system_id,
            "position": snap.position,
            "speed": snap.speed,
            "max_speed_mps": snap.max_speed,
            "moving": moving,
            "casting": casting,
            "cooling": cooling,
            "recharging": recharging,
            "hold": hold,
            "has_online_leap": has_online_leap,
            "leap_max_speed_mps": leap_max_speed_mps,
            "in_space": snap.in_space,
            "docked": world.ws.docked,
            "ship_lost": self.auto_respawn.is_ship_lost(),
            "respawn_phase": self.auto_respawn.current_phase(),
            "external_k": snap.external_k,
            "internal_k": snap.internal_k,
            "overheat_at_k": snap.overheat_at_k,
            "shaded": shaded,
            "hull_hp": snap.hull_hp,
            "hull_damage": snap.hull_damage,
            "capacitor": snap.capacitor,
            "capacitor_capacity": snap.capacitor_capacity,
            "fuel_kg": snap.fuel,
            "shield_up": shield_up,
            "at_home": at_home,
            "owner_held": self.state.owner_held,
            "owner_held_reason": self.state.owner_held_reason,
            "mode": self.logged.mode,
            "escaping": self.escape.active,
            "trip_heat_ship": build_trip_heat_ship(world),
            "leap_ship_params": world.ws.ship_params,
        })
    }

    async fn answer_script_see(
        &mut self,
        what: &str,
        world: &ArbiterWorld,
    ) -> crate::script_ipc::ScriptResponse {
        use crate::script_ipc::ScriptResponse;
        let snap = &world.snap;
        match what {
            "ship" => {
                if self.polls.cached_modules().is_none()
                    && let Ok(modules) = self.client.call("list_modules", json!({})).await
                {
                    self.polls.store_modules(modules, self.ticks);
                }
                ScriptResponse::Seen {
                    data: self.build_script_see_ship(world),
                }
            }
            "hold" => match self.client.call("list_cargo", json!({})).await {
                Ok(mut cargo) => {
                    let containers = cargo["containers"].as_array().cloned().unwrap_or_default();
                    let free_m3: f64 = containers
                        .iter()
                        .filter_map(|c| c["free"].as_f64())
                        .map(|f| f.max(0.0))
                        .sum();
                    let capacity_m3: f64 = containers
                        .iter()
                        .filter_map(|c| c["capacity"].as_f64())
                        .sum();
                    cargo["free_m3"] = json!((free_m3 * 100.0).round() / 100.0);
                    cargo["capacity_m3"] = json!((capacity_m3 * 100.0).round() / 100.0);
                    ScriptResponse::Seen { data: cargo }
                }
                Err(err) => ScriptResponse::Error {
                    reason: "execution_error".to_owned(),
                    text: format!("see(hold) failed: {err:#}"),
                },
            },
            "surroundings" => {
                let nearby = self
                    .client
                    .call(
                        "list_nearby",
                        json!({"distance": 100_000.0, "skip_category_ids": [2, 25, 54]}),
                    )
                    .await
                    .unwrap_or_else(|_| json!({}));
                let signatures = self
                    .client
                    .call("list_signatures", json!({}))
                    .await
                    .unwrap_or_else(|_| json!({}));
                ScriptResponse::Seen {
                    data: json!({
                        "players": snap.all_players,
                        "friends": snap.friends,
                        "aggressors": snap.aggressors,
                        "npcs": snap.npcs,
                        "nearby": nearby["objects"],
                        "signatures": signatures["signatures"],
                    }),
                }
            }
            "machines" => {
                let modules = self
                    .client
                    .call("list_modules", json!({}))
                    .await
                    .unwrap_or_else(|_| json!({}));
                ScriptResponse::Seen {
                    data: json!({
                        "modules": modules["modules"],
                        "active_jobs": self.state.active_jobs,
                    }),
                }
            }
            "sections" => {
                let kept = self.client.kept().map(|kept| (kept.hull, kept.sections.clone())).unwrap_or_default();
                let listed = match kept {
                    (HullSince::Listed, _) => self.client.call("list_sections", json!({})).await,
                    (HullSince::Cut, sections) if !sections.is_empty() => Ok(json!({"sections": sections})),
                    // The game would be silent here until it has them, and the ship would not be looked after.
                    _ => Err(anyhow!("the game still lists the Sections after the hull has changed, ask again in a minute")),
                };
                match listed {
                    Ok(data) => ScriptResponse::Seen { data },
                    Err(err) => ScriptResponse::Error {
                        reason: "execution_error".to_owned(),
                        text: format!("see(sections) failed: {err:#}"),
                    },
                }
            }
            "recipes" => self.collect_ship_recipes().await,
            other => ScriptResponse::Error {
                reason: "invalid_step".to_owned(),
                text: format!(
                    "unknown see() topic `{other}`; valid topics: {}",
                    crate::script::SEE_TOPICS.join(", ")
                ),
            },
        }
    }

    /// Queries `list_industry` and `list_recipes` for each distinct fitted industrial facility
    /// and merges the results into `{"recipes": [...]}` matching the catalog shape used by
    /// mission scripts (`recipe_id`, `name`, `kind`, `facilities`, `max_runs`, `run_seconds`,
    /// `inputs_per_run`, `outputs_per_run`).
    async fn collect_ship_recipes(&mut self) -> crate::script_ipc::ScriptResponse {
        use crate::script_ipc::ScriptResponse;
        use std::collections::{BTreeMap, BTreeSet};

        let industry = match self.client.call("list_industry", json!({})).await {
            Ok(data) => data,
            Err(err) => {
                return ScriptResponse::Error {
                    reason: "execution_error".to_owned(),
                    text: format!("see(recipes) failed: list_industry: {err:#}"),
                };
            }
        };

        // Group fitted industrial modules by facility name, preferring online modules first so we
        // query `list_recipes` once per distinct facility type and fall back to a sibling module
        // only if the first call errors.
        let mut facility_groups: Vec<(String, Vec<(u64, bool)>)> = Vec::new();
        for module in industry["modules"].as_array().into_iter().flatten() {
            let Some(module_id) = module["module_id"].as_u64() else {
                continue;
            };
            let facility = module["name"]
                .as_str()
                .or_else(|| module["type_name"].as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .unwrap_or_else(|| format!("module:{module_id}"));
            let online = module["online"].as_bool().unwrap_or(true);
            if let Some((_, entries)) = facility_groups.iter_mut().find(|(name, _)| *name == facility)
            {
                if !entries.iter().any(|(id, _)| *id == module_id) {
                    entries.push((module_id, online));
                }
            } else {
                facility_groups.push((facility, vec![(module_id, online)]));
            }
        }

        let mut merged: BTreeMap<u64, (serde_json::Map<String, Value>, BTreeSet<String>)> =
            BTreeMap::new();

        for (facility, mut candidates) in facility_groups {
            candidates.sort_by_key(|(id, online)| (!*online, *id));
            let mut listed = None;
            let mut last_err = None;
            for (module_id, _) in candidates {
                match self
                    .client
                    .call("list_recipes", json!({"module_id": module_id}))
                    .await
                {
                    Ok(data) => {
                        listed = Some(data);
                        break;
                    }
                    Err(err) => last_err = Some((module_id, err)),
                }
            }
            let Some(listed) = listed else {
                if let Some((module_id, err)) = last_err {
                    return ScriptResponse::Error {
                        reason: "execution_error".to_owned(),
                        text: format!(
                            "see(recipes) failed for {facility} ({module_id}): {err:#}"
                        ),
                    };
                }
                continue;
            };

            let facility_label = (!facility.starts_with("module:")).then_some(facility.as_str());
            for row in listed["recipes"].as_array().into_iter().flatten() {
                let Some(src) = row.as_object() else {
                    continue;
                };
                let Some(recipe_id) = src.get("recipe_id").and_then(Value::as_u64) else {
                    continue;
                };

                let mut normalized = src.clone();
                normalized
                    .entry("name".to_owned())
                    .or_insert_with(|| Value::String(String::new()));
                normalized
                    .entry("kind".to_owned())
                    .or_insert_with(|| Value::String(String::new()));
                let new_max_runs = normalized
                    .get("max_runs")
                    .and_then(Value::as_u64)
                    .unwrap_or(1);
                normalized.insert("max_runs".to_owned(), json!(new_max_runs));
                let run_seconds = normalized
                    .get("run_seconds")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0);
                normalized.insert("run_seconds".to_owned(), json!(run_seconds));

                let inputs: Vec<Value> = normalized
                    .get("inputs_per_run")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .enumerate()
                    .filter_map(|(idx, slot)| {
                        let mut obj = slot.as_object()?.clone();
                        obj.entry("index".to_owned()).or_insert_with(|| json!(idx));
                        if !obj.contains_key("name") {
                            let fallback = obj
                                .get("type_name")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_owned();
                            obj.insert("name".to_owned(), Value::String(fallback));
                        }
                        obj.entry("unit".to_owned())
                            .or_insert_with(|| Value::String("units".to_owned()));
                        obj.entry("type_id".to_owned()).or_insert(Value::Null);
                        if !obj.get("traits").is_some_and(Value::is_array) {
                            obj.insert("traits".to_owned(), json!([]));
                        }
                        if !obj.get("qualifying_types").is_some_and(Value::is_array) {
                            obj.insert("qualifying_types".to_owned(), json!([]));
                        }
                        Some(Value::Object(obj))
                    })
                    .collect();
                normalized.insert("inputs_per_run".to_owned(), Value::Array(inputs));

                let outputs: Vec<Value> = normalized
                    .get("outputs_per_run")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .enumerate()
                    .filter_map(|(idx, slot)| {
                        let mut obj = slot.as_object()?.clone();
                        obj.entry("index".to_owned()).or_insert_with(|| json!(idx));
                        if !obj.contains_key("name") {
                            let fallback = obj
                                .get("type_name")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_owned();
                            obj.insert("name".to_owned(), Value::String(fallback));
                        }
                        obj.entry("unit".to_owned())
                            .or_insert_with(|| Value::String("units".to_owned()));
                        obj.entry("type_id".to_owned()).or_insert(Value::Null);
                        Some(Value::Object(obj))
                    })
                    .collect();
                normalized.insert("outputs_per_run".to_owned(), Value::Array(outputs));

                let mut facilities = BTreeSet::new();
                if let Some(existing_facs) = normalized.get("facilities").and_then(Value::as_array)
                {
                    for f in existing_facs {
                        if let Some(s) = f.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                            facilities.insert(s.to_owned());
                        }
                    }
                }
                if let Some(label) = facility_label {
                    facilities.insert(label.to_owned());
                }

                if let Some((existing_obj, existing_facs)) = merged.get_mut(&recipe_id) {
                    existing_facs.extend(facilities);
                    let prev_max = existing_obj
                        .get("max_runs")
                        .and_then(Value::as_u64)
                        .unwrap_or(1);
                    if new_max_runs > prev_max {
                        existing_obj.insert("max_runs".to_owned(), json!(new_max_runs));
                    }
                } else {
                    merged.insert(recipe_id, (normalized, facilities));
                }
            }
        }

        let recipes: Vec<Value> = merged
            .into_values()
            .map(|(mut obj, facs)| {
                obj.insert(
                    "facilities".to_owned(),
                    Value::Array(facs.into_iter().map(Value::String).collect()),
                );
                Value::Object(obj)
            })
            .collect();

        ScriptResponse::Seen {
            data: json!({"recipes": recipes}),
        }
    }

    // ---- The beginning and the end of a session ----

    /// Gives the ship the name that the overlay wants for it.
    async fn rename_ship(&mut self) {
        if let Some(name) = self.options.overlay.preferred_ship_name.as_deref().filter(|name| !name.trim().is_empty()) {
            let _ = execute_rename_ship(self.client, name).await;
        }
    }

    /// Ends the session when it is asked to stop, before any other order, or when it has had all its ticks.
    async fn stop_if_asked(&mut self) -> Option<DaemonReport> {
        if let Some(reason) = self.is_asked(stop_requested) {
            self.stop_own_flight().await;
            if self.state.set_owner_held(&format!("daemon_stopped: {reason}")) {
                self.save();
            }
            self.has_done_as_asked();
            self.options.log_decision("daemon_stopped", json!({"reason": reason}));
            self.status.last_event = Some(format!("stop: {reason}"));
            let report = self.end("stopped", Some(reason.clone()));
            self.tell_hooks("stop", &json!({"reason": reason}));
            return Some(report);
        }
        let had_all = self.daemon.is_some_and(|daemon| daemon.max_ticks > 0 && self.ticks >= daemon.max_ticks);
        if had_all {
            self.release_helm(false).await;
        }
        had_all.then(|| self.end("idle_done", None))
    }

    /// Returns `Some(reason)` when the ship is not at a safe boundary for an automatic update
    /// swap: requires no active escape, open safety chain, in-flight order, P0/P1 safety or
    /// daemon maintenance order, Leap, cast, beam, fight-back, or manual flight, and either:
    /// - behind a raised Displacement Shield at rest with reactor fuel (`>= 5 kg`) so the shield
    ///   stays up across the ~15 s swap regardless of sunlight or players in view, or
    /// - at rest in shade (or docked) with no lock, weapon fire, dangerous raiders, or hostile or
    ///   closing player threat in view (harmless parked/non-closing strangers do not block).
    ///
    /// Active stacked or script/coordinator missions do not block swapping at a safe boundary
    /// between in-flight steps: `daemon_state.json` preserves the mission and its progress so the
    /// replacement daemon carries on afterwards.
    fn auto_swap_busy_reason(&self, tick: &Tick) -> Option<String> {
        let shield_up = self.polls.cached_abilities().is_some_and(shield::is_up);
        let shielded_at_rest = shield_up
            && tick.world.snap.speed <= 5.0
            && tick.world.snap.fuel.is_some_and(|kg| kg >= 5.0);
        if self.escape.active || (!shielded_at_rest && !tick.world.chain_state.is_closed()) {
            return Some("escape or open safety chain".into());
        }
        if self.is_order_out() {
            return Some("order in flight".into());
        }
        if self.is_asked(park_requested).is_some() {
            return Some("park hold requested".into());
        }
        if tick.orders.iter().any(|o| o.priority < 2) {
            return Some("safety or daemon order queued on this tick".into());
        }
        if self.ship.leap.is_some() {
            return Some("Leap under way".into());
        }
        if self.ship.flown_by_hand {
            return Some("ship flown by hand".into());
        }
        if self.fight_helm.is_some() || self.options.fight_track.watched().is_some() {
            return Some("fight-back active".into());
        }
        if tick.world.active_feral_fight.as_ref().is_some_and(|f| f.fight) {
            return Some("feral fight active".into());
        }
        if self.state.breaks_off_from.is_some() {
            return Some("breaking off from attacker".into());
        }
        if self.polls.cached_beam_state.as_ref().is_some_and(|b| b["firing"] == true) {
            return Some("beam firing".into());
        }
        if self.cast_plotted {
            return Some("cast plotted or active".into());
        }
        if self.state.goals.iter().any(ActiveGoal::has_pending_can_handoff) {
            return Some("uncollected jettisoned can handoff".into());
        }
        if shielded_at_rest {
            return None;
        }
        if tick.is_attacked
            || !tick.world.snap.aggressors.is_empty()
            || self.signals.locked_by.load(std::sync::atomic::Ordering::Acquire)
            || self.signals.attacked_by.load(std::sync::atomic::Ordering::Acquire)
            || self.signals.incoming_combat_hit.load(std::sync::atomic::Ordering::Acquire)
            || tick
                .world
                .snap
                .all_players
                .iter()
                .any(|ship| ship.targeting_me || ship.attacking_me)
        {
            return Some("lock or weapon fire".into());
        }
        if tick.world.snap.in_space {
            if !tick.world.snap.is_shaded(self.options.limits.sunlit_k) {
                return Some(format!("not in shade ({:.1} K)", tick.world.snap.external_k));
            }
            if tick.world.snap.speed > 5.0 {
                return Some(format!("ship moving ({:.1} m/s)", tick.world.snap.speed));
            }
        }
        if tick.world.snap.raid.as_ref().is_some_and(|r| r.must_leave()) {
            return Some("dangerous raiders in view".into());
        }
        if tick.world.snap.danger.as_ref().is_some_and(|d| d.must_leave()) {
            return Some("dangerous players in view".into());
        }
        if tick.world.ws.threats.known_hostile_evade {
            return Some("hostile player threat in view".into());
        }
        for ship in &tick.world.snap.all_players {
            if ship.npc
                || ship.empty_hull
                || ship.friend
                || ship.is_shielded_non_aggressor()
                || !crate::exec::can::within_can_threat_range(ship.distance_m)
                || ship
                    .pilot_id
                    .is_some_and(|pid| self.options.overlay.is_never_attack(pid))
            {
                continue;
            }
            let closing = self.contacts.is_closing(&ship.ball_id);
            if matches!(
                self.options.overlay.evaluate_pilot_threat(ship, closing),
                crate::overlay::PilotThreatAction::Evade { .. }
            ) {
                return Some(format!("hostile player \"{}\" in view", ship.label()));
            }
            if closing {
                return Some(format!("closing player \"{}\" in view", ship.label()));
            }
            if !self.contacts.has_motion_sample(&ship.ball_id) {
                return Some(format!("new player \"{}\" in view (checking motion)", ship.label()));
            }
        }
        None
    }

    /// Ends the session for a swap of the binary, which Windows only lets go of when the process ends. It waits until
    /// the ship is safe and no order is out that must not go out twice (and for `safe_only` auto-update swaps, until
    /// the ship is at a full safe rest moment with no cast plotted, or the pilot is on the respawn screen with no live
    /// ship and writer lease released).
    async fn hand_over_if_asked(&mut self, tick: Option<&Tick>) -> Option<DaemonReport> {
        let (reason, safe_only, no_relaunch) = self
            .options
            .control_file
            .as_deref()
            .and_then(swap_request_full)?;
        if let Some(tick) = tick {
            if self.escape.active || !tick.world.chain_state.is_closed() || self.is_order_out() {
                self.status.last_event = Some("swap_waiting_for_safe_boundary".into());
                return None;
            }
            if safe_only {
                if let Some(busy) = self.auto_swap_busy_reason(tick) {
                    self.status.last_event = Some(format!("auto_swap_waiting: {busy}"));
                    return None;
                }
                if crate::safety::is_cast_plotted(self.client).await {
                    self.status.last_event = Some("auto_swap_waiting: cast plotted".into());
                    return None;
                }
            }
            self.stop_own_flight().await;
        } else if self.is_order_out() {
            self.status.last_event = Some("swap_waiting_for_safe_boundary".into());
            return None;
        }
        self.has_done_as_asked();
        self.save_atlas();
        let event = format!("swap: {reason}");
        self.status.last_event = Some(event.clone());
        self.options
            .log_decision("daemon_stopped", json!({"reason": event}));
        let mut report = self.end("ready_for_swap", Some(event));
        if no_relaunch {
            report.exit_code = Some(SWAP_RELAUNCH_EXIT_CODE);
        }
        self.tell_hooks("swap", &json!({"reason": reason, "no_relaunch": no_relaunch}));
        Some(report)
    }

    /// Polls opt-in `auto_update.json` beside `status_file`, checks for newer builds off-thread at
    /// `interval_s`, and spawns a detached self-swap helper once the ship reaches a safe rest moment
    /// (or while waiting on the respawn screen with no live ship).
    async fn watch_auto_update(&mut self, tick: Option<&Tick>) {
        let Some(daemon) = self.daemon else { return };
        let Some(fetcher) = daemon.auto_update_fetcher.clone() else { return };

        // Reload auto_update.json at most every 5 s so operators can toggle --auto / --auto-off live.
        if self
            .auto_update
            .last_cfg_poll
            .is_none_or(|at| at.elapsed() >= Duration::from_secs(5))
        {
            self.auto_update.last_cfg_poll = Some(Instant::now());
            self.auto_update.cfg = load_auto_update(&daemon.status_file);
        }

        // Collect any finished off-thread update check.
        if self.auto_update.in_flight.as_ref().is_some_and(|h| h.is_finished())
            && let Some(handle) = self.auto_update.in_flight.take()
        {
            self.auto_update.last_check = Some(Instant::now());
            self.auto_update.last_check_ms = Some(now_ms());
            match handle.await {
                Ok(Ok(Some(staged))) => {
                    self.auto_update.last_check_error = None;
                    if self.auto_update.staged.as_ref().is_some_and(|old| old.id == staged.id) {
                        let _ = std::fs::remove_dir_all(&staged.cleanup_dir);
                    } else {
                        if let Some(old) = self.auto_update.staged.replace(staged) {
                            let _ = std::fs::remove_dir_all(&old.cleanup_dir);
                        }
                        self.auto_update.last_wait_reason = None;
                        if let Some(cur) = self.auto_update.staged.as_ref() {
                            self.options.log_decision(
                                "auto_update_staged",
                                json!({"version": cur.version, "id": cur.id}),
                            );
                            self.options.say(&format!(
                                "auto-update staged {} ({}); waiting for safe boundary to swap",
                                cur.version, cur.id
                            ));
                        }
                    }
                }
                Ok(Ok(None)) => {
                    self.auto_update.last_check_error = None;
                }
                Ok(Err(err)) => {
                    let msg = format!("{err:#}");
                    if self.auto_update.last_check_error.as_deref() != Some(msg.as_str()) {
                        self.auto_update.last_check_error = Some(msg.clone());
                        self.options.log_decision("auto_update_check_error", json!({"error": msg}));
                    }
                }
                Err(err) => {
                    let msg = format!("auto-update task panicked: {err}");
                    self.options.log_decision("auto_update_check_error", json!({"error": msg}));
                }
            }
        }

        // Reap an exited swap helper early so a failed swap attempt does not stall mission dispatch
        // for the full 90 s timeout window.
        if let Some(child) = self.auto_update.swap_child.as_mut()
            && let Ok(Some(_)) = child.try_wait()
        {
            self.auto_update.swap_child = None;
            self.auto_update.swap_spawned_at = None;
        }

        let Some(cfg) = self.auto_update.cfg.clone().filter(|c| c.enabled) else {
            if let Some(old) = self.auto_update.staged.take() {
                let _ = std::fs::remove_dir_all(&old.cleanup_dir);
            }
            return;
        };

        // Drop a staged update if it was added to skipped (e.g. after a failed swap attempt).
        if self
            .auto_update
            .staged
            .as_ref()
            .is_some_and(|staged| cfg.skipped.iter().any(|s| s == &staged.id))
        {
            if let Some(old) = self.auto_update.staged.take() {
                let _ = std::fs::remove_dir_all(&old.cleanup_dir);
            }
            self.auto_update.swap_spawned_at = None;
            return;
        }

        // Wait while a previously spawned swap helper is still finishing its handoff.
        if self.auto_update_swapping_now() {
            return;
        }

        let interval = Duration::from_secs(cfg.interval_s.max(MIN_AUTO_UPDATE_INTERVAL_S));

        // Launch a non-blocking update check when due and nothing is staged or in flight;
        // always return while nothing is staged yet (including while a check is still in flight).
        if self.auto_update.staged.is_none() {
            if self.auto_update.in_flight.is_none()
                && self.auto_update.last_check.is_none_or(|at| at.elapsed() >= interval)
            {
                let cfg_clone = cfg.clone();
                self.auto_update.in_flight = Some(tokio::task::spawn_blocking(move || fetcher.fetch(&cfg_clone)));
            }
            return;
        }

        // Drop a stale staged handle whose file was already removed.
        if self
            .auto_update
            .staged
            .as_ref()
            .is_some_and(|staged| !staged.staged_exe.exists())
        {
            self.auto_update.staged = None;
            self.auto_update.swap_spawned_at = None;
            return;
        }

        // A verified binary is staged: wait for a verified safe boundary (or confirmed respawn
        // wait with no in-flight order), then hand off to a detached swap helper running our
        // current known-good executable. While waiting longer than `interval`, refresh in the
        // background so a newer release replaces the stale staged binary.
        let busy_reason = if let Some(tick) = tick {
            if let Some(busy) = self.auto_swap_busy_reason(tick) {
                Some(busy)
            } else if crate::safety::is_cast_plotted(self.client).await {
                Some("cast plotted".to_owned())
            } else {
                None
            }
        } else if self.is_order_out() {
            Some("order in flight".to_owned())
        } else {
            None
        };
        if let Some(busy) = busy_reason {
            if self.auto_update.last_wait_reason.as_deref() != Some(busy.as_str()) {
                self.auto_update.last_wait_reason = Some(busy.clone());
                self.options.log_decision("auto_update_waiting", json!({"reason": busy}));
            }
            if self.auto_update.in_flight.is_none()
                && self.auto_update.last_check.is_none_or(|at| at.elapsed() >= interval)
            {
                let cfg_clone = cfg.clone();
                self.auto_update.in_flight = Some(tokio::task::spawn_blocking(move || fetcher.fetch(&cfg_clone)));
            }
            return;
        }

        let Some(ref exe_str) = self.status.exe_path else {
            let busy = "missing executable path".to_owned();
            if self.auto_update.last_wait_reason.as_deref() != Some(busy.as_str()) {
                self.auto_update.last_wait_reason = Some(busy.clone());
                self.options.log_decision("auto_update_waiting", json!({"reason": busy}));
            }
            return;
        };
        if !cfg.no_relaunch && self.status.launch_args.is_empty() {
            let busy = "missing launch args".to_owned();
            if self.auto_update.last_wait_reason.as_deref() != Some(busy.as_str()) {
                self.auto_update.last_wait_reason = Some(busy.clone());
                self.options.log_decision("auto_update_waiting", json!({"reason": busy}));
            }
            return;
        }
        let Some(staged) = self.auto_update.staged.take() else { return };
        self.write_status();
        let exe = PathBuf::from(exe_str);
        let mut args = vec![
            "daemon".to_owned(),
            "swap".to_owned(),
            "--control".to_owned(),
            daemon.control_file.to_string_lossy().into_owned(),
            "--status".to_owned(),
            daemon.status_file.to_string_lossy().into_owned(),
            "--replace".to_owned(),
            staged.staged_exe.to_string_lossy().into_owned(),
            "--target".to_owned(),
            exe_str.clone(),
            "--reason".to_owned(),
            format!("auto-update to {}", staged.version),
            "--timeout-s".to_owned(),
            "60".to_owned(),
            "--safe-only".to_owned(),
            "--skip-on-fail".to_owned(),
            staged.id.clone(),
            "--cleanup-dir".to_owned(),
            staged.cleanup_dir.to_string_lossy().into_owned(),
        ];
        if cfg.no_relaunch {
            args.push("--no-relaunch".to_owned());
        }
        let helper_log = daemon.status_file.with_extension("autoupdate.stderr.txt");
        match spawn_detached_process(&exe, &args, Some(&helper_log)) {
            Ok(child) => {
                self.auto_update.swap_child = Some(child);
                self.auto_update.swap_spawned_at = Some(Instant::now());
                self.auto_update.last_wait_reason = None;
                self.status.safe_to_restart = Some(false);
                self.sync_auto_update_status();
                self.write_status();
                self.options.log_decision(
                    "auto_update_swapping",
                    json!({
                        "from_sha": crate::GIT_SHA,
                        "to_version": staged.version,
                        "to_id": staged.id,
                    }),
                );
                self.options.say(&format!(
                    "auto-update swapping at safe boundary to {}",
                    staged.version
                ));
            }
            Err(err) => {
                let msg = format!("{err:#}");
                self.auto_update.staged = Some(staged);
                self.auto_update.swap_spawned_at = Some(Instant::now());
                self.options.log_decision("auto_update_swap_error", json!({"error": msg}));
            }
        }
    }

    /// Leaves the goals to the next session, and `state` in the status file.
    fn end(&mut self, state: &str, stop_reason: Option<String>) -> DaemonReport {
        (0..self.kills.len()).rev().for_each(|at| self.leave_kill(at));
        self.save();
        self.status.state = state.into();
        self.status.at_rest = false;
        self.status.safe_to_restart = Some(false);
        self.sync_auto_update_status();
        self.status.updated_ms = now_ms();
        self.write_status();
        DaemonReport {
            ticks: self.ticks,
            guard_escapes: self.status.guard_escapes,
            stack_runs: self.status.stack_runs,
            stopped_cleanly: true,
            stop_reason,
            exit_code: None,
        }
    }

    /// True when a human pilot or external writer holds manual control (as opposed to the daemon
    /// running an owner-stacked foreground mission).
    fn manual_owner_hold(&self) -> bool {
        self.ship.flown_by_hand
            || (self.state.owner_held
                && self.state.owner_held_reason.as_deref()
                    != Some("owner added a foreground mission to the stack"))
    }

    /// Stops the ship (and aborts any plotted or charging cast), unless the flight is another
    /// program's: the daemon keeps the lease for as long as its own lasts.
    async fn stop_own_flight(&mut self) {
        self.release_helm(false).await;
        if self.manual_owner_hold() {
            return;
        }
        self.check_orphan_cast = true;
        self.orphan_cast_from_cancel = true;
        if self.client.holds_lease() {
            let (plotted, under_way) = crate::safety::cast_activity(self.client).await;
            if plotted || under_way {
                let _ = self.client.call("cast_abort", json!({})).await;
            }
            let _ = self.client.call("stop", json!({})).await;
        }
    }

    /// Checks for and aborts any unowned plotted or charging cast after startup/reconnect or
    /// mission cancellation/replacement. Returns `true` when an unowned cast is still active
    /// (for example already committed into transit) so no new mission step begins until it is
    /// gone or has landed.
    ///
    /// Never runs while a human pilot or external writer holds manual control (`flown_by_hand`,
    /// `daemon_stopped`, or `lease_taken`), so a manual cast is never aborted and stale cancel
    /// flags cannot linger across manual flight. Owner-stacked foreground missions and persisted
    /// co-pilot/coordinator `script_claim`s still run this check because the daemon itself flies
    /// those orders and scripts can only cast through `Session::execute`.
    async fn clear_orphan_cast(&mut self, tick: &mut Tick) -> bool {
        let has_cancelling = self.state.goals.iter().any(|g| g.cancelling);
        if self.manual_owner_hold() && !has_cancelling {
            self.check_orphan_cast = false;
            self.orphan_cast_from_cancel = false;
            self.orphan_cast_wait_since = None;
            return false;
        }
        if !(self.state.own_cast_active
            || has_cancelling
            || (self.check_orphan_cast
                && (!self.state.goals.is_empty() || self.orphan_cast_from_cancel)))
            || self.is_order_out()
            || self.escape.active
        {
            return false;
        }
        let finish_clear = |session: &mut Self, tick: &mut Tick| {
            let mut dirty = session.state.own_cast_active;
            session.state.own_cast_active = false;
            session.check_orphan_cast = false;
            session.orphan_cast_from_cancel = false;
            session.orphan_cast_wait_since = None;
            session.cast_plotted = false;
            tick.world.ws.cast_plotted = false;
            let done = session.state.finish_cancelling_script_orders();
            if !done.is_empty() {
                dirty = true;
                session
                    .failures
                    .retain(|id, _| session.state.goals.iter().any(|g| g.id == *id));
                for (script_id, order_id) in done {
                    session.options.log_decision(
                        "script_order_cancelled",
                        json!({
                            "script_id": script_id,
                            "order_id": order_id,
                            "after_cast": true,
                        }),
                    );
                }
            }
            if dirty {
                session.save();
            }
        };
        let (plotted, under_way) = crate::safety::cast_activity(self.client).await;
        if !plotted && !under_way {
            finish_clear(self, tick);
            return false;
        }
        if self.claim_lease(&tick.world).await {
            let aborted = self.client.call("cast_abort", json!({})).await;
            self.options.log_decision(
                "orphan_cast_aborted",
                json!({
                    "plotted": plotted,
                    "under_way": under_way,
                    "ok": aborted.is_ok(),
                    "error": aborted.err().map(|e| format!("{e:#}")),
                }),
            );
        }
        let (plotted2, under_way2) = crate::safety::cast_activity(self.client).await;
        if !plotted2 && !under_way2 {
            finish_clear(self, tick);
            return false;
        }
        if self.daemon.is_none() && !has_cancelling {
            // Standalone one-shot `run_mission` already aborted once; do not loop forever when a
            // synthetic client or failing single step keeps reporting an active cast.
            finish_clear(self, tick);
            return false;
        }
        let since = *self.orphan_cast_wait_since.get_or_insert_with(Instant::now);
        let timeout_s = if has_cancelling { 120 } else { 60 };
        if since.elapsed() >= Duration::from_secs(timeout_s) {
            self.options.log_decision(
                "orphan_cast_wait_timeout",
                json!({"plotted": plotted2, "under_way": under_way2, "waited_s": since.elapsed().as_secs()}),
            );
            finish_clear(self, tick);
            return false;
        }
        self.cast_plotted = true;
        tick.world.ws.cast_plotted = true;
        if self.options.log.is_some() {
            self.operations.pause(&self.state.goals, Wait::CastCharging);
        }
        true
    }

    // ---- The files beside the stack ----

    /// Takes up the overlay and the duel policy again when their files have changed.
    fn reload_files(&mut self) {
        if let Some(path) = self.daemon.and_then(|daemon| daemon.overlay_path.as_deref())
            && let written @ Some(_) = overlay_written(path)
            && self.options.overlay.written != written
        {
            let last_good = self.options.overlay.sibling_never_attack.clone();
            let read = crate::overlay::load_overlay_preserving_never_attack(path, &last_good)
                .and_then(|(overlay, never_err)| overlay.fuel.validate_missions().map(|_| (overlay, never_err)));
            match read {
                Ok((overlay, never_err)) => {
                    if let Some(err) = never_err {
                        self.options.log_decision(
                            "never_attack_refused",
                            json!({"error": err, "kept_ids": overlay.sibling_never_attack.len()}),
                        );
                    }
                    let what = json!({
                        "avoid_zones": overlay.avoid_zones.len(),
                        "avoid_pilots": overlay.avoid_pilots.len(),
                        "pilot_profiles": overlay.pilot_profiles.len(),
                        "known_weapons": overlay.arms.known_pilots(),
                        "sibling_never_attack": overlay.sibling_never_attack.len(),
                        "creches": overlay.creches.keys().collect::<Vec<_>>(),
                        "when_attacked": overlay.when_attacked,
                        "shield_at_rest": overlay.shield_at_rest,
                        "shields_path": overlay.shields_path,
                        "min_slugs": overlay.slugs.effective_min_slugs(),
                    });
                    self.options.log_decision("overlay_reloaded", what);
                    if overlay.slugs != self.options.overlay.slugs {
                        self.ship.slugs = SlugWatch::default();
                    }
                    self.options.overlay = Arc::new(overlay);
                    self.apply_overlay();
                }
                Err(error) => {
                    Arc::make_mut(&mut self.options.overlay).written = written;
                    self.options.log_decision("overlay_refused", json!({"error": format!("{error:#}")}));
                }
            }
        }
        if let Some(path) = &self.duel_policy_path
            && let Ok(written) = std::fs::metadata(path).and_then(|file| file.modified())
            && self.duel_policy_written != Some(written)
        {
            self.duel_policy_written = Some(written);
            // One that cannot be read leaves the last one in place.
            match DuelPolicy::load(path) {
                Ok(policy) => {
                    let what = json!({
                        "schema": policy.schema,
                        "valid_until_utc": policy.valid_until_utc,
                        "us_ship_item_id": policy.us_ship_item_id,
                        "us_fit_modules": policy.us_fit_modules.as_ref().map(Vec::len),
                        "pilots": policy.pilots.len(),
                        "ships": policy.ships.len(),
                    });
                    self.options.log_decision("duel_policy_reloaded", what);
                    self.log_left_out(&policy);
                    self.loaded_duel_policy = Some(Arc::new(policy));
                    if !self
                        .duel_mismatch_key
                        .as_deref()
                        .is_some_and(|k| k.starts_with("other_hull:"))
                    {
                        self.duel_mismatch_key = None;
                    }
                    self.reconcile_duel_policy();
                }
                Err(error) => self.options.log_decision("duel_policy_refused", json!({"error": format!("{error:#}")})),
            }
        }
        self.reload_landmarks();
    }

    /// Loads or hot-reloads `<overlay_dir>/landmarks.json` (or beside `atlas.json`) when present
    /// and modified, merging stars, gate links, watcher hazards, and named landmarks into `self.atlas`.
    fn reload_landmarks(&mut self) {
        let Some(path) = self.landmarks_path.clone() else {
            return;
        };
        let Ok(written) = std::fs::metadata(&path).and_then(|file| file.modified()) else {
            return;
        };
        if self.landmarks_written == Some(written) {
            return;
        }
        self.landmarks_written = Some(written);
        match ghost_world::LandmarksTable::load(&path) {
            Ok(Some(table)) => {
                let landmark_count: usize =
                    table.systems.values().map(|s| s.landmarks.len()).sum::<usize>() + table.landmarks.len();
                self.atlas.merge_landmarks(&table);
                self.options.log_decision(
                    "landmarks_reloaded",
                    json!({
                        "systems": table.systems.len(),
                        "landmarks": landmark_count,
                        "gates": table.gates.len(),
                        "updated_ms": table.updated_ms,
                    }),
                );
            }
            Ok(None) => {}
            Err(error) => {
                self.options.log_decision("landmarks_refused", json!({"error": format!("{error:#}")}));
            }
        }
    }

    /// Reconciles `loaded_duel_policy` against the flown ship's `ship_item_id` and cached
    /// `list_modules` fit. On mismatch, logs `duel_policy_mismatch` once and treats the table as
    /// absent (`limits.duel_policy = None`).
    fn reconcile_duel_policy(&mut self) {
        let Some(policy) = self.loaded_duel_policy.clone() else {
            return;
        };
        if !policy.has_identity_labels() {
            if !self.limits.duel_policy.as_ref().is_some_and(|cur| Arc::ptr_eq(cur, &policy)) {
                self.limits.duel_policy = Some(policy);
                self.apply_overlay();
            }
            self.duel_mismatch_key = None;
            return;
        }
        let ship_item_id = self.polls.ship_item_id();
        let fit_modules = self.polls.cached_modules().map(DuelPolicy::canonical_fit_modules);
        // Wait until live ship/modules telemetry has been observed before declaring a mismatch.
        if (policy.us_ship_item_id.is_some() && ship_item_id.is_none())
            || (policy.us_fit_modules.is_some() && fit_modules.is_none())
        {
            if self.limits.duel_policy.is_some() {
                self.limits.duel_policy = None;
                self.apply_overlay();
            }
            return;
        }
        if let (Some(table_id), Some(cur_id)) = (policy.us_ship_item_id, ship_item_id)
            && table_id != cur_id
        {
            if self.limits.duel_policy.is_some() {
                self.limits.duel_policy = None;
                self.apply_overlay();
            }
            let key = format!("other_hull:{table_id}:{cur_id}");
            if self.duel_mismatch_key.as_deref() != Some(key.as_str()) {
                self.duel_mismatch_key = Some(key);
                self.options.log_decision(
                    "duel_policy_other_hull",
                    json!({
                        "table_ship_item_id": table_id,
                        "current_ship_item_id": cur_id,
                    }),
                );
            }
            return;
        }
        match policy.identity_mismatch(ship_item_id, fit_modules.as_deref()) {
            Some(reason) => {
                if self.limits.duel_policy.is_some() {
                    self.limits.duel_policy = None;
                    self.apply_overlay();
                }
                if self.duel_mismatch_key.as_deref() != Some(reason.as_str()) {
                    self.duel_mismatch_key = Some(reason.clone());
                    self.options.log_decision(
                        "duel_policy_mismatch",
                        json!({
                            "reason": reason,
                            "table_ship_item_id": policy.us_ship_item_id,
                            "current_ship_item_id": ship_item_id,
                            "table_modules": policy.us_fit_modules.as_ref().map(Vec::len),
                            "current_modules": fit_modules.as_ref().map(Vec::len),
                        }),
                    );
                }
            }
            None => {
                self.duel_mismatch_key = None;
                if !self.limits.duel_policy.as_ref().is_some_and(|cur| Arc::ptr_eq(cur, &policy)) {
                    self.limits.duel_policy = Some(policy);
                    self.apply_overlay();
                }
            }
        }
    }

    /// Goes by what the overlay says now.
    fn apply_overlay(&mut self) {
        let options = &mut self.options;
        let overlay_path = self.daemon.and_then(|daemon| daemon.overlay_path.as_deref());
        let given = self.daemon.and_then(|daemon| daemon.duel_policy_path.clone());
        self.duel_policy_path = given.or_else(|| {
            options
                .overlay
                .duel_policy_path
                .as_deref()
                .map(|raw| crate::overlay::resolve_overlay_relative(raw, overlay_path))
        });
        let atlas_wreck = self.daemon.and_then(|d| d.atlas_path.as_deref()).map(wreck_table_beside);
        let overlay_wreck = overlay_path.map(wreck_table_beside);
        let fetches_wreck = options.overlay.fetch.iter().any(|e| {
            let clean = e.file.trim().trim_start_matches("./").trim_start_matches(".\\");
            clean == "wreck-fields.json"
        });
        options.wreck_table = match (atlas_wreck, overlay_wreck) {
            (Some(a), Some(o)) if fetches_wreck || (!a.exists() && o.exists()) => Some(o),
            (Some(a), _) => Some(a),
            (None, o) => o,
        };
        let atlas_landmarks = self
            .daemon
            .and_then(|d| d.atlas_path.as_deref())
            .map(crate::overlay::landmarks_path_beside);
        let overlay_landmarks = overlay_path.map(crate::overlay::landmarks_path_beside);
        let fetches_landmarks = options.overlay.fetch.iter().any(|e| {
            let clean = e.file.trim().trim_start_matches("./").trim_start_matches(".\\");
            clean == "landmarks.json"
        });
        let next_landmarks = match (overlay_landmarks, atlas_landmarks) {
            (Some(o), Some(a)) if fetches_landmarks || o.exists() || !a.exists() => Some(o),
            (Some(_), Some(a)) => Some(a),
            (Some(o), None) => Some(o),
            (None, a) => a,
        };
        if self.landmarks_path != next_landmarks {
            self.landmarks_path = next_landmarks;
            self.landmarks_written = None;
        }
        let cli_shields = self.daemon.and_then(|daemon| daemon.shields_path.clone());
        let mut base = SafetyLimits { parked_ok: true, ..self.limits.clone() };
        base.shield_feed = cli_shields.map(|path| Arc::new(crate::shields::ShieldFeed::new(path)));
        options.limits = options.overlay.tighten_limits(base);
    }

    /// Puts into `limits` what the ship has to stand raiders with, how fast it turns to leave them, and by what the mission
    /// that flies has it leave them. That holds during the escape too, which would end at once otherwise.
    fn tell_of_the_ship(&self, limits: &mut SafetyLimits, solar_system_id: u64) {
        if let Some(limit) = self.active_max_death_chance_override(solar_system_id) {
            limits.max_raid_death_chance = Some(limit);
        }
        let set_by = |goals: &[ActiveGoal]| {
            let goal = want_ship(goals, solar_system_id).next();
            goal.map_or((None, None), |goal| (goal.raider_outlook_s, goal.max_gear_loss_chance))
        };
        let (outlook_s, gear_loss_chance) = match self.stack.peek_goals(&self.state, &self.options) {
            Some(goals) => set_by(&goals),
            None => set_by(&self.state.goals),
        };
        limits.raider_outlook_s = outlook_s.unwrap_or(limits.raider_outlook_s);
        limits.max_gear_loss_chance = gear_loss_chance.unwrap_or(limits.max_gear_loss_chance);
        limits.has_cast_gear = self.polls.has_casting_gear();
        let modules = self.polls.cached_modules();
        limits.has_repair_unit = modules.is_some_and(has_repair_unit);
        limits.is_unarmed = modules.is_some_and(|modules| ghost_world::wire::weapons(modules).is_empty());
        limits.turn_s = self.polls.cached_tau_s().map_or(0.0, ghost_world::safety_filter::half_turn_seconds);
    }

    // ---- The look at the game ----

    /// Looks at the game. Nothing comes of it while the ship is between two systems, or when the lease has been claimed
    /// anew, because the next orders have to go by a look from after that.
    async fn observe(&mut self) -> Result<Option<Tick>> {
        if self.signals.take_object_changed() {
            self.polls.notify_object_event();
        }
        if self.signals.take_dock_changed() {
            self.forget_modules();
        }
        if self.signals.take_industry_job_ready() {
            self.ship.machines_tick = 0;
        }
        if self.signals.has_pending_loss() {
            let respawn = self.client.call("get_respawn_state", json!({})).await.ok();
            self.signals.resolve_pending_loss(
                respawn.as_ref(),
                (now_ms() / 1_000) as i64,
                self.ship.system,
                self.options.log.as_ref(),
            );
        }
        if let Some(cause) = self.signals.take_confirmed_ship_lost() {
            self.handle_ship_lost(&cause);
        }
        if self.daemon.is_some()
            && self.signals.take_respawn_event()
            && self
                .auto_respawn
                .handle_respawn_or_char_select(
                    self.client,
                    self.options.character_name.as_deref(),
                    self.options.limits.self_character_id,
                    false,
                    &self.options,
                )
                .await
        {
            self.enter_auto_respawn_wait().await;
            return Ok(None);
        }

        // Engage or release the Leap under way first, because at 7 km/s a late release overshoots.
        if let Some(leap) = self.ship.leap.take() {
            let flees = leap.flees();
            let look = leap.look(self.client, &self.options).await;
            self.ship.leap = look.ongoing;
            if look.permanent_refusal {
                self.ship.fitted.leap_id = None;
                self.polls.invalidate_modules();
                self.polls.forget_abilities();
                self.escape.note_leap_unavailable(now_ms());
            } else if look.refused {
                self.escape.note_leap_refused(now_ms());
            } else {
                if look.blocked {
                    self.escape.note_shade_leap_blocked_at(now_ms(), look.blocked_line);
                } else if self.ship.leap.is_none() {
                    self.escape.note_leap_usable();
                }
                self.escape.has_fled |= flees && self.ship.leap.is_none();
            }
        }

        let mut limits = self.options.limits.clone();
        let system = self.ship.system.unwrap_or(0);
        limits.indoors = is_indoors(&self.state.goals, system);
        self.tell_of_the_ship(&mut limits, system);
        // An escape goes on until the raiders in view could not kill the ship any more, and leads away from them.
        limits.flee_raiders |= self.escape.active || flees_raiders(&self.state.goals, system);
        // Once the ship gets away from raiders, each who attacks it counts. So does each when a flight without the daemon
        // is over, after which nobody looks after the ship.
        let first = want_ship(&self.state.goals, system).next();
        let ends = self.outcome.is_some() && self.state.goals.is_empty();
        limits.flees_locks = self.escape.active || ends || first.is_some_and(|goal| flees_locks(&goal.goal));
        limits.stands_raiders =
            !self.escape.active && !ends && !limits.flees_locks && first.is_none_or(|goal| stands_raiders(&goal.goal));
        // The first look after a spar still goes by it. What the partner has done until then counts no more.
        let is_left = self.state.breaks_off_from.is_some();
        let partner = partner(&self.state.goals, system).filter(|_| !is_left);
        limits.spars_with = partner.clone().or_else(|| self.spars_with.clone()).filter(|_| !is_left);
        if !self.escape.active && !is_left && limits.spars_with.is_none() {
            limits.pilot_target = self
                .stack
                .peek_pilot_target(&self.state, system, &self.options)
                .or_else(|| first_step(&self.state.goals, system).and_then(|step| pilot_target_for(step, &self.options)));
        }
        if !is_left {
            let eff_when_attacked = self.active_when_attacked(system);
            if (!self.escape.active || eff_when_attacked != WhenAttacked::Leave)
                && let Some(limit) = self.active_max_death_chance_override(system)
            {
                limits.accept_death_chance(limit);
            }
            let peeked_armed_order = match self.stack.peek_goals(&self.state, &self.options) {
                Some(goals) => want_ship(&goals, system).next().is_some_and(|g| is_armed_player_fight(&g.goal)),
                None => first.is_some_and(|goal| is_armed_player_fight(&goal.goal)),
            };
            let armed_order = !self.escape.active
                && (limits.pilot_target.is_some_and(|(_, unarmed)| !unarmed) || peeked_armed_order);
            limits.in_fight = armed_order || (self.ship.in_duel && eff_when_attacked != WhenAttacked::Leave);
        }
        limits.breaks_off_from = self.state.breaks_off_from.clone();
        let min_stagger = self.tick_interval.saturating_sub(Duration::from_millis(50));
        let subsecond = std::mem::take(&mut self.woke_early_for_script)
            && self.last_stagger_at.is_some_and(|at| at.elapsed() < min_stagger);
        if !subsecond {
            self.last_stagger_at = Some(Instant::now());
        }
        self.polls.set_subsecond_tick(subsecond);
        let extra_observe_tokens = self.script_wake_budget.take_observe_extra();
        let observe_cost = if self.ticks == 1 {
            20.0
        } else {
            ScriptWakeBudget::BASE_OBSERVE_COST
                + if subsecond { 0.0 } else { 1.0 }
                + extra_observe_tokens
        };
        self.script_wake_budget.charge(observe_cost);
        let (mut snap, extras) = match read_live_tick_batch(self.client, &limits, &mut self.polls).await {
            Err(err) if is_system_loading(&err) => {
                self.wait_for_system().await;
                return Ok(None);
            }
            Err(err) => {
                if let Some(log) = &self.options.log {
                    log.look(Look::Respawn);
                }
                if self.daemon.is_some()
                    && err.downcast_ref::<gmind_client::GameError>().is_some()
                    && self
                        .auto_respawn
                        .handle_respawn_or_char_select(
                            self.client,
                            self.options.character_name.as_deref(),
                            self.options.limits.self_character_id,
                            true,
                            &self.options,
                        )
                        .await
                {
                    self.enter_auto_respawn_wait().await;
                    return Ok(None);
                }
                return Err(err);
            }
            Ok(look) => {
                let docked = look
                    .1
                    .dock_status
                    .as_ref()
                    .is_some_and(|d| d["docked"] == true);
                let suspicious_dead = (!look.0.in_space && !docked)
                    || look.0.position.is_none()
                    || (look.0.hull_hp + look.0.hull_damage > 0.0
                        && look.0.hull_hp <= look.0.hull_damage);
                let handled_respawn = if self.daemon.is_some()
                    && (suspicious_dead || self.auto_respawn.is_active())
                {
                    self.auto_respawn
                        .handle_respawn_or_char_select(
                            self.client,
                            self.options.character_name.as_deref(),
                            self.options.limits.self_character_id,
                            false,
                            &self.options,
                        )
                        .await
                } else if self.daemon.is_some() && self.auto_respawn.probe_due() {
                    self.auto_respawn
                        .probe_death_screen_only(self.client, &self.options)
                        .await
                } else {
                    false
                };
                if handled_respawn {
                    self.enter_auto_respawn_wait().await;
                    return Ok(None);
                }
                if !suspicious_dead {
                    self.auto_respawn.note_healthy_tick();
                    if let Some(payload) = self
                        .session_state
                        .update(json!({"state": "in_game"}), Instant::now())
                    {
                        self.options.log_decision("session_state", payload);
                    }
                }
                look
            }
        };
        snap.heat_triggered = ghost_world::thermal::filter_stale_heat_triggered(
            &mut self.stale_heat_triggered,
            snap.heat_triggered,
            snap.heat_armed,
            snap.heat_grace,
        );
        if let (Some(log), Some(id)) = (&self.options.log, self.polls.ship_item_id()) {
            log.ship(id);
        }
        if let Some(cur_id) = self.polls.ship_item_id() {
            if let Some(prev_id) = self.last_live_ship_item_id
                && prev_id != cur_id
            {
                let intentional_board = self.state.goals.iter().any(|g| {
                    matches!(
                        g.steps().get(g.steps_done()),
                        Some(GoalKind::DelegatedStep { step, .. })
                            if matches!(step.as_ref(), Step::BoardShip { .. })
                    )
                });
                if !intentional_board {
                    self.handle_ship_lost(&format!(
                        "ship hull changed from {prev_id} to {cur_id}"
                    ));
                }
            }
            self.last_live_ship_item_id = Some(cur_id);
        }
        self.reconcile_duel_policy();
        if limits.spars_with.is_none()
            && let Some((pilot_id, _)) = limits.pilot_target
            && let Some(ship) = snap.friends.iter().find(|ship| ship.pilot_id == Some(pilot_id))
        {
            limits.spars_with = Some(ship.ball_id.clone());
        }
        self.spars_with = partner;
        self.options.fight_track.watch_friends(&snap.friends);
        if let Some(left) = self.state.breaks_off_from.as_deref() {
            match snap.listed(left) {
                Some(ship) if !self.escape.active && limits.is_out_of_reach(ship) => self.clear_left(),
                Some(_) => self.left_missing = 0,
                None => {
                    self.left_missing = self.left_missing.saturating_add(1);
                    if !self.escape.active && self.left_missing >= LEFT_MISSING_LOOKS {
                        self.clear_left();
                    }
                }
            }
        }
        if extras.new_ship {
            self.ship = Aboard::default();
            self.grid_look.clear_scan();
            self.opportunities.clear();
            self.state.pending_refine_drop.clear();
            self.state.drop_after_refine.clear();
            self.signals.clear_cloak();
            self.options.gun_power.forget();
        }
        let is_first_look = self.status.ticks == 0;
        self.status.ticks = self.ticks;
        self.status.updated_ms = now_ms();
        self.status.solar_system_id = Some(snap.solar_system_id);
        self.status.external_k = Some(snap.external_k);
        // A swap waits for it, and a step that begins now may keep the loop for minutes.
        if is_first_look {
            self.write_status();
        }
        self.note_events(&snap).await;

        // Right after a jump the game has the ship in space without a ball or a place for 1 to 3 s, while it loads the
        // new system. An order would go by a ship at [0, 0, 0].
        if snap.in_space && snap.ship_ball_id.is_none() && snap.position.is_none() {
            self.wait_for_system().await;
            return Ok(None);
        }
        // The client takes no such order before the ship has loaded.
        if std::mem::take(&mut self.stops_drawing) && Box::pin(stop_drawing(self.client)).await {
            self.state.stopped_drawing.clone_from(&self.options.instance_id);
            self.save();
        }
        self.look_for_the_log(&snap);

        let mut ws = self.world_state(&mut snap, &extras).await;
        if ws.docked || snap.speed >= 0.5 {
            self.signals.clear_cloak();
        }
        // Verify tribe-only Pipe 1 signal attribution BEFORE note_attacks drains self.signals so
        // an unseen sniper or non-tribe attacker can never be masked by a nearby tribe mate.
        let base_hull_peek = self
            .ship
            .base_hull
            .map_or(snap.hull_damage, |(b, last)| b - (last - snap.hull_damage).max(0.0));
        let verified_graze = if !self.escape.active
            && !self.signals.tells_of_hull_low()
            && !self.contacts.has_closing_stranger(&snap)
        {
            crate::friends::harmless_tribe_graze(&snap, base_hull_peek, &limits).filter(|_| {
                let tribe_ids: HashSet<&str> = snap
                    .aggressors
                    .iter()
                    .filter(|s| s.tribe_member)
                    .map(|s| s.ball_id.as_str())
                    .collect();
                let tribe_names: HashSet<&str> = snap
                    .aggressors
                    .iter()
                    .filter(|s| s.tribe_member && !s.name.is_empty())
                    .map(|s| s.name.as_str())
                    .collect();
                crate::friends::hits_are_tribe_only(self.client, &snap, &tribe_names)
                    && self
                        .signals
                        .forget_tribe_graze(&tribe_ids, &tribe_names, !snap.aggressors.is_empty())
            })
        } else {
            None
        };
        let (mut is_attacked, mut base_hull, hull_low) = self.note_attacks(&snap, &mut ws, &limits);
        if !self.escape.active
            && !hull_low
            && let Some(graze) = verified_graze
        {
            let key = (graze.ball_id.clone(), snap.hull_damage.round() as i64);
            if self.ship.last_friendly_graze.as_ref() != Some(&key) {
                self.ship.last_friendly_graze = Some(key);
                self.options.log_decision("friendly_fire_graze", graze.to_json());
                self.options.say(&graze.summary());
            }
            is_attacked = false;
            ws.threats.attacking_me = false;
            ws.threats.under_active_fire = false;
            ws.threats.targeting_me = false;
            ws.threats.hull_damage_rose = false;
            snap.aggressors.clear();
            snap.all_players.retain(|p| !p.tribe_member);
            snap.hit_by_another = false;
            // Suppress escape on this tick while preserving `self.ship.base_hull` so sustained
            // tribe fire crossing the 5% cumulative cap still escalates to a full escape.
            base_hull = snap.hull_damage;
        }

        // Before the ContactTracker runs, so that `parked_ok` of a new mission's step counts from its first tick on.
        let before_fg_ids: Vec<String> = self
            .state
            .goals
            .iter()
            .filter(|g| !g.background)
            .map(|g| g.id.clone())
            .collect();
        let changes = self.stack.follow(&mut self.state, &mut self.failures, &mut self.status, None, &self.options);
        if before_fg_ids
            .iter()
            .any(|id| !self.state.goals.iter().any(|g| g.id == *id))
        {
            self.check_orphan_cast = true;
            self.orphan_cast_from_cancel = true;
        }
        self.cancel_removed_under_way();
        self.operations.sync(&mut self.state.goals, self.options.log.as_ref(), false);
        if let Some(outcome) = &mut self.outcome {
            outcome.reloads.extend(changes);
        }
        // The stack can have named a step inside a structure only now, or the ship may be physically
        // inside an enclosing structure (e.g. a Creche during fit/dock steps), or lack boosters for
        // its Leap. Never fire a multi-km Company Leap into Creche walls or on a boosterless Leap.
        let docked_now = extras.dock_status.as_ref().is_some_and(|d| d["docked"] == true);
        let has_online_leap =
            ws.ship_params.has_online_leap || self.ship.fitted.leap_id.is_some();
        let physically_indoors = self
            .detect_inside_enclosing_structure(&snap, docked_now, has_online_leap)
            .await;
        self.escape.indoors = physically_indoors;
        ws.indoors = physically_indoors;
        ws.shade_leap_blocked = snap.is_shaded(limits.sunlit_k)
            && self.escape.shade_leap_blocked_here(
                now_ms(),
                snap.position.unwrap_or(ws.pos),
            );
        let modules_stranded = self
            .polls
            .cached_modules()
            .is_some_and(|m| ghost_world::wire::parse_fitted_modules(m).stranded);
        if physically_indoors || modules_stranded {
            snap.strand();
        }
        let parked_ok = active_step_parked_ok(&self.state.goals, snap.solar_system_id);
        limits.parked_ok_limit = parked_ok;
        let beside_parked = active_step_beside_parked(&self.state.goals, snap.solar_system_id);
        if beside_parked {
            limits.beside_parked = true;
        }
        if !snap.stranded {
            let active_threat = !snap.aggressors.is_empty()
                || !snap.stronger.is_empty()
                || snap.all_players.iter().any(|p| p.attacking_me || p.targeting_me);
            let leap_active = self.ship.leap.is_some() || ws.leaping || self.escape.active;
            let needs_active_verify =
                beside_parked && snap.all_players.iter().any(|p| !p.speed_known);
            let needs_passive_observe = !active_threat
                && snap.all_players.iter().any(|p| {
                    !p.speed_known && crate::safety::may_qualify_for_parked_odds(p, &limits, snap.hull_hp)
                });
            if needs_active_verify {
                let mut samples = self.options.known_ship_speeds();
                Box::pin(crate::safety::verify_unknown_player_speeds(
                    self.client,
                    &mut snap,
                    &mut samples,
                    Duration::from_secs(1),
                ))
                .await;
                self.options.keep_ship_speeds(samples);
                crate::safety::rejudge_company(&mut snap, &limits);
            } else if needs_passive_observe {
                let mut samples = self.options.known_ship_speeds();
                let updated = Box::pin(crate::safety::observe_unknown_player_speeds(
                    self.client,
                    &mut snap,
                    &mut samples,
                    &limits,
                    leap_active,
                ))
                .await;
                if updated || beside_parked || (snap.thermal_model.is_some() && !snap.all_players.is_empty()) {
                    crate::safety::rejudge_company(&mut snap, &limits);
                }
                if !leap_active {
                    crate::safety::wait_for_speeds(&mut snap, &limits, &samples);
                }
                self.options.keep_ship_speeds(samples);
            } else if beside_parked || (snap.thermal_model.is_some() && !snap.all_players.is_empty()) {
                crate::safety::rejudge_company(&mut snap, &limits);
            }
        }
        // Tick-1 defensive duel promotion: when a calm ship with defend/fight policy is attacked by an
        // opponent we would fight (not itself stronger than peacetime leave_on_sight_above) while a
        // 10%-50% non-attacking newcomer is in view, evaluate company under PROBABLE_LOSS before
        // ContactTracker and EscapeMode run so it stays in a winning fight without a 1-tick retreat lag.
        let attacker_is_stronger = snap.stronger.iter().any(|s| {
            snap.aggressors.iter().any(|a| !a.npc && a.ball_id == s.ball_id)
                || self.lens_tracker.was_hit_by(&s.name)
        });
        if !limits.in_fight
            && !is_left
            && !self.escape.active
            && !attacker_is_stronger
            && self.active_when_attacked(snap.solar_system_id) != WhenAttacked::Leave
            && (snap.aggressors.iter().any(|a| !a.npc)
                || ws.threats.under_active_fire
                || ws.threats.attacking_me
                || ws.threats.hull_damage_rose
                || self.lens_tracker.last_attacker_display().is_some())
        {
            let mut trial_limits = limits.clone();
            trial_limits.in_fight = true;
            let mut trial_snap = snap.clone();
            crate::safety::rejudge_company(&mut trial_snap, &trial_limits);
            let saved_draw = self.fight_draw.clone();
            let trial_duel = self.assess_duel(&trial_snap, &ws);
            if trial_duel.as_ref().is_some_and(|duel| duel.gate_pass) {
                limits.in_fight = true;
                snap.danger = trial_snap.danger;
                snap.stronger = trial_snap.stronger;
                self.ship.in_duel = true;
            } else {
                self.fight_draw = saved_draw;
            }
        }
        let log = self.options.log.as_ref();
        let _ = self.contacts.evaluate_tick(&snap, &limits, &self.options.overlay, &mut ws, log);
        let active_pilot = match first_step(&self.state.goals, snap.solar_system_id) {
            Some(Step::KiteDrill { pilot: Some(pid), unarmed, .. }) if *unarmed != Some(true) => Some(*pid),
            _ => None,
        };
        for (payload, summary) in self.opportunities.observe(
            &snap,
            &limits,
            self.limits.duel_policy.as_deref(),
            &self.options.overlay,
            active_pilot,
            self.ship.in_duel,
            now_ms(),
            Instant::now(),
        ) {
            self.options.log_decision("target_opportunity", payload);
            self.options.say(&summary);
        }
        self.see_raiders(&mut snap, &limits, is_attacked || ws.threats.hull_damage_rose).await;
        mark_raid(self.client, &mut ws, &snap);
        leap_from_left(&mut ws, &snap, &limits);
        self.remember_places(&mut ws);
        self.find_modules(&extras);
        self.record_shade(&snap, &ws);

        let headroom = self.fuel_headroom(&snap);
        let prints_fuel = self.daemon.is_some() && self.options.overlay.fuel.effective_auto_print();
        let urgent_fuel = prints_fuel
            && headroom.as_ref().is_some_and(|fuel| fuel.below_preemptive_threshold && fuel.recommended_print.is_some());
        let stock_fuel = prints_fuel
            && self
                .options
                .overlay
                .fuel
                .effective_keep_ready_kg()
                .is_some_and(|keep_kg| headroom.as_ref().is_some_and(|fuel| fuel.print_up_to(keep_kg).is_some()));
        let pre_departure_fuel = prints_fuel
            && headroom.as_ref().is_some_and(|hr| {
                self.pre_departure_fuel_target(&snap, hr)
                    .is_some_and(|target| hr.ready_fuel_kg < target)
            });
        let own_fuel = prints_fuel && is_own_print(&self.state, &self.ship.machines);
        let wants_fuel = urgent_fuel || pre_departure_fuel;
        let home_tank_target = self.home_tank_target_kg(&snap, ws.docked);
        let home_fuel = prints_fuel
            && home_tank_target
                .is_some_and(|cap| headroom.as_ref().is_some_and(|fuel| fuel.print_up_to(cap).is_some()));
        let slugs_below = self.daemon.is_some()
            && self.options.overlay.slugs.effective_min_slugs().is_some_and(|floor| {
                self.polls
                    .cached_modules()
                    .zip(self.polls.cached_cargo())
                    .is_some_and(|(m, c)| count_slugs_aboard(Some(m), c).total < floor)
            });
        let own_slugs = self.daemon.is_some() && is_own_slug_print(&self.state, &self.ship.machines);
        self.look_at_machines(
            urgent_fuel || pre_departure_fuel || stock_fuel || home_fuel || own_fuel || slugs_below || own_slugs,
            snap.solar_system_id,
        )
        .await;
        if (urgent_fuel || pre_departure_fuel || stock_fuel || home_fuel || slugs_below)
            && !self.is_order_out()
            && let Some(cargo) = self.polls.cached_cargo()
        {
            ensure_mission_recipes(self.client, &self.state, &self.ship.machines, cargo, &mut self.ship.recipes).await;
        }

        // Attach active planned flight path (blocking step plan, raw script `fly_to`, or pending
        // active travel/route/shade destination) so `chain` compares continuing on path against
        // turning back to shade instead of blindly preempting safe sunlit flights.
        if let Some(target) = self.script_fly_target
            && (!snap.in_space
                || ws.docked
                || snap.speed < 1.0
                || norm(sub(target, ws.pos)) <= 150.0)
        {
            self.script_fly_target = None;
        }
        if let Ok(pf) = self.options.planned_flight.lock()
            && pf.is_some()
        {
            ws.planned_flight = pf.clone();
        } else if !self.escape.active && snap.in_space && !ws.docked {
            let moving_flight = if snap.speed >= 1.0 {
                self.script_fly_target.or_else(|| self.ordered_flight.map(|(pt, _)| pt))
            } else {
                None
            };
            let candidate_dest: Option<(Vec3, bool, bool)> = moving_flight
                .map(|pt| {
                    let is_shade = ws.atlas_shades.iter().any(|&s| norm(sub(s, pt)) <= 700.0);
                    (pt, is_shade, false)
                })
                .or_else(|| {
                    fn first_step(goal: &GoalKind) -> Option<&Step> {
                        match goal {
                            GoalKind::DelegatedStep { step, completed: false, .. } => Some(step),
                            GoalKind::Sequence { steps, cursor } => {
                                steps.get(*cursor).and_then(first_step)
                            }
                            _ => None,
                        }
                    }
                    self.state.goals.iter().find_map(|g| {
                        let step = first_step(&g.goal)?;
                        match step {
                            Step::Flight(FlightTo::Point { point: pt, .. }) => {
                                let is_shade =
                                    ws.atlas_shades.iter().any(|&s| norm(sub(s, *pt)) <= 700.0);
                                // (without a Leap, `fly_point` stops in shade on the way only on a far flight)
                                let may_stop = ws.ship_params.has_online_leap
                                    || norm(sub(*pt, ws.pos)) >= gmind_spec::solids::REACH_M;
                                Some((*pt, is_shade, !ws.indoors && may_stop))
                            }
                            Step::Call { command, arguments, .. } if command == "fly_to" => {
                                let x = arguments["x"].as_f64()?;
                                let y = arguments["y"].as_f64()?;
                                let z = arguments["z"].as_f64()?;
                                if x.is_finite() && y.is_finite() && z.is_finite() {
                                    let pt = [x, y, z];
                                    let is_shade = ws
                                        .atlas_shades
                                        .iter()
                                        .any(|&s| norm(sub(s, pt)) <= 700.0);
                                    Some((pt, is_shade, false))
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        }
                    })
                });
            if let Some((dest, goal_is_shade, allow_leap)) = candidate_dest {
                let mut thermal = ws.thermal_model();
                if !snap.is_shaded(limits.sunlit_k) {
                    thermal.sunlit_external_k = snap.external_k;
                }
                let shades = crate::exec::shade::exact_shade_points(&ws);
                let active_injury_limit = self
                    .state
                    .goals
                    .iter()
                    .find(|g| !g.background)
                    .and_then(|g| g.max_shell_injuries)
                    .filter(|v| v.is_finite() && *v >= 0.0)
                    .unwrap_or(f64::INFINITY);
                // A flight indoors, a short one without a Leap and a raw `fly_to` make no cooling stops in shade, so
                // pass `candidate_shades` only when multi-hop Leap planning (`allow_leap`) applies.
                let req = ghost_world::route_opt::FlightPlanRequest {
                    start: ws.pos,
                    goal: dest,
                    goal_label: "active_flight",
                    goal_in_shade: goal_is_shade,
                    start_in_shade: snap.is_shaded(limits.sunlit_k),
                    candidate_shades: if allow_leap { &shades } else { &[] },
                    shadows: None,
                    ship: &ws.ship_params,
                    thermal: &thermal,
                    initial_internal_k: ws.internal_k,
                    initial_grace: ws.heat_grace,
                    initial_heat_triggered: ws.heat_triggered,
                    initial_shell_points: ws.shell_points,
                    shell_points_cap: ws.shell_points_cap,
                    overheat_at_k: ws.overheat_at_k,
                    max_total_salves: ws.thermal_salves,
                    max_peak_grace: ghost_world::thermal::SAFE_PEAK_GRACE,
                    max_shell_injuries: active_injury_limit,
                    desired_gap_m: 100.0,
                    allow_leap,
                    min_leap_m: ghost_world::safety_filter::BACKUP_LEAP_MIN_DISTANCE_M,
                    escape_cap_reserve_mj: Some(ws.ship_params.cap_max_mj * 0.08),
                };
                let plan = ghost_world::route_opt::plan_flight(&req);
                if plan.reachable {
                    let first_hop = plan.hops.first();
                    let first_expected = first_hop
                        .map_or(plan.expected_shell_injuries, |h| h.expected_shell_injuries);
                    let first_budget = if first_expected <= 0.01 {
                        0.0
                    } else {
                        first_expected.min(active_injury_limit)
                    };
                    ws.planned_flight = Some(ghost_world::PlannedFlightPath {
                        goal: first_hop.map_or(dest, |h| h.to),
                        goal_in_shade: first_hop
                            .map_or(goal_is_shade, |h| h.is_cooling_stop || goal_is_shade),
                        remaining_s: first_hop.map_or(plan.total_flight_s, |h| h.flight_s),
                        peak_internal_k: first_hop.map_or(plan.peak_internal_k, |h| h.peak_internal_k),
                        peak_grace: first_hop.map_or(plan.peak_grace, |h| h.peak_grace),
                        expected_shell_injuries: first_expected,
                        survives: plan.survives,
                        leap_speed_mps: if allow_leap
                            && !ws.indoors
                            && ws.ship_params.has_online_leap
                            && first_hop.is_none_or(|h| h.uses_leap)
                        {
                            ws.ship_params.leap_speed_mps
                        } else {
                            0.0
                        },
                        max_shell_injuries: first_budget,
                        initial_shell_points: ws.shell_points,
                        cap_recharge_mw: ws.cap_recharge_mw,
                    });
                } else if moving_flight.is_some() {
                    // For raw script `fly_to` points (even if above grace budget), still pass the
                    // direct forecast so PSF compares continuing vs turning back to shade.
                    let d = norm(sub(dest, ws.pos));
                    let cruise = ws.ship_params.cruise_speed_mps.max(25.0);
                    let survives = plan.direct_peak_k
                        < SafetyCalibration::default().critical_temp_ceiling_k
                        && ws.shell_points + plan.direct_expected_injuries
                            < ws.shell_points_cap;
                    ws.planned_flight = Some(ghost_world::PlannedFlightPath {
                        goal: dest,
                        goal_in_shade: goal_is_shade,
                        remaining_s: d / cruise,
                        peak_internal_k: plan.direct_peak_k,
                        peak_grace: plan.direct_peak_grace,
                        expected_shell_injuries: plan.direct_expected_injuries,
                        survives,
                        leap_speed_mps: 0.0,
                        max_shell_injuries: 0.0,
                        initial_shell_points: ws.shell_points,
                        cap_recharge_mw: ws.cap_recharge_mw,
                    });
                }
            }
        }

        let has_cast_gear = self
            .polls
            .cached_modules()
            .is_some_and(|m| ghost_world::wire::parse_fitted_modules(m).has_casting_gear);
        self.options
            .has_cast_gear
            .store(has_cast_gear, std::sync::atomic::Ordering::Relaxed);

        let envelope = RiskEnvelope {
            parked_ok: parked_ok.filter(|_| snap.danger.is_none() && !snap.stranded),
            ..RiskEnvelope::default()
        };
        let chain_state = chain(&ws, &envelope, &SafetyCalibration::default());
        self.log_chain(&ws, &envelope, &chain_state);

        if self.heartbeat.take_reclaimed() {
            self.status.last_event = Some("lease_reclaimed_reobserving".into());
            self.write_status();
            return Ok(None);
        }

        let craft_held_reason =
            craft_player_hold_with_limits(&snap, ws.docked, &self.options.overlay.avoid_pilots, Some(&limits))
                .map(|(_, reason)| reason.to_owned());
        let active_duel_assessment = self.assess_duel(&snap, &ws);
        self.ship.in_duel = active_duel_assessment.as_ref().is_some_and(|duel| duel.gate_pass);
        let (active_feral_fight, feral_must_escape) = if active_duel_assessment.is_none() {
            self.assess_ferals(&snap, &ws, &limits)
        } else {
            self.ship.feral_fight.start_hull_left = None;
            self.ship.feral_fight.seen_ids.clear();
            self.ship.feral_fight.killed = 0;
            (None, false)
        };
        let in_shade_or_cool = snap.is_shaded(self.options.limits.sunlit_k)
            || snap.overheat_at_k <= 0.0
            || snap.external_k + SafetyCalibration::default().idle_heat_offset_k
                < snap.overheat_at_k;
        self.last_shell_status = (
            snap.shell_points,
            snap.shell_points_cap.max(1.0),
            in_shade_or_cool,
            snap.heat_triggered,
        );
        self.options.poll_flight_shell(
            snap.shell_points,
            snap.shell_points_cap,
            snap.heat_triggered,
            in_shade_or_cool,
        );
        let fitted = &self.ship.fitted;
        let world = ArbiterWorld {
            tick: self.ticks,
            now_ms: now_ms(),
            snap,
            ws,
            chain_state,
            industry: self.ship.machines.clone(),
            fitted_leap_id: fitted.leap_id.clone(),
            fitted_weapon_id: fitted.weapon_id.clone(),
            fitted_weapon_range_m: fitted.weapon_range_m,
            fitted_weapon_aimed: fitted.weapon_aimed,
            has_cast_gear: self.polls.has_casting_gear(),
            craft_held_reason,
            ship_is_busy: false,
            active_duel_assessment,
            active_feral_fight,
            feral_must_escape,
        };
        self.log_trip_heat_ship(&world);
        // No leg of this session holds a Leap that was already running, so nothing would let it go,
        // and the game refuses every fly_to until something does.
        if self.ticks == 1 && world.ws.leaping {
            let _ = self.client.call("stop", json!({})).await;
        }
        Ok(Some(Tick {
            world,
            base_hull,
            is_attacked,
            envelope,
            headroom,
            wants_fuel,
            fuel_hold_goal: None,
            orders: Vec::new(),
            held: Vec::new(),
            safety_held_goals: HashSet::new(),
            blocked_slots: HashSet::new(),
            held_own_move: false,
            held_escape_move: false,
            is_out_of_date: false,
        }))
    }

    /// Waits, for a tick at most, until the ship is in the system it has come to. Until then it can do nothing, and a
    /// whole look every moment is more than the game answers.
    async fn wait_for_system(&mut self) {
        self.status.ticks = self.ticks;
        self.status.updated_ms = now_ms();
        self.status.safe_to_restart = Some(false);
        self.sync_auto_update_status();
        self.status.last_event = Some("system_loading_wait".into());
        self.write_status();
        if let Some(payload) = self
            .session_state
            .update(json!({"state": "loading"}), Instant::now())
        {
            self.options.log_decision("session_state", payload);
        }
        let tick_ends = Instant::now() + self.tick_interval;
        while Instant::now() < tick_ends {
            self.signals.wait_or_timeout(SOON.min(self.tick_interval)).await;
            let ship = self.client.call("get_ship_state", json!({})).await.unwrap_or_default();
            if !ship["ball_id"].is_null() {
                return;
            }
        }
    }

    /// Has the modules looked up again, because they may have changed.
    fn forget_modules(&mut self) {
        self.polls.invalidate_modules();
        self.ship.fitted = Fitted::default();
    }

    /// Takes up what has happened since the last look, and logs it: jumps, a landing, a repair, a scan.
    async fn note_events(&mut self, snap: &SafetySnapshot) {
        let options = &self.options;
        let jumps = self.signals.take_gate_jumps();
        let was_in = self.ship.system;
        if snap.solar_system_id != 0 {
            self.ship.system = Some(snap.solar_system_id);
        }
        for jump in &jumps {
            self.atlas.record_gate_link(jump.from, None, jump.to, jump.to_name.as_deref(), now_ms());
        }
        if !jumps.is_empty() {
            self.save_atlas();
            self.ship.rested_in_shade = false;
        }
        if !self.escape.active
            && let Some(jump) = jumps.last()
            && let Some(log) = &options.log
        {
            log.look(Look::Gate(json!({"source":"passive","origin_system_id":jump.from,"dest_system_id":jump.to})));
        }
        if let Some(landed_in) = self.signals.take_cast_arrived() {
            let (from, now) = ((was_in, self.ship.place), (snap.solar_system_id, snap.position));
            options.log_decision("cast_completed", passive_cast(from, landed_in, now));
            self.ship.rested_in_shade = false;
        }
        let stale_pos_here = snap.position.is_some_and(|pos| {
            let switched_same_pos = was_in.is_some_and(|prev_sys| {
                prev_sys != 0
                    && snap.solar_system_id != 0
                    && prev_sys != snap.solar_system_id
                    && self.ship.place.is_some_and(|prev_pos| {
                        norm(sub(pos, prev_pos)) < crate::exec::gate::STALE_SYS_POS_TOLERANCE_M
                    })
            });
            let latched_stale = self.stale_sys_pos.is_some_and(|(stale_sys, stale_pos)| {
                stale_sys == snap.solar_system_id
                    && norm(sub(pos, stale_pos)) < crate::exec::gate::STALE_SYS_POS_TOLERANCE_M
            });
            switched_same_pos || latched_stale
        });
        let off_target_hot = snap.external_k >= snap.overheat_at_k
            || (!stale_pos_here
                && snap
                    .position
                    .and_then(|pos| self.atlas.predicted_sunlit_k(snap.solar_system_id, pos))
                    .is_some_and(|k| k >= snap.overheat_at_k));
        if self.signals.take_cast_off_target()
            && snap.in_space
            && !snap.is_shaded(self.options.limits.sunlit_k)
            && off_target_hot
        {
            self.escape.leave_sunlight = true;
            self.escape.off_target_sunlight = true;
        }
        self.ship.place = snap.position.or(self.ship.place);
        if let Some((damage_before, at)) = self.ship.hull_damage.replace((snap.hull_damage, Instant::now()))
            && snap.hull_damage + 0.05 < damage_before
        {
            let what = json!({
                "hull_damage_before": damage_before,
                "hull_damage_after": snap.hull_damage,
                "hp_repaired": damage_before - snap.hull_damage,
                "hull_hp": snap.hull_hp,
                "dt_s": at.elapsed().as_secs_f64(),
            });
            options.log_decision("repair", what);
            // The unit may have ended its last run with that.
            self.polls.forget_abilities();
        }
        if !self.escape.active
            && self.signals.take_scan_finished()
            && options.log.is_some()
        {
            let scan_pos = snap.position.or_else(|| (was_in == Some(snap.solar_system_id)).then_some(self.ship.place).flatten());
            self.grid_look.note_scan(snap.solar_system_id, scan_pos);
            if let Some(log) = &options.log { log.look(Look::Scan); }
        }
        self.state.note_exchange(snap.solar_system_id, options);
    }

    /// Looks at what only the log and those who follow it want to know: the overview, more often while the ship moves,
    /// and once a minute the character's skills, but not during an escape.
    fn look_for_the_log(&mut self, snap: &SafetySnapshot) {
        let Some(log) = &self.options.log else { return };
        if let Some(look) = self.grid_look.maybe_record(snap, self.options.limits.self_character_id, Instant::now()) {
            self.options.log_decision("grid_look", look);
        }
        let period = if snap.speed >= CRAFT_PARKED_SPEED_MPS { 6 } else { 20 };
        if self.ticks == 1 || self.ticks.saturating_sub(self.overview_tick) >= period {
            self.overview_tick = self.ticks;
            log.look(Look::Overview);
        }
        let is_due = self.sheet_seen.is_none_or(|at| at.elapsed() >= CHARACTER_SHEET_POLL_INTERVAL);
        if !self.escape.active && is_due {
            self.sheet_seen = Some(Instant::now());
            log.look(Look::Skills);
            if let Some(modules) = self.polls.cached_modules() {
                for event in self.sheet_tracker.observe_modules(modules) {
                    self.options.log_decision("skills_event", event);
                }
            }
        }
        let respawn_due = self.respawn_seen.is_none_or(|at| at.elapsed() >= CHARACTER_SHEET_POLL_INTERVAL);
        if !self.escape.active && respawn_due {
            self.respawn_seen = Some(Instant::now());
            log.look(Look::Respawn);
        }
        let nest_due = self.nest_seen.is_none_or(|at| at.elapsed() >= CHARACTER_SHEET_POLL_INTERVAL);
        if !self.escape.active
            && nest_due
            && let Some(nest_id) = self.polls.cached_modules().and_then(nest_module_id)
        {
            self.nest_seen = Some(Instant::now());
            log.look(Look::Nest(nest_id));
        }
    }

    /// Reads the character sheet, and logs what has changed on it.
    async fn read_character_sheet(&mut self) -> Option<Value> {
        let sheet = self.client.call("get_character_sheet", json!({})).await.ok()?;
        self.signals.set_ascend_offered(sheet["ascend_offered"] == true);
        for event in self.sheet_tracker.observe(&sheet) {
            self.options.log_decision("skills_event", event);
        }
        Some(sheet)
    }

    /// What the safety chain goes by: the look at the ship, and what the atlas knows of the system.
    async fn world_state(&mut self, snap: &mut SafetySnapshot, extras: &LiveTickExtras) -> WorldState {
        let mut ws =
            build_live_world_state_from_tick(self.client, snap, extras, &self.options.overlay, &mut self.polls).await;
        let system = snap.solar_system_id;
        self.options.no_shade.leave_out(system, &mut ws);
        if !ws.no_shade.is_empty() && self.atlas.system_mut(system).forget_shades(&ws) {
            self.save_atlas();
        }
        let mut pos_stale_for_system = false;
        if snap.in_space
            && system != 0
            && let Some(pos) = snap.position
        {
            if let Some((stale_sys, stale_pos)) = self.stale_sys_pos {
                if stale_sys == system
                    && norm(sub(pos, stale_pos)) < crate::exec::gate::STALE_SYS_POS_TOLERANCE_M
                {
                    pos_stale_for_system = true;
                } else {
                    self.stale_sys_pos = None;
                }
            }
            if !pos_stale_for_system
                && let Some((prev_sys, prev_pos)) = self.last_space_pos
                && prev_sys != 0
                && prev_sys != system
                && norm(sub(pos, prev_pos)) < crate::exec::gate::STALE_SYS_POS_TOLERANCE_M
            {
                self.stale_sys_pos = Some((system, prev_pos));
                pos_stale_for_system = true;
            }
        }
        let just_arrived = !pos_stale_for_system
            && (snap.since_landing_s.is_some_and(|s| s < 5.0)
                || snap.position.zip(self.last_space_pos).is_some_and(|(pos, (prev_sys, prev_pos))| {
                    (prev_sys != 0 && system != 0 && prev_sys != system)
                        || norm(sub(pos, prev_pos)) >= 50_000.0
                }));
        if !pos_stale_for_system
            && snap.in_space
            && system != 0
            && let Some(pos) = snap.position
        {
            self.last_space_pos = Some((system, pos));
        }
        if system != 0 && !pos_stale_for_system {
            self.atlas.system_mut(system).record_sunlight(&ws);
        }
        self.atlas.populate_world_state(system, &mut ws);
        self.position_forecast_active = false;
        if !pos_stale_for_system
            && snap.in_space
            && !ws.docked
            && system != 0
            && let Some(pos) = snap.position
            && let Some(pred_k) = self.atlas.predicted_sunlit_k(system, pos)
        {
            let missing_temp = !ws.external_k.is_finite() || ws.external_k <= 0.0;
            let lagged_star_heat = just_arrived
                && pred_k >= ghost_world::safety_filter::STAR_HEAT_EXTERNAL_K
                && !ghost_world::thermal::is_sunlight(ws.external_k);
            if missing_temp || lagged_star_heat {
                ws.external_k = pred_k;
                ws.sunlit_external_k = pred_k;
                snap.external_k = pred_k;
                self.position_forecast_active = true;
            }
        }
        let mut model = ws.thermal_model();
        if !ghost_world::thermal::is_sunlight(snap.external_k) {
            model.sunlit_external_k = snap
                .position
                .and_then(|pos| crate::exec::route::estimate_sunlit_external_k(snap, pos, &self.options))
                .or_else(|| snap.position.and_then(|pos| self.atlas.predicted_sunlit_k(system, pos)))
                .unwrap_or(0.0);
        }
        snap.thermal_model = Some(model);
        ws.leaves_contacts = self.escape.active && self.escape.from_someone;
        // Modules that came back with the ship's power would count as offline for up to a minute.
        if !self.was_powered && ws.ship_powered {
            self.forget_modules();
        }
        self.was_powered = ws.ship_powered;
        ws
    }

    /// Takes up what the events tell of hits and locks. Returns whether there were any since the last tick that count,
    /// the hull damage that is no new hit, and whether `hull_low` fired.
    fn note_attacks(&mut self, snap: &SafetySnapshot, ws: &mut WorldState, limits: &SafetyLimits) -> (bool, f64, bool) {
        let nearest = snap
            .all_players
            .iter()
            .filter(|player| player.distance_m <= 25_000.0)
            .min_by(|a, b| a.distance_m.total_cmp(&b.distance_m))
            .map(|player| player.name.clone());
        // The ship neither leaves its partner in a spar nor fires back, also not after it.
        let partner = Partner::of(self.client, snap, limits);
        let is_partners = |hit: &Value| {
            partner.as_ref().zip(hit["text"].as_str()).is_some_and(|(partner, text)| partner.has_hit(text))
        };
        self.signals.feed.forget("game_message", |event| is_partners(&event["payload"]));
        for (at_ms, payload) in self.signals.drain_combat_messages() {
            if !is_partners(&payload) {
                let _ = self.lens_tracker.record_combat_message(at_ms, &payload, nearest.as_deref());
            }
        }
        self.lens_tracker.prune_stale(now_ms());

        self.signals.forget_harmless_attackers();
        let hull_low = self.signals.tells_of_hull_low();
        let (hit, locked) = (self.signals.take_under_fire(), self.signals.take_locked());
        let (hit, locked) = (
            hull_low || hit && !snap.stands_raiders || snap.hit_by_another,
            locked && !snap.stands_raiders,
        );
        ws.threats.under_active_fire |= hit;
        ws.threats.attacking_me |= hit;
        ws.threats.targeting_me |= locked;
        let may_rest = snap.is_shaded(self.options.limits.sunlit_k) || snap.cannot_move() || self.escape.rests_here;
        let is_over = self.ship.fight.is_over(self.started.elapsed(), hit || locked, snap, may_rest);
        let got_away_signal = self.signals.take_got_away();
        let got_away = got_away_signal || is_over || snap.stands_raiders;
        if got_away_signal || is_over {
            self.clear_left();
        }
        if let Some(saved) = self.client.kept().and_then(|mut kept| kept.hull_base.take())
            && !self.escape.active
            && saved.ship_ball_id == snap.ship_ball_id
            && saved.solar_system_id == snap.solar_system_id
            && self.client.since_landing().is_none_or(|since| saved.at.elapsed() <= since)
        {
            self.ship.base_hull = Some((saved.base_hull, saved.last_hull));
        }
        let base_hull = hull_base(&mut self.ship.base_hull, snap.hull_damage, got_away);
        ws.threats.hull_damage_rose |= snap.hull_damage > base_hull + 0.5;
        (hit || locked, base_hull, hull_low)
    }

    /// Works out what the raiders around could do to a ship that is attacked, because their first shots come before the
    /// list of ships tells who attacks it, and asks where they are when it is about to Leap away from them. After such a
    /// Leap it casts, however far that has taken it yet.
    async fn see_raiders(&mut self, snap: &mut SafetySnapshot, limits: &SafetyLimits, is_attacked: bool) {
        if is_attacked && snap.raid.is_none() {
            snap.judge_raiders(&SafetyLimits { flee_raiders: true, stands_raiders: false, ..limits.clone() });
        }
        let is_attacked = is_attacked || !snap.aggressors.is_empty();
        let Some(raid) = &mut snap.raid else { return };
        raid.leap_first &= !self.ship.leap.as_ref().is_some_and(LeapUnderWay::flees);
        if let Some(here) = snap.position
            && raid.leap_first
            && (self.escape.active || is_attacked || raid.must_leave())
        {
            place_ships(self.client, here, &mut raid.raiders).await;
        }
    }

    /// Keeps for a while where the ship has met others and in whose shade its escapes have ended, so that the next escape
    /// goes elsewhere.
    fn remember_places(&mut self, ws: &mut WorldState) {
        let now = Instant::now();
        self.recent_escape_occluders.retain(|(_, at)| at.elapsed().as_secs_f64() <= RECENT_ESCAPE_MEMORY_S);
        self.recent_contacts.retain(|(_, at)| at.elapsed().as_secs_f64() <= RECENT_ESCAPE_MEMORY_S);
        let players = ws.nearby_players.iter().map(|player| player.pos);
        for place in players.chain(ws.threats.attacker_pos).chain(ws.threats.known_hostile_pos) {
            record_recent_contact_pos(&mut self.recent_contacts, place, now);
        }
        ws.recent_escape_occluders =
            self.recent_escape_occluders.iter().map(|(id, at)| (id.clone(), at.elapsed().as_secs_f64())).collect();
        ws.recent_contacts =
            self.recent_contacts.iter().map(|(place, at)| (*place, at.elapsed().as_secs_f64())).collect();
    }

    /// Checks whether the ship is inside a structure: immediately true for indoor steps
    /// (`creche_exit`, a flight outside), and otherwise cached for 60 s / 2 km via a single
    /// `list_collision_objects` check whenever other players are in view or an escape is active.
    async fn detect_inside_enclosing_structure(
        &mut self,
        snap: &SafetySnapshot,
        docked: bool,
        has_online_leap: bool,
    ) -> bool {
        if is_indoors(&self.state.goals, snap.solar_system_id) {
            return true;
        }
        if !snap.in_space || docked {
            return false;
        }
        // A ship in open sunlight with an online Leap fitted is outside enclosing Creche bays
        // (Creche bounding spheres report `gap <= 0` kilometres outside the walls); never mark it
        // indoors and strand its escape Leap in 666 K sun unless a Leap was actually refused here.
        if !snap.is_shaded(self.options.limits.sunlit_k)
            && has_online_leap
            && !self.escape.is_leap_backed_off(now_ms())
        {
            return false;
        }
        let Some(here) = snap.position else {
            return false;
        };
        if let Some((sys, at, checked_at, inside)) = self.enclosing_structure
            && sys == snap.solar_system_id
            && checked_at.elapsed() < Duration::from_secs(60)
            && norm(sub(here, at)) < 2_000.0
        {
            return inside;
        }
        // Never spend an extra RPC while leaping, moving fast in open space, or under fire/targeted
        // (an existing cached `inside` hit above already returned immediately).
        let under_attack = !snap.aggressors.is_empty()
            || snap.all_players.iter().any(|p| p.attacking_me || p.targeting_me);
        if under_attack
            || self.ship.leap.is_some()
            || snap.speed >= 200.0
            || (snap.all_players.is_empty()
                && !self.escape.active
                && !snap.is_sunlit_overheating(&self.options.limits))
        {
            return false;
        }
        let enclosing_match = self
            .client
            .call("list_collision_objects", json!({}))
            .await
            .ok()
            .and_then(|listed| listed["objects"].as_array().cloned())
            .map(|objects| {
                let mut any = false;
                let mut all_giant_hollow = true;
                for o in &objects {
                    let parts: u64 = ["boxes", "pieces"]
                        .iter()
                        .filter_map(|part| o[part].as_u64())
                        .sum();
                    if parts > 20
                        && o["type_name"] != "Dungeon Decor"
                        && !o["gap"].as_f64().is_some_and(|g| g > 0.0)
                    {
                        any = true;
                        let is_giant_hollow = o["radius"].as_f64().is_some_and(|r| {
                            r.is_finite() && r >= ghost_world::safety_filter::HOLLOW_FROM_M
                        });
                        if !is_giant_hollow {
                            all_giant_hollow = false;
                        }
                    }
                }
                (any, any && all_giant_hollow)
            })
            .unwrap_or((false, false));
        let inside = match enclosing_match {
            (false, _) => false,
            (true, false) => true,
            (true, true) => {
                crate::exec::nav::is_enclosed_by_walls_near_structure(self.client).await
            }
        };
        self.enclosing_structure = Some((snap.solar_system_id, here, Instant::now(), inside));
        inside
    }

    /// Finds the modules that the daemon works with in the list of modules, or else among the abilities.
    fn find_modules(&mut self, extras: &LiveTickExtras) {
        let fitted = &mut self.ship.fitted;
        let parsed_ab = extras
            .abilities
            .as_ref()
            .map(ghost_world::wire::parse_abilities);
        if parsed_ab.as_ref().is_some_and(|ab| ab.leap_no_booster) {
            fitted.leap_id = None;
        } else if let Some(mods) = self.polls.cached_modules() {
            let parsed_mods = ghost_world::wire::parse_fitted_modules(mods);
            fitted.leap_id = parsed_mods.leap_module_id;
        } else {
            fitted.leap_id = parsed_ab.as_ref().and_then(|ab| ab.leap_module_id.clone());
        }
        if self.escape.leap_permanently_refused
            && fitted.leap_id.is_some()
            && parsed_ab.as_ref().is_some_and(|ab| ab.leap_usable)
        {
            self.escape.note_leap_usable();
        }
        let weapon = self.polls.weapon_module();
        fitted.weapon_id = weapon.as_ref().map(|weapon| weapon.module_id.clone());
        fitted.weapon_range_m = weapon.as_ref().map_or(0.0, |weapon| weapon.range_m);
        fitted.weapon_aimed = weapon.is_some_and(|weapon| weapon.aimed);
    }

    /// Records the shade that the ship rests in in the atlas. One that flies on is past the place, or past the shade, by
    /// the time its temperature is read.
    fn record_shade(&mut self, snap: &SafetySnapshot, ws: &WorldState) {
        if snap.solar_system_id != 0
            && snap.external_k < CRAFT_VERIFIED_SHADE_K
            && snap.speed < CRAFT_PARKED_SPEED_MPS
            && let Some(point) = snap.position
        {
            let system = self.atlas.system_mut(snap.solar_system_id);
            if !ws.suns.is_empty() {
                system.record_stars(&ws.suns, now_ms());
            }
            system.record_verified_shade(AtlasShade {
                point,
                occluder_ball_id: String::new(),
                occluder_type_name: "verified_shade".into(),
                external_k: snap.external_k,
                verified_ms: now_ms(),
                notes: "arbiter".into(),
            });
            self.save_atlas();
        }
    }

    /// Records in the atlas what a round has seen of the wreck fields.
    fn record_wrecks(&mut self, visits: &[WreckVisit], solar_system_id: u64) {
        if visits.is_empty() {
            return;
        }
        self.state.note_exchange(solar_system_id, &self.options);
        let clock = self.state.wreck_clock.as_ref().filter(|clock| clock.solar_system_id == solar_system_id);
        let system = self.atlas.system_mut(solar_system_id);
        for visit in visits {
            system.record_wrecks(visit, |emptied_ms| chance_of_exchange(clock, emptied_ms, visit.at_ms));
        }
        self.save_atlas();
    }

    /// The fuel aboard and what can be made of the hold, against what the way home takes.
    fn fuel_headroom(&self, snap: &SafetySnapshot) -> Option<FuelHeadroom> {
        self.fuel_headroom_with_overrides(snap, None, None)
    }

    fn fuel_headroom_with_overrides(
        &self,
        snap: &SafetySnapshot,
        fuel_reserve_kg: Option<f64>,
        return_casts: Option<u32>,
    ) -> Option<FuelHeadroom> {
        let policy = &self.options.overlay.fuel;
        let (fuel_kg, cargo) = snap.fuel.zip(self.polls.cached_cargo())?;
        let casts = return_casts
            .unwrap_or_else(|| policy.estimate_return_casts(Some(&self.atlas), snap.solar_system_id, snap.position));
        let per_cast_kg = policy.effective_per_cast_kg();
        let reserve_kg = fuel_reserve_kg
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or_else(|| policy.effective_escape_reserve_kg());
        let c_fuel_only = policy.uses_c_fuel()
            && !self.polls.cached_modules().is_some_and(has_d_reactor);
        Some(compute_fuel_headroom_for_family(
            fuel_kg,
            Some(cargo),
            per_cast_kg,
            casts,
            reserve_kg,
            c_fuel_only,
        ))
    }

    /// Looks at the machines while someone wants them: when a job is done, and every 30 ticks. What one of them does that
    /// has an order tells the answer to that.
    async fn look_at_machines(&mut self, wants_fuel: bool, solar_system_id: u64) {
        let rests = self.rests(solar_system_id);
        let wants_them = |goal: &ActiveGoal| goal_contains_craft(&goal.goal) || rests && goal.throws_out();
        let refines = is_refining(&self.state, &self.ship.machines);
        let is_wanted = wants_fuel || refines || self.state.goals.iter().any(wants_them);
        let last = self.ship.machines_tick;
        let is_due = if is_wanted {
            last == 0 || self.ticks.saturating_sub(last) >= 30
        } else {
            self.daemon.is_some()
                && !self.escape.active
                && self.ticks >= 120
                && self.ticks.saturating_sub(last) >= 120
        };
        if is_due && !self.is_order_out() {
            self.refresh_machines().await;
        }
    }

    async fn refresh_machines(&mut self) {
        let machines = self.client.call("list_industry", json!({})).await;
        self.ship.machines_refused = machines.as_ref().err().map(|error| format!("{error:#}"));
        if let Ok(machines) = machines {
            self.ship.machines_tick = self.ticks;
            self.ship.machines = parse_industry_slots(&machines);
            self.ship.raw_industry = Some(machines);
            book_jobs_gone(&mut self.state, &self.ship.machines, &self.options);
        }
    }

    fn log_chain(&mut self, ws: &WorldState, envelope: &RiskEnvelope, state: &ChainState) {
        let Some(sink) = &self.options.log else { return };
        let key = match state {
            ChainState::Closed { best_backup, .. } => format!("Closed:{:?}", best_backup.primitive),
            ChainState::Open { contact, plan, .. } => {
                format!("Open:{contact:?}:{:?}", plan.as_ref().map(|plan| &plan.primitive))
            }
        };
        if self.logged.chain.as_ref() != Some(&key) {
            self.logged.chain = Some(key);
            sink.write_chain_snapshot("arbiter_chain", None, ws, envelope, state);
        }
    }

    fn log_trip_heat_ship(&mut self, world: &ArbiterWorld) {
        let Some(sink) = &self.options.log else { return };
        let th_ship = build_trip_heat_ship(world);
        let shaded = world.snap.is_shaded(self.options.limits.sunlit_k);
        let key = TripHeatLogState::from_snapshot(world, &th_ship, shaded);
        let now = Instant::now();
        let due = match &self.logged.trip_heat_ship {
            None => true,
            Some((last_at, prev)) => {
                prev.structural_changed(&key)
                    || (prev.temp_changed(&key) && last_at.elapsed() >= Duration::from_secs(1))
                    || last_at.elapsed() >= Duration::from_secs(20)
            }
        };
        if due {
            self.logged.trip_heat_ship = Some((now, key));
            sink.write(
                "decision",
                "trip_heat_ship",
                json!({
                    "ship": th_ship,
                    "leap_ship_params": world.ws.ship_params,
                    "ship_ball_id": world.snap.ship_ball_id,
                    "external_k": world.snap.external_k,
                    "shaded": shaded,
                    "solar_system_id": world.snap.solar_system_id,
                    "position": world.snap.position,
                }),
            );
        }
    }

    /// Clears the mark of a ship that a drill broke off from and persists the change when one was set.
    fn clear_left(&mut self) {
        self.left_missing = 0;
        if self.state.breaks_off_from.take().is_some() {
            self.save();
        }
    }

    /// Effective `when_attacked` rule for this tick: active foreground mission override when present
    /// (and not broken off to flee or under an emergency park hold), else `overlay.when_attacked`.
    fn active_when_attacked_override(&self, solar_system_id: u64) -> Option<WhenAttacked> {
        if self.state.breaks_off_from.is_some() || self.is_asked(park_requested).is_some() {
            return None;
        }
        match self.stack.peek_goals(&self.state, &self.options) {
            Some(goals) => want_ship(&goals, solar_system_id).next().and_then(|g| g.when_attacked),
            None => want_ship(&self.state.goals, solar_system_id).next().and_then(|g| g.when_attacked),
        }
    }

    fn active_when_attacked(&self, solar_system_id: u64) -> WhenAttacked {
        self.active_when_attacked_override(solar_system_id)
            .unwrap_or(self.options.overlay.when_attacked)
    }

    /// Effective `max_death_chance` override for this tick: active step override if set, else
    /// active foreground mission override (`None` = use `overlay` / compiled default).
    fn active_max_death_chance_override(&self, solar_system_id: u64) -> Option<f64> {
        if self.state.breaks_off_from.is_some() || self.is_asked(park_requested).is_some() {
            return None;
        }
        let from_goals = |goals: &[ActiveGoal]| {
            let first = want_ship(goals, solar_system_id).next()?;
            first_step(std::slice::from_ref(first), solar_system_id)
                .and_then(Step::max_death_chance)
                .or(first.max_death_chance)
        };
        match self.stack.peek_goals(&self.state, &self.options) {
            Some(goals) => from_goals(&goals),
            None => from_goals(&self.state.goals),
        }
    }

    /// Clone of `self.options` with the active foreground mission's temporary fight settings applied.
    fn effective_options(&self, solar_system_id: u64) -> RunOptions {
        let mut options = self.options.clone();
        options.when_attacked_override = self.active_when_attacked_override(solar_system_id);
        if let Some(limit) = self.active_max_death_chance_override(solar_system_id) {
            options.limits.accept_death_chance(limit);
        }
        if self.state.breaks_off_from.is_none() && self.is_asked(park_requested).is_none() {
            let in_fight = match self.stack.peek_goals(&self.state, &self.options) {
                Some(goals) => want_ship(&goals, solar_system_id)
                    .next()
                    .is_some_and(|g| is_armed_player_fight(&g.goal)),
                None => want_ship(&self.state.goals, solar_system_id)
                    .next()
                    .is_some_and(|g| is_armed_player_fight(&g.goal)),
            };
            options.limits.in_fight |= in_fight;
        }
        options
    }

    fn assess_duel(&mut self, snap: &SafetySnapshot, ws: &WorldState) -> Option<DuelAssessment> {
        let rule = self.active_when_attacked(snap.solar_system_id);
        if rule == WhenAttacked::Leave || !snap.stronger.is_empty() {
            return None;
        }
        let policy = self.options.limits.duel_policy.as_deref();
        let never_attack = self.options.overlay.all_never_attack_ids();
        let Some(mut duel) = assess_live_duel(policy, rule, now_ms(), snap, ws, &self.lens_tracker, &never_attack) else {
            self.fight_draw = None;
            return None;
        };
        // A ship that a drill broke off from is to be left, whether or not it has hit ours.
        let is_left = self.state.breaks_off_from.as_deref().is_some_and(|left| {
            duel.attacker_ball_id.as_deref() == Some(left)
                || duel.attacker_ball_id.is_none()
                    && self.client.kept().is_some_and(|kept| {
                        kept.ships.get(left).is_some_and(|ship| {
                            ship["pilot_name"]
                                .as_str()
                                .is_some_and(|name| name.eq_ignore_ascii_case(&duel.attacker_name))
                        })
                    })
        });
        if is_left {
            self.fight_draw = None;
            return None;
        }
        // Each fight draws the strategy of the pilot's moves once, and keeps it until it ends, also while the attacker is
        // out of view.
        let (roll, refused) = match &self.fight_draw {
            Some((attacker, roll, refused)) if *attacker == duel.attacker_name => (*roll, *refused),
            _ => (roll(), false),
        };
        self.fight_draw = Some((duel.attacker_name.clone(), roll, refused));
        if let Some(policy) = policy
            && let Some((name, lines)) = policy.draw(policy.policy_for(duel.matched_policy_pilot.as_deref()).0, roll)
        {
            duel.strategy_name = Some(name.to_owned());
            if !refused {
                duel.strategy = lines.to_vec();
            }
        }
        let key = format!(
            "{}:{}:{}:{}:{}",
            duel.attacker_name,
            duel.gate_pass,
            duel.action.as_str(),
            duel.lens_update.best_lens.key(),
            duel.lens_update.hits_used
        );
        if self.logged.duel_gate.as_ref() != Some(&key) {
            self.logged.duel_gate = Some(key);
            self.options.log_decision("duel_gate", json!(duel));
            let choice = if duel.gate_pass { "fight" } else { "leave" };
            let summary = format!(
                "{choice}: {} ({:.1} km) - {}",
                duel.attacker_name,
                duel.range_m / 1_000.0,
                duel.reason
            );
            self.options.log_decision(
                "fight_or_leave",
                json!({
                    "kind": "player",
                    "choice": choice,
                    "who": duel.attacker_name,
                    "range_m": duel.range_m.round(),
                    "reason": duel.reason,
                    "summary": summary,
                }),
            );
        }
        Some(duel)
    }

    /// The armed raiders that attack or lock the ship, or are near enough for a fight, which a gun that reaches
    /// `weapon_range_m` shortens. 0 stands for no gun, or one that is not known.
    fn ferals_at_hand(snap: &SafetySnapshot, weapon_range_m: f64) -> Vec<crate::NearbyShipSummary> {
        let mut seen_ball_ids: HashSet<&str> = HashSet::new();
        let mut at_hand = Vec::new();
        for npc in snap
            .npcs
            .iter()
            .chain(snap.aggressors.iter().filter(|a| a.npc))
        {
            if is_peaceful(npc) || !is_armed(npc) {
                continue;
            }
            if !npc.ball_id.is_empty() && !seen_ball_ids.insert(npc.ball_id.as_str()) {
                continue;
            }
            let base_engage_m = FeralProfile::of(&npc.type_name).engage_range_m;
            let engage_m = if weapon_range_m > 0.0 {
                base_engage_m.min(weapon_range_m)
            } else {
                base_engage_m
            };
            if npc.attacking_me
                || npc.targeting_me
                || (npc.distance_m.is_finite() && npc.distance_m <= engage_m)
            {
                at_hand.push(npc.clone());
            }
        }
        at_hand
    }

    /// Decides autonomously whether to fight or leave closing/attacking ferals from live hull,
    /// shell, slugs, capacitor, thermal headroom, fitted weapons, and mid-fight hull-vs-kill pace.
    /// Reports every choice and reason in one line via the `fight_or_leave` decision record.
    fn assess_ferals(
        &mut self,
        snap: &SafetySnapshot,
        ws: &WorldState,
        limits: &SafetyLimits,
    ) -> (Option<FeralDecision>, bool) {
        let clear_fight = |track: &mut FeralFightTrack| {
            track.start_hull_left = None;
            track.seen_ids.clear();
            track.killed = 0;
        };
        if ws.docked
            || self.signals.is_cloaked()
            || snap.cannot_move()
            || self.is_asked(park_requested).is_some()
        {
            clear_fight(&mut self.ship.feral_fight);
            return (None, false);
        }
        let player_threat = snap.aggressors.iter().any(|a| !a.npc)
            || !snap.stronger.is_empty()
            || snap.danger.as_ref().is_some_and(|d| d.must_leave())
            || (ws.threats.known_hostile_evade && !ws.threats.npc_fire_only);
        let drill_opt_out = first_step(&self.state.goals, snap.solar_system_id).is_some_and(|s| {
            matches!(
                s,
                Step::KiteDrill { break_on_lock: Some(true), .. }
                    | Step::KiteDrill { unarmed: Some(true), .. }
            )
        });
        if player_threat || drill_opt_out {
            clear_fight(&mut self.ship.feral_fight);
            self.ship.feral_fight.broken_off = false;
            return (None, false);
        }

        let weapon_range_m = self.ship.fitted.weapon_range_m;
        let relevant = Self::ferals_at_hand(snap, weapon_range_m);
        if relevant.is_empty() {
            self.ship.feral_fight = FeralFightTrack::default();
            return (None, false);
        }
        let any_attacking = relevant.iter().any(|n| n.attacking_me || n.targeting_me)
            || (ws.threats.npc_fire_only
                && (ws.threats.under_active_fire || ws.threats.hull_damage_rose));
        let was_in_fight = self.ship.feral_fight.start_hull_left.is_some();
        let was_broken_off = self.ship.feral_fight.broken_off;
        let in_auto_wreck_round = first_step(&self.state.goals, snap.solar_system_id)
            .is_some_and(|s| matches!(s, Step::WreckRound { clear: None, .. }));
        if !self.escape.active
            && !self.rests(snap.solar_system_id)
            && !in_auto_wreck_round
            && !was_in_fight
            && !was_broken_off
        {
            return (None, false);
        }

        let cached_modules = self.polls.cached_modules();
        let primary_weapons = cached_modules
            .and_then(crate::exec::gun_power::primary_weapon_kind_guns)
            .map(|(_, guns)| guns)
            .unwrap_or_default();
        let powerable_guns = match cached_modules {
            Some(modules) if !primary_weapons.is_empty() => crate::exec::gun_power::powerable_gun_count(
                modules,
                snap.power_output,
                snap.power_load,
                &primary_weapons,
            ),
            _ => 0,
        };
        let power_blocked = !primary_weapons.is_empty() && powerable_guns == 0;
        let guns = if primary_weapons.is_empty() && self.ship.fitted.weapon_id.is_some() {
            1
        } else {
            powerable_guns
        };
        let uses_slugs = primary_weapons.iter().any(|w| {
            w["type_name"]
                .as_str()
                .is_some_and(|t| t.to_ascii_lowercase().contains("railgun"))
                || w["charge"]["type_name"]
                    .as_str()
                    .is_some_and(|t| t.to_ascii_lowercase().contains("slug"))
        });
        let slugs_aboard = if uses_slugs {
            let cargo = self.polls.cached_cargo().unwrap_or(&Value::Null);
            Some(count_slugs_aboard(cached_modules, cargo).total as usize)
        } else {
            None
        };

        let current_ids: HashSet<String> = relevant
            .iter()
            .filter(|r| !r.ball_id.is_empty())
            .map(|r| r.ball_id.clone())
            .collect();
        if was_in_fight {
            let listed_npcs: HashSet<&str> =
                snap.npcs.iter().map(|n| n.ball_id.as_str()).collect();
            let gone = self
                .ship
                .feral_fight
                .seen_ids
                .iter()
                .filter(|id| !listed_npcs.contains(id.as_str()))
                .count();
            self.ship.feral_fight.killed = self.ship.feral_fight.killed.saturating_add(gone);
            self.ship
                .feral_fight
                .seen_ids
                .retain(|id| listed_npcs.contains(id.as_str()));
            self.ship
                .feral_fight
                .seen_ids
                .extend(current_ids.iter().cloned());
        }

        let hull_left = (snap.hull_hp - snap.hull_damage).max(0.0);
        let hull_drop_since_start = self
            .ship
            .feral_fight
            .start_hull_left
            .map_or(0.0, |start| (start - hull_left).max(0.0));
        let input = FeralFightInput {
            target: snap.as_target(limits),
            shell_points: snap.shell_points,
            internal_k: snap.internal_k,
            overheat_at_k: snap.overheat_at_k,
            cap_mj: snap.capacitor,
            guns,
            power_blocked,
            slugs_aboard,
            in_fight: was_in_fight,
            hull_drop_since_start,
            ferals_killed_since_start: self.ship.feral_fight.killed,
        };
        let Some(mut decision) = Raid::decide_ferals(&relevant, input) else {
            clear_fight(&mut self.ship.feral_fight);
            return (None, false);
        };
        let all_beyond_weapon = weapon_range_m > 0.0
            && relevant
                .iter()
                .all(|r| !r.distance_m.is_finite() || r.distance_m > weapon_range_m);
        if decision.fight && (was_broken_off || all_beyond_weapon) {
            decision.fight = false;
            decision.target_ball_id = None;
            decision.reason = if was_broken_off {
                "breaking off from feral pack until clear".into()
            } else {
                format!("all ferals beyond weapon reach ({:.0} km)", weapon_range_m / 1_000.0)
            };
            decision.summary = format!("leave: {} - {}", decision.who, decision.reason);
        }
        if decision.fight {
            if !was_in_fight {
                self.ship.feral_fight.start_hull_left = Some(hull_left);
                self.ship.feral_fight.seen_ids = current_ids;
                self.ship.feral_fight.killed = 0;
            }
        } else {
            clear_fight(&mut self.ship.feral_fight);
            if was_in_fight {
                self.ship.feral_fight.broken_off = true;
            }
        }

        let key_reason: String = if decision.fight {
            "fight".into()
        } else {
            decision
                .reason
                .chars()
                .filter(|c| !c.is_ascii_digit())
                .collect()
        };
        let key = format!("feral:{}:{}:{key_reason}", decision.fight, decision.who);
        if self.ship.feral_fight.logged_key.as_ref() != Some(&key) {
            self.ship.feral_fight.logged_key = Some(key);
            let choice = if decision.fight { "fight" } else { "leave" };
            self.options.log_decision(
                "fight_or_leave",
                json!({
                    "kind": "feral",
                    "choice": choice,
                    "who": decision.who,
                    "count": decision.count,
                    "reason": decision.reason,
                    "summary": decision.summary,
                    "expected_damage_if_fought": decision.expected_damage_if_fought.round(),
                    "expected_clear_s": decision.expected_clear_s.round(),
                }),
            );
            self.options.say(&decision.summary);
        }
        let must_escape = !decision.fight
            && (self.ship.feral_fight.broken_off
                || (any_attacking
                    && snap.hull_hp > 0.0
                    && hull_left / snap.hull_hp <= AUTO_FIGHT_LEAVE_HULL_FRAC));
        (Some(decision), must_escape)
    }

    // ---- P0: the escape ----

    /// Lets the escape decide, which goes before everything else and never waits.
    async fn shield(&mut self, tick: &mut Tick) {
        self.policy_override_escape = false;
        self.policy_suppress_stranger_escape = false;
        self.options
            .policy_override_escape
            .store(false, std::sync::atomic::Ordering::Release);
        self.options
            .policy_suppress_stranger_escape
            .store(false, std::sync::atomic::Ordering::Release);
        if !self.manual_owner_hold()
            && let Some(override_goal) = self
                .state
                .goals
                .iter()
                .find(|g| g.override_escape && !g.cancelling)
                .cloned()
        {
            if self.escape.active {
                self.escape.active = false;
                self.options.finish_flight_shell(
                    false,
                    tick.world.snap.shell_points,
                    tick.world.snap.shell_points_cap,
                );
                self.escape.clear_escape_fly();
                self.escape.last_escape_error = None;
                self.escape.from_heat = false;
                self.escape.from_someone = false;
                self.escape.from_a_player = false;
                self.escape.salves_only = false;
                self.escape.grace_sample = None;
                self.escape.stalled_shade_point = None;
                self.escape_route = None;
                self.ordered_flight = None;
                self.options.log_decision(
                    "escape_overridden",
                    json!({
                        "goal_id": override_goal.id,
                        "order_id": override_goal.order_id,
                        "internal_k": (tick.world.snap.internal_k * 10.0).round() / 10.0,
                        "external_k": (tick.world.snap.external_k * 10.0).round() / 10.0,
                    }),
                );
            }
            let snap = &tick.world.snap;
            let salve_ready = self.escape.salve_used_ms == 0
                || tick.world.now_ms.saturating_sub(self.escape.salve_used_ms) >= 20_000;
            if !snap.heat_immune
                && tick.world.ws.thermal_salves > 0
                && snap.is_sunlit_overheating(&self.options.limits)
                && salve_ready
            {
                self.escape.salve_used_ms = tick.world.now_ms;
                tick.orders.push(CommandProposal {
                    priority: 0,
                    goal_id: "P0:safety".into(),
                    resource: ResourceSlot::ShipSystem,
                    command: ShipCommand::UseConsumable {
                        type_name: "Thermal Salve".into(),
                    },
                    reason: format!(
                        "wrap Thermal Salve during override_escape ({:.0} K internal in {:.0} K sun)",
                        snap.internal_k, snap.external_k
                    ),
                });
            }
            return;
        }
        let world = &mut tick.world;
        let was_escaping = self.escape.active;
        // Tells once when nothing helps against the heat.
        let was_told = std::mem::take(&mut self.logged.heat_guard);
        if !world.snap.is_shaded(self.options.limits.sunlit_k)
            && let ChainState::Open { plan: None, reason, .. } = &world.chain_state
        {
            self.logged.heat_guard = true;
            if !was_told {
                let action = if world.ws.thermal_salves == 0 { "no_salve" } else { "stuck" };
                self.options.log_decision("heat_guard", json!({"action": action, "reason": reason}));
            }
        }
        let options = self.effective_options(world.snap.solar_system_id);

        let live_script_id = self
            .state
            .script_claim
            .as_ref()
            .filter(|c| !c.is_lapsed(now_ms(), crate::script_ipc::CLAIM_LAPSE_MS))
            .map(|c| c.script_id.as_str());
        let active_ship_goal = (!self.manual_owner_hold())
            .then(|| {
                want_ship(&self.state.goals, world.snap.solar_system_id)
                    .next()
                    .cloned()
            })
            .flatten();
        let policy_goal = match active_ship_goal.filter(|g| !g.cancelling) {
            Some(goal) if goal.on_stranger.is_some() || goal.on_escape.is_some() => {
                if let Some(sid) = goal.script_id.as_deref() {
                    self.script_policy_goal = Some((sid.to_owned(), goal.clone()));
                }
                Some(goal)
            }
            Some(goal) => {
                if goal.script_id.as_deref()
                    == self.script_policy_goal.as_ref().map(|(s, _)| s.as_str())
                {
                    self.script_policy_goal = None;
                }
                None
            }
            None => {
                if self.manual_owner_hold()
                    || live_script_id
                        != self.script_policy_goal.as_ref().map(|(s, _)| s.as_str())
                {
                    self.script_policy_goal = None;
                }
                self.script_policy_goal.as_ref().map(|(_, g)| g.clone())
            }
        };

        let mut policy_override = PolicyTickOverride::default();
        if let Some(goal) = policy_goal {
            let (override_out, stop_reason) =
                self.evaluate_mission_policies(&goal, tick, &options);
            if let Some(reason) = stop_reason {
                // What the mission has said of an escape under way ends with it.
                (self.escape.mission_names, self.escape.mission_goes_on) = (None, None);
                self.script_policy_goal = None;
                self.stop_goal_by_policy(&goal, &tick.world, &reason).await;
                return;
            }
            policy_override = override_out;
        }
        self.policy_override_escape = policy_override.suppress_all_escape;
        self.policy_suppress_stranger_escape =
            policy_override.suppress_stranger_escape || policy_override.force_fight;
        self.options.policy_override_escape.store(
            self.policy_override_escape,
            std::sync::atomic::Ordering::Release,
        );
        self.options.policy_suppress_stranger_escape.store(
            self.policy_suppress_stranger_escape,
            std::sync::atomic::Ordering::Release,
        );

        let world = &mut tick.world;
        // An escape begins by calling off a plotted cast.
        if !policy_override.suppress_all_escape
            && (policy_override.force_escape.is_some()
                || self.escape.is_needed(world, tick.base_hull, &options.limits))
        {
            if !was_escaping || self.cast_plotted {
                self.cast_plotted = is_cast_plotted(self.client).await;
            }
            world.ws.cast_plotted = self.cast_plotted;
        }

        self.escape.goal_flies_on =
            want_ship(&self.state.goals, world.snap.solar_system_id).any(|goal| flies_on(&goal.goal));
        self.escape.goal_shade = match first_step(&self.state.goals, world.snap.solar_system_id) {
            Some(Step::Flight(FlightTo::Point { point, .. })) => {
                let from_goal_m = |shade: &Vec3| norm(sub(*shade, *point));
                let shades = world.ws.atlas_shades.iter().copied().filter(|shade| from_goal_m(shade) <= 700.0);
                shades.min_by(|a, b| from_goal_m(a).total_cmp(&from_goal_m(b)))
            }
            _ => None,
        };
        if world.ws.docked
            || world.snap.is_shaded(self.options.limits.sunlit_k)
            || world.snap.external_k < world.snap.overheat_at_k
        {
            self.escape.leave_sunlight = false;
            self.escape.off_target_sunlight = false;
        } else if !self.escape.off_target_sunlight
            && (world.snap.cannot_move() || !self.state.goals.is_empty())
        {
            self.escape.leave_sunlight = false;
        }
        let real_attack = tick.is_attacked || (!world.snap.aggressors.is_empty() && !world.snap.left_only);
        if real_attack || world.ws.threats.leap_first {
            self.escape.has_fled = false;
        }
        self.escape.rests_here = self.escape.has_fled && {
            let mut ws = world.ws.clone();
            if world.snap.left_only && !tick.is_attacked {
                ws.threats.targeting_me = false;
            }
            is_safe_but_hurt(&ws, &tick.envelope, &SafetyCalibration::default())
        };
        let leap = self.ship.leap.as_ref().filter(|leap| leap.flees());
        self.escape.note_engine_limit(
            world.snap.ship_ball_id.as_deref(),
            world.snap.speed,
            world.snap.max_speed,
        );
        (self.escape.is_leaping, self.escape.is_driven) = (leap.is_some(), leap.is_some_and(|leap| !leap.coasts));
        if !world.snap.is_shaded(self.options.limits.sunlit_k) {
            self.options.note_sunlit_temp(
                world.snap.solar_system_id,
                world.snap.position,
                world.snap.external_k,
            );
        }
        self.escape.route_left_m =
            self.escape_route.as_ref().zip(world.snap.position).map(|(route, here)| route.left_m(here));
        let was_policy_fight = self.escape.from_policy_fight;
        if self.policy_override_escape || self.policy_suppress_stranger_escape {
            // Hull hits taken while the mission policy explicitly chose `stay` or `fight` are
            // absorbed into the baseline so residual damage does not trigger a spurious `Hit`
            // escape once the stranger leaves.
            let dmg = world.snap.hull_damage;
            self.ship.base_hull = Some((dmg, dmg));
            tick.base_hull = dmg;
        }
        // A mission that stands the strangers in view ends its escape as soon as no raider attacks. What it has said of an
        // escape from raiders holds then as well.
        let ends_as_told = self.escape.from_raiders
            && self.escape.mission_has_said()
            && !policy_override.suppress_all_escape
            && !policy_override.force_fight;
        let world = &mut tick.world;
        match self.escape.tick_with_policy(world, tick.base_hull, &options, &policy_override) {
            EscapeTick::Nominal => {
                if was_escaping {
                    let had_escape_motion =
                        self.escape_route.take().is_some() || self.ordered_flight.take().is_some();
                    if self.ship.leap.as_ref().is_some_and(|leap| leap.flees())
                        && let Some(mut leap) = self.ship.leap.take()
                    {
                        leap.leg.release(self.client).await;
                    }
                    if had_escape_motion && self.client.holds_lease() {
                        let _ = self.client.call("stop", json!({})).await;
                    }
                    if world.snap.is_shaded(self.options.limits.sunlit_k) {
                        self.heat_checked.clear();
                    }
                    self.options.finish_flight_shell(
                        true,
                        world.snap.shell_points,
                        world.snap.shell_points_cap,
                    );
                }
                if ends_as_told {
                    let contact = self.escape.last_contact.take().unwrap_or_else(|| "Safety".into());
                    self.end_escape(world, !self.escape.recoverable, &contact);
                    self.options.drain_pending_beam_stops(self.client).await;
                }
            }
            EscapeTick::Active { proposals, blocked_slots, contact_label, reason } => {
                if let Some(stalled_pt) = self.escape.take_stalled_shade_point() {
                    self.options.no_shade.add(
                        self.client,
                        Some("P0:safety"),
                        &tick.world.snap,
                        stalled_pt,
                        "stalled: no closing progress",
                    );
                    self.escape_route = None;
                    self.ordered_flight = None;
                }
                if !was_escaping {
                    self.begin_escape(
                        &contact_label,
                        &reason,
                        backup_injuries(&tick.world.chain_state),
                        tick.world.snap.shell_points,
                        tick.world.snap.shell_points_cap,
                        tick.world.snap.heat_triggered,
                    )
                    .await;
                }
                self.follow_escape(&tick.world);
                self.drop_step_in_the_way(&blocked_slots);
                tick.orders.extend(proposals);
                tick.blocked_slots.extend(blocked_slots);
                // The ship only stops, so its missions are over.
                if self.daemon.is_none() && !options.auto_escape {
                    self.give_up_all(&format!("stopped in danger: {reason}"));
                }
            }
            EscapeTick::Resolved { drop_foreground, contact_label } => {
                if was_policy_fight && !drop_foreground {
                    let dmg = tick.world.snap.hull_damage;
                    self.ship.base_hull = Some((dmg, dmg));
                    tick.base_hull = dmg;
                }
                self.end_escape(&tick.world, drop_foreground, &contact_label);
                self.options.drain_pending_beam_stops(self.client).await;
            }
        }
    }

    /// Evaluates mission-supplied `on_stranger` and/or `on_escape` Python functions directly on
    /// the ship inside the daemon loop without waiting for an external agent.
    fn evaluate_mission_policies(
        &mut self,
        goal: &ActiveGoal,
        tick: &Tick,
        options: &RunOptions,
    ) -> (PolicyTickOverride, Option<String>) {
        let mut out = PolicyTickOverride::default();
        let strangers = collect_strangers(&tick.world.snap);
        let has_strangers = !strangers.is_empty();
        let builtin_escape_needed = self.escape.is_needed(&tick.world, tick.base_hull, &options.limits);
        let default_decision = if tick
            .world
            .active_duel_assessment
            .as_ref()
            .is_some_and(|d| d.gate_pass)
            && options.when_attacked() != WhenAttacked::Leave
        {
            "fight"
        } else if builtin_escape_needed || self.escape.active {
            "escape"
        } else {
            "stay"
        };

        let mut stranger_decision_label: Option<&'static str> = None;
        if let Some(policy) = &goal.on_stranger
            && has_strangers
        {
            let ctx = self.build_policy_context(
                "stranger",
                tick,
                options,
                &strangers,
                default_decision,
                None,
            );
            match self.run_policy_fn(policy, &ctx) {
                Ok(outcome) => {
                    let dec = outcome.decision;
                    stranger_decision_label = Some(dec.as_str());
                    self.log_policy_decision(
                        &goal.id,
                        "stranger",
                        dec.as_str(),
                        outcome.reason.as_deref(),
                    );
                    match dec {
                        PolicyDecision::Stay => {
                            out.suppress_stranger_escape = true;
                        }
                        PolicyDecision::Escape => {
                            let why = outcome
                                .reason
                                .unwrap_or_else(|| "mission on_stranger chose escape".to_owned());
                            out.force_escape = Some((why, true));
                        }
                        PolicyDecision::Fight => {
                            if goal.allow_attack_player {
                                out.force_fight = true;
                                out.suppress_stranger_escape = true;
                            } else {
                                self.options.log_decision(
                                    "policy_fight_refused",
                                    json!({
                                        "goal_id": goal.id,
                                        "event": "stranger",
                                        "reason": "attacking a player requires --allow attack-player (or an owner grant)",
                                    }),
                                );
                            }
                        }
                        PolicyDecision::Stop => {
                            let why = outcome
                                .reason
                                .unwrap_or_else(|| "stopped by on_stranger".to_owned());
                            return (out, Some(why));
                        }
                        PolicyDecision::Default => {}
                    }
                }
                Err(err) => {
                    self.options.log_decision(
                        "policy_fn_error",
                        json!({
                            "goal_id": goal.id,
                            "event": "stranger",
                            "entry": policy.entry,
                            "error": format!("{err:#}"),
                        }),
                    );
                }
            }
        }

        if let Some(policy) = &goal.on_escape {
            let ctx = self.build_policy_context(
                "escape",
                tick,
                options,
                &strangers,
                default_decision,
                stranger_decision_label,
            );
            match self.run_policy_fn(policy, &ctx) {
                Ok(outcome) => {
                    let dec = outcome.decision;
                    self.log_policy_decision(
                        &goal.id,
                        "escape",
                        dec.as_str(),
                        outcome.reason.as_deref(),
                    );
                    (out.go_on, out.come_back) = (outcome.go_on, outcome.come_back);
                    let to = outcome.to.and_then(|to| match to {
                        EscapeTo::Point(point) => Some(point),
                        // A home in another system is out of reach.
                        EscapeTo::Home => {
                            let (fuel, system) = (&self.options.overlay.fuel, tick.world.snap.solar_system_id);
                            fuel.home_point.filter(|home| fuel.is_at_home_point(system, Some(*home)))
                        }
                    });
                    out.to = to.map(|at| EscapePlace { at, may_reveal: outcome.may_reveal });
                    match dec {
                        PolicyDecision::Stay => {
                            out.suppress_all_escape = true;
                            out.suppress_stranger_escape = false;
                            out.force_escape = None;
                            out.force_fight = false;
                        }
                        PolicyDecision::Escape => {
                            let why = outcome
                                .reason
                                .unwrap_or_else(|| "mission on_escape chose escape".to_owned());
                            // Strangers who only look on while the ship leaves raiders end the mission, unless it has
                            // said of this escape where it goes or what comes after it.
                            let has_said =
                                out.to.is_some() || out.go_on.is_some() || self.escape.mission_has_said();
                            let from_strangers = has_strangers
                                && (out.force_escape.is_some()
                                    || !has_said
                                    || !self.escape.leaves_only_raiders(&tick.world));
                            let drops = from_strangers || !tick.world.snap.aggressors.is_empty();
                            out.suppress_all_escape = false;
                            out.suppress_stranger_escape = false;
                            out.force_fight = false;
                            out.force_escape = Some((why, drops));
                        }
                        PolicyDecision::Fight => {
                            if goal.allow_attack_player {
                                out.suppress_all_escape = false;
                                out.force_escape = None;
                                out.force_fight = true;
                                out.suppress_stranger_escape = true;
                            } else {
                                self.options.log_decision(
                                    "policy_fight_refused",
                                    json!({
                                        "goal_id": goal.id,
                                        "event": "escape",
                                        "reason": "attacking a player requires --allow attack-player (or an owner grant)",
                                    }),
                                );
                            }
                        }
                        PolicyDecision::Stop => {
                            let why = outcome
                                .reason
                                .unwrap_or_else(|| "stopped by on_escape".to_owned());
                            return (out, Some(why));
                        }
                        PolicyDecision::Default => {}
                    }
                }
                Err(err) => {
                    self.options.log_decision(
                        "policy_fn_error",
                        json!({
                            "goal_id": goal.id,
                            "event": "escape",
                            "entry": policy.entry,
                            "error": format!("{err:#}"),
                        }),
                    );
                }
            }
        }

        (out, None)
    }

    fn run_policy_fn(
        &mut self,
        policy: &PolicyFn,
        ctx: &Value,
    ) -> Result<crate::policy_fn::PolicyOutcome> {
        let key = (
            policy.entry.clone(),
            policy.source.clone(),
            if policy.args.is_null() {
                String::new()
            } else {
                serde_json::to_string(&policy.args).unwrap_or_default()
            },
        );
        if !self.policy_cache.contains_key(&key) {
            let compiled = CompiledPolicyFn::compile(policy)?;
            if self.policy_cache.len() >= 16 {
                self.policy_cache.clear();
            }
            self.policy_cache.insert(key.clone(), compiled);
        }
        self.policy_cache
            .get_mut(&key)
            .expect("just inserted")
            .evaluate(ctx)
    }

    fn log_policy_decision(
        &mut self,
        goal_id: &str,
        event: &str,
        decision: &str,
        reason: Option<&str>,
    ) {
        let key = (goal_id.to_owned(), event.to_owned(), decision.to_owned());
        if self.last_policy_log.as_ref() != Some(&key) {
            self.last_policy_log = Some(key);
            self.options.log_decision(
                "mission_policy_decision",
                json!({
                    "goal_id": goal_id,
                    "event": event,
                    "decision": decision,
                    "reason": reason,
                }),
            );
        }
    }

    fn build_policy_context(
        &self,
        event: &str,
        tick: &Tick,
        options: &RunOptions,
        strangers: &[&crate::safety::NearbyShipSummary],
        default_decision: &str,
        stranger_decision: Option<&str>,
    ) -> Value {
        let world = &tick.world;
        let snap = &world.snap;
        let cal = SafetyCalibration::default();
        let hull_frac = if snap.hull_hp > 0.0 {
            ((snap.hull_hp - snap.hull_damage) / snap.hull_hp).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let in_shade = snap.is_shaded(options.limits.sunlit_k);
        let planned_live = world
            .ws
            .planned_flight
            .as_ref()
            .map(|p| p.live_remaining(&world.ws, &cal));
        let backup_injuries = backup_injuries(&world.chain_state);
        let standing_injuries = if in_shade {
            0.0
        } else {
            forecast_standing_shell_injuries(snap, &cal, 180)
        };
        let forecast_shell_injuries = if let Some(live) = &planned_live {
            live.new_shell_injuries
        } else if in_shade {
            0.0
        } else {
            backup_injuries.unwrap_or(0.0).max(standing_injuries)
        };
        let (contact_label, escape_reason) = match &world.chain_state {
            ChainState::Open { contact, reason, .. } => (format!("{contact:?}"), reason.clone()),
            ChainState::Closed { .. } => ("Closed".to_owned(), String::new()),
        };

        let duel_policy = options
            .limits
            .duel_policy
            .as_deref()
            .or(self.loaded_duel_policy.as_deref());
        let duel_to_json = |duel: &DuelAssessment, loss_to: Option<f64>| {
            let death_chance = duel
                .fight_lose_p90
                .or(loss_to)
                .unwrap_or(duel.posterior_lose_p90);
            json!({
                "has_odds": duel.matched_policy_pilot.is_some()
                    || duel.fight_lose_p90.is_some()
                    || loss_to.is_some(),
                "attacker": duel.attacker_name,
                "attacker_ball_id": duel.attacker_ball_id,
                "matched_policy_pilot": duel.matched_policy_pilot,
                "range_m": duel.range_m,
                "win_chance": duel.posterior_win_p10,
                "death_chance": death_chance,
                "posterior_win_p10": duel.posterior_win_p10,
                "posterior_lose_p90": duel.posterior_lose_p90,
                "fight_lose_p90": duel.fight_lose_p90,
                "leave_lose_p90": duel.leave_lose_p90,
                "loss_to": loss_to,
                "retreat_hp_frac": duel.retreat_hp_frac,
                "gate_pass": duel.gate_pass,
                "verdict": duel.verdict,
                "action": duel.action.as_str(),
                "reason": duel.reason,
            })
        };

        let mut stranger_rows = Vec::with_capacity(strangers.len());
        let mut fallback_duel: Option<(f64, Value)> = None;
        for ship in strangers {
            let hits = self.lens_tracker.hits_for(Some(&ship.name));
            let assess = evaluate_duel_gate(
                duel_policy,
                WhenAttacked::Defend,
                world.now_ms,
                Some(&ship.name),
                Some(ship.ball_id.clone()),
                hits,
                ship.distance_m,
                hull_frac,
            );
            let loss_to = duel_policy.and_then(|p| p.loss_to(&ship.ship_name, &ship.name));
            let duel_val = duel_to_json(&assess, loss_to);
            let stronger = snap.stronger.iter().any(|s| s.ball_id == ship.ball_id);
            let death_rank = duel_val["death_chance"].as_f64().unwrap_or(0.0);
            if fallback_duel
                .as_ref()
                .is_none_or(|(best, _)| death_rank > *best)
            {
                fallback_duel = Some((death_rank, duel_val.clone()));
            }
            stranger_rows.push(json!({
                "name": ship.name,
                "ship_name": ship.ship_name,
                "ball_id": ship.ball_id,
                "pilot_id": ship.pilot_id,
                "type_name": ship.type_name,
                "distance_m": ship.distance_m,
                "speed_mps": ship.speed_mps,
                "targeting_me": ship.targeting_me,
                "attacking_me": ship.attacking_me,
                "stronger": stronger,
                "shield_up": ship.is_shielded_non_aggressor(),
                "duel": duel_val,
            }));
        }

        let top_duel = if let Some(active) = &world.active_duel_assessment {
            let ship_name = snap
                .all_players
                .iter()
                .chain(&snap.aggressors)
                .find(|s| active.attacker_ball_id.as_deref() == Some(s.ball_id.as_str()))
                .map(|s| s.ship_name.as_str())
                .unwrap_or("");
            let loss_to =
                duel_policy.and_then(|p| p.loss_to(ship_name, &active.attacker_name));
            duel_to_json(active, loss_to)
        } else if let Some((_, duel_val)) = fallback_duel {
            duel_val
        } else {
            json!({
                "has_odds": false,
                "attacker": Value::Null,
                "attacker_ball_id": Value::Null,
                "matched_policy_pilot": Value::Null,
                "range_m": Value::Null,
                "win_chance": Value::Null,
                "death_chance": Value::Null,
                "posterior_win_p10": Value::Null,
                "posterior_lose_p90": Value::Null,
                "fight_lose_p90": Value::Null,
                "leave_lose_p90": Value::Null,
                "loss_to": Value::Null,
                "retreat_hp_frac": Value::Null,
                "gate_pass": false,
                "verdict": "none",
                "action": "escape",
                "reason": "no stranger on grid",
            })
        };

        let mut limits = options.limits.clone();
        self.tell_of_the_ship(&mut limits, snap.solar_system_id);
        json!({
            "event": event,
            "default_decision": default_decision,
            "stranger_decision": stranger_decision,
            "escape_active": self.escape.active,
            "escape_reason": escape_reason,
            "contact": contact_label,
            "forecast_shell_injuries": forecast_shell_injuries,
            "heat": {
                "internal_k": snap.internal_k,
                "external_k": snap.external_k,
                "overheat_at_k": snap.overheat_at_k,
                "in_sunlight": !in_shade && snap.external_k > options.limits.sunlit_k,
                "in_shade": in_shade,
                "heat_grace": snap.heat_grace,
                "heat_triggered": snap.heat_triggered,
                "heat_immune": snap.heat_immune,
                "shell_injuries": snap.shell_points,
                "shell_points": snap.shell_points,
                "shell_points_cap": snap.shell_points_cap,
                "forecast_shell_injuries": forecast_shell_injuries,
                "backup_shell_injuries": backup_injuries,
                "planned_flight_shell_injuries": planned_live.as_ref().map(|l| l.new_shell_injuries),
                "planned_flight_survives": planned_live.as_ref().map(|l| l.survives),
                "planned_flight_grace": planned_live.as_ref().map(|l| l.peak_grace),
                "thermal_salves": world.ws.thermal_salves,
            },
            "ship": {
                "solar_system_id": snap.solar_system_id,
                "position": snap.position,
                "speed_mps": snap.speed,
                "hull_hp": snap.hull_hp,
                "hull_damage": snap.hull_damage,
                "hull_frac": hull_frac,
                "cap_mj": world.ws.cap_mj,
                "cap_max_mj": world.ws.cap_max_mj,
                "internal_k": snap.internal_k,
                "external_k": snap.external_k,
                "overheat_at_k": snap.overheat_at_k,
                "in_sunlight": !in_shade && snap.external_k > options.limits.sunlit_k,
                "in_shade": in_shade,
                "heat_grace": snap.heat_grace,
                "heat_triggered": snap.heat_triggered,
                "heat_immune": snap.heat_immune,
                "shell_injuries": snap.shell_points,
                "shell_points": snap.shell_points,
                "thermal_salves": world.ws.thermal_salves,
                "docked": world.ws.docked,
                "shield_up": snap.cannot_move(),
                "under_fire": world.ws.threats.under_active_fire,
                "targeting_me": world.ws.threats.targeting_me,
                "has_weapon": world.fitted_weapon_id.is_some(),
                "weapon_range_m": world.fitted_weapon_range_m,
            },
            "strangers": stranger_rows,
            "duel": top_duel,
            "raiders": raiders_told(snap, &limits, world.ws.threats.npc_fire_only, world.feral_must_escape),
        })
    }

    fn build_live_policy_hook(
        &self,
        goal: &ActiveGoal,
        options: &RunOptions,
        world: &ArbiterWorld,
    ) -> Option<gmind_spec::run_options::LivePolicyHook> {
        if goal.on_stranger.is_none() && goal.on_escape.is_none() {
            return None;
        }
        let goal_id = goal.id.clone();
        let allow_attack_player = goal.allow_attack_player;
        let on_stranger_fn = goal.on_stranger.clone();
        let on_escape_fn = goal.on_escape.clone();
        let overlay = Arc::clone(&options.overlay);
        let limits = options.limits.clone();
        let atlas = options.atlas.clone();
        let duel_policy = options
            .limits
            .duel_policy
            .clone()
            .or_else(|| self.loaded_duel_policy.clone());
        let planned_flight = Arc::clone(&options.planned_flight);
        let log = options.log.clone();
        let has_weapon = world.fitted_weapon_id.is_some();
        let weapon_range_m = world.fitted_weapon_range_m;
        let compiled_stranger = on_stranger_fn
            .as_ref()
            .and_then(|p| CompiledPolicyFn::compile(p).ok());
        let compiled_escape = on_escape_fn
            .as_ref()
            .and_then(|p| CompiledPolicyFn::compile(p).ok());
        let state = std::sync::Mutex::new((
            compiled_stranger,
            compiled_escape,
            None::<(String, String)>,
        ));

        let hook = move |snap: &SafetySnapshot| -> gmind_spec::run_options::LivePolicyVerdict {
            let mut verdict = gmind_spec::run_options::LivePolicyVerdict::default();
            let mut guard = state.lock().unwrap_or_else(|e| e.into_inner());
            let strangers = collect_strangers(snap);
            let has_strangers = !strangers.is_empty();
            let cal = SafetyCalibration::default();
            let in_shade = snap.is_shaded(limits.sunlit_k);
            let mut ws = snap.to_world_state(&overlay.avoid_zones);
            if let Some(atlas_ref) = atlas.as_ref()
                && snap.solar_system_id != 0
            {
                atlas_ref.populate_world_state(snap.solar_system_id, &mut ws);
            }
            let planned_live = planned_flight
                .lock()
                .ok()
                .and_then(|pf| pf.clone())
                .map(|p| p.live_remaining(&ws, &cal));
            let standing_injuries = if in_shade {
                0.0
            } else {
                forecast_standing_shell_injuries(snap, &cal, 180)
            };
            let forecast_shell_injuries = if let Some(live) = &planned_live {
                live.new_shell_injuries
            } else if in_shade {
                0.0
            } else {
                standing_injuries
            };
            let hull_frac = if snap.hull_hp > 0.0 {
                ((snap.hull_hp - snap.hull_damage) / snap.hull_hp).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let now = now_ms();
            let duel_to_json = |duel: &DuelAssessment, loss_to: Option<f64>| {
                let death_chance = duel
                    .fight_lose_p90
                    .or(loss_to)
                    .unwrap_or(duel.posterior_lose_p90);
                json!({
                    "has_odds": duel.matched_policy_pilot.is_some()
                        || duel.fight_lose_p90.is_some()
                        || loss_to.is_some(),
                    "attacker": duel.attacker_name,
                    "attacker_ball_id": duel.attacker_ball_id,
                    "matched_policy_pilot": duel.matched_policy_pilot,
                    "range_m": duel.range_m,
                    "win_chance": duel.posterior_win_p10,
                    "death_chance": death_chance,
                    "posterior_win_p10": duel.posterior_win_p10,
                    "posterior_lose_p90": duel.posterior_lose_p90,
                    "fight_lose_p90": duel.fight_lose_p90,
                    "leave_lose_p90": duel.leave_lose_p90,
                    "loss_to": loss_to,
                    "retreat_hp_frac": duel.retreat_hp_frac,
                    "gate_pass": duel.gate_pass,
                    "verdict": duel.verdict,
                    "action": duel.action.as_str(),
                    "reason": duel.reason,
                })
            };
            let mut stranger_rows = Vec::with_capacity(strangers.len());
            let mut fallback_duel: Option<(f64, Value)> = None;
            for ship in &strangers {
                let assess = evaluate_duel_gate(
                    duel_policy.as_deref(),
                    WhenAttacked::Defend,
                    now,
                    Some(&ship.name),
                    Some(ship.ball_id.clone()),
                    &[],
                    ship.distance_m,
                    hull_frac,
                );
                let loss_to = duel_policy
                    .as_deref()
                    .and_then(|p| p.loss_to(&ship.ship_name, &ship.name));
                let duel_val = duel_to_json(&assess, loss_to);
                let stronger = snap.stronger.iter().any(|s| s.ball_id == ship.ball_id);
                let death_rank = duel_val["death_chance"].as_f64().unwrap_or(0.0);
                if fallback_duel
                    .as_ref()
                    .is_none_or(|(best, _)| death_rank > *best)
                {
                    fallback_duel = Some((death_rank, duel_val.clone()));
                }
                stranger_rows.push(json!({
                    "name": ship.name,
                    "ship_name": ship.ship_name,
                    "ball_id": ship.ball_id,
                    "pilot_id": ship.pilot_id,
                    "type_name": ship.type_name,
                    "distance_m": ship.distance_m,
                    "speed_mps": ship.speed_mps,
                    "targeting_me": ship.targeting_me,
                    "attacking_me": ship.attacking_me,
                    "stronger": stronger,
                    "shield_up": ship.is_shielded_non_aggressor(),
                    "duel": duel_val,
                }));
            }
            let top_duel = fallback_duel.map(|(_, v)| v).unwrap_or_else(|| {
                json!({
                    "has_odds": false,
                    "attacker": Value::Null,
                    "attacker_ball_id": Value::Null,
                    "matched_policy_pilot": Value::Null,
                    "range_m": Value::Null,
                    "win_chance": Value::Null,
                    "death_chance": Value::Null,
                    "posterior_win_p10": Value::Null,
                    "posterior_lose_p90": Value::Null,
                    "fight_lose_p90": Value::Null,
                    "leave_lose_p90": Value::Null,
                    "loss_to": Value::Null,
                    "retreat_hp_frac": Value::Null,
                    "gate_pass": false,
                    "verdict": "none",
                    "action": "escape",
                    "reason": "no stranger on grid",
                })
            });
            let default_decision = if !snap.aggressors.is_empty()
                || snap.is_sunlit_overheating(&limits)
            {
                "escape"
            } else {
                "stay"
            };
            let make_ctx = |event: &str, stranger_decision: Option<&str>| {
                json!({
                    "event": event,
                    "default_decision": default_decision,
                    "stranger_decision": stranger_decision,
                    "escape_active": false,
                    "escape_reason": "",
                    "contact": "Closed",
                    "forecast_shell_injuries": forecast_shell_injuries,
                    "heat": {
                        "internal_k": snap.internal_k,
                        "external_k": snap.external_k,
                        "overheat_at_k": snap.overheat_at_k,
                        "in_sunlight": !in_shade && snap.external_k > limits.sunlit_k,
                        "in_shade": in_shade,
                        "heat_grace": snap.heat_grace,
                        "heat_triggered": snap.heat_triggered,
                        "heat_immune": snap.heat_immune,
                        "shell_injuries": snap.shell_points,
                        "shell_points": snap.shell_points,
                        "shell_points_cap": snap.shell_points_cap,
                        "forecast_shell_injuries": forecast_shell_injuries,
                        "backup_shell_injuries": Value::Null,
                        "planned_flight_shell_injuries": planned_live.as_ref().map(|l| l.new_shell_injuries),
                        "planned_flight_survives": planned_live.as_ref().map(|l| l.survives),
                        "planned_flight_grace": planned_live.as_ref().map(|l| l.peak_grace),
                        "thermal_salves": ws.thermal_salves,
                    },
                    "ship": {
                        "solar_system_id": snap.solar_system_id,
                        "position": snap.position,
                        "speed_mps": snap.speed,
                        "hull_hp": snap.hull_hp,
                        "hull_damage": snap.hull_damage,
                        "hull_frac": hull_frac,
                        "cap_mj": ws.cap_mj,
                        "cap_max_mj": ws.cap_max_mj,
                        "internal_k": snap.internal_k,
                        "external_k": snap.external_k,
                        "overheat_at_k": snap.overheat_at_k,
                        "in_sunlight": !in_shade && snap.external_k > limits.sunlit_k,
                        "in_shade": in_shade,
                        "heat_grace": snap.heat_grace,
                        "heat_triggered": snap.heat_triggered,
                        "heat_immune": snap.heat_immune,
                        "shell_injuries": snap.shell_points,
                        "shell_points": snap.shell_points,
                        "thermal_salves": ws.thermal_salves,
                        "docked": ws.docked,
                        "shield_up": snap.cannot_move(),
                        "under_fire": ws.threats.under_active_fire,
                        "targeting_me": ws.threats.targeting_me,
                        "has_weapon": has_weapon,
                        "weapon_range_m": weapon_range_m,
                    },
                    "strangers": stranger_rows,
                    "duel": top_duel,
                    "raiders": raiders_told(snap, &limits, ws.threats.npc_fire_only, false),
                })
            };
            let log_dec = |last: &mut Option<(String, String)>, event: &str, dec: &str, reason: Option<&str>| {
                let key = (event.to_owned(), dec.to_owned());
                if last.as_ref() != Some(&key) {
                    *last = Some(key);
                    if let Some(sink) = &log {
                        sink.write(
                            "decision",
                            "mission_policy_decision",
                            json!({
                                "goal_id": goal_id,
                                "event": event,
                                "decision": dec,
                                "reason": reason,
                            }),
                        );
                    }
                }
            };

            let mut stranger_dec_label: Option<&'static str> = None;
            if has_strangers {
                let ctx = make_ctx("stranger", None);
                if let Some(compiled) = guard.0.as_mut()
                    && let Ok(outcome) = compiled.evaluate(&ctx)
                {
                    let dec = outcome.decision;
                    stranger_dec_label = Some(dec.as_str());
                    log_dec(&mut guard.2, "stranger", dec.as_str(), outcome.reason.as_deref());
                    match dec {
                        PolicyDecision::Stay => {
                            verdict.suppress_stranger_escape = true;
                        }
                        PolicyDecision::Escape => {
                            verdict.interrupt_reason = Some(
                                outcome
                                    .reason
                                    .unwrap_or_else(|| "mission on_stranger chose escape".to_owned()),
                            );
                        }
                        PolicyDecision::Fight => {
                            if allow_attack_player {
                                verdict.suppress_stranger_escape = true;
                                verdict.interrupt_reason = Some(
                                    outcome
                                        .reason
                                        .unwrap_or_else(|| "mission on_stranger chose fight".to_owned()),
                                );
                            } else if let Some(sink) = &log {
                                sink.write(
                                    "decision",
                                    "policy_fight_refused",
                                    json!({
                                        "goal_id": goal_id,
                                        "event": "stranger",
                                        "reason": "attacking a player requires --allow attack-player (or an owner grant)",
                                    }),
                                );
                            }
                        }
                        PolicyDecision::Stop => {
                            verdict.interrupt_reason = Some(
                                outcome
                                    .reason
                                    .unwrap_or_else(|| "stopped by on_stranger".to_owned()),
                            );
                            return verdict;
                        }
                        PolicyDecision::Default => {}
                    }
                }
            }

            if guard.1.is_some() {
                let ctx = make_ctx("escape", stranger_dec_label);
                if let Some(compiled) = guard.1.as_mut()
                    && let Ok(outcome) = compiled.evaluate(&ctx)
                {
                    let dec = outcome.decision;
                    log_dec(&mut guard.2, "escape", dec.as_str(), outcome.reason.as_deref());
                    match dec {
                        PolicyDecision::Stay => {
                            verdict.suppress_all_escape = true;
                            verdict.suppress_stranger_escape = false;
                            verdict.interrupt_reason = None;
                        }
                        PolicyDecision::Escape => {
                            verdict.suppress_all_escape = false;
                            verdict.suppress_stranger_escape = false;
                            verdict.interrupt_reason = Some(
                                outcome
                                    .reason
                                    .unwrap_or_else(|| "mission on_escape chose escape".to_owned()),
                            );
                        }
                        PolicyDecision::Fight => {
                            if allow_attack_player {
                                verdict.suppress_all_escape = false;
                                verdict.suppress_stranger_escape = true;
                                verdict.interrupt_reason = Some(
                                    outcome
                                        .reason
                                        .unwrap_or_else(|| "mission on_escape chose fight".to_owned()),
                                );
                            } else if let Some(sink) = &log {
                                sink.write(
                                    "decision",
                                    "policy_fight_refused",
                                    json!({
                                        "goal_id": goal_id,
                                        "event": "escape",
                                        "reason": "attacking a player requires --allow attack-player (or an owner grant)",
                                    }),
                                );
                            }
                        }
                        PolicyDecision::Stop => {
                            verdict.interrupt_reason = Some(
                                outcome
                                    .reason
                                    .unwrap_or_else(|| "stopped by on_escape".to_owned()),
                            );
                            return verdict;
                        }
                        PolicyDecision::Default => {}
                    }
                }
            }

            verdict
        };

        Some(gmind_spec::run_options::LivePolicyHook(Arc::new(hook)))
    }

    async fn stop_goal_by_policy(
        &mut self,
        goal: &ActiveGoal,
        world: &ArbiterWorld,
        reason: &str,
    ) {
        let was_in_flight = self
            .under_way
            .borrow()
            .as_ref()
            .is_some_and(|u| u.order.win.goal_id == goal.id);
        if was_in_flight {
            let _ = self.under_way.borrow_mut().take();
        }
        let (plotted0, under_way0) = crate::safety::cast_activity(self.client).await;
        let cast_relevant = self.state.own_cast_active
            || goal.cancelling
            || goal.current_step_may_cast()
            || plotted0
            || under_way0;
        if cast_relevant
            && !self.manual_owner_hold()
            && (plotted0 || under_way0)
            && self.claim_lease(world).await
        {
            let aborted = self.client.call("cast_abort", json!({})).await;
            self.options.log_decision(
                "orphan_cast_aborted",
                json!({
                    "plotted": plotted0,
                    "under_way": under_way0,
                    "ok": aborted.is_ok(),
                    "error": aborted.err().map(|e| format!("{e:#}")),
                    "source": "mission_policy_stop",
                    "goal_id": goal.id,
                }),
            );
        }
        self.stop_own_flight().await;
        let (plotted, under_way) = crate::safety::cast_activity(self.client).await;
        if (plotted || under_way) && !self.manual_owner_hold() {
            if let (Some(script_id), Some(order_id)) = (&goal.script_id, &goal.order_id) {
                let _ = self.state.mark_script_order_cancelling(script_id, order_id);
            } else if let Some(active) = self.state.goals.iter_mut().find(|g| g.id == goal.id) {
                active.cancelling = true;
            }
            self.state.own_cast_active = true;
            self.check_orphan_cast = true;
            self.orphan_cast_from_cancel = true;
            self.cast_plotted = true;
            self.save();
            self.options.log_decision(
                "mission_policy_stop_cancelling_cast",
                json!({
                    "goal_id": goal.id,
                    "reason": reason,
                    "plotted": plotted,
                    "under_way": under_way,
                }),
            );
            return;
        }
        if let (Some(script_id), Some(order_id)) = (&goal.script_id, &goal.order_id) {
            let (_, _, changed) = self.state.cancel_script_order(script_id, order_id);
            if changed {
                if let Some(outcome) = self.state.order_outcomes.get_mut(order_id) {
                    outcome.text = reason.to_owned();
                }
                self.failures
                    .retain(|id, _| self.state.goals.iter().any(|g| g.id == *id));
                self.cancel_removed_under_way();
                self.state.own_cast_active = false;
                self.check_orphan_cast = false;
                self.orphan_cast_from_cancel = false;
                self.orphan_cast_wait_since = None;
                self.cast_plotted = false;
                self.save();
            }
        } else {
            self.state.goals.retain(|g| g.id != goal.id);
            self.failures.remove(&goal.id);
            self.cancel_removed_under_way();
            self.save();
        }
        self.options.log_decision(
            "mission_policy_stop",
            json!({"goal_id": goal.id, "reason": reason}),
        );
    }

    /// Drops the step beside the loop when it takes what the escape needs. Its goal gives the order again afterwards. An order
    /// to a machine goes on, because only its answer tells what the machine does now.
    fn drop_step_in_the_way(&mut self, blocked: &HashSet<ResourceSlot>) {
        let in_the_way = |win: &CommandProposal| blocked.contains(&win.resource) && !is_for_machine(win);
        self.under_way.borrow_mut().take_if(|out| in_the_way(&out.order.win));
    }

    async fn begin_escape(
        &mut self,
        contact: &str,
        reason: &str,
        expected_injuries: Option<f64>,
        shell_before: f64,
        shell_cap: f64,
        heat_triggered: bool,
    ) {
        if self.options.auto_escape {
            self.options.begin_escape_flight_shell(
                shell_before,
                shell_cap,
                expected_injuries.unwrap_or(0.0),
                heat_triggered,
            );
        } else {
            self.options
                .flush_flight_shell(shell_before, shell_cap, self.last_shell_status.2, true);
        }
        self.options.log_decision(
            "escape_start",
            json!({
                "contact": contact,
                "reason": reason,
                "expected_shell_injuries": expected_injuries.map(|points| (points * 10.0).round() / 10.0),
            }),
        );
        self.status.guard_escapes += u64::from(self.options.auto_escape);
        self.status.last_event = Some(format!("escape: {contact}"));
        self.logged.contact = Some(contact.to_owned());
        self.options.say(&format!("The ship is in danger, so getting away goes first: {reason}."));
        self.tell_hooks("contact_open", &json!({"contact": contact, "reason": reason}));
        // Never wait for extra game reads before the first safety order.
        if self.options.log.is_some()
            && let Some((kind, range_m)) = pending_foreground_harvest_info(&self.state.goals)
        {
            let site = summarize_harvest_site_snapshot(&kind, range_m,
                self.polls.cached_nearby.as_ref().unwrap_or(&Value::Null), None, None, Some(contact));
            self.options.log_decision("harvest_search", site);
        }
    }

    /// Tells how long after the first hit, attack and lock of the present fight the first order of an escape goes out.
    fn log_first_order(&mut self, win: &CommandProposal) {
        let Some(contact) = self.logged.contact.take_if(|_| win.goal_id == "P0:safety") else { return };
        let feed = &self.signals.feed;
        let after_s = |name: &str, is_meant: fn(&Value) -> bool| {
            let first = feed.first(name, fight_so_far(feed.since_landing()), is_meant);
            first.map(|age| (age.as_secs_f64() * 100.0).round() / 100.0)
        };
        let record = json!({
            "contact": contact,
            "resource": win.resource,
            "after_hit_s": after_s("game_message", |body| is_incoming_combat_hit(&body["payload"])),
            "after_attack_s": after_s("attacked_by", |_| true),
            "after_lock_s": after_s("locked_by", |_| true),
        });
        self.options.log_decision("first_order", record);
    }

    /// Keeps where the escape under way goes.
    fn follow_escape(&mut self, world: &ArbiterWorld) {
        let ChainState::Open { plan: Some(plan), .. } = &world.chain_state else { return };
        let occluder = match &plan.primitive {
            BackupPrimitive::Shade { occluder_ball_id, .. } => Some(occluder_ball_id),
            BackupPrimitive::AwayThenShade { shade_occluder_id, .. } => shade_occluder_id.as_ref(),
            BackupPrimitive::Hold => None,
        };
        if let Some(id) = occluder.filter(|id| !id.is_empty()) {
            self.escape_occluder = Some(id.clone());
        }
    }

    /// Goes back to the goals once the ship is safe. After an attack those that fly are dropped, but a wreck round goes on
    /// with its next lookout.
    fn end_escape(&mut self, world: &ArbiterWorld, drop_foreground: bool, contact: &str) {
        self.options.finish_flight_shell(
            true,
            world.snap.shell_points,
            world.snap.shell_points_cap,
        );
        self.escape_route = None;
        self.ordered_flight = None;
        self.script_fly_target = None;
        if let Ok(mut pf) = self.options.planned_flight.lock() {
            *pf = None;
        }
        self.ship.feral_fight.broken_off = false;
        // A ship that dropped out of the last look or two may be back in the next.
        if !(1..LEFT_MISSING_LOOKS).contains(&self.left_missing) {
            self.clear_left();
        }
        if let Some(id) = self.escape_occluder.take() {
            record_recent_escape_occluder(&mut self.recent_escape_occluders, id, Instant::now());
        }
        sync_recent_escape_points(&mut self.state, &self.options.escape_memory);
        self.status.last_event = Some(format!(
            "escape_resolved_{}",
            if drop_foreground { "dropped_foreground" } else { "resuming" }
        ));
        self.options.say("The ship is out of danger.");
        if drop_foreground {
            let why = format!("displaced by escape {contact}");
            // The attackers are where a wreck round was, and its next lookout is far from there.
            let ids: Vec<_> = self.state.goals.iter().map(|goal| goal.id.clone()).collect();
            let mut goes_on = |id: &String| leave_lookout(&mut self.state.goals, id, &why, &self.options);
            let go_on: Vec<_> = ids.into_iter().filter(|id| goes_on(id)).collect();
            self.failures.retain(|id, _| !go_on.contains(id));
            let is_dropped = |goal: &ActiveGoal| !(goal.background || goal.repeats() || go_on.contains(&goal.id) || goal.is_finished());
            let (dropped, kept): (Vec<_>, Vec<_>) = self.state.goals.drain(..).partition(is_dropped);
            self.state.goals = kept;
            for goal in dropped {
                self.operations.fail(&goal.id, &why);
                self.failures.remove(&goal.id);
                self.status.last_event = Some(format!("goal_failed: {}", goal.id));
                let payload = json!({
                    "goal_id": goal.id,
                    "attempts": 1,
                    "displaced_by_escape": true,
                    "contact": contact,
                    "reason": crate::script_ipc::classify_reason(&why),
                    "error": why,
                });
                if goal.shield_on_failure
                    && self
                        .polls
                        .cached_abilities()
                        .is_none_or(|ab| shield::has_shield(ab) && !shield::is_up(ab))
                {
                    self.set_raise_shield(format!("post-escape shield raise ({})", goal.id));
                }
                let goal_script_id = goal.script_id.clone();
                let goal_id_str = goal.id.clone();
                let reason_code = crate::script_ipc::classify_reason(&why).to_owned();
                if let Some(outcome) = &mut self.outcome {
                    outcome.give_up(&goal, &why);
                }
                self.state.remember_failed(goal, &why);
                if let Some(sid) = goal_script_id {
                    self.state.pending_script_failures.insert(
                        sid,
                        crate::arbiter::PendingScriptFailure {
                            goal_id: goal_id_str,
                            reason: reason_code,
                            error: why.clone(),
                            payload,
                            claim_epoch: self.state.claim_epoch,
                            recorded_ms: now_ms(),
                        },
                    );
                } else {
                    self.options.log_decision("goal_failed", payload.clone());
                    self.tell_hooks("goal_failed", &payload);
                }
            }
            // A round that comes back is not given up, but one that this has interrupted does not go on.
            let flies_out = |goal: &&ActiveGoal| goal.repeats() && goal.way_home().is_none();
            let rounds: Vec<_> = self.state.goals.iter().filter(flies_out).map(|goal| goal.id.clone()).collect();
            for id in rounds {
                let Some(failure) = self.failures.remove(&id) else { continue };
                let system = world.snap.solar_system_id;
                book_round(&mut self.state, &id, Err(&why), failure.started_ms, system, &self.options);
            }
        } else if self.escape.from_raiders
            // (an order that has left early goes on without a word on that)
            && self.escape.mission_goes_on.unwrap_or(self.escape.mission_names.is_some())
            && let Some(place) = self.escape.began_at
        {
            send_miner_back(&mut self.state.goals, place, self.escape.mission_comes_back);
        }
        self.save();
        self.write_status();
        let what = json!({"resolved": true, "dropped_foreground": drop_foreground, "contact": contact});
        self.tell_hooks("guard_escape", &what);
    }

    // ---- P1: the daemon's own orders ----

    /// Parks the ship in shade when it is asked to, and also after a goal has failed in the sun or the ship has lost its
    /// shade, until it is in shade, cannot move or finds none. Returns whether it does, because then no goal has a say.
    async fn park(&mut self, tick: &mut Tick) -> bool {
        let world = &tick.world;
        let is_shaded = world.snap.is_shaded(self.options.limits.sunlit_k);
        let asked = self.is_asked(park_requested);
        if asked.is_none() && (is_shaded || world.is_held_still()) {
            self.seek_shade = None;
        }
        let Some(reason) = asked.clone().or_else(|| self.seek_shade.clone()) else {
            self.logged.park = false;
            if matches!(self.status.state.as_str(), "parked_in_shade" | "parking_to_shade") {
                self.status.state = "arbiter".into();
            }
            return false;
        };
        if asked.is_some() {
            if !self.state.goals.is_empty() {
                self.give_up_all(CALLED_OFF);
                self.save();
            }
            if !std::mem::replace(&mut self.logged.park, true) {
                let what = json!({"reason": reason});
                self.options.log_decision("park", what.clone());
                self.tell_hooks("park", &what);
            }
        }
        let order = |resource, command, reason| own_order(PARKING, resource, command, reason);
        tick.blocked_slots.extend([ResourceSlot::MinerOrWeapon, ResourceSlot::CargoTransfer]);
        if self.escape.active {
            return true;
        }
        let stop = |why| (world.snap.speed > 2.0).then(|| order(ResourceSlot::HullMotion, ShipCommand::Stop, why));
        if is_shaded {
            self.status.state = "parked_in_shade".into();
            self.status.last_event = Some(format!("park: {reason}"));
            tick.orders.extend(stop(format!("hold stationary in shade ({reason})")));
            return true;
        }
        self.status.state = "parking_to_shade".into();
        self.status.last_event = Some(format!("park: seeking shade ({reason})"));
        let backup = evaluate_backup_decision(&world.ws).1;
        if backup.as_ref().is_some_and(|plan| plan.use_thermal_salve) && world.ws.thermal_salves > 0 {
            let salve = ShipCommand::UseConsumable { type_name: "Thermal Salve".into() };
            tick.orders.push(order(ResourceSlot::ShipSystem, salve, "wrap Thermal Salve while parking to shade".into()));
        }
        if backup.as_ref().is_some_and(|plan| should_cast_out_of_heat(&world.ws, plan)) {
            let why = format!("park cast to cold space ({reason})");
            tick.orders.push(order(ResourceSlot::CastSlot, ShipCommand::EscapeCast, why));
            return true;
        }
        let Some(shade) = world.place_to_rest(&self.options.limits) else {
            tick.orders.extend(stop(format!("park stop (no shade found: {reason})")));
            // The goals go on where there is none, unless someone has asked for this.
            self.seek_shade = None;
            return asked.is_some();
        };
        let here = world.snap.position.unwrap_or(world.ws.pos);
        let dist = norm(sub(shade, here));
        let balls: Vec<crate::exec::nav::ObstacleBall> = world
            .snap
            .all_players
            .iter()
            .chain(&world.snap.npcs)
            .filter(|s| {
                !s.ball_id.is_empty()
                    && world.snap.ship_ball_id.as_deref() != Some(s.ball_id.as_str())
            })
            .filter_map(|s| {
                let center = s.position?;
                let radius_m = 20.0;
                let near_ship = norm(sub(center, here)) - radius_m <= 1_000.0;
                let near_way =
                    ghost_world::safety_filter::point_to_segment_distance(center, here, shade)
                        - radius_m
                        <= 500.0;
                (near_ship || near_way).then(|| crate::exec::nav::ObstacleBall {
                    center,
                    radius_m,
                    ball_id: Some(s.ball_id.clone()),
                    type_name: (!s.type_name.is_empty()).then(|| s.type_name.clone()),
                })
            })
            .collect();
        let query = DetourQuery {
            solar_system_id: world.snap.solar_system_id,
            from: here,
            to: shade,
            ship_radius_m: world.ws.ship_radius_m.max(28.0),
            surroundings: None,
            saved_site: false,
            balls,
        };
        let detour = match self.options.detour_hook.as_ref() {
            Some(hook) => hook.query(&query).await.ok(),
            None => None,
        };
        let (point, go_around) = match detour {
            Some(DetourReply::LeapVia { point }) => (point, false),
            Some(DetourReply::RockPath { waypoints, .. }) if !waypoints.is_empty() => (waypoints[0], false),
            _ => (shade, true),
        };
        let activate_leap = should_use_leap(world, dist);
        let fly = ShipCommand::FlyToPoint {
            point,
            distance: SHADE_GAP_M,
            go_around: go_around && !activate_leap,
            activate_leap,
            into_shade: point == shade,
        };
        let why = format!("park fly to shade ({dist:.0} m, {reason})");
        tick.orders.push(order(ResourceSlot::HullMotion, fly, why));
        true
    }

    /// Stops a ship whose throttle opens though nobody flies it. A ship that has lost its shade goes back in.
    async fn hold_place(&mut self, tick: &mut Tick) {
        let (snap, ship) = (&tick.world.snap, &mut self.ship);
        let is_flown = self.escape.active || ship.leap.is_some() || tick.orders.iter().any(|win| win.resource.moves_ship());
        let Some(throttle) = snap.throttle.filter(|_| !is_flown && !tick.world.is_held_still()) else { return };
        if throttle == 0.0 {
            ship.flown_by_hand = false;
            if snap.speed < 1.0 && snap.external_k < CRAFT_VERIFIED_SHADE_K {
                ship.rested_in_shade = true;
            } else if !snap.is_shaded(self.options.limits.sunlit_k) && std::mem::take(&mut ship.rested_in_shade) {
                self.seek_shade = Some("the ship has lost its shade".into());
            }
            return;
        }
        // Windows names none for a moment while another comes to the front, and the next look tells more.
        let is_in_front = self.client.is_in_front();
        let is_leaping = snap.max_speed.is_some_and(|mps| mps > LEAPING_MPS);
        if is_leaping || is_in_front.is_none() || ship.flown_by_hand {
            ship.rested_in_shade = false;
            return;
        }
        let input = self.client.call("get_flight_input", json!({})).await.unwrap_or_default();
        if input["guided"]["flight"].is_string() {
            ship.rested_in_shade = false;
        } else if input["throttle"].as_f64().is_some_and(|throttle| throttle != 0.0) {
            if is_in_front == Some(true) {
                self.ship.flown_by_hand = true;
                self.ship.rested_in_shade = false;
                if self.state.set_owner_held("flown_by_hand") {
                    self.cancel_removed_under_way();
                    self.save();
                    self.options.log_decision(
                        "owner_takeover",
                        json!({"reason": "flown_by_hand"}),
                    );
                }
            } else {
                let why = format!("stop: another window is in front, and the throttle is open ({throttle:.4}) without an order");
                tick.orders.push(own_order(HOLDING, ResourceSlot::HullMotion, ShipCommand::Stop, why));
            }
        }
    }

    /// Detects an immobile ship when throttle is open (`>= 0.1`) in space with normal `max_speed`
    /// but `speed < 0.25 m/s` and `< 1 m` position change (sustained for at least 2 s or repeated
    /// on at least 2 ticks within 60 s). Calls `get_dock_status` and logs `ship_immobile`
    /// (throttled to once per 60 s) so stuck `approach.state=captured` or throttle stalls are
    /// captured in both local and shared comms logs.
    async fn watch_immobile(&mut self, tick: &Tick) {
        const IMMOBILE_CONFIRM_S: f64 = 2.0;
        const IMMOBILE_RESET_IDLE_S: f64 = 60.0;
        const IMMOBILE_COOLDOWN_S: f64 = 60.0;

        let snap = &tick.world.snap;
        let can_check = snap.in_space
            && !tick.world.ws.docked
            && !tick.world.is_held_still()
            && snap.max_speed.is_some_and(|m| m > 1.0);
        let Some(pos) = snap.position.filter(|_| can_check) else {
            self.ship.immobile_since = None;
            return;
        };
        let now = Instant::now();
        // Any real movement clears the stationary throttle tracker immediately.
        if snap.speed >= 0.25 {
            self.ship.immobile_since = None;
            return;
        }
        let throttle_now = snap.throttle.unwrap_or(0.0);
        if throttle_now < 0.1 {
            if let Some((_, last_stuck, origin, _)) = self.ship.immobile_since
                && (norm(sub(pos, origin)) >= 1.0
                    || now.saturating_duration_since(last_stuck).as_secs_f64() > IMMOBILE_RESET_IDLE_S)
            {
                self.ship.immobile_since = None;
            }
            return;
        }
        let (first_at, stuck_ticks) = match self.ship.immobile_since {
            Some((first, last_stuck, origin, count))
                if norm(sub(pos, origin)) < 1.0
                    && now.saturating_duration_since(last_stuck).as_secs_f64() <= IMMOBILE_RESET_IDLE_S =>
            {
                let next = count.saturating_add(1);
                self.ship.immobile_since = Some((first, now, origin, next));
                (first, next)
            }
            _ => {
                self.ship.immobile_since = Some((now, now, pos, 1));
                return;
            }
        };
        let stall_s = now.saturating_duration_since(first_at).as_secs_f64();
        if stall_s < IMMOBILE_CONFIRM_S && stuck_ticks < 2 {
            return;
        }
        if self
            .ship
            .immobile_logged_at
            .is_some_and(|last| now.saturating_duration_since(last).as_secs_f64() < IMMOBILE_COOLDOWN_S)
        {
            return;
        }

        let asks = [("get_flight_input", json!({})), ("get_dock_status", json!({}))];
        let Ok(replies) = self.client.call_batch(&asks).await else {
            return;
        };
        let mut iter = replies.into_iter();
        let flight = iter.next().and_then(Result::ok).unwrap_or_default();
        let dock = iter.next().and_then(Result::ok).unwrap_or_default();
        let suppressed = flight["suppressed"].as_bool() == Some(true);
        if suppressed {
            self.ship.immobile_since = None;
            return;
        }
        let throttle = flight["throttle"]
            .as_f64()
            .map(|t| t.max(throttle_now))
            .unwrap_or(throttle_now);
        let cause = crate::exec::flight::classify_immobile_dock_status(&dock);
        self.ship.immobile_logged_at = Some(now);
        self.options.log_decision(
            "ship_immobile",
            json!({
                "source": "daemon",
                "cause": cause,
                "stall_s": (stall_s * 10.0).round() / 10.0,
                "stuck_ticks": stuck_ticks,
                "throttle": throttle,
                "speed_mps": snap.speed,
                "max_speed_mps": snap.max_speed,
                "suppressed": suppressed,
                "guided": flight["guided"],
                "position": pos,
                "dock_status": dock,
            }),
        );
    }

    /// Checks expected step state (for example parked while a movement step expects motion, or
    /// mining without an online beam) and emits `decision/step_mismatch` once per episode.
    fn watch_step_mismatch(&mut self, tick: &Tick, is_parking: bool, feral_fighting: bool) {
        let system = tick.world.snap.solar_system_id;
        let Some(goal) = want_ship(&self.state.goals, system).next() else {
            self.step_mismatch.clear();
            return;
        };
        let fw = self
            .options
            .log
            .as_ref()
            .map(crate::telemetry::LogSink::flight_watch)
            .unwrap_or_default();
        let cast_busy = self.cast_plotted || tick.world.now_ms < fw.cast_busy_until_ms;
        let park_asked = self.is_asked(park_requested).is_some();
        let resting = goal.rests_until(Some(system)).is_some();
        let valid_wait = self.escape.active
            || is_parking
            || feral_fighting
            || self.state.owner_held
            || park_asked
            || resting
            || self.signals.is_cloaked()
            || cast_busy
            || fw.planned_wait_active
            || self.operations.is_waiting(&goal.id);
        let snap = &tick.world.snap;
        let shaded = snap.is_shaded(self.options.limits.sunlit_k);
        let ship_powered = self
            .polls
            .cached_abilities()
            .and_then(|v| v["ship_powered"].as_bool());
        let last_err = self.failures.get(&goal.id).map(|f| f.error.as_str());
        if let Some(payload) = self.step_mismatch.observe(
            goal,
            snap.in_space,
            snap.speed,
            snap.max_speed,
            shaded,
            tick.world.ws.docked,
            tick.world.is_held_still(),
            self.ship.flown_by_hand,
            ship_powered,
            valid_wait,
            fw.creche_stage.as_deref(),
            self.polls.cached_modules(),
            last_err,
            Instant::now(),
        ) {
            self.options.log_decision("step_mismatch", payload);
        }
    }

    /// Holds back an order of the daemon's own that the game has refused, or done nothing with, for as long as it has
    /// done so within [these limits](waits_for), or until `list_cargo` shows enough room after a full-hold refusal.
    /// Meanwhile the lease is free, so that somebody else can change what stands in its way.
    fn hold_refused(&mut self, tick: &mut Tick) {
        let free_m3 = self.polls.cached_cargo().and_then(free_room_m3);
        let refusals = &mut self.ship.refusals;
        let drop_pending = !self.state.drop_after_refine.is_empty();
        refusals.retain(|goal_id| {
            matches!(goal_id, REFINING | FUEL_PRINT | SLUG_PRINT | CHISTA_OFFLINE)
                || (goal_id == DROPPING && drop_pending)
                || tick.orders.iter().any(|order| order.goal_id == goal_id)
        });
        for order in &tick.orders {
            if !matches!(order.command, ShipCommand::CollectCraft { .. }) {
                refusals.forget_room(&order.goal_id);
            }
        }
        tick.orders.retain(|order| refusals.allow(&order.goal_id, waits_for(&order.goal_id), free_m3));
    }

    /// Fuel tank fill target (98% of capacity, kg) to print toward while waiting parked at
    /// `[fuel].home_point`, or `None` when not waiting at home or the tank is already full (`>= 98%`).
    fn home_tank_target_kg(&self, snap: &SafetySnapshot, docked: bool) -> Option<f64> {
        if self.daemon.is_none()
            || self.escape.active
            || docked
            || self.signals.is_cloaked()
            || !self.rests(snap.solar_system_id)
            || snap.speed >= CRAFT_PARKED_SPEED_MPS
            || !self.options.overlay.fuel.is_at_home_point(snap.solar_system_id, snap.position)
        {
            return None;
        }
        let fuel_kg = snap.fuel?;
        let cap_kg = snap.fuel_capacity.filter(|cap| cap.is_finite() && *cap > 0.0)?;
        let full_target = match self.options.overlay.fuel.effective_max_bay_fill_kg() {
            Some(max_fill) => (cap_kg * TANK_FULL_FRAC).min(max_fill),
            None => cap_kg * TANK_FULL_FRAC,
        };
        (fuel_kg < full_target && full_target - fuel_kg >= MIN_LOADABLE_FUEL_STACK_KG).then_some(full_target)
    }

    /// Returns the total trip fuel requirement (kg) for the first not-yet-started outbound mission
    /// when bingo fuel is enforced, or `None` if no such outbound mission is queued.
    fn pre_departure_fuel_target(&self, snap: &SafetySnapshot, headroom: &FuelHeadroom) -> Option<f64> {
        let policy = &self.options.overlay.fuel;
        let first = want_ship(&self.state.goals, snap.solar_system_id)
            .next()
            .filter(|g| {
                g.is_before_departure()
                    && (policy.bingo_enforced() || g.has_fuel_override())
                    && (!self.is_way_home(g, snap.solar_system_id) || g.has_fuel_override())
            })?;
        let (trip_kg, _) = self.trip_fuel_kg(first, snap, headroom);
        (trip_kg > 0.0).then_some(trip_kg)
    }

    /// The fuel that `goal` has to have aboard for its whole trip, and how much of that is in the tanks of a Section that
    /// it cuts off before the way home.
    fn trip_fuel_kg(&self, goal: &ActiveGoal, snap: &SafetySnapshot, headroom: &FuelHeadroom) -> (f64, f64) {
        let (policy, steps) = (&self.options.overlay.fuel, steps_left(goal));
        let trip = policy.trip_casts(Some(&self.atlas), &steps, 0, Some(snap.solar_system_id), snap.position);
        let trip_kg = estimate_goal_trip_fuel_kg(goal, &trip, headroom);
        if trip_kg <= 0.0 {
            return (0.0, 0.0);
        }
        let modules = self.polls.cached_modules();
        let detached_kg = modules.map_or(0.0, |modules| detached_fuel_kg(&trip.cut_off, &snap.fuel_by_tank, modules));
        (trip_kg + detached_kg, detached_kg)
    }

    fn is_way_home(&self, goal: &ActiveGoal, system_id: u64) -> bool {
        is_way_home(goal, system_id, &self.options.overlay.fuel, &self.atlas)
    }

    fn has_fuel_resupply_or_home_goal(&self) -> bool {
        self.state.goals.iter().any(|goal| {
            goal.id == "bingo-home"
                || goal.id == FuelMaterialKind::Electrolysis.goal_id()
                || goal.id == FuelMaterialKind::Combustible.goal_id()
        })
    }

    fn resupply_backoff_idx(kind: FuelMaterialKind) -> usize {
        match kind {
            FuelMaterialKind::Electrolysis => 0,
            FuelMaterialKind::Combustible => 1,
        }
    }

    /// Emits `fuel_unsolved` once per distinct stable blocker key so external alarms can listen to
    /// a single event instead of fixed fuel floors without re-firing on small kg changes.
    fn emit_fuel_unsolved(
        &mut self,
        headroom: &FuelHeadroom,
        target_kg: f64,
        missing: Option<FuelMaterialKind>,
        goal_id: Option<&str>,
        dedup_key: String,
        reason: String,
    ) {
        if self.ship.fuel.unsolved_key.as_deref() == Some(dedup_key.as_str()) {
            return;
        }
        self.ship.fuel.unsolved_key = Some(dedup_key);
        let payload = json!({
            "reason": reason,
            "missing_material": missing.map(FuelMaterialKind::as_str),
            "bay_fuel_kg": headroom.bay_fuel_kg,
            "cargo_fuel_kg": headroom.cargo_dfuel_kg,
            "ready_fuel_kg": headroom.ready_fuel_kg,
            "producible_dfuel_kg": headroom.producible_dfuel_kg,
            "total_fuel_kg": headroom.total_fuel_kg,
            "target_kg": target_kg,
            "bingo_floor_kg": headroom.bingo_floor_kg,
            "goal_id": goal_id,
        });
        self.options.log_decision("fuel_unsolved", payload.clone());
        self.tell_hooks("fuel_unsolved", &payload);
        self.options.say(&reason);
    }

    /// Attempts to queue the configured local resupply mission for `kind`. Returns `true` if
    /// queued (or already queued), or `false` if no mission is configured, invalid, or backed off
    /// after a recent failure (emitting `fuel_unsolved` with the reason).
    fn queue_fuel_resupply(
        &mut self,
        kind: FuelMaterialKind,
        priority: u32,
        headroom: &FuelHeadroom,
        target_kg: f64,
        blocked_goal: Option<&str>,
    ) -> bool {
        let goal_id = kind.goal_id();
        if self.state.goals.iter().any(|goal| goal.id == goal_id) {
            return true;
        }
        let idx = Self::resupply_backoff_idx(kind);
        if self.ship.fuel.resupply_failed_at[idx].is_some_and(|at| at.elapsed() < FUEL_RESUPPLY_RETRY_BACKOFF) {
            return false;
        }
        let policy = &self.options.overlay.fuel;
        let (path_opt, loaded) = match kind {
            FuelMaterialKind::Electrolysis => (policy.electrolysis_mission.clone(), policy.load_electrolysis_mission()),
            FuelMaterialKind::Combustible => (policy.combustible_mission.clone(), policy.load_combustible_mission()),
        };
        let mission = match loaded {
            Ok(Some(mission)) => mission,
            Ok(None) => {
                let dedup_key = format!("{}:no_mission", kind.as_str());
                let reason = format!(
                    "can't get fuel: {} is low (total {:.0} kg < target {:.0} kg) and no {}_mission is configured",
                    kind.label(),
                    headroom.total_fuel_kg,
                    target_kg,
                    kind.as_str(),
                );
                self.emit_fuel_unsolved(headroom, target_kg, Some(kind), blocked_goal, dedup_key, reason);
                return false;
            }
            Err(err) => {
                let dedup_key = format!("{}:load_error", kind.as_str());
                let reason = format!("can't get fuel: failed to load {}_mission: {err:#}", kind.as_str());
                self.emit_fuel_unsolved(headroom, target_kg, Some(kind), blocked_goal, dedup_key, reason);
                return false;
            }
        };
        let sha = mission_sha256(&mission).unwrap_or_default();
        let steps = mission.steps_with_system();
        let Some(goal) = mission_to_active_goal(goal_id, priority, &sha, &steps) else {
            return false;
        };
        let path = path_opt.unwrap_or_default();
        self.state.goals.push(goal);
        self.state.goals.sort_by_key(|goal| goal.priority);
        self.save();
        self.status.last_event = Some(format!("fuel_resupply_queued: {goal_id}"));
        self.options.log_decision(
            "fuel_resupply_queued",
            json!({
                "goal_id": goal_id,
                "material": kind.as_str(),
                "mission": path,
                "total_fuel_kg": headroom.total_fuel_kg,
                "target_kg": target_kg,
                "blocked_goal": blocked_goal,
            }),
        );
        true
    }

    /// Watches the fuel outside of an escape: brings back the ship's power, refuels from the hold, tells when it gets
    /// short, holds outbound missions that fall short of their whole-trip fuel budget to fill up first, fetches low
    /// fuel materials while resting, and prints more in the background before fuel runs short.
    fn watch_fuel(&mut self, tick: &mut Tick, slug_print_active: bool) {
        let is_watched = self.daemon.is_some() && !self.escape.active;
        let Some(fuel_kg) = tick.world.snap.fuel.filter(|_| is_watched) else { return };
        let home_tank_target = self.home_tank_target_kg(&tick.world.snap, tick.world.ws.docked);
        let mut pre_departure_target: Option<f64> = None;
        let mut refuel_for_departure = false;

        if let Some(headroom) = tick.headroom.clone() {
            self.log_headroom(&headroom);
            let system = tick.world.snap.solar_system_id;
            let policy = self.options.overlay.fuel.clone();

            // 1. Pre-departure whole-trip fuel check for the first not-yet-started outbound mission.
            let first_outbound = (!tick.world.ws.docked)
                .then(|| {
                    want_ship(&self.state.goals, system)
                        .next()
                        .filter(|g| {
                            g.is_before_departure()
                                && (policy.bingo_enforced() || g.has_fuel_override())
                                && (!self.is_way_home(g, system) || g.has_fuel_override())
                        })
                        .map(|g| {
                            (g.id.clone(), g.priority, self.trip_fuel_kg(g, &tick.world.snap, &headroom))
                        })
                        .filter(|(_, _, (kg, _))| *kg > 0.0)
                })
                .flatten();
            if let Some((goal_id, goal_prio, (trip_kg, detached_kg))) = first_outbound {
                let detached = match detached_kg {
                    kg if kg > 0.0 => format!(", of which {kg:.0} kg leave in the tanks of the Section to be detached"),
                    _ => String::new(),
                };
                let tank_cap = tick.world.snap.fuel_capacity.filter(|c| c.is_finite() && *c > 0.0);
                let tank_need = tank_cap.map_or(trip_kg, |cap| trip_kg.min(cap * TANK_FULL_FRAC));
                if headroom.total_fuel_kg < trip_kg {
                    let queued = headroom.material_shortage(trip_kg).is_some_and(|shortage| {
                        self.queue_fuel_resupply(
                            shortage,
                            u32::from(goal_prio.saturating_sub(1).max(1)),
                            &headroom,
                            trip_kg,
                            Some(&goal_id),
                        )
                    });
                    // Only hold while a resupply mission is actually queued/active; without a
                    // configured resupply path, let normal bingo-fuel handling proceed.
                    if queued {
                        let why = format!(
                            "waiting for pre-departure fuel resupply (total {:.0} kg < trip {:.0} kg{detached})",
                            headroom.total_fuel_kg, trip_kg
                        );
                        tick.fuel_hold_goal = Some((goal_id, why));
                    }
                } else if headroom.ready_fuel_kg < trip_kg {
                    let why = format!(
                        "waiting for pre-departure fuel print (ready {:.0} kg < trip {:.0} kg{detached})",
                        headroom.ready_fuel_kg, trip_kg
                    );
                    tick.fuel_hold_goal = Some((goal_id, why));
                    pre_departure_target = Some(trip_kg);
                } else if headroom.bay_fuel_kg < tank_need && headroom.cargo_dfuel_kg >= MIN_LOADABLE_FUEL_STACK_KG {
                    let why = format!(
                        "waiting for pre-departure refuel (tanks {:.0} kg < {:.0} kg)",
                        headroom.bay_fuel_kg, tank_need
                    );
                    tick.fuel_hold_goal = Some((goal_id, why));
                    refuel_for_departure = true;
                }
            }

            // 2. Emergency Generator (95318) offline guard & dual-reactor combat/heat switching.
            if let Some(modules) = self.polls.cached_modules() {
                if let Some(eg_id) = emergency_generator_c_fuel_conflict(modules, &policy) {
                    let why = "Emergency Generator (95318) is online with C-Reactor/C-Fuel; switching offline".to_owned();
                    self.options.log_decision(
                        "emergency_generator_c_fuel_guard",
                        json!({"module_id": &eg_id, "reason": &why}),
                    );
                    tick.orders.push(CommandProposal {
                        priority: 0,
                        goal_id: "P0:eg_guard".into(),
                        resource: ResourceSlot::ShipSystem,
                        command: ShipCommand::SwitchGun { module_ids: vec![eg_id], online: false },
                        reason: why,
                    });
                } else {
                    let guns_online = ghost_world::wire::weapons(modules).iter().any(|w| w["online"] == true);
                    let in_combat = !tick.world.snap.aggressors.is_empty() || self.ship.in_duel;
                    if let Some(flip) = dual_reactor_step(
                        modules,
                        &policy,
                        tick.world.snap.c_fuel_bay_kg,
                        tick.world.snap.d_fuel_bay_kg,
                        tick.world.snap.internal_k,
                        in_combat,
                        guns_online,
                    ) {
                        let (module_id, online, why) = match flip {
                            ReactorFlip::BringOnline(id) => (
                                id,
                                true,
                                format!("dual-reactor switch: bring reactor online (internal {:.0} K, combat={in_combat}, guns={guns_online})", tick.world.snap.internal_k),
                            ),
                            ReactorFlip::TakeOffline(id) => (
                                id,
                                false,
                                format!("dual-reactor switch: take previous reactor offline (internal {:.0} K, combat={in_combat}, guns={guns_online})", tick.world.snap.internal_k),
                            ),
                        };
                        self.options.log_decision(
                            "dual_reactor_switch",
                            json!({"module_id": &module_id, "online": online, "internal_k": tick.world.snap.internal_k, "in_combat": in_combat, "guns_online": guns_online}),
                        );
                        tick.orders.push(CommandProposal {
                            priority: 0,
                            goal_id: "P0:reactor".into(),
                            resource: ResourceSlot::ShipSystem,
                            command: ShipCommand::SwitchGun { module_ids: vec![module_id], online },
                            reason: why,
                        });
                    }
                }
            }
            // Background material resupply while resting (skipped on C-Reactor-only hulls).
            let c_fuel_only = policy.uses_c_fuel()
                && !self.polls.cached_modules().is_some_and(has_d_reactor);
            let resupply_target = policy
                .effective_reserve_kg()
                .max(policy.effective_keep_ready_kg().unwrap_or(0.0))
                .max(headroom.bingo_floor_kg);
            if !c_fuel_only
                && let Some(shortage) = headroom.material_shortage(resupply_target)
            {
                if !tick.world.ws.docked
                    && self.rests(system)
                    && !wants_power_off(&self.state.goals, system)
                    && !self.has_fuel_resupply_or_home_goal()
                {
                    self.queue_fuel_resupply(shortage, 2, &headroom, resupply_target, None);
                }
            } else if tick.fuel_hold_goal.is_none() {
                self.ship.fuel.unsolved_key = None;
                self.ship.fuel.resupply_failed_at = [None, None];
            }

            if !tick.world.ws.docked
                && !self.signals.is_cloaked()
                && let Some(cargo) = self.polls.cached_cargo()
                && let Some(order) = fuel_printing(
                    &self.state,
                    &tick.world.industry,
                    fuel_kg,
                    cargo,
                    &headroom,
                    &self.options.overlay.fuel,
                    &self.ship.recipes,
                    false,
                    home_tank_target,
                    pre_departure_target,
                    slug_print_active,
                )
            {
                tick.orders.push(order);
            }
        }
        self.refuel(fuel_kg, home_tank_target, refuel_for_departure, tick);
    }

    /// Watches the Railgun Slug floor (`[slugs].min_slugs`) outside escapes: notifies `slugs_low`
    /// when loaded plus spare slugs drop below the floor (including when no full `Printer` is
    /// fitted or inputs are missing) and prints more automatically while parked with an online
    /// full `Printer`. Returns `true` when slug printing is active or queued so non-urgent fuel
    /// prints yield where they compete.
    fn watch_slugs(&mut self, tick: &mut Tick) -> bool {
        if self.daemon.is_none() || self.escape.active {
            return false;
        }
        let own_active = is_own_slug_print(&self.state, &tick.world.industry);
        let Some(min_slugs) = self.options.overlay.slugs.effective_min_slugs() else {
            return own_active;
        };
        let (Some(modules), Some(cargo)) = (self.polls.cached_modules(), self.polls.cached_cargo()) else {
            return own_active;
        };
        if self.ship.machines_tick == 0 {
            return own_active;
        }
        let count = count_slugs_aboard(Some(modules), cargo);
        if count.total >= min_slugs {
            self.ship.slugs.last_status = None;
            if !tick.world.ws.docked
                && !self.signals.is_cloaked()
                && let Some(order) = collect_own_slug_job(&self.state, &tick.world.industry)
            {
                tick.orders.push(order);
            }
            return own_active;
        }
        let system = tick.world.snap.solar_system_id;
        let parked = self.rests(system)
            && tick.world.snap.speed < CRAFT_PARKED_SPEED_MPS
            && !tick.world.ws.docked
            && !self.signals.is_cloaked();
        let decision = slug_printing(
            &self.state,
            &tick.world.industry,
            cargo,
            count,
            min_slugs,
            &self.options.overlay.slugs,
            tick.headroom.as_ref(),
            &self.ship.recipes,
            parked,
        );
        let yields_fuel = own_active || (decision.can_print && decision.state == "printing");
        if let Some(order) = decision.order
            && !tick.world.ws.docked
            && !self.signals.is_cloaked()
        {
            tick.orders.push(order);
        }
        let alert_key = if decision.can_print && decision.state != "fuel_low_hold" {
            "low_can_print"
        } else {
            decision.state
        };
        if self.ship.slugs.last_status.as_deref() != Some(alert_key) {
            self.ship.slugs.last_status = Some(alert_key.to_owned());
            let payload = json!({
                "loaded_slugs": count.loaded,
                "spare_slugs": count.spare,
                "total_slugs": count.total,
                "min_slugs": min_slugs,
                "can_print": decision.can_print,
                "state": decision.state,
                "missing": decision.missing,
                "reason": decision.reason,
            });
            self.options.log_decision("slugs_low", payload.clone());
            self.tell_hooks("slugs_low", &payload);
            self.options.say(&decision.reason);
        }
        yields_fuel
    }

    fn refuel(&mut self, fuel_kg: f64, home_tank_target: Option<f64>, refuel_for_departure: bool, tick: &mut Tick) {
        let max_bay_fill = self.options.overlay.fuel.effective_max_bay_fill_kg();
        let reserved_cargo_fuel_kg: f64 = self
            .state
            .goals
            .iter()
            .filter(|g| g.needs_ship())
            .map(|g| upcoming_can_put_fuel_kg(&g.goal))
            .fold(0.0, |acc, v| acc + v);
        let under_bay_cap = max_bay_fill.is_none_or(|cap| fuel_kg + MIN_LOADABLE_FUEL_STACK_KG < cap);
        let rest_top_up = ((((self.options.overlay.fuel.effective_keep_ready_kg().is_some()
            && self.rests(tick.world.snap.solar_system_id)
            && tick.world.snap.fuel_missing_tank)
            || home_tank_target.is_some())
            && reserved_cargo_fuel_kg <= 0.0)
            || refuel_for_departure)
            && under_bay_cap;
        let raw_cargo_kg = self.polls.cached_cargo_fuel_kg().unwrap_or(0.0);
        let cargo_tenths = (raw_cargo_kg * 10.0).round() as i64;
        let fuel_tenths = (fuel_kg * 10.0).round() as i64;
        if let Some((stalled_cargo, stalled_docked, stalled_fuel)) = self.ship.fuel_guard_stalled
            && (cargo_tenths > stalled_cargo
                || tick.world.ws.docked != stalled_docked
                || fuel_tenths > stalled_fuel + 50)
        {
            self.ship.fuel_guard_stalled = None;
        }
        let cargo_kg = if self.ship.fuel_guard_stalled.is_some() {
            None
        } else {
            self.polls.cached_cargo_fuel_kg().filter(|&kg| {
                (kg > 0.0 && fuel_kg < FUEL_GUARD_LOW_KG)
                    || (rest_top_up && kg >= MIN_LOADABLE_FUEL_STACK_KG)
            })
        };
        let rests_dark = self.rests_dark(&tick.world.snap);
        // Power that is off on purpose comes back with any fuel at all, because the ship had it until then.
        let can_power = fuel_kg > 10.0 || self.state.power_off && fuel_kg > 0.0;
        let can_go_dark = tick.world.snap.speed < CRAFT_PARKED_SPEED_MPS
            && !tick.world.ws.cast_plotted
            && !self.cast_plotted
            && !self.is_order_out();
        let (goal_id, command, why) = if !tick.world.ws.ship_powered && !rests_dark && can_power {
            let why = format!("restore ship power (fuel={fuel_kg:.0} kg, ship_powered=false)");
            ("P1:power", ShipCommand::SetShipPower { powered: true }, why)
        } else if tick.world.ws.ship_powered && rests_dark && can_go_dark {
            let why = format!("rest with the power off, as a mission asks (fuel={fuel_kg:.0} kg)");
            ("P1:power", ShipCommand::SetShipPower { powered: false }, why)
        } else if let Some(cargo_kg) = cargo_kg {
            let why = if fuel_kg < FUEL_GUARD_LOW_KG {
                format!("auto-refuel bays ({fuel_kg:.0} kg < {FUEL_GUARD_LOW_KG:.0} kg; {cargo_kg:.0} kg fuel in cargo)")
            } else if refuel_for_departure {
                format!("pre-departure refuel bays ({fuel_kg:.0} kg in tanks, {cargo_kg:.0} kg in cargo)")
            } else if let Some(cap_kg) = home_tank_target {
                format!("auto-refuel bays at home until full ({fuel_kg:.0}/{cap_kg:.0} kg in tanks, {cargo_kg:.0} kg in cargo)")
            } else {
                format!("auto-refuel bays at rest (missing a tank; {fuel_kg:.0} kg in tanks, {cargo_kg:.0} kg in cargo)")
            };
            let step = Box::new(Step::Refuel {
                amount: None,
                fuel_type: self.options.overlay.fuel.preferred_fuel_type.clone(),
                floor_kg: None,
                to_kg: max_bay_fill,
            });
            ("P1:fuel_guard", ShipCommand::ExecuteStep { step, known_wrecks: Vec::new(), drill_reach_m: None, drill_standoff_m: None, has_following_drill: false, next_drill_pilot: None }, why)
        } else {
            return;
        };
        tick.orders.push(own_order(goal_id, ResourceSlot::ShipSystem, command, why));
    }

    /// Whether no mission has anything to do with the ship but to wait.
    fn rests(&self, solar_system_id: u64) -> bool {
        let waits = |goal: &ActiveGoal| {
            matches!(current_step(&goal.goal), Some(GoalKind::WaitUntil { .. } | GoalKind::RechargeCap { .. }))
        };
        want_ship(&self.state.goals, solar_system_id).next().is_none_or(waits)
    }

    /// Whether the daemon keeps the ship's main power off, because a mission [waits without it](wants_power_off). Not while
    /// the ship still has to get [into shade](Self::park), nor while armed raiders are at hand, since it needs the power to
    /// fight or leave them. They count from as far away as any gun has them fought, because the ship's own one shows only
    /// with the power on.
    fn rests_dark(&self, snap: &SafetySnapshot) -> bool {
        self.daemon.is_some()
            && self.seek_shade.is_none()
            && wants_power_off(&self.state.goals, snap.solar_system_id)
            && Self::ferals_at_hand(snap, 0.0).is_empty()
    }

    /// Whether the power is off on purpose and comes back once the ship is needed. With empty tanks it does not.
    fn power_comes_back(&self, snap: &SafetySnapshot) -> bool {
        self.state.power_off && snap.fuel.is_none_or(|fuel_kg| fuel_kg > 0.0)
    }

    /// Books whether the power is off on purpose, and tells the log and those who see the ship of it, again in each session.
    fn note_power_off(&mut self, tick: &Tick) {
        let wants_it = !self.escape.active && self.rests_dark(&tick.world.snap);
        let told = self.polls.cached_abilities().and_then(|v| v["ship_powered"].as_bool());
        // It stays booked until the power is really back, also while the game still has to carry out the order. Without
        // power the generator gives nothing and there is no capacitor, so either one shows that it is back. A ship may
        // have no Capacitor online, or none at all.
        let snap = &tick.world.snap;
        let is_back = snap.power_output.is_some_and(|mw| mw > 0.0) || snap.capacitor_capacity > 0.0;
        let is_off = match told {
            Some(false) => wants_it || self.state.power_off,
            Some(true) if is_back => wants_it && self.state.power_off,
            _ => self.state.power_off,
        };
        let has_changed = is_off != self.state.power_off;
        if has_changed {
            self.state.power_off = is_off;
            self.save();
        }
        if has_changed || is_off != self.logged.power_off {
            self.options.log_decision("power_off", json!({"on_purpose": is_off}));
            self.logged.power_off = is_off;
        }
    }

    /// While the power is off on purpose, holds back the daemon's own work that needs it, and every order of a mission until
    /// the power is back. With empty tanks it does not come back, and a mission may be what brings the fuel.
    fn hold_without_power(&self, tick: &mut Tick) {
        let snap = &tick.world.snap;
        if self.escape.active || !self.power_comes_back(snap) && !self.rests_dark(snap) {
            return;
        }
        let needs_power = |command: &ShipCommand| {
            matches!(
                command,
                ShipCommand::StartCraft { .. }
                    | ShipCommand::CollectCraft { .. }
                    | ShipCommand::RepairHull
                    | ShipCommand::SwitchGun { .. }
                    | ShipCommand::FlyToPoint { .. }
                    | ShipCommand::EscapeCast
            )
        };
        // (the modules all show as offline, so that even the safety would switch guns and reactors)
        tick.orders.retain(|order| order.priority < 2 && !needs_power(&order.command));
    }

    /// Has [Debris refined](crate::refine) at rest. During a step the work beside it sees to that.
    fn watch_debris(&mut self, tick: &mut Tick) {
        let rests = self.rests(tick.world.snap.solar_system_id) && !self.escape.active;
        if rests && let Some(hold) = self.polls.cached_cargo() {
            tick.orders.extend(refining(&self.state, &tick.world.industry, hold));
        }
    }

    /// Whether `P1:drop` is blocked by the game's 5-throws-in-5-minutes throttle.
    fn drop_throttled(&self) -> bool {
        self.ship
            .thrown
            .len()
            .checked_sub(THROWS)
            .is_some_and(|idx| self.ship.thrown[idx].elapsed() < THROWS_PER)
    }

    /// Whether `P1:drop` is ready to run without being throttled or backed off after a refusal.
    fn drop_ready_now(&self) -> bool {
        !self.state.drop_after_refine.is_empty()
            && !self.drop_throttled()
            && !self.ship.refusals.has(DROPPING)
    }

    /// Jettisons unwanted bulk goods produced by `P1:refine` when a wreck/loot mission requested `drop`.
    fn watch_drop(&mut self, tick: &mut Tick) {
        if self.state.drop_after_refine.is_empty() {
            return;
        }
        if tick.world.ws.docked {
            self.state.drop_after_refine.clear();
            return;
        }
        if self.escape.active
            || self.signals.needs_answers()
            || self.drop_throttled()
            || self.polls.cached_abilities().is_some_and(shield::is_up)
        {
            return;
        }
        let Some(hold) = self.polls.cached_cargo() else { return };
        let (item_ids, goods) = drop_stacks(hold, &self.state.drop_after_refine, &self.options.overlay.keep);
        if item_ids.is_empty() {
            self.state.drop_after_refine.clear();
            return;
        }
        let why = format!("leave behind refined spare goods ({})", goods.join(", "));
        tick.orders.push(own_order(
            DROPPING,
            ResourceSlot::CargoTransfer,
            ShipCommand::Jettison { item_ids, goods },
            why,
        ));
    }

    /// Has the pilot take an inoculation once Corruption injures the shell. During a step its own looks see to that.
    fn watch_shell(&mut self, tick: &mut Tick) {
        let world = &tick.world;
        if world.ws.psyche_inoculations == 0 || !wants_inoculation(&world.snap) {
            return;
        }
        let why = format!("Corruption injures the pilot's shell, which has {:.0} points by now", world.snap.shell_points);
        let command = ShipCommand::UseConsumable { type_name: INOCULATION.into() };
        let order = own_order("P0:shell", ResourceSlot::ShipSystem, command, why);
        // An escape goes on beside it.
        tick.orders.push(CommandProposal { priority: 0, ..order });
    }

    /// Has the hull repaired at rest, between two steps and during an escape. During a step its own looks see to that.
    /// Stops a unit that was left on, since every run takes fuel, also with a whole hull.
    fn watch_hull(&mut self, tick: &mut Tick) {
        // A Leap has to be let go of on time.
        if self.signals.needs_answers() || tick.world.ws.docked {
            return;
        }
        let Some(abilities) = self.polls.cached_abilities() else { return };
        let snap = &tick.world.snap;
        let (command, why) = if wants_repair(snap) && idle_repair_unit(abilities).is_some() {
            (ShipCommand::RepairHull, format!("repair {:.0} points of hull damage", snap.hull_damage))
        } else if !is_damaged(snap)
            && self.ticks.is_multiple_of(STOP_REPAIR_TICKS)
            && let Some(unit) = running_repair_unit(abilities)
        {
            (ShipCommand::StopRepair { module_id: unit.clone() }, "the repair unit runs with a whole hull".to_string())
        } else {
            return;
        };
        tick.orders.push(own_order("P1:repair", ResourceSlot::RepairUnit, command, why));
    }

    /// Switches the gun on while a player could attack the ship, so that it can fight back, and off again afterwards, and
    /// every gun off while the ship rests.
    async fn watch_gun(&mut self, tick: &mut Tick) {
        // The weapon to fight with shows only in a look at the modules from after the switch, which takes the game a
        // moment. The switch may also have come during a step. During a Leap under `when_attacked = "leave"`, defer
        // the refresh until the Leap finishes so extra module polls cannot crowd the Leap's wire budget.
        let feral_fight = tick
            .world
            .active_feral_fight
            .as_ref()
            .is_some_and(|f| f.fight);
        let needs_weapon_during_leap = feral_fight
            || self.active_when_attacked(tick.world.snap.solar_system_id) != WhenAttacked::Leave;
        if !self.signals.needs_answers() || needs_weapon_during_leap {
            let switched = self.options.gun_power.switched();
            if switched != self.ship.gun_switched {
                self.ship.gun_switched = switched;
                self.forget_modules();
            } else if switched.is_some_and(|(at, on)| on && at.elapsed() < GUN_SHOWS)
                && self.ship.fitted.weapon_id.is_none()
            {
                self.polls.invalidate_modules();
            }
        }
        // A Leap has to be let go of on time, and a docked ship fights nobody.
        if self.signals.needs_answers() || tick.world.ws.docked {
            return;
        }
        if self.polls.cached_modules().is_some_and(|modules| ghost_world::wire::weapons(modules).is_empty()) {
            return;
        }
        let snap = &tick.world.snap;
        let drills = self.state.goals.iter().any(|goal| flies_drill(&goal.goal));
        let (no_gun_on, skip_pilot) = match first_step(&self.state.goals, snap.solar_system_id) {
            Some(Step::KiteDrill { unarmed: Some(true), pilot, .. }) => (true, *pilot),
            Some(Step::KiteDrill { pilot: Some(pid), .. }) => (!self.escape.active, Some(*pid)),
            _ => (false, None),
        };
        let rests = !self.escape.active && snap.aggressors.is_empty();
        let shielded = self.polls.cached_abilities().is_some_and(shield::is_up);
        let cloaked = self.signals.is_cloaked();
        let duty = Duty { rests, drills, no_gun_on, skip_pilot, shielded, cloaked, from_daemon: true, feral_fight };
        let gun_options = self.effective_options(snap.solar_system_id);
        let Some(switch) = gun_switch(self.client, snap, &gun_options, Some(duty)).await else { return };
        let command = ShipCommand::SwitchGun { module_ids: switch.module_ids, online: switch.online };
        // Of the safety, since an escape keeps every other order off the gun, and the ship has to be able to fight
        // back where it would leave otherwise.
        let goal_id = "P0:gun".into();
        tick.orders.push(CommandProposal { priority: 0, goal_id, resource: ResourceSlot::MinerOrWeapon, command, reason: switch.why });
    }

    /// Checks each newly seen hull (`ship_item_id`) once for an online CHISTA module (type 99274)
    /// and schedules taking it offline at lowest priority so mission starts are never delayed.
    fn watch_chista(&mut self, tick: &mut Tick) {
        if self.daemon.is_none()
            || self.escape.active
            || self.signals.needs_answers()
            || self.signals.is_cloaked()
            || self.ship.flown_by_hand
        {
            return;
        }
        let Some(ship_item_id) = self.polls.ship_item_id().filter(|&id| id != 0) else {
            return;
        };
        if self.state.chista_checked_hulls.contains(&ship_item_id) {
            return;
        }
        let Some(modules) = self.polls.cached_modules() else {
            return;
        };
        let Some(module_ids) = ghost_world::wire::online_chista_module_ids(modules) else {
            return;
        };
        if module_ids.is_empty() {
            self.state.chista_checked_hulls.insert(ship_item_id);
            self.save();
            return;
        }
        let reason = format!(
            "take CHISTA (type {}) offline once on newly seen hull {ship_item_id}",
            ghost_world::wire::CHISTA_TYPE_ID
        );
        tick.orders.push(CommandProposal {
            priority: u8::MAX,
            goal_id: CHISTA_OFFLINE.into(),
            resource: ResourceSlot::ShipSystem,
            command: ShipCommand::SwitchChistaOffline { ship_item_id, module_ids },
            reason,
        });
    }

    /// Switches off spare online Leap engines while the ship rests in shade with no danger, so
    /// escapes start with the mission's requested Leap count without ever waiting to trim.
    async fn trim_spare_leaps_at_rest(&mut self, world: &ArbiterWorld) {
        if self.escape.active
            || self.signals.needs_answers()
            || self.signals.is_cloaked()
            || self.ship.flown_by_hand
            || self.ship.leap.is_some()
            || world.ws.leaping
            || !world.snap.in_space
            || world.ws.docked
            || !world.snap.is_shaded(self.options.limits.sunlit_k)
            || !world.snap.aggressors.is_empty()
            || !world.snap.npcs.is_empty()
            || world.ws.heat_triggered
            || world.ws.heat_grace > 0.0
            || !self.rests(world.snap.solar_system_id)
            || !self.client.holds_lease()
        {
            return;
        }
        let mut opts = self.options.clone();
        opts.max_online_leaps = self
            .state
            .goals
            .iter()
            .find(|g| !g.cancelling && g.max_online_leaps.is_some())
            .and_then(|g| g.max_online_leaps)
            .or(self.options.max_online_leaps);
        let want_keep = opts.max_online_leaps.unwrap_or(1).max(1);
        let ship_ball_id = world.snap.ship_ball_id.as_deref();
        let needs_trim = match self.client.kept() {
            Some(kept) => {
                if let Some((id, ids)) = kept
                    .online_leaps
                    .as_ref()
                    .filter(|(id, _)| ship_ball_id.is_none_or(|want| want == id))
                {
                    let already_trimmed_here = kept
                        .leaps_trimmed
                        .as_ref()
                        .filter(|(tid, _, _, _)| tid == id)
                        .is_some_and(|(_, trimmed_ids, _, trimmed_want)| {
                            trimmed_ids == ids && *trimmed_want <= want_keep
                        });
                    ids.len() > want_keep && !already_trimmed_here
                } else {
                    self.polls.cached_modules().is_some_and(|m| {
                        ghost_world::wire::parse_fitted_modules(m).online_leap_ids.len() > want_keep
                    })
                }
            }
            None => self.polls.cached_modules().is_some_and(|m| {
                ghost_world::wire::parse_fitted_modules(m).online_leap_ids.len() > want_keep
            }),
        };
        if !needs_trim {
            return;
        }
        let trimmed =
            crate::exec::leap::trim_extra_online_leaps(self.client, ship_ball_id, &opts).await;
        if trimmed.offlined > 0 {
            self.polls.invalidate_modules();
        }
    }

    /// Engages closing or attacking ferals when `assess_ferals` chose `fight` outside `EscapeMode`
    /// (for example while parked in shade when Frail Mycena close within engagement range).
    fn watch_feral_fight(&mut self, tick: &mut Tick, is_parking: bool) {
        let in_auto_wreck_round = first_step(&self.state.goals, tick.world.snap.solar_system_id)
            .is_some_and(|s| matches!(s, Step::WreckRound { clear: None, .. }));
        if self.escape.active
            || is_parking
            || (!self.rests(tick.world.snap.solar_system_id) && !in_auto_wreck_round)
            || tick.world.ws.docked
            || tick.world.is_held_still()
            || self.signals.is_cloaked()
        {
            return;
        }
        let Some(feral) = tick.world.active_feral_fight.as_ref().filter(|f| f.fight) else {
            return;
        };
        let (Some(target_ball_id), Some(weapon_id)) =
            (&feral.target_ball_id, &tick.world.fitted_weapon_id)
        else {
            return;
        };
        let target_dist_m = tick
            .world
            .snap
            .npcs
            .iter()
            .chain(&tick.world.snap.aggressors)
            .find(|s| s.ball_id == *target_ball_id)
            .map(|s| s.distance_m);
        if tick.world.fitted_weapon_range_m > 0.0
            && target_dist_m.is_some_and(|d| d > tick.world.fitted_weapon_range_m)
        {
            return;
        }
        tick.orders.push(CommandProposal {
            priority: 0,
            goal_id: "P0:feral_fight".into(),
            resource: ResourceSlot::MinerOrWeapon,
            command: ShipCommand::EngageTarget {
                target_ball_id: target_ball_id.clone(),
                weapon_module_id: weapon_id.clone(),
            },
            reason: feral.summary.clone(),
        });
    }

    /// Overlay-driven target-of-opportunity engagement (`P0:opportunistic_attack`): when
    /// `overlay.opportunistic_attack` is `true`, engages a qualifying solo on-grid player who
    /// passes ROE (never_attack, friends/tribe, min_hours, unshielded) and `duel_policy` good
    /// odds, leaves the kill to be looted as `loot_kills` says, and resumes the interrupted mission afterwards.
    fn watch_opportunistic_attack(&mut self, tick: &mut Tick, is_parking: bool) {
        if self.daemon.is_none()
            || !self.options.overlay.opportunistic_attack
            || self.escape.active
            || is_parking
            || tick.world.ws.docked
            || tick.world.is_held_still()
            || self.signals.is_cloaked()
            || tick.headroom.as_ref().is_some_and(|h| h.below_bingo)
            || tick.world.fitted_weapon_id.is_none()
        {
            return;
        }
        let (Some(modules), Some(cargo)) = (self.polls.cached_modules(), self.polls.cached_cargo()) else {
            return;
        };
        let primary_weapons = crate::exec::gun_power::primary_weapon_kind_guns(modules)
            .map(|(_, guns)| guns)
            .unwrap_or_default();
        if primary_weapons.is_empty()
            || crate::exec::gun_power::powerable_gun_count(
                modules,
                tick.world.snap.power_output,
                tick.world.snap.power_load,
                &primary_weapons,
            ) == 0
        {
            return;
        }
        if count_slugs_aboard(Some(modules), cargo).total == 0 {
            return;
        }
        let Some(policy) = self.limits.duel_policy.as_deref() else {
            return;
        };
        let Some((pid, ship_name, range_m)) = pick_opportunistic_target(
            &tick.world.snap,
            &self.options.overlay,
            policy,
            self.options.limits.self_character_id,
            now_ms(),
        ) else {
            return;
        };
        let pilot_label = self.options.overlay.format_pilot_with_baby(&format!("pilot {pid}"), pid);
        let why = format!("opportunistic attack on {pilot_label} ({ship_name}, {:.0} m)", range_m);
        self.options.log_decision(
            "opportunistic_attack",
            json!({"pilot_id": pid, "ship": ship_name, "range_m": range_m.round(), "reason": &why}),
        );
        let step = Box::new(Step::KiteDrill {
            weapon: None,
            types: Vec::new(),
            ship: None,
            frail_only: None,
            target_ball_id: None,
            max_shots: Some(200),
            max_kills: Some(1),
            kills_wanted: std::collections::BTreeMap::new(),
            loot_kills: None,
            room: None,
            min_range_m: None,
            max_range_m: None,
            move_up_m: None,
            hop_trigger_m: None,
            watch_s: Some(10.0),
            leap_backoff: None,
            slug_speed_mps: None,
            abort_other_m: None,
            break_on_lock: None,
            follow_lead: None,
            alternate_follow_lead: None,
            launch_s: None,
            alternate_launch_s: None,
            unarmed: None,
            max_ship_mps: None,
            cross_mps: None,
            moves: None,
            offline_after: false,
            pilot: Some(pid),
            hunt_players: None,
            min_hours: self.options.overlay.opportunistic_min_hours,
            hunt: None,
            lookouts: None,
            pack: None,
            repeat: None,
            between_wrecks: None,
            opportunistic: None,
            max_death_chance: None,
            spar: None,
        });
        tick.orders.push(CommandProposal {
            priority: 0,
            goal_id: "P0:opportunistic_attack".into(),
            resource: ResourceSlot::HullMotion,
            command: ShipCommand::ExecuteStep {
                step,
                known_wrecks: Vec::new(),
                drill_reach_m: None,
                drill_standoff_m: None,
                has_following_drill: false,
                next_drill_pilot: None,
            },
            reason: why,
        });
    }

    /// What the mission that flies the ship says of looting its kills, if it says anything.
    fn loot_kills_asked(&self, solar_system_id: u64) -> Option<LootKills> {
        want_ship(&self.state.goals, solar_system_id).next().and_then(|goal| goal.loot_kills)
    }

    fn kill_of(&self, goal_id: &str) -> Option<usize> {
        let ball_id = goal_id.strip_prefix(LOOTING)?;
        self.kills.iter().position(|left| left.kill.ball_id == ball_id)
    }

    /// Takes over the kills that the looks at the ships around and the drills have booked, to loot them as `set` says.
    fn take_kills(&mut self, set: LootKills) {
        let Some(kills) = self.client.kept().map(|mut kept| std::mem::take(&mut kept.kills)) else { return };
        for kill in kills {
            if self.kills.iter().any(|left| left.kill.ball_id == kill.ball_id) {
                continue;
            }
            self.kills.push(KillToLoot { kill, set, since: Instant::now(), why: "there was no time for it".into() });
            if !set.on {
                let last = self.kills.len() - 1;
                self.kills[last].why = "`loot_kills` is off".into();
                self.leave_kill(last);
            }
        }
    }

    /// Gives up one of the kills, and tells the log why.
    fn leave_kill(&mut self, at: usize) {
        let KillToLoot { kill, why, .. } = self.kills.swap_remove(at);
        let what = json!({"ball_id": kill.ball_id, "type_name": kill.type_name, "at": kill.at});
        self.options.log_decision("kill_not_looted", json!({"kill": what, "why": why}));
    }

    /// Loots what the ship's kills left, whoever ordered the fire, before the goals go on. What stands in the way may
    /// pass, so the ship tries for as long as the setting allows.
    fn watch_kills(&mut self, tick: &mut Tick, is_parking: bool) {
        let system_id = tick.world.snap.solar_system_id;
        let set = self.loot_kills_asked(system_id).unwrap_or(self.options.overlay.loot_kills);
        self.take_kills(set);
        if self.kills.is_empty() {
            return;
        }
        let held = if self.escape.active {
            Some("the ship escapes")
        } else if is_parking {
            Some("the ship has to get into shade")
        } else if tick.orders.iter().any(|order| order.priority == 0) {
            Some("the ship fights")
        } else if self.manual_owner_hold() {
            Some("the pilot flies by hand")
        } else if tick.world.ws.docked {
            Some("the ship is docked")
        } else if tick.headroom.as_ref().is_some_and(|headroom| headroom.below_bingo) {
            Some("the fuel is needed for the way home")
        } else {
            None
        };
        let here = tick.world.snap.position;
        let far_m = |left: &KillToLoot| here.map_or(f64::INFINITY, |here| norm(sub(left.kill.at, here)));
        for at in (0..self.kills.len()).rev() {
            let to_m = far_m(&self.kills[at]);
            let left = &mut self.kills[at];
            let has_left = left.kill.solar_system_id != system_id;
            if has_left {
                left.why = "the ship has left the system".into();
            } else if let Some(why) = held {
                left.why = why.into();
            } else if to_m > left.set.within_m {
                left.why = format!("it lies {:.0} km away, beyond the {:.0} km of `loot_kills`", to_m / 1e3, left.set.within_m / 1e3);
            }
            if has_left || left.since.elapsed().as_secs_f64() > left.set.within_s {
                self.leave_kill(at);
            }
        }
        let waits = self.kills.first().and(held).unwrap_or_default();
        self.client.log_change("kills_wait", waits, json!({"kills": self.kills.len(), "reason": waits}));
        if held.is_some() {
            return;
        }
        let mut near: Vec<(f64, &KillToLoot)> = self.kills.iter().map(|left| (far_m(left), left)).collect();
        near.retain(|(to_m, left)| *to_m <= left.set.within_m);
        near.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (to_m, KillToLoot { kill, .. }) in near {
            let step = Step::LootNearby {
                object_type: None,
                radius: Some(kill.within_m),
                at: Some(kill.at),
                room: None,
                keep: Keep::default(),
                drop: DropGoods::default(),
            };
            let command = ShipCommand::ExecuteStep {
                step: Box::new(step),
                known_wrecks: Vec::new(),
                drill_reach_m: None,
                drill_standoff_m: None,
                has_following_drill: false,
                next_drill_pilot: None,
            };
            let why = format!("loot what our kill {} left, {:.1} km away", kill.type_name, to_m / 1_000.0);
            tick.orders.push(own_order(&format!("{LOOTING}{}", kill.ball_id), ResourceSlot::HullMotion, command, why));
        }
    }

    /// Logs the fuel every few minutes and when it falls below what the way home takes. Of that, or of less than the next
    /// cast takes, it tells the hooks once, and so it does of less than the reserve.
    fn log_headroom(&mut self, headroom: &FuelHeadroom) {
        let watch = &mut self.ship.fuel;
        let is_due = watch.was_below_bingo != Some(headroom.below_bingo)
            || watch.logged.is_none_or(|at| at.elapsed() >= FUEL_HEADROOM_LOG_INTERVAL);
        if is_due {
            (watch.logged, watch.was_below_bingo) = (Some(Instant::now()), Some(headroom.below_bingo));
            self.options.log_decision("fuel_headroom", json!(headroom));
        }
        let reserve_kg = self.options.overlay.fuel.effective_reserve_kg();
        let has_kg = headroom.total_fuel_kg;
        let is_low = [has_kg < reserve_kg, headroom.below_bingo || has_kg < FUEL_CAST_RESERVE_KG];
        let was_low = std::mem::replace(&mut watch.was_low, is_low);
        let told = [
            ("reserve_low", "ready and producible fuel together are below the reserve"),
            ("fuel_low", "total ready + producible fuel headroom below trip-home bingo floor"),
        ];
        for (_, (event, reason)) in told.into_iter().enumerate().filter(|(i, _)| is_low[*i] && !was_low[*i]) {
            let payload = json!({
                "fuel_kg": headroom.bay_fuel_kg,
                "cargo_fuel_kg": headroom.cargo_dfuel_kg,
                "ready_fuel_kg": headroom.ready_fuel_kg,
                "producible_dfuel_kg": headroom.producible_dfuel_kg,
                "total_fuel_kg": headroom.total_fuel_kg,
                "trip_home_kg": headroom.trip_home_kg,
                "escape_reserve_kg": headroom.escape_reserve_kg,
                "reserve_kg": reserve_kg,
                "bingo_floor_kg": headroom.bingo_floor_kg,
                "total_casts": headroom.total_casts,
                "casts_above_bingo": headroom.casts_above_bingo,
                "reason": reason,
            });
            self.options.log_decision(event, payload.clone());
            self.tell_hooks(event, &payload);
        }
    }

    /// Whether the ship can only wait, because it cannot move, as behind its shield, or has to flee without power.
    fn is_stuck(&self, world: &ArbiterWorld) -> bool {
        world.is_held_still() || self.escape.active && !world.ws.ship_powered
    }

    /// Drops every flight of a ship that is [stuck](Session::is_stuck), and every cast of its escape unless only its
    /// engine is offline. The game would refuse them, so in danger the ship stays where it is.
    fn hold_if_stuck(&mut self, tick: &mut Tick) {
        let mut stays = "";
        let is_shielded = self.polls.cached_abilities().is_some_and(shield::is_up);
        if self.is_stuck(&tick.world) || is_shielded {
            let can_cast = tick.world.ws.ship_powered && !is_shielded;
            let orders = tick.orders.len();
            tick.orders.retain(|order| {
                let keep = match order.resource {
                    ResourceSlot::HullMotion => {
                        can_cast && matches!(order.command, ShipCommand::Undock | ShipCommand::CancelDocking)
                    }
                    // That of a mission goes out and tells by its failure what is in its way.
                    ResourceSlot::CastSlot => can_cast || !is_own(&order.goal_id),
                    _ => true,
                };
                if !keep && order_needs_shield_down(order) {
                    if order.priority == 0 {
                        tick.held_escape_move = true;
                    } else {
                        tick.held_own_move = true;
                    }
                }
                keep
            });
            if tick.orders.len() < orders {
                stays = "the ship cannot move and stays where it is";
                self.escape.clear_escape_fly();
                self.escape_route = None;
            }
        }
        self.client.log_change("held_still", stays, json!({"reason": stays}));
    }

    /// Records that the game has stopped the Displacement Shield by itself, in the game's words, and has the next look read
    /// again what the modules do.
    fn watch_shield_stop(&mut self) {
        let told = self.signals.feed.recent("game_message", SHIELD_STOP_TOLD);
        let Some(text) = told.iter().rev().find_map(shield::stop_text) else { return };
        self.signals.feed.forget("game_message", |event| shield::stop_text(event).is_some());
        let goals: Vec<&str> = self.state.goals.iter().map(|goal| goal.id.as_str()).collect();
        let payload = json!({"text": text, "goals": goals});
        self.options.log_decision("shield_dropped", payload.clone());
        self.tell_hooks("shield_dropped", &payload);
        self.options.say(&format!("the shield went down without an order: {text}"));
        self.status.last_event = Some(format!("shield_dropped: {text}"));
        self.shield_stopped = Some(text.to_owned());
        self.polls.forget_abilities();
    }

    /// Raises a fitted Displacement Shield only when `self.state.raise_shield` was explicitly
    /// latched (by a mission's trailing `shield` step waiting on cooldown, a failed mission that
    /// opted into `shield_on_failure: true`, or disconnect/rejoin recovery) and the ship is at rest
    /// with nothing about to move, cast, or repair. During a heat-only escape with the shield
    /// raised or rising, lowers the shield first (before Thermal Salves while below the 800 K cast
    /// limit) when no player/raider threat holds the shield up and unshielding lets the ship cast
    /// or move to shade.
    fn watch_shield(&mut self, tick: &mut Tick) {
        if self.escape.active {
            let below_cast_limit =
                tick.world.snap.internal_k < ghost_world::thermal::CAST_SAFE_START_K;
            let heat_only_escape = self.options.auto_escape
                && self.escape.from_heat
                && !self.escape.from_someone
                && !tick.world.ws.docked
                && tick.world.ws.ship_powered
                && !self.signals.needs_answers()
                && tick.world.snap.aggressors.is_empty()
                && !tick.world.ws.threats.under_active_fire
                && !tick.world.ws.threats.attacking_me
                && !tick.world.ws.threats.targeting_me;
            let can_escape_unshielded = tick.held_escape_move
                || (below_cast_limit
                    && ghost_world::cast::can_cast_away(&tick.world.ws, tick.world.has_cast_gear));
            if heat_only_escape
                && can_escape_unshielded
                && let Some(abilities) = self.polls.cached_abilities()
                && shield::is_up(abilities)
                && shield::why_it_stays_up(&tick.world.snap, &self.options.limits).is_none()
            {
                let has_explicit_shield_down = tick.orders.iter().any(|order| {
                    matches!(&order.command, ShipCommand::ExecuteStep { step, .. } if matches!(**step, Step::Shield { up: false, .. }))
                });
                let needs_power = tick.orders.iter().any(|order| {
                    order.priority == 0 && matches!(order.command, ShipCommand::SetShipPower { .. })
                });
                if !has_explicit_shield_down && !needs_power {
                    if below_cast_limit {
                        let before = tick.orders.len();
                        tick.orders.retain(|order| {
                            !(order.priority == 0
                                && order.resource == ResourceSlot::ShipSystem
                                && matches!(order.command, ShipCommand::UseConsumable { .. }))
                        });
                        if tick.orders.len() < before {
                            self.escape.salve_used_ms = 0;
                        }
                    }
                    let ship_system_busy = tick.orders.iter().any(|order| {
                        order.priority == 0 && order.resource == ResourceSlot::ShipSystem
                    });
                    if !ship_system_busy {
                        let cmd = ShipCommand::ExecuteStep {
                            step: Box::new(Step::Shield { up: false, beside_parked: None }),
                            known_wrecks: Vec::new(),
                            drill_reach_m: None,
                            drill_standoff_m: None,
                            has_following_drill: false,
                            next_drill_pilot: None,
                        };
                        tick.orders.push(CommandProposal {
                            priority: 0,
                            goal_id: "P0:safety".into(),
                            resource: ResourceSlot::ShipSystem,
                            command: cmd,
                            reason: "lower Displacement Shield to escape heat".into(),
                        });
                    }
                }
            }
            return;
        }
        if self.daemon.is_none()
            || self.state.raise_shield.is_none()
            || tick.world.ws.docked
            || !tick.world.ws.ship_powered
            || self.signals.needs_answers()
        {
            return;
        }
        let Some(abilities) = self.polls.cached_abilities().cloned() else { return };
        if !shield::has_shield(&abilities) {
            self.clear_raise_shield();
            return;
        }
        let has_explicit_shield_step = tick.orders.iter().any(|order| {
            matches!(&order.command, ShipCommand::ExecuteStep { step, .. } if matches!(**step, Step::Shield { .. }))
        });
        if has_explicit_shield_step {
            return;
        }
        let snap = &tick.world.snap;
        let shield_up = shield::is_up(&abilities);
        if shield_up {
            self.clear_raise_shield();
            return;
        }
        let active_ship_goal = want_ship(&self.state.goals, snap.solar_system_id).next();
        if let Some(goal) = active_ship_goal {
            // Only a goal whose active step needs the shield down clears a latched mission-requested
            // shield raise (keeping it latched across daemon-queued bingo-home in case bingo-home
            // itself fails). Resting orders such as refuel, print/craft, and wait keep
            // `raise_shield` latched so the shield still comes up once the ship is idle or resting.
            if goal.id != "bingo-home" && goal_kind_wants_shield_down(&goal.goal) {
                self.clear_raise_shield();
            }
            if want_ship(&self.state.goals, snap.solar_system_id)
                .any(|g| goal_remaining_wants_shield_down(&g.goal))
                || tick
                    .orders
                    .iter()
                    .any(|order| order.resource == ResourceSlot::ShipSystem)
            {
                return;
            }
        }
        if self.ship.flown_by_hand {
            self.clear_raise_shield();
            return;
        }
        let shade_blocks = snap.external_k >= snap.overheat_at_k;
        if !shield::can_raise(&abilities)
            || snap.cannot_move()
            || self.state.breaks_off_from.is_some()
            || self.ship.leap.is_some()
            || self.is_order_out()
            || snap.speed >= CRAFT_PARKED_SPEED_MPS
            || shade_blocks
            || tick.held_own_move
            || tick.orders.iter().any(order_needs_shield_down)
            || self.drop_ready_now()
            || self.signals.is_cloaked()
            || tick.world.active_feral_fight.as_ref().is_some_and(|f| f.fight)
            || running_repair_unit(&abilities).is_some()
        {
            return;
        }
        let Some(reason) = self.state.raise_shield.clone() else {
            return;
        };
        let cmd = ShipCommand::ExecuteStep {
            step: Box::new(Step::Shield { up: true, beside_parked: None }),
            known_wrecks: Vec::new(),
            drill_reach_m: None,
            drill_standoff_m: None,
            has_following_drill: false,
            next_drill_pilot: None,
        };
        tick.orders.push(own_order(
            SHIELDING,
            ResourceSlot::ShipSystem,
            cmd,
            reason,
        ));
    }

    // ---- P2 and on: the goals ----

    /// Checks what the missions require whose turn it is. One that lacks something waits for the missions before it, which
    /// may make or fit it, and is given up after them.
    async fn check_requirements(&mut self, world: &ArbiterWorld) {
        let active_ids: HashSet<&str> = self.state.goals.iter().map(|g| g.id.as_str()).collect();
        self.craft_checked.retain(|(id, _)| active_ids.contains(id.as_str()));
        self.cast_checked.retain(|(id, _)| active_ids.contains(id.as_str()));
        self.heat_checked.retain(|(id, _)| active_ids.contains(id.as_str()));
        // Without power the ship shows neither its charge nor what its modules can do, so the checks wait for it.
        if self.power_comes_back(&world.snap) {
            return;
        }
        let system = world.snap.solar_system_id;
        let first = want_ship(&self.state.goals, system).next().map(|goal| goal.id.clone());
        let (mut is_first, mut failed) = (true, None);
        for goal in &mut self.state.goals {
            if is_first
                && failed.is_none()
                && let Some(why) = goal_missing_go_home_destination(&goal.goal, &self.options.overlay.fuel)
            {
                failed = Some((goal.id.clone(), why.to_owned()));
            }
            // While it waits, the readings at hand tell when it is worth asking.
            let seems_met = || {
                let (modules, cargo) = self.polls.cached_modules().zip(self.polls.cached_cargo())?;
                Some(what_is_lacking(&goal.requires, modules, cargo, world.snap.fuel?).is_none())
            };
            let is_its_turn = !goal.needs_ship() || first.as_ref() == Some(&goal.id);
            if !goal.requires.is_empty() && is_its_turn && (is_first || seems_met() == Some(true)) {
                match check_requirements(self.client, &goal.requires).await {
                    Ok(()) => goal.requires = Requirements::default(),
                    Err(error) if is_first => failed = Some((goal.id.clone(), format!("{error:#}"))),
                    Err(_) => {}
                }
            }
            let cursor = goal.steps_done();
            if cursor > 0 {
                self.craft_checked.remove(&(goal.id.clone(), 0));
                self.cast_checked.remove(&(goal.id.clone(), 0));
                self.heat_checked.remove(&(goal.id.clone(), 0));
            }
            if is_first
                && failed.is_none()
                && !goal.override_escape
                && !self.escape.active
                && !self.policy_override_escape
                && !self.heat_checked.contains(&(goal.id.clone(), cursor))
            {
                self.heat_checked.insert((goal.id.clone(), cursor));
                if let Some(here) = world.snap.position {
                    let fitted_modules = self
                        .polls
                        .cached_modules()
                        .map(ghost_world::wire::parse_fitted_modules);
                    let has_online_leap = fitted_modules
                        .as_ref()
                        .is_some_and(|f| f.has_online_leap && f.online_boosters > 0)
                        || (world.fitted_leap_id.is_some()
                            && world.ws.ship_params.online_boosters > 0);
                    let is_shaded_here = world.ws.indoors
                        || world.snap.is_shaded(self.options.limits.sunlit_k);
                    let cruise_mps = world
                        .snap
                        .max_speed
                        .unwrap_or(world.ws.ship_params.cruise_speed_mps)
                        .max(world.snap.speed)
                        .max(25.0);
                    let mut ship_params_for_check = world.ws.ship_params.clone();
                    ship_params_for_check.cruise_speed_mps = cruise_mps;
                    ship_params_for_check.has_online_leap = has_online_leap;
                    ship_params_for_check.cap_mj = world.ws.cap_mj;
                    ship_params_for_check.cap_max_mj = world.snap.capacitor_capacity;
                    let shortest_leap_m = ship_params_for_check.shortest_leap_m();
                    let mut pos = here;
                    let mut total_sublight_m = 0.0_f64;
                    let mut sublight_legs = 0usize;
                    let mut has_travel_leg = false;
                    let mut first_dest: Option<Vec3> = None;
                    let mut last_dest: Option<Vec3> = None;
                    let mut trip_legs: Vec<ghost_world::thermal::TripHeatLeg> = Vec::new();
                    let mut has_cast_leg = false;
                    let mut cast_legs = 0usize;
                    let mut sunlit_k_for_sublight: Option<f64> = None;
                    let mut collision_objects: Option<Value> = None;

                    for step in goal.steps().iter().skip(cursor) {
                        let GoalKind::DelegatedStep { step, .. } = step else {
                            break;
                        };
                        match step.as_ref() {
                            Step::Flight(FlightTo::Point { point: dest, gap, leap, system: in_system, economy, cast, .. }) => {
                                let leg_m = norm(sub(*dest, pos));
                                let gap_m = gap.unwrap_or(50.0);
                                let is_first_move = first_dest.is_none();
                                // Refuse up front when casting is forbidden (`cast: false`) or
                                // the ship lacks online cast gear. Otherwise `runner.rs` compares
                                // engines/Leap against a cast and casts (or refuses naming missing
                                // fuel/quote refusal).
                                if is_first_move
                                    && !has_cast_leg
                                    && (*cast == Some(false) || !self.polls.has_casting_gear())
                                    && let Err(too_far) = crate::exec::nav::ensure_within_travel(leg_m)
                                    && match in_system {
                                        None => true,
                                        Some(system) => {
                                            crate::resolve::is_current_solar_system(
                                                self.client,
                                                system,
                                                Some(world.snap.solar_system_id),
                                                Some(&self.atlas),
                                            )
                                            .await
                                        }
                                    }
                                {
                                    let msg = if *cast == Some(false) {
                                        format!("{too_far:#}")
                                    } else {
                                        format!(
                                            "cannot cast to target ({:.0} km, beyond engine travel limit {:.0} km): missing an online Torchlighter and Cast Torch",
                                            leg_m / 1_000.0,
                                            crate::exec::nav::TRAVEL_MAX_M / 1_000.0
                                        )
                                    };
                                    failed = Some((goal.id.clone(), msg));
                                    break;
                                }
                                // When a far point will auto-cast, model it as a cast landing
                                // instead of an engine/Leap leg so sunlit trip_heat does not
                                // reject a 9 AU flight as years of sunlit sublight travel.
                                if *cast != Some(false)
                                    && *leap != Some(true)
                                    && self.polls.has_casting_gear()
                                    && leg_m > crate::exec::nav::TRAVEL_MAX_M
                                {
                                    let dest_is_known_shade = world
                                        .ws
                                        .atlas_shades
                                        .iter()
                                        .any(|&s| norm(sub(s, *dest)) <= 250.0)
                                        || self.atlas.system(system).is_some_and(|sys| {
                                            sys.shades
                                                .iter()
                                                .any(|s| norm(sub(s.point, *dest)) <= 250.0)
                                        });
                                    let landing_k = if dest_is_known_shade {
                                        Ok(ghost_world::thermal::SHADOW_TEMP_K)
                                    } else {
                                        self.atlas.landing_external_k(system, *dest, 0.0)
                                    };
                                    if let Ok(landing_k) = landing_k {
                                        if let Some(prev) = trip_legs.last_mut() {
                                            prev.starts_cast = true;
                                        }
                                        trip_legs.push(ghost_world::thermal::TripHeatLeg {
                                            external_k: Some(landing_k),
                                            seconds: 20.0,
                                            offset: ghost_world::thermal::HeatOffsetMode::Idle,
                                            starts_cast: false,
                                            is_landing: true,
                                            label: Some("cast landing".to_owned()),
                                        });
                                        has_cast_leg = true;
                                        cast_legs += 1;
                                        first_dest.get_or_insert(*dest);
                                        last_dest = Some(*dest);
                                        pos = *dest;
                                        continue;
                                    } else {
                                        break;
                                    }
                                }
                                has_travel_leg = true;
                                let lane_check = if is_first_move
                                    && world.ws.indoors
                                    && leg_m >= shortest_leap_m
                                {
                                    Some(
                                        crate::exec::nav::check_leap_lane_near_structure(
                                            self.client,
                                            pos,
                                            *dest,
                                            leg_m,
                                        )
                                        .await,
                                    )
                                } else {
                                    None
                                };
                                let blocked_indoors = is_first_move
                                    && world.ws.indoors
                                    && !lane_check
                                        .as_ref()
                                        .is_some_and(crate::exec::nav::LeapLaneCheck::is_clear);
                                if *leap == Some(true) {
                                    if leg_m < shortest_leap_m {
                                        failed = Some((
                                            goal.id.clone(),
                                            format!(
                                                "leap_required: target is {leg_m:.0} m away (minimum Leap distance is {shortest_leap_m:.0} m)"
                                            ),
                                        ));
                                        break;
                                    }
                                    if !has_online_leap {
                                        failed = Some((
                                            goal.id.clone(),
                                            "leap_required: ship lacks an online Leap and online Leap Booster".to_owned(),
                                        ));
                                        break;
                                    }
                                    if blocked_indoors {
                                        let msg = lane_check
                                            .as_ref()
                                            .map(crate::exec::nav::LeapLaneCheck::refusal_message)
                                            .unwrap_or_else(|| {
                                                "leap_required: ship is inside an enclosing structure and cannot Leap".to_owned()
                                            });
                                        failed = Some((goal.id.clone(), msg));
                                        break;
                                    }
                                    if is_first_move && world.ws.cap_mj < ESCAPE_LEAP_MIN_CAP_MJ {
                                        failed = Some((
                                            goal.id.clone(),
                                            format!(
                                                "leap_required: capacitor {:.1} MJ is below Leap minimum ({ESCAPE_LEAP_MIN_CAP_MJ:.0} MJ)",
                                                world.ws.cap_mj
                                            ),
                                        ));
                                        break;
                                    }
                                }
                                let env_k = if !is_shaded_here && !has_cast_leg {
                                    Some(world.snap.external_k)
                                } else {
                                    self.atlas
                                        .predicted_sunlit_k(system, *dest)
                                        .or_else(|| {
                                            crate::exec::route::estimate_sunlit_external_k(
                                                &world.snap,
                                                *dest,
                                                &self.options,
                                            )
                                        })
                                };
                                // `runner.rs` delegates `FlightTo::Point` (unless `leap: true`) to
                                // `fly_to_point`, which flies a leg of less than `REACH_M` on sublight
                                // engines via `fly_route` when `detour_hook` is set, walls stand within the
                                // leg distance, and a Leap past them does not pay.
                                // For follow-up legs without a cast, subtracting `norm(pos - here)`
                                // from the reach guarantees by the triangle inequality that a wall
                                // measured from `here` is still within `leg_m` of `pos`.
                                let wall_reach_m = leg_m.max(1_000.0) - norm(sub(pos, here));
                                let may_have_walls = *leap != Some(true)
                                    && self.options.detour_hook.is_some()
                                    && !has_cast_leg
                                    && leg_m < gmind_spec::solids::REACH_M
                                    && wall_reach_m > 0.0;
                                let walled_m = if may_have_walls {
                                    if collision_objects.is_none() {
                                        collision_objects = Some(
                                            self.client
                                                .call("list_collision_objects", json!({}))
                                                .await
                                                .unwrap_or_default(),
                                        );
                                    }
                                    collision_objects.as_ref().map_or(0.0, |listed| {
                                        crate::exec::route::walled_m(listed, wall_reach_m)
                                    })
                                } else {
                                    0.0
                                };
                                let leg_options = RunOptions {
                                    flight_economy: economy.unwrap_or(self.options.flight_economy),
                                    ..self.options.clone()
                                };
                                let choice = crate::exec::nav::choose_way_now(
                                    &ship_params_for_check,
                                    &world.snap,
                                    ghost_world::leap::Stretch {
                                        walled_m,
                                        ..ghost_world::leap::Stretch::to_point(leg_m, gap_m)
                                    },
                                    *dest,
                                    &leg_options,
                                );
                                // (`fly_point` also leaps what would overheat the ship on its engines)
                                let hot_sun_leap = walled_m == 0.0
                                    && world.snap.overheat_at_k > 0.0
                                    && env_k.is_some_and(|k| k >= world.snap.overheat_at_k);
                                let must_leap = *leap == Some(true) || hot_sun_leap;
                                let use_leap = (!is_first_move || world.ws.cap_mj >= ESCAPE_LEAP_MIN_CAP_MJ)
                                    && !blocked_indoors
                                    && (choice.leaps || (must_leap && choice.can_leap()));
                                let mut modeled_as_cast = false;
                                if let Some(ext_k) = env_k {
                                    let engine_legs = ghost_world::thermal::point_flight_heat_legs(
                                        &ship_params_for_check,
                                        leg_m,
                                        gap_m,
                                        Some(ext_k),
                                        use_leap,
                                        ghost_world::thermal::LEAP_INTO_RESIDUAL_TAIL_M,
                                        Some(format!("travel leg {}", trip_legs.len() + 1)),
                                    );
                                    let can_auto_cast_hot = *cast != Some(false)
                                        && *leap != Some(true)
                                        && self.polls.has_casting_gear()
                                        && leg_m >= crate::exec::cast::AUTO_CAST_MIN_DIST_M
                                        && world.snap.overheat_at_k > 0.0;
                                    if can_auto_cast_hot {
                                        let th_ship = ghost_world::thermal::TripHeatShip {
                                            internal_k: world.snap.internal_k,
                                            overheat_at_k: world.snap.overheat_at_k.max(100.0),
                                            heat_grace: world.snap.heat_grace,
                                            heat_triggered: world.snap.heat_triggered,
                                            heat_immune: world.snap.heat_immune,
                                            salve_immune_s: 0.0,
                                            thermal: ghost_world::thermal::ThermalModel::default(),
                                            salves: world.ws.thermal_salves,
                                            salve_duration_s: 30.0,
                                            shell_points: world.snap.shell_points,
                                            shell_points_cap: world.snap.shell_points_cap.max(1.0),
                                            shield_drop_s: 0.0,
                                            cast_settle_s: 20.0,
                                            cast_charge_s: 18.6,
                                            has_cast_gear: true,
                                            cast_heat_margin_k: None,
                                        };
                                        if ghost_world::thermal::trip_heat(&th_ship, &engine_legs)
                                            .ok()
                                            .is_some_and(|th| th.refused.is_some())
                                        {
                                            let dest_is_known_shade = world
                                                .ws
                                                .atlas_shades
                                                .iter()
                                                .any(|&s| norm(sub(s, *dest)) <= 250.0)
                                                || self.atlas.system(system).is_some_and(|sys| {
                                                    sys.shades
                                                        .iter()
                                                        .any(|s| norm(sub(s.point, *dest)) <= 250.0)
                                                });
                                            let landing_k = if dest_is_known_shade {
                                                ghost_world::thermal::SHADOW_TEMP_K
                                            } else {
                                                self.atlas
                                                    .landing_external_k(system, *dest, 0.0)
                                                    .unwrap_or(ext_k)
                                            };
                                            if let Some(prev) = trip_legs.last_mut() {
                                                prev.starts_cast = true;
                                            }
                                            trip_legs.push(ghost_world::thermal::TripHeatLeg {
                                                external_k: Some(landing_k),
                                                seconds: 20.0,
                                                offset: ghost_world::thermal::HeatOffsetMode::Idle,
                                                starts_cast: false,
                                                is_landing: true,
                                                label: Some("cast landing".to_owned()),
                                            });
                                            has_cast_leg = true;
                                            cast_legs += 1;
                                            modeled_as_cast = true;
                                        }
                                    }
                                    if !modeled_as_cast {
                                        sunlit_k_for_sublight.get_or_insert(ext_k);
                                        trip_legs.extend(engine_legs);
                                    }
                                }
                                if !use_leap && !modeled_as_cast {
                                    total_sublight_m += leg_m;
                                    sublight_legs += 1;
                                }
                                first_dest.get_or_insert(*dest);
                                last_dest = Some(*dest);
                                pos = *dest;
                            }
                            Step::Cast { point: Some(dest), .. } => {
                                let dest_is_known_shade = world
                                    .ws
                                    .atlas_shades
                                    .iter()
                                    .any(|&s| norm(sub(s, *dest)) <= 250.0)
                                    || self.atlas.system(system).is_some_and(|sys| {
                                        sys.shades
                                            .iter()
                                            .any(|s| norm(sub(s.point, *dest)) <= 250.0)
                                    });
                                let landing_k = if dest_is_known_shade {
                                    Ok(ghost_world::thermal::SHADOW_TEMP_K)
                                } else {
                                    self.atlas.landing_external_k(system, *dest, 0.0)
                                };
                                if let Ok(landing_k) = landing_k {
                                    if let Some(prev) = trip_legs.last_mut() {
                                        prev.starts_cast = true;
                                    }
                                    trip_legs.push(ghost_world::thermal::TripHeatLeg {
                                        external_k: Some(landing_k),
                                        seconds: 20.0,
                                        offset: ghost_world::thermal::HeatOffsetMode::Idle,
                                        starts_cast: false,
                                        is_landing: true,
                                        label: Some("cast landing".to_owned()),
                                    });
                                    has_cast_leg = true;
                                    cast_legs += 1;
                                    last_dest = Some(*dest);
                                    pos = *dest;
                                } else {
                                    break;
                                }
                            }
                            Step::Cast { gate_to: Some(gate_to), .. } => {
                                if let Ok(landing_k) =
                                    self.atlas.gate_landing_external_k(system, gate_to, 0.0)
                                {
                                    if let Some(prev) = trip_legs.last_mut() {
                                        prev.starts_cast = true;
                                    }
                                    trip_legs.push(ghost_world::thermal::TripHeatLeg {
                                        external_k: Some(landing_k),
                                        seconds: 20.0,
                                        offset: ghost_world::thermal::HeatOffsetMode::Idle,
                                        starts_cast: false,
                                        is_landing: true,
                                        label: Some(format!("cast gate_to {gate_to}")),
                                    });
                                    has_cast_leg = true;
                                    cast_legs += 1;
                                } else {
                                    break;
                                }
                            }
                            _ => break,
                        }
                    }

                    // Shaded indoor Creche corridors stay allowed while shaded and rely on
                    // SunEdgeGuard if a leg exits shade. Outdoor travel legs (even shade-to-shade,
                    // since the ship crosses the sunlit space between them) and multi-leg sublight
                    // routes exiting shade (> 7.5 km total) are checked pre-flight.
                    let ends_at_known_shade = last_dest.is_some_and(|d| {
                        world
                            .ws
                            .atlas_shades
                            .iter()
                            .any(|&s| norm(sub(s, d)) <= 250.0)
                            || self.atlas.system(system).is_some_and(|sys| {
                                sys.shades.iter().any(|s| norm(sub(s.point, d)) <= 250.0)
                            })
                    });
                    let check_non_cast_legs = !is_shaded_here
                        || (!world.ws.indoors
                            && (has_travel_leg
                                || has_cast_leg
                                || (!ends_at_known_shade
                                    && sublight_legs >= 2
                                    && total_sublight_m > 7_500.0)));

                    let overheating_now = (world.snap.overheat_at_k > 0.0
                        && world.snap.external_k >= world.snap.overheat_at_k)
                        || world.snap.heat_triggered
                        || world.snap.heat_grace > 0.0;
                    let cool_floor_k = (world.snap.external_k + 25.0)
                        .max(50.0)
                        .min((world.snap.overheat_at_k - 100.0).max(50.0));
                    let can_cool_in_shade = world.snap.is_shaded(self.options.limits.sunlit_k)
                        && (world.snap.internal_k > cool_floor_k
                            || world.snap.heat_grace > 0.0
                            || world.snap.heat_triggered);
                    let can_recover_after_injuries = |dest_k: f64| -> bool {
                        if has_cast_leg {
                            crate::safety::cast_can_recover_after_injuries(
                                Some(&self.atlas),
                                system,
                                last_dest,
                                if ends_at_known_shade {
                                    ghost_world::thermal::SHADOW_TEMP_K
                                } else {
                                    dest_k
                                },
                                world.snap.overheat_at_k,
                                world.has_cast_gear,
                                world.snap.fuel,
                                self.polls.cached_cargo_fuel_kg().unwrap_or(0.0),
                                (cast_legs.max(1) as f64)
                                    * self.options.overlay.fuel.effective_per_cast_kg(),
                            )
                        } else {
                            let idle_off = ghost_world::safety_filter::SafetyCalibration::default()
                                .idle_heat_offset_k;
                            ends_at_known_shade
                                || (dest_k.is_finite()
                                    && dest_k + idle_off < world.snap.overheat_at_k)
                                || !world.ws.atlas_shades.is_empty()
                                || self
                                    .atlas
                                    .system(system)
                                    .is_some_and(|sys| !sys.safe_shades().is_empty())
                        }
                    };
                    if failed.is_none() && !trip_legs.is_empty() && (check_non_cast_legs || has_cast_leg) {
                        let legs_to_check: Vec<_> = if check_non_cast_legs {
                            trip_legs
                        } else {
                            trip_legs.into_iter().filter(|l| l.is_landing).collect()
                        };
                        if !legs_to_check.is_empty() {
                            let dest_cooler_or_shade = ends_at_known_shade
                                || legs_to_check
                                    .last()
                                    .and_then(|l| l.external_k)
                                    .is_some_and(|k| k < world.snap.external_k);
                            let th_ship = build_trip_heat_ship(world);
                            if let Ok(th) = ghost_world::thermal::trip_heat(&th_ship, &legs_to_check)
                                && let Some(reason) = th.refused
                            {
                                let crit_ceiling =
                                    ghost_world::safety_filter::SafetyCalibration::default()
                                        .critical_temp_ceiling_k;
                                let safe_escape_to_cooler = overheating_now
                                    && dest_cooler_or_shade
                                    && th.landings.iter().all(|l| l.can_start_cast)
                                    && th.peak_k < crit_ceiling;
                                // Leaps to a point are planned by `route_opt::plan_flight`
                                // with full shade-chain routing and mission injury limits; do not
                                // reject them here solely on straight-line `triggers_injury`.
                                let injury_only_refusal = th.landings.iter().all(|l| l.can_start_cast)
                                    && th.peak_k < crit_ceiling
                                    && reason.starts_with("trip causes shell heat injury");
                                let deferred_to_leap_planner = injury_only_refusal
                                    && has_travel_leg
                                    && total_sublight_m <= 0.0
                                    && !has_cast_leg;
                                let max_injuries = goal
                                    .max_shell_injuries
                                    .filter(|v| v.is_finite() && *v >= 0.0)
                                    .unwrap_or(f64::INFINITY);
                                let expected_injuries = th.predicted_shell_injuries as f64;
                                let survives = th.peak_k < crit_ceiling
                                    && world.snap.shell_points + expected_injuries
                                        < world.snap.shell_points_cap - 1.0;
                                let final_dest_k = legs_to_check
                                    .last()
                                    .and_then(|l| l.external_k)
                                    .unwrap_or(world.snap.external_k);
                                let can_recover = can_recover_after_injuries(final_dest_k);
                                let accepted_by_mission_budget = injury_only_refusal
                                    && can_recover
                                    && max_injuries > 0.0
                                    && expected_injuries <= max_injuries + 1e-4
                                    && survives;
                                let feasible_after_shade_cool = can_cool_in_shade && {
                                    let mut cooled = th_ship;
                                    cooled.internal_k = cool_floor_k;
                                    cooled.heat_grace = 0.0;
                                    cooled.heat_triggered = false;
                                    ghost_world::thermal::trip_heat(&cooled, &legs_to_check)
                                        .is_ok_and(|c| c.refused.is_none())
                                };
                                if !safe_escape_to_cooler
                                    && !feasible_after_shade_cool
                                    && !deferred_to_leap_planner
                                {
                                    self.options.log_decision(
                                        "flight_plan",
                                        json!({
                                            "goal_id": goal.id,
                                            "source": "trip_heat",
                                            "reachable": accepted_by_mission_budget,
                                            "peak_internal_k": th.peak_k.round(),
                                            "initial_shell_points": (world.snap.shell_points * 10.0).round() / 10.0,
                                            "expected_shell_injuries": expected_injuries,
                                            "max_shell_injuries": goal.max_shell_injuries,
                                            "survives": survives,
                                            "reason": if accepted_by_mission_budget {
                                                "accepted within shell injury budget".to_owned()
                                            } else {
                                                reason.clone()
                                            },
                                        }),
                                    );
                                    if !accepted_by_mission_budget {
                                        failed = Some((
                                            goal.id.clone(),
                                            format!("too_hot: planned trip refused by trip_heat: {reason}"),
                                        ));
                                    }
                                }
                            }
                        }
                    }

                    if failed.is_none()
                        && check_non_cast_legs
                        && !(overheating_now && ends_at_known_shade)
                        && total_sublight_m > 0.0
                        && let Some(dest) = first_dest
                        && let Some(sunlit_k_env) = sunlit_k_for_sublight.or_else(|| {
                            self.atlas
                                .predicted_sunlit_k(system, dest)
                                .or_else(|| {
                                    crate::exec::route::estimate_sunlit_external_k(
                                        &world.snap,
                                        dest,
                                        &self.options,
                                    )
                                })
                        })
                    {
                        let mut ship_tm = world.ws.thermal_model();
                        ship_tm.sunlit_external_k = sunlit_k_env;
                        if let Some(refusal) =
                            crate::exec::route::evaluate_sublight_heat_exposure_with_model(
                                total_sublight_m,
                                world.snap.internal_k,
                                &ship_tm,
                                world.snap.overheat_at_k,
                                world.snap.heat_grace,
                                world.snap.heat_triggered,
                                world.snap.heat_immune,
                                cruise_mps,
                                world.ws.thermal_salves,
                            )
                        {
                            let feasible_after_shade_cool = can_cool_in_shade
                                && crate::exec::route::evaluate_sublight_heat_exposure_with_model(
                                    total_sublight_m,
                                    cool_floor_k,
                                    &ship_tm,
                                    world.snap.overheat_at_k,
                                    0.0,
                                    false,
                                    world.snap.heat_immune,
                                    cruise_mps,
                                    world.ws.thermal_salves,
                                )
                                .is_none();
                            if !feasible_after_shade_cool {
                                let proj = ghost_world::thermal::predict_shell_heat_exposure(
                                    &ship_tm,
                                    world.snap.internal_k,
                                    world.snap.heat_grace,
                                    world.snap.heat_triggered,
                                    world.snap.overheat_at_k,
                                    refusal.travel_s,
                                    world.ws.thermal_salves,
                                    30.0,
                                    ends_at_known_shade,
                                );
                                let crit = ghost_world::safety_filter::SafetyCalibration::default()
                                    .critical_temp_ceiling_k;
                                let max_injuries = goal
                                    .max_shell_injuries
                                    .filter(|v| v.is_finite() && *v >= 0.0)
                                    .unwrap_or(f64::INFINITY);
                                let expected_injuries = proj.predicted_shell_injuries as f64;
                                let survives = proj.peak_internal_k < crit
                                    && world.snap.shell_points + expected_injuries
                                        < world.snap.shell_points_cap - 1.0;
                                let can_recover = can_recover_after_injuries(sunlit_k_env);
                                let within_budget = can_recover
                                    && max_injuries > 0.0
                                    && expected_injuries <= max_injuries + 1e-4
                                    && survives;
                                self.options.log_decision(
                                    "flight_plan",
                                    json!({
                                        "goal_id": goal.id,
                                        "source": "sublight_heat",
                                        "reachable": within_budget,
                                        "peak_internal_k": proj.peak_internal_k.round(),
                                        "peak_grace": (proj.peak_grace * 100.0).round() / 100.0,
                                        "initial_shell_points": (world.snap.shell_points * 10.0).round() / 10.0,
                                        "expected_shell_injuries": expected_injuries,
                                        "max_shell_injuries": goal.max_shell_injuries,
                                        "survives": survives,
                                        "reason": if within_budget {
                                            "accepted within shell injury budget".to_owned()
                                        } else {
                                            refusal.format_error("planned sunlit mission legs")
                                        },
                                    }),
                                );
                                if !within_budget {
                                    failed = Some((
                                        goal.id.clone(),
                                        refusal.format_error("planned sunlit mission legs"),
                                    ));
                                }
                            }
                        }
                    }
                }
            }
            if is_first
                && failed.is_none()
                && !self.cast_checked.contains(&(goal.id.clone(), cursor))
            {
                self.cast_checked.insert((goal.id.clone(), cursor));
                if let Err(err) = crate::plan::check_cast_equipment_for_goal(
                    self.client,
                    &goal.goal,
                    &world.snap,
                    &self.options.overlay.fuel,
                    Some(&self.atlas),
                    self.polls.cached_modules(),
                    self.polls.cached_cargo(),
                )
                .await
                {
                    failed = Some((goal.id.clone(), format!("{err:#}")));
                }
            }
            if is_first
                && failed.is_none()
                && (cursor == 0 || crate::exec::craft::goal_cursor_is_unstarted_craft(&goal.goal))
                && !self.craft_checked.contains(&(goal.id.clone(), cursor))
            {
                let entries = crate::exec::craft::collect_craft_checks_from_goal(&goal.goal);
                self.craft_checked.insert((goal.id.clone(), cursor));
                if !entries.is_empty() {
                    let industry = (!world.industry.is_empty()).then_some(&world.industry);
                    if let Err(err) = crate::exec::craft::check_mission_craft_inputs(
                        self.client,
                        &entries,
                        industry,
                        Some(&self.options),
                    )
                    .await
                    {
                        failed = Some((goal.id.clone(), format!("{err:#}")));
                    }
                }
            }
            is_first &= goal.rests_until(Some(system)).is_some();
        }
        if let Some((goal_id, why)) = failed {
            self.fail_goal(&goal_id, &why, world.now_ms, world);
        }
    }

    /// Asks every goal for its orders, takes those that are done off the list, and books what one cannot do.
    fn ask_goals(&mut self, tick: &mut Tick) {
        let system = tick.world.snap.solar_system_id;
        let script_claimed = self.state.has_live_script_claim();
        let first = want_ship(&self.state.goals, system).next().map(|goal| goal.id.clone());
        let (mut done, mut failed) = (Vec::new(), None);
        let mut is_first = true;
        for (idx, goal) in self.state.goals.iter_mut().enumerate() {
            if let Some(rem) = SessionLoadingWait::remaining(&self.ship.session_loading_waits, &goal.id, Instant::now()) {
                self.operations.block(&goal.id, Wait::SchedulerDelay, json!({"requires":"loaded_session","expected_duration_ms":rem.as_millis()}));
                tick.held.push(format!(
                    "{}: waiting {:.0}s for session wallet to load",
                    goal.id,
                    rem.as_secs_f64().ceil()
                ));
                is_first = false;
                continue;
            }
            if let Some((held_id, why)) = &tick.fuel_hold_goal
                && held_id == &goal.id
            {
                self.operations.block(&goal.id, Wait::MissingResources, json!({"requires":"fuel"}));
                tick.held.push(format!("{}: {why}", goal.id));
                is_first = false;
                continue;
            }
            if goal.repeats() && script_claimed {
                self.operations.block(&goal.id, Wait::SchedulerDelay, json!({"requires":"script_claim_free"}));
                tick.held.push(format!("{}: waiting while a script holds the ship", goal.id));
                is_first = false;
                continue;
            }
            // Do not advance or launch ship-using goals during an escape or while waiting to leave a broken-off target.
            // A ship held still behind its Displacement Shield still asks its goal so `shield down` logs why it waits,
            // and a heat escape above the cast limit with no shade/motion escape (`salves_only`) lets helpful steps run.
            if (self.escape.active && !tick.world.is_held_still() && !self.escape.salves_only
                || self.state.breaks_off_from.is_some())
                && goal.needs_ship()
            {
                tick.safety_held_goals.insert(goal.id.clone());
                is_first = false;
                continue;
            }
            // The first mission has the ship also while it waits in the middle of its way, for a print or for charge,
            // because another one would leave the ship in another place.
            tick.world.ship_is_busy = goal.needs_ship() && first.as_ref() != Some(&goal.id);
            // A mission that is to end behind the shield is not done while the shield is down.
            if ends_behind_shield(goal) && matches!(goal.clone().tick(&tick.world), GoalTick::Done) {
                match shield_holds(&self.polls, self.fit_changed) {
                    Some(true) => {}
                    Some(false) if !raises_again(goal) => raise_again(goal),
                    Some(false) => {
                        if is_first {
                            let why = self.shield_stopped.as_deref().unwrap_or("the game gave no reason");
                            let why = format!("the shield was raised again and did not stay up: {why}");
                            failed = Some((goal.id.clone(), why));
                        }
                        is_first = false;
                        continue;
                    }
                    None => {
                        self.operations.block(&goal.id, Wait::SchedulerDelay, json!({"requires":"shield_stays_up"}));
                        tick.held.push(format!("{}: waiting to see that the shield stays up", goal.id));
                        is_first = false;
                        continue;
                    }
                }
            }
            let previous = goal.steps_done();
            let told = match &mut self.outcome {
                Some(outcome) => {
                    let before = outcome.steps.len();
                    let told = outcome.tick(goal, &tick.world);
                    outcome.steps[before..].iter().for_each(|done| {
                        self.options.say(&format!("{}: {} is done.", done.mission, done.step));
                    });
                    told
                }
                None => goal.tick(&tick.world),
            };
            let resting = matches!(told, GoalTick::Propose(_)) && goal.takes_up(&self.state.next_rounds, system);
            self.operations.tick(goal, previous, &told, &tick.world);
            match told {
                GoalTick::Propose(_) if resting => {}
                GoalTick::Propose(mut orders) => tick.orders.append(&mut orders),
                GoalTick::Done => done.push(idx),
                GoalTick::Blocked(_) => {}
                // The daemon has the time until it is allowed.
                GoalTick::Held(why) if self.daemon.is_some() => {
                    tick.safety_held_goals.insert(goal.id.clone());
                    tick.held.push(format!("{}: {why}", goal.id));
                }
                GoalTick::Held(why) | GoalTick::Failed(why) if is_first => {
                    let refused = self.ship.machines_refused.clone().filter(|_| needs_only_a_machine(goal));
                    failed = Some((goal.id.clone(), refused.unwrap_or(why)));
                }
                // The missions before it may still fit what it lacks.
                GoalTick::Held(_) | GoalTick::Failed(_) => {}
            }
            is_first &= goal.rests_until(Some(system)).is_some();
        }
        if !done.is_empty() {
            for idx in done.into_iter().rev() {
                let told = retire(&mut self.state, idx, &mut self.status, &self.options);
                self.tell_hooks("stack_complete", &told);
            }
            self.save();
        }
        if let Some((goal_id, why)) = failed {
            self.fail_goal(&goal_id, &why, tick.world.now_ms, &tick.world);
            self.ship.machines_tick = 0;
        }
    }

    /// Fails any non-idempotent mission goal whose active step had its write-ahead `in_flight`
    /// flag set when the connection dropped, so callers receive an immediate disconnect failure
    /// instead of waiting indefinitely until the player relaunches. Safe-to-repeat steps remain
    /// queued and resume cleanly after post-rejoin recovery.
    fn fail_non_idempotent_in_flight_on_disconnect(&mut self) {
        let mut to_fail: Vec<(String, String)> = Vec::new();
        for goal in &self.state.goals {
            if let Some(step_name) = crate::arbiter::current_in_flight_step_name(&goal.goal) {
                to_fail.push((
                    goal.id.clone(),
                    format!(
                        "outcome_unknown: disconnected while non-idempotent step `{step_name}` was in flight"
                    ),
                ));
            }
        }
        for (goal_id, err) in to_fail {
            if let Some(pos) = self.state.goals.iter().position(|g| g.id == goal_id) {
                self.operations.fail(&goal_id, &err);
                let dropped = self.state.goals.remove(pos);
                if let Some(outcome) = &mut self.outcome {
                    outcome.give_up(&dropped, &err);
                }
                self.state.remember_failed(dropped, &err);
                self.options.log_decision(
                    "goal_failed",
                    json!({
                        "goal_id": goal_id,
                        "attempts": 1,
                        "error": err,
                        "disconnected": true,
                    }),
                );
            }
        }
    }

    /// Runs post-disconnect rejoin recovery and maintains the ship's persisted online module set:
    /// 1. On rejoin after a drop, restores any previously-online modules on the same hull that came
    ///    back offline via `set_module_online(online=true)` and logs `rejoin_modules_restored`.
    /// 2. Keeps `state.online_modules_by_ship` updated from live in-space `list_modules` polls.
    /// 3. On rejoin after a drop, stops any coasting ship and raises the Displacement Shield before
    ///    resuming lower-priority mission goals when safe (outside overheating sunlight).
    ///
    /// Returns `true` while holding off lower-priority mission goals to finish stopping or raising
    /// the shield on rejoin.
    async fn watch_rejoin_recovery(&mut self, tick: &mut Tick) -> bool {
        let snap = &tick.world.snap;
        if !snap.in_space || tick.world.ws.docked {
            return false;
        }
        if self.state.was_disconnected {
            self.state.was_disconnected = false;
            self.save();
        }

        // 1. Restore pre-drop online modules on rejoin, then record live online modules per hull.
        if let Some(ship_id) = self.polls.ship_item_id().filter(|&id| id != 0)
            && let Some(modules) = self.polls.cached_modules().cloned()
        {
            let mod_list = modules["modules"].as_array().cloned().unwrap_or_default();
            let mut online_now: Vec<u64> = Vec::new();
            let mut offline_now: HashSet<u64> = HashSet::new();
            for m in &mod_list {
                let Some(mid) = m["module_id"]
                    .as_u64()
                    .or_else(|| m["module_id"].as_str().and_then(|s| s.parse().ok()))
                else {
                    continue;
                };
                if m["online"] == true {
                    online_now.push(mid);
                } else {
                    offline_now.insert(mid);
                }
            }
            online_now.sort_unstable();
            online_now.dedup();

            if self.rejoin_modules_pending
                && !self.escape.active
                && !self.ship.flown_by_hand
                && tick.world.ws.ship_powered
            {
                self.rejoin_modules_pending = false;
                let saved = self
                    .state
                    .online_modules_by_ship
                    .get(&ship_id)
                    .cloned()
                    .unwrap_or_default();
                let to_restore: Vec<u64> = saved
                    .into_iter()
                    .filter(|id| offline_now.contains(id))
                    .collect();
                if !to_restore.is_empty() && !self.signals.is_cloaked() {
                    let mut restored: Vec<u64> = Vec::new();
                    let mut failed: Vec<Value> = Vec::new();
                    for mid in to_restore {
                        match self
                            .client
                            .call(
                                "set_module_online",
                                json!({"module_id": mid, "online": true}),
                            )
                            .await
                        {
                            Ok(_) => restored.push(mid),
                            Err(err) => {
                                failed.push(json!({"module_id": mid, "error": format!("{err:#}")}));
                            }
                        }
                    }
                    self.options.log_decision(
                        "rejoin_modules_restored",
                        json!({
                            "ship_item_id": ship_id,
                            "restored": restored,
                            "failed": failed,
                        }),
                    );
                    if !restored.is_empty()
                        && let Ok(fresh) = self.client.call("list_modules", json!({})).await
                    {
                        self.polls.store_modules(fresh, self.ticks);
                        if let Some(fresh_mods) =
                            self.polls.cached_modules().and_then(|v| v["modules"].as_array())
                        {
                            online_now = fresh_mods
                                .iter()
                                .filter(|m| m["online"] == true)
                                .filter_map(|m| {
                                    m["module_id"].as_u64().or_else(|| {
                                        m["module_id"].as_str().and_then(|s| s.parse().ok())
                                    })
                                })
                                .collect();
                            online_now.sort_unstable();
                            online_now.dedup();
                        }
                    }
                }
            }
            if !self.rejoin_modules_pending
                && !online_now.is_empty()
                && self.state.online_modules_by_ship.get(&ship_id) != Some(&online_now)
            {
                self.state.online_modules_by_ship.insert(ship_id, online_now);
                self.save();
            }
        }

        // 2. On rejoin after a drop, stop coasting and raise the Displacement Shield first.
        if !self.rejoin_shield_pending {
            return false;
        }
        if self.escape.active
            || self.ship.flown_by_hand
            || !tick.world.ws.ship_powered
            || self.signals.needs_answers()
            || self.signals.is_cloaked()
            || tick.world.ws.cast_plotted
            || self.cast_plotted
        {
            self.rejoin_shield_pending = false;
            return false;
        }
        let Some(abilities) = self.polls.cached_abilities().cloned() else {
            return true;
        };
        if !shield::has_shield(&abilities)
            || shield::is_up(&abilities)
            || snap.cannot_move()
            || snap.external_k >= snap.overheat_at_k
        {
            self.rejoin_shield_pending = false;
            return false;
        }
        if snap.speed >= CRAFT_PARKED_SPEED_MPS {
            let _ = self.client.call("stop", json!({})).await;
            return true;
        }
        let reason = "raise Displacement Shield after disconnect/rejoin".to_owned();
        if shield::can_raise(&abilities) && !self.is_order_out() {
            self.rejoin_shield_pending = false;
            self.set_raise_shield(reason.clone());
            let cmd = ShipCommand::ExecuteStep {
                step: Box::new(Step::Shield { up: true, beside_parked: None }),
                known_wrecks: Vec::new(),
                drill_reach_m: None,
                drill_standoff_m: None,
                has_following_drill: false,
                next_drill_pilot: None,
            };
            tick.orders.push(own_order(
                SHIELDING,
                ResourceSlot::ShipSystem,
                cmd,
                reason,
            ));
            return true;
        }
        if shield::is_cooling(&abilities) {
            self.set_raise_shield(reason);
            self.rejoin_shield_pending = false;
        }
        false
    }

    fn set_raise_shield(&mut self, why: String) {
        if self.state.raise_shield.as_deref() != Some(why.as_str()) {
            self.state.raise_shield = Some(why);
            self.save();
        }
    }

    fn clear_raise_shield(&mut self) {
        if self.state.raise_shield.take().is_some() {
            self.save();
        }
    }

    fn current_mode(&self, world: &ArbiterWorld) -> &'static str {
        let system = Some(world.snap.solar_system_id);
        if self.escape.active {
            "Escape"
        } else if self.state.goals.iter().any(|goal| goal.rests_until(system).is_none()) {
            "Mission"
        } else {
            "Rest"
        }
    }

    fn log_mode(&mut self, world: &ArbiterWorld) {
        let mode = self.current_mode(world);
        if mode != self.logged.mode {
            self.options.log_decision("mode", json!({"from": self.logged.mode, "to": mode}));
            self.logged.mode = mode;
        }
    }

    fn active_escape_label(&self, tick: &Tick) -> Option<&'static str> {
        for order in &tick.orders {
            if order.priority != 0 {
                continue;
            }
            match &order.command {
                ShipCommand::ExecuteStep { step, .. }
                    if matches!(**step, Step::Shield { up: false, .. }) =>
                {
                    return Some(if tick.world.has_cast_gear {
                        "lower_shield_then_cast"
                    } else {
                        "lower_shield"
                    });
                }
                ShipCommand::EscapeCast => return Some("escape_cast"),
                ShipCommand::FlyToPoint { into_shade: true, .. } => {
                    return Some(
                        if self.escape.last_escape_error.is_some()
                            && !self.escape.escape_fly_closing(&tick.world)
                        {
                            "escape_failed"
                        } else {
                            "escape_shade"
                        },
                    );
                }
                ShipCommand::FlyToPoint { into_shade: false, .. } => {
                    return Some(
                        if self.escape.last_escape_error.is_some()
                            && !self.escape.escape_fly_closing(&tick.world)
                        {
                            "escape_failed"
                        } else {
                            "escape_away"
                        },
                    );
                }
                ShipCommand::Undock => return Some("undock_escape"),
                ShipCommand::CancelDocking => return Some("cancel_docking"),
                ShipCommand::ExecuteStep { step, .. } if matches!(**step, Step::Undock { .. }) => {
                    return Some("undock_escape");
                }
                ShipCommand::ExecuteStep { step, .. } if matches!(**step, Step::Refuel { .. }) => {
                    return Some("refuel");
                }
                _ => {}
            }
        }
        if self.escape.salves_only {
            Some("salves_only")
        } else if self.escape.active {
            if self.escape.last_escape_fly.is_some() {
                if self.escape.escape_fly_closing(&tick.world) {
                    Some("escape")
                } else {
                    Some("escape_failed")
                }
            } else if self.escape.last_escape_error.is_some() {
                Some("escape_failed")
            } else if tick.world.nearest_shade_point().is_some() {
                Some("none_under_way_shade_known")
            } else {
                Some("none_known")
            }
        } else {
            None
        }
    }

    fn watch_loss_forecast(&mut self, tick: &Tick) {
        let world = &tick.world;
        let snap = &world.snap;
        let ws = &world.ws;
        if !snap.in_space || ws.docked {
            let cleared = self
                .options
                .loss_forecast
                .lock()
                .ok()
                .and_then(|mut lf| lf.update(None, Instant::now()));
            if let Some(payload) = cleared {
                self.options.log_decision("loss_forecast", payload);
            }
            return;
        }
        let shielded = snap.cannot_move() || self.polls.cached_abilities().is_some_and(shield::is_up);
        let shield_drop_s = if shielded { shield::DROPS_S } else { 0.0 };
        let escape = self.active_escape_label(tick);
        let cal = SafetyCalibration::default();
        let mut best: Option<LossForecastSnapshot> = None;
        let mut consider = |cand: LossForecastSnapshot| {
            if best.as_ref().is_none_or(|b| cand.left_s < b.left_s) {
                best = Some(cand);
            }
        };

        // 1. Heat forecast by formula (star_external_temp_k from position when temperature is
        //    absent/lagged, live external_k + Newton heating + 90 s grace + shell injury otherwise).
        //    Suppress alarms when an active planned flight reaches shade safely within budget.
        let live_plan = ws.planned_flight.as_ref().map(|p| p.live_remaining(ws, &cal));
        let safe_planned_flight = ws
            .planned_flight
            .as_ref()
            .zip(live_plan)
            .is_some_and(|(p, l)| p.goal_in_shade && l.within_grace_budget);
        let heat_threatening = !safe_planned_flight
            && (ws.external_k >= ghost_world::safety_filter::EXTREME_HEAT_EXTERNAL_K
                || (ws.overheat_at_k > 0.0 && ws.external_k + ws.idle_offset_k >= ws.overheat_at_k)
                || ws.heat_grace > 0.0
                || ws.heat_triggered
                || (ws.overheat_at_k > 0.0 && ws.internal_k >= ws.overheat_at_k)
                || (self.escape.active && self.escape.from_heat));
        let cast_settle_s = snap.since_landing_s.map_or(0.0, |since| (20.0 - since).max(0.0));
        if heat_threatening
            && let Some(hf) = ghost_world::thermal::forecast_heat_loss(
                ws.internal_k,
                ws.external_k,
                ws.overheat_at_k,
                ws.heat_grace,
                ws.heat_triggered,
                ws.salve_immune_s,
                ws.shell_points,
                ws.shell_points_cap,
                ws.tau_heat_s,
                ws.idle_offset_k,
                shield_drop_s,
                cast_settle_s,
                world.has_cast_gear,
                &cal,
            )
        {
            let heat_escape = if !hf.cast_possible
                && matches!(escape, Some("escape_cast" | "lower_shield_then_cast"))
            {
                None
            } else {
                escape
            };
            let target_pt = self
                .escape
                .last_escape_fly
                .map(|(p, _)| p)
                .or_else(|| world.place_to_rest(&self.options.limits));
            let pure_shade = !self.escape.from_a_player && world.snap.aggressors.is_empty();
            let ordered_sublight = tick.orders.iter().any(|o| {
                o.priority == 0
                    && matches!(
                        o.command,
                        ShipCommand::FlyToPoint { activate_leap: false, into_shade: true, .. }
                    )
            });
            let leap_barred = ordered_sublight
                || self.escape.leap_permanently_refused
                || world.now_ms < self.escape.leap_backoff_until_ms
                || (pure_shade && world.now_ms < self.escape.shade_leap_backoff_until_ms);
            let shade_s = gmind_spec::run_options::estimate_shade_time_s(
                ws,
                target_pt,
                shield_drop_s,
                pure_shade,
                self.escape.indoors,
                !leap_barred,
            );
            let escape_eta_s = if !world.has_cast_gear || heat_escape == Some("escape_shade") {
                shade_s
            } else {
                None
            };
            consider(LossForecastSnapshot {
                cause: "heat",
                left_s: LossForecastTracker::round1(hf.left_s),
                injury_s: Some(LossForecastTracker::round1(hf.injury_s)),
                shade_s,
                death_s: Some(LossForecastTracker::round1(hf.death_s)),
                basis: if self.position_forecast_active { "position" } else { "temperature" },
                escape: heat_escape,
                escape_error: (heat_escape == Some("escape_failed"))
                    .then(|| self.escape.last_escape_error.clone())
                    .flatten(),
                escape_eta_s,
                planned_arrival_s: ws
                    .planned_flight
                    .as_ref()
                    .filter(|p| p.goal_in_shade)
                    .and(live_plan)
                    .map(|l| LossForecastTracker::round1(l.remaining_s)),
                predicted_peak_k: live_plan.map(|l| LossForecastTracker::round1(l.peak_internal_k)),
            });
        }

        // 2. Shell hazard (Strain or Corruption) by grace + injury interval formula.
        if ws.strain_triggered || ws.strain_grace > 0.0 || ws.corruption_triggered || ws.corruption_grace > 0.0 {
            let (grace, triggered) = if ws.strain_triggered || ws.strain_grace > 0.0 {
                (ws.strain_grace, ws.strain_triggered)
            } else {
                (ws.corruption_grace, ws.corruption_triggered)
            };
            let t_grace = if triggered {
                0.0
            } else {
                (1.0 - grace.clamp(0.0, 1.0)) * ghost_world::thermal::STRAIN_GRACE_FILL_S
            };
            let pts_left = (ws.shell_points_cap.max(1.0) - ws.shell_points.max(0.0)).max(0.0);
            let death_s = t_grace + pts_left * ghost_world::thermal::STRAIN_INJURY_INTERVAL_S;
            let left_s = (t_grace - shield_drop_s).max(0.0).min(death_s);
            consider(LossForecastSnapshot {
                cause: "shell",
                left_s: LossForecastTracker::round1(left_s),
                injury_s: Some(LossForecastTracker::round1(t_grace)),
                shade_s: None,
                death_s: Some(LossForecastTracker::round1(death_s)),
                basis: "rate",
                escape,
                escape_error: (escape == Some("escape_failed"))
                    .then(|| self.escape.last_escape_error.clone())
                    .flatten(),
                escape_eta_s: None,
                planned_arrival_s: None,
                predicted_peak_k: None,
            });
        }

        // 3. Hull loss by observed DPS rate.
        if ws.threats.observed_dps > 0.0 && ws.hull_hp > 0.0 {
            let hull_left = (ws.hull_hp - snap.hull_damage).max(0.0);
            let death_s = hull_left / ws.threats.observed_dps;
            let lead_s = shield_drop_s + if world.has_cast_gear { 12.0 } else { 3.0 };
            consider(LossForecastSnapshot {
                cause: "hull",
                left_s: LossForecastTracker::round1((death_s - lead_s).max(0.0)),
                injury_s: None,
                shade_s: None,
                death_s: Some(LossForecastTracker::round1(death_s)),
                basis: "rate",
                escape,
                escape_error: (escape == Some("escape_failed"))
                    .then(|| self.escape.last_escape_error.clone())
                    .flatten(),
                escape_eta_s: None,
                planned_arrival_s: None,
                predicted_peak_k: None,
            });
        }

        // 4. Fuel exhaustion away from a configured home on a cast-capable ship (only when no
        //    lethal finite-death_s threat such as heat, shell, or hull is already active).
        let away_from_home = self.options.overlay.fuel.home_system_id.is_some_and(|hid| {
            hid != snap.solar_system_id
                || self.options.overlay.fuel.home_point.is_some_and(|hp| {
                    snap.position
                        .is_some_and(|p| norm(sub(p, hp)) > crate::HOME_ARRIVAL_RADIUS_M)
                })
        });
        if best.is_none()
            && world.has_cast_gear
            && away_from_home
            && let Some(bay_kg) = snap.fuel
            && let Some(cargo_fuel_kg) = self.polls.cached_cargo_fuel_kg()
            && bay_kg + cargo_fuel_kg < ghost_world::cast::MIN_CAST_FUEL_KG
        {
            best = Some(LossForecastSnapshot {
                cause: "fuel",
                left_s: 0.0,
                injury_s: None,
                shade_s: None,
                death_s: None,
                basis: "position",
                escape,
                escape_error: (escape == Some("escape_failed"))
                    .then(|| self.escape.last_escape_error.clone())
                    .flatten(),
                escape_eta_s: None,
                planned_arrival_s: None,
                predicted_peak_k: None,
            });
        }

        let keep_heat_forecast = best.is_none()
            && !safe_planned_flight
            && (self.escape.is_leaping
                || self.ship.leap.is_some()
                || gmind_spec::run_options::will_leave_shade(
                    ws.leaping,
                    ws.speed_mps,
                    ws.ship_params.cruise_speed_mps,
                    ws.ship_params.tau_s(),
                ));
        let emitted = self
            .options
            .loss_forecast
            .lock()
            .ok()
            .and_then(|mut lf| {
                if keep_heat_forecast && lf.has_active_heat() {
                    None
                } else {
                    lf.update(best, Instant::now())
                }
            });
        if let Some(payload) = emitted {
            self.options.log_decision("loss_forecast", payload);
        }
    }

    // ---- The orders ----

    /// Carries out the order that wins each slot, one after the other.
    async fn act(&mut self, mut tick: Tick) -> Result<()> {
        // Orders need the lease, and the lease task to keep it. Without one the daemon starts a new session.
        let is_lost = self.heartbeat.is_lost() || (self.daemon.is_none() && !self.client.holds_lease());
        anyhow::ensure!(!is_lost, "the writer lease is no longer held");
        let pre_orders: Vec<(String, ResourceSlot)> = tick
            .orders
            .iter()
            .map(|order| (order.goal_id.clone(), order.resource.clone()))
            .collect();
        let mut winners = arbitrate(std::mem::take(&mut tick.orders), &tick.blocked_slots);
        let mut safety_held = std::mem::take(&mut tick.safety_held_goals);
        for (id, slot) in pre_orders {
            if !winners.iter().any(|w| w.goal_id == id && w.resource == slot) {
                let owner = winners
                    .iter()
                    .find(|w| w.resource == slot || slot.moves_ship() && w.resource.moves_ship());
                let safety =
                    tick.blocked_slots.contains(&slot) || owner.is_some_and(|w| w.priority == 0);
                if safety {
                    safety_held.insert(id.clone());
                }
                if self.options.log.is_some() {
                    self.operations.block(
                        &id,
                        if safety { Wait::SafetyIntervention } else { Wait::SchedulerDelay },
                        json!({"resource_slot": slot, "held_by": owner.map(|w| &w.goal_id)}),
                    );
                }
            }
        }
        let mut held = std::mem::take(&mut tick.held);
        let mut held_goal_ids: HashSet<String> = HashSet::new();
        let now = Instant::now();
        let mut stuck_notices = Vec::new();
        winners.retain(|win| {
            let held_detail = self.why_to_wait(win, &tick.world);
            if let Some((reason, blockers)) = &held_detail {
                held_goal_ids.insert(win.goal_id.clone());
                safety_held.insert(win.goal_id.clone());
                self.operations.block(&win.goal_id, Wait::SafetyIntervention, json!({"detail":reason}));
                held.push(format!("{}: {reason}", win.goal_id));
                if !blockers.is_empty() {
                    stuck_notices.extend(self.hold_stuck.observe(&win.goal_id, blockers, now));
                }
            }
            held_detail.is_none()
        });
        self.check_in.safety_held_goals = safety_held;
        self.hold_stuck.retain_goals(&held_goal_ids);
        for notice in stuck_notices {
            self.options.log_decision("hold_stuck", notice.to_json());
            self.options.say(&notice.message);
        }
        // The distances and temperatures in a reason differ from tick to tick.
        let what: String = held.join("; ").chars().filter(|c| !c.is_ascii_digit()).collect();
        self.client.log_change("held", &what, json!({"goals": held}));
        // Drop any planned sublight shade polyline as soon as EscapeMode switches off the shade
        // leg (e.g. to combat, EscapeCast, away leg, or rests_here) so stale waypoints are never
        // flown against a higher-priority escape action or kept under_way while resting.
        if !self.escape.active
            || self.escape.last_escape_fly.is_none()
            || self.escape.rests_here
        {
            self.escape_route = None;
        }
        if !self.escape.active && self.options.has_pending_beam_stops() && self.client.holds_lease() {
            self.options.drain_pending_beam_stops(self.client).await;
        }
        // One mission alone keeps it to its end.
        let mut under_way = self.daemon.is_none()
            || !winners.is_empty()
            || (self.escape.active && self.escape_route.is_some());
        if under_way && !self.claim_lease(&tick.world).await {
            for win in &winners {
                self.operations.block(&win.goal_id, Wait::WriterLease, json!({"requires":"writer_lease"}));
            }
            winners.clear();
        } else if !under_way
            && self.lease_draining_since.is_some()
            && self
                .lease_draining_last_probe
                .is_none_or(|t| t.elapsed() >= Duration::from_secs(15))
        {
            self.lease_draining_last_probe = Some(Instant::now());
            let _ = self.claim_lease(&tick.world).await;
        }
        self.flown |= winners.iter().any(|win| matches!(win.resource, ResourceSlot::HullMotion | ResourceSlot::CastSlot));

        // What cannot be done beside a step goes before the next one: a refuelling, what is to be fitted, and what the game
        // refused there, because only here does a refusal count, so that an order it never takes ends its goal. But a step
        // that has waited for the answer to one goes before another.
        let step_waits = std::mem::take(&mut self.step_waits);
        let escape_cast_first = self.escape.active
            && tick.world.snap.internal_k < ghost_world::thermal::CAST_SAFE_START_K
            && tick.world.snap.heat_grace < 0.7
            && winners.iter().any(|w| matches!(w.command, ShipCommand::EscapeCast));
        winners.sort_by_key(|win| {
            let is_chista = matches!(win.command, ShipCommand::SwitchChistaOffline { .. });
            let is_to_fit = matches!(win.command, ShipCommand::CollectCraft { fit: true, .. });
            let not_beside = refuels(win) || is_to_fit || self.refused_beside.contains(&win.goal_id);
            let defer_salve = escape_cast_first
                && matches!(&win.command, ShipCommand::UseConsumable { type_name } if type_name == "Thermal Salve");
            (is_chista, defer_salve, step_waits && takes_long(win), win.priority > 1 && !not_beside)
        });
        if let Some(log) = &self.options.log {
            let mining = self.polls.cached_beam_state.as_ref().is_some_and(|b| b["firing"] == true);
            let repair = self.polls.cached_abilities().and_then(running_repair_unit).is_some();
            self.operations.sample(
                log,
                self.logged.mode,
                &tick.world,
                self.logged.park || self.state.owner_held,
                mining,
                repair,
                self.options.limits.sunlit_k,
            );
        }
        if self.escape.active && self.escape_route.is_some() && !tick.world.ws.leaping && self.client.holds_lease() {
            self.advance_escape_route(&tick.world).await;
        }
        let mut skip_chista_this_tick = false;
        for win in winners {
            if let ShipCommand::SwitchChistaOffline { ship_item_id, .. } = &win.command
                && (skip_chista_this_tick
                    || self.escape.active
                    || self.signals.needs_answers()
                    || self.signals.is_cloaked()
                    || self.ship.leap.is_some()
                    || self.last_live_ship_item_id != Some(*ship_item_id))
            {
                continue;
            }
            let is_escape_cast = matches!(win.command, ShipCommand::EscapeCast);
            let changes_system_or_hull = matches!(
                &win.command,
                ShipCommand::ExecuteStep { step, .. }
                    if matches!(
                        step.as_ref(),
                        Step::Cast { .. }
                            | Step::LaidCast { .. }
                            | Step::DuoCast { .. }
                            | Step::StaticCast { .. }
                            | Step::Flight(FlightTo::Home { .. })
                            | Step::Jump { .. }
                            | Step::BoardShip { .. }
                            | Step::Respawn { .. }
                            | Step::Undock { .. }
                    )
            ) || matches!(win.command, ShipCommand::Undock);
            let ok = self.execute(win, &mut tick).await;
            self.note_computation("act");
            if !ok || changes_system_or_hull {
                skip_chista_this_tick = true;
            }
            if is_escape_cast && ok {
                break;
            }
        }

        // While nothing is under way, other programs may act on the ship.
        let world = &tick.world;
        under_way |= self.escape.active && !self.is_stuck(world);
        under_way |= self.ship.leap.is_some() || self.is_order_out();
        under_way |= want_ship(&self.state.goals, world.snap.solar_system_id).next().is_some();
        if !under_way && self.client.holds_lease() {
            self.flown = self.flown && (world.ws.leaping || flight_end(self.client).await.is_none());
            if !self.flown {
                let _ = self.client.release().await;
            }
        }
        self.write_status();
        Ok(())
    }

    /// Why an order has to wait until others have gone. They could harm the ship if its shield came down, or it would not
    /// get away from the players among them in time if it could give its next order only after the answer to this one.
    fn why_to_wait(&self, win: &CommandProposal, world: &ArbiterWorld) -> Option<(String, Vec<HoldBlocker>)> {
        if self.policy_override_escape
            || self
                .state
                .goals
                .iter()
                .any(|g| g.id == win.goal_id && g.override_escape)
        {
            return None;
        }
        let mut limits = self.options.limits.clone();
        if self.state.breaks_off_from.is_none() && self.is_asked(park_requested).is_none() {
            let goal_limit = self
                .state
                .goals
                .iter()
                .find(|g| g.id == win.goal_id)
                .and_then(|g| g.max_death_chance);
            if let Some(limit) = goal_limit
                .or_else(|| (win.priority == 0).then(|| self.active_max_death_chance_override(world.snap.solar_system_id)).flatten())
            {
                limits.accept_death_chance(limit);
            }
        }
        if let ShipCommand::ExecuteStep { step, .. } = &win.command
            && let Step::Shield { up: false, beside_parked } = **step
        {
            // Only weigh the 11.1 s lowering exposure when the Displacement Shield is actually up.
            // If it is already down and the hull can move, `execute_shield` completes at once
            // without exposing the ship to a drop cycle; holding it would pin an unshielded ship
            // beside the threat for nothing.
            let shield_known_down = self
                .polls
                .cached_abilities()
                .or_else(|| self.polls.cached_modules())
                .is_some_and(|m| !shield::is_up(m))
                && !world.snap.cannot_move();
            if shield_known_down {
                return None;
            }
            limits.beside_parked = beside_parked == Some(true)
                || active_step_beside_parked(&self.state.goals, world.snap.solar_system_id);
            if self.policy_suppress_stranger_escape {
                let mut calm = world.snap.clone();
                calm.aggressors.retain(|a| a.npc);
                calm.all_players.clear();
                calm.nearby_players.clear();
                calm.stronger.clear();
                return shield::shield_hold_detail(&calm, &limits);
            }
            return shield::shield_hold_detail(&world.snap, &limits);
        }
        if !takes_long(win) || world.is_held_still() || self.policy_suppress_stranger_escape {
            return None;
        }
        let active_players = crate::safety::players_for_limits(&world.snap.all_players, &limits);
        danger_meanwhile_detail(
            &active_players,
            &world.snap,
            &limits,
            usual_s(win, self.polls.stacks()),
        )
    }

    /// Cancels all active orders for a lost ship, records terminal `ship_lost` outcomes for any
    /// script orders so `fly()` returns immediately, releases the dead ship's script claim, and
    /// clears in-flight/escape state so a respawned hull never carries on the lost ship's order.
    fn handle_ship_lost(&mut self, cause: &str) {
        let had_work = !self.state.goals.is_empty()
            || self.state.script_claim.is_some()
            || self.is_order_out()
            || self.escape.active
            || self.escape_route.is_some();
        if !had_work {
            self.last_live_ship_item_id = None;
            return;
        }
        self.under_way.replace(None);
        let mut cancelled_orders = Vec::new();
        let mut cancelled_goals = Vec::new();
        let reason_text = format!("ship_lost: {cause}");
        for goal in self.state.goals.drain(..) {
            cancelled_goals.push(goal.id.clone());
            if let Some(order_id) = goal.order_id.clone() {
                cancelled_orders.push(order_id.clone());
                crate::script_ipc::record_outcome_tracked(
                    &mut self.state.order_outcomes,
                    &mut self.state.pruned_order_ids,
                    crate::script_ipc::OrderOutcome::failed(
                        order_id,
                        &reason_text,
                        goal.steps_done() as i64,
                    ),
                );
            }
        }
        self.failures.clear();
        self.state.breaks_off_from = None;
        let released_script = self.state.script_claim.take().map(|c| c.script_id);
        self.escape.active = false;
        self.options.flush_flight_shell(
            self.last_shell_status.0,
            self.last_shell_status.1,
            self.last_shell_status.2,
            true,
        );
        self.escape.forget_orders();
        self.escape_route = None;
        self.ordered_flight = None;
        self.last_live_ship_item_id = None;
        self.save();
        self.options.log_decision(
            "script_ship_lost",
            json!({
                "cause": cause,
                "script_id": released_script,
                "cancelled_orders": cancelled_orders,
                "cancelled_goals": cancelled_goals,
            }),
        );
    }

    /// Releases any daemon-held writer lease before sleeping in `auto_respawn_wait` so external
    /// callers or pilots can run `respawn_at` / `enter_game` without hitting `control_busy`.
    async fn enter_auto_respawn_wait(&mut self) {
        let phase = self.auto_respawn.current_phase().map(str::to_owned);
        let ship_lost = self.auto_respawn.is_ship_lost();
        if ship_lost && !self.signals.is_ascend_suppressed() && !self.signals.has_pending_loss() {
            self.handle_ship_lost(&format!(
                "respawn phase {}",
                phase.as_deref().unwrap_or("unknown")
            ));
        }
        let prev_sys = self
            .last_see_ship
            .as_ref()
            .and_then(|v| v["solar_system_id"].as_u64())
            .or(self.ship.system)
            .unwrap_or(0);
        self.last_see_ship = Some(json!({
            "solar_system_id": prev_sys,
            "position": Value::Null,
            "speed": 0.0,
            "max_speed_mps": 0.0,
            "has_online_leap": false,
            "leap_max_speed_mps": 0.0,
            "in_space": false,
            "docked": false,
            "ship_lost": ship_lost,
            "respawn_phase": phase,
            "owner_held": self.state.owner_held,
            "owner_held_reason": self.state.owner_held_reason,
            "mode": "Respawn",
            "escaping": false,
        }));
        if self.client.holds_lease() {
            let _ = self.client.release().await;
        }
        self.flown = false;
        self.status.ticks = self.ticks;
        self.status.updated_ms = now_ms();
        self.status.safe_to_restart = Some(!self.is_order_out() && !self.auto_update_swapping_now());
        self.sync_auto_update_status();
        self.status.last_event = Some("auto_respawn_wait".into());
        self.write_status();
        if let Some(log) = &self.options.log {
            self.operations.report_no_ship(log, now_ms());
        }
        if let Some(state_payload) = self.auto_respawn.session_state_payload()
            && let Some(payload) = self.session_state.update(state_payload, Instant::now())
        {
            self.options.log_decision("session_state", payload);
        }
        if let Some(ipc) = self.script_ipc.clone() {
            if let Some(phase_str) = self
                .auto_respawn
                .current_phase()
                .filter(|_| self.auto_respawn.is_ship_lost())
            {
                crate::machines::service_dead_ship_script_ipc(
                    &ipc,
                    &mut self.state,
                    &mut self.failures,
                    self.last_see_ship.as_ref(),
                    phase_str,
                );
            } else {
                crate::machines::service_beside_script_ipc(
                    &ipc,
                    &mut self.state,
                    &mut self.failures,
                    self.last_see_ship.as_ref(),
                    None,
                    Some(&self.options),
                    Some(&mut self.check_in),
                );
            }
        }
        self.signals.wait_or_timeout(self.tick_interval).await;
    }

    /// Clears an `owner_held` lock that came solely from `lease_taken` once the daemon holds the
    /// lease or `control_status` shows no external writer holds it. Holds set by manual flight
    /// (`flown_by_hand`) or an owner stack stay active until `gmind daemon hand-back`.
    fn clear_lease_taken_owner_hold(&mut self, reason: &str) {
        if self.state.owner_held
            && self
                .state
                .owner_held_reason
                .as_deref()
                .is_some_and(|r| r.starts_with("lease_taken"))
            && self.state.clear_owner_held()
        {
            self.save();
            self.options.log_decision(
                "owner_hand_back",
                json!({"reason": reason, "was_held": true, "automatic": true}),
            );
        }
    }

    async fn maybe_clear_lease_taken_hold(&mut self) {
        if !self.state.owner_held
            || !self
                .state
                .owner_held_reason
                .as_deref()
                .is_some_and(|r| r.starts_with("lease_taken"))
        {
            return;
        }
        if self.client.holds_lease() {
            self.clear_lease_taken_owner_hold("lease_reclaimed");
            return;
        }
        if let Ok(status) = self.client.call("control_status", json!({})).await {
            let writer = &status["writer"];
            let free_or_ours = writer.is_null()
                || writer["controller_id"]
                    .as_str()
                    .is_some_and(|id| id == DAEMON_CONTROLLER_ID);
            if free_or_ours {
                self.clear_lease_taken_owner_hold("lease_reclaimed");
            }
        }
    }

    /// Claims the lease unless it is held. While another program has it, that one acts on the ship, and the next look
    /// decides anew.
    async fn claim_lease(&mut self, world: &ArbiterWorld) -> bool {
        if self.client.holds_lease() {
            self.lease_draining_since = None;
            self.lease_draining_last_alert = None;
            self.lease_draining_last_probe = None;
            self.clear_lease_taken_owner_hold("lease_reclaimed");
            return true;
        }
        let refused = self.client.try_claim(DAEMON_CONTROLLER_ID, DAEMON_LEASE_TTL_S).await.err();
        let why = refused.map(|error| format!("{error:#}")).unwrap_or_default();
        self.client.log_change("lease", &why, json!({"claimed": why.is_empty(), "error": why}));
        if why.is_empty() {
            self.lease_draining_since = None;
            self.lease_draining_last_alert = None;
            self.lease_draining_last_probe = None;
            self.clear_lease_taken_owner_hold("lease_reclaimed");
            return true;
        }
        if why.contains("control_draining") {
            let now = Instant::now();
            let since = *self.lease_draining_since.get_or_insert(now);
            if should_emit_client_stuck(since, self.lease_draining_last_alert, now) {
                self.lease_draining_last_alert = Some(now);
                let elapsed_s = now.saturating_duration_since(since).as_secs();
                let prompts: Vec<String> = self
                    .client
                    .call("list_prompts", json!({}))
                    .await
                    .ok()
                    .and_then(|v| v["prompts"].as_array().cloned())
                    .unwrap_or_default()
                    .into_iter()
                    .filter_map(|p| {
                        p["title"]
                            .as_str()
                            .or_else(|| p["name"].as_str())
                            .or_else(|| p["message"].as_str())
                            .map(str::to_owned)
                    })
                    .collect();
                let signals_under_threat = self.signals.locked_by.load(std::sync::atomic::Ordering::Acquire)
                    || self.signals.attacked_by.load(std::sync::atomic::Ordering::Acquire)
                    || self.signals.incoming_combat_hit.load(std::sync::atomic::Ordering::Acquire);
                let safe_to_restart = client_stuck_safe_to_restart(
                    self.escape.active,
                    &world.snap,
                    self.cast_plotted || world.ws.cast_plotted || world.ws.leaping,
                    signals_under_threat,
                );
                self.options.log_decision(
                    "client_stuck",
                    json!({
                        "reason": "control_draining persisted > 60s: the game client is stuck on an unfinished mutation; a person or ghub watchdog has to close the open window or restart the game client",
                        "elapsed_s": elapsed_s,
                        "error": why,
                        "prompts": prompts,
                        "safe_to_restart": safe_to_restart,
                        "client_pid": self.options.client_pid,
                    }),
                );
            }
        } else {
            self.lease_draining_since = None;
            self.lease_draining_last_alert = None;
            self.lease_draining_last_probe = None;
            let own_predecessor =
                why.contains(&format!("\"{DAEMON_CONTROLLER_ID}\"")) || why.contains("held by null");
            let low = why.to_ascii_lowercase();
            if !own_predecessor
                && (low.contains("lease") || low.contains("controller") || low.contains("claimed") || low.contains("held"))
                && self.state.set_owner_held(&format!("lease_taken: {why}"))
            {
                self.cancel_removed_under_way();
                self.save();
                self.options.log_decision(
                    "owner_takeover",
                    json!({"reason": "lease_taken", "error": why}),
                );
            }
        }
        self.status.last_event = Some(format!("waiting to act: {why}"));
        self.escape.forget_orders();
        false
    }

    /// Gives one order. If the game takes long to answer it, it goes on beside the loop. Any other is seen through, and what
    /// comes of it is booked.
    async fn execute(&mut self, win: CommandProposal, tick: &mut Tick) -> bool {
        let step_label = command_step_name(&win.command);
        self.note_step(&win.goal_id, &step_label, "execute");
        let (takes_long, is_step) = (takes_long(&win), matches!(win.command, ShipCommand::ExecuteStep { .. }));
        // One such order at a time, and none beside a step from here: the loop books the answer, and a step keeps it from that.
        // The game's client would hold one to repair the hull back until then, and the loop with it.
        let is_repair = win.resource == ResourceSlot::RepairUnit;
        if self.is_order_out() && (takes_long || is_step || is_repair) {
            self.operations.block(&win.goal_id, Wait::CommandResponse, json!({"until":"outstanding_order_answered"}));
            self.step_waits |= is_step && !takes_long;
            return false;
        }
        // The game's client holds an order to fly back until such an order is answered, and a Leap has to be let go of on time.
        if takes_long && (self.ship.leap.is_some() || tick.is_out_of_date) {
            self.operations.block(&win.goal_id, Wait::SchedulerDelay, json!({"until":"fresh_observation"}));
            return false;
        }
        if self.has_to_wait(&win, &tick.world).await {
            self.operations.block(&win.goal_id, Wait::NavigationProgress, json!({"until":"flight_end"}));
            return false;
        }
        if self.try_execute_shade_escape_route(&win, &tick.world).await {
            return true;
        }
        let moves_ship = !takes_long && (is_step || matches!(win.resource, ResourceSlot::HullMotion | ResourceSlot::CastSlot));
        if moves_ship {
            self.ship.rested_in_shade &= matches!(win.command, ShipCommand::Stop);
            self.ordered_flight = None;
            if let ShipCommand::ExecuteStep { step, .. } = &win.command
                && let Step::Call { command, arguments, .. } = step.as_ref()
                && command == "fly_to"
                && let (Some(x), Some(y), Some(z)) = (
                    arguments["x"].as_f64(),
                    arguments["y"].as_f64(),
                    arguments["z"].as_f64(),
                )
                && x.is_finite()
                && y.is_finite()
                && z.is_finite()
            {
                self.script_fly_target = Some([x, y, z]);
            } else if matches!(win.command, ShipCommand::Stop) {
                self.script_fly_target = None;
            }
            if let Some(mut leap) = self.ship.leap.take() {
                leap.leg.release(self.client).await;
            }
        }
        log_order(&self.state.goals, &win, &self.options);
        self.log_first_order(&win);
        let system_id = tick.world.snap.solar_system_id;
        let is_way_home = self.state.goals.iter().any(|g| g.id == win.goal_id && self.is_way_home(g, system_id));
        if self.options.overlay.fuel.home_system_id == Some(system_id)
            && let Some(goal) = self.state.goals.iter_mut().find(|goal| goal.id == win.goal_id)
        {
            goal.was_home = true;
        }
        mark_goal_in_flight(&mut self.state.goals, &win);
        // A daemon that is killed before the answer goes on from here.
        self.save();

        let mut options = self.options.clone();
        options.atlas = Some(self.atlas.clone());
        options.wreck_clock = self.state.wreck_clock.clone();
        self.tell_of_the_ship(&mut options.limits, system_id);
        // The stack file does not list the daemon's own orders, its way home, or script orders.
        // Script orders still carry `active_goal_id` so `MachineWork::beside` runs alongside them,
        // while `is_script_order = true` keeps `stop_asked` from treating them as removed from `stack.toml`.
        options.exempt_from_bingo |= win.goal_id == "bingo-home";
        options.is_way_home = is_way_home;
        let goal = self.state.goals.iter().find(|goal| goal.id == win.goal_id);
        options.last_can_ball_id = Arc::new(std::sync::Mutex::new(
            goal.and_then(|g| g.last_can_ball_id.clone()),
        ));
        options.merged_section_ids = goal.map(|g| g.merged_section_ids.clone()).unwrap_or_default();
        options.delivered_section_id = Arc::new(std::sync::Mutex::new(
            goal.and_then(|g| g.delivered_section_id),
        ));
        options.is_script_order = goal.is_some_and(|g| g.order_id.is_some());
        options.override_escape = goal.is_some_and(|g| g.override_escape);
        options.live_policy = goal.and_then(|g| self.build_live_policy_hook(g, &options, &tick.world));
        options.policy_defers_combat_signal =
            goal.is_some_and(|g| g.on_stranger.is_some() || g.on_escape.is_some());
        options.fuel_reserve_kg = goal.and_then(|g| g.fuel_reserve_kg);
        options.return_casts = goal.and_then(|g| g.return_casts);
        options.steps_left = goal.map(steps_left).unwrap_or_default();
        options.max_shell_injuries = goal.and_then(|g| g.max_shell_injuries);
        options.max_online_leaps = goal
            .and_then(|g| g.max_online_leaps)
            .or(self.options.max_online_leaps);
        if !options.exempt_from_bingo && !is_own(&win.goal_id) {
            options.active_goal_id = Some(win.goal_id.clone());
        }
        options.allowed_scopes = goal.map(|goal| goal.allowed_scopes.clone()).unwrap_or_default();
        options.reserved_cargo_fuel_kg = goal.map_or(0.0, |g| upcoming_can_put_fuel_kg(&g.goal));
        if let Some(zones) = goal.map(|goal| &goal.avoid_zones).filter(|z| !z.is_empty()) {
            Arc::make_mut(&mut options.overlay).avoid_zones.extend(zones.iter().cloned());
        }
        options.loot_kills_override = match goal {
            Some(goal) => goal.loot_kills,
            None => self.loot_kills_asked(tick.world.snap.solar_system_id),
        };
        if win.priority == 0 {
            options.when_attacked_override = self.active_when_attacked_override(tick.world.snap.solar_system_id);
            if (!self.escape.active || options.when_attacked() != WhenAttacked::Leave)
                && let Some(limit) = self.active_max_death_chance_override(tick.world.snap.solar_system_id)
            {
                options.limits.accept_death_chance(limit);
            }
        } else if self.state.breaks_off_from.is_none() && self.is_asked(park_requested).is_none() {
            options.when_attacked_override = goal.and_then(|goal| goal.when_attacked);
            if let Some(limit) = goal.and_then(|goal| goal.max_death_chance) {
                options.limits.accept_death_chance(limit);
            }
        }
        if win.goal_id == "P0:safety" {
            options.escape_to = self.escape.goes_to;
        }
        options.limits.flees_locks =
            self.escape.active || win.priority == 0 || goal.is_some_and(|goal| flees_locks(&goal.goal));
        options.limits.stands_raiders =
            !options.limits.flees_locks && goal.is_none_or(|goal| stands_raiders(&goal.goal));
        options.limits.spars_with = self.spars_with.clone();
        options.limits.breaks_off_from = self.state.breaks_off_from.clone();
        let parked_ok = active_step_parked_ok(&self.state.goals, tick.world.snap.solar_system_id);
        options.limits.parked_ok |= parked_ok.is_some();
        options.limits.parked_ok_limit = parked_ok;
        options.limits.beside_parked =
            active_step_beside_parked(&self.state.goals, tick.world.snap.solar_system_id);
        options.limits.allow_hot_salved_step = self.escape.active
            && self.escape.salves_only
            && matches!(
                &win.command,
                ShipCommand::ExecuteStep { step, .. }
                    if matches!(
                        step.as_ref(),
                        Step::Flight(FlightTo::Object { .. } | FlightTo::Point { .. } | FlightTo::Shade { .. })
                            | Step::CanPut { .. }
                            | Step::CanTake { .. }
                            | Step::MoveCargo { .. }
                            | Step::Use { .. }
                            | Step::Craft { .. }
                            | Step::FinishOrders { .. }
                            | Step::Call { .. }
                    )
            );
        let kept = progress_of(&mut self.state.goals, &win.goal_id).map(|kept| kept.clone()).unwrap_or_default();
        options.progress = Arc::new(Progress::from(kept));
        let action = options.log.as_ref().map(|log| self.operations.begin(&win, log));
        let order = Order::new(win, options, action);
        if takes_long && let Ok(client) = self.client.beside().await {
            self.under_way.replace(Some(UnderWay::new(order, &tick.world, tick.base_hull, client)));
            return true;
        }
        self.note_step(&order.win.goal_id, &step_label, "carry_out");
        let ended = self.carry_out(&order, tick).await;
        // By what the mission of this step says, which may be over now.
        self.take_kills(order.options.loot_kills());
        let ok = ended.is_ok();
        tick.is_out_of_date |= takes_long || is_step;
        self.note_step(&order.win.goal_id, &step_label, "book");
        self.book(&order, &tick.world, ended).await;
        ok
    }

    /// Books what has come of an order that was given when the loop saw `world`.
    async fn book(&mut self, order: &Order, world: &ArbiterWorld, ended: Result<Value>) {
        let Order { win, options, before, started_ms, action } = order;
        if let Some(action) = action { action.finish(&ended); }
        // These can have taken the ship anywhere; skip for read-only `list_*`/`get_*` raw calls
        // and narrow to hold-only for in-ship fitting steps (which already call `forget_modules()`
        // and never move the ship) so consecutive script calls keep unrelated poll caches intact.
        let is_read_only_call = matches!(
            &win.command,
            ShipCommand::ExecuteStep { step, .. }
                if matches!(
                    step.as_ref(),
                    Step::Call { command, .. }
                        if command.starts_with("list_") || command.starts_with("get_")
                )
        );
        let is_in_ship_fitting = matches!(
            &win.command,
            ShipCommand::ExecuteStep { step, .. }
                if matches!(
                    step.as_ref(),
                    Step::Install { .. }
                        | Step::InstallExterior { .. }
                        | Step::Uninstall { .. }
                        | Step::SetModuleOnline { .. }
                        | Step::MergeSection { .. }
                        | Step::DetachSection { .. }
                )
        );
        let switches_by_call = matches!(
            &win.command,
            ShipCommand::ExecuteStep { step, .. }
                if matches!(step.as_ref(), Step::Call { command, .. } if command == "set_module_online")
        );
        if is_in_ship_fitting || switches_by_call {
            self.fit_changed = Some(Instant::now());
        }
        if is_read_only_call {
            self.script_wake_budget.charge(ScriptWakeBudget::BASE_ORDER_COST);
        } else if is_in_ship_fitting {
            self.polls.forget_hold();
            self.script_wake_budget.charge(2.0);
            self.script_wake_budget.note_cache_reset(6.0);
        } else if matches!(win.command, ShipCommand::ExecuteStep { .. } | ShipCommand::EscapeCast) {
            self.polls.forget_surroundings();
            self.script_wake_budget.charge(2.0);
            self.script_wake_budget.note_cache_reset(4.0);
        }
        // If a cast-capable step ended with an error or its goal was removed/replaced while it
        // ran, verify via get_cast_status that no plotted or charging cast was left behind.
        let is_cast_cmd = matches!(win.command, ShipCommand::EscapeCast)
            || matches!(
                &win.command,
                ShipCommand::ExecuteStep { step, .. }
                    if matches!(
                        step.as_ref(),
                        Step::Cast { .. }
                            | Step::Flight(FlightTo::Home { .. })
                            | Step::Jump { .. }
                            | Step::LaidCast { .. }
                            | Step::DuoCast { .. }
                    )
            );
        if is_cast_cmd
            && (ended.is_err()
                || (!is_own(&win.goal_id)
                    && !self.state.goals.iter().any(|g| g.id == win.goal_id)))
        {
            self.check_orphan_cast = true;
            self.orphan_cast_from_cancel = true;
        }
        // The next look has to tell whether the unit runs now.
        if win.resource == ResourceSlot::RepairUnit
            || matches!(&win.command, ShipCommand::ExecuteStep { step, .. } if matches!(**step, Step::Shield { .. }))
        {
            self.polls.forget_abilities();
        }
        let so_far = options.progress.value();
        // A step that has come farther may fail as often as one that begins.
        if so_far != *before {
            self.failures.remove(&win.goal_id);
        }
        self.record_wrecks(&visits_by_then(&so_far), world.snap.solar_system_id);
        if let Some(left) = breaks_off_from(&so_far) {
            self.state.breaks_off_from = Some(left);
            self.left_missing = 0;
        }
        let partner = spars_with(&so_far).or(self.spars_with.take());
        self.spars_with = partner.filter(|_| self.state.breaks_off_from.is_none());
        if let Some(kept) = progress_of(&mut self.state.goals, &win.goal_id) {
            *kept = so_far;
        }
        match ended {
            Ok(found) => self.book_success(win, &found, *started_ms, world).await,
            Err(error) => {
                let detail = error
                    .chain()
                    .find_map(|cause| cause.downcast_ref::<ghost_world::cast::CastQuoteRefused>())
                    .and_then(|refused| refused.detail.clone());
                self.book_failure(win, &format!("{error:#}"), detail, *started_ms, world);
            }
        }
        self.save();
    }

    /// Whether an order to fly does not go out. An escape repeats it at every tick until the ship is there, and each one
    /// that goes out starts the flight anew. So it waits while the flight is under way, and when the next look has to
    /// find another place.
    async fn has_to_wait(&mut self, win: &CommandProposal, world: &ArbiterWorld) -> bool {
        let ShipCommand::FlyToPoint {
            point,
            distance,
            go_around,
            activate_leap,
            into_shade,
        } = win.command
        else {
            return false;
        };
        // Never let a stale sublight escape_route or ordered_flight block an emergency Leap
        // upgrade when the ship is not currently Leaping.
        if activate_leap && !world.ws.leaping && self.ship.leap.is_none() {
            return false;
        }
        // An escape that Leaps on does so while the last Leap still coasts.
        let goes_on = |leap: &LeapUnderWay| leap.coasts && self.escape.leaps_on;
        if self.ship.leap.as_ref().is_some_and(|leap| leap.goal_id == win.goal_id && !goes_on(leap)) {
            return true;
        }
        let gap_m = distance.max(SAME_FLIGHT_M);
        if into_shade
            && self
                .escape_route
                .as_ref()
                .is_some_and(|r| norm(sub(r.target, point)) <= gap_m)
        {
            return true;
        }
        // A ship that drifts along a shade on its way there keeps to where it was sent.
        let apart_m = |to: Vec3| if into_shade { world.ws.beside_shade_m(point, to) } else { norm(sub(point, to)) };
        let is_same = |(to, around): (Vec3, bool)| around == go_around && apart_m(to) <= gap_m;
        if !self.ordered_flight.is_some_and(is_same) {
            return false;
        }
        let Some(end) = flight_end(self.client).await else { return true };
        // The ship stands where it was to find shade, or gets no nearer, and is in the sun all the
        // same. So the next look has to find it another place.
        let end_lower = end.to_ascii_lowercase();
        // Arriving at an intermediate leg short of a shade beyond TRAVEL_MAX_M is not a failed
        // shade: return false so the next leg is issued instead of blacklisting the shade.
        let arrived_at_target = end_lower.starts_with("arrived")
            && !world.snap.position.is_some_and(|here| norm(sub(point, here)) > gap_m.max(2_000.0));
        let is_over = end_lower.starts_with("blocked")
            || arrived_at_target
            || end_lower.contains("stall")
            || end_lower.contains("timed out")
            || end_lower.contains("timeout");
        let finds_none = into_shade && is_over && !world.snap.is_shaded(self.options.limits.sunlit_k);
        // (the game calls a flight over while the ship still does up to 27 m/s)
        if finds_none && world.snap.speed < 1.0 {
            self.options.no_shade.add(self.client, Some(&win.goal_id), &world.snap, point, &end);
            self.escape.clear_escape_fly();
            self.escape_route = None;
        }
        finds_none
    }

    /// Plans a waypoint polyline through `detour_hook` when a pure sublight shade escape runs
    /// inside an enclosing structure (such as a Creche). Returns `true` when handled via a
    /// planned route or an immediate `Shut` blacklist, `false` to fall through to direct `fly_to`.
    async fn try_execute_shade_escape_route(
        &mut self,
        win: &CommandProposal,
        world: &ArbiterWorld,
    ) -> bool {
        let ShipCommand::FlyToPoint {
            point,
            distance,
            activate_leap: false,
            into_shade: true,
            ..
        } = win.command
        else {
            return false;
        };
        if win.goal_id != "P0:safety" {
            return false;
        }
        let Some(hook) = self.options.detour_hook.clone() else {
            return false;
        };
        let Some(here) = world.snap.position else {
            return false;
        };
        if self
            .escape_route
            .as_ref()
            .is_some_and(|r| norm(sub(r.target, point)) <= distance.max(SAME_FLIGHT_M))
        {
            return true;
        }
        match crate::exec::route::plan_escape_waypoints(
            self.client,
            &hook,
            point,
            &mut self.escape_surroundings,
            here,
            world.snap.solar_system_id,
        )
        .await
        {
            Ok(DetourReply::RockPath { waypoints, turn_radii_m }) if !waypoints.is_empty() => {
                let waypoints = turns(Some(here), &waypoints, turn_radii_m.as_deref());
                self.options.log_decision(
                    "escape_route",
                    json!({"target": point, "waypoints": waypoints.len()}),
                );
                let route = EscapeRoute { target: point, waypoints: waypoints.into(), current: None, replans: 0 };
                self.escape.follow_route(route.left_m(here), now_ms());
                self.escape_route = Some(route);
                self.advance_escape_route(world).await;
                true
            }
            Ok(DetourReply::Shut { reason }) => {
                let why = match reason.as_deref().filter(|r| !r.is_empty()) {
                    Some(r) => format!("blocked: {r}"),
                    None => "blocked: no path through structure".to_owned(),
                };
                self.options.no_shade.add(
                    self.client,
                    Some(&win.goal_id),
                    &world.snap,
                    point,
                    &why,
                );
                self.escape.clear_escape_fly();
                self.escape_route = None;
                self.ordered_flight = None;
                true
            }
            Ok(_) | Err(_) => {
                self.escape_route = None;
                false
            }
        }
    }

    /// Advances an active enclosing-structure shade escape polyline across daemon ticks without
    /// blocking the tick loop. Switches waypoints smoothly with `go_around: false`, replans once
    /// if a leg hits an obstacle, and blacklists the shade point if the route cannot reach shade.
    async fn advance_escape_route(&mut self, world: &ArbiterWorld) {
        let Some(here) = world.snap.position else {
            return;
        };
        let Some(mut route) = self.escape_route.take() else {
            return;
        };
        if world.snap.is_shaded(self.options.limits.sunlit_k) {
            return;
        }
        if let Some(Turn { point, near_m }) = route.current {
            let rem = norm(sub(point, here));
            if rem <= near_m {
                route.current = None;
            } else if let Some(end) = flight_end(self.client).await {
                if rem > missed_m(near_m) {
                    if route.replans >= 1 {
                        self.options.no_shade.add(
                            self.client,
                            Some("P0:safety"),
                            &world.snap,
                            route.target,
                            &format!("blocked: {end}"),
                        );
                        self.escape.clear_escape_fly();
                        self.ordered_flight = None;
                        return;
                    }
                    if let Some(hook) = self.options.detour_hook.clone()
                        && let Ok(DetourReply::RockPath { waypoints, turn_radii_m }) =
                            crate::exec::route::plan_escape_waypoints(
                                self.client,
                                &hook,
                                route.target,
                                &mut self.escape_surroundings,
                                here,
                                world.snap.solar_system_id,
                            )
                            .await
                        && !waypoints.is_empty()
                    {
                        route.waypoints = turns(Some(here), &waypoints, turn_radii_m.as_deref()).into();
                        route.current = None;
                        route.replans += 1;
                        self.escape.follow_route(route.left_m(here), now_ms());
                    } else {
                        self.options.no_shade.add(
                            self.client,
                            Some("P0:safety"),
                            &world.snap,
                            route.target,
                            &format!("blocked: {end}"),
                        );
                        self.escape.clear_escape_fly();
                        self.ordered_flight = None;
                        return;
                    }
                } else {
                    route.current = None;
                }
            } else {
                self.escape_route = Some(route);
                return;
            }
        }
        if route.current.is_none() {
            if let Some(next) = route.waypoints.pop_front() {
                let next_wp = next.point;
                let is_last = route.waypoints.is_empty();
                let dist = if is_last { SHADE_GAP_M } else { 1.0 };
                let flight = json!({
                    "ball_id": 0,
                    "x": next_wp[0],
                    "y": next_wp[1],
                    "z": next_wp[2],
                    "distance": dist,
                    "go_around": false,
                });
                let started_ms = now_ms();
                let order = match crate::exec::nav::order_flight(self.client, flight.clone()).await {
                    Ok(res) => Ok(res),
                    Err(_) if self.options.has_pending_beam_stops() => {
                        self.options.drain_pending_beam_stops(self.client).await;
                        crate::exec::nav::order_flight(self.client, flight).await
                    }
                    Err(err) => Err(err),
                };
                match order {
                    Ok(_) => {
                        route.current = Some(next);
                        self.ordered_flight = Some((next_wp, false));
                    }
                    Err(err) => {
                        let error = format!("{err:#}");
                        let leg = CommandProposal {
                            priority: 0,
                            goal_id: "P0:safety".into(),
                            resource: ResourceSlot::HullMotion,
                            command: ShipCommand::FlyToPoint {
                                point: next_wp,
                                distance: dist,
                                go_around: false,
                                activate_leap: false,
                                into_shade: true,
                            },
                            reason: "on the way into shade".into(),
                        };
                        self.logged.failed_orders.log(&leg, &error, started_ms, &self.options);
                        if crate::telemetry::operations::failure_code(&error) == "docked" {
                            self.polls.forget_dock_status();
                            self.escape.clear_escape_fly();
                            return;
                        }
                    }
                }
                self.escape_route = Some(route);
            } else if world.snap.speed < 1.0 {
                self.options.no_shade.add(
                    self.client,
                    Some("P0:safety"),
                    &world.snap,
                    route.target,
                    "arrived: sunlit",
                );
                self.escape.clear_escape_fly();
                self.ordered_flight = None;
            } else {
                self.escape_route = Some(route);
            }
        }
    }

    /// Sees an order through. A step of a goal can keep this loop for minutes, and the machines go on meanwhile.
    async fn carry_out(&mut self, Order { win, options, action, .. }: &Order, tick: &mut Tick) -> Result<Value> {
        if let ShipCommand::ExecuteStep { step, .. } = &win.command
            && matches!(
                **step,
                Step::Cast { .. }
                    | Step::LaidCast { .. }
                    | Step::DuoCast { .. }
                    | Step::StaticCast { .. }
                    | Step::Flight(FlightTo::Object { .. } | FlightTo::Point { .. } | FlightTo::Outside { .. })
                    | Step::Jump { .. }
                    | Step::Shield { up: false, .. }
            )
            && let Some(kind) = upcoming_unprepared_harvest_kind(&self.state.goals, &win.goal_id)
            && let Ok(cargo) = self.client.call("list_cargo", json!({})).await
            && let Some(why) = crate::exec::harvest::harvest_hold_room_error(&cargo, kind)
        {
            anyhow::bail!("refused before {} for upcoming harvest of \"{kind}\": {why}", step.kind());
        }
        if self.daemon.is_some()
            && !is_own(&win.goal_id)
            && let ShipCommand::ExecuteStep { step, .. } = &win.command
            && matches!(**step, Step::Shield { up: true, .. })
            && self
                .state
                .goals
                .iter()
                .find(|g| g.id == win.goal_id)
                .is_some_and(|g| g.is_on_last_step() && !raises_again(g))
            && let Ok(abilities) = self.client.call("list_abilities", json!({})).await
            && shield::has_shield(&abilities)
            && !shield::is_up(&abilities)
            && shield::is_cooling(&abilities)
        {
            // Hand off a trailing `shield up` on cooldown to daemon pending `raise_shield` so the
            // mission completes immediately instead of sitting out the ~66 s cooldown; the daemon
            // raises the shield as soon as cooldown ends unless a new mission starts first. After the
            // game has stopped the shield by itself, the step waits and raises it, or fails.
            self.watch_shield_stop();
            let cur = crate::safety::read_safety_snapshot(self.client, &options.limits).await?;
            if self.shield_stopped.is_none()
                && !shield::in_overheating_sunlight(&cur, &options.limits, options.atlas.as_ref())
                && !crate::safety::cast_activity(self.client).await.1
            {
                return Ok(json!({
                    "shield": "pending",
                    "ordered": false,
                    "shield_pending_raise": true,
                }));
            }
        }
        if let ShipCommand::ExecuteStep { step, .. } = &win.command
            && self.signals.is_cloaked()
            && step_needs_uncloaked(step)
        {
            // End gate cloak under the daemon's own authority before GuardedClient narrows scopes,
            // so ship-only steps (scan_around, set_module_online, install, uninstall, shield up)
            // uncloak cleanly without requiring `nav` scope on the mission.
            let mut ctx = crate::exec::ExecContext::new(tick.base_hull, &self.options);
            let _ = crate::exec::flight::ensure_uncloaked(self.client, &mut ctx, step.kind()).await?;
        }
        if let ShipCommand::StartCraft { keep, .. } = &win.command
            && goal_starts_multi_batch_craft_chain(&self.state.goals, &win.goal_id)
            && let Some(cargo) = self.polls.cached_cargo().cloned()
            && crate::exec::craft::merge_split_hold_before_craft(
                self.client,
                &cargo,
                !keep.is_empty(),
                options,
            )
            .await
            .is_some()
        {
            self.polls.forget_hold();
        }
        let is_cast_cmd = matches!(win.command, ShipCommand::EscapeCast)
            || matches!(
                &win.command,
                ShipCommand::ExecuteStep { step, .. }
                    if matches!(
                        step.as_ref(),
                        Step::Cast { .. }
                            | Step::Flight(FlightTo::Home { .. })
                            | Step::Jump { .. }
                            | Step::LaidCast { .. }
                            | Step::DuoCast { .. }
                            | Step::StaticCast { .. }
                    )
            );
        if is_cast_cmd && !self.state.own_cast_active {
            self.state.own_cast_active = true;
            self.save();
        }
        let is_of_goal = matches!(win.command, ShipCommand::ExecuteStep { .. }) && options.active_goal_id.is_some();
        let see_ship_snap = Some(self.build_script_see_ship(&tick.world));
        // The step has this connection to itself until it ends.
        let other = if is_of_goal { self.client.beside().await.ok() } else { None };
        let step = execute_arbiter_command(self.client, &tick.world, &win.command, tick.base_hull, options);
        let step = Box::pin(Action::scope(action.clone(), step));
        if !is_of_goal {
            let res = {
                let mut step = step;
                if let Some(ipc) = self.script_ipc.as_ref() {
                    let mut ticker = tokio::time::interval(Duration::from_secs(1));
                    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
                    loop {
                        tokio::select! {
                            biased;
                            res = &mut step => break res,
                            _ = ticker.tick() => {
                                crate::machines::service_beside_script_ipc(
                                    ipc,
                                    &mut self.state,
                                    &mut self.failures,
                                    see_ship_snap.as_ref(),
                                    None,
                                    Some(&self.options),
                                    Some(&mut self.check_in),
                                );
                            }
                        }
                    }
                } else {
                    step.await
                }
            };
            if is_cast_cmd && res.is_ok() && self.state.own_cast_active {
                self.state.own_cast_active = false;
                self.save();
            }
            return res;
        }
        let work = MachineWork {
            operations: &mut self.operations,
            state: &mut self.state,
            failures: &mut self.failures,
            failed_orders: &mut self.logged.failed_orders,
            slots: &mut self.ship.machines,
            stack: &mut self.stack,
            status: &mut self.status,
            outcome: self.outcome.as_mut(),
            flying: &win.goal_id,
            flying_is_script: options.is_script_order,
            world: &tick.world,
            wants_fuel: tick.wants_fuel,
            daemon: self.daemon.is_some(),
            recipes: &mut self.ship.recipes,
            refusals: &mut self.ship.refusals,
            options: &self.options,
            signals: &self.signals,
            stacks: self.polls.stacks(),
            script_ipc: self.script_ipc.as_ref(),
            see_ship: see_ship_snap,
            step_mismatch: &mut self.step_mismatch,
            cached_modules: self.polls.cached_modules(),
            cached_cargo: self.polls.cached_cargo(),
            cached_industry: self.ship.raw_industry.as_ref(),
            check_in: &mut self.check_in,
        };
        let flown = gmind_spec::run_options::on_heap(|| work.beside(step, other.as_ref())).await;
        if !self.state.drop_after_refine.is_empty() {
            self.polls.forget_hold();
        }
        self.refused_beside = flown.refused;
        self.under_way.replace(flown.under_way);
        for done in &flown.done {
            self.tell_hooks("stack_complete", done);
        }
        match flown.step {
            Some(res) => {
                if is_cast_cmd
                    && res.is_ok()
                    && self.state.own_cast_active
                    && !self.state.goals.iter().any(|g| g.cancelling)
                {
                    self.state.own_cast_active = false;
                    self.save();
                }
                res
            }
            None => {
                if let Some(stuck_reason) = self.check_in.take_pending_stuck(&win.goal_id) {
                    self.stop_own_flight().await;
                    let mut stuck_world = tick.world.clone();
                    if let Ok(fresh_snap) =
                        crate::safety::read_safety_snapshot(self.client, &self.options.limits).await
                    {
                        stuck_world.snap = fresh_snap;
                    }
                    Box::pin(self.end_goal_as_stuck(&win.goal_id, &stuck_reason, &stuck_world))
                        .await;
                    return Err(anyhow::anyhow!("{stuck_reason}"));
                }
                let is_switch_pausing = self.state.goals.iter().any(|g| {
                    g.id == win.goal_id
                        && g.pending_switch
                            .as_ref()
                            .is_some_and(|sw| sw.stopped_at.is_some())
                });
                if is_switch_pausing {
                    self.stop_own_flight().await;
                    let mut pause_world = tick.world.clone();
                    if let Ok(fresh_snap) =
                        crate::safety::read_safety_snapshot(self.client, &self.options.limits).await
                    {
                        pause_world.snap = fresh_snap;
                    }
                    Box::pin(self.begin_or_finish_switch_pause(&win.goal_id, &pause_world)).await;
                    return Err(anyhow::anyhow!("paused: stopping for coordinator switch"));
                }
                let is_cancelling = self
                    .state
                    .goals
                    .iter()
                    .any(|g| g.id == win.goal_id && g.cancelling);
                if is_cancelling {
                    self.stop_own_flight().await;
                    let (plotted, under_way) = crate::safety::cast_activity(self.client).await;
                    if !plotted && !under_way {
                        self.state.own_cast_active = false;
                        self.check_orphan_cast = false;
                        self.orphan_cast_from_cancel = false;
                        self.orphan_cast_wait_since = None;
                        self.cast_plotted = false;
                        let done = self.state.finish_cancelling_script_orders();
                        self.failures
                            .retain(|id, _| self.state.goals.iter().any(|g| g.id == *id));
                        for (script_id, order_id) in done {
                            self.options.log_decision(
                                "script_order_cancelled",
                                json!({"script_id": script_id, "order_id": order_id}),
                            );
                        }
                        self.save();
                        return Err(anyhow::anyhow!("cancelled: order cancelled by script during step"));
                    }
                    self.state.own_cast_active = true;
                    self.check_orphan_cast = true;
                    self.orphan_cast_from_cancel = true;
                    self.cast_plotted = true;
                    self.save();
                    return Err(anyhow::anyhow!("cancelled: cast goes on after script cancel"));
                }
                let _ = self.client.call("stop", json!({})).await;
                let was_cancelled = self
                    .state
                    .order_outcomes
                    .get(&win.goal_id)
                    .is_some_and(|o| o.reason == "cancelled");
                if was_cancelled {
                    Err(anyhow::anyhow!("cancelled: order cancelled by script during step"))
                } else {
                    Err(anyhow::anyhow!("owner_stopped: evicted during step"))
                }
            }
        }
    }

    async fn book_success(&mut self, win: &CommandProposal, found: &Value, started_ms: u64, world: &ArbiterWorld) {
        let options = &self.options;
        clear_goal_in_flight(&mut self.state.goals, &win.goal_id);
        self.failures.remove(&win.goal_id);
        if takes_long(win) {
            self.polls.forget_hold();
        }
        self.ship.refusals.forget(&win.goal_id);
        if let Some(at) = self.kill_of(&win.goal_id) {
            let KillToLoot { kill, .. } = self.kills.swap_remove(at);
            options.log_decision("kill_looted", json!({"kill": {"ball_id": kill.ball_id, "type_name": kill.type_name}, "at": kill.at}));
        }
        if let Some(outcome) = &mut self.outcome {
            outcome.found(&win.goal_id, found);
        }
        if let ShipCommand::ExecuteStep { step, .. } = &win.command {
            if leaves_shield(step) {
                note_shield_left(&mut self.state.goals);
            }
            // (a step that finds the shield down already has not lowered it)
            if matches!(**step, Step::Shield { up, .. } if up || found["ordered"] == true) {
                self.shield_stopped = None;
            }
        }
        match &win.command {
            ShipCommand::CollectCraft { fit, .. } => {
                book_craft(&mut self.state, &mut self.ship.machines, win, found, options);
                if *fit {
                    self.forget_modules();
                    self.ship.machines_tick = 0;
                }
            }
            ShipCommand::StartCraft { .. } => {
                book_craft(&mut self.state, &mut self.ship.machines, win, found, options);
            }
            ShipCommand::Jettison { item_ids, goods } => {
                self.ship.thrown.push(Instant::now());
                self.polls.forget_hold();
                options.log_decision("dropped_goods", json!({"stacks": item_ids.len(), "goods": goods}));
            }
            ShipCommand::FlyToPoint { point, distance, activate_leap: true, into_shade, .. } => {
                self.escape_route = None;
                if let Some(id) = world.fitted_leap_id.clone() {
                    // Never await trim_extra_online_leaps on an escape (switching off 8-15 spare
                    // Leaps costs 10-30 s in sun or under fire). Pick from Kept::online_leaps /
                    // Kept::leaps_trimmed with zero RPCs so an escape never picks a Leap that a
                    // recent trim switched off or a remembered Leap whose Section was detached.
                    let id = crate::exec::leap::kept_online_leap_id(
                        self.client,
                        world.snap.ship_ball_id.as_deref(),
                        Some(id.clone()),
                    )
                    .unwrap_or(id);
                    let (leg_point, final_leg) = match world.snap.position {
                        Some(here) => crate::exec::nav::leg_toward(here, *point),
                        None => (*point, true),
                    };
                    let is_attacked = !world.snap.aggressors.is_empty();
                    let leg = if self.escape.leaps_on || close_armed_attacker_needs_leap_first(&world.ws, is_attacked) {
                        LeapLeg::away(self.client, id, leg_point, &self.options).await
                    } else if *into_shade && final_leg {
                        let leap_mps = world.ws.ship_params.leap_speed_mps;
                        LeapLeg::into(self.client, id, leg_point, leap_mps, &self.options).await
                    } else {
                        let leg_gap = if final_leg { *distance } else { 50.0 };
                        LeapLeg::toward(self.client, id, leg_point, leg_gap, &self.options).await
                    };
                    let leap = LeapUnderWay { goal_id: win.goal_id.clone(), leg, coasts: false, due: Instant::now() };
                    let look = leap.look(self.client, options).await;
                    self.ship.leap = look.ongoing;
                    if look.permanent_refusal {
                        self.ship.fitted.leap_id = None;
                        self.polls.invalidate_modules();
                        self.polls.forget_abilities();
                        self.escape.note_leap_unavailable(world.now_ms);
                        self.escape.last_escape_error = Some("leap_permanently_refused".into());
                    } else if look.refused {
                        self.escape.note_leap_refused(world.now_ms);
                        self.escape.escape_fly_accepted = false;
                        self.escape.last_escape_error = Some("leap_refused".into());
                    } else if look.blocked {
                        let line = look
                            .blocked_line
                            .or_else(|| Some((world.snap.position.unwrap_or(world.ws.pos), *point)));
                        self.escape.note_shade_leap_blocked_at(world.now_ms, line);
                        self.escape.escape_fly_accepted = false;
                        self.escape.last_escape_error = Some("leap_blocked".into());
                    } else if self.ship.leap.is_none() {
                        self.escape.note_leap_usable();
                        if win.goal_id == "P0:safety" {
                            self.escape.escape_fly_accepted = true;
                            self.escape.last_escape_error = None;
                        }
                    } else if win.goal_id == "P0:safety" {
                        self.escape.escape_fly_accepted = true;
                        self.escape.last_escape_error = None;
                    }
                }
            }
            ShipCommand::FlyToPoint { point, go_around, .. } => {
                self.ordered_flight = Some((*point, *go_around));
                if win.goal_id == "P0:safety" {
                    self.escape.escape_fly_accepted = true;
                    self.escape.last_escape_error = None;
                }
            }
            ShipCommand::Undock | ShipCommand::CancelDocking => {
                self.polls.forget_dock_status();
                self.escape.clear_escape_fly();
            }
            ShipCommand::SetShipPower { powered: true } => {
                self.polls.invalidate_modules();
                self.ship.fitted.leap_id = None;
            }
            ShipCommand::SetShipPower { powered: false } => {
                self.state.power_off = true;
                self.polls.forget_abilities();
            }
            ShipCommand::SwitchGun { module_ids, online } => {
                let switched: Vec<Value> = found["switched"]
                    .as_array()
                    .cloned()
                    .unwrap_or_else(|| module_ids.clone());
                self.options.gun_power.note(&switched, *online);
                options.log_decision(
                    "gun_power",
                    json!({"online": online, "reason": win.reason, "guns": switched.len(), "module_ids": switched}),
                );
            }
            ShipCommand::SwitchChistaOffline { ship_item_id, module_ids } => {
                let switched: Vec<Value> = found["switched"]
                    .as_array()
                    .cloned()
                    .unwrap_or_else(|| module_ids.clone());
                self.state.chista_checked_hulls.insert(*ship_item_id);
                if let Some(online) = self.state.online_modules_by_ship.get_mut(ship_item_id) {
                    let switched_u64: HashSet<u64> = switched
                        .iter()
                        .filter_map(|v| v.as_u64().or_else(|| v.as_str().and_then(|s| s.parse().ok())))
                        .collect();
                    online.retain(|id| !switched_u64.contains(id));
                }
                self.polls.invalidate_modules();
                options.log_decision(
                    "chista_offline",
                    json!({
                        "ship_item_id": ship_item_id,
                        "module_ids": switched,
                        "reason": win.reason,
                    }),
                );
            }
            ShipCommand::UseConsumable { type_name } if type_name.eq_ignore_ascii_case("Thermal Salve") => {
                let what = json!({"goal_id": win.goal_id, "type": type_name, "reason": win.reason});
                options.log_decision("salve", what);
            }
            ShipCommand::EscapeCast => {
                self.escape.from_a_player = false;
                sync_recent_escape_points(&mut self.state, &self.options.escape_memory);
                self.save();
            }
            ShipCommand::ExecuteStep { step, .. } if step.repeats() => {
                let system = world.snap.solar_system_id;
                book_round(&mut self.state, &win.goal_id, Ok(found), started_ms, system, options);
                self.status.last_event = Some(format!("round_done: {}", win.goal_id));
                self.save();
            }
            ShipCommand::ExecuteStep { .. } if found["stop_mission"] == true => {
                mark_mission_completed(&mut self.state.goals, &win.goal_id);
                self.finish_completed_step(&win.goal_id, world);
            }
            ShipCommand::ExecuteStep { step, .. } => {
                if matches!(step.as_ref(), Step::BoardShip { .. } | Step::Respawn { .. }) {
                    self.last_live_ship_item_id = None;
                }
                if matches!(step.as_ref(), Step::Respawn { .. }) {
                    self.signals.clear_intentional_respawn();
                }
                if matches!(step.as_ref(), Step::Shield { up: false, .. }) {
                    self.escape.cast_backoff_until_ms = 0;
                }
                if matches!(step.as_ref(), Step::Shield { up: true, .. })
                    && found["shield_pending_raise"] == true
                {
                    if let Some(progress) = progress_of(&mut self.state.goals, &win.goal_id) {
                        *progress = json!({"shield_pending_raise": true});
                    }
                    self.set_raise_shield(format!("pending shield raise from {}", win.goal_id));
                }
                if matches!(step.as_ref(), Step::Call { .. })
                    && let Some(progress) = progress_of(&mut self.state.goals, &win.goal_id)
                {
                    let capped = if serde_json::to_vec(found).is_ok_and(|b| b.len() <= 65_536) {
                        found.clone()
                    } else {
                        json!({"truncated": true})
                    };
                    *progress = json!({"call_result": capped});
                }
                if matches!(step.as_ref(), Step::CanPut { .. })
                    && let Some(ball_id) = found["ball_id"]
                        .as_str()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned)
                        .or_else(|| found["ball_id"].as_u64().map(|id| id.to_string()))
                    && let Some(goal) = self.state.goals.iter_mut().find(|g| g.id == win.goal_id)
                {
                    goal.last_can_ball_id = Some(ball_id);
                }
                if matches!(step.as_ref(), Step::MergeSection { .. })
                    && let Some(goal) = self.state.goals.iter_mut().find(|g| g.id == win.goal_id)
                {
                    let ids = found["new_section_ids"].as_array().into_iter().flatten();
                    goal.merged_section_ids = ids.filter_map(Value::as_u64).collect();
                }
                if matches!(step.as_ref(), Step::DeliverSection { .. })
                    && let Some(goal) = self.state.goals.iter_mut().find(|g| g.id == win.goal_id)
                {
                    goal.delivered_section_id = found["new_section_id"].as_u64();
                }
                if let Step::CanTake { ball_id } = step.as_ref() {
                    if found["partial"] == true
                        && let Some(progress) = progress_of(&mut self.state.goals, &win.goal_id)
                    {
                        *progress = json!({
                            "partial": true,
                            "taken": found["taken"],
                            "left_behind": found["left_behind"],
                            "free_m3": found["free_m3"],
                        });
                    } else if found["partial"] != true
                        && let Some(goal) = self.state.goals.iter_mut().find(|g| g.id == win.goal_id)
                    {
                        let took_last = ball_id.is_none()
                            || found["ball_id"]
                                .as_str()
                                .is_some_and(|id| goal.last_can_ball_id.as_deref() == Some(id));
                        if took_last {
                            goal.last_can_ball_id = None;
                        }
                    }
                }
                if matches!(
                    step.as_ref(),
                    Step::Install { .. }
                        | Step::InstallExterior { .. }
                        | Step::Uninstall { .. }
                        | Step::SetModuleOnline { .. }
                        | Step::MergeSection { .. }
                        | Step::DetachSection { .. }
                        | Step::CrecheExit { .. }
                        | Step::BoardShip { .. }
                        | Step::Respawn { .. }
                        | Step::DeliverSection { .. }
                ) || matches!(
                    step.as_ref(),
                    Step::Call { command, .. }
                        if matches!(command.as_str(), "deliver_section" | "jettison_section")
                ) {
                    self.forget_modules();
                    self.ship.machines_tick = 0;
                    if matches!(
                        step.as_ref(),
                        Step::Install { from_module: Some(_), .. } | Step::DeliverSection { .. }
                    ) || matches!(
                        step.as_ref(),
                        Step::Call { command, .. }
                            if matches!(command.as_str(), "deliver_section" | "jettison_section")
                    ) {
                        self.refresh_machines().await;
                    }
                }
                if win.goal_id == "P1:fuel_guard" {
                    if found["loads"].as_u64().unwrap_or(0) > 0 {
                        self.ship.fuel_guard_stalled = None;
                    } else if found["skipped"] != true {
                        let cargo_tenths =
                            (self.polls.cached_cargo_fuel_kg().unwrap_or(0.0) * 10.0).round() as i64;
                        let fuel_tenths = (world.snap.fuel.unwrap_or(0.0) * 10.0).round() as i64;
                        self.ship.fuel_guard_stalled = Some((cargo_tenths, world.ws.docked, fuel_tenths));
                    }
                }
                mark_one_shot_goal_completed(&mut self.state.goals, &win.goal_id);
                self.finish_completed_step(&win.goal_id, world);
            }
            _ => {}
        }
    }

    /// Advances a one-shot delegated step that just completed, emits `step_completed` (and
    /// `mission_completed`), and retires the goal immediately so `OrderOutcome` is persisted
    /// without waiting for the next daemon tick.
    fn finish_completed_step(&mut self, goal_id: &str, world: &ArbiterWorld) {
        let Some(idx) = self.state.goals.iter().position(|g| g.id == goal_id) else {
            return;
        };
        // Only advance/retire script-owned goals immediately in `book_success`. Stack missions
        // (`script_id.is_none()`) wait for the next tick's `reload_files()`, `escape`, and
        // `ask_goals()` ordering so replaced stack files, break-off drops, and multi-goal priority
        // ordering stay intact.
        if self.state.goals[idx].script_id.is_none() || self.state.breaks_off_from.is_some() {
            return;
        }
        // Where the shield may have gone down since its step, or still may, `ask_goals` looks at it first.
        let goal = &self.state.goals[idx];
        if goal.is_finished() && ends_behind_shield(goal) {
            let has_just_shown = matches!(
                goal.steps().last(),
                Some(GoalKind::DelegatedStep { step, .. }) if matches!(**step, Step::Shield { .. })
            );
            if !has_just_shown || self.fit_changed.is_some_and(|at| at.elapsed() < SHIELD_SETTLES) {
                return;
            }
        }
        let (before, after, done) = {
            let goal = &mut self.state.goals[idx];
            let before = goal.steps_done();
            let done = match &mut goal.goal {
                GoalKind::DelegatedStep { completed: true, .. } => true,
                GoalKind::Sequence { steps, cursor } => {
                    if matches!(
                        steps.get(*cursor),
                        Some(GoalKind::DelegatedStep { completed: true, .. })
                    ) {
                        *cursor += 1;
                    }
                    *cursor >= steps.len()
                }
                _ => false,
            };
            let after = if done { goal.steps().len() } else { goal.steps_done() };
            (before, after, done)
        };
        if after == before && !done {
            return;
        }
        if let Some(outcome) = &mut self.outcome {
            let prev_len = outcome.steps.len();
            outcome.complete_steps(&self.state.goals[idx], before, after);
            for step_done in &outcome.steps[prev_len..] {
                self.options
                    .say(&format!("{}: {} is done.", step_done.mission, step_done.step));
            }
        }
        self.operations
            .complete_finished_step(&self.state.goals[idx], before, done, world);
        if done {
            let told = retire(&mut self.state, idx, &mut self.status, &self.options);
            self.tell_hooks("stack_complete", &told);
        }
    }

    /// Books an order that failed.
    fn book_failure(
        &mut self,
        win: &CommandProposal,
        error: &str,
        detail: Option<Value>,
        started_ms: u64,
        world: &ArbiterWorld,
    ) {
        clear_goal_in_flight(&mut self.state.goals, &win.goal_id);
        self.logged.failed_orders.log(win, error, started_ms, &self.options);
        if matches!(win.command, ShipCommand::EscapeCast) {
            self.escape.note_cast_failed(world.now_ms);
            if win.goal_id == "P0:safety" {
                self.escape.last_escape_error = Some(error.to_owned());
            }
        }
        // A flight that the game did not take is not under way, and must not count as if it were.
        if win.goal_id == "P0:safety"
            && let ShipCommand::FlyToPoint { point, into_shade, .. } = &win.command
        {
            self.escape.clear_escape_fly();
            let repeats =
                error.contains("and travel covers ") || error.contains("cast closer first");
            if repeats && *into_shade {
                self.options.no_shade.add(
                    self.client,
                    Some("P0:safety"),
                    &world.snap,
                    *point,
                    "refused: beyond single-order travel limit",
                );
            }
            self.escape.last_escape_error = Some(error.to_owned());
        }
        if crate::telemetry::operations::failure_code(error) == "docked" {
            self.polls.forget_dock_status();
            if win.goal_id == "P0:safety" {
                self.escape.clear_escape_fly();
                if matches!(win.command, ShipCommand::EscapeCast) {
                    self.escape.cast_backoff_until_ms = 0;
                }
            }
        }
        if is_cast(win) {
            self.check_orphan_cast = true;
            self.orphan_cast_from_cancel = true;
        }
        // The machine can have a job that somebody else has started.
        if is_for_machine(win) {
            self.ship.machines_tick = 0;
        }
        if matches!(win.goal_id.as_str(), REFINING | FUEL_PRINT | SLUG_PRINT) {
            self.options.log_decision("craft_refused", json!({"goal_id": win.goal_id, "error": error}));
        }
        // An aimed gun that cannot fire now will not before the escape ends.
        if matches!(win.command, ShipCommand::EngageTarget { .. }) && world.fitted_weapon_aimed {
            self.escape.gun_out = true;
        }
        if !is_own(&win.goal_id)
            && let ShipCommand::CollectCraft {
                ref machine_key,
                collect_mode: crate::arbiter::CollectMode::DeliverSection,
                ..
            } = win.command
            && crate::arbiter::skip_oversized_finish_orders(
                &mut self.state,
                &self.ship.machines,
                &win.goal_id,
                machine_key,
                error,
                &self.options,
            )
        {
            self.failures.remove(&win.goal_id);
            return;
        }
        if is_own(&win.goal_id) {
            if win.goal_id == PARKING && matches!(win.command, ShipCommand::EscapeCast) {
                self.switch_park_cast_failed = true;
            }
            if win.goal_id == CHISTA_OFFLINE {
                self.options.log_decision(
                    "chista_offline_refused",
                    json!({"error": error}),
                );
                self.polls.invalidate_modules();
            }
            if win.goal_id == "P1:fuel_guard" && is_fuel_guard_resource_refusal(error) {
                let cargo_tenths =
                    (self.polls.cached_cargo_fuel_kg().unwrap_or(0.0) * 10.0).round() as i64;
                let fuel_tenths = (world.snap.fuel.unwrap_or(0.0) * 10.0).round() as i64;
                self.ship.fuel_guard_stalled = Some((cargo_tenths, world.ws.docked, fuel_tenths));
            }
            let needs = matches!(win.command, ShipCommand::CollectCraft { .. })
                .then(|| room_needed_m3(error))
                .flatten();
            if let Some(needs_m3) = needs {
                let free_m3 = self.polls.cached_cargo().and_then(free_room_m3);
                self.ship.refusals.note_room(&win.goal_id, needs_m3, free_m3);
                self.polls.forget_hold();
            } else {
                self.ship.refusals.note(&win.goal_id);
            }
            if let Some(at) = self.kill_of(&win.goal_id) {
                self.kills[at].why = error.to_owned();
                if error.contains(NOTHING_THERE) && self.kills[at].kill.since.elapsed() > SHOWS_WITHIN {
                    self.leave_kill(at);
                }
            }
        } else {
            self.fail_goal_with_detail(&win.goal_id, error, detail, started_ms, world);
        }
    }

    /// Books that a goal has failed. It gets another try, unless that cannot go better.
    fn fail_goal(&mut self, goal_id: &str, error: &str, started_ms: u64, world: &ArbiterWorld) {
        self.fail_goal_with_detail(goal_id, error, None, started_ms, world);
    }

    fn fail_goal_with_detail(
        &mut self,
        goal_id: &str,
        error: &str,
        detail: Option<Value>,
        started_ms: u64,
        world: &ArbiterWorld,
    ) {
        // The next look at the stack file takes one off that is no longer in it, or has done so while its order was out.
        let is_removed = error.contains("removed from stack manifest");
        let is_feral_yield = error.contains(crate::exec::wreck::YIELD_FERAL_FIGHT);
        let is_cancelling = self
            .state
            .goals
            .iter()
            .any(|goal| goal.id == goal_id && goal.cancelling);
        let is_switch_pausing = self.state.goals.iter().any(|goal| {
            goal.id == goal_id
                && goal
                    .pending_switch
                    .as_ref()
                    .is_some_and(|sw| sw.stopped_at.is_some())
        });
        let is_gone = is_removed || !self.state.goals.iter().any(|goal| goal.id == goal_id);
        let is_swap_cut = error.contains("daemon swap requested:");
        let immediate_swap = self
            .options
            .control_file
            .as_deref()
            .and_then(swap_request_full)
            .is_some_and(|(_, safe_only, _)| !safe_only);
        if is_gone
            || is_cancelling
            || is_switch_pausing
            || is_feral_yield
            || is_swap_cut
            || immediate_swap
            || [stop_requested, park_requested]
                .iter()
                .any(|to| self.is_asked(*to).is_some())
        {
            return;
        }
        if is_session_loading_refusal(error)
            && let Some(pause) = SessionLoadingWait::note(&mut self.ship.session_loading_waits, goal_id, Instant::now())
        {
            self.operations.block(goal_id, Wait::SchedulerDelay, json!({"requires":"loaded_session","expected_duration_ms":pause.as_millis()}));
            self.options.log_decision(
                "goal_waits_for_session",
                json!({"goal_id": goal_id, "pause_s": pause.as_secs(), "error": error}),
            );
            return;
        }

        let before = self.failures.remove(goal_id);
        // After a heat stop or refusal once the ship is back in shade (or cooled below the warning
        // line), clear `heat_checked` for this goal so the next tick re-checks the remaining legs
        // from the ship's new position before retrying.
        let is_thermal_preemption = self.options.auto_escape
            && (error.contains("reached warning margin")
                || error.contains("overheat")
                || error.contains("return-to-shade margin")
                || error.contains("too_hot"));
        if is_thermal_preemption && world.snap.is_shaded(self.options.limits.sunlit_k) {
            self.heat_checked.retain(|(id, _)| id != goal_id);
        }
        // Thermal safety preemptions under auto_escape reset consecutive failure attempts ONLY
        // when the ship actually came nearer (>= 500 m) to its current step's destination (not for
        // retreating away from the goal), so multi-stop cooling across sunlit stretches resumes
        // while an unflyable order ends cleanly instead of looping forever.
        let active_dest = self
            .state
            .goals
            .iter()
            .find(|g| g.id == goal_id)
            .and_then(|g| g.steps().get(g.steps_done()))
            .and_then(|gk| match gk {
                GoalKind::DelegatedStep { step, .. } => match step.as_ref() {
                    Step::Flight(FlightTo::Point { point: p, .. })
                    | Step::Cast { point: Some(p), .. } => Some(*p),
                    _ => None,
                },
                _ => None,
            });
        let thermal_made_progress = is_thermal_preemption
            && match (world.snap.position, before.as_ref().and_then(|b| b.position), active_dest) {
                (Some(now), Some(prev), Some(dest)) => {
                    norm(sub(dest, now)) + 500.0 <= norm(sub(dest, prev))
                }
                (Some(now), Some(prev), None) => norm(sub(now, prev)) >= 500.0,
                _ => false,
            };
        let attempts = if thermal_made_progress {
            1
        } else {
            before.as_ref().map_or(1, |last| last.attempts + 1)
        };
        let failure = GoalFailure {
            attempts,
            started_ms,
            error: error.to_owned(),
            changes: self.signals.changes.load(Ordering::Acquire),
            position: world.snap.position,
        };
        let repeats = before.is_some_and(|last| failure.repeats(&last));
        self.failures.insert(goal_id.to_owned(), failure);
        self.options.log_decision("goal_error", json!({"goal_id": goal_id, "attempt": attempts, "error": error}));

        let tells_of = |texts: &[&str]| texts.iter().any(|text| error.contains(text));
        let is_short_of_fuel = tells_of(&[BINGO_FUEL]);
        let is_blocked_bingo = goal_id == "bingo-home"
            && tells_of(&["no_way_round", "no path", "cannot move"]);
        if is_blocked_bingo {
            self.options.log_decision(
                "bingo_home_blocked",
                json!({"goal_id": goal_id, "error": error}),
            );
        }
        let repeated_laid_miss =
            attempts >= 2 && error.contains("missed: the ship came down elsewhere");
        let is_fatal = is_short_of_fuel
            || is_blocked_bingo
            || repeated_laid_miss
            || tells_of(&[
                "invalid_params",
                "-32602",
                "refuel loaded 0 kg across",
                "cast destination unreachable",
                "cast split refused",
                "cast quote refused",
                crate::exec::laid_cast::LAID_CAST_TORCH_REACH_PREFIX,
                "RefuseReachCistern",
                "hidden base cast refused:",
                "stayed in system ",
                "would stay inside the current ",
                "requires 3 spare Cast Torches",
                "below min_chance ",
                "yielded 0 wanted stock after ",
                // (the ship's shield is up)
                "held_still",
                "no harvestable",
                crate::exec::harvest::RAIDERS_STAY,
                "no hold has room for another unit of ",
                "go_home requires home_system_id",
                "go_home could not find a Stargate route",
                "and travel covers ",
                UNMET,
                NO_TARGET,
                NO_SHIP,
                REFUSED_SHIP,
                CAUGHT_BY_OTHERS,
                LEFT_BEHIND,
                "kite_drill with pilot refused",
                "create_crown refused:",
                "crown_shell refused:",
                "outcome_unknown:",
                crate::plan::CAST_EQUIPMENT_REFUSED_PREFIX,
                crate::exec::craft::CRAFT_SHORTAGES_PREFIX,
                crate::exec::craft::CRAFT_OUTPUT_TOO_LARGE_PREFIX,
                crate::exec::craft::CRAFT_LEAVE_SHORT_PREFIX,
                "CreationCargoNoContainer",
                "can_put failed:",
                "too_hot:",
                "refusing to raise Displacement Shield",
                "is the current solar system",
                "no cargo container aboard accepts",
                "has no cargo container that accepts",
                "changed ship",
                crate::exec::dock::REFUSED_TO_LEAVE,
                crate::exec::dock::CANT_BOARD_NO_HATCH,
                "no assembly ",
                "no ship_item_id ",
                "could not locate ball_id",
                "is no longer in list_ships",
            ]);
        if !is_fatal && !repeats && attempts < MAX_GOAL_CONSECUTIVE_FAILURES {
            self.operations.retry(goal_id, error, attempts);
            return self.options.say(&format!("{goal_id}: this did not work and is tried again: {error}"));
        }
        if leave_lookout(&mut self.state.goals, goal_id, error, &self.options) {
            self.failures.remove(goal_id);
            return self.save();
        }

        let way_home = |goals: &[ActiveGoal]| goals.iter().find(|goal| goal.id == goal_id)?.way_home();
        let home = way_home(&self.state.goals);
        let system = world.snap.solar_system_id;
        let comes_back = book_round(&mut self.state, goal_id, Err(error), started_ms, system, &self.options);
        let what = match home {
            Some(_) => "not_home",
            None if comes_back => "round_ended_early",
            None => "goal_failed",
        };
        self.status.last_event = Some(format!("{what}: {goal_id}: {error}"));
        self.failures.remove(goal_id);
        let mut dropped_shield_on_failure = false;
        let mut dropped_script_id: Option<String> = None;
        if !comes_back && let Some(at) = self.state.goals.iter().position(|goal| goal.id == goal_id) {
            self.operations.fail(goal_id, error);
            let dropped = self.state.goals.remove(at);
            dropped_shield_on_failure = dropped.shield_on_failure;
            dropped_script_id = dropped.script_id.clone();
            if let Some(outcome) = &mut self.outcome {
                outcome.give_up(&dropped, error);
            }
            self.state.remember_failed_with_detail(dropped, error, detail.clone());
        }
        self.save();
        if way_home(&self.state.goals).is_some() {
            return;
        }
        let reason_code = crate::script_ipc::classify_reason(error);
        let mut payload = json!({
            "goal_id": goal_id,
            "attempts": attempts,
            "fatal_invalid_params": is_fatal,
            "same_failure_again": repeats,
            "reason": reason_code,
            "error": error,
        });
        if let Some(detail) = detail {
            payload["detail"] = detail;
        }
        if let Some(home) = home {
            payload["distance_m"] = json!(world.snap.position.map(|here| norm(sub(home, here)).round()));
            self.options.say(&format!("{goal_id}: the ship did not get home: {error}"));
        }
        if home.is_some() || !comes_back {
            if what == "goal_failed"
                && let Some(sid) = dropped_script_id
            {
                self.state.pending_script_failures.insert(
                    sid,
                    crate::arbiter::PendingScriptFailure {
                        goal_id: goal_id.to_owned(),
                        reason: reason_code.to_owned(),
                        error: error.to_owned(),
                        payload: payload.clone(),
                        claim_epoch: self.state.claim_epoch,
                        recorded_ms: now_ms(),
                    },
                );
                self.save();
            } else {
                self.options.log_decision(what, payload.clone());
                self.tell_hooks(what, &payload);
            }
        }
        if self.daemon.is_none() {
            return;
        }
        if is_short_of_fuel {
            self.tell_hooks("bingo_fuel", &payload);
            self.queue_way_home(goal_id, error);
        }
        let failed_resupply = if goal_id == FuelMaterialKind::Electrolysis.goal_id() {
            Some(FuelMaterialKind::Electrolysis)
        } else if goal_id == FuelMaterialKind::Combustible.goal_id() {
            Some(FuelMaterialKind::Combustible)
        } else {
            None
        };
        if let Some(kind) = failed_resupply {
            self.ship.fuel.resupply_failed_at[Self::resupply_backoff_idx(kind)] = Some(Instant::now());
            if let Some(headroom) = self.fuel_headroom(&world.snap) {
                let target_kg = self
                    .options
                    .overlay
                    .fuel
                    .effective_reserve_kg()
                    .max(self.options.overlay.fuel.effective_keep_ready_kg().unwrap_or(0.0))
                    .max(headroom.bingo_floor_kg);
                let dedup_key = format!("{}:resupply_failed", kind.as_str());
                let reason = format!("can't get fuel: {} resupply failed: {error}", kind.as_str());
                self.emit_fuel_unsolved(&headroom, target_kg, Some(kind), None, dedup_key, reason);
            }
        }
        let shield_is_down_or_unknown = self
            .polls
            .cached_abilities()
            .is_none_or(|ab| shield::has_shield(ab) && !shield::is_up(ab));
        if !comes_back && dropped_shield_on_failure && shield_is_down_or_unknown {
            let why = format!("post-failure shield raise ({goal_id})");
            self.set_raise_shield(why);
            self.options.log_decision(
                "shield_after_failure",
                json!({
                    "goal_id": goal_id,
                    "shield_on_failure": true,
                    "error": error,
                }),
            );
            self.options.say(&format!(
                "{goal_id}: raising Displacement Shield after mission failure"
            ));
        }
        if !world.snap.is_shaded(self.options.limits.sunlit_k) {
            let prefer_shield_over_shade =
                self.state.raise_shield.is_some() && world.snap.external_k < world.snap.overheat_at_k;
            if !prefer_shield_over_shade {
                self.seek_shade = Some(format!("post-failure shade seek ({goal_id})"));
            }
            if self.state.goals.is_empty()
                && world.snap.in_space
                && !world.ws.docked
                && world.snap.external_k >= world.snap.overheat_at_k
            {
                self.escape.leave_sunlight = true;
            }
        }
    }

    /// Sends the ship home, in the way that the overlay's fuel policy names, because `goal_id` lacks the fuel to go on.
    fn queue_way_home(&mut self, goal_id: &str, error: &str) {
        let policy = &self.options.overlay.fuel;
        if self.state.goals.iter().any(|goal| goal.id == "bingo-home") {
            return;
        }
        if let Some(prev) = self.failures.get("bingo-home")
            && (prev.error.contains("no_way_round")
                || prev.error.contains("no path")
                || prev.error.contains("cannot move"))
        {
            let same_spot = match (prev.position, self.ship.place) {
                (Some(a), Some(b)) => {
                    let dx = a[0] - b[0];
                    let dy = a[1] - b[1];
                    let dz = a[2] - b[2];
                    (dx * dx + dy * dy + dz * dz).sqrt() < 500.0
                }
                _ => true,
            };
            if same_spot {
                return;
            }
        }
        let (way, sha, steps, what) = if policy.uses_route_home() {
            let step = Step::Flight(FlightTo::Home {
                system_id: None,
                system_name: None,
                point: None,
                refuel: true,
                shade: true,
            });
            let note = Some("route-aware bingo-fuel return home".into());
            let what = json!({
                "triggered_by_goal": goal_id,
                "mode": "route",
                "home_system_id": policy.home_system_id,
                "home_system_name": policy.home_system_name,
                "home_point": policy.home_point,
                "error": error,
            });
            let steps = vec![MissionStep { step, note, risk: RiskOverrides::default() }];
            ("route".to_owned(), "route".to_owned(), steps, what)
        } else {
            let path = policy.home_mission.clone().unwrap_or_default();
            let mission = match policy.load_home_mission() {
                Ok(Some(mission)) => mission,
                Ok(None) => return,
                Err(refused) => {
                    let what = json!({"home_mission": path, "error": format!("{refused:#}")});
                    return self.options.log_decision("bingo_home_error", what);
                }
            };
            let sha = mission_sha256(&mission).unwrap_or_default();
            let what = json!({"triggered_by_goal": goal_id, "home_mission": path, "error": error});
            (path, sha, mission.steps_with_system(), what)
        };
        let Some(goal) = mission_to_active_goal("bingo-home", 1, &sha, &steps) else { return };
        self.state.goals.push(goal);
        self.state.goals.sort_by_key(|goal| goal.priority);
        self.save();
        self.status.last_event = Some(format!("bingo_home_queued: {way}"));
        self.options.log_decision("bingo_home_queued", what);
    }

    /// Waits for the next tick, or for an event that calls for one at once.
    /// Waits for the next tick, and while fight-back shoots at a ship, looks at it meanwhile on a connection of its own.
    async fn wait_until(&mut self, tick_ends: Instant) {
        let mut leap = self.ship.leap.take();
        let flees = leap.as_ref().is_some_and(LeapUnderWay::flees);
        let fights = self.options.fight_track.watched().is_some();
        if !fights {
            self.fight_link = None;
        } else if self.fight_link.is_none() {
            self.fight_link = self.client.beside().await.ok();
        }
        self.take_helm(leap.is_some()).await;
        let earliest_script_wake = self
            .script_wake_budget
            .earliest_for_next_order()
            .min(tick_ends);
        let look = loop {
            let fight = self.fight_link.as_mut().map(|link| (&*self.options.fight_track, link));
            let helm = self.fight_helm.as_mut().map(|(_, helm, link)| (helm, link));
            let claim_holder = self.state.script_claim.as_ref().map(|c| c.script_id.as_str());
            let script_wake = self
                .script_ipc
                .as_ref()
                .map(|ipc| (ipc, claim_holder, earliest_script_wake));
            let look = wait_for_tick(
                tick_ends,
                leap,
                fight,
                helm,
                &self.signals,
                script_wake,
                self.client,
                &self.options,
            )
            .await;
            if look.state_only_ipc {
                leap = look.ongoing;
                self.service_state_only_script_ipc();
                let new_holder = self.state.script_claim.as_ref().map(|c| c.script_id.as_str());
                let actionable_ready = self.script_ipc.as_ref().is_some_and(|ipc| {
                    Instant::now() >= earliest_script_wake && ipc.peek_wake(new_holder).0
                });
                if actionable_ready || Instant::now() >= tick_ends {
                    break LeapLook {
                        ongoing: leap,
                        refused: false,
                        blocked: false,
                        blocked_line: None,
                        permanent_refusal: false,
                        state_only_ipc: false,
                        script_order_wake: actionable_ready && Instant::now() < tick_ends,
                    };
                }
                continue;
            }
            break look;
        };
        self.woke_early_for_script = look.script_order_wake;
        self.ship.leap = look.ongoing;
        if look.permanent_refusal {
            self.ship.fitted.leap_id = None;
            self.polls.invalidate_modules();
            self.polls.forget_abilities();
            self.escape.note_leap_unavailable(now_ms());
        } else if look.refused {
            self.escape.note_leap_refused(now_ms());
        } else {
            if look.blocked {
                self.escape.note_shade_leap_blocked_at(now_ms(), look.blocked_line);
            } else if self.ship.leap.is_none() {
                self.escape.note_leap_usable();
            }
            self.escape.has_fled |= flees && self.ship.leap.is_none();
        }
    }

    /// Takes the helm for the moves that fire-back asked for at this tick, where no Leap of the daemon's flies, and lets go
    /// of it once fire-back no longer asks. Moves that the helm cannot fly leave the rest of the fight to the rules without
    /// moves.
    async fn take_helm(&mut self, leaps: bool) {
        let Some((_, moves)) = self.options.fight_track.take_moves().filter(|_| !leaps) else {
            return self.release_helm(leaps).await;
        };
        if self.fight_helm.as_ref().is_some_and(|(flown, ..)| *flown == moves) {
            return;
        }
        self.release_helm(false).await;
        let helm = match helm::strategy(&moves.lines) {
            Ok(_) if self.fight_link.is_none() => Err(anyhow::anyhow!("the helm sees by fire-back's looks, which have no connection")),
            Ok(strategy) => helm_of(self.client, strategy, moves.reach_m).await,
            Err(err) => Err(err),
        };
        let helm = match helm {
            Ok(helm) => self.client.beside().await.map(|link| (helm, link)).map_err(|err| err.context("the helm needs a connection of its own")),
            Err(err) => Err(err),
        };
        match helm {
            Ok((helm, link)) => self.fight_helm = Some((moves, helm, link)),
            Err(err) => {
                // The fight goes on by the rules without moves.
                if let Some((_, _, refused)) = &mut self.fight_draw {
                    *refused = true;
                }
                let refused = json!({"strategy": moves.name, "moves": moves.lines, "error": format!("{err:#}")});
                self.options.log_decision("fight_moves_refused", refused);
            }
        }
    }

    /// Logs what of `policy`'s strategies and moves its load left out, as the ship cannot fly it.
    fn log_left_out(&self, policy: &DuelPolicy) {
        if !policy.refused_strategies.is_empty() || !policy.refused_moves.is_empty() {
            let left_out = json!({"strategies": policy.refused_strategies, "pilots": policy.refused_moves});
            self.options.log_decision("duel_moves_refused", left_out);
        }
    }

    /// Lets go of the helm of a fight by a pilot's strategy before anything else flies the ship, once the escape no longer
    /// fights by it, so that what flies it next finds the keys at rest. Its Leap stays on where the escape flies by one.
    async fn free_ship_for_escape(&mut self, tick: &Tick) {
        if self.fight_helm.is_none() {
            return;
        }
        let ordered = |is: fn(&ShipCommand) -> bool| tick.orders.iter().any(|order| order.goal_id == "P0:safety" && is(&order.command));
        if ordered(|command| matches!(command, ShipCommand::EngageTarget { .. })) && fight_moves(&tick.world).is_some() {
            return;
        }
        let keeps_leap = ordered(|command| matches!(command, ShipCommand::FlyToPoint { activate_leap: true, .. }));
        self.release_helm(keeps_leap).await;
    }

    /// Lets go of the helm of a fight, and logs how the ship moved by it round each attacker.
    async fn release_helm(&mut self, keeps_leap: bool) {
        let Some((moves, mut helm, mut link)) = self.fight_helm.take() else {
            return;
        };
        helm.release(&mut link, keeps_leap).await;
        for mut record in std::mem::take(&mut helm.records) {
            record["strategy"] = json!(moves.name);
            self.options.log_decision("fight_moved", record);
        }
    }
}

/// A number from 0 to 1 that nobody can foretell.
fn roll() -> f64 {
    let mut bytes = [0u8; 8];
    getrandom::getrandom(&mut bytes).expect("the system gives random bytes");
    (u64::from_le_bytes(bytes) >> 11) as f64 / (1_u64 << 53) as f64
}

/// Waits for the next event, at most until `tick_ends`. A Leap under way gets its looks on time
/// meanwhile, and the wait ends when it is over. While fight-back watches a ship, it looks at it as well, on a
/// connection of its own, and the `helm` of a fight by a strategy steers by each look and gives its orders on another. It
/// lets go of its Leap in time for a gun that may fire at the next tick.
/// How often `wait_for_tick` checks the script IPC spool so new script orders and state-only
/// requests wake the daemon without waiting out the full 1 s tick.
const SCRIPT_IPC_POLL: Duration = Duration::from_millis(25);

/// Conservative request-token estimator for early script wakeups against Ghost Protocol's
/// ~20 req/s sustained / 40 burst per-connection rate limit. Lets short bursts wake immediately
/// while burst headroom exists, then paces sustained bursts at <= 19.5 req/s so long script runs
/// never overrun the bridge rate limit.
struct ScriptWakeBudget {
    room: f64,
    at: Instant,
    next_observe_extra: f64,
}

impl ScriptWakeBudget {
    const BURST: f64 = 38.0;
    const REFILL_PER_S: f64 = 19.5;
    /// Core 4-call `read_live_tick_batch` bills `calls.len() + 1 = 5` tokens on Ghost Protocol.
    const BASE_OBSERVE_COST: f64 = 5.0;
    const BASE_ORDER_COST: f64 = 1.0;

    fn new() -> Self {
        Self { room: Self::BURST, at: Instant::now(), next_observe_extra: 0.0 }
    }

    fn refill(&mut self, now: Instant) {
        let dt = now.saturating_duration_since(self.at).as_secs_f64();
        self.room = (self.room + dt * Self::REFILL_PER_S).min(Self::BURST);
        self.at = now;
    }

    fn charge(&mut self, tokens: f64) {
        let now = Instant::now();
        self.refill(now);
        self.room -= tokens;
    }

    fn note_cache_reset(&mut self, extra_tokens: f64) {
        self.next_observe_extra = self.next_observe_extra.max(extra_tokens);
    }

    fn take_observe_extra(&mut self) -> f64 {
        std::mem::take(&mut self.next_observe_extra)
    }

    fn earliest_for_next_order(&mut self) -> Instant {
        let now = Instant::now();
        self.refill(now);
        let need = Self::BASE_OBSERVE_COST + Self::BASE_ORDER_COST + self.next_observe_extra;
        if self.room >= need {
            now
        } else {
            now + Duration::from_secs_f64((need - self.room) / Self::REFILL_PER_S)
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn wait_for_tick(
    tick_ends: Instant,
    mut leap_leg: Option<LeapUnderWay>,
    mut fight: Option<(&FightTrack, &mut impl GhostClient)>,
    mut helm: Option<(&mut Helm, &mut impl GhostClient)>,
    signals: &EventSignals,
    script_wake: Option<(&crate::script_ipc::ScriptIpcPaths, Option<&str>, Instant)>,
    client: &mut impl GhostClient,
    options: &RunOptions,
) -> LeapLook {
    // Whether the target was within the guns' reach at the last look, which holds back the Leaps for them.
    let mut in_reach = true;
    let check_script_wake = || -> (bool, bool) {
        let Some((ipc, holder, earliest)) = script_wake else {
            return (false, false);
        };
        let (actionable, state_only) = ipc.peek_wake(holder);
        (actionable && Instant::now() >= earliest, state_only)
    };
    loop {
        let (actionable_wake, state_only_wake) = check_script_wake();
        if actionable_wake || state_only_wake {
            return LeapLook {
                ongoing: leap_leg,
                refused: false,
                blocked: false,
                blocked_line: None,
                permanent_refusal: false,
                state_only_ipc: !actionable_wake,
                script_order_wake: actionable_wake && Instant::now() < tick_ends,
            };
        }
        let steers = helm.is_some();
        let fight_due = fight.as_ref().and_then(|(track, _)| track.next_look(steers));
        let leap_due = leap_leg.as_ref().map(|leap| leap.due);
        let holds_from = tick_ends - HOLDS_BEFORE_TICK;
        let holds_due = helm.as_ref().filter(|(helm, _)| helm.leaps() && holds_from > Instant::now()).map(|_| holds_from);
        let ipc_due = script_wake.map(|(_, _, earliest)| {
            let now = Instant::now();
            let poll_at = now + SCRIPT_IPC_POLL;
            if now < earliest { poll_at.min(earliest) } else { poll_at }
        });
        let due = [fight_due, leap_due, holds_due, ipc_due]
            .into_iter()
            .flatten()
            .fold(tick_ends, Instant::min);
        let woken = signals
            .wait_or_timeout(due.saturating_duration_since(Instant::now()))
            .await;
        if woken || Instant::now() >= tick_ends {
            return LeapLook {
                ongoing: leap_leg,
                refused: false,
                blocked: false,
                blocked_line: None,
                permanent_refusal: false,
                state_only_ipc: false,
                script_order_wake: false,
            };
        }
        let (actionable_wake, state_only_wake) = check_script_wake();
        if actionable_wake || state_only_wake {
            return LeapLook {
                ongoing: leap_leg,
                refused: false,
                blocked: false,
                blocked_line: None,
                permanent_refusal: false,
                state_only_ipc: !actionable_wake,
                script_order_wake: actionable_wake && Instant::now() < tick_ends,
            };
        }
        let is_due = |due: Option<Instant>| due.is_some_and(|due| due <= Instant::now());
        if let Some((track, link)) = fight.as_mut() {
            let seen = if is_due(fight_due) { track.look(&mut **link, steers).await } else { None };
            for slug in track.arrived() {
                options.log_decision("fight_slug", slug);
            }
            if let Some((helm, orders_link)) = helm.as_mut() {
                in_reach = seen.as_ref().map_or(in_reach, |(_, look, ..)| norm(look.to_target) <= helm.reach_m());
                helm.fires = in_reach && track.holds_leaps(tick_ends, HOLDS_BEFORE_TICK);
                match seen {
                    Some((ball_id, look, velocity, speed_mps)) => {
                        helm.target_velocity = velocity;
                        helm.target_speed_mps = speed_mps;
                        let orders = helm.steer(
                            &ball_id,
                            &look,
                            ESCAPE_LEAP_MIN_CAP_MJ,
                            options.limits.sightings.as_deref(),
                        );
                        helm.give(&mut **orders_link, orders).await;
                    }
                    None if helm.leaps() && (helm.fires || helm.is_blind()) => helm.drop_leap(&mut **orders_link).await,
                    None => {}
                }
            }
        }
        if is_due(leap_due)
            && let Some(leap) = leap_leg.take()
        {
            let look = leap.look(client, options).await;
            if look.ongoing.is_none() {
                return look;
            }
            leap_leg = look.ongoing;
        }
    }
}

/// Outcome of polling an active [`LeapUnderWay`].
struct LeapLook {
    ongoing: Option<LeapUnderWay>,
    /// True when an escape Leap ended without ever engaging (so the daemon falls back to cast).
    refused: bool,
    /// True when an escape Leap ended early because an obstacle stood in its path.
    blocked: bool,
    /// `(from, to)` line of the blocked shade Leap, when known.
    blocked_line: Option<(Vec3, Vec3)>,
    /// True when the refusal cannot clear on its own (e.g. `LeapNeedsBooster` / `no_booster`).
    permanent_refusal: bool,
    /// True when `wait_for_tick` returned early only to answer state-only script IPC (`Release`,
    /// `Heartbeat`, `Poll`) with zero game RPCs before continuing the tick wait.
    state_only_ipc: bool,
    /// True when `wait_for_tick` ended early for an actionable script order before `tick_ends`.
    script_order_wake: bool,
}

fn is_permanent_leap_refusal(err: &anyhow::Error) -> bool {
    ghost_world::wire::is_permanent_leap_refusal(&format!("{err:#}"))
}

/// A Leap the daemon is flying.
struct LeapUnderWay {
    /// The goal it belongs to.
    goal_id: String,
    leg: LeapLeg,
    /// Whether the Leap has been let go of, and the ship only coasts.
    coasts: bool,
    /// When the leg wants its next look.
    due: Instant,
}

impl LeapUnderWay {
    /// Whether it takes the ship out of danger.
    fn flees(&self) -> bool {
        self.goal_id == "P0:safety"
    }

    /// Engages or releases the Leap when a look is due. Returns `ongoing: None` once the leg is over.
    async fn look(mut self, client: &mut impl GhostClient, options: &RunOptions) -> LeapLook {
        if Instant::now() < self.due {
            return LeapLook {
                ongoing: Some(self),
                refused: false,
                blocked: false,
                blocked_line: None,
                permanent_refusal: false,
                state_only_ipc: false,
                script_order_wake: false,
            };
        }
        let mut state = self.leg.look(client).await;
        if (matches!(&state, Ok(LegState::Refused(_))) || state.is_err())
            && options.has_pending_beam_stops()
        {
            options.drain_pending_beam_stops(client).await;
            state = self.leg.look(client).await;
        }
        self.coasts = matches!(state, Ok(LegState::Coasting(_)));
        match state {
            Ok(LegState::Flying(wait) | LegState::Coasting(wait)) => {
                self.due = Instant::now() + wait;
                LeapLook {
                    ongoing: Some(self),
                    refused: false,
                    blocked: false,
                    blocked_line: None,
                    permanent_refusal: false,
                    state_only_ipc: false,
                    script_order_wake: false,
                }
            }
            ended => {
                let permanent_refusal = matches!(
                    &ended,
                    Ok(LegState::Refused(err)) if is_permanent_leap_refusal(err)
                );
                if permanent_refusal
                    && let Some(mut kept) = client.kept()
                {
                    kept.leaps_trimmed = None;
                    kept.online_leaps = None;
                }
                if let Ok(LegState::Refused(err)) = &ended {
                    options.log_decision("leap_activate_error", json!({"error": format!("{err:#}")}));
                }
                let refused = ended.is_ok() && self.flees() && !self.leg.engaged();
                let blocked = ended.is_ok() && self.flees() && self.leg.blocked();
                let blocked_line = blocked
                    .then(|| self.leg.start_pos().map(|from| (from, self.leg.target_pos())))
                    .flatten();
                self.leg.release(client).await;
                LeapLook {
                    ongoing: None,
                    refused,
                    blocked,
                    blocked_line,
                    permanent_refusal,
                    state_only_ipc: false,
                    script_order_wake: false,
                }
            }
        }
    }
}

/// Stops the client from drawing the game world, which it does again each time it starts, and returns whether it has. The
/// log has a refusal, and the ship can be flown either way.
async fn stop_drawing(client: &mut impl GhostClient) -> bool {
    match client.call("get_render_off", json!({})).await {
        Ok(reply) if reply["render_off"] == false => client.call("set_render_off", json!({"on": true})).await.is_ok(),
        told => told.is_ok(),
    }
}

fn record_recent_contact_pos(entries: &mut Vec<(Vec3, Instant)>, pos: Vec3, now: Instant) {
    if !pos.iter().all(|c| c.is_finite()) {
        return;
    }
    if let Some((_, ts)) = entries.iter_mut().find(|(p, _)| norm(sub(*p, pos)) < 5_000.0) {
        *ts = now;
        return;
    }
    entries.push((pos, now));
    if entries.len() > 32 {
        entries.remove(0);
    }
}

fn record_recent_escape_occluder(
    entries: &mut Vec<(String, Instant)>,
    occluder_id: String,
    now: Instant,
) {
    if occluder_id.is_empty() {
        return;
    }
    if let Some((_, ts)) = entries.iter_mut().find(|(id, _)| *id == occluder_id) {
        *ts = now;
        return;
    }
    entries.push((occluder_id, now));
    if entries.len() > 16 {
        entries.remove(0);
    }
}

fn sync_recent_escape_points(state: &mut ArbiterState, memory: &crate::guard::EscapeMemory) {
    let mut pts = memory.recent();
    if pts.len() > 8 {
        let drop_n = pts.len() - 8;
        pts.drain(0..drop_n);
    }
    state.recent_escape_points = pts;
}

fn goal_pending_harvest_info(goal: &GoalKind) -> Option<(String, f64)> {
    match goal {
        GoalKind::DelegatedStep { step, .. } => match step.as_ref() {
            Step::Acquire { .. } => None,
            Step::Harvest {
                kind,
                search_range_m,
                ..
            } => Some((
                kind.clone(),
                search_range_m.unwrap_or(crate::exec::harvest::DEFAULT_HARVEST_SEARCH_RANGE_M),
            )),
            _ => None,
        },
        GoalKind::Sequence { steps, cursor } => {
            steps.get(*cursor).and_then(goal_pending_harvest_info)
        }
        _ => None,
    }
}

fn pending_foreground_harvest_info(goals: &[ActiveGoal]) -> Option<(String, f64)> {
    goals
        .iter()
        .filter(|g| !g.background)
        .find_map(|g| goal_pending_harvest_info(&g.goal))
}

/// Returns the `module_id` of a fitted `"Nest"` module from a `list_modules` response, preferring
/// an online Nest when more than one is fitted.
pub(crate) fn nest_module_id(modules: &Value) -> Option<Value> {
    let root = modules.get("result").unwrap_or(modules);
    let list = root["modules"].as_array()?;
    let is_nest = |m: &&Value| {
        m["type_name"]
            .as_str()
            .or_else(|| m["name"].as_str())
            .is_some_and(|name| name.eq_ignore_ascii_case("Nest"))
            && !m["module_id"].is_null()
    };
    list.iter()
        .find(|m| is_nest(m) && m["online"] == true)
        .or_else(|| list.iter().find(is_nest))
        .map(|m| m["module_id"].clone())
}

/// Collects deduplicated non-friend, non-tribe, non-NPC, non-empty-hull player ships on grid.
fn collect_strangers(snap: &SafetySnapshot) -> Vec<&crate::safety::NearbyShipSummary> {
    let mut seen: HashSet<&str> = HashSet::new();
    let mut out = Vec::new();
    for ship in snap.aggressors.iter().chain(&snap.all_players) {
        if ship.npc || ship.friend || ship.tribe_member || ship.empty_hull {
            continue;
        }
        if !ship.ball_id.is_empty() && !seen.insert(ship.ball_id.as_str()) {
            continue;
        }
        out.push(ship);
    }
    out
}

/// What a mission's own functions are told of the raiders in view, as `docs/missions.md` describes it.
fn raiders_told(snap: &SafetySnapshot, limits: &SafetyLimits, npc_fire_only: bool, must_escape: bool) -> Value {
    let raid = snap.raid_by(snap.npcs.iter().cloned(), limits);
    let stays = raid.death_chance_if_it_stays(&snap.as_target(limits), limits.raider_outlook_s);
    // (a distance that the game does not tell becomes null)
    let told = |ship: &crate::safety::NearbyShipSummary| json!({"type_name": ship.type_name, "distance_m": ship.distance_m});
    json!({
        "count": snap.npcs.len(),
        "under_fire": npc_fire_only && !snap.aggressors.is_empty(),
        "must_escape": must_escape,
        "death_chance_if_it_stays": stays,
        "death_chance_if_it_leaves": raid.death_chance,
        "ships": snap.npcs.iter().map(told).collect::<Vec<_>>(),
    })
}

/// The new Shell injuries that the safety chain's way out is forecast to cost, if it has one.
fn backup_injuries(chain: &ChainState) -> Option<f64> {
    match chain {
        ChainState::Open { plan, .. } => plan.as_ref().map(|plan| plan.outcome.new_shell_injuries),
        ChainState::Closed { best_backup, .. } => Some(best_backup.outcome.new_shell_injuries),
    }
}

/// Projects additional Shell injuries over `horizon_s` if the ship stays at its current external
/// temperature in sunlight without Thermal Salve immunity.
fn forecast_standing_shell_injuries(
    snap: &SafetySnapshot,
    cal: &SafetyCalibration,
    horizon_s: u32,
) -> f64 {
    if snap.heat_immune || snap.overheat_at_k <= 0.0 || snap.external_k <= snap.overheat_at_k {
        return 0.0;
    }
    let mut temp_k = snap.internal_k;
    let mut grace = snap.heat_grace.clamp(0.0, 1.0);
    let mut triggered = snap.heat_triggered;
    let drain_per_s = if cal.grace_drain_s > 0.0 {
        1.0 / cal.grace_drain_s
    } else {
        0.0
    };
    let mut injuries = 0.0;
    for _ in 0..horizon_s {
        temp_k = ghost_world::thermal::predict_temp_after(
            temp_k,
            snap.external_k,
            1.0,
            cal.tau_heat_default_s,
        );
        if temp_k >= snap.overheat_at_k {
            if triggered {
                injuries += cal.injury_rate_pts_per_s(temp_k, snap.overheat_at_k);
            } else {
                grace += cal.grace_fill_rate_per_s(temp_k, snap.overheat_at_k);
                if grace >= 1.0 {
                    grace = 1.0;
                    triggered = true;
                }
            }
        } else {
            grace = (grace - drain_per_s).max(0.0);
            if grace <= 0.0 {
                triggered = false;
            }
        }
    }
    injuries
}

#[cfg(test)]
pub(crate) mod tests;

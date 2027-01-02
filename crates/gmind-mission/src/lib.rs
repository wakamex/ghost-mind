//! Typed Ghost Protocol mission parser, linter, target resolver, safety check, and runner.

#![cfg_attr(test, allow(clippy::disallowed_methods))]

/// Package version combined with short git SHA when built from a git checkout (e.g. `0.2.1+9e41fc3`).
pub use gmind_spec::BUILD_VERSION;
/// Short git SHA at compile time (with `-dirty` suffix if tracked files were modified), or `"unknown"`.
pub use gmind_spec::GIT_SHA;
/// Rust target triple this binary was compiled for (e.g. `x86_64-pc-windows-msvc`).
pub use gmind_spec::BUILD_TARGET;

pub mod arbiter;
pub mod check_in;
pub mod daemon;
mod dry_run;
pub use gmind_spec::duel;
pub mod exec;
pub(crate) use gmind_spec::friends;
pub mod fuel;
mod fuel_print;
pub mod slug_print;
pub use gmind_spec::group_fire;
pub use gmind_nav::guard;
pub use gmind_combat::hunt_pack;
pub use gmind_spec::lint;
mod machines;
mod craft_goal;
mod operations;
#[cfg(test)]
#[allow(unused_imports)]
mod spec_tests;
pub use gmind_spec::mission;
pub use gmind_spec::overlay;
pub use gmind_spec::policy_fn;
pub use gmind_script::pack;
pub mod offline_plan;
pub use gmind_script::policy_eval;
pub mod plan;
pub use gmind_spec::raid;
mod refine;
pub use gmind_spec::spar;
pub use gmind_nav::resolve;
pub mod runner;
pub use gmind_spec::safety;
pub use gmind_script::script;
pub use gmind_spec::script_ipc;
#[doc(hidden)]
pub mod session;
pub use gmind_spec::shields;
pub use gmind_spec::sightings;
pub use gmind_spec::signature;
pub mod stack;
pub use gmind_spec::step;
pub mod telemetry;
mod under_way;
pub use gmind_spec::when;
pub mod wire_replay;

pub use arbiter::{
    ActiveGoal, ArbiterState, ArbiterWorld, CommandProposal, EscapeMode, EscapeTick, GoalKind,
    GoalTick, IndustryJobState, IndustrySlot, ResourceSlot, ShipCommand, arbitrate,
    mission_to_active_goal,
};
pub use daemon::{
    AutoUpdateConfig, AutoUpdateFetcher, CHARACTER_SHEET_POLL_INTERVAL, CONTROL_LOOP_HANG_TIMEOUT,
    CONTROL_LOOP_HUNG_EXIT_CODE, CharacterSheetTracker,
    DAEMON_ALREADY_RUNNING_EXIT_CODE, DAEMON_CONTROLLER_ID, DAEMON_LEASE_RENEW_S,
    DAEMON_LEASE_TTL_S, DEFAULT_AUTO_UPDATE_INTERVAL_S, DEFAULT_CLIENT_EXIT_AFTER_S,
    DEFAULT_CLIENT_EXIT_COOLDOWN_S, DEFAULT_DEADMAN_TIMEOUT_S, DaemonConfig, DaemonControl,
    DaemonHealth, DaemonInstanceLock, DaemonReport, DaemonStatus, EventSignals,
    HUNG_STEP_REASON,
    LEASE_HEARTBEAT_MAX_AGE, LIGHT_SECOND_M, LIGHT_YEAR_M, LeaseHeartbeat, MIN_AUTO_UPDATE_INTERVAL_S,
    PluginHook, ReconnectState, SWAP_RELAUNCH_EXIT_CODE, ShadowConfig, ShadowReport, StagedAutoUpdate,
    SwapOptions, SwapReport, auto_update_path, canonical_daemon_lock_dir, check_daemon_health,
    classify_skills_pipe_event, clear_control_file, daemon_game_lock_path, daemon_status_lock_held,
    daemon_status_lock_path,
    default_daemon_dir, execute_daemon_swap, extract_system_security, hand_back_requested,
    is_incoming_combat_hit,
    load_auto_update, park_requested, parse_combat_game_message, read_daemon_status,
    record_skipped_update, run_shadow_session, save_auto_update, spawn_detached_command,
    stop_requested, summarize_scan_signatures, swap_request_details, swap_request_full,
    swap_requested, verify_staged_binary, write_hand_back_request, write_park_request,
    write_stop_request, write_swap_request, write_swap_request_full, write_swap_request_with,
};
pub use duel::{
    CuttingLens, DEFAULT_LENS_RATIO_SPREAD, DEFAULT_RETREAT_HP_FRAC, DUEL_POLICY_SCHEMA,
    DuelAction, DuelAssessment, DuelPolicy, IN_FIGHT_HIT_WINDOW_S, InFightLensTracker,
    LensDistribution, LensGateOutcome, LensHitUpdate, LensModelConfig, PilotDuelPolicy,
    RangePolicyEntry, RecordedCombatHit, WhenAttacked, evaluate_duel_gate, fit_laser_base_hit,
    is_unknown_attacker_label, normalize_attacker_name, update_lens_from_hits,
};
pub use exec::ExecContext;
pub use exec::shell::SessionStateTracker;
pub use exec::gate::{StackManifestCache, evaluate_step_safety};
pub use exec::jump::most_casts;
pub use exec::dock::DropGoods;
pub use exec::wreck_fields::{
    DEFAULT_AVOID_RADIUS_M, DEFAULT_MAX_SCAN_M, DEFAULT_SAFE_STANDOFF_M, TOUR_CAST_FUEL_KG,
    WreckRoundPlan, WreckRoundPlanOptions, WreckRoundStop, cluster_lookouts, estimate_cast_hops,
    filter_wreck_fields, plan_wreck_tour, wreck_table_beside,
};
pub use exec::nav::{
    DEFAULT_DETOUR_HOOK_TIMEOUT, DetourQuery, DetourReply, ObstacleBall, Surroundings,
    WaypointDetourHook, leap_resume_cap_mj,
};
pub use exec::route::{
    PLAN_TIME as DETOUR_ROUTE_PLAN_TIME, collect_nearby_floating_balls_readonly,
    collect_surroundings_readonly,
};
pub use fuel::{
    DEFAULT_ESCAPE_CAST_RESERVE_KG, DEFAULT_HOME_RETURN_CASTS_AWAY,
    DEFAULT_HOME_RETURN_CASTS_IN_HOME, DEFAULT_PER_CAST_FUEL_KG,
    FIELD_FUEL_COMBUSTIBLE_KG_PER_RUN, FIELD_FUEL_MAX_RUNS_PER_JOB, FIELD_FUEL_OUTPUT_KG_PER_RUN,
    FIELD_FUEL_OXIDISER_PER_RUN, FUEL_HEADROOM_LOG_INTERVAL, FuelHeadroom, FuelPolicy,
    HOME_ARRIVAL_RADIUS_M, OXIDISER_ELECTROLYSIS_KG_PER_RUN, OXIDISER_MAX_RUNS_PER_JOB,
    OXIDISER_OUTPUT_UNITS_PER_RUN, PREEMPTIVE_PRINT_TRIGGER_FACTOR, PreemptivePrintAction,
    RECIPE_FIELD_FUEL_ID, RECIPE_OXIDISER_ID, check_bingo_fuel_for_cast, compute_fuel_headroom,
};
pub use slug_print::{
    RAILGUN_SLUG_NAME, RAILGUN_SLUG_TYPE_ID, RECIPE_PROJECTILE_ID, RECIPE_PROPELLANT_GRAIN_ID,
    RECIPE_RAILGUN_SLUG_ID, RECIPE_ROUND_CHARGE_SLUG_ID, RECIPE_STRUCTURAL_PLATE_ID,
    SLUGS_PER_R287_RUN, SlugCount, SlugPolicy, count_slugs_aboard,
};
pub use ghost_world;
pub use guard::{
    COLD_SPACE_CAST_DIST_M, EscapeMemory, FCU_LEAP_CLEAR_RANGE_M, LASER_KILL_RANGE_M, MAX_ESCAPE_LEAP_M,
    MAX_UNPROVEN_HEAT_SHADE_M, MIN_AWAY_ESCAPE_REPEAT_M, MIN_COLD_ESCAPE_REPEAT_M, cast_away,
    cast_to_cold_space, close_armed_attacker_needs_leap_first,
    cold_space_cast_candidates, ensure_leap_reachable, evaluate_guard_chain,
    open_range_escape_point, point_within_a_leap, shade_within_a_leap,
    should_cast_out_of_heat, vary_away_escape_point,
};
pub use lint::{
    Diagnostic, LintOptions, LintReport, Severity, lint_live_order_steps, lint_mission,
    lint_single_order, lint_steps, single_step_mission_json,
};
pub use mission::{
    Mission, MissionDiff, Requirements, derive_mission_permissions, diff_missions, explain_mission,
    format_mission_diff, mission_sha256, parse_kept_mission_file, parse_mission_doc_file, parse_mission_doc_str, printable,
    step_required_scopes, verify_safe_ascii,
};
pub use overlay::{
    AvoidZone, CastCapability, DEFAULT_ARMED_UNKNOWN_RADIUS_M, DEFAULT_FETCH_INTERVAL_S,
    DEFAULT_OPPORTUNIST_PARKED_RADIUS_M, FetchEntry, LocalOverlay, MIN_FETCH_INTERVAL_S,
    NEVER_ATTACK_FILE, PilotProfile, PilotThreatAction, PilotThreatTier, default_atlas_path,
    default_overlay_path, edit_overlay_at, landmarks_path_beside, load_default_atlas,
    load_default_overlay, load_never_attack_file, load_overlay_from, lock_overlay_file,
    parse_never_attack_json, resolve_overlay_relative, save_overlay_to, starter_overlay_toml,
};
pub use pack::{
    PackImportReport, PackMissionEntry, default_missions_dir, derive_pack_name, import_pack,
    is_git_source, list_pack_missions, resolve_mission_path, sanitize_pack_name,
};
pub use offline_plan::{
    LogSnapshotClient, OfflineLegSummary, OfflinePlanReport, OfflineShipSummary,
    format_offline_plan_report, plan_from_log,
};
pub use plan::{
    ExecutionPlan, MAX_APPLY_DRIFT_M, PlanDiff, StepPlanDiff, apply_plan, build_plan,
    check_mission_survivability, diff_plans, format_plan_diff, order_steps_from_steps,
};
pub use resolve::{
    ResolvedAbility, ResolvedAssembly, ResolvedGate, ResolvedModule, ResolvedTarget, ShadeGeometry,
    anti_sun_point, ball_id_json_value, compute_anti_sun_shade_point, resolve_ability,
    resolve_assembly, resolve_mining_module, resolve_module, resolve_stargate, resolve_target,
};
pub use runner::{FailedMission, RunOptions, RunReport, StepOutcome, run_missions};
pub use safety::{
    CRAFT_CLEAR_M, CRAFT_PARKED_SHADE_CLEAR_M, CRAFT_PARKED_SPEED_MPS, CRAFT_VERIFIED_SHADE_K,
    LiveTickExtras, NearbyShipSummary, PARKED_OK_CLOSE_FLOOR_M, SafetyLimits, SafetySnapshot,
    SafetyVerdict, StaggeredPollCache, build_live_world_state,
    build_live_world_state_from_tick, certify_jump_live, certify_start_mining_live,
    craft_player_hold, craft_player_hold_with_limits, ensure_certified, evaluate_backup_decision,
    evaluate_preflight, player_refusal_reason, read_live_tick_batch, read_safety_snapshot,
};
pub use script::{
    DEFAULT_HEARTBEAT_INTERVAL, DEFAULT_IPC_TIMEOUT, DEFAULT_MAX_MEMORY_BYTES,
    DEFAULT_MAX_RECURSION_DEPTH, DEFAULT_MAX_TURN_DURATION, DEFAULT_POLL_INTERVAL, FlyOptions,
    HeartbeatStatus, LocalDaemonTransport, SEE_TOPICS, SafePointStatus, ScriptReport,
    ScriptRunConfig, ScriptTransport, StuckOutcome, check_script_syntax, lint_script,
    load_script_or_json,
    run_script, validate_step_call,
};
pub use script_ipc::{
    CLAIM_LAPSE_MS, ClaimMode, IpcEnvelope, MAX_PRUNED_ORDER_IDS, MAX_STORED_OUTCOMES,
    OrderOutcome, OrderState, REASON_CODES, SCRIPT_IPC_DIR, ScriptClaim, ScriptIpcPaths,
    ScriptRequest, ScriptResponse, classify_reason, record_outcome, record_outcome_tracked,
    remember_evicted,
};
pub use session::run_arbiter_daemon_session;
pub use shields::{
    MAX_SHIELD_AGE_MS, MAX_SHIELDS_FILE_BYTES, SHIELDS_FILE, SHIELDS_SCHEMA, ShieldEntry,
    ShieldFeed, ShieldReadingsFile, ShieldState, TargetShieldReading, parse_shield_readings,
};
pub use telemetry::{LogSink, LoggingClient};
pub use wire_replay::{
    FightReplayValidation, LensProgressionPoint, LiveWireProbeReport, PlayerVisit, WireBucket,
    WireProbeCheck, WireReplayConfig, WireReplayReport, WireSample, probe_live_wire_schema,
    replay_wire_logs,
};
pub use signature::{
    ALG_MLDSA44_ED25519, MISSION_SIG_CONTEXT, MissionSignature, OfficerEntry, OfficerKeypair,
    PeerEntry, PeerKind, SIG_BLOCK_END, SIG_BLOCK_START, ShutOut, TribeRoster, VerificationResult,
    build_officer_entry, compute_kid, default_roster_path, format_signature_block,
    load_default_roster, load_roster_from, parse_officer_snippet, save_roster_to,
    split_signed_mission_text, validate_officer_entry, verify_signed_mission_text,
};
pub use stack::{
    HotReloadEvent, MergedStep, NewMission, ResourceClaim, ResourceConflict, SavedWork, StackFile, StackFileEntry,
    StackProgress, StackedMission, StackedMissionSummary, StackedState, StepLane, add_to_stack, explain_stack,
    load_stack_file, load_stacked_missions_from_file, lock_stack_file, save_stack_file, take_off_stack, vet,
};
pub use step::{
    AssemblyTarget, MissionStep, ModuleTarget, Right, RiskOverrides, STEP_DOCS, ShipItemIdTarget, Step,
    StepDoc, StepResource, StepSpec, Target, WreckLookout, mission_json_schema, parse_mission_str,
    parse_mission_values,
};

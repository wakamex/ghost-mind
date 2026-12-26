//! Shared world geometry, shadow solver, thermal physics, Leap kinematics, safety certifier,
//! and decision snapshot replay for EVE Frontier Ghost Protocol tools.

pub mod atlas;
pub mod cast;
pub mod circle;
pub mod decision_replay;
pub mod flight;
pub mod hunter;
pub mod lead;
pub mod leap;
pub mod safety_filter;
pub mod shadow;
pub mod shapes;
pub mod steer;
pub mod strategy;
pub mod thermal;
pub mod track;
pub mod wire;

pub use atlas::{
    ATLAS_SCHEMA_VERSION, Atlas, AtlasLanding, AtlasShade, AtlasZone, SystemAtlas, WreckField, WreckVisit,
};
pub use cast::{
    CastProgress, CastQuote, CastQuoteVerdict, CastStatus, FCU_LEAP_CLEAR_RANGE_M, HOP_MIN_M,
    LASER_KILL_RANGE_M, MAX_UNPROVEN_HEAT_SHADE_M, StargatePromptSafety,
    cast_arrival_failure_reason, classify_stargate_jump_prompt,
    close_armed_attacker_needs_leap_first, evaluate_cast_quote, evaluate_hop_quote,
    hop_cast_plot_args, next_cast_action, parse_cast_quote, parse_cast_status, point_within_a_leap,
    shade_within_a_leap, should_cast_for_escape, should_cast_out_of_heat, sun_dogleg_waypoint,
    sun_in_cast_gabriel_sphere,
};
pub use circle::{Circle, CircleLook, CircleOrder, Friend};
pub use decision_replay::{
    DecisionSnapshot, FlipClass, ReplayFlip, ReplaySummary, SnapshotKind, ThermalAuditReport,
    audit_thermal_logs, replay_log_files, replay_snapshot,
};
pub use flight::{Flyer, Held, Keys, Moving};
pub use hunter::{Hunter, HunterLook, HunterOrder, HunterShip};
pub use lead::Course;
pub use leap::{
    DEFAULT_CAP_RECHARGE_MW, DEFAULT_ESCAPE_LEAP_DISTANCE_M, LeapLegKinematics, LeapShipParams,
    SunlitLegCost, cap_recharge_wait_s, escape_leap_cap_reserve_mj, estimate_leg_cost, leap_ramp,
    leap_hold_left_s, simulate_leap_leg,
};
pub use safety_filter::{
    BackupPrimitive, ChainState, DEFAULT_COVER_RADIUS_M, NearbyPlayer, PLAYER_KILL_ZONE_RADIUS_M,
    ProposedAction, RiskEnvelope, SafetyCalibration, SafetyContact, SafetyDecision, WorldState,
    chain, evaluate_safety_filter,
};
pub use shapes::{Hull, HullClass, Vec3, add, cross, dot, norm, normalize, scale, sub};
pub use thermal::{MAX_SAFE_LEAP_INTERNAL_K, SHADOW_TEMP_K, SHIP_CRITICAL_TEMP_K};
pub use wire::{AbilitiesSummary, FittedModulesSummary, parse_abilities, parse_fitted_modules};

//! Shared world geometry, shadow solver, thermal physics, Leap kinematics, safety certifier,
//! and decision snapshot replay for EVE Frontier Ghost Protocol tools.

pub mod atlas;
pub mod decision_replay;
pub mod leap;
pub mod safety_filter;
pub mod shadow;
pub mod shapes;
pub mod thermal;

pub use atlas::{
    ATLAS_SCHEMA_VERSION, Atlas, AtlasLanding, AtlasShade, AtlasZone, SystemAtlas,
};
pub use decision_replay::{
    DecisionSnapshot, FlipClass, ReplayFlip, ReplaySummary, SnapshotKind, ThermalAuditReport,
    audit_thermal_logs, replay_log_files, replay_snapshot,
};
pub use leap::{
    DEFAULT_CAP_RECHARGE_MW, DEFAULT_ESCAPE_LEAP_DISTANCE_M, LeapLegKinematics, LeapShipParams,
    SunlitLegCost, cap_recharge_wait_s, escape_leap_cap_reserve_mj, estimate_leg_cost, leap_ramp,
    simulate_leap_leg,
};
pub use safety_filter::{
    BackupPrimitive, ChainState, DEFAULT_COVER_RADIUS_M, NearbyPlayer, PLAYER_KILL_ZONE_RADIUS_M,
    ProposedAction, RiskEnvelope, SafetyCalibration, SafetyContact, SafetyDecision, WorldState,
    chain, evaluate_safety_filter,
};
pub use shapes::{Hull, HullClass, Vec3, add, cross, dot, norm, normalize, scale, sub};
pub use thermal::{MAX_SAFE_LEAP_INTERNAL_K, SHADOW_TEMP_K, SHIP_CRITICAL_TEMP_K};

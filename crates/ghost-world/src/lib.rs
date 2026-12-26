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

/// Atomically replaces `path` with `bytes` via a unique sibling temp file and rename.
/// Retries briefly on Windows sharing violations when another reader transiently holds `path` open.
pub fn atomic_write_file(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let stem = path.file_name().and_then(|name| name.to_str()).unwrap_or("file");
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_file_name(format!(".{stem}.{}.{seq}.tmp", std::process::id()));
    let write_res = (|| -> std::io::Result<()> {
        let mut file = std::fs::File::create(&tmp)?;
        file.write_all(bytes)?;
        file.flush()?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(err);
    }
    #[cfg(windows)]
    let rename_res = {
        let mut attempt = 0u8;
        loop {
            match std::fs::rename(&tmp, path) {
                Ok(()) => break Ok(()),
                Err(err) if err.kind() == std::io::ErrorKind::PermissionDenied && attempt < 5 => {
                    attempt += 1;
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                Err(err) => break Err(err),
            }
        }
    };
    #[cfg(not(windows))]
    let rename_res = std::fs::rename(&tmp, path);
    if let Err(err) = rename_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(err);
    }
    Ok(())
}

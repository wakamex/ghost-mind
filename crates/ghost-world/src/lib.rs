//! Shared world geometry, shadow solver, thermal physics, Leap kinematics, safety certifier,
//! and decision snapshot replay for EVE Frontier Ghost Protocol tools.

pub mod atlas;
pub mod cast;
pub mod chemistry;
pub mod circle;
pub mod decision_replay;
pub mod flight;
pub mod hunter;
pub mod lead;
pub mod leap;
pub mod rendezvous;
pub mod route_opt;
pub mod safety_filter;
pub mod scout;
pub mod shadow;
pub mod shapes;
pub mod ship_log;
pub mod steer;
pub mod strategy;
pub mod survivability;
pub mod thermal;
pub mod track;
pub mod wire;

pub use atlas::{
    ATLAS_SCHEMA_VERSION, Atlas, AtlasLanding, AtlasLandmark, AtlasShade, AtlasZone,
    LandmarksTable, SystemAtlas, SystemLandmarksEntry, WreckField, WreckVisit,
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
    SunlitLegCost, cap_recharge_wait_s, escape_leap_cap_reserve_mj, estimate_leg_cost,
    leap_hold_left_s, leap_ramp, simulate_leap_leg,
};
pub use route_opt::{
    FlightHop, FlightPlan, FlightPlanRequest, RoutePhysics, RouteState, plan_flight,
    plan_optimal_partial_dwell_chain,
};
pub use rendezvous::{Rendezvous, RendezvousLook, RendezvousOrder};
pub use safety_filter::{
    BackupPrimitive, ChainState, DEFAULT_COVER_RADIUS_M, NearbyPlayer, PLAYER_KILL_ZONE_RADIUS_M,
    PlannedFlightPath, ProposedAction, RiskEnvelope, SafetyCalibration, SafetyContact,
    SafetyDecision, WorldState, chain, evaluate_safety_filter,
};
pub use scout::{
    ClusterSweepPlan, DEFAULT_MIN_STANDOFF_M, MAX_DSCAN_HALF_ANGLE_DEG, MAX_DSCAN_RANGE_M,
    MAX_SINGLE_CONE_CLUSTER_RADIUS_M, MIN_DSCAN_HALF_ANGLE_DEG, SweepSite, SweepStop, SystemTour,
    TourLeg, plan_cluster_sweep, plan_graph_tour, plan_system_tour,
};
pub use shapes::{Hull, HullClass, Vec3, add, cross, dot, norm, normalize, scale, sub};
pub use survivability::{
    COLLISION_WARN_CLEARANCE_M, CheckPart, CheckVerdict, CollisionLookInput,
    DEFAULT_ENEMY_THREAT_RADIUS_M, DEFAULT_WAY_OUT_SHADE_RADIUS_M, EmergencyShellInput,
    EnemyContactInput, OrderStep, PartFinding, SURVIVABILITY_HOT_LEAP_FROM_M,
    SURVIVABILITY_LEAP_FROM_M, SURVIVABILITY_SHADE_RADIUS_M, SurvivabilityInput,
    SurvivabilityReport, evaluate_order_survivability, should_use_leap_for_leg, steps_from_json,
};
pub use thermal::{MAX_SAFE_LEAP_INTERNAL_K, SHADOW_TEMP_K, SHIP_CRITICAL_TEMP_K};
pub use wire::{AbilitiesSummary, FittedModulesSummary, parse_abilities, parse_fitted_modules};

/// Win32 `CREATE_NO_WINDOW` creation flag (`0x08000000`) preventing console-subsystem child
/// processes (such as `curl.exe`, `tar.exe`, or hooks) spawned from a console-less or detached
/// daemon on Windows from allocating a visible console window and stealing foreground focus.
pub const WINDOWS_CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Win32 `CREATE_NEW_PROCESS_GROUP` creation flag (`0x00000200`).
pub const WINDOWS_CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;

/// Configures `cmd` so background console-subsystem child processes on Windows do not flash a
/// console window or steal focus. No-op on non-Windows platforms.
pub fn hide_console_window(cmd: &mut std::process::Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(WINDOWS_CREATE_NO_WINDOW);
    }
    #[cfg(not(windows))]
    {
        let _ = cmd;
    }
}

/// Acquires an exclusive advisory lock on a sibling `<file_name>.lock` file beside `path`,
/// creating parent directories as needed. The lock is released when the returned `File` is
/// dropped.
pub fn lock_sibling_file(path: &std::path::Path) -> std::io::Result<std::fs::File> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let mut name = path
        .file_name()
        .map(std::ffi::OsStr::to_os_string)
        .unwrap_or_else(|| std::ffi::OsString::from("file"));
    name.push(".lock");
    let lock_path = path.with_file_name(name);
    let file = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(&lock_path)?;
    file.lock()?;
    Ok(file)
}

/// Attempts to acquire a non-blocking exclusive advisory lock on `lock_path`, creating parent
/// directories as needed. Returns `Ok(Some(file))` when acquired, or `Ok(None)` when another
/// process currently holds the lock.
pub fn try_lock_exclusive_file(lock_path: &std::path::Path) -> std::io::Result<Option<std::fs::File>> {
    if let Some(parent) = lock_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let file = std::fs::OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(lock_path)?;
    match file.try_lock() {
        Ok(()) => Ok(Some(file)),
        Err(std::fs::TryLockError::WouldBlock) => Ok(None),
        Err(std::fs::TryLockError::Error(err)) => Err(err),
    }
}

/// Writes `bytes` to a sibling temp file and renames it over `path`, retrying transient Windows
/// `PermissionDenied` sharing errors when a concurrent reader holds the old file open.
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

#[cfg(test)]
mod lock_tests {
    use super::*;

    #[test]
    fn sibling_lock_and_atomic_write_serialize_concurrent_updates() {
        let dir = std::env::temp_dir().join(format!("ghost-world-lock-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("nested").join("state.toml");
        atomic_write_file(&path, b"0").unwrap();
        let threads: Vec<_> = (0..6)
            .map(|_| {
                let p = path.clone();
                std::thread::spawn(move || {
                    for _ in 0..10 {
                        let _guard = lock_sibling_file(&p).unwrap();
                        let cur: u32 = std::fs::read_to_string(&p).unwrap().trim().parse().unwrap();
                        atomic_write_file(&p, (cur + 1).to_string().as_bytes()).unwrap();
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "60");
        assert!(path.with_file_name("state.toml.lock").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

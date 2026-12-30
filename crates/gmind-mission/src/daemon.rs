//! Long-running daemon mode with client reconnect backoff, live `stack.toml` hot-reload,
//! continuous idle safety-chain guard, clean `--stop` cancellation (aborting/skipping crafting
//! immediately), and external JSON plugin hooks so private repositories only supply missions and
//! intel/alarm overlays.

use crate::exec::nav::WaypointDetourHook;
use crate::exec::wreck_clock::{Exchange, WreckWatch};
use crate::overlay::{
    LocalOverlay, PilotThreatAction, default_atlas_path, load_overlay_from, overlay_written,
};
use crate::safety::{
    SafetyLimits, SafetySnapshot, StaggeredPollCache, build_live_world_state_from_tick, fight_so_far, hull_base,
    read_live_tick_batch,
};
use crate::telemetry::LogSink;
use anyhow::{Context, Result};
use ghost_world::atlas::Atlas;
use ghost_world::safety_filter::{ChainState, RiskEnvelope, SafetyCalibration, chain};
use ghost_world::shapes::{Vec3, norm, sub};
use gmind_client::{EventFeed, GhostClient};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};


mod control;
mod shadow;
mod signals;
mod swap;
#[cfg(test)]
mod tests;

pub use control::{
    AutoUpdateConfig, AutoUpdateFetcher, DAEMON_ALREADY_RUNNING_EXIT_CODE,
    DEFAULT_AUTO_UPDATE_INTERVAL_S, DaemonConfig, DaemonControl, DaemonHealth, DaemonInstanceLock,
    DaemonStatus, MIN_AUTO_UPDATE_INTERVAL_S, PluginHook, ReconnectState, SWAP_RELAUNCH_EXIT_CODE,
    StagedAutoUpdate, auto_update_path, canonical_daemon_lock_dir, check_daemon_health,
    clear_control_file, daemon_game_lock_path, daemon_status_lock_held, daemon_status_lock_path,
    default_daemon_dir, hand_back_requested, load_auto_update, park_requested, read_daemon_status, record_skipped_update, save_auto_update,
    spawn_detached_command, stop_requested, swap_request_details, swap_request_full, swap_requested,
    write_hand_back_request, write_park_request, write_stop_request, write_swap_request, write_swap_request_full,
    write_swap_request_with,
};
pub(crate) use control::{dispatch_hooks, write_daemon_status};
pub use shadow::{CharacterSheetTracker, ShadowConfig, ShadowReport, run_shadow_session};
pub(crate) use shadow::ContactTracker;
pub use signals::{
    EventSignals, GateJump, classify_skills_pipe_event, extract_system_security, is_incoming_combat_hit,
    parse_combat_game_message, summarize_scan_signatures,
};
pub(crate) use signals::{NeedsAnswers, OnlyWaits, cast_got_away, passive_cast};
pub use swap::{SwapOptions, SwapReport, execute_daemon_swap, verify_staged_binary};
pub(crate) use swap::spawn_detached_process;

#[allow(unused_imports)]
use control::*;
#[allow(unused_imports)]
use shadow::*;
#[allow(unused_imports)]
use signals::*;
#[allow(unused_imports)]
use swap::*;

/// A child session that stays healthy this long resets reconnect backoff and fast-failure counts.
pub const DAEMON_HEALTHY_AFTER: Duration = Duration::from_secs(15);
/// The daemon's name as a writer.
pub const DAEMON_CONTROLLER_ID: &str = "gmind-daemon";
/// Multi-pipe writer lease TTL (s) with 26 s stall margin on 4 s renew ticks.
pub const DAEMON_LEASE_TTL_S: u32 = 30;
/// Multi-pipe lease renewal cadence (s) using `MissedTickBehavior::Delay`.
pub const DAEMON_LEASE_RENEW_S: u64 = 4;
/// Maximum allowed age of the owner loop's heartbeat before the F Prime dead-man lease renewer
/// refuses to renew the writer lease (letting the 30 s lease expire cleanly on a real hang).
pub const LEASE_HEARTBEAT_MAX_AGE: Duration = Duration::from_secs(10);
/// Default silence threshold (seconds) before Pipe 2 proactively releases the writer lease and
/// triggers any configured dead-man fallback command so another guard can take over immediately.
pub const DEFAULT_DEADMAN_TIMEOUT_S: u64 = 20;
/// Default continuous disconnect window (seconds) before invoking `--on-client-exit CMD`.
pub const DEFAULT_CLIENT_EXIT_AFTER_S: u64 = 15;
/// Minimum cooldown (seconds) between repeated `--on-client-exit CMD` invocations.
pub const DEFAULT_CLIENT_EXIT_COOLDOWN_S: u64 = 120;
/// Cadence for passive `get_character_sheet` skills/memories snapshots in `watch.ndjson` (60 s).
pub const CHARACTER_SHEET_POLL_INTERVAL: Duration = Duration::from_secs(60);
/// Exact metres per light-second (speed of light in vacuum).
pub const LIGHT_SECOND_M: f64 = 299_792_458.0;
/// Exact metres per Julian light-year (`365.25 * 86400 * c`).
pub const LIGHT_YEAR_M: f64 = 9_460_730_472_580_800.0;

/// F Prime-style dead-man heartbeat shared between the owner loop and the Pipe 2 lease renewer.
/// Pipe 2 renews the writer lease ONLY while `is_alive(LEASE_HEARTBEAT_MAX_AGE)` is true.
/// When Pipe 2 has to re-claim after a client freeze (`control_required`), it sets `reclaimed`
/// so the owner loop re-observes live world state before emitting the next mutating command. When it cannot
/// keep the lease, it sets `lost`, which ends the session.
#[derive(Debug)]
pub struct LeaseHeartbeat {
    last_beat: Mutex<tokio::time::Instant>,
    reclaimed: AtomicBool,
    lost: AtomicBool,
}

impl Default for LeaseHeartbeat {
    fn default() -> Self {
        Self {
            last_beat: Mutex::new(tokio::time::Instant::now()),
            reclaimed: AtomicBool::new(false),
            lost: AtomicBool::new(false),
        }
    }
}

impl LeaseHeartbeat {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Records that the owner loop is running.
    pub fn beat(&self) {
        *self.last_beat.lock().expect("nothing panics while holding it") = tokio::time::Instant::now();
    }

    /// Runs `owner`, and beats each time that an answer of the game, an event or the end of a wait wakes it. So no step
    /// looks dead for being long, and a call that is never answered does.
    pub async fn beat_while<T>(&self, owner: impl Future<Output = T>) -> T {
        let mut owner = Box::pin(owner);
        std::future::poll_fn(|cx| {
            self.beat();
            owner.as_mut().poll(cx)
        })
        .await
    }

    /// Returns true if the owner loop has run within `max_age`.
    pub fn is_alive(&self, max_age: Duration) -> bool {
        self.last_beat.lock().expect("nothing panics while holding it").elapsed() <= max_age
    }

    /// Marks that Pipe 2 re-claimed the writer lease after `control_required` (Kleppmann fencing).
    pub fn mark_reclaimed(&self) {
        self.reclaimed.store(true, Ordering::Release);
    }

    /// Consumes the `reclaimed` flag so the owner loop forces a fresh observation tick.
    pub fn take_reclaimed(&self) -> bool {
        self.reclaimed.swap(false, Ordering::AcqRel)
    }

    /// Marks that Pipe 2 has given the lease away, that another writer has taken it, or that its connection is gone,
    /// without which it could renew none.
    pub fn mark_lost(&self) {
        self.lost.store(true, Ordering::Release);
    }

    pub fn is_lost(&self) -> bool {
        self.lost.load(Ordering::Acquire)
    }
}


fn wall_clock_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(not(test))]
pub(crate) fn now_ms() -> u64 {
    wall_clock_ms()
}

/// Moves with the clock of the test's runtime, which stands still but for what the test waits for. It starts in the
/// first hour of the day, because the log goes on in a new file at midnight, and some tests last for hours by this clock.
#[cfg(test)]
pub(crate) fn now_ms() -> u64 {
    use tokio::time::Instant;
    const HOUR_MS: u64 = 3_600_000;
    thread_local! {
        static START: (u64, Instant) = {
            let ms = wall_clock_ms();
            (ms - ms % (24 * HOUR_MS) + ms % HOUR_MS, Instant::now())
        };
    }
    START.with(|(ms, start)| ms + start.elapsed().as_millis() as u64)
}

/// Summary returned when a daemon session ends cleanly on `--stop` or `max_ticks`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DaemonReport {
    pub ticks: u64,
    pub guard_escapes: u64,
    pub stack_runs: u64,
    pub stopped_cleanly: bool,
    pub stop_reason: Option<String>,
    /// Optional non-zero exit code for supervised handoff (for example `SWAP_RELAUNCH_EXIT_CODE`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
}


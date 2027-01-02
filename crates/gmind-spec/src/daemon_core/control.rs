use super::*;

/// Reconnect backoff state machine (reused from the hardened supervisor contract: 1 s -> 2 s -> 5 s,
/// resetting once a connection stays up >= 15 s; environmental disconnects retry indefinitely).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReconnectState {
    pub consecutive_failures: u32,
    pub backoff_s: u64,
    pub reconnects: u64,
    pub disconnected_since_ms: Option<u64>,
    pub last_client_exit_ms: Option<u64>,
}

impl ReconnectState {
    /// Computes the next backoff duration (in seconds) after a disconnect or connection error.
    pub fn record_disconnect(&mut self, session_uptime: Duration) -> Duration {
        self.reconnects += 1;
        if session_uptime >= DAEMON_HEALTHY_AFTER {
            self.consecutive_failures = 0;
            self.backoff_s = 1;
            self.disconnected_since_ms = Some(now_ms());
        } else {
            self.consecutive_failures += 1;
            self.backoff_s = match self.backoff_s {
                0 => 1,
                1 => 2,
                _ => 5,
            };
            self.disconnected_since_ms.get_or_insert_with(now_ms);
        }
        Duration::from_secs(self.backoff_s)
    }

    /// Marks the daemon as connected so future disconnects start a fresh client-exit window.
    pub fn note_connected(&mut self) {
        self.disconnected_since_ms = None;
    }

    /// Returns `true` when the client pipe has been unavailable for at least `after` and the
    /// cooldown since the last `--on-client-exit` invocation has elapsed, recording `current_ms`.
    pub fn should_trigger_client_exit(
        &mut self,
        current_ms: u64,
        after: Duration,
        cooldown: Duration,
    ) -> bool {
        let since = *self.disconnected_since_ms.get_or_insert(current_ms);
        if current_ms.saturating_sub(since) < after.as_millis() as u64 {
            return false;
        }
        if let Some(last) = self.last_client_exit_ms
            && current_ms.saturating_sub(last) < cooldown.as_millis() as u64
        {
            return false;
        }
        self.last_client_exit_ms = Some(current_ms);
        true
    }

    pub fn reset(&mut self) {
        self.consecutive_failures = 0;
        self.backoff_s = 0;
        self.disconnected_since_ms = None;
    }
}

/// Exit code returned by `gmind daemon run` after a graceful `Swap` requested with
/// `--no-relaunch`, signalling an external supervisor (systemd, launchd, or wrapper loop) to
/// relaunch the already-replaced executable inside the same supervisor lifecycle.
pub const SWAP_RELAUNCH_EXIT_CODE: i32 = 75;
/// Exit code returned by `gmind daemon run` when another daemon already holds the instance lock
/// for the same status file or game client PID (so external supervisors do not spin-restart it).
pub const DAEMON_ALREADY_RUNNING_EXIT_CODE: i32 = 76;
/// Exit code returned when the daemon control loop stops turning past
/// [`CONTROL_LOOP_HANG_TIMEOUT`], so an external launcher starts a new daemon.
pub const CONTROL_LOOP_HUNG_EXIT_CODE: i32 = 77;
/// Maximum time the daemon control loop may go without turning before the heartbeat thread logs
/// the active step and computation, writes the hung step marker, and exits.
pub const CONTROL_LOOP_HANG_TIMEOUT: Duration = Duration::from_secs(30);
/// Failure reason recorded when a restarted daemon fails a step that hung the previous loop.
pub const HUNG_STEP_REASON: &str = "the daemon hung in this step";
/// Default check interval (seconds) for opt-in rolling automatic updates (`gmind update --edge --auto`).
pub const DEFAULT_AUTO_UPDATE_INTERVAL_S: u64 = 120;
/// Minimum allowed check interval (seconds) for automatic updates.
pub const MIN_AUTO_UPDATE_INTERVAL_S: u64 = 60;
/// Default GitHub repository for automatic updates.
const DEFAULT_AUTO_UPDATE_REPO: &str = "wakamex/ghost-mind";

fn default_auto_channel() -> String {
    "edge".to_owned()
}

fn default_auto_repo() -> String {
    DEFAULT_AUTO_UPDATE_REPO.to_owned()
}

fn default_auto_interval_s() -> u64 {
    DEFAULT_AUTO_UPDATE_INTERVAL_S
}

/// Persistent opt-in configuration and failed-build skip list for rolling daemon self-updates.
/// Stored beside `daemon.status.json` as `auto_update.json`. Absent or `enabled: false` disables
/// all automatic update checks (off by default).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutoUpdateConfig {
    pub enabled: bool,
    /// `"edge"` or `"stable"`.
    #[serde(default = "default_auto_channel")]
    pub channel: String,
    #[serde(default = "default_auto_repo")]
    pub repo: String,
    #[serde(default = "default_auto_interval_s")]
    pub interval_s: u64,
    /// When `true`, auto-update replaces the binary on disk and exits with
    /// [`SWAP_RELAUNCH_EXIT_CODE`] (75) instead of spawning a detached replacement process, so an
    /// external supervisor can relaunch the new binary inside its own lifecycle.
    #[serde(default, skip_serializing_if = "is_false")]
    pub no_relaunch: bool,
    /// Commit short SHAs or release tags whose binary failed to come up and must be skipped.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub skipped: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub updated_ms: Option<u64>,
}

impl Default for AutoUpdateConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            channel: default_auto_channel(),
            repo: default_auto_repo(),
            interval_s: default_auto_interval_s(),
            no_relaunch: false,
            skipped: Vec::new(),
            last_error: None,
            updated_ms: None,
        }
    }
}

fn is_false(v: &bool) -> bool {
    !*v
}

/// Verified update binary staged in a temporary directory, waiting for a safe rest moment to swap.
#[derive(Debug, Clone)]
pub struct StagedAutoUpdate {
    /// Short SHA (for edge) or release tag (for stable) used for skip tracking.
    pub id: String,
    /// Human-readable release/edge tag (for example `edge-abc1234` or `v0.6.0`).
    pub version: String,
    pub staged_exe: PathBuf,
    pub cleanup_dir: PathBuf,
}

type AutoUpdateFetchFn = dyn Fn(&AutoUpdateConfig) -> Result<Option<StagedAutoUpdate>> + Send + Sync;

/// Callback supplied by the CLI crate so the daemon checks/downloads updates off-thread without
/// coupling `gmind-mission` to GitHub release fetching.
#[derive(Clone)]
pub struct AutoUpdateFetcher(Arc<AutoUpdateFetchFn>);

impl AutoUpdateFetcher {
    pub fn new(
        f: impl Fn(&AutoUpdateConfig) -> Result<Option<StagedAutoUpdate>> + Send + Sync + 'static,
    ) -> Self {
        Self(Arc::new(f))
    }

    pub fn fetch(&self, cfg: &AutoUpdateConfig) -> Result<Option<StagedAutoUpdate>> {
        (self.0)(cfg)
    }
}

impl std::fmt::Debug for AutoUpdateFetcher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("AutoUpdateFetcher(..)")
    }
}

/// Path to `auto_update.json` beside a daemon's `status_file`.
pub fn auto_update_path(status_file: &Path) -> PathBuf {
    status_file.with_file_name("auto_update.json")
}

/// Loads `auto_update.json` beside `status_file` (`None` when missing or unreadable).
pub fn load_auto_update(status_file: &Path) -> Option<AutoUpdateConfig> {
    let raw = std::fs::read_to_string(auto_update_path(status_file)).ok()?;
    serde_json::from_str(&raw).ok()
}

/// Atomically writes `auto_update.json` beside `status_file`.
pub fn save_auto_update(status_file: &Path, cfg: &AutoUpdateConfig) -> Result<()> {
    let path = auto_update_path(status_file);
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let bytes = serde_json::to_vec_pretty(cfg)?;
    ghost_world::atomic_write_file(&path, &bytes)
        .with_context(|| format!("writing {}", path.display()))
}

/// Records a failed build identifier in `auto_update.json`'s `skipped` list so rolling updates do
/// not retry that broken build.
pub fn record_skipped_update(status_file: &Path, id: &str, error: &str) -> Result<()> {
    let mut cfg = load_auto_update(status_file).unwrap_or_default();
    if !id.is_empty() && !cfg.skipped.iter().any(|existing| existing == id) {
        cfg.skipped.push(id.to_owned());
    }
    cfg.last_error = Some(error.to_owned());
    cfg.updated_ms = Some(now_ms());
    save_auto_update(status_file, &cfg)
}

/// Control-file command written by `gmind daemon stop` / `swap` / `park` (or external supervisors).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum DaemonControl {
    Stop {
        #[serde(default)]
        reason: String,
        #[serde(default)]
        requested_ms: u64,
    },
    /// Graceful binary-swap handoff: waits until P0 safety chain is closed and no non-idempotent
    /// intent is in flight (and when `safe_only` is true, until the ship is at a safe boundary in
    /// shade, docked, or behind a raised Displacement Shield with fuel, with no in-flight order,
    /// cast, lock, weapon fire, dangerous raiders, or hostile/closing player in view), flushes
    /// `daemon_state.json` + telemetry, releases the lease, and exits 0 (or
    /// [`SWAP_RELAUNCH_EXIT_CODE`] 75 when `no_relaunch` is true). Any active mission stays saved
    /// in `daemon_state.json` and carries on in the new daemon.
    Swap {
        #[serde(default)]
        reason: String,
        #[serde(default)]
        requested_ms: u64,
        #[serde(default)]
        safe_only: bool,
        #[serde(default)]
        no_relaunch: bool,
    },
    /// Emergency park-now command: preempts all active missions, moves to the nearest certified
    /// shade, and holds stationary in shade until cleared or stopped.
    Park {
        #[serde(default)]
        reason: String,
        #[serde(default)]
        requested_ms: u64,
    },
    /// Explicit owner hand-back command: clears `owner_held` in `daemon_state.json` so remote
    /// scripts / co-pilots may fly the ship again after a manual takeover, ghub lease takeover,
    /// daemon stop, or owner stack mission.
    HandBack {
        #[serde(default)]
        reason: String,
        #[serde(default)]
        requested_ms: u64,
    },
}

/// Status snapshot written periodically by `gmind daemon run` and read by `gmind daemon status`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DaemonStatus {
    pub pid: u32,
    pub state: String,
    pub updated_ms: u64,
    pub ticks: u64,
    pub reconnects: u64,
    pub guard_escapes: u64,
    pub stack_runs: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_sha: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exe_path: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub launch_args: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_event: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solar_system_id: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub external_k: Option<f64>,
    /// Connected character name from the game registry, used to re-bind swaps and restarts to the
    /// same client when multiple game instances run on one machine.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub character_name: Option<String>,
    /// True when the ship is safely at rest (parked in shade, docked, or behind a raised
    /// Displacement Shield with speed < 1 m/s, no escape/cast/lock/aggressor, and no active flight order).
    #[serde(default)]
    pub at_rest: bool,
    /// Authoritative signal to external supervisors (such as `ghub`) whether restarting/swapping
    /// `gmind` right now is safe: `Some(true)` only at a safe swap boundary with no in-flight
    /// order or cast plotted/charging, or during `auto_respawn_wait` (no ship in space);
    /// `Some(false)` on all other live ticks (mid-flight, cast charging/plotted, escaping,
    /// in-flight order, active threat, sunlit unshielded, or system loading).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub safe_to_restart: Option<bool>,
    /// Current state of `gmind`'s built-in auto-updater (`"idle"`, `"checking"`, `"staged"`,
    /// `"waiting"`, or `"swapping"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_update_state: Option<String>,
    /// Human-readable reason `gmind`'s built-in auto-updater is waiting to swap a staged build.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_update_wait_reason: Option<String>,
    /// Unix milliseconds of the last completed built-in auto-update check.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_update_checked_ms: Option<u64>,
}

impl DaemonStatus {
    /// Initializes a `DaemonStatus` snapshot populated with the current process PID, build
    /// version/SHA, executable path, and CLI arguments (for atomic `daemon swap --replace`).
    pub fn for_current_process(state: &str, reconnects: u64, last_event: Option<String>) -> Self {
        let exe_path = std::env::current_exe()
            .ok()
            .map(|p| p.to_string_lossy().into_owned());
        let launch_args: Vec<String> = std::env::args().skip(1).collect();
        Self {
            pid: std::process::id(),
            state: state.to_owned(),
            updated_ms: now_ms(),
            ticks: 0,
            reconnects,
            guard_escapes: 0,
            stack_runs: 0,
            version: Some(crate::BUILD_VERSION.to_owned()),
            git_sha: Some(crate::GIT_SHA.to_owned()),
            exe_path,
            launch_args,
            last_event,
            solar_system_id: None,
            external_k: None,
            character_name: None,
            at_rest: false,
            safe_to_restart: None,
            auto_update_state: None,
            auto_update_wait_reason: None,
            auto_update_checked_ms: None,
        }
    }

    /// Whether its last session is over, so that nobody flies the ship any more.
    pub fn is_over(&self) -> bool {
        matches!(self.state.as_str(), "stopped" | "ready_for_swap" | "idle_done" | "deadman_released")
    }
}

/// External plugin hook invoked on daemon lifecycle or safety events (receives event JSON on stdin).
/// Allows private repositories to attach custom alarm/intel scripts without forking `gmind`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginHook {
    /// Event filter (`"*"` for all events, or `"contact_open"`, `"guard_escape"`, `"goal_failed"`, `"not_home"`,
    /// `"stack_complete"`, `"reconnect"`, `"stop"`).
    pub event: String,
    /// Executable command (plus optional arguments) to spawn with event JSON on stdin.
    pub command: Vec<String>,
}

impl PluginHook {
    /// Parses a CLI `--hook EVENT=CMD` specification (or plain `CMD` defaulting to `"*"`).
    pub fn parse_spec(spec: &str) -> Result<Self> {
        let (event, cmd_str) = match spec.split_once('=') {
            Some((ev, rest)) if !ev.trim().is_empty() && !rest.trim().is_empty() => {
                (ev.trim().to_owned(), rest.trim())
            }
            _ => ("*".to_owned(), spec.trim()),
        };
        let command: Vec<String> = cmd_str
            .split_whitespace()
            .map(str::to_owned)
            .collect();
        if command.is_empty() {
            anyhow::bail!("plugin hook command cannot be empty: {spec:?}");
        }
        Ok(Self { event, command })
    }

    pub fn matches(&self, event_name: &str) -> bool {
        self.event == "*" || self.event.eq_ignore_ascii_case(event_name)
    }

    /// Invokes this hook synchronously with `payload` serialized as JSON on stdin.
    /// Never fails the daemon if an external plugin exits non-zero.
    pub fn invoke(&self, event_name: &str, payload: &Value) -> Result<()> {
        if !self.matches(event_name) || self.command.is_empty() {
            return Ok(());
        }
        let body = serde_json::to_vec(&json!({
            "event": event_name,
            "ts_ms": now_ms(),
            "payload": payload,
        }))?;
        let mut cmd = Command::new(&self.command[0]);
        cmd.args(&self.command[1..])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        ghost_world::hide_console_window(&mut cmd);
        let mut child = cmd
            .spawn()
            .with_context(|| format!("spawning plugin hook {}", self.command[0]))?;
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(&body);
        }
        let _ = child.wait();
        Ok(())
    }
}

/// Configuration for `gmind daemon run`.
#[derive(Debug, Clone)]
pub struct DaemonConfig {
    pub stack_file: PathBuf,
    pub control_file: PathBuf,
    pub status_file: PathBuf,
    pub atlas_path: Option<PathBuf>,
    /// Optional local `overlay.toml` path watched for mtime hot-reloads without restarting.
    pub overlay_path: Option<PathBuf>,
    /// Optional local `ghost.duel_policy.v1` JSON policy path (hot-reloaded on mtime change).
    pub duel_policy_path: Option<PathBuf>,
    /// Optional local `ghost.shields.v1` target shield readings path (overrides overlay and default sibling `shields.json`).
    pub shields_path: Option<PathBuf>,
    /// Optional off-thread fetcher for opt-in rolling automatic updates (`auto_update.json`).
    pub auto_update_fetcher: Option<AutoUpdateFetcher>,
    pub hooks: Vec<PluginHook>,
    pub detour_hook: Option<WaypointDetourHook>,
    /// Stop the client from drawing the game world, once each time it has started.
    pub render_off: bool,
    pub tick_interval: Duration,
    /// Optional cap on total idle/active ticks (0 = run indefinitely until `--stop`).
    pub max_ticks: u64,
}

impl DaemonConfig {
    pub fn with_defaults(stack_file: PathBuf) -> Result<Self> {
        let base = default_daemon_dir()?;
        Ok(Self {
            stack_file,
            control_file: base.join("daemon.control.json"),
            status_file: base.join("daemon.status.json"),
            atlas_path: default_atlas_path().ok(),
            overlay_path: crate::overlay::default_overlay_path().ok(),
            duel_policy_path: None,
            shields_path: None,
            auto_update_fetcher: None,
            hooks: Vec::new(),
            detour_hook: None,
            render_off: false,
            tick_interval: Duration::from_secs(1),
            max_ticks: 0,
        })
    }
}

/// Returns the default per-user runtime directory for daemon control and status files.
pub fn default_daemon_dir() -> Result<PathBuf> {
    if let Some(dir) = std::env::var_os("GMIND_DAEMON_DIR").filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(dir));
    }
    let atlas = default_atlas_path()?;
    Ok(atlas
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from(".")))
}

/// Writes a clean `Stop` request into `control_file` so a running daemon exits cleanly without
/// starting or waiting on new craft passes.
pub fn write_stop_request(control_file: &Path, reason: &str) -> Result<()> {
    if let Some(parent) = control_file.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let ctrl = DaemonControl::Stop {
        reason: reason.to_owned(),
        requested_ms: now_ms(),
    };
    let tmp = control_file.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(&ctrl)?)?;
    std::fs::rename(&tmp, control_file)?;
    Ok(())
}

/// Returns `Some(reason)` when `control_file` currently requests an immediate stop.
pub fn stop_requested(control_file: &Path) -> Option<String> {
    let raw = std::fs::read_to_string(control_file).ok()?;
    let ctrl: DaemonControl = serde_json::from_str(&raw).ok()?;
    match ctrl {
        DaemonControl::Stop { reason, .. } => Some(if reason.is_empty() {
            "stop requested".into()
        } else {
            reason
        }),
        DaemonControl::Swap { .. }
        | DaemonControl::Park { .. }
        | DaemonControl::HandBack { .. } => None,
    }
}

/// Writes a graceful `Swap` request into `control_file` so a running daemon finishes any active
/// P0 safety escape, flushes `daemon_state.json`, releases its writer lease, and exits 0 cleanly
/// (unlocking `gmind.exe` on Windows for binary replacement and supervisor relaunch).
pub fn write_swap_request(control_file: &Path, reason: &str) -> Result<()> {
    write_swap_request_with(control_file, reason, false)
}

/// Writes a graceful `Swap` request into `control_file`, optionally requiring full auto-update
/// safe-rest conditions (`safe_only = true`).
pub fn write_swap_request_with(control_file: &Path, reason: &str, safe_only: bool) -> Result<()> {
    write_swap_request_full(control_file, reason, safe_only, false)
}

/// Writes a graceful `Swap` request into `control_file`, optionally requiring full auto-update
/// safe-rest conditions (`safe_only = true`) and external supervisor relaunch (`no_relaunch = true`,
/// causing `gmind daemon run` to exit with [`SWAP_RELAUNCH_EXIT_CODE`]).
pub fn write_swap_request_full(
    control_file: &Path,
    reason: &str,
    safe_only: bool,
    no_relaunch: bool,
) -> Result<()> {
    if let Some(parent) = control_file.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let ctrl = DaemonControl::Swap {
        reason: reason.to_owned(),
        requested_ms: now_ms(),
        safe_only,
        no_relaunch,
    };
    let tmp = control_file.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(&ctrl)?)?;
    std::fs::rename(&tmp, control_file)?;
    Ok(())
}

/// Returns `Some((reason, safe_only, no_relaunch))` when `control_file` currently requests a
/// graceful binary-swap handoff.
pub fn swap_request_full(control_file: &Path) -> Option<(String, bool, bool)> {
    let raw = std::fs::read_to_string(control_file).ok()?;
    let ctrl: DaemonControl = serde_json::from_str(&raw).ok()?;
    match ctrl {
        DaemonControl::Swap { reason, safe_only, no_relaunch, .. } => Some((
            if reason.is_empty() {
                "binary swap requested".into()
            } else {
                reason
            },
            safe_only,
            no_relaunch,
        )),
        DaemonControl::Stop { .. }
        | DaemonControl::Park { .. }
        | DaemonControl::HandBack { .. } => None,
    }
}

/// Returns `Some((reason, safe_only))` when `control_file` currently requests a graceful binary-swap handoff.
pub fn swap_request_details(control_file: &Path) -> Option<(String, bool)> {
    swap_request_full(control_file).map(|(reason, safe_only, _)| (reason, safe_only))
}

/// Returns `Some(reason)` when `control_file` currently requests a graceful binary-swap handoff.
pub fn swap_requested(control_file: &Path) -> Option<String> {
    swap_request_details(control_file).map(|(reason, _)| reason)
}

/// Writes an emergency `Park` request into `control_file` so a running daemon preempts all active
/// missions, flies to the nearest certified shade, and holds stationary there until cleared.
pub fn write_park_request(control_file: &Path, reason: &str) -> Result<()> {
    if let Some(parent) = control_file.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let ctrl = DaemonControl::Park {
        reason: reason.to_owned(),
        requested_ms: now_ms(),
    };
    let tmp = control_file.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(&ctrl)?)?;
    std::fs::rename(&tmp, control_file)?;
    Ok(())
}

/// Returns `Some(reason)` when `control_file` currently requests emergency park-in-shade hold.
pub fn park_requested(control_file: &Path) -> Option<String> {
    let raw = std::fs::read_to_string(control_file).ok()?;
    let ctrl: DaemonControl = serde_json::from_str(&raw).ok()?;
    match ctrl {
        DaemonControl::Park { reason, .. } => Some(if reason.is_empty() {
            "emergency park requested".into()
        } else {
            reason
        }),
        DaemonControl::Stop { .. }
        | DaemonControl::Swap { .. }
        | DaemonControl::HandBack { .. } => None,
    }
}

/// Writes an explicit owner `HandBack` request into `control_file` so the running daemon clears
/// `owner_held` and returns control to scripts/co-pilots.
pub fn write_hand_back_request(control_file: &Path, reason: &str) -> Result<()> {
    if let Some(parent) = control_file.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let ctrl = DaemonControl::HandBack {
        reason: reason.to_owned(),
        requested_ms: now_ms(),
    };
    let tmp = control_file.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(&ctrl)?)?;
    std::fs::rename(&tmp, control_file)?;
    Ok(())
}

/// Returns `Some(reason)` when `control_file` currently requests an explicit owner hand-back.
pub fn hand_back_requested(control_file: &Path) -> Option<String> {
    let raw = std::fs::read_to_string(control_file).ok()?;
    let ctrl: DaemonControl = serde_json::from_str(&raw).ok()?;
    match ctrl {
        DaemonControl::HandBack { reason, .. } => Some(if reason.is_empty() {
            "owner handed ship back".into()
        } else {
            reason
        }),
        DaemonControl::Stop { .. } | DaemonControl::Swap { .. } | DaemonControl::Park { .. } => {
            None
        }
    }
}

/// Spawns an external fallback or client-exit command detached from this process, passing a small
/// JSON event payload on stdin so fallback guards outlive `gmind` without blocking shutdown.
pub fn spawn_detached_command(cmd_spec: &str, event_name: &str, payload: &Value) -> Result<()> {
    let parts: Vec<String> = cmd_spec
        .split_whitespace()
        .map(str::to_owned)
        .collect();
    if parts.is_empty() {
        anyhow::bail!("external command cannot be empty");
    }
    let body = serde_json::to_vec(&json!({
        "event": event_name,
        "ts_ms": now_ms(),
        "payload": payload,
    }))?;
    let mut cmd = Command::new(&parts[0]);
    cmd.args(&parts[1..])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(
            ghost_world::WINDOWS_CREATE_NO_WINDOW | ghost_world::WINDOWS_CREATE_NEW_PROCESS_GROUP,
        );
    }
    let mut child = cmd
        .spawn()
        .with_context(|| format!("spawning external command {}", parts[0]))?;
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(&body);
    }
    Ok(())
}


/// Health verdict returned by `check_daemon_health` (used by `gmind daemon status --max-stale-s`
/// so host watchers or standby guards can decide when to take over the writer lease).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DaemonHealth {
    pub healthy: bool,
    pub reason: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status_age_s: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_age_s: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<DaemonStatus>,
}

/// Evaluates whether a `gmind daemon run` instance is actively guarding based on its status file
/// and optional `watch.ndjson` mtime. Returns `healthy == false` when stopped, missing, or silent
/// beyond `max_stale_s` seconds.
pub fn check_daemon_health(
    status_file: &Path,
    log_file: Option<&Path>,
    max_stale_s: u64,
) -> DaemonHealth {
    let now = now_ms();
    let status = match read_daemon_status(status_file) {
        Ok(Some(st)) => st,
        Ok(None) => {
            return DaemonHealth {
                healthy: false,
                reason: format!("no daemon status file at {}", status_file.display()),
                status_age_s: None,
                log_age_s: None,
                status: None,
            };
        }
        Err(err) => {
            return DaemonHealth {
                healthy: false,
                reason: format!("unreadable daemon status: {err:#}"),
                status_age_s: None,
                log_age_s: None,
                status: None,
            };
        }
    };

    let status_age_s = now.saturating_sub(status.updated_ms) / 1000;
    let log_age_s = log_file.and_then(|p| {
        let modified = std::fs::metadata(p).ok()?.modified().ok()?;
        let m_ms = modified.duration_since(UNIX_EPOCH).ok()?.as_millis() as u64;
        Some(now.saturating_sub(m_ms) / 1000)
    });

    if status.is_over() {
        return DaemonHealth {
            healthy: false,
            reason: format!("daemon is not active (state={})", status.state),
            status_age_s: Some(status_age_s),
            log_age_s,
            status: Some(status),
        };
    }
    if daemon_status_lock_held(status_file) == Some(false) {
        return DaemonHealth {
            healthy: false,
            reason: format!(
                "daemon process {} is gone (status lock not held; last state={}, age={}s)",
                status.pid, status.state, status_age_s
            ),
            status_age_s: Some(status_age_s),
            log_age_s,
            status: Some(status),
        };
    }
    if status_age_s > max_stale_s {
        return DaemonHealth {
            healthy: false,
            reason: format!("daemon status stale ({status_age_s}s > {max_stale_s}s)"),
            status_age_s: Some(status_age_s),
            log_age_s,
            status: Some(status),
        };
    }
    if let Some(lp) = log_file {
        match log_age_s {
            None => {
                return DaemonHealth {
                    healthy: false,
                    reason: format!("watch log missing at {}", lp.display()),
                    status_age_s: Some(status_age_s),
                    log_age_s: None,
                    status: Some(status),
                };
            }
            Some(age) if age > max_stale_s => {
                return DaemonHealth {
                    healthy: false,
                    reason: format!("watch.ndjson silent ({age}s > {max_stale_s}s)"),
                    status_age_s: Some(status_age_s),
                    log_age_s: Some(age),
                    status: Some(status),
                };
            }
            _ => {}
        }
    }

    DaemonHealth {
        healthy: true,
        reason: format!("healthy (state={}, status_age={}s)", status.state, status_age_s),
        status_age_s: Some(status_age_s),
        log_age_s,
        status: Some(status),
    }
}

/// Clears any stale control file on clean daemon startup or shutdown.
pub fn clear_control_file(control_file: &Path) {
    for attempt in 0..5 {
        match std::fs::remove_file(control_file) {
            Ok(()) => return,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return,
            Err(_) if attempt < 4 => std::thread::sleep(Duration::from_millis(50)),
            Err(_) => return,
        }
    }
}

/// Reads the latest `DaemonStatus` written by a running or recently stopped daemon.
pub fn read_daemon_status(status_file: &Path) -> Result<Option<DaemonStatus>> {
    if !status_file.exists() {
        return Ok(None);
    }
    let raw = std::fs::read_to_string(status_file)
        .with_context(|| format!("reading daemon status {}", status_file.display()))?;
    let st: DaemonStatus = serde_json::from_str(&raw)
        .with_context(|| format!("parsing daemon status {}", status_file.display()))?;
    Ok(Some(st))
}

pub fn write_daemon_status(status_file: &Path, status: &DaemonStatus) {
    if let Ok(text) = serde_json::to_string_pretty(status)
        && let Err(err) = ghost_world::atomic_write_file(status_file, text.as_bytes())
    {
        eprintln!("warning: failed to write daemon status {}: {err}", status_file.display());
    }
}

pub fn dispatch_hooks(hooks: &[PluginHook], event: &str, payload: &Value) {
    for hook in hooks {
        let _ = hook.invoke(event, payload);
    }
}

/// Canonical per-user directory for cross-binary daemon locks (`daemon-game-<pid>.lock`),
/// ignoring `GMIND_DAEMON_DIR` and `GMIND_OVERLAY` so two daemons launched with different flags
/// or binaries still serialize on the same game client PID.
pub fn canonical_daemon_lock_dir() -> Result<PathBuf> {
    #[cfg(target_os = "macos")]
    {
        let home = std::env::var_os("HOME").context("HOME environment variable is not set")?;
        Ok(PathBuf::from(home)
            .join("Library")
            .join("Application Support")
            .join("gmind"))
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
            return Ok(PathBuf::from(xdg).join("gmind"));
        }
        let home = std::env::var_os("HOME").context("HOME environment variable is not set")?;
        Ok(PathBuf::from(home).join(".config").join("gmind"))
    }
    #[cfg(windows)]
    {
        let local = std::env::var_os("LOCALAPPDATA")
            .context("LOCALAPPDATA environment variable is not set")?;
        Ok(PathBuf::from(local).join("gmind"))
    }
}

/// Canonical lock file guarding a specific running game client instance (`pid` + IPC `endpoint`)
/// against duplicate daemons, while keeping parallel test servers sharing one test process PID on
/// distinct sockets isolated from one another.
pub fn daemon_game_lock_path(game_pid: u64, endpoint: &str) -> Result<PathBuf> {
    let mut hash: u64 = 0xcbf29ce484222325;
    let normalized = endpoint.trim();
    for byte in normalized.bytes() {
        #[cfg(windows)]
        let byte = byte.to_ascii_lowercase();
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    Ok(canonical_daemon_lock_dir()?.join(format!("daemon-game-{game_pid}-{hash:016x}.lock")))
}

/// Lock file guarding a daemon's `status_file` against duplicate daemons sharing the same config.
pub fn daemon_status_lock_path(status_file: &Path) -> PathBuf {
    let mut name = status_file
        .file_name()
        .map(std::ffi::OsStr::to_os_string)
        .unwrap_or_else(|| std::ffi::OsString::from("daemon"));
    name.push(".lock");
    status_file.with_file_name(name)
}

/// Probes whether a live daemon process still holds the OS exclusive file lock for `status_file`.
/// Returns `Some(true)` when a live daemon holds the lock, `Some(false)` when the lock file exists
/// but no process holds it (the daemon died or exited), or `None` when no lock file exists.
pub fn daemon_status_lock_held(status_file: &Path) -> Option<bool> {
    let lock_path = daemon_status_lock_path(status_file);
    if !lock_path.exists() {
        return None;
    }
    match ghost_world::try_lock_exclusive_file(&lock_path) {
        Ok(Some(guard)) => {
            let _ = guard.unlock();
            Some(false)
        }
        Ok(None) => Some(true),
        Err(_) => None,
    }
}

fn lock_info_path(lock_path: &Path) -> PathBuf {
    let mut name = lock_path
        .file_name()
        .map(std::ffi::OsStr::to_os_string)
        .unwrap_or_else(|| std::ffi::OsString::from("daemon.lock"));
    name.push(".info.json");
    lock_path.with_file_name(name)
}

/// OS-enforced non-blocking exclusive lock held for the lifetime of a `gmind daemon run` process
/// or game-client session. Released automatically by the OS kernel even on abrupt termination.
pub struct DaemonInstanceLock {
    _file: std::fs::File,
    info_path: PathBuf,
}

impl DaemonInstanceLock {
    /// Attempts to claim `lock_path`. Returns `Ok(Ok(guard))` when acquired, or `Ok(Err(holder))`
    /// describing the currently running daemon when another process already holds the lock.
    pub fn acquire(
        lock_path: &Path,
        game_pid: Option<u64>,
        stack_path: &Path,
    ) -> Result<std::result::Result<Self, String>> {
        let info_path = lock_info_path(lock_path);
        match ghost_world::try_lock_exclusive_file(lock_path)
            .with_context(|| format!("acquiring daemon lock {}", lock_path.display()))?
        {
            Some(file) => {
                let exe = std::env::current_exe()
                    .ok()
                    .map(|p| p.display().to_string())
                    .unwrap_or_default();
                let info = json!({
                    "pid": std::process::id(),
                    "exe": exe,
                    "game_pid": game_pid,
                    "stack": stack_path.display().to_string(),
                    "started_ms": now_ms(),
                });
                if let Ok(bytes) = serde_json::to_vec_pretty(&info) {
                    let _ = ghost_world::atomic_write_file(&info_path, &bytes);
                }
                Ok(Ok(Self { _file: file, info_path }))
            }
            None => Ok(Err(describe_lock_holder(&info_path))),
        }
    }
}

impl Drop for DaemonInstanceLock {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.info_path);
        // Explicitly unlock the open file description before closing the fd so a sibling
        // thread mid-fork cannot transiently hold the advisory flock past drop.
        let _ = self._file.unlock();
    }
}

fn describe_lock_holder(info_path: &Path) -> String {
    let Ok(raw) = std::fs::read_to_string(info_path) else {
        return "held by another running gmind daemon".to_owned();
    };
    let Ok(val) = serde_json::from_str::<Value>(&raw) else {
        return "held by another running gmind daemon".to_owned();
    };
    let pid = val["pid"].as_u64();
    let exe = val["exe"].as_str().unwrap_or("");
    let stack = val["stack"].as_str().unwrap_or("");
    match (pid, !exe.is_empty(), !stack.is_empty()) {
        (Some(p), true, true) => format!("held by pid {p} ({exe}, stack {stack})"),
        (Some(p), true, false) => format!("held by pid {p} ({exe})"),
        (Some(p), false, true) => format!("held by pid {p} (stack {stack})"),
        (Some(p), false, false) => format!("held by pid {p}"),
        _ => "held by another running gmind daemon".to_owned(),
    }
}

#[cfg(test)]
mod lock_tests {
    use super::*;

    #[test]
    fn daemon_instance_lock_refuses_duplicate_and_releases_on_drop() {
        let dir = tempfile::tempdir().unwrap();
        let lock_path = dir.path().join("daemon-game-4242.lock");
        let stack = dir.path().join("stack.toml");

        let guard = DaemonInstanceLock::acquire(&lock_path, Some(4242), &stack)
            .unwrap()
            .expect("first acquire should succeed");
        let dup = DaemonInstanceLock::acquire(&lock_path, Some(4242), &stack)
            .unwrap()
            .err()
            .expect("second concurrent acquire must be refused");
        assert!(
            dup.contains(&format!("pid {}", std::process::id())),
            "duplicate error should name owning pid: {dup}"
        );
        assert!(dup.contains("stack.toml"), "duplicate error should name stack: {dup}");

        drop(guard);
        let reacquired = DaemonInstanceLock::acquire(&lock_path, Some(4242), &stack)
            .unwrap()
            .expect("acquire after drop must succeed");
        drop(reacquired);

        let a1 = daemon_game_lock_path(4242, "/tmp/a.sock").unwrap();
        let a2 = daemon_game_lock_path(4242, "/tmp/a.sock").unwrap();
        let b1 = daemon_game_lock_path(4242, "/tmp/b.sock").unwrap();
        assert_eq!(a1, a2, "same pid + endpoint must serialize on one lock file");
        assert_ne!(a1, b1, "same pid on distinct endpoints must not collide");
    }
}

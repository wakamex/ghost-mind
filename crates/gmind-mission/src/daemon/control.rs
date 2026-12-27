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
    /// intent is in flight, flushes `daemon_state.json` + telemetry, releases the lease, and exits 0.
    Swap {
        #[serde(default)]
        reason: String,
        #[serde(default)]
        requested_ms: u64,
    },
    /// Emergency park-now command: preempts all active missions, moves to the nearest certified
    /// shade, and holds stationary in shade until cleared or stopped.
    Park {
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
        }
    }

    /// Whether its last session is over, so that nobody flies the ship any more.
    pub(super) fn is_over(&self) -> bool {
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
        let mut child = Command::new(&self.command[0])
            .args(&self.command[1..])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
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
        DaemonControl::Swap { .. } | DaemonControl::Park { .. } => None,
    }
}

/// Writes a graceful `Swap` request into `control_file` so a running daemon finishes any active
/// P0 safety escape, flushes `daemon_state.json`, releases its writer lease, and exits 0 cleanly
/// (unlocking `gmind.exe` on Windows for binary replacement and supervisor relaunch).
pub fn write_swap_request(control_file: &Path, reason: &str) -> Result<()> {
    if let Some(parent) = control_file.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let ctrl = DaemonControl::Swap {
        reason: reason.to_owned(),
        requested_ms: now_ms(),
    };
    let tmp = control_file.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(&ctrl)?)?;
    std::fs::rename(&tmp, control_file)?;
    Ok(())
}

/// Returns `Some(reason)` when `control_file` currently requests a graceful binary-swap handoff.
pub fn swap_requested(control_file: &Path) -> Option<String> {
    let raw = std::fs::read_to_string(control_file).ok()?;
    let ctrl: DaemonControl = serde_json::from_str(&raw).ok()?;
    match ctrl {
        DaemonControl::Swap { reason, .. } => Some(if reason.is_empty() {
            "binary swap requested".into()
        } else {
            reason
        }),
        DaemonControl::Stop { .. } | DaemonControl::Park { .. } => None,
    }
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
        DaemonControl::Stop { .. } | DaemonControl::Swap { .. } => None,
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
    let mut child = Command::new(&parts[0])
        .args(&parts[1..])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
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

pub(crate) fn write_daemon_status(status_file: &Path, status: &DaemonStatus) {
    if let Ok(text) = serde_json::to_string_pretty(status)
        && let Err(err) = ghost_world::atomic_write_file(status_file, text.as_bytes())
    {
        eprintln!("warning: failed to write daemon status {}: {err}", status_file.display());
    }
}

pub(crate) fn dispatch_hooks(hooks: &[PluginHook], event: &str, payload: &Value) {
    for hook in hooks {
        let _ = hook.invoke(event, payload);
    }
}

//! Long-running daemon mode with client reconnect backoff, live `stack.toml` hot-reload,
//! continuous idle safety-chain guard, clean `--stop` cancellation (aborting/skipping crafting
//! immediately), and external JSON plugin hooks so private repositories only supply missions and
//! intel/alarm overlays.

use crate::guard::{evaluate_guard_chain, execute_guard_escape};
use crate::overlay::{LocalOverlay, default_atlas_path};
use crate::runner::{LeaseKeeper, RunOptions};
use crate::safety::{
    SafetyLimits, SafetySnapshot, SafetyVerdict, StaggeredPollCache, build_live_world_state_cached,
    evaluate_backup_decision, evaluate_inflight, read_safety_snapshot,
};
use crate::stack::{StackFile, load_stack_file, run_stack_watched};
use anyhow::{Context, Result};
use ghost_world::atlas::Atlas;
use ghost_world::safety_filter::{ChainState, RiskEnvelope, SafetyCalibration, chain};
use gmind_client::GhostClient;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// A child session that stays healthy this long resets reconnect backoff and fast-failure counts.
pub const DAEMON_HEALTHY_AFTER: Duration = Duration::from_secs(15);
/// A disconnect/failure faster than this counts toward fast-failure tracking.
pub const DAEMON_FAST_FAILURE_WITHIN: Duration = Duration::from_secs(5);

/// Reconnect backoff state machine (reused from the hardened supervisor contract: 1 s -> 2 s -> 5 s,
/// resetting once a connection stays up >= 15 s; environmental disconnects retry indefinitely).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReconnectState {
    pub consecutive_failures: u32,
    pub backoff_s: u64,
    pub reconnects: u64,
}

impl ReconnectState {
    /// Computes the next backoff duration (in seconds) after a disconnect or connection error.
    pub fn record_disconnect(&mut self, session_uptime: Duration) -> Duration {
        self.reconnects += 1;
        if session_uptime >= DAEMON_HEALTHY_AFTER {
            self.consecutive_failures = 0;
            self.backoff_s = 1;
        } else {
            self.consecutive_failures += 1;
            self.backoff_s = match self.backoff_s {
                0 => 1,
                1 => 2,
                _ => 5,
            };
        }
        Duration::from_secs(self.backoff_s)
    }

    pub fn reset(&mut self) {
        self.consecutive_failures = 0;
        self.backoff_s = 0;
    }
}

/// Control-file command written by `gmind daemon stop` (or external supervisors).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum DaemonControl {
    Stop {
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
    pub last_event: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solar_system_id: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub external_k: Option<f64>,
}

/// External plugin hook invoked on daemon lifecycle or safety events (receives event JSON on stdin).
/// Allows private repositories to attach custom alarm/intel scripts without forking `gmind`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginHook {
    /// Event filter (`"*"` for all events, or `"contact_open"`, `"guard_escape"`, `"stack_complete"`,
    /// `"reconnect"`, `"stop"`).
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
    pub hooks: Vec<PluginHook>,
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
            hooks: Vec::new(),
            tick_interval: Duration::from_secs(2),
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

/// Returns `Some(reason)` when `control_file` currently requests a stop.
pub fn stop_requested(control_file: &Path) -> Option<String> {
    let raw = std::fs::read_to_string(control_file).ok()?;
    let ctrl: DaemonControl = serde_json::from_str(&raw).ok()?;
    match ctrl {
        DaemonControl::Stop { reason, .. } => Some(if reason.is_empty() {
            "stop requested".into()
        } else {
            reason
        }),
    }
}

/// Clears any stale control file on clean daemon startup or shutdown.
pub fn clear_control_file(control_file: &Path) {
    let _ = std::fs::remove_file(control_file);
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

fn write_daemon_status(status_file: &Path, status: &DaemonStatus) {
    if let Some(parent) = status_file.parent()
        && !parent.as_os_str().is_empty()
    {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(text) = serde_json::to_string_pretty(status) {
        let tmp = status_file.with_extension("json.tmp");
        if std::fs::write(&tmp, text).is_ok() {
            let _ = std::fs::rename(&tmp, status_file);
        }
    }
}

fn dispatch_hooks(hooks: &[PluginHook], event: &str, payload: &Value) {
    for hook in hooks {
        let _ = hook.invoke(event, payload);
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Summary returned when a daemon session ends cleanly on `--stop` or `max_ticks`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DaemonReport {
    pub ticks: u64,
    pub guard_escapes: u64,
    pub stack_runs: u64,
    pub stopped_cleanly: bool,
    pub stop_reason: Option<String>,
}

fn stack_has_missions(path: &Path) -> bool {
    if !path.exists() {
        return false;
    }
    load_stack_file(path)
        .map(|s: StackFile| !s.missions.is_empty())
        .unwrap_or(false)
}

/// Runs one connected daemon session over an authenticated `GhostClient`:
/// - Checks `control_file` before every tick and before launching any stack/craft pass, so
///   `--stop` cancels/skips crafting immediately and exits cleanly.
/// - Continuously evaluates `ghost_world::safety_filter::chain` (with `StaggeredPollCache` and
///   local persistent `Atlas`) even when idle between missions, executing guard escapes and
///   invoking plugin hooks whenever a safety contact opens.
/// - Whenever `stack_file` contains queued missions (and stop is not requested), runs
///   `run_stack_watched` and updates local `Atlas` with verified shade observations.
pub async fn run_daemon_session(
    client: &mut impl GhostClient,
    config: &DaemonConfig,
    overlay: &LocalOverlay,
    base_options: &RunOptions,
    reconnects: u64,
) -> Result<DaemonReport> {
    let mut lease = LeaseKeeper::new(base_options.lease_renew_interval);
    let mut poll_cache = StaggeredPollCache::new();
    let mut atlas = config
        .atlas_path
        .as_deref()
        .and_then(|p| Atlas::load(p).ok())
        .unwrap_or_default();
    let limits = overlay.tighten_limits(SafetyLimits::default());
    let mut ticks = 0u64;
    let mut guard_escapes = 0u64;
    let mut stack_runs = 0u64;
    let mut last_stack_mtime = None;
    let mut baseline_hull_damage: Option<f64> = None;

    let mut status = DaemonStatus {
        pid: std::process::id(),
        state: "guarding".into(),
        updated_ms: now_ms(),
        ticks: 0,
        reconnects,
        guard_escapes: 0,
        stack_runs: 0,
        last_event: Some("started".into()),
        solar_system_id: None,
        external_k: None,
    };
    write_daemon_status(&config.status_file, &status);

    loop {
        // 1. Honor --stop immediately before starting any craft or mission step.
        if let Some(reason) = stop_requested(&config.control_file) {
            let _ = client.call("stop", json!({})).await;
            clear_control_file(&config.control_file);
            status.state = "stopped".into();
            status.updated_ms = now_ms();
            status.last_event = Some(format!("stop: {reason}"));
            write_daemon_status(&config.status_file, &status);
            dispatch_hooks(&config.hooks, "stop", &json!({"reason": reason}));
            return Ok(DaemonReport {
                ticks,
                guard_escapes,
                stack_runs,
                stopped_cleanly: true,
                stop_reason: Some(reason),
            });
        }

        if config.max_ticks > 0 && ticks >= config.max_ticks {
            status.state = "idle_done".into();
            status.updated_ms = now_ms();
            write_daemon_status(&config.status_file, &status);
            return Ok(DaemonReport {
                ticks,
                guard_escapes,
                stack_runs,
                stopped_cleanly: true,
                stop_reason: None,
            });
        }

        ticks += 1;
        lease.tick(client).await;

        // 2. Continuous safety-chain guard evaluation (runs even while idle between missions).
        let snap: SafetySnapshot = read_safety_snapshot(client, &limits).await?;
        let base_hull = *baseline_hull_damage.get_or_insert(snap.hull_damage);
        status.ticks = ticks;
        status.updated_ms = now_ms();
        status.solar_system_id = Some(snap.solar_system_id);
        status.external_k = Some(snap.external_k);

        let mut ws =
            build_live_world_state_cached(client, &snap, &overlay.avoid_zones, &mut poll_cache)
                .await;
        atlas.populate_world_state(snap.solar_system_id, &mut ws);
        if snap.hull_damage > base_hull + 0.5 {
            ws.threats.hull_damage_rose = true;
        }
        let env = RiskEnvelope::default();
        let cal = SafetyCalibration::default();
        let chain_state = chain(&ws, &env, &cal);

        // Persist verified shade points (< 50 K) and observed stars to local Atlas automatically.
        if snap.solar_system_id != 0
            && snap.external_k < crate::safety::CRAFT_VERIFIED_SHADE_K
            && let Some(pos) = snap.position
        {
            let sys = atlas.system_mut(snap.solar_system_id);
            if !ws.suns.is_empty() {
                sys.record_stars(&ws.suns, now_ms());
            }
            sys.record_verified_shade(ghost_world::atlas::AtlasShade {
                point: pos,
                occluder_ball_id: String::new(),
                occluder_type_name: "verified_shade".into(),
                external_k: snap.external_k,
                verified_ms: now_ms(),
                notes: "daemon".into(),
            });
            if let Some(ref ap) = config.atlas_path {
                let _ = atlas.save(ap);
            }
        }

        let inflight_bad = !matches!(
            evaluate_inflight(&snap, base_hull, &limits),
            SafetyVerdict::Safe
        );
        if matches!(chain_state, ChainState::Open { .. }) || inflight_bad {
            let (ws_live, live_chain) =
                evaluate_guard_chain(client, &snap, base_hull, None, base_options).await;
            let (contact_label, reason, plan) = match &live_chain {
                ChainState::Open {
                    contact,
                    plan,
                    reason,
                } => (format!("{contact:?}"), reason.clone(), plan.clone()),
                ChainState::Closed { best_backup, .. } => (
                    "Inflight".into(),
                    "in-flight limit triggered".into(),
                    Some(best_backup.clone()),
                ),
            };
            dispatch_hooks(
                &config.hooks,
                "contact_open",
                &json!({"contact": contact_label, "reason": reason}),
            );
            let backup_plan = plan.or_else(|| evaluate_backup_decision(&ws_live).1);
            let exec = execute_guard_escape(
                client,
                &snap,
                &ws_live,
                backup_plan.as_ref(),
                base_options,
            )
            .await?;
            guard_escapes += 1;
            status.guard_escapes = guard_escapes;
            status.last_event = Some(format!("escape: {}", exec.action));
            write_daemon_status(&config.status_file, &status);
            dispatch_hooks(
                &config.hooks,
                "guard_escape",
                &json!({"action": exec.action, "shaded": exec.reached_shade, "cast": exec.cast_escaped}),
            );
            let _ = client.wait_event(&[], config.tick_interval).await;
            continue;
        }

        // 3. Execute queued missions from stack.toml whenever the manifest changes (and stop is not set).
        let current_mtime = std::fs::metadata(&config.stack_file)
            .ok()
            .and_then(|m| m.modified().ok());
        if stack_has_missions(&config.stack_file)
            && current_mtime != last_stack_mtime
            && stop_requested(&config.control_file).is_none()
        {
            status.state = "running_stack".into();
            status.last_event = Some(format!("running {}", config.stack_file.display()));
            write_daemon_status(&config.status_file, &status);

            let mut run_opts = base_options.clone();
            run_opts.avoid_zones = overlay.avoid_zones.clone();
            run_opts.limits = limits;
            run_opts.atlas = Some(atlas.clone());
            match run_stack_watched(client, &config.stack_file, overlay, &run_opts).await {
                Ok(rep) => {
                    stack_runs += 1;
                    last_stack_mtime = current_mtime;
                    status.stack_runs = stack_runs;
                    status.state = "guarding".into();
                    status.last_event = Some(format!(
                        "stack complete ({} step(s))",
                        rep.steps.len()
                    ));
                    write_daemon_status(&config.status_file, &status);
                    dispatch_hooks(
                        &config.hooks,
                        "stack_complete",
                        &json!({"steps": rep.steps.len()}),
                    );
                }
                Err(err) => {
                    last_stack_mtime = current_mtime;
                    status.state = "guarding".into();
                    status.last_event = Some(format!("stack aborted: {err:#}"));
                    write_daemon_status(&config.status_file, &status);
                    dispatch_hooks(
                        &config.hooks,
                        "stack_aborted",
                        &json!({"error": format!("{err:#}")}),
                    );
                }
            }
        } else {
            status.state = "guarding".into();
            write_daemon_status(&config.status_file, &status);
            let _ = client.wait_event(&[], config.tick_interval).await;
        }
    }
}

/// Helper measuring uptime for reconnect backoff calculation.
pub fn session_elapsed(started: Instant) -> Duration {
    started.elapsed()
}

#[cfg(test)]
mod tests {
    use super::*;
    use gmind_client::MockClient;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "gmind_daemon_{tag}_{}_{}",
            std::process::id(),
            now_ms()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn reconnect_backoff_escalates_and_resets_after_healthy_uptime() {
        let mut st = ReconnectState::default();
        assert_eq!(st.record_disconnect(Duration::from_secs(1)), Duration::from_secs(1));
        assert_eq!(st.record_disconnect(Duration::from_secs(1)), Duration::from_secs(2));
        assert_eq!(st.record_disconnect(Duration::from_secs(1)), Duration::from_secs(5));
        assert_eq!(st.record_disconnect(Duration::from_secs(1)), Duration::from_secs(5));
        assert_eq!(st.record_disconnect(Duration::from_secs(20)), Duration::from_secs(1));
        assert_eq!(st.consecutive_failures, 0);
    }

    #[tokio::test]
    async fn daemon_honors_stop_immediately_without_running_stack_or_crafting() {
        let dir = temp_dir("stop");
        let stack = dir.join("stack.toml");
        let control = dir.join("daemon.control.json");
        let status = dir.join("daemon.status.json");
        // Write a non-empty stack file AND a stop request before the daemon starts.
        std::fs::write(&stack, "[[missions]]\nid = \"m1\"\npriority = 1\npath = \"x.gmind\"\n").unwrap();
        write_stop_request(&control, "operator stop").unwrap();

        let mut client = MockClient::new();
        client.set_default("stop", json!({"ok": true}));

        let cfg = DaemonConfig {
            stack_file: stack,
            control_file: control.clone(),
            status_file: status.clone(),
            atlas_path: Some(dir.join("atlas.json")),
            hooks: Vec::new(),
            tick_interval: Duration::ZERO,
            max_ticks: 10,
        };
        let rep = run_daemon_session(
            &mut client,
            &cfg,
            &LocalOverlay::default(),
            &RunOptions {
                poll_interval: Duration::ZERO,
                ..RunOptions::default()
            },
            0,
        )
        .await
        .unwrap();
        assert!(rep.stopped_cleanly);
        assert_eq!(rep.stack_runs, 0);
        assert!(!client.history().iter().any(|c| c.command == "start_job"));
        assert!(!control.exists(), "stop control file should be cleared");
        let st = read_daemon_status(&status).unwrap().unwrap();
        assert_eq!(st.state, "stopped");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn daemon_idle_guard_escapes_on_threat_and_persists_verified_shade_to_atlas() {
        let dir = temp_dir("guard");
        let atlas_path = dir.join("atlas.json");
        let mut client = MockClient::new();
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 77, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
        );
        // Tick 1: cool verified shade (persisted to Atlas). Tick 2: raider attacks -> guard escape!
        client.push_reply(
            "get_temperature",
            json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
        );
        client.set_default(
            "get_temperature",
            json!({"external": 600.0, "internal": 200.0, "overheat_at": 500.0}),
        );
        client.set_default(
            "get_shell_status",
            json!({"shell_points": 2.0, "shell_points_cap": 100.0}),
        );
        client.set_default(
            "get_vitals",
            json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
        );
        client.push_reply("list_ships", json!({"ships": []}));
        client.set_default(
            "list_ships",
            json!({"ships": [{"ball_id": "r-1", "npc": true, "name": "Raider", "distance": 8_000.0, "targeting_me": true, "attacking_me": true}]}),
        );
        client.set_default(
            "list_landmarks",
            json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}),
        );
        client.set_default(
            "list_nearby",
            json!({"objects": [{"ball_id": "ast-1", "category_name": "Asteroid", "type_name": "Silicate", "distance": 1_500.0}]}),
        );
        client.set_default(
            "get_direction",
            json!({"direction": [1.0, 0.0, 0.0], "centre_distance": 1_700.0, "distance": 1_500.0}),
        );
        client.set_default("fly_to", json!({"ok": true}));
        client.set_default("stop", json!({"ok": true}));
        client.set_default("get_flight_input", json!({"guided": {"flight": null}}));

        let cfg = DaemonConfig {
            stack_file: dir.join("missing-stack.toml"),
            control_file: dir.join("daemon.control.json"),
            status_file: dir.join("daemon.status.json"),
            atlas_path: Some(atlas_path.clone()),
            hooks: Vec::new(),
            tick_interval: Duration::ZERO,
            max_ticks: 2,
        };
        let rep = run_daemon_session(
            &mut client,
            &cfg,
            &LocalOverlay::default(),
            &RunOptions {
                poll_interval: Duration::ZERO,
                ..RunOptions::default()
            },
            0,
        )
        .await
        .unwrap();
        assert_eq!(rep.ticks, 2);
        assert_eq!(rep.guard_escapes, 1);

        let saved_atlas = Atlas::load(&atlas_path).unwrap();
        let sys = saved_atlas.system(77).unwrap();
        assert_eq!(sys.shades.len(), 1);
        assert_eq!(sys.shades[0].point, [10_000.0, 0.0, 0.0]);

        let _ = std::fs::remove_dir_all(&dir);
    }
}

use crate::*;

pub(crate) fn cmd_daemon_stop(control: Option<&Path>, reason: &str, as_json: bool) -> Result<()> {
    let path = match control {
        Some(p) => p.to_path_buf(),
        None => default_daemon_dir()?.join("daemon.control.json"),
    };
    write_stop_request(&path, reason)?;
    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "control_file": path.display().to_string(),
                "action": "stop",
                "reason": reason,
            }))?
        );
        return Ok(());
    }
    println!("Wrote daemon stop request to {}", path.display());
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn cmd_daemon_swap(
    program: &str,
    character: Option<&str>,
    pid: Option<u64>,
    control: Option<&Path>,
    status: Option<&Path>,
    reason: &str,
    wait: bool,
    replace: Option<PathBuf>,
    target: Option<PathBuf>,
    verify: bool,
    verify_duration_s: u64,
    timeout_s: u64,
    no_relaunch: bool,
    safe_only: bool,
    skip_on_fail: Option<String>,
    cleanup_dir: Option<PathBuf>,
    as_json: bool,
) -> Result<()> {
    let control_file = match control {
        Some(p) => p.to_path_buf(),
        None => default_daemon_dir()?.join("daemon.control.json"),
    };
    let status_file = match status {
        Some(p) => p.to_path_buf(),
        None => match control {
            Some(c) => c.with_file_name("daemon.status.json"),
            None => default_daemon_dir()?.join("daemon.status.json"),
        },
    };
    let res = execute_daemon_swap(&SwapOptions {
        control_file: control_file.clone(),
        status_file,
        reason: reason.to_owned(),
        wait,
        replace_with: replace,
        target_exe: target,
        verify,
        verify_duration_s,
        program: program.to_owned(),
        character: character.map(str::to_owned),
        pid,
        timeout: std::time::Duration::from_secs(timeout_s),
        no_relaunch,
        safe_only,
        skip_on_fail,
    });
    if let Some(dir) = cleanup_dir {
        let _ = std::fs::remove_dir_all(dir);
    }
    let report = res?;
    if as_json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else if report.replaced {
        println!(
            "Swapped {} ({} -> {}, backup={}, verified={}, relaunched={}, new_pid={})",
            report
                .target_exe
                .as_deref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "gmind".into()),
            report.old_version.as_deref().unwrap_or("-"),
            report.new_version.as_deref().unwrap_or("-"),
            report
                .backup_exe
                .as_deref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "-".into()),
            report.verified,
            report.relaunched,
            report
                .new_pid
                .map(|p| p.to_string())
                .unwrap_or_else(|| "-".into()),
        );
    } else if report.waited_ready {
        println!(
            "Daemon pid={} reached ready_for_swap and exited cleanly",
            report
                .old_pid
                .map(|p| p.to_string())
                .unwrap_or_else(|| "-".into())
        );
    } else {
        println!("Wrote daemon binary-swap request to {}", control_file.display());
    }
    Ok(())
}

pub(crate) fn cmd_daemon_park(control: Option<&Path>, reason: &str, clear: bool) -> Result<()> {
    let path = match control {
        Some(p) => p.to_path_buf(),
        None => default_daemon_dir()?.join("daemon.control.json"),
    };
    if clear {
        clear_control_file(&path);
        println!("Cleared daemon park hold at {}", path.display());
    } else {
        write_park_request(&path, reason)?;
        println!("Wrote emergency park-in-shade request to {}", path.display());
    }
    Ok(())
}

pub(crate) fn cmd_daemon_hand_back(
    control: Option<&Path>,
    status: Option<&Path>,
    reason: &str,
    as_json: bool,
) -> Result<()> {
    let status_path = match status {
        Some(p) => p.to_path_buf(),
        None => match control {
            Some(c) => c.with_file_name("daemon.status.json"),
            None => daemon_status_file(None)?,
        },
    };
    let control_path = match control {
        Some(p) => p.to_path_buf(),
        None => status_path.with_file_name("daemon.control.json"),
    };
    let state_path = status_path.with_file_name("daemon_state.json");
    let daemon_live = gmind_mission::daemon_status_lock_held(&status_path) == Some(true);
    let mut cleared_offline = false;
    if daemon_live {
        write_hand_back_request(&control_path, reason)?;
    } else {
        clear_control_file(&control_path);
        if state_path.exists() {
            let mut state = ArbiterState::load(&state_path)?;
            state.file = Some(state_path.clone());
            cleared_offline = state.clear_owner_held();
            if cleared_offline {
                state.save()?;
            }
        }
    }
    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "action": "hand_back",
                "daemon_live": daemon_live,
                "control_file": control_path.display().to_string(),
                "state_file": state_path.display().to_string(),
                "cleared_offline": cleared_offline,
                "reason": reason,
            }))?
        );
        return Ok(());
    }
    if daemon_live {
        println!("Wrote owner hand-back request to {}", control_path.display());
    } else if cleared_offline {
        println!("Cleared owner_held directly in {}", state_path.display());
    } else {
        println!("Ship was not owner-held (no live daemon at {})", status_path.display());
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn cmd_update(
    program: &str,
    character: Option<&str>,
    pid: Option<u64>,
    edge: bool,
    auto: bool,
    auto_off: bool,
    auto_interval_s: u64,
    check_only: bool,
    force: bool,
    out_path: Option<&Path>,
    target: Option<PathBuf>,
    control: Option<&Path>,
    status: Option<&Path>,
    verify: bool,
    no_relaunch: bool,
    repo: &str,
    as_json: bool,
) -> Result<()> {
    let status_file = match status {
        Some(p) => p.to_path_buf(),
        None => match control {
            Some(c) => c.with_file_name("daemon.status.json"),
            None => default_daemon_dir()?.join("daemon.status.json"),
        },
    };
    if auto || auto_off {
        let mut cfg = load_auto_update(&status_file).unwrap_or_default();
        if auto_off {
            cfg.enabled = false;
        } else {
            cfg.enabled = true;
            cfg.channel = if edge { "edge" } else { "stable" }.to_owned();
            cfg.repo = repo.to_owned();
            cfg.interval_s = auto_interval_s.max(MIN_AUTO_UPDATE_INTERVAL_S);
            cfg.no_relaunch = no_relaunch;
        }
        cfg.updated_ms = Some(now_unix_ms());
        save_auto_update(&status_file, &cfg)?;
        let cfg_path = auto_update_path(&status_file);
        if as_json {
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "auto_update_file": cfg_path.display().to_string(),
                    "config": cfg,
                }))?
            );
        } else if cfg.enabled {
            let mode = if cfg.no_relaunch {
                format!(
                    " (supervised --no-relaunch: exits with code {} after replacing binary)",
                    gmind_mission::SWAP_RELAUNCH_EXIT_CODE
                )
            } else {
                String::new()
            };
            println!(
                "Enabled automatic {} updates every {} s{mode} (saved to {}). The running daemon will check and swap at the next safe rest moment; turn off with `gmind update --auto-off`.",
                cfg.channel,
                cfg.interval_s,
                cfg_path.display()
            );
        } else {
            println!("Disabled automatic updates (saved to {}).", cfg_path.display());
        }
        return Ok(());
    }

    let channel = if edge {
        UpdateChannel::Edge
    } else {
        UpdateChannel::Stable
    };
    let swap_opts = if out_path.is_none() && !check_only {
        let control_file = match control {
            Some(p) => p.to_path_buf(),
            None => default_daemon_dir()?.join("daemon.control.json"),
        };
        Some(SwapOptions {
            control_file,
            status_file,
            reason: format!(
                "update via gmind update{}",
                if edge { " --edge" } else { "" }
            ),
            wait: true,
            replace_with: None,
            target_exe: target,
            verify,
            verify_duration_s: 4,
            program: program.to_owned(),
            character: character.map(str::to_owned),
            pid,
            timeout: std::time::Duration::from_secs(60),
            no_relaunch,
            safe_only: false,
            skip_on_fail: None,
        })
    } else {
        None
    };

    let res = run_update(repo, channel, check_only, force, out_path, swap_opts)?;
    if as_json {
        println!("{}", serde_json::to_string_pretty(&res)?);
    } else if check_only {
        println!(
            "channel={:?} current={} available={} update_available={}",
            res.check.channel,
            res.check.current_version,
            res.check.available_version,
            res.check.update_available
        );
    } else if let Some(ref dest) = res.installed_to {
        println!(
            "Updated {} -> {} at {} (sha256={})",
            res.check.current_version,
            res.check.available_version,
            dest.display(),
            res.verified_sha256.as_deref().unwrap_or("-")
        );
    } else {
        println!(
            "Already up to date (current={}, available={}; pass --force to reinstall)",
            res.check.current_version, res.check.available_version
        );
    }
    Ok(())
}

pub(crate) fn daemon_status_file(given: Option<PathBuf>) -> Result<PathBuf> {
    given.map_or_else(|| Ok(default_daemon_dir()?.join("daemon.status.json")), Ok)
}

pub(crate) fn cmd_daemon_status(
    status: Option<&Path>,
    log: Option<&Path>,
    max_stale_s: Option<u64>,
    as_json: bool,
) -> Result<()> {
    let path = daemon_status_file(status.map(Path::to_path_buf))?;
    if let Some(stale_s) = max_stale_s {
        let health = check_daemon_health(&path, log, stale_s);
        if as_json {
            println!("{}", serde_json::to_string_pretty(&health)?);
        } else {
            println!(
                "Daemon health={} ({})",
                if health.healthy { "OK" } else { "STALE" },
                health.reason
            );
        }
        if !health.healthy {
            std::process::exit(1);
        }
        return Ok(());
    }
    match read_daemon_status(&path)? {
        Some(st) => {
            let age_s = now_unix_ms().saturating_sub(st.updated_ms) / 1000;
            let lock_held = gmind_mission::daemon_status_lock_held(&path);
            let gone = !st.is_over() && lock_held == Some(false);
            let alive = !st.is_over() && lock_held.unwrap_or(age_s <= 60);
            if as_json {
                let mut val = serde_json::to_value(&st)?;
                if let Some(obj) = val.as_object_mut() {
                    if gone {
                        obj.insert("last_state".to_owned(), json!(st.state));
                        obj.insert("state".to_owned(), json!("gone"));
                    }
                    obj.insert("alive".to_owned(), json!(alive));
                    obj.insert("status_age_s".to_owned(), json!(age_s));
                }
                println!("{}", serde_json::to_string_pretty(&val)?);
            } else if gone {
                println!(
                    "Daemon pid={} version={} state=gone (last={} age={}s) ticks={} reconnects={} escapes={} stack_runs={} last={}",
                    st.pid,
                    st.version.as_deref().unwrap_or("-"),
                    st.state,
                    age_s,
                    st.ticks,
                    st.reconnects,
                    st.guard_escapes,
                    st.stack_runs,
                    st.last_event.as_deref().unwrap_or("-")
                );
            } else if !st.is_over() && !alive {
                println!(
                    "Daemon pid={} version={} state={} (stale {}s) ticks={} reconnects={} escapes={} stack_runs={} last={}",
                    st.pid,
                    st.version.as_deref().unwrap_or("-"),
                    st.state,
                    age_s,
                    st.ticks,
                    st.reconnects,
                    st.guard_escapes,
                    st.stack_runs,
                    st.last_event.as_deref().unwrap_or("-")
                );
            } else {
                println!(
                    "Daemon pid={} version={} state={} ticks={} reconnects={} escapes={} stack_runs={} last={}",
                    st.pid,
                    st.version.as_deref().unwrap_or("-"),
                    st.state,
                    st.ticks,
                    st.reconnects,
                    st.guard_escapes,
                    st.stack_runs,
                    st.last_event.as_deref().unwrap_or("-")
                );
            }
        }
        None => {
            if as_json {
                println!("null");
            } else {
                println!("No daemon status file at {}", path.display());
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn cmd_daemon_shadow(
    program: &str,
    character: Option<&str>,
    pid: Option<u64>,
    log_path: &Path,
    atlas: Option<PathBuf>,
    overlay_path: Option<PathBuf>,
    duration_s: Option<u64>,
    control: Option<PathBuf>,
    share: bool,
    as_json: bool,
) -> Result<()> {
    #[cfg(not(feature = "comms"))]
    if share {
        anyhow::bail!("--share requires a gmind binary built with the comms feature");
    }

    let resolved_overlay_path = overlay_path.or_else(|| default_overlay_path().ok());
    let sink = LogSink::spawn(log_path, "gmind-shadow")?;
    let mut share_guard = ShareGuard::default();
    let mut shutdown_sig = ShutdownSignals::new();
    let mut signaled: Option<&'static str> = None;

    let res: Result<Option<gmind_mission::ShadowReport>> = async {
        let overlay = match resolved_overlay_path.as_deref() {
            Some(p) if p.exists() => load_overlay_from(p)?,
            _ => load_default_overlay()?,
        };
        let signals = EventSignals::new();

        // Pipe 1: dedicated read-only subscribed event stream (no writer lease).
        let pipe1 = tokio::select! {
            biased;
            sig = shutdown_sig.recv() => {
                signaled = Some(sig);
                return Ok(None);
            }
            res = connect_authenticated(program, character, pid) => {
                res.context("connecting shadow Pipe 1 (events)")?
            }
        };
        let (inst1, event_client) = pipe1;
        sink.connected("shadow");
        let (subscribed, event_task) = tokio::select! {
            biased;
            sig = shutdown_sig.recv() => {
                signaled = Some(sig);
                return Ok(None);
            }
            res = signals.subscribe(event_client, Some(sink.clone())) => {
                res.context("subscribing shadow Pipe 1 to game events")?
            }
        };

        // Pipe 2: dedicated read-only staggered 1 Hz poller (no writer lease).
        let pipe2 = tokio::select! {
            biased;
            sig = shutdown_sig.recv() => {
                event_task.abort();
                signaled = Some(sig);
                return Ok(None);
            }
            res = connect_authenticated(program, character, pid) => {
                match res {
                    Ok(pair) => pair,
                    Err(err) => {
                        event_task.abort();
                        return Err(err).context("connecting shadow Pipe 2 (polls)");
                    }
                }
            }
        };
        let (_inst2, poll_client) = pipe2;
        let mut logged = LoggingClient::new(poll_client, sink.clone());

        #[cfg(feature = "comms")]
        if share {
            let (comms_cfg, roster) = comms_files(None, None)?;
            let share_sink = sink.clone();
            let tell = move |who: &str, failed: Option<&str>| {
                share_sink.write("decision", "ship_shown", json!({"to": who, "error": failed}));
                match failed {
                    None => eprintln!("shadow shows the ship to {who}"),
                    Some(why) => eprintln!("shadow cannot show the ship to {who}: {why}"),
                }
            };
            let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel();
            let task = tokio::spawn(gmind_comms::show_ship_read_only_until(
                comms_cfg,
                roster,
                log_path.to_owned(),
                gmind_comms::REPORT_EVERY,
                async move {
                    let _ = shutdown_rx.await;
                },
                tell,
            ));
            tokio::task::yield_now().await;
            share_guard = ShareGuard {
                shutdown: Some(shutdown_tx),
                show_task: Some(task),
                orders_task: None,
            };
        }

        let cfg = ShadowConfig {
            atlas_path: atlas.or_else(|| default_atlas_path().ok()),
            overlay_path: resolved_overlay_path,
            tick_interval: std::time::Duration::from_secs(1),
            max_ticks: 0,
            max_duration: duration_s.map(std::time::Duration::from_secs),
            control_file: control,
            character_id: inst1.character_id,
            character_name: inst1.character_name,
            subscribed_events: subscribed,
        };

        let report = tokio::select! {
            biased;
            sig = shutdown_sig.recv() => {
                signaled = Some(sig);
                None
            }
            res = run_shadow_session(&mut logged, &sink, signals, &cfg, &overlay) => Some(res),
        };
        event_task.abort();
        match report {
            Some(Ok(rep)) => Ok(Some(rep)),
            Some(Err(err)) => Err(err),
            None => Ok(None),
        }
    }
    .await;

    match res {
        Ok(Some(rep)) => {
            flush_stop_and_share(Some(&sink), &mut share_guard, None, None).await;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&rep)?);
            } else {
                println!(
                    "Shadow session complete: ticks={}, events={}, psf_snapshots={}, contacts={}, log={}",
                    rep.ticks,
                    rep.events_received,
                    rep.psf_snapshots_emitted,
                    rep.contacts_seen,
                    log_path.display()
                );
            }
            Ok(())
        }
        Ok(None) => {
            let reason = signaled.unwrap_or("signal: SIGINT");
            flush_stop_and_share(Some(&sink), &mut share_guard, Some(reason), Some(&mut shutdown_sig)).await;
            println!("Shadow stopped cleanly: {reason}");
            Ok(())
        }
        Err(err) => {
            let reason = format!("error: {err:#}");
            flush_stop_and_share(Some(&sink), &mut share_guard, Some(&reason), None).await;
            Err(err)
        }
    }
}

#[cfg(feature = "comms")]
const SHARE_FLUSH_GUARD_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(3_500);
const CLOSE_CONN_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(1_500);

#[derive(Default)]
struct ShareGuard {
    #[cfg(feature = "comms")]
    shutdown: Option<tokio::sync::oneshot::Sender<()>>,
    #[cfg(feature = "comms")]
    show_task: Option<tokio::task::JoinHandle<()>>,
    #[cfg(feature = "comms")]
    orders_task: Option<tokio::task::JoinHandle<()>>,
}

impl ShareGuard {
    async fn flush_and_stop(&mut self) {
        #[cfg(feature = "comms")]
        {
            if let Some(orders) = self.orders_task.take() {
                orders.abort();
            }
            if let Some(tx) = self.shutdown.take() {
                let _ = tx.send(());
            }
            if let Some(mut task) = self.show_task.take()
                && tokio::time::timeout(SHARE_FLUSH_GUARD_TIMEOUT, &mut task)
                    .await
                    .is_err()
            {
                task.abort();
            }
        }
    }
}

struct ShutdownSignals {
    #[cfg(unix)]
    sigterm: Option<tokio::signal::unix::Signal>,
    #[cfg(unix)]
    sigint: Option<tokio::signal::unix::Signal>,
    #[cfg(windows)]
    ctrl_c: Option<tokio::signal::windows::CtrlC>,
}

impl ShutdownSignals {
    fn new() -> Self {
        #[cfg(unix)]
        {
            use tokio::signal::unix::{SignalKind, signal};
            Self {
                sigterm: signal(SignalKind::terminate()).ok(),
                sigint: signal(SignalKind::interrupt()).ok(),
            }
        }
        #[cfg(windows)]
        {
            Self {
                ctrl_c: tokio::signal::windows::ctrl_c().ok(),
            }
        }
        #[cfg(not(any(unix, windows)))]
        {
            Self {}
        }
    }

    async fn recv(&mut self) -> &'static str {
        #[cfg(unix)]
        {
            tokio::select! {
                _ = async {
                    if let Some(ref mut s) = self.sigint {
                        s.recv().await;
                    } else {
                        let _ = tokio::signal::ctrl_c().await;
                    }
                } => "signal: SIGINT",
                _ = async {
                    if let Some(ref mut s) = self.sigterm {
                        s.recv().await;
                    } else {
                        std::future::pending::<()>().await;
                    }
                } => "signal: SIGTERM",
            }
        }
        #[cfg(windows)]
        {
            if let Some(ref mut c) = self.ctrl_c {
                c.recv().await;
            } else {
                let _ = tokio::signal::ctrl_c().await;
            }
            "signal: SIGINT"
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = tokio::signal::ctrl_c().await;
            "signal: SIGINT"
        }
    }
}

fn write_and_flush_stop(sink: Option<&LogSink>, write_reason: Option<&str>) {
    if let Some(sink) = sink {
        if let Some(reason) = write_reason {
            sink.write("decision", "daemon_stopped", json!({"reason": reason}));
        }
        sink.flush();
    }
}

async fn flush_stop_and_share(
    sink: Option<&LogSink>,
    share_guard: &mut ShareGuard,
    write_reason: Option<&str>,
    extra_signal: Option<&mut ShutdownSignals>,
) {
    write_and_flush_stop(sink, write_reason);
    if let Some(signals) = extra_signal {
        tokio::select! {
            biased;
            _ = signals.recv() => {}
            _ = share_guard.flush_and_stop() => {}
        }
    } else {
        share_guard.flush_and_stop().await;
    }
}

/// Hands what the daemon logs to those to whom the owner shows the ship, and puts on its stack what those of them order
/// who may fly it, whoever that is at the time.
#[cfg(feature = "comms")]
async fn serve_shares(
    cfg: &DaemonConfig,
    overlay: &gmind_mission::LocalOverlay,
    shields_out: Option<PathBuf>,
    log: Option<(&Path, &LogSink)>,
) -> Result<ShareGuard> {
    let (config, roster) = comms_files(None, None)?;
    let cockpit = gmind_comms::Cockpit {
        config: config.clone(),
        roster: roster.clone(),
        stack: cfg.stack_file.clone(),
        status: cfg.status_file.clone(),
        missions: default_missions_dir()?,
        overlay: cfg.overlay_path.clone(),
        overlay_cache: gmind_comms::OverlayCache::seeded(overlay.clone()),
        shields_out,
        is_seen: log.is_some(),
    };
    let sink = log.map(|(_, sink)| sink.clone());
    let tell = move |name: &str, record: Value, words: &str| {
        eprintln!("{words}");
        if let Some(sink) = &sink {
            sink.write("decision", name, record);
        }
    };
    // Nothing that has lapsed while no daemon ran may fly now.
    cockpit.take_off_lapsed(&tell).await?;
    let Some((log, sink)) = log else {
        return Ok(ShareGuard::default());
    };
    let orders_task = tokio::spawn(cockpit.take_orders(tell));

    let sink = sink.clone();
    let tell = move |who: &str, failed: Option<&str>| {
        sink.write("decision", "ship_shown", json!({"to": who, "error": failed}));
        match failed {
            None => eprintln!("the daemon shows the ship to {who}"),
            Some(why) => eprintln!("the daemon cannot show the ship to {who}: {why}"),
        }
    };
    let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel();
    let show_task = tokio::spawn(gmind_comms::show_ship_until(
        config,
        roster,
        log.to_owned(),
        gmind_comms::REPORT_EVERY,
        async move {
            let _ = shutdown_rx.await;
        },
        tell,
    ));
    tokio::task::yield_now().await;
    Ok(ShareGuard {
        shutdown: Some(shutdown_tx),
        show_task: Some(show_task),
        orders_task: Some(orders_task),
    })
}

/// Connects the daemon to a live client matching `(character, pid)`. When `character` is set
/// and no in-game client matches by name yet, checks live clients sitting at character selection
/// (`character_name == None`) via `list_characters` so the daemon can enter the game unattended.
/// Returns `(instance, client)` on success, or `(err, session_state_payload)` describing why the
/// daemon is waiting (`game_closed`, `game_unreachable`, `no_character`, or `character_select`).
async fn connect_daemon_authenticated(
    program: &str,
    character: Option<&str>,
    pid: Option<u64>,
) -> std::result::Result<(Instance, Client), (anyhow::Error, serde_json::Value)> {
    match connect_authenticated(program, character, pid).await {
        Ok(conn) => Ok(conn),
        Err(err) => {
            let list = match instances() {
                Ok(list) => list,
                Err(_) => return Err((err, json!({"state": "game_closed"}))),
            };
            if list.is_empty() {
                return Err((err, json!({"state": "game_closed"})));
            }
            let want_char = character.map(str::trim).filter(|s| !s.is_empty());
            let record = want_char
                .and_then(|c| load_token(program, Some(c)).ok())
                .or_else(|| load_token(program, None).ok());
            let candidates: Vec<Instance> = list
                .into_iter()
                .filter(|i| pid.is_none_or(|p| i.pid == p) && i.character_name.is_none())
                .collect();
            if candidates.is_empty() {
                return Err((err, json!({"state": "game_unreachable"})));
            }
            let mut saw_no_character = false;
            let mut saw_char_select: Option<serde_json::Value> = None;
            if let Some(record) = record {
                for inst in candidates {
                    let Ok(mut client) = Client::connect(&inst).await else {
                        continue;
                    };
                    client.login_record(&record);
                    if let Ok(lf) = lease_file(&record) {
                        client.lend_through(lf);
                    }
                    match client.call("list_characters", json!({})).await {
                        Ok(chars) if chars["in_game"].is_null() => {
                            let list_arr = chars["characters"].as_array();
                            let count = list_arr.map_or(0, Vec::len);
                            let matched = match want_char {
                                Some(w) => list_arr.into_iter().flatten().any(|c| {
                                    c["name"].as_str().is_some_and(|n| n.eq_ignore_ascii_case(w))
                                }),
                                None => count == 1,
                            };
                            if matched {
                                return Ok((inst, client));
                            }
                            saw_char_select = Some(json!({
                                "state": "character_select",
                                "action": "waiting",
                                "wait_reason": if count > 1 { "multiple_characters" } else { "no_matching_character" },
                                "characters_count": count,
                            }));
                        }
                        Ok(_) => {}
                        Err(call_err) => {
                            let low = format!("{call_err:#}").to_ascii_lowercase();
                            if low.contains("no_character") || low.contains("no character") {
                                saw_no_character = true;
                            }
                        }
                    }
                }
            }
            let state = saw_char_select.unwrap_or_else(|| {
                if saw_no_character {
                    json!({"state": "no_character"})
                } else {
                    json!({"state": "game_unreachable"})
                }
            });
            Err((err, state))
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn cmd_daemon_run(
    program: &str,
    character: Option<&str>,
    pid: Option<u64>,
    stack: PathBuf,
    control: Option<PathBuf>,
    status: Option<PathBuf>,
    atlas: Option<PathBuf>,
    overlay_path: Option<PathBuf>,
    duel_policy_path: Option<PathBuf>,
    shields_path: Option<PathBuf>,
    hook_specs: &[String],
    detour_hook_spec: Option<&str>,
    detour_hook_timeout_ms: u64,
    sightings: &[PathBuf],
    render_off: bool,
    deadman_timeout_s: u64,
    fallback_cmd: Option<&str>,
    on_client_exit: Option<&str>,
    client_exit_after_s: u64,
    stop_only: bool,
    no_auto_resume: bool,
    log_path: Option<&Path>,
) -> Result<()> {
    let mut cfg = DaemonConfig::with_defaults(stack)?;
    if let Some(c) = control {
        cfg.control_file = c;
    }
    if let Some(s) = status {
        cfg.status_file = s;
    }
    if let Some(a) = atlas {
        cfg.atlas_path = Some(a);
    }
    if let Some(o) = overlay_path {
        cfg.overlay_path = Some(o);
    }
    if let Some(dp) = duel_policy_path {
        cfg.duel_policy_path = Some(dp);
    }
    if let Some(sp) = shields_path {
        cfg.shields_path = Some(sp);
    }
    cfg.render_off = render_off;
    cfg.auto_update_fetcher = Some(AutoUpdateFetcher::new(crate::update::fetch_staged_auto_update));

    // Enforce single-instance ownership on this status file before starting background tasks,
    // opening the shared log, or touching control files so two daemons never race over the same
    // ship or files.
    let status_lock_path = gmind_mission::daemon_status_lock_path(&cfg.status_file);
    let _status_lock = match gmind_mission::DaemonInstanceLock::acquire(
        &status_lock_path,
        None,
        &cfg.stack_file,
    )? {
        Ok(guard) => guard,
        Err(holder) => {
            eprintln!(
                "Refusing to start a second gmind daemon for {} ({holder}). Stop the existing daemon first.",
                cfg.status_file.display()
            );
            std::process::exit(gmind_mission::DAEMON_ALREADY_RUNNING_EXIT_CODE);
        }
    };

    let sink = log_path
        .and_then(|p| LogSink::spawn(p, "gmind-daemon").ok());
    let mut share_guard = ShareGuard::default();
    let mut shutdown_sig = ShutdownSignals::new();

    let run_result: Result<Option<i32>> = async {
        for spec in hook_specs {
            cfg.hooks.push(PluginHook::parse_spec(spec)?);
        }
        if let Some(spec) = detour_hook_spec {
            cfg.detour_hook = Some(
                WaypointDetourHook::parse_spec(spec)?
                    .with_timeout(std::time::Duration::from_millis(detour_hook_timeout_ms)),
            );
        }

        let overlay = match cfg.overlay_path.as_deref() {
            Some(p) if p.exists() => load_overlay_from(p)?,
            _ => load_default_overlay()?,
        };
        overlay.fuel.load_home_mission()?;

        #[cfg(feature = "comms")]
        {
            let resolved_shields = ShieldFeed::resolve_path(
                cfg.shields_path.as_deref(),
                overlay.shields_path.as_deref(),
                cfg.overlay_path.as_deref(),
            );
            share_guard = serve_shares(&cfg, &overlay, resolved_shields, log_path.zip(sink.as_ref())).await?;
            if let Some(overlay_file) = cfg.overlay_path.clone()
                && let Ok((comms_cfg, _)) = comms_files(None, None)
            {
                let sink_fetch = sink.clone();
                let tell_fetch = move |name: &str, record: Value, words: &str| {
                    eprintln!("{words}");
                    if let Some(sink) = &sink_fetch {
                        sink.write("decision", name, record);
                    }
                };
                tokio::spawn(gmind_comms::run_fetch_loop(comms_cfg, overlay_file, tell_fetch));
            }
        }
        #[cfg(not(feature = "comms"))]
        if !overlay.fetch.is_empty() {
            let msg = "overlay.toml configures [[fetch]], but this gmind binary was built without the comms feature";
            eprintln!("{msg}");
            if let Some(ref sink) = sink {
                sink.write("decision", "fetch_unavailable", json!({"entries": overlay.fetch.len(), "reason": msg}));
            }
        }

        // Clear any stale one-shot binary-swap request left behind from a prior daemon instance so
        // a freshly started daemon never exits immediately on tick 1 (preserving `Park` holds).
        if gmind_mission::swap_requested(&cfg.control_file).is_some() {
            clear_control_file(&cfg.control_file);
        }

        let mut sighting_paths: Vec<PathBuf> = sightings.to_vec();
        if let Some(dir) = cfg.status_file.parent().filter(|p| !p.as_os_str().is_empty()) {
            let sibling = dir.join("sightings.ndjson");
            if !sighting_paths.iter().any(|p| p == &sibling) {
                sighting_paths.push(sibling);
            }
        }
        let sightings = Sightings::of(&sighting_paths);
        let mut pinned_character: Option<String> = character.map(str::to_owned);
        if pinned_character.is_none()
            && pid.is_none()
            && let Ok(Some(prior)) = gmind_mission::read_daemon_status(&cfg.status_file)
        {
            pinned_character = prior.character_name;
        }
        let mut reconnect = ReconnectState::default();
        let mut session_state = gmind_mission::SessionStateTracker::default();
        loop {
            if let Some(reason) = stop_requested(&cfg.control_file) {
                clear_control_file(&cfg.control_file);
                flush_stop_and_share(sink.as_ref(), &mut share_guard, Some(&reason), Some(&mut shutdown_sig)).await;
                println!("Daemon stopped cleanly: {reason}");
                return Ok(None);
            }

            let started = std::time::Instant::now();
            let dead_man = DeadMan {
                after: (deadman_timeout_s > 0).then(|| std::time::Duration::from_secs(deadman_timeout_s)),
                hooks: cfg.hooks.clone(),
                fallback_cmd: fallback_cmd.map(str::to_owned),
            };
            // The session claims the lease only while something is under way.
            // Before opening control pipes, claim the canonical per-game-client OS lock so a second
            // daemon (even from a different binary or --status path) never flies the same ship.
            let mut connect_state: Option<serde_json::Value> = None;
            let connect_result = tokio::select! {
                biased;
                sig_reason = shutdown_sig.recv() => {
                    flush_stop_and_share(sink.as_ref(), &mut share_guard, Some(sig_reason), Some(&mut shutdown_sig)).await;
                    println!("Daemon stopped cleanly: {sig_reason}");
                    return Ok(None);
                }
                res = connect_daemon_authenticated(program, pinned_character.as_deref(), pid) => res,
            };
            let opened = match connect_result {
                Ok((inst, client)) => {
                    let endpoint = inst.endpoint.to_string();
                    let game_lock_path = gmind_mission::daemon_game_lock_path(inst.pid, &endpoint)?;
                    match gmind_mission::DaemonInstanceLock::acquire(
                        &game_lock_path,
                        Some(inst.pid),
                        &cfg.stack_file,
                    )? {
                        Ok(game_lock) => {
                            let open_res = tokio::select! {
                                biased;
                                sig_reason = shutdown_sig.recv() => {
                                    flush_stop_and_share(sink.as_ref(), &mut share_guard, Some(sig_reason), Some(&mut shutdown_sig)).await;
                                    println!("Daemon stopped cleanly: {sig_reason}");
                                    return Ok(None);
                                }
                                res = Connections::open((inst, client), DAEMON_CONTROLLER_ID, false, sink.clone(), dead_man) => res,
                            };
                            match open_res {
                                Ok(flown) => Ok((flown, game_lock)),
                                Err(err) => Err(err),
                            }
                        }
                        Err(holder) => {
                            drop(client);
                            let msg = format!(
                                "Refusing to guard game client pid {}: another gmind daemon is already running ({holder})",
                                inst.pid
                            );
                            eprintln!("{msg}");
                            if let Some(ref sink) = sink {
                                sink.write(
                                    "decision",
                                    "daemon_refused_duplicate",
                                    json!({"game_pid": inst.pid, "reason": msg}),
                                );
                            }
                            flush_stop_and_share(sink.as_ref(), &mut share_guard, None, None).await;
                            return Ok(Some(gmind_mission::DAEMON_ALREADY_RUNNING_EXIT_CODE));
                        }
                    }
                }
                Err((refused, state_payload)) => {
                    connect_state = Some(state_payload);
                    Err(refused)
                }
            };
            let is_connected = opened.is_ok();
            let ended = match opened {
                Ok((mut flown, _game_lock)) => {
                    reconnect.note_connected();
                    if pinned_character.is_none() && pid.is_none() {
                        pinned_character = flown.character_name.clone();
                    }
                    let mut options = RunOptions {
                        auto_escape: !stop_only,
                        auto_resume: !no_auto_resume,
                        log: sink.clone(),
                        detour_hook: cfg.detour_hook.clone(),
                        messenger: messenger(),
                        instance_id: flown.instance_id.clone(),
                        client_pid: flown.client_pid,
                        character_name: flown.character_name.clone().or_else(|| pinned_character.clone()),
                        ..RunOptions::by(overlay.clone())
                    };
                    options.limits.self_character_id = flown.character_id;
                    options.limits.sightings = sightings.clone();
                    if let Some(ref sp) = cfg.shields_path {
                        options.limits.shield_feed = Some(Arc::new(ShieldFeed::new(sp.clone())));
                    }
                    let (signals, heartbeat) = (Arc::clone(&flown.signals), Arc::clone(&flown.heartbeat));
                    let signaled: Option<&'static str>;
                    let ended = {
                        let session = run_arbiter_daemon_session(
                            &mut flown.client,
                            &cfg,
                            &options,
                            reconnect.reconnects,
                            signals,
                            heartbeat,
                        );
                        tokio::pin!(session);
                        tokio::select! {
                            biased;
                            sig_reason = shutdown_sig.recv() => {
                                signaled = Some(sig_reason);
                                None
                            }
                            res = &mut session => {
                                signaled = None;
                                Some(res)
                            }
                        }
                    };
                    if let Some(sig_reason) = signaled {
                        // Persist daemon_stopped immediately before closing a potentially hung
                        // game connection, then close connections and flush comms in parallel with
                        // bounded timeouts (interrupted immediately by a second signal).
                        write_and_flush_stop(sink.as_ref(), Some(sig_reason));
                        let cleanup = async {
                            let close_fut = flown.close_within(CLOSE_CONN_TIMEOUT);
                            let share_fut = share_guard.flush_and_stop();
                            tokio::join!(close_fut, share_fut);
                        };
                        tokio::select! {
                            biased;
                            _ = shutdown_sig.recv() => {}
                            _ = cleanup => {}
                        }
                        println!("Daemon stopped cleanly: {sig_reason}");
                        return Ok(None);
                    }
                    let ended = ended.expect("session branch completed");
                    if ended.is_err() && let Some(sink) = &sink { sink.disconnected(); }
                    flown.close_within(CLOSE_CONN_TIMEOUT).await;
                    if ended.is_ok() && let Some(sink) = &sink { sink.flush(); }
                    ended
                }
                Err(err) => Err(err),
            };
            let err = match ended {
                Ok(rep) => {
                    let extra_reason = rep.stop_reason.is_none().then_some("session ended cleanly");
                    flush_stop_and_share(sink.as_ref(), &mut share_guard, extra_reason, Some(&mut shutdown_sig)).await;
                    if let Some(code) = rep.exit_code {
                        println!(
                            "Daemon exiting for supervised swap (code={}, ticks={}, escapes={}, stack_runs={})",
                            code, rep.ticks, rep.guard_escapes, rep.stack_runs
                        );
                        return Ok(Some(code));
                    }
                    println!(
                        "Daemon exited cleanly (ticks={}, escapes={}, stack_runs={})",
                        rep.ticks, rep.guard_escapes, rep.stack_runs
                    );
                    return Ok(None);
                }
                Err(err) => err,
            };
            let wait = reconnect.record_disconnect(started.elapsed());
            if let Some(ref sink) = sink {
                let state_payload = connect_state.unwrap_or_else(|| {
                    let low = format!("{err:#}").to_ascii_lowercase();
                    if low.contains("no_character") || low.contains("no character") {
                        json!({"state": "no_character"})
                    } else {
                        json!({"state": "game_unreachable"})
                    }
                });
                if let Some(payload) = session_state.update(state_payload, tokio::time::Instant::now()) {
                    sink.write("decision", "session_state", payload);
                    sink.flush_within(std::time::Duration::from_secs(2));
                }
            }
            if is_connected {
                let payload = json!({"error": format!("{err:#}"), "wait_s": wait.as_secs()});
                if let Some(ref sink) = sink {
                    sink.write("decision", "daemon_disconnected", payload.clone());
                    sink.flush_within(std::time::Duration::from_secs(2));
                }
                for hook in &cfg.hooks {
                    let _ = hook.invoke("reconnect", &payload);
                }
                eprintln!("daemon connection lost ({err:#}); reconnecting within {} s", wait.as_secs());
            } else {
                eprintln!("daemon waiting for game client ({err:#}); retrying within {} s", wait.as_secs());
            }
            if let Some(cmd) = on_client_exit
                && reconnect.should_trigger_client_exit(
                    now_unix_ms(),
                    std::time::Duration::from_secs(client_exit_after_s),
                    std::time::Duration::from_secs(DEFAULT_CLIENT_EXIT_COOLDOWN_S),
                )
            {
                let payload = json!({"error": format!("{err:#}"), "disconnected_after_s": client_exit_after_s});
                for hook in &cfg.hooks {
                    let _ = hook.invoke("client_exit", &payload);
                }
                if let Err(spawn_err) = spawn_detached_command(cmd, "client_exit", &payload) {
                    eprintln!("daemon --on-client-exit failed: {spawn_err:#}");
                }
            }
            tokio::select! {
                biased;
                sig_reason = shutdown_sig.recv() => {
                    flush_stop_and_share(sink.as_ref(), &mut share_guard, Some(sig_reason), Some(&mut shutdown_sig)).await;
                    println!("Daemon stopped cleanly: {sig_reason}");
                    return Ok(None);
                }
                _ = wait_for_client(wait) => {}
            }
        }
    }
    .await;

    match run_result {
        Ok(Some(code)) => {
            drop(_status_lock);
            std::process::exit(code);
        }
        Ok(None) => Ok(()),
        Err(err) => {
            let reason = format!("error: {err:#}");
            flush_stop_and_share(sink.as_ref(), &mut share_guard, Some(&reason), None).await;
            Err(err)
        }
    }
}

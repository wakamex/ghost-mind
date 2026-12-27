//! Real OS-level binary swap, detached restart, rollback, and auto-update CLI test.
//!
//! Runs natively on Linux, macOS, and Windows under `cargo test --workspace` using real OS
//! executables (this compiled test binary as a stub daemon + the compiled `gmind` binary).

use gmind_client::process_alive;
use gmind_mission::{
    DaemonStatus, SwapOptions, auto_update_path, clear_control_file, execute_daemon_swap,
    load_auto_update, read_daemon_status, stop_requested, swap_requested, write_stop_request,
};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

fn write_status(status_file: &Path, status: &DaemonStatus) {
    let bytes = serde_json::to_vec_pretty(status).unwrap();
    gmind_mission::ghost_world::atomic_write_file(status_file, &bytes).unwrap();
}

/// Acts as a real OS daemon process that writes `DaemonStatus` with `ticks >= 1` and handles
/// graceful `Swap` and `Stop` control-file handoffs.
fn run_stub_daemon(status_file: &Path, control_file: &Path) {
    let mut status = DaemonStatus::for_current_process("arbiter", 0, Some("started".into()));
    status.ticks = 1;
    status.updated_ms = now_ms();
    write_status(status_file, &status);

    let deadline = Instant::now() + Duration::from_secs(60);
    while Instant::now() < deadline {
        if let Some(reason) = stop_requested(control_file) {
            clear_control_file(control_file);
            status.state = "stopped".into();
            status.last_event = Some(format!("stop: {reason}"));
            status.updated_ms = now_ms();
            write_status(status_file, &status);
            return;
        }
        if let Some(reason) = swap_requested(control_file) {
            clear_control_file(control_file);
            status.state = "ready_for_swap".into();
            status.last_event = Some(format!("swap: {reason}"));
            status.updated_ms = now_ms();
            write_status(status_file, &status);
            return;
        }
        status.ticks += 1;
        status.updated_ms = now_ms();
        write_status(status_file, &status);
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn exe_ext() -> &'static str {
    if cfg!(windows) { ".exe" } else { "" }
}

fn wait_for_pid_exit(pid: u32, timeout: Duration) {
    let deadline = Instant::now() + timeout;
    while process_alive(u64::from(pid)) && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(!process_alive(u64::from(pid)), "process {pid} still alive after stop");
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--list") {
        println!("real_swap: test");
        return;
    }
    if args.first().map(String::as_str) == Some("--version") {
        println!("gmind 0.5.0+stub");
        return;
    }
    if args.first().map(String::as_str) == Some("--stub-daemon") {
        let status_file = PathBuf::from(&args[1]);
        let control_file = PathBuf::from(&args[2]);
        run_stub_daemon(&status_file, &control_file);
        return;
    }
    // Respect `cargo test --workspace <filter>` positional filters so unrelated filtered runs skip this binary.
    let filters: Vec<&str> = args
        .iter()
        .map(String::as_str)
        .filter(|a| !a.starts_with('-'))
        .collect();
    if !filters.is_empty() && !filters.iter().any(|f| "real_swap".contains(f)) {
        return;
    }

    let tmp_root = std::env::temp_dir().join(format!(
        "gmind_real_swap_{}_{}",
        std::process::id(),
        now_ms()
    ));
    std::fs::create_dir_all(&tmp_root).unwrap();

    let result = std::panic::catch_unwind(|| run_real_swap_suite(&tmp_root));
    let _ = std::fs::remove_dir_all(&tmp_root);
    if let Err(payload) = result {
        std::panic::resume_unwind(payload);
    }
    println!("real_swap: ok (swap + detached restart + rollback + skip list + CLI --auto)");
}

fn run_real_swap_suite(dir: &Path) {
    let ext = exe_ext();
    let self_exe = std::env::current_exe().unwrap();
    let gmind_bin = PathBuf::from(env!("CARGO_BIN_EXE_gmind"));

    let status_file = dir.join("daemon.status.json");
    let control_file = dir.join("daemon.control.json");
    let target_exe = dir.join(format!("gmind_live{ext}"));
    let staged_v2 = dir.join(format!("gmind_v2{ext}"));

    std::fs::copy(&self_exe, &target_exe).unwrap();
    std::fs::copy(&self_exe, &staged_v2).unwrap();

    // 1. Verify `gmind update --edge --auto` and `--auto-off` persist auto_update.json cleanly.
    let enable = Command::new(&gmind_bin)
        .args([
            "update",
            "--edge",
            "--auto",
            "--auto-interval-s",
            "90",
            "--status",
        ])
        .arg(&status_file)
        .output()
        .unwrap();
    assert!(enable.status.success(), "update --edge --auto failed: {}", String::from_utf8_lossy(&enable.stderr));
    let cfg = load_auto_update(&status_file).expect("auto_update.json written");
    assert!(cfg.enabled);
    assert_eq!(cfg.channel, "edge");
    assert_eq!(cfg.interval_s, 90);
    assert!(auto_update_path(&status_file).exists());

    // 2. Launch real stub daemon v1 from target_exe and wait for ticks >= 1.
    let mut v1 = Command::new(&target_exe)
        .arg("--stub-daemon")
        .arg(&status_file)
        .arg(&control_file)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let v1_pid = v1.id();
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
        if read_daemon_status(&status_file)
            .ok()
            .flatten()
            .is_some_and(|st| st.pid == v1_pid && st.ticks >= 1)
        {
            break;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    assert_eq!(read_daemon_status(&status_file).unwrap().unwrap().pid, v1_pid);

    // 3. Perform REAL atomic binary swap v1 -> v2 + detached restart on this OS.
    let swap_ok = execute_daemon_swap(&SwapOptions {
        control_file: control_file.clone(),
        status_file: status_file.clone(),
        reason: "auto-update to edge-v2test".into(),
        wait: true,
        replace_with: Some(staged_v2.clone()),
        target_exe: Some(target_exe.clone()),
        verify: false,
        verify_duration_s: 0,
        program: "gmind".into(),
        character: None,
        pid: None,
        timeout: Duration::from_secs(15),
        no_relaunch: false,
        safe_only: false,
        skip_on_fail: Some("v2test".into()),
    })
    .expect("real swap v1 -> v2 must succeed");
    let _ = v1.wait();
    assert!(swap_ok.replaced);
    assert!(swap_ok.relaunched);
    assert!(swap_ok.waited_ready);
    assert_eq!(swap_ok.old_pid, Some(v1_pid));
    let v2_pid = swap_ok.new_pid.expect("new_pid populated");
    assert_ne!(v2_pid, v1_pid);
    assert!(process_alive(u64::from(v2_pid)), "relaunched v2 daemon must be alive");
    assert!(
        swap_ok.backup_exe.as_deref().is_some_and(Path::exists),
        "previous binary backup must be kept"
    );

    // 4. Swap to a REAL signed binary (`gmind`) that passes `--version` but exits non-zero when
    // launched with `--stub-daemon ...`: must roll back to v2, relaunch v2, and record `badsha1` in skipped.
    let staged_bad = dir.join(format!("gmind_bad{ext}"));
    std::fs::copy(&gmind_bin, &staged_bad).unwrap();
    let rollback_err = execute_daemon_swap(&SwapOptions {
        control_file: control_file.clone(),
        status_file: status_file.clone(),
        reason: "auto-update to edge-badsha1".into(),
        wait: true,
        replace_with: Some(staged_bad),
        target_exe: Some(target_exe.clone()),
        verify: false,
        verify_duration_s: 0,
        program: "gmind".into(),
        character: None,
        pid: None,
        timeout: Duration::from_secs(15),
        no_relaunch: false,
        safe_only: false,
        skip_on_fail: Some("badsha1".into()),
    })
    .expect_err("failing binary swap must fail and roll back");
    let msg = format!("{rollback_err:#}");
    assert!(
        msg.contains("the old one is back in its place"),
        "expected rollback message, got: {msg}"
    );

    // Verify the rolled-back daemon came back up with a live PID and ticks >= 1.
    let restored = read_daemon_status(&status_file).unwrap().unwrap();
    assert_ne!(restored.pid, v2_pid);
    assert!(process_alive(u64::from(restored.pid)), "rolled-back daemon must be alive");
    assert!(restored.ticks >= 1);

    // Verify `badsha1` is recorded in auto_update.json's `skipped` list while `enabled` remains true.
    let after = load_auto_update(&status_file).unwrap();
    assert!(after.enabled);
    assert!(after.skipped.iter().any(|s| s == "badsha1"), "skipped={:?}", after.skipped);
    assert!(after.last_error.is_some());

    // 5. Verify `--auto-off` disables auto-update while preserving `skipped`.
    let disable = Command::new(&gmind_bin)
        .args(["update", "--auto-off", "--status"])
        .arg(&status_file)
        .output()
        .unwrap();
    assert!(disable.status.success());
    let off = load_auto_update(&status_file).unwrap();
    assert!(!off.enabled);
    assert!(off.skipped.iter().any(|s| s == "badsha1"));

    // Cleanly stop the rolled-back daemon process so no stray process remains.
    write_stop_request(&control_file, "real_swap test complete").unwrap();
    wait_for_pid_exit(restored.pid, Duration::from_secs(10));
}

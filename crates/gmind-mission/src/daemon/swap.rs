use super::*;

/// Structured result returned by `execute_daemon_swap`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SwapReport {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub old_pid: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub new_pid: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub old_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub new_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_exe: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backup_exe: Option<PathBuf>,
    pub verified: bool,
    pub waited_ready: bool,
    pub replaced: bool,
    pub relaunched: bool,
}

/// Configuration for `execute_daemon_swap`.
#[derive(Debug, Clone)]
pub struct SwapOptions {
    pub control_file: PathBuf,
    pub status_file: PathBuf,
    pub reason: String,
    pub wait: bool,
    pub replace_with: Option<PathBuf>,
    pub target_exe: Option<PathBuf>,
    pub verify: bool,
    pub verify_duration_s: u64,
    pub program: String,
    pub character: Option<String>,
    pub pid: Option<u64>,
    /// For the old daemon to leave, and again for the next one to look at the game.
    pub timeout: Duration,
    pub no_relaunch: bool,
    /// When `true`, the running daemon refuses to hand over unless it is at a full auto-update
    /// safe rest moment (at rest in shade, no active mission/cast/lock/fire/untrusted player).
    pub safe_only: bool,
    /// Optional build identifier (short SHA or tag) recorded into `auto_update.json`'s `skipped`
    /// list if the staged binary fails verification or fails to come up and report after swap.
    pub skip_on_fail: Option<String>,
}

/// Verifies a staged `gmind` binary before swapping: always checks `--version` so we know the
/// binary executes cleanly and prints its version/SHA, and when `shadow_duration_s > 0`, runs a
/// read-only shadow observer + `replay --wire` check against the live game pipe before touching
/// the running daemon.
pub fn verify_staged_binary(
    staged_exe: &Path,
    program: &str,
    character: Option<&str>,
    pid: Option<u64>,
    shadow_duration_s: u64,
) -> Result<String> {
    if !staged_exe.exists() {
        anyhow::bail!("staged binary does not exist: {}", staged_exe.display());
    }
    let mut ver_cmd = Command::new(staged_exe);
    ver_cmd.arg("--version");
    ghost_world::hide_console_window(&mut ver_cmd);
    let ver_out = ver_cmd
        .output()
        .with_context(|| format!("running {} --version", staged_exe.display()))?;
    if !ver_out.status.success() {
        anyhow::bail!(
            "staged binary {} --version failed (rc={:?}): {}",
            staged_exe.display(),
            ver_out.status.code(),
            String::from_utf8_lossy(&ver_out.stderr).trim()
        );
    }
    let version = String::from_utf8_lossy(&ver_out.stdout).trim().to_owned();

    if shadow_duration_s > 0 {
        let tmp_log = std::env::temp_dir().join(format!(
            "gmind_preswap_shadow_{}_{}.ndjson",
            std::process::id(),
            now_ms()
        ));
        let mut cmd = Command::new(staged_exe);
        cmd.args(["--program", program]);
        if let Some(ch) = character {
            cmd.args(["--character", ch]);
        }
        if let Some(p) = pid {
            cmd.args(["--pid", &p.to_string()]);
        }
        cmd.args([
            "daemon",
            "shadow",
            "--duration",
            &shadow_duration_s.to_string(),
            "--log",
        ]);
        cmd.arg(&tmp_log);
        ghost_world::hide_console_window(&mut cmd);
        let shadow_out = cmd
            .output()
            .with_context(|| format!("running pre-swap shadow check with {}", staged_exe.display()))?;
        if !shadow_out.status.success() {
            let _ = std::fs::remove_file(&tmp_log);
            anyhow::bail!(
                "pre-swap shadow check failed (live daemon untouched): {}",
                String::from_utf8_lossy(&shadow_out.stderr).trim()
            );
        }
        let mut replay_cmd = Command::new(staged_exe);
        replay_cmd
            .args(["replay", "--wire", "--zero-diff", "--logs"])
            .arg(&tmp_log);
        ghost_world::hide_console_window(&mut replay_cmd);
        let replay_out = replay_cmd
            .output()
            .with_context(|| format!("running pre-swap wire replay with {}", staged_exe.display()))?;
        let _ = std::fs::remove_file(&tmp_log);
        if !replay_out.status.success() {
            anyhow::bail!(
                "pre-swap wire replay failed (live daemon untouched): {}",
                String::from_utf8_lossy(&replay_out.stderr).trim()
            );
        }
    }

    Ok(version)
}

/// A program that has taken the place of another, whose file lies in the same folder under another name.
pub(super) struct Replacement {
    target_exe: PathBuf,
    pub(super) backup_exe: PathBuf,
    /// Where the new file lay before it was at `target_exe`.
    staging: PathBuf,
}

impl Replacement {
    /// Puts a copy of `staged_exe` at `target_exe`. The old program can run all the while, also on Windows, which only
    /// keeps its file from being removed or overwritten. On an error it is in its place as before.
    pub(super) fn make(staged_exe: &Path, target_exe: &Path) -> Result<Self> {
        if !staged_exe.exists() {
            anyhow::bail!("staged binary not found: {}", staged_exe.display());
        }
        if let (Ok(a), Ok(b)) = (
            std::fs::canonicalize(staged_exe),
            std::fs::canonicalize(target_exe),
        ) && a == b
        {
            anyhow::bail!(
                "staged binary and target binary are the same file: {}",
                target_exe.display()
            );
        }
        if let Some(folder) = target_exe.parent() {
            std::fs::create_dir_all(folder)?;
        }
        let made = Self {
            target_exe: target_exe.to_owned(),
            backup_exe: free_backup(target_exe),
            staging: beside(target_exe, &format!(".new.{}", std::process::id())),
        };
        made.put_in_place(staged_exe).inspect_err(|_| {
            let _ = std::fs::remove_file(&made.staging);
        })?;
        Ok(made)
    }

    fn put_in_place(&self, staged_exe: &Path) -> Result<()> {
        std::fs::copy(staged_exe, &self.staging).with_context(|| {
            format!("copying staged binary {} -> {}", staged_exe.display(), self.staging.display())
        })?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&self.staging, std::fs::Permissions::from_mode(0o755));
        }
        take_place(&self.staging, &self.target_exe, &self.backup_exe)
    }

    /// Puts the old program back into its place, whether the new one runs or not.
    pub(super) fn undo(&self) -> Result<()> {
        if self.backup_exe.exists() {
            take_place(&self.backup_exe, &self.target_exe, &self.staging)?;
        } else {
            move_file(&self.target_exe, &self.staging)?;
        }
        let _ = std::fs::remove_file(&self.staging);
        Ok(())
    }
}

/// The path of a file beside this one, whose name begins with that of this one.
pub(super) fn beside(file: &Path, ending: &str) -> PathBuf {
    let mut name = file.as_os_str().to_owned();
    name.push(ending);
    name.into()
}

/// A free name for a program that has to make room: `<target>.bak`, or `<target>.bak2` and so on while a process still
/// runs from an older one, because Windows does not remove its file. All others are removed.
pub(super) fn free_backup(target_exe: &Path) -> PathBuf {
    let backup = |n: u32| beside(target_exe, &if n == 1 { ".bak".to_owned() } else { format!(".bak{n}") });
    for n in 1..10 {
        let _ = std::fs::remove_file(backup(n));
    }
    (1..).map(backup).find(|path| !path.exists()).expect("a file name with one of these numbers is free")
}

/// Moves the file `new` to `place`, and the one that is there, if any, to `aside`. On an error that one is back.
pub(super) fn take_place(new: &Path, place: &Path, aside: &Path) -> Result<()> {
    let had_one = place.exists();
    if had_one {
        move_file(place, aside)?;
    }
    move_file(new, place).or_else(|err| {
        if had_one {
            move_file(aside, place).with_context(|| format!("{err:#}, and nothing is at {} now", place.display()))?;
        }
        Err(err)
    })
}

/// Renames a file. For up to 5 s it tries again while another program holds the file open, as a virus scanner on Windows
/// does with a program that it has not seen before.
pub(super) fn move_file(from: &Path, to: &Path) -> Result<()> {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        match std::fs::rename(from, to) {
            Err(err) if err.kind() != std::io::ErrorKind::NotFound && Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(100));
            }
            done => {
                return done.with_context(|| {
                    format!("moving {} -> {} (is another process holding it open?)", from.display(), to.display())
                });
            }
        }
    }
}

/// Has the daemon finish what must not go out twice, and waits until its process has ended. One that does not get that
/// far in time flies on.
pub(super) fn see_off(opts: &SwapOptions, pid: u32) -> Result<()> {
    write_swap_request_full(&opts.control_file, &opts.reason, opts.safe_only, opts.no_relaunch)?;
    let has_ended = || {
        let deadline = Instant::now() + opts.timeout;
        while gmind_client::process_alive(u64::from(pid)) {
            if Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        true
    };
    // The daemon removes the request when it goes by it, so without one to take back it is about to end.
    // Guard removals with `swap_requested` so a supervisor-restarted daemon's fresh Park/Stop control
    // file is never clobbered.
    let remove_swap = || {
        swap_requested(&opts.control_file).is_some()
            && std::fs::remove_file(&opts.control_file).is_ok()
    };
    let is_gone = has_ended() || (!remove_swap() && has_ended());
    if swap_requested(&opts.control_file).is_some() {
        clear_control_file(&opts.control_file);
    }
    if !is_gone {
        let status = read_daemon_status(&opts.status_file).ok().flatten();
        anyhow::bail!(
            "timed out after {}s waiting for daemon pid {pid} to reach ready_for_swap and exit ({})",
            opts.timeout.as_secs(),
            status.and_then(|st| st.last_event).unwrap_or_else(|| "it does not say why".into())
        );
    }
    Ok(())
}

/// Spawns `exe` detached from the parent session/console on Windows (`CREATE_NO_WINDOW |
/// CREATE_NEW_PROCESS_GROUP`) and Unix (`setsid`) so it survives parent exit cleanly without
/// flashing a visible console window or stealing focus on Windows.
pub(crate) fn spawn_detached_process(
    exe: &Path,
    args: &[String],
    stderr_file: Option<&Path>,
) -> Result<Child> {
    let stderr = stderr_file
        .and_then(|path| std::fs::File::create(path).ok())
        .map_or_else(Stdio::null, Stdio::from);
    let mut cmd = Command::new(exe);
    cmd.args(args).stdin(Stdio::null()).stdout(Stdio::null()).stderr(stderr);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // CREATE_NO_WINDOW (0x08000000) | CREATE_NEW_PROCESS_GROUP (0x00000200).
        // CREATE_NO_WINDOW and DETACHED_PROCESS are mutually exclusive; CREATE_NO_WINDOW gives the
        // detached child a hidden console so neither it nor its own children steal foreground focus.
        cmd.creation_flags(
            ghost_world::WINDOWS_CREATE_NO_WINDOW | ghost_world::WINDOWS_CREATE_NEW_PROCESS_GROUP,
        );
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        // SAFETY: `setsid` is async-signal-safe and takes no pointers or locks.
        unsafe {
            cmd.pre_exec(|| {
                if libc::setsid() == -1 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
    }
    cmd.spawn().with_context(|| format!("starting {}", exe.display()))
}

/// Starts a detached daemon and waits until it has looked at the game, for as long as the swap waits at most. Returns its
/// status then, or none for one that has not looked yet. One that ends is an error.
pub(super) fn launch(exe: &Path, args: &[String], opts: &SwapOptions) -> Result<(Child, Option<DaemonStatus>)> {
    let started_ms = now_ms();
    let stderr_file = opts.status_file.with_extension("stderr.txt");
    let mut daemon = spawn_detached_process(exe, args, Some(&stderr_file))?;
    let expected_pid = daemon.id();
    let deadline = Instant::now() + opts.timeout;
    while Instant::now() < deadline {
        let status = read_daemon_status(&opts.status_file).ok().flatten();
        let looks = status.filter(|st| {
            st.pid == expected_pid && st.updated_ms >= started_ms && st.ticks >= 1 && !st.is_over()
        });
        if looks.is_some() {
            return Ok((daemon, looks));
        }
        if let Some(end) = daemon.try_wait()? {
            let said = std::fs::read_to_string(&stderr_file).unwrap_or_default();
            anyhow::bail!("it ended with {end}. {}", said.trim());
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    Ok((daemon, None))
}

/// Ensures `launch_args` carries `--character <name>` when neither `--character` nor `--pid` was
/// originally passed on the CLI, so a swapped daemon reconnects to the same character even if a
/// second game client was opened later.
pub(crate) fn relaunch_args_with_character(
    launch_args: &[String],
    character: Option<&str>,
) -> Vec<String> {
    let has_selector = launch_args.iter().any(|arg| {
        arg == "--character"
            || arg == "-c"
            || arg == "--pid"
            || arg.starts_with("--character=")
            || arg.starts_with("--pid=")
    });
    if has_selector {
        return launch_args.to_vec();
    }
    let Some(ch) = character.map(str::trim).filter(|s| !s.is_empty()) else {
        return launch_args.to_vec();
    };
    let mut out = Vec::with_capacity(launch_args.len() + 2);
    out.extend_from_slice(launch_args);
    out.push("--character".to_owned());
    out.push(ch.to_owned());
    out
}

/// Executes a fire-and-forget, wait-for-ready, or full atomic binary swap + relaunch workflow.
///
/// The old daemon flies on until the new program is in its place. When the new one does not come up, the old one is put
/// back and started again, so that a swap that fails leaves the ship with a daemon.
pub fn execute_daemon_swap(opts: &SwapOptions) -> Result<SwapReport> {
    let mut report = SwapReport {
        old_pid: None,
        new_pid: None,
        old_version: None,
        new_version: None,
        target_exe: None,
        backup_exe: None,
        verified: false,
        waited_ready: false,
        replaced: false,
        relaunched: false,
    };

    // 1. Inspect current daemon status (if any) to capture old PID, exe path, launch args, and character.
    let prior = read_daemon_status(&opts.status_file).ok().flatten();
    if let Some(st) = &prior {
        report.old_pid = Some(st.pid);
        report.old_version = st.version.clone();
    }
    let effective_character = opts
        .character
        .as_deref()
        .or_else(|| prior.as_ref().and_then(|st| st.character_name.as_deref()));
    let flying = prior.as_ref().filter(|st| !st.is_over() && gmind_client::process_alive(u64::from(st.pid)));

    // 2. Validate (and optionally live-shadow-verify) the staged binary BEFORE disturbing the live daemon.
    if let Some(ref staged) = opts.replace_with {
        let shadow_s = if opts.verify {
            opts.verify_duration_s.max(1)
        } else {
            0
        };
        let ver = match verify_staged_binary(
            staged,
            &opts.program,
            effective_character,
            opts.pid,
            shadow_s,
        ) {
            Ok(ver) => ver,
            Err(err) => {
                if staged.exists()
                    && let Some(ref id) = opts.skip_on_fail
                {
                    let _ = record_skipped_update(&opts.status_file, id, &format!("{err:#}"));
                }
                return Err(err);
            }
        };
        report.new_version = Some(ver);
        report.verified = opts.verify;
    }

    // 3. Fire-and-forget mode (default when neither --wait nor --replace is given).
    if !opts.wait && opts.replace_with.is_none() {
        write_swap_request_full(&opts.control_file, &opts.reason, opts.safe_only, opts.no_relaunch)?;
        return Ok(report);
    }

    // 4. Without a new program only see the old one off.
    let Some(staged) = &opts.replace_with else {
        if let Some(old) = flying {
            see_off(opts, old.pid)?;
            report.waited_ready = true;
        }
        return Ok(report);
    };

    // 5. Put the new program in place while the old daemon flies on.
    let target_exe = opts
        .target_exe
        .clone()
        .or_else(|| prior.as_ref()?.exe_path.as_deref().map(PathBuf::from))
        .or_else(|| std::env::current_exe().ok())
        .context("could not determine target gmind executable path; pass --target <PATH>")?;
    let relaunched = flying.filter(|_| !opts.no_relaunch);
    if let Some(old) = relaunched.filter(|old| old.launch_args.is_empty()) {
        anyhow::bail!("daemon pid {} does not tell how it was started, so it takes --no-relaunch", old.pid);
    }
    let made = Replacement::make(staged, &target_exe).with_context(|| match flying {
        Some(old) => format!("nothing was swapped, and daemon pid {} flies on", old.pid),
        None => "nothing was swapped".into(),
    })?;

    // 6. Request graceful swap and wait for the old PID's exit when daemon is active.
    let swap_started_ms = now_ms();
    if let Some(old) = flying {
        if let Err(err) = see_off(opts, old.pid) {
            made.undo().with_context(|| format!("{err:#}, and its program is not back in its place"))?;
            return Err(err.context("nothing was swapped, and the daemon flies on"));
        }
        report.waited_ready = true;
    }
    report.target_exe = Some(target_exe.clone());
    report.backup_exe = Some(made.backup_exe.clone());
    report.replaced = true;

    // 7. Relaunch detached (default) or verify an external supervisor relaunched the new binary
    // when `--no-relaunch` is paired with `--skip-on-fail`, rolling back on startup failure.
    let Some(old) = relaunched else {
        if let (Some(old), Some(id)) = (flying, opts.skip_on_fail.as_deref()) {
            let deadline = Instant::now() + opts.timeout;
            while Instant::now() < deadline {
                let status = read_daemon_status(&opts.status_file).ok().flatten();
                if let Some(new) = status.filter(|st| {
                    st.pid != old.pid
                        && st.updated_ms >= swap_started_ms
                        && st.ticks >= 1
                        && !st.is_over()
                        && gmind_client::process_alive(u64::from(st.pid))
                }) {
                    report.new_pid = Some(new.pid);
                    report.new_version = new.version.or(report.new_version);
                    report.relaunched = true;
                    return Ok(report);
                }
                std::thread::sleep(Duration::from_millis(250));
            }
            let failure = anyhow::anyhow!(
                "supervisor did not bring up a ticking new daemon within {}s",
                opts.timeout.as_secs()
            );
            let _ = record_skipped_update(&opts.status_file, id, &format!("{failure:#}"));
            made.undo().with_context(|| {
                format!("{failure:#}, and rolling back {} failed", target_exe.display())
            })?;
            return Err(failure.context(
                "the new program did not come up under the supervisor, so the old binary is back in its place on disk; restart the supervisor if it stopped or hit its restart limit on the bad binary",
            ));
        }
        return Ok(report);
    };
    let relaunch_args = relaunch_args_with_character(&old.launch_args, effective_character);
    let failure = match launch(&target_exe, &relaunch_args, opts) {
        Ok((_, Some(new))) => {
            report.new_pid = Some(new.pid);
            report.new_version = new.version.or(report.new_version);
            report.relaunched = true;
            return Ok(report);
        }
        Ok((mut new, None)) => {
            new.kill()?;
            new.wait()?;
            anyhow::anyhow!("it had not looked at the game after {}s", opts.timeout.as_secs())
        }
        Err(failure) => failure,
    };
    if let Some(ref id) = opts.skip_on_fail {
        let _ = record_skipped_update(&opts.status_file, id, &format!("{failure:#}"));
    }
    let old_exe = old.exe_path.as_deref().map_or(target_exe, PathBuf::from);
    match made.undo().and_then(|()| launch(&old_exe, &relaunch_args, opts)) {
        // One that has not looked yet either waits for the game, so it stays.
        Ok((back, looks)) => Err(failure.context(format!(
            "the new program did not come up, so the old one is back in its place and {} as pid {}",
            looks.map_or("waits for the game", |_| "flies"),
            back.id()
        ))),
        Err(err) => Err(failure.context(format!(
            "NO DAEMON FLIES THE SHIP. Start {} by hand: neither the new program came up nor the old one ({err:#})",
            old_exe.display()
        ))),
    }
}


//! Discovery of running EVE Frontier game clients from the Ghost Protocol registry.
//!
//! Registry locations by operating system:
//! - macOS: `$HOME/Library/Application Support/frontier-client-api/registry`
//! - Linux: `$HOME/.local/share/frontier-client-api/registry`
//! - Windows: `%LOCALAPPDATA%\frontier-client-api\registry`
//!
//! The game writes one `<instance_id>.json` file per running client and updates `heartbeat`
//! every 2 seconds. Entries with a dead process id or a heartbeat older than 30 seconds are
//! treated as stale and skipped.

use anyhow::{Context, Result, bail};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Heartbeat age in seconds after which a registry entry is considered stale.
pub const STALE_HEARTBEAT_SECS: f64 = 30.0;

/// Transport endpoint advertised by a running game client.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Endpoint {
    UnixSocket(PathBuf),
    NamedPipe(String),
}

impl std::fmt::Display for Endpoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Endpoint::UnixSocket(path) => write!(f, "{}", path.display()),
            Endpoint::NamedPipe(name) => write!(f, "{name}"),
        }
    }
}

/// Liveness state of a registry entry on disk.
#[derive(Debug, Clone, PartialEq)]
pub enum InstanceStatus {
    Live,
    StaleHeartbeat { age_s: f64 },
    DeadProcess,
}

/// One parsed registry JSON file together with its path and liveness status.
#[derive(Debug, Clone, PartialEq)]
pub struct RegistryEntry {
    pub file: PathBuf,
    pub instance: Instance,
    pub status: InstanceStatus,
}

/// One running game client described by its registry JSON file.
#[derive(Debug, Clone, PartialEq)]
pub struct Instance {
    pub schema: Option<u64>,
    pub instance_id: Option<String>,
    pub pid: u64,
    pub endpoint: Endpoint,
    pub heartbeat: Option<f64>,
    pub character_id: Option<u64>,
    pub character_name: Option<String>,
    pub solar_system_id: Option<u64>,
    pub ship_item_id: Option<u64>,
}

/// Returns the Ghost Protocol application root for the current operating system.
///
/// On macOS and Linux the game reads only `HOME` (which must be absolute) and does not consult
/// `XDG_DATA_HOME`.
pub fn app_root() -> Result<PathBuf> {
    #[cfg(target_os = "macos")]
    {
        let home = absolute_home()?;
        Ok(home
            .join("Library")
            .join("Application Support")
            .join("frontier-client-api"))
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let home = absolute_home()?;
        Ok(home
            .join(".local")
            .join("share")
            .join("frontier-client-api"))
    }
    #[cfg(windows)]
    {
        let local = std::env::var_os("LOCALAPPDATA")
            .context("LOCALAPPDATA environment variable is not set")?;
        Ok(PathBuf::from(local).join("frontier-client-api"))
    }
}

#[cfg(unix)]
fn absolute_home() -> Result<PathBuf> {
    let raw = std::env::var_os("HOME").context("HOME environment variable is not set")?;
    let path = PathBuf::from(raw);
    if !path.is_absolute() {
        bail!("HOME must be an absolute path, got {}", path.display());
    }
    Ok(path)
}

/// Returns the Ghost Protocol registry folder for the current operating system.
pub fn registry_dir() -> Result<PathBuf> {
    Ok(app_root()?.join("registry"))
}

/// Lists all live running game clients from the default OS registry folder.
pub fn instances() -> Result<Vec<Instance>> {
    let dir = registry_dir()?;
    if !dir.exists() {
        return Ok(Vec::new());
    }
    let now = now_epoch_secs();
    instances_in(&dir, now, true)
}

/// Scans the default OS registry folder and returns every parseable entry, including stale or
/// dead entries, so diagnostic commands (`gmind doctor`, `gmind instances --all`) can report why
/// an entry was skipped.
pub fn scan_registry() -> Result<Vec<RegistryEntry>> {
    let dir = registry_dir()?;
    if !dir.exists() {
        return Ok(Vec::new());
    }
    scan_registry_in(&dir, now_epoch_secs(), true)
}

/// Scans `dir` and classifies every parseable `.json` registry entry.
pub fn scan_registry_in(
    dir: &Path,
    now_epoch_secs: f64,
    check_pid: bool,
) -> Result<Vec<RegistryEntry>> {
    let mut found = Vec::new();
    let entries = std::fs::read_dir(dir)
        .with_context(|| format!("reading Ghost Protocol registry at {}", dir.display()))?;
    for item in entries {
        let item = item?;
        let path = item.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let Ok(bytes) = std::fs::read(&path) else {
            continue;
        };
        let Ok(entry) = serde_json::from_slice::<Value>(&bytes) else {
            continue;
        };
        let Some((instance, status)) = parse_entry_with_status(&entry, now_epoch_secs, check_pid)
        else {
            continue;
        };
        found.push(RegistryEntry {
            file: path,
            instance,
            status,
        });
    }
    found.sort_by_key(|e| {
        (
            e.instance.character_name.clone().unwrap_or_default(),
            e.instance.pid,
        )
    });
    Ok(found)
}

/// Lists running game clients from `dir`.
///
/// When `check_pid` is true, entries whose PID is no longer alive are skipped. Entries whose
/// `heartbeat` is older than `STALE_HEARTBEAT_SECS` relative to `now_epoch_secs` are skipped.
pub fn instances_in(dir: &Path, now_epoch_secs: f64, check_pid: bool) -> Result<Vec<Instance>> {
    Ok(scan_registry_in(dir, now_epoch_secs, check_pid)?
        .into_iter()
        .filter(|e| e.status == InstanceStatus::Live)
        .map(|e| e.instance)
        .collect())
}

/// Selects one instance from `instances`, filtering by optional character name (case-insensitive)
/// or PID.
pub fn select_instance<'a>(
    instances: &'a [Instance],
    character: Option<&str>,
    pid: Option<u64>,
) -> Result<&'a Instance> {
    let filtered: Vec<&Instance> = instances
        .iter()
        .filter(|inst| {
            if let Some(want_pid) = pid
                && inst.pid != want_pid
            {
                return false;
            }
            if let Some(want_char) = character {
                match inst.character_name.as_deref() {
                    Some(name) if name.eq_ignore_ascii_case(want_char) => {}
                    _ => return false,
                }
            }
            true
        })
        .collect();

    match filtered.as_slice() {
        [] => {
            if let Some(name) = character {
                bail!(
                    "no running EVE Frontier client found for character \"{name}\"; run `gmind instances` to see active clients"
                );
            }
            if let Some(p) = pid {
                bail!("no running EVE Frontier client found with PID {p}");
            }
            bail!(
                "no running EVE Frontier client found in Ghost Protocol registry; start the game and enable Settings -> GHOST PROTOCOL -> Allow external programs"
            );
        }
        [one] => Ok(one),
        many => {
            let names: Vec<String> = many
                .iter()
                .map(|i| {
                    format!(
                        "{} (pid {})",
                        i.character_name.as_deref().unwrap_or("<no character>"),
                        i.pid
                    )
                })
                .collect();
            bail!(
                "multiple game clients are running ({}); pass --character or --pid to choose one",
                names.join(", ")
            );
        }
    }
}

fn parse_entry_with_status(
    entry: &Value,
    now_epoch_secs: f64,
    check_pid: bool,
) -> Option<(Instance, InstanceStatus)> {
    let pid = entry["pid"].as_u64()?;
    if pid == 0 {
        return None;
    }
    let endpoint = parse_endpoint(entry)?;
    let heartbeat = entry["heartbeat"].as_f64();

    let status = if check_pid && !process_alive(pid) {
        InstanceStatus::DeadProcess
    } else if let Some(hb) = heartbeat
        && (now_epoch_secs - hb) > STALE_HEARTBEAT_SECS
    {
        InstanceStatus::StaleHeartbeat {
            age_s: (now_epoch_secs - hb).max(0.0),
        }
    } else {
        InstanceStatus::Live
    };

    let instance = Instance {
        schema: entry["schema"].as_u64(),
        instance_id: entry["instance_id"].as_str().map(str::to_owned),
        pid,
        endpoint,
        heartbeat,
        character_id: parse_optional_u64(&entry["character_id"]),
        character_name: entry["character_name"]
            .as_str()
            .filter(|s| !s.is_empty())
            .map(str::to_owned),
        solar_system_id: parse_optional_u64(&entry["solar_system_id"]),
        ship_item_id: parse_optional_u64(&entry["ship_item_id"]),
    };

    Some((instance, status))
}

fn parse_endpoint(entry: &Value) -> Option<Endpoint> {
    #[cfg(unix)]
    {
        if let Some(sock) = entry["socket_path"].as_str().filter(|s| !s.is_empty()) {
            return Some(Endpoint::UnixSocket(PathBuf::from(sock)));
        }
        if let Some(pipe) = entry["pipe_name"].as_str().filter(|s| !s.is_empty()) {
            return Some(Endpoint::NamedPipe(pipe.to_owned()));
        }
        None
    }
    #[cfg(windows)]
    {
        if let Some(pipe) = entry["pipe_name"].as_str().filter(|s| !s.is_empty()) {
            return Some(Endpoint::NamedPipe(pipe.to_owned()));
        }
        if let Some(sock) = entry["socket_path"].as_str().filter(|s| !s.is_empty()) {
            return Some(Endpoint::UnixSocket(PathBuf::from(sock)));
        }
        None
    }
}

fn parse_optional_u64(val: &Value) -> Option<u64> {
    val.as_u64()
        .or_else(|| val.as_str().and_then(|s| s.parse().ok()))
}

fn now_epoch_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

#[cfg(unix)]
pub fn process_alive(pid: u64) -> bool {
    let Ok(pid) = libc::pid_t::try_from(pid) else {
        return false;
    };
    if pid <= 0 {
        return false;
    }
    // SAFETY: kill with signal 0 performs an existence/permission check only and sends no signal.
    let rc = unsafe { libc::kill(pid, 0) };
    if rc == 0 {
        return !is_unix_zombie(pid);
    }
    std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

#[cfg(unix)]
fn is_unix_zombie(pid: libc::pid_t) -> bool {
    #[cfg(target_os = "linux")]
    {
        if let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat"))
            && let Some(after_comm) = stat.rfind(')')
        {
            return stat[after_comm + 1..]
                .trim_start()
                .starts_with(['Z', 'X']);
        }
        false
    }
    #[cfg(target_os = "macos")]
    {
        std::process::Command::new("ps")
            .args(["-o", "state=", "-p", &pid.to_string()])
            .output()
            .ok()
            .filter(|out| out.status.success())
            .is_some_and(|out| String::from_utf8_lossy(&out.stdout).trim().starts_with('Z'))
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        let _ = pid;
        false
    }
}

#[cfg(windows)]
pub fn process_alive(pid: u64) -> bool {
    use windows_sys::Win32::Foundation::{CloseHandle, STILL_ACTIVE};
    use windows_sys::Win32::System::Threading::{
        GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
    };
    let Ok(pid) = u32::try_from(pid) else {
        return false;
    };
    // SAFETY: handle is checked for null and closed immediately after querying exit status.
    unsafe {
        let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if handle.is_null() {
            return false;
        }
        let mut code = 0u32;
        let alive = GetExitCodeProcess(handle, &mut code) != 0 && code == STILL_ACTIVE as u32;
        CloseHandle(handle);
        alive
    }
}

/// The process whose window is in front. `None` without one, as while the screen is locked and for a program that does
/// not run on the desktop, and on other systems than Windows.
pub(crate) fn process_in_front() -> Option<u64> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};
        let mut pid = 0;
        // SAFETY: both only read, and `pid` stays 0 without such a window.
        unsafe { GetWindowThreadProcessId(GetForegroundWindow(), &mut pid) };
        (pid != 0).then_some(u64::from(pid))
    }
    #[cfg(not(windows))]
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn discovers_fresh_entries_and_skips_stale_or_dead() {
        let dir = tempfile::tempdir().unwrap();
        let now = 1_700_000_100.0;

        let fresh = json!({
            "schema": 1,
            "instance_id": "client-1234-aabbccdd",
            "pid": 1234,
            "socket_path": "/tmp/aabbccdd.sock",
            "started_at": 1_700_000_000.0,
            "heartbeat": 1_700_000_095.0,
            "character_id": 42,
            "character_name": "PilotOne",
            "solar_system_id": 30000001,
            "ship_item_id": "9007199254740993"
        });
        std::fs::write(dir.path().join("fresh.json"), fresh.to_string()).unwrap();

        let stale = json!({
            "schema": 1,
            "instance_id": "client-5678-11223344",
            "pid": 5678,
            "socket_path": "/tmp/11223344.sock",
            "started_at": 1_700_000_000.0,
            "heartbeat": 1_700_000_050.0,
            "character_name": "StalePilot"
        });
        std::fs::write(dir.path().join("stale.json"), stale.to_string()).unwrap();

        // Non-JSON temporary files must be ignored cleanly.
        std::fs::write(dir.path().join("partial.tmp"), "{").unwrap();

        let list = instances_in(dir.path(), now, false).unwrap();
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].pid, 1234);
        assert_eq!(list[0].character_name.as_deref(), Some("PilotOne"));
        assert_eq!(list[0].ship_item_id, Some(9_007_199_254_740_993));
        assert_eq!(
            list[0].endpoint,
            Endpoint::UnixSocket(PathBuf::from("/tmp/aabbccdd.sock"))
        );

        let scanned = scan_registry_in(dir.path(), now, false).unwrap();
        assert_eq!(scanned.len(), 2);
        assert!(scanned
            .iter()
            .any(|e| matches!(e.status, InstanceStatus::StaleHeartbeat { age_s } if age_s >= 49.0)));

        let picked = select_instance(&list, Some("pilotone"), None).unwrap();
        assert_eq!(picked.pid, 1234);
    }

    #[test]
    fn current_process_pid_is_alive() {
        let dir = tempfile::tempdir().unwrap();
        let now = 1_700_000_100.0;
        let me = u64::from(std::process::id());
        let entry = json!({
            "schema": 1,
            "pid": me,
            "socket_path": "/tmp/self.sock",
            "heartbeat": now - 1.0,
            "character_name": "CurrentProc"
        });
        std::fs::write(dir.path().join("self.json"), entry.to_string()).unwrap();
        let list = instances_in(dir.path(), now, true).unwrap();
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].pid, me);
    }
}

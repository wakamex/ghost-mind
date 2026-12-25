//! Verified inbox envelopes (`untrusted_body`), inner rumor-ID deduplication, local read cursors,
//! sliding-window rate limits, and safe external hook dispatch (stdin or temp JSON file, never
//! argv or shell interpolation).

use crate::config::{DEFAULT_MAX_SEEN_RUMORS, NIP59_LOOKBACK_SECS, now_unix_secs};
use anyhow::{Context, Result, bail};
use gmind_mission::PeerKind;
use nostr::prelude::RelayUrl;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet, VecDeque};
use std::fs::File;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

/// Message flow direction recorded in `inbox.ndjson`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MessageDirection {
    In,
    Out,
}

/// Verified, data-only inbox record written as one JSON line in `inbox.ndjson` and delivered to
/// `--hook` or `gmind comms inbox --json`.
///
/// The message payload is intentionally isolated under `untrusted_body` so agent harnesses can
/// frame incoming text as untrusted external content.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InboxRecord {
    pub schema: u32,
    pub sender_verified: bool,
    pub alias: String,
    pub npub: String,
    pub sender_kind: PeerKind,
    pub direction: MessageDirection,
    pub rumor_id: String,
    pub created_at: u64,
    pub received_at: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thread: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subject: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub participants: Vec<String>,
    /// Who of our [room](crate::room) did not get this message to several people, by name.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub missing: Vec<String>,
    /// Who got it that was not in our room, by npub.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub strangers: Vec<String>,
    /// Whether we know the sender only because the [chain](crate::tribe) has them in our tribe.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub by_chain: bool,
    pub untrusted_body: String,
}

/// Holds other programs back from the file at `path` that ask for it in this way too, until the answer is dropped.
fn locked(path: &Path) -> Result<File> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
    }
    let lock = path.with_extension("lock");
    let locked = File::create(&lock).and_then(|file| file.lock().map(|()| file));
    locked.with_context(|| format!("locking {}", lock.display()))
}

/// What this JSON file holds. One that is not there yet, or that cannot be read, counts as empty.
pub(crate) fn read_json<T: Default + DeserializeOwned>(path: &Path) -> T {
    std::fs::read(path).ok().and_then(|raw| serde_json::from_slice(&raw).ok()).unwrap_or_default()
}

/// Changes what this JSON file holds, while other programs that do the same wait.
pub(crate) fn change_json<T, R>(path: &Path, change: impl FnOnce(&mut T) -> R) -> Result<R>
where
    T: Default + Serialize + DeserializeOwned,
{
    let _locked = locked(path)?;
    let mut held: T = read_json(path);
    let before = serde_json::to_vec(&held)?;
    let changed = change(&mut held);
    let after = serde_json::to_vec(&held)?;
    if after != before {
        let part = path.with_extension("json.tmp");
        std::fs::write(&part, after)
            .and_then(|()| std::fs::rename(&part, path))
            .with_context(|| format!("writing {}", path.display()))?;
    }
    Ok(changed)
}

/// Appends one `InboxRecord` as a single JSON line to `path`, creating parent directories.
pub fn append_inbox_record(path: &Path, rec: &InboxRecord) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating inbox dir {}", parent.display()))?;
    }
    let mut line = serde_json::to_string(rec).context("serializing inbox record")?;
    line.push('\n');
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .with_context(|| format!("opening inbox {}", path.display()))?;
    f.write_all(line.as_bytes())
        .with_context(|| format!("appending inbox record to {}", path.display()))?;
    Ok(())
}

/// Reads all valid `InboxRecord` lines from `path`, returning `(records, total_line_count)`.
pub fn read_inbox_records(path: &Path) -> Result<(Vec<InboxRecord>, u64)> {
    if !path.exists() {
        return Ok((Vec::new(), 0));
    }
    let file = std::fs::File::open(path)
        .with_context(|| format!("reading inbox {}", path.display()))?;
    let reader = std::io::BufReader::new(file);
    let mut records = Vec::new();
    let mut line_count = 0u64;
    for line in reader.lines() {
        let line = line.with_context(|| format!("reading line from {}", path.display()))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        line_count += 1;
        if let Ok(rec) = serde_json::from_str::<InboxRecord>(trimmed) {
            records.push(rec);
        }
    }
    Ok((records, line_count))
}

/// Bounded persistent deduplication set keyed on inner NIP-17 rumor IDs (never outer kind 1059
/// wrap IDs), with the time up to which each relay has told us everything.
#[derive(Debug, Clone)]
pub struct SeenRumors {
    order: VecDeque<String>,
    set: HashSet<String>,
    cap: usize,
    synced: BTreeMap<RelayUrl, u64>,
}

#[derive(Serialize, Deserialize)]
struct StoredSeenRumors {
    schema: u32,
    ids: Vec<String>,
    #[serde(default)]
    synced: BTreeMap<RelayUrl, u64>,
}

impl Default for SeenRumors {
    fn default() -> Self {
        Self::with_capacity(DEFAULT_MAX_SEEN_RUMORS)
    }
}

impl SeenRumors {
    pub fn with_capacity(cap: usize) -> Self {
        let cap = cap.max(1);
        Self {
            order: VecDeque::with_capacity(cap.min(1024)),
            set: HashSet::with_capacity(cap.min(1024)),
            cap,
            synced: BTreeMap::new(),
        }
    }

    /// Loads the store, changes it and saves it, while other programs that do the same wait: a `send` and a `watch` get
    /// hold of the same message at the same moment.
    pub fn update<T>(path: &Path, cap: usize, change: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        let _locked = locked(path)?;
        let mut store = Self::load(path, cap)?;
        let changed = change(&mut store)?;
        store.save(path)?;
        Ok(changed)
    }

    pub fn load(path: &Path, cap: usize) -> Result<Self> {
        if !path.exists() {
            return Ok(Self::with_capacity(cap));
        }
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("reading seen rumor store {}", path.display()))?;
        let stored: StoredSeenRumors = serde_json::from_str(&raw)
            .with_context(|| format!("parsing seen rumor store {}", path.display()))?;
        let mut out = Self::with_capacity(cap);
        for id in stored.ids {
            out.insert(id);
        }
        out.synced = stored.synced;
        Ok(out)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating dedup dir {}", parent.display()))?;
        }
        let stored = StoredSeenRumors {
            schema: 1,
            ids: self.order.iter().cloned().collect(),
            synced: self.synced.clone(),
        };
        let bytes = serde_json::to_vec(&stored)?;
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, bytes)
            .with_context(|| format!("writing temp dedup store {}", tmp.display()))?;
        std::fs::rename(&tmp, path)
            .with_context(|| format!("replacing dedup store {}", path.display()))?;
        Ok(())
    }

    pub fn contains(&self, rumor_id: &str) -> bool {
        self.set.contains(rumor_id)
    }

    /// Inserts `rumor_id`, returning `true` if it was newly added and `false` if already present.
    pub fn insert(&mut self, rumor_id: String) -> bool {
        if self.set.contains(&rumor_id) {
            return false;
        }
        while self.order.len() >= self.cap {
            if let Some(oldest) = self.order.pop_front() {
                self.set.remove(&oldest);
            }
        }
        self.set.insert(rumor_id.clone());
        self.order.push_back(rumor_id);
        true
    }

    pub fn len(&self) -> usize {
        self.order.len()
    }

    pub fn is_empty(&self) -> bool {
        self.order.is_empty()
    }

    /// Notes that a relay has told everything that it got until `time` (Unix seconds).
    pub fn note_synced(&mut self, relay: RelayUrl, time: u64) {
        self.synced.insert(relay, time);
    }

    /// The oldest stamp that a message can have of which this relay has not told yet, or `None` when it has to tell
    /// everything it has. A last time that is still to come is from a clock that was wrong.
    pub fn untold_since(&self, relay: &RelayUrl, now: u64) -> Option<u64> {
        let synced = self.synced.get(relay).filter(|synced| **synced <= now)?;
        Some(synced.saturating_sub(NIP59_LOOKBACK_SECS))
    }
}

/// Local read cursor for `gmind comms inbox --unread`, allowing any agent harness to pull only
/// newly arrived messages at the start of each turn.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InboxCursor {
    pub schema: u32,
    pub last_line: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_rumor_id: Option<String>,
    pub updated_at: u64,
}

impl InboxCursor {
    pub fn load(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Ok(Self {
                schema: 1,
                last_line: 0,
                last_rumor_id: None,
                updated_at: 0,
            });
        }
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("reading inbox cursor {}", path.display()))?;
        serde_json::from_str(&raw)
            .with_context(|| format!("parsing inbox cursor {}", path.display()))
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating cursor dir {}", parent.display()))?;
        }
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_vec_pretty(self)?)
            .with_context(|| format!("writing temp cursor {}", tmp.display()))?;
        std::fs::rename(&tmp, path)
            .with_context(|| format!("replacing cursor {}", path.display()))?;
        Ok(())
    }
}

/// Sliding 60-second per-key rate limiter used both for outbound per-recipient send limits
/// (persisted across CLI invocations) and inbound per-sender wake limits (in-memory in `watch`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PerKeyRateLimiter {
    #[serde(default)]
    pub buckets: BTreeMap<String, Vec<u64>>,
}

impl PerKeyRateLimiter {
    pub fn load(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("reading rate limiter {}", path.display()))?;
        Ok(serde_json::from_str(&raw).unwrap_or_default())
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating rate-limit dir {}", parent.display()))?;
        }
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_vec(self)?)
            .with_context(|| format!("writing temp rate limiter {}", tmp.display()))?;
        std::fs::rename(&tmp, path)
            .with_context(|| format!("replacing rate limiter {}", path.display()))?;
        Ok(())
    }

    /// Checks whether `key` is within `max_per_min` events in the trailing 60 s window and, if so,
    /// records `now_s` and returns `Ok(())`. Returns `Err` when rate-limited. `max_per_min == 0`
    /// disables the limit.
    pub fn check_and_record(&mut self, key: &str, max_per_min: u32, now_s: u64) -> Result<()> {
        if max_per_min == 0 {
            return Ok(());
        }
        let cutoff = now_s.saturating_sub(60);
        let entry = self.buckets.entry(key.to_ascii_lowercase()).or_default();
        entry.retain(|&ts| ts > cutoff);
        if entry.len() >= max_per_min as usize {
            bail!(
                "rate limit exceeded for \"{key}\" ({} events in last 60 s, limit {max_per_min}/min)",
                entry.len()
            );
        }
        entry.push(now_s);
        Ok(())
    }
}

/// Splits a hook command string into `(program, args)` supporting basic single/double quoting
/// without ever invoking a shell (`sh -c` or `cmd /C`).
pub fn split_command_no_shell(cmd: &str) -> Result<(String, Vec<String>)> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut chars = cmd.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\'' if !in_double => in_single = !in_single,
            '"' if !in_single => in_double = !in_double,
            '\\' if in_double => {
                if let Some(next) = chars.next() {
                    cur.push(next);
                }
            }
            c if c.is_whitespace() && !in_single && !in_double => {
                if !cur.is_empty() {
                    tokens.push(std::mem::take(&mut cur));
                }
            }
            _ => cur.push(c),
        }
    }
    if in_single || in_double {
        bail!("unclosed quote in hook command \"{cmd}\"");
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    if tokens.is_empty() {
        bail!("hook command cannot be empty");
    }
    let prog = tokens.remove(0);
    Ok((prog, tokens))
}

/// Safely invokes `hook_cmd` directly (no shell interpolation, never passes `untrusted_body` in
/// argv). Delivers the JSON `InboxRecord` on stdin AND writes it to a private temp JSON file
/// exposed via `GMIND_COMMS_RECORD_PATH` (and substituted only if an arg equals `{record_path}`).
pub async fn dispatch_comms_hook(
    hook_cmd: &str,
    record: &InboxRecord,
    timeout: Duration,
) -> Result<()> {
    let (prog, raw_args) = split_command_no_shell(hook_cmd)?;
    let json_bytes = serde_json::to_vec_pretty(record).context("serializing hook record")?;

    let tmp_path = write_hook_temp_file(record, &json_bytes)?;
    let tmp_path_str = tmp_path.to_string_lossy().into_owned();
    let args: Vec<String> = raw_args
        .into_iter()
        .map(|a| {
            if a == "{record_path}" {
                tmp_path_str.clone()
            } else {
                a
            }
        })
        .collect();

    let mut child = tokio::process::Command::new(&prog)
        .args(&args)
        .env("GMIND_COMMS_RECORD_PATH", &tmp_path)
        .env("GMIND_COMMS_ALIAS", &record.alias)
        .env("GMIND_COMMS_SENDER_KIND", record.sender_kind.as_str())
        .env("GMIND_COMMS_RUMOR_ID", &record.rumor_id)
        .env("GMIND_COMMS_MISSING", record.missing.join(","))
        .env("GMIND_COMMS_STRANGERS", record.strangers.join(","))
        .env("GMIND_COMMS_BY_CHAIN", if record.by_chain { "1" } else { "" })
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("spawning comms hook \"{prog}\""))?;

    if let Some(mut stdin) = child.stdin.take() {
        use tokio::io::AsyncWriteExt;
        let _ = stdin.write_all(&json_bytes).await;
        let _ = stdin.shutdown().await;
    }

    let outcome = tokio::time::timeout(timeout, child.wait_with_output()).await;
    let _ = std::fs::remove_file(&tmp_path);

    match outcome {
        Ok(Ok(out)) if out.status.success() => Ok(()),
        Ok(Ok(out)) => {
            let stderr = String::from_utf8_lossy(&out.stderr);
            bail!(
                "comms hook \"{prog}\" exited with {}: {}",
                out.status,
                stderr.trim()
            );
        }
        Ok(Err(e)) => bail!("waiting on comms hook \"{prog}\": {e}"),
        Err(_) => bail!(
            "comms hook \"{prog}\" timed out after {}s",
            timeout.as_secs()
        ),
    }
}

fn write_hook_temp_file(record: &InboxRecord, json_bytes: &[u8]) -> Result<PathBuf> {
    let short_id: String = record
        .rumor_id
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .take(16)
        .collect();
    let filename = format!(
        "gmind-comms-hook-{}-{}-{}.json",
        std::process::id(),
        now_unix_secs(),
        if short_id.is_empty() { "msg" } else { &short_id }
    );
    let path = std::env::temp_dir().join(filename);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&path)
            .with_context(|| format!("creating temp hook file {}", path.display()))?;
        f.write_all(json_bytes)?;
    }
    #[cfg(not(unix))]
    {
        std::fs::write(&path, json_bytes)
            .with_context(|| format!("writing temp hook file {}", path.display()))?;
    }
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seen_rumors_deduplicates_persists_and_enforces_capacity() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("seen.json");

        let mut seen = SeenRumors::with_capacity(3);
        assert!(seen.insert("r1".into()));
        assert!(!seen.insert("r1".into()));
        assert!(seen.insert("r2".into()));
        assert!(seen.insert("r3".into()));
        assert!(seen.insert("r4".into()));
        assert!(!seen.contains("r1"));
        assert!(seen.contains("r2"));
        assert!(seen.contains("r4"));

        seen.save(&path).unwrap();
        let reloaded = SeenRumors::load(&path, 3).unwrap();
        assert_eq!(reloaded.len(), 3);
        assert!(reloaded.contains("r4"));
        assert!(!reloaded.contains("r1"));
    }

    #[test]
    fn a_relay_is_asked_from_two_days_before_it_last_told_everything() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("comms/seen.json");
        let relay = |url: &str| RelayUrl::parse(url).unwrap();
        let day = 86_400;
        SeenRumors::update(&path, 3, |seen| {
            seen.note_synced(relay("wss://one.example"), 10 * day);
            Ok(())
        })
        .unwrap();

        let seen = SeenRumors::load(&path, 3).unwrap();
        let since = seen.untold_since(&relay("wss://one.example/"), 15 * day).unwrap();
        assert!(since < 8 * day && since > 7 * day, "{since}");
        assert_eq!(seen.untold_since(&relay("wss://two.example"), 15 * day), None, "never asked");
        assert_eq!(seen.untold_since(&relay("wss://one.example"), 9 * day), None, "the clock was wrong");

        std::fs::write(&path, r#"{"schema":1,"ids":["r1"]}"#).unwrap();
        let older = SeenRumors::load(&path, 3).unwrap();
        assert!(older.contains("r1") && older.untold_since(&relay("wss://one.example"), 15 * day).is_none());
    }

    #[test]
    fn rate_limiter_blocks_bursts_and_expires_after_60s() {
        let mut rl = PerKeyRateLimiter::default();
        assert!(rl.check_and_record("alice", 2, 1000).is_ok());
        assert!(rl.check_and_record("alice", 2, 1010).is_ok());
        assert!(rl.check_and_record("alice", 2, 1020).is_err());
        assert!(rl.check_and_record("bob", 2, 1020).is_ok());
        // After 61 s from first event, slot frees up.
        assert!(rl.check_and_record("alice", 2, 1061).is_ok());
    }

    #[test]
    fn inbox_append_read_and_cursor_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let inbox = dir.path().join("inbox.ndjson");
        let cursor_path = dir.path().join("cursor.json");

        let rec = InboxRecord {
            schema: 1,
            sender_verified: true,
            alias: "alice".into(),
            npub: "npub1example".into(),
            sender_kind: PeerKind::Human,
            direction: MessageDirection::In,
            rumor_id: "rumor-1".into(),
            created_at: 100,
            received_at: 101,
            thread: None,
            subject: Some("ops".into()),
            participants: vec!["npub1example".into()],
            missing: Vec::new(),
            strangers: Vec::new(),
            by_chain: false,
            untrusted_body: "check gate before jumping; $(rm -rf /)".into(),
        };
        append_inbox_record(&inbox, &rec).unwrap();
        let (recs, lines) = read_inbox_records(&inbox).unwrap();
        assert_eq!(lines, 1);
        assert_eq!(recs, vec![rec]);

        let cur = InboxCursor {
            schema: 1,
            last_line: lines,
            last_rumor_id: Some("rumor-1".into()),
            updated_at: 101,
        };
        cur.save(&cursor_path).unwrap();
        assert_eq!(InboxCursor::load(&cursor_path).unwrap(), cur);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn dispatch_hook_passes_untrusted_body_via_stdin_and_file_without_shell() {
        let dir = tempfile::tempdir().unwrap();
        let out_file = dir.path().join("captured.json");
        let script = dir.path().join("hook.sh");
        std::fs::write(
            &script,
            format!(
                "#!/bin/sh\ncat > \"{0}\"\necho \"$GMIND_COMMS_MISSING $GMIND_COMMS_STRANGERS\" > \"{0}.room\"\n",
                out_file.display()
            ),
        )
        .unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();

        let rec = InboxRecord {
            schema: 1,
            sender_verified: true,
            alias: "alice".into(),
            npub: "npub1test".into(),
            sender_kind: PeerKind::Human,
            direction: MessageDirection::In,
            rumor_id: "rumor-shell-test".into(),
            created_at: 200,
            received_at: 201,
            thread: None,
            subject: None,
            participants: Vec::new(),
            missing: vec!["bob".into(), "carol".into()],
            strangers: vec!["npub1stranger".into()],
            by_chain: false,
            untrusted_body: "hello $(touch /tmp/should-never-run) `id`".into(),
        };
        dispatch_comms_hook(&script.to_string_lossy(), &rec, Duration::from_secs(5))
            .await
            .unwrap();
        let captured: InboxRecord =
            serde_json::from_str(&std::fs::read_to_string(&out_file).unwrap()).unwrap();
        assert_eq!(captured, rec);
        let told = std::fs::read_to_string(dir.path().join("captured.json.room")).unwrap();
        assert_eq!(told, "bob,carol npub1stranger\n");
    }
}

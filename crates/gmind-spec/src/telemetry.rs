//! Channel-decoupled `watch.ndjson` telemetry logger and `LoggingClient` wrapper.
//!
//! Emits records matching the `watch.ndjson` v1 schema (`v`, monotonic `seq`, Unix `ts_ms`,
//! `src`, `kind`, `name`, plus `args`, `result` or `error`, and `took_ms` for polls and `payload` for meta, event,
//! and `psf_snapshot` / `psf_calibration` decision records) so logs replay directly through
//! `ghost_world::decision_replay::{replay_log_files, audit_thermal_logs}`.

use crate::daemon_core::now_ms;
use anyhow::Result;
use ghost_world::decision_replay::{DecisionSnapshot, SnapshotKind};
use ghost_world::safety_filter::{ChainState, RiskEnvelope, SafetyCalibration, WorldState};
use gmind_client::{GhostClient, KeptGuard};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex};
#[cfg(not(any(test, feature = "test-clock")))]
use std::time::{SystemTime, UNIX_EPOCH};

pub mod operations;
mod passive;
pub use passive::Look;
pub use passive::observe_skills_sheet;
pub use operations::{
    Action, FlightWatch, Interval, Wait, classify_watch_reason,
};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;
use tokio::sync::mpsc;
use tokio::time::Instant;

const DAY_MS: u64 = 86_400_000;
const QUEUE: usize = 4096;
const CRITICAL_RESERVE: usize = 128;

/// `YYYY-MM-DD` for a count of days since 1970-01-01 (proleptic Gregorian).
pub fn civil_date(days: u64) -> String {
    let z = days as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}")
}

fn archive(path: &Path, day: u64) -> PathBuf {
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("watch");
    path.with_file_name(format!("{stem}-{}.ndjson", civil_date(day)))
}

/// The day of the first record in a log. The start of the daemon does not count, because a new file repeats it from
/// the one before.
fn day_of(path: &Path) -> Option<u64> {
    let lines = BufReader::new(std::fs::File::open(path).ok()?).lines().map_while(Result::ok);
    let records = lines.filter_map(|line| serde_json::from_str::<Value>(&line).ok());
    let first_ms = records.filter(|record| record["name"] != "start").find_map(|record| record["ts_ms"].as_u64())?;
    Some(first_ms / DAY_MS)
}

#[cfg(any(test, feature = "test-clock"))]
pub fn now_us() -> u64 {
    now_ms() * 1000
}

#[cfg(not(any(test, feature = "test-clock")))]
pub fn now_us() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_micros() as u64
}

static BOOT: LazyLock<String> = LazyLock::new(|| {
    let mut bytes = [0; 16];
    if getrandom::getrandom(&mut bytes).is_ok() {
        format!("{:032x}", u128::from_le_bytes(bytes))
    } else {
        format!("{}-{}", now_us(), std::process::id())
    }
});
static IDS: AtomicU64 = AtomicU64::new(1);
pub fn unique_id() -> String {
    format!("{}-{}", *BOOT, IDS.fetch_add(1, Ordering::Relaxed))
}

#[derive(Default)]
pub struct Source {
    producer: String,
    stream: String,
    src: String,
    seq: AtomicU64,
    session: AtomicU64,
    asset: AtomicU64,
    last_write: AtomicU64,
    pending: AtomicU64,
    dropped: AtomicU64,
    critical_dropped: AtomicU64,
    write_errors: AtomicU64,
    pub health: operations::Health,
    skipped_looks: AtomicU64,
    passive: Mutex<Option<mpsc::Sender<Look>>>,
    position: Mutex<(Option<[f64; 3]>, Option<u64>)>,
}

struct Entry {
    seq: u64,
    ts_us: u64,
    session: u64,
    asset: u64,
    kind: String,
    name: String,
    fields: Value,
}

enum WriterMsg {
    Entry(Entry),
    Flush(std::sync::mpsc::SyncSender<()>),
}

/// A log that goes on in a new file each day (UTC).
pub struct DayLog {
    file: std::fs::File,
    path: PathBuf,
    /// The day of the records in the file, if it has any.
    day: Option<u64>,
    start: Option<String>,
}

impl DayLog {
    pub fn open(path: PathBuf) -> std::io::Result<Self> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let file = std::fs::OpenOptions::new().create(true).append(true).open(&path)?;
        Ok(Self { file, day: day_of(&path), path, start: None })
    }

    /// Puts the file aside under its day and goes on in a new one. When that fails, because another program has the
    /// file open, the records go on into it until the next one that can put it aside.
    fn rotate(&mut self, today: u64) -> std::io::Result<()> {
        // Another daemon that writes the same log can have done so before.
        if let Some(day) = day_of(&self.path).filter(|day| *day < today) {
            std::fs::rename(&self.path, archive(&self.path, day))?;
        }
        self.file = std::fs::OpenOptions::new().create(true).append(true).open(&self.path)?;
        self.day = Some(today);
        self.file.write_all(self.start.as_deref().unwrap_or_default().as_bytes())
    }

    /// Writes a record from this time. A new file repeats the last `start`, so that one does not tell the day of a file.
    pub fn write(&mut self, line: &str, ts_ms: u64, is_start: bool) -> std::io::Result<()> {
        let today = ts_ms / DAY_MS;
        if !is_start {
            self.day.get_or_insert(today);
        }
        if self.day.is_some_and(|day| day < today) {
            let _ = self.rotate(today);
        }
        let line = format!("{line}\n");
        self.file.write_all(line.as_bytes())?;
        if is_start {
            self.start = Some(line);
        }
        Ok(())
    }
}

struct Writer {
    path: PathBuf,
    log: Option<DayLog>,
    retry: Option<std::time::Instant>,
    pub source: Arc<Source>,
}

impl Writer {
    fn write(&mut self, entry: Entry) {
        let source = &self.source;
        let ts_ms = entry.ts_us / 1000;
        let is_start = entry.kind == "meta" && entry.name == "start";
        let mut record = entry.fields;
        let header = json!({
            "v": 1, "schema_version": 2, "seq": entry.seq, "ts_ms": ts_ms, "ts_us": entry.ts_us,
            "src": source.src, "kind": entry.kind, "name": entry.name,
            "producer_id": source.producer, "boot_id": *BOOT, "stream_id": source.stream,
            "session_id": format!("{}-{}", *BOOT, entry.session),
            "asset_id": (entry.asset != 0).then(|| entry.asset.to_string()),
        });
        if let (Some(fields), Value::Object(header)) = (record.as_object_mut(), header) {
            fields.extend(header);
        }
        if self.log.is_none() && self.retry.is_none_or(|at| std::time::Instant::now() >= at) {
            self.log = DayLog::open(self.path.clone()).ok();
            self.retry = Some(std::time::Instant::now() + Duration::from_secs(1));
        }
        if self.log.as_mut().is_some_and(|log| log.write(&record.to_string(), ts_ms, is_start).is_ok()) {
            source.last_write.store(now_ms(), Ordering::Relaxed);
        } else {
            self.log = None;
            if source.write_errors.fetch_add(1, Ordering::Relaxed) == 0 {
                let _ = writeln!(
                    std::io::stderr(),
                    "Cannot write telemetry to {}. Retrying in the background.",
                    self.path.display()
                );
            }
        }
    }
}

/// A bounded FIFO. Normal records leave headroom for lifecycle and safety transitions.
/// Nothing on the flight path opens files, flushes, waits for capacity or waits for a reader.
#[derive(Clone)]
pub struct LogSink {
    tx: mpsc::Sender<WriterMsg>,
    pub source: Arc<Source>,
}

impl std::fmt::Debug for LogSink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LogSink").finish_non_exhaustive()
    }
}

impl LogSink {
    pub fn spawn(path: impl AsRef<Path>, src: impl Into<String>) -> Result<Self> {
        let path = path.as_ref().to_owned();
        let src = src.into();
        let producer = std::env::var("GMIND_PRODUCER_ID").ok().filter(|s| !s.is_empty()).unwrap_or_else(|| {
            use sha2::{Digest, Sha256};
            let host = std::env::var("COMPUTERNAME").or_else(|_| std::env::var("HOSTNAME")).unwrap_or_default();
            let file = std::path::absolute(&path).unwrap_or_else(|_| path.clone());
            format!("{:x}", Sha256::digest(format!("{host}/{src}/{}", file.display())))
        });
        let source = Arc::new(Source {
            producer,
            src,
            stream: unique_id(),
            session: IDS.fetch_add(1, Ordering::Relaxed).into(),
            ..Source::default()
        });
        let mut writer = Writer { path, log: None, retry: None, source: source.clone() };
        let (tx, mut rx) = mpsc::channel::<WriterMsg>(QUEUE);
        std::thread::Builder::new().name("watch-writer".into()).spawn(move || {
            while let Some(msg) = rx.blocking_recv() {
                match msg {
                    WriterMsg::Entry(entry) => writer.write(entry),
                    WriterMsg::Flush(ack) => {
                        if let Some(log) = &mut writer.log {
                            let _ = log.file.flush();
                        }
                        let _ = ack.send(());
                    }
                }
            }
        })?;
        let sink = Self { tx, source };
        sink.write_calibration(&SafetyCalibration::default());
        let weak = sink.tx.downgrade();
        let source = sink.source.clone();
        std::thread::Builder::new().name("watch-heartbeat".into()).spawn(move || {
            loop {
                std::thread::sleep(Duration::from_secs(1));
                let Some(tx) = weak.upgrade() else { break };
                Self { tx, source: source.clone() }.heartbeat();
            }
        })?;
        Ok(sink)
    }

    /// Cumulative records rejected at the queue, including critical ones.
    pub fn dropped_count(&self) -> u64 {
        self.source.dropped.load(Ordering::Relaxed)
    }

    pub fn last_write_ms(&self) -> u64 {
        self.source.last_write.load(Ordering::Relaxed)
    }

    pub fn last_write_age(&self) -> Duration {
        Duration::from_millis(now_ms().saturating_sub(self.last_write_ms()))
    }

    /// For offline callers and tests. Never wait for the writer during flight or reconnect.
    pub fn flush(&self) {
        let deadline = std::time::Instant::now() + Duration::from_secs(15);
        let (ack_tx, ack_rx) = std::sync::mpsc::sync_channel(1);
        let mut msg = WriterMsg::Flush(ack_tx);
        loop {
            match self.tx.try_send(msg) {
                Ok(()) => break,
                Err(mpsc::error::TrySendError::Full(returned)) => {
                    if std::time::Instant::now() >= deadline {
                        return;
                    }
                    msg = returned;
                    std::thread::sleep(Duration::from_millis(1));
                }
                Err(mpsc::error::TrySendError::Closed(_)) => return,
            }
        }
        if let Some(left) = deadline.checked_duration_since(std::time::Instant::now()) {
            let _ = ack_rx.recv_timeout(left);
        }
    }

    /// Best-effort bounded flush for reconnect paths: returns immediately if the writer queue is
    /// full and waits at most `limit` for the writer thread so a slow or hung disk cannot stall
    /// reconnecting to a ship in flight.
    pub fn flush_within(&self, limit: Duration) {
        let (ack_tx, ack_rx) = std::sync::mpsc::sync_channel(1);
        if self.tx.try_send(WriterMsg::Flush(ack_tx)).is_ok() {
            let _ = ack_rx.recv_timeout(limit);
        }
    }

    pub fn send_at(&self, ts_us: u64, kind: &str, name: &str, mut fields: Value) {
        let source = &self.source;
        if self.tx.capacity() > CRITICAL_RESERVE && source.pending.load(Ordering::Relaxed) > 0 {
            let dropped = source.pending.swap(0, Ordering::Relaxed);
            if dropped > 0
                && !self.enqueue(now_us(), "meta", "telemetry_dropped", json!({"payload":{"dropped":dropped}}), true)
            {
                source.pending.fetch_add(dropped, Ordering::Relaxed);
            }
        }
        let critical = match kind {
            "operation" => !matches!(name, "progress_changed" | "wait_entered" | "wait_exited" | "heartbeat"),
            "event" => matches!(name, "attacked_by" | "locked_by" | "hull_low" | "hull_critical" | "game_message"),
            "decision" => matches!(name, "psf_calibration" | "psf_snapshot" | "combat_event" | "guard_escape" | "mode" | "step_mismatch" | "control_loop_hung"),
            _ => kind == "meta",
        };
        self.observe_flight_signal(ts_us / 1000, kind, name, &fields);
        operations::correlate(&mut fields);
        self.enqueue(ts_us, kind, name, fields, critical);
    }

    fn enqueue(&self, ts_us: u64, kind: &str, name: &str, fields: Value, critical: bool) -> bool {
        let source = &self.source;
        let seq = source.seq.fetch_add(1, Ordering::Relaxed) + 1;
        if let Ok(permit) = self.tx.try_reserve()
            && (critical || self.tx.capacity() >= CRITICAL_RESERVE)
        {
            permit.send(WriterMsg::Entry(Entry {
                ts_us,
                seq,
                kind: kind.into(),
                name: name.into(),
                fields,
                session: source.session.load(Ordering::Relaxed),
                asset: source.asset.load(Ordering::Relaxed),
            }));
            return true;
        }
        source.pending.fetch_add(1, Ordering::Relaxed);
        source.dropped.fetch_add(1, Ordering::Relaxed);
        if critical {
            source.critical_dropped.fetch_add(1, Ordering::Relaxed);
        }
        false
    }

    /// Writes a meta, event, or decision record whose structured content is `payload`.
    pub fn write(&self, kind: &str, name: &str, payload: Value) {
        self.send_at(now_us(), kind, name, Value::Object(serde_json::Map::from_iter([("payload".into(), payload)])));
    }

    /// Writes an event of the game, with the time the game gave it in seconds.
    pub fn write_event(&self, name: &str, payload: Value, game_time: Option<f64>) {
        self.event_at(now_us(), name, payload, game_time);
    }

    pub fn event_at(&self, at: u64, name: &str, payload: Value, game_time: Option<f64>) {
        self.observed(at);
        let mut fields = json!({"payload": payload});
        if let Some(seconds) = game_time {
            fields["game_time"] = json!(seconds);
        }
        self.send_at(at, "event", name, fields);
    }

    /// Writes a `psf_calibration` record so `ghost_world::decision_replay` reproduces the exact
    /// calibration constants used during the run.
    pub fn write_calibration(&self, cal: &SafetyCalibration) {
        if let Ok(payload) = serde_json::to_value(cal) {
            self.write("decision", "psf_calibration", payload);
        }
    }

    /// Writes a `psf_snapshot` chain decision record replayable by
    /// `ghost_world::decision_replay::replay_log_files`.
    pub fn write_chain_snapshot(
        &self,
        trigger: &str,
        step_index: Option<usize>,
        state: &WorldState,
        envelope: &RiskEnvelope,
        recorded: &ChainState,
    ) {
        let snap = DecisionSnapshot {
            ts_ms: Some(now_ms()),
            trigger: trigger.to_owned(),
            step_index,
            kind: SnapshotKind::Chain { state: state.clone(), envelope: *envelope, recorded: recorded.clone() },
        };
        if let Ok(payload) = serde_json::to_value(snap) {
            self.write("decision", "psf_snapshot", payload);
        }
    }

    /// Writes what came of a call that was sent `took` ago.
    pub fn write_poll(&self, name: &str, args: &Value, outcome: &Result<Value>, took: Duration) {
        self.poll_at(now_us(), name, args, outcome, took);
    }

    fn poll_at(&self, at: u64, name: &str, args: &Value, outcome: &Result<Value>, took: Duration) {
        if let Ok(result) = outcome {
            self.observed(at);
            if name == "get_ship_state" {
                if let Some(id) = result["ship_item_id"].as_u64() {
                    self.ship(id);
                }
                if let Ok(mut position) = self.source.position.try_lock() {
                    *position = (crate::resolve::parse_vec3(&result["position"]), result["solar_system_id"].as_u64());
                }
            }
            self.activity_poll_with_args(at, name, args, result);
        }
        // Skip copying large game replies when the worker is saturated.
        if self.tx.capacity() <= CRITICAL_RESERVE {
            self.source.seq.fetch_add(1, Ordering::Relaxed);
            self.source.pending.fetch_add(1, Ordering::Relaxed);
            self.source.dropped.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let (what, came) = match outcome {
            Ok(result) => ("result", result.clone()),
            Err(error) => ("error", json!({"code": null, "reason": "client", "message": format!("{error:#}")})),
        };
        let mut fields = json!({"args": args,"took_ms": took.as_millis() as u64});
        fields[what] = came;
        self.send_at(at, "poll", name, fields);
    }
}

/// `GhostClient` wrapper that mirrors every RPC and batch reply into a `LogSink` without altering
/// call ordering or blocking on disk. Without a sink it only passes the calls on.
pub struct LoggingClient<T> {
    inner: T,
    log: Option<LogSink>,
    /// The last key given to `log_change` under each name.
    last_keys: HashMap<String, String>,
}

impl<T> LoggingClient<T> {
    pub fn new(inner: T, log: impl Into<Option<LogSink>>) -> Self {
        Self { inner, log: log.into(), last_keys: HashMap::new() }
    }

    pub fn inner(&self) -> &T {
        &self.inner
    }

    pub fn into_inner(self) -> T {
        self.inner
    }
}

/// How long an answer may take before the log names the calls it is for.
const SLOW_ANSWER: Duration = Duration::from_secs(2);

/// Waits for the answer to `calls` and names them in the log again and again while it is due. That also shows
/// the daemon's watchdog that its loop is alive, until the client gives up on the answer.
async fn answer_to<R>(calls: &[&str], log: &LogSink, answer: impl Future<Output = R>) -> R {
    let mut answer = std::pin::pin!(answer);
    let asked = Instant::now();
    loop {
        if let Ok(answer) = tokio::time::timeout(SLOW_ANSWER, &mut answer).await {
            return answer;
        }
        let waited_s = asked.elapsed().as_secs();
        log.write("decision", "slow_answer", json!({"calls": calls, "waited_s": waited_s}));
    }
}

impl<T: GhostClient> GhostClient for LoggingClient<T> {
    type Beside = LoggingClient<T::Beside>;

    async fn beside(&self) -> Result<Self::Beside> {
        let inner = self.inner.beside().await?;
        Ok(LoggingClient { inner, log: self.log.clone(), last_keys: self.last_keys.clone() })
    }

    async fn call(&mut self, command: &str, arguments: Value) -> Result<Value> {
        let Some(log) = &self.log else { return self.inner.call(command, arguments).await };
        let mutating = gmind_client::scope_of(command).is_some_and(|scope| scope != "observe");
        let wait = mutating.then(|| {
            Interval::new(
                log,
                Wait::CommandResponse,
                json!({"command":command,"timeout_ms":gmind_client::time_limit(command).as_millis()}),
            )
        });
        let sent = Instant::now();
        let outcome = answer_to(&[command], log, self.inner.call(command, arguments.clone())).await;
        let at = now_us();
        let elapsed = sent.elapsed();
        if let Some(wait) = wait {
            let (event, failure) = match &outcome {
                Ok(_) => {
                    log.source.health.action_us.store(at, Ordering::Relaxed);
                    ("command_accepted", Value::Null)
                }
                Err(err) => (
                    "command_failed",
                    err.downcast_ref::<gmind_client::GameError>()
                        .map(|e| json!({"code":e.code,"reason":e.reason}))
                        .unwrap_or_else(|| json!({"reason":"client"})),
                ),
            };
            log.send_at(
                at,
                "operation",
                event,
                json!({"payload":{"command":command,"failure":failure,"wait_id":wait.id()}}),
            );
        }
        log.poll_at(at, command, &arguments, &outcome, elapsed);
        outcome
    }

    fn log_change(&mut self, name: &str, key: &str, payload: Value) {
        let Some(log) = &self.log else { return };
        let last = self.last_keys.entry(name.to_owned()).or_default();
        if last != key {
            key.clone_into(last);
            log.write("decision", name, payload);
        }
    }

    fn kept(&mut self) -> Option<KeptGuard<'_>> {
        self.inner.kept()
    }

    fn since_landing(&self) -> Option<Duration> {
        self.inner.since_landing()
    }

    fn recent_events(&self, name: &str, within: Duration) -> Option<Vec<Value>> {
        self.inner.recent_events(name, within)
    }

    fn set_harmless(&self, ships: HashSet<String>) {
        self.inner.set_harmless(ships);
    }

    fn is_in_front(&self) -> Option<bool> {
        self.inner.is_in_front()
    }

    fn holds_lease(&self) -> bool {
        self.inner.holds_lease()
    }

    async fn try_claim(&mut self, controller_id: &str, ttl_seconds: u32) -> Result<Value> {
        let result = self.inner.try_claim(controller_id, ttl_seconds).await;
        if let Some(log) = &self.log {
            log.lease(if result.is_ok() { "held" } else { "refused" }, controller_id);
        }
        result
    }

    async fn release(&mut self) -> Result<()> {
        let result = self.inner.release().await;
        if let Some(log) = &self.log {
            log.lease(if result.is_ok() { "released" } else { "lost" }, "local");
        }
        result
    }

    async fn wait_event(&mut self, names: &[&str], timeout: Duration) -> Result<Option<Value>> {
        let _wait =
            self.log.as_ref().filter(|_| !names.is_empty()).map(|log| {
                Interval::new(log, Wait::GameEvent, json!({"events":names,"timeout_ms":timeout.as_millis()}))
            });
        self.inner.wait_event(names, timeout).await
    }

    async fn call_batch(&mut self, calls: &[(&str, Value)]) -> Result<Vec<Result<Value>>> {
        let Some(log) = &self.log else { return self.inner.call_batch(calls).await };
        let names: Vec<_> = calls.iter().map(|(command, _)| *command).collect();
        let sent = Instant::now();
        let results = answer_to(&names, log, self.inner.call_batch(calls)).await?;
        let at = now_us();
        let elapsed = sent.elapsed();
        for ((command, args), outcome) in calls.iter().zip(&results) {
            log.poll_at(at, command, args, outcome, elapsed);
        }
        Ok(results)
    }
}


#[cfg(test)]
mod reliability;

#[cfg(any(test, feature = "test-clock"))]
pub struct TestLogCapture(mpsc::Receiver<WriterMsg>);

#[cfg(any(test, feature = "test-clock"))]
impl TestLogCapture {
    pub fn drain(&mut self) -> Vec<(String, String, Value)> {
        let mut out = Vec::new();
        while let Ok(WriterMsg::Entry(e)) = self.0.try_recv() {
            out.push((e.kind.to_owned(), e.name, e.fields));
        }
        out
    }
}

#[cfg(any(test, feature = "test-clock"))]
pub fn test_paused_writer(capacity: usize) -> (LogSink, TestLogCapture) {
    let (tx, rx) = mpsc::channel(capacity);
    (LogSink { tx, source: Arc::default() }, TestLogCapture(rx))
}

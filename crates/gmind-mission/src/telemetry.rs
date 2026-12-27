//! Channel-decoupled `watch.ndjson` telemetry logger and `LoggingClient` wrapper.
//!
//! Emits records matching the `watch.ndjson` v1 schema (`v`, monotonic `seq`, Unix `ts_ms`,
//! `src`, `kind`, `name`, plus `args`, `result` or `error`, and `took_ms` for polls and `payload` for meta, event,
//! and `psf_snapshot` / `psf_calibration` decision records) so logs replay directly through
//! `ghost_world::decision_replay::{replay_log_files, audit_thermal_logs}`.

use crate::daemon::now_ms;
use anyhow::{Context, Result};
use ghost_world::decision_replay::{DecisionSnapshot, SnapshotKind};
use ghost_world::safety_filter::{ChainState, RiskEnvelope, SafetyCalibration, WorldState};
use gmind_client::{GhostClient, KeptGuard};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;
use tokio::sync::mpsc;
use tokio::time::Instant;

const DAY_MS: u64 = 86_400_000;
const QUEUE: usize = 4096;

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

struct Entry {
    ts_ms: u64,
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
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)?;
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
    log: DayLog,
    seq: u64,
    src: String,
    last_write_ms: Arc<AtomicU64>,
    dropped: Arc<AtomicU64>,
}

impl Writer {
    fn write(&mut self, entry: Entry) {
        let dropped = self.dropped.swap(0, Ordering::AcqRel);
        if dropped > 0 {
            self.write_raw(Entry {
                ts_ms: entry.ts_ms,
                kind: "meta".to_owned(),
                name: "telemetry_dropped".to_owned(),
                fields: json!({"payload": {"dropped": dropped}}),
            });
        }
        self.write_raw(entry);
    }

    fn write_raw(&mut self, entry: Entry) {
        self.seq += 1;
        let ts_ms = entry.ts_ms;
        let mut record = json!({
            "v": 1,
            "seq": self.seq,
            "ts_ms": ts_ms,
            "src": self.src,
            "kind": entry.kind,
            "name": entry.name,
        });
        if let (Some(record), Some(fields)) = (record.as_object_mut(), entry.fields.as_object()) {
            record.extend(fields.clone());
        }
        let is_start = entry.kind == "meta" && entry.name == "start";
        if self.log.write(&record.to_string(), ts_ms, is_start).is_ok() {
            self.last_write_ms.store(ts_ms, Ordering::Release);
        }
    }
}

/// Cloneable producer for one NDJSON telemetry log. Writes are best-effort on a background thread
/// so slow disk I/O never stalls the Ghost Protocol flight loop.
#[derive(Clone)]
pub struct LogSink {
    tx: mpsc::Sender<WriterMsg>,
    last_write_ms: Arc<AtomicU64>,
    dropped: Arc<AtomicU64>,
}

impl std::fmt::Debug for LogSink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LogSink").finish_non_exhaustive()
    }
}

impl LogSink {
    pub fn spawn(path: impl AsRef<Path>, src: impl Into<String>) -> Result<Self> {
        let path = path.as_ref().to_owned();
        let last_write_ms = Arc::new(AtomicU64::new(now_ms()));
        let dropped = Arc::new(AtomicU64::new(0));
        let log = DayLog::open(path).context("opening watch.ndjson telemetry log")?;
        let mut writer = Writer {
            log,
            seq: 0,
            src: src.into(),
            last_write_ms: Arc::clone(&last_write_ms),
            dropped: Arc::clone(&dropped),
        };
        let (tx, mut rx) = mpsc::channel::<WriterMsg>(QUEUE);
        std::thread::spawn(move || {
            while let Some(msg) = rx.blocking_recv() {
                match msg {
                    WriterMsg::Entry(entry) => writer.write(entry),
                    WriterMsg::Flush(ack) => {
                        let _ = writer.log.file.flush();
                        let _ = ack.send(());
                    }
                }
            }
        });
        let sink = Self { tx, last_write_ms, dropped };
        sink.write_calibration(&SafetyCalibration::default());
        Ok(sink)
    }

    /// Number of telemetry records currently awaiting reporting after queue overflow.
    pub fn dropped_count(&self) -> u64 {
        self.dropped.load(Ordering::Acquire)
    }

    /// Unix timestamp (ms) of the most recent record written to `watch.ndjson`.
    pub fn last_write_ms(&self) -> u64 {
        self.last_write_ms.load(Ordering::Acquire)
    }

    /// Elapsed duration since the most recent record was written to `watch.ndjson`.
    pub fn last_write_age(&self) -> Duration {
        let last = self.last_write_ms();
        Duration::from_millis(now_ms().saturating_sub(last))
    }

    /// Waits for all queued telemetry records up to this point to be written and flushed to disk.
    pub fn flush(&self) {
        let (ack_tx, ack_rx) = std::sync::mpsc::sync_channel(1);
        if self.tx.try_send(WriterMsg::Flush(ack_tx)).is_ok() {
            let _ = ack_rx.recv_timeout(Duration::from_secs(30));
        }
    }

    fn send(&self, kind: &str, name: &str, fields: Value) {
        if let Err(mpsc::error::TrySendError::Full(_)) = self.tx.try_send(WriterMsg::Entry(Entry {
            ts_ms: now_ms(),
            kind: kind.to_owned(),
            name: name.to_owned(),
            fields,
        })) {
            self.dropped.fetch_add(1, Ordering::AcqRel);
        }
    }

    /// Writes a meta, event, or decision record whose structured content is `payload`.
    pub fn write(&self, kind: &str, name: &str, payload: Value) {
        self.send(kind, name, json!({"payload": payload}));
    }

    /// Writes an event of the game, with the time the game gave it in seconds.
    pub fn write_event(&self, name: &str, payload: Value, game_time: Option<f64>) {
        let mut fields = json!({"payload": payload});
        if let Some(seconds) = game_time {
            fields["game_time"] = json!(seconds);
        }
        self.send("event", name, fields);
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
            kind: SnapshotKind::Chain {
                state: state.clone(),
                envelope: *envelope,
                recorded: recorded.clone(),
            },
        };
        if let Ok(payload) = serde_json::to_value(snap) {
            self.write("decision", "psf_snapshot", payload);
        }
    }

    /// Writes what came of a call that was sent `took` ago.
    pub fn write_poll(&self, name: &str, args: &Value, outcome: &Result<Value>, took: Duration) {
        let (what, came) = match outcome {
            Ok(result) => ("result", result.clone()),
            Err(error) => ("error", json!({"code": null, "reason": "client", "message": format!("{error:#}")})),
        };
        self.send("poll", name, json!({"args": args, (what): came, "took_ms": took.as_millis() as u64}));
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
        let sent = Instant::now();
        let outcome = answer_to(&[command], log, self.inner.call(command, arguments.clone())).await;
        log.write_poll(command, &arguments, &outcome, sent.elapsed());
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
        self.inner.try_claim(controller_id, ttl_seconds).await
    }

    async fn release(&mut self) -> Result<()> {
        self.inner.release().await
    }

    async fn wait_event(&mut self, names: &[&str], timeout: Duration) -> Result<Option<Value>> {
        self.inner.wait_event(names, timeout).await
    }

    async fn call_batch(&mut self, calls: &[(&str, Value)]) -> Result<Vec<Result<Value>>> {
        let Some(log) = &self.log else { return self.inner.call_batch(calls).await };
        let names: Vec<_> = calls.iter().map(|(command, _)| *command).collect();
        let sent = Instant::now();
        let results = answer_to(&names, log, self.inner.call_batch(calls)).await?;
        for ((command, args), outcome) in calls.iter().zip(&results) {
            log.write_poll(command, args, outcome, sent.elapsed());
        }
        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::leap_game::{LeapGame, READ_S};
    use crate::safety::{SafetyLimits, read_safety_snapshot};
    use ghost_world::decision_replay::replay_log_files;
    use ghost_world::safety_filter::chain;

    #[tokio::test(start_paused = true)]
    async fn a_logged_client_reads_the_temperature_no_more_often_than_its_own() {
        let dir = tempfile::tempdir().unwrap();
        let sink = LogSink::spawn(dir.path().join("watch.ndjson"), "gmind-test").unwrap();
        let game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        let mut client = LoggingClient::new(game, sink);
        for _ in 0..3 {
            read_safety_snapshot(&mut client, &SafetyLimits::default()).await.unwrap();
        }
        assert_eq!(client.into_inner().calls["get_temperature"], 1);
    }

    #[tokio::test(start_paused = true)]
    async fn a_connection_beside_a_logged_one_goes_on_with_its_log() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("watch.ndjson");
        let sink = LogSink::spawn(&path, "gmind-test").unwrap();
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        let used = game.share(async |link| {
            let mut client = LoggingClient::new(link, sink.clone());
            client.log_change("outside", "cold", json!({}));
            let mut other = client.beside().await.unwrap();
            other.log_change("outside", "cold", json!({}));
            other.call("get_vitals", json!({})).await.unwrap();
        });
        used.await;
        sink.flush();
        let log = std::fs::read_to_string(&path).unwrap();
        let names = log.lines().map(|line| serde_json::from_str::<Value>(line).unwrap()["name"].clone());
        // The first is what every log begins with.
        assert_eq!(names.skip(1).collect::<Vec<_>>(), ["outside", "get_vitals"]);
    }

    #[tokio::test(start_paused = true)]
    async fn every_answer_in_the_log_tells_how_long_it_took() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("watch.ndjson");
        let sink = LogSink::spawn(&path, "gmind-test").unwrap();
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.order_s = 5.0;
        let mut client = LoggingClient::new(game, sink.clone());
        client.call("stop", json!({})).await.unwrap();
        let reads = [("get_vitals", json!({})), ("get_direction", json!({"ball_id": "nothing"}))];
        client.call_batch(&reads).await.unwrap();
        sink.flush();
        let log = std::fs::read_to_string(&path).unwrap();
        let records: Vec<Value> = log.lines().map(|line| serde_json::from_str(line).unwrap()).collect();
        let polls = records.iter().filter(|record| record["kind"] == "poll");
        let polls: Vec<_> =
            polls.map(|poll| (poll["name"].as_str().unwrap(), &poll["took_ms"], poll["error"].is_null())).collect();
        let read_ms = &json!((READ_S * 1e3) as u64);
        let order_ms = &json!(5_000);
        assert_eq!(polls, [("stop", order_ms, true), ("get_vitals", read_ms, true), ("get_direction", read_ms, false)]);
    }

    /// The decisions of this name that two minutes of looks around `game` leave in the log.
    async fn decisions(game: LeapGame, limits: &SafetyLimits, name: &str) -> Vec<Value> {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("watch.ndjson");
        let sink = LogSink::spawn(&path, "gmind-test").unwrap();
        let mut client = LoggingClient::new(game, sink.clone());
        for _ in 0..60 {
            read_safety_snapshot(&mut client, limits).await.unwrap();
            client.wait_event(&[], Duration::from_secs(2)).await.unwrap();
        }
        sink.flush();
        let log = std::fs::read_to_string(&path).unwrap();
        let records = log.lines().map(|line| serde_json::from_str::<Value>(line).unwrap());
        let named = records.filter(|r| r["name"] == name && r["kind"] == "decision");
        named.map(|r| r["payload"].clone()).collect()
    }

    #[tokio::test(start_paused = true)]
    async fn looks_in_a_step_log_a_verdict_on_the_players_around_when_it_changes() {
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        // It passes 5 km away and is too far off to come in time after 100 s.
        game.players = vec![("Passer", [500_000.0, 5_000.0, 15_000.0], [0.0, 0.0, -500.0])];
        let verdicts = decisions(game, &SafetyLimits::default(), "group_fire").await;
        assert_eq!(verdicts[0]["estimate"], json!(true));
        assert_eq!(verdicts[0]["could_fire"][0]["weapon_assumed"], json!(true));
        assert!(verdicts[0]["summary"].as_str().unwrap().contains("assumed Cutting Laser"));
        let verdicts: Vec<_> =
            verdicts.iter().map(|v| (v["verdict"].clone(), v["could_fire"][0]["name"].clone())).collect();
        assert_eq!(verdicts, [(json!("stay"), json!("Passer")), (json!("stay"), Value::Null)]);
    }

    #[tokio::test(start_paused = true)]
    async fn looks_log_which_friends_come_near_and_when_they_are_gone() {
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.tribe = Some(vec!["Mate"]);
        game.players = vec![("Mate", [500_000.0, 5_000.0, 0.0], [0.0, 400.0, 0.0])];
        let told = decisions(game, &SafetyLimits::default(), "group_fire").await;
        let told: Vec<_> = told.iter().map(|told| (told["verdict"].clone(), told["friends"].clone())).collect();
        assert_eq!(told, [(json!("stay"), json!(["Mate"])), (json!("stay"), json!([]))]);
    }

    #[tokio::test(start_paused = true)]
    async fn looks_log_a_verdict_on_the_raiders_around_where_they_count() {
        for flee_raiders in [true, false] {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
            game.ship.hull_damage = 100.0;
            // At first nobody is near enough to do a point of damage.
            let coming = |y_m| ("Shambler", [500_000.0, y_m, 0.0], [0.0, -2_800.0, 0.0]);
            game.raiders = [vec![coming(300_000.0)], vec![coming(330_000.0); 11]].concat();
            let limits = SafetyLimits { flee_raiders, ..SafetyLimits::default() };
            let verdicts = decisions(game, &limits, "raid").await;
            assert!(verdicts.iter().all(|v| v["hull_left"] == 2_000.0), "{verdicts:?}");
            let told = |v: &Value| (v["raiders"].as_array().unwrap().len(), v["leap_first"] == true, v["verdict"].clone());
            let verdicts: Vec<_> = verdicts.iter().map(told).collect();
            let expected = [(1, false, "stay"), (12, false, "stay"), (12, true, "stay"), (12, true, "leave")]
                .map(|(raiders, leap_first, verdict)| (raiders, leap_first, json!(verdict)));
            assert_eq!(verdicts, if flee_raiders { &expected[..] } else { &[] });
        }
    }

    #[test]
    fn a_log_goes_aside_under_the_day_of_its_first_record_as_soon_as_it_can() {
        let dir = tempfile::tempdir().unwrap();
        let open = || {
            let log = DayLog::open(dir.path().join("watch.ndjson")).unwrap();
            Writer { log, seq: 0, src: "gmind-test".into(), last_write_ms: Arc::default(), dropped: Arc::default() }
        };
        let write = |writer: &mut Writer, days: f64, name: &str| {
            let ts_ms = (days * DAY_MS as f64) as u64;
            writer.write(Entry { ts_ms, kind: "meta".into(), name: name.into(), fields: json!({}) });
        };
        let names = |file: &str| -> Vec<String> {
            let log = std::fs::read_to_string(dir.path().join(file)).unwrap_or_default();
            let records = log.lines().map(|line| serde_json::from_str::<Value>(line).unwrap());
            records.map(|record| record["name"].as_str().unwrap().to_owned()).collect()
        };
        let mut first = open();
        write(&mut first, 20_000.4, "start");
        write(&mut first, 20_000.5, "a");
        let mut second = open();
        // The file cannot take the name of a folder.
        let in_the_way = dir.path().join("watch-2024-10-04.ndjson");
        std::fs::create_dir(&in_the_way).unwrap();
        write(&mut first, 20_001.1, "b");
        std::fs::remove_dir(&in_the_way).unwrap();
        write(&mut first, 20_001.2, "c");
        write(&mut first, 20_000.9, "late");
        assert_eq!(names("watch-2024-10-04.ndjson"), ["start", "a", "b"]);
        assert_eq!(names("watch.ndjson"), ["start", "c", "late"], "the new file repeats the daemon's start");
        // A daemon that has the old file open goes on in the new one, and so does one that starts on the same day.
        write(&mut second, 20_001.3, "d");
        write(&mut open(), 20_001.4, "e");
        // The day is that of "c", whenever the file was changed last and whenever the daemon started.
        write(&mut open(), 20_003.5, "f");
        assert_eq!(names("watch-2024-10-04.ndjson"), ["start", "a", "b"]);
        assert_eq!(names("watch-2024-10-05.ndjson"), ["start", "c", "late", "d", "e"]);
        assert_eq!(names("watch.ndjson"), ["f"]);
    }

    #[test]
    fn emitted_psf_snapshots_replay_with_zero_diffs() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("watch.ndjson");
        let cal = SafetyCalibration::default();
        let ws = WorldState {
            external_k: 90.0,
            internal_k: 130.0,
            overheat_at_k: 500.0,
            hull_hp: 2000.0,
            hull_max: 2000.0,
            cap_mj: 200.0,
            cap_max_mj: 250.0,
            ..WorldState::default()
        };
        let env = RiskEnvelope::default();
        let state = chain(&ws, &env, &cal);

        {
            let sink = LogSink::spawn(&path, "gmind-test").unwrap();
            sink.write_poll("get_temperature", &json!({}), &Ok(json!({"external": 90.0})), Duration::ZERO);
            sink.write_chain_snapshot("tick", Some(0), &ws, &env, &state);
        }

        // Wait briefly for the background writer thread to flush on drop.
        for _ in 0..100 {
            let text = std::fs::read_to_string(&path).unwrap_or_default();
            if text.lines().count() >= 3 {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }

        let summary = replay_log_files(&[path], None).unwrap();
        assert_eq!(summary.files_scanned, 1);
        assert_eq!(summary.calibrations_loaded, 1);
        assert_eq!(summary.total_snapshots, 1);
        assert_eq!(summary.exact, 1);
        assert_eq!(summary.loosening, 0);
        assert_eq!(summary.tightening, 0);
        assert_eq!(summary.parse_errors, 0);
    }

    #[test]
    fn writer_emits_telemetry_dropped_record_when_overflow_occurred() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("watch.ndjson");
        let dropped = Arc::new(AtomicU64::new(7));
        let mut writer = Writer {
            log: DayLog::open(path.clone()).unwrap(),
            seq: 0,
            src: "gmind-test".into(),
            last_write_ms: Arc::default(),
            dropped: Arc::clone(&dropped),
        };
        writer.write(Entry {
            ts_ms: 1_700_000_000_000,
            kind: "decision".into(),
            name: "ping".into(),
            fields: json!({"payload": {}}),
        });
        assert_eq!(dropped.load(Ordering::Acquire), 0);
        let raw = std::fs::read_to_string(&path).unwrap();
        let records: Vec<Value> = raw.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        assert_eq!(records.len(), 2);
        assert_eq!(records[0]["kind"], "meta");
        assert_eq!(records[0]["name"], "telemetry_dropped");
        assert_eq!(records[0]["payload"]["dropped"], 7);
        assert_eq!(records[1]["name"], "ping");
    }
}

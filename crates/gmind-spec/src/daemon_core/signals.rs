use super::*;
use crate::run_options::is_self_cloak_error;
use tokio::time::Instant;

/// How long a post-gate-jump cloak lasts (60 s server timer plus a small margin).
const GATE_CLOAK_DURATION: Duration = Duration::from_secs(65);
/// Minimum age (seconds) of `get_respawn_state.death.died_at` required to prove that a
/// `ship_lost` / `death_screen` burst while `ascend_offered == true` came from an Ascend rather
/// than a fresh ship destruction.
const ASCEND_STALE_DEATH_MIN_AGE_S: i64 = 600;
/// Maximum time to hold a deferred `ship_lost` / `death_screen` waiting for `get_respawn_state`
/// to confirm an Ascend before failing safe and logging it as a real ship loss.
const PENDING_SHIP_LOSS_TIMEOUT: Duration = Duration::from_secs(8);
/// Window after confirming an Ascend during which a trailing Pipe 1 `death_screen` (or duplicate
/// `ship_lost`) from the same Ascend burst is suppressed instead of leaking as a fresh loss.
/// Cleared immediately on any combat hit, `attacked_by`, or `hull_low` signal.
const ASCEND_SUPPRESS_TRAILING_WINDOW: Duration = Duration::from_secs(15);

#[derive(Debug)]
struct PendingShipLoss {
    started_at: Instant,
    events: Vec<(u64, String, Value, Option<f64>)>,
}

/// A jump through a gate, by the ids of the two systems and the name of the second.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GateJump {
    pub from: u64,
    pub to: u64,
    pub to_name: Option<String>,
}

/// Lock-free signal flags populated by Pipe 1 (`into_events`) and consumed by the owner loop /
/// shadow poller. Includes an immediate `tokio::sync::Notify` wakeup so incoming events cut
/// tick latency to <1 ms without polling or lock contention.
#[derive(Debug, Default)]
pub struct EventSignals {
    pub incoming_combat_hit: AtomicBool,
    pub attacked_by: AtomicBool,
    pub locked_by: AtomicBool,
    pub hull_low: AtomicBool,
    pub industry_job_ready: AtomicBool,
    pub object_changed: AtomicBool,
    pub dock_changed: AtomicBool,
    pub scan_finished: AtomicBool,
    /// Whether a `death_screen` or `respawn_map` event arrived on Pipe 1.
    pub respawn_event: AtomicBool,
    /// Whether the character sheet recently reported `ascend_offered: true`.
    ascend_offered: AtomicBool,
    /// Deferred `ship_lost` / `death_screen` Pipe 1 events held briefly when `ascend_offered` is
    /// true and no combat/hull warning was active, until `get_respawn_state` confirms Ascend vs loss.
    pending_loss: Mutex<Option<PendingShipLoss>>,
    /// Short suppression deadline after confirming an Ascend so a trailing Pipe 1 `death_screen`
    /// arriving milliseconds after `resolve_pending_loss` does not leak as a real death.
    ascend_suppressed_until: Mutex<Option<Instant>>,
    /// One-shot cause string recorded whenever a real `ship_lost` (not a confirmed Ascend) is
    /// observed or flushed from `pending_loss`.
    confirmed_ship_lost: Mutex<Option<String>>,
    /// Whether a cast has taken the ship to where it was cast.
    pub got_away: AtomicBool,
    /// How many [`NeedsAnswers`] there are.
    need_answers: AtomicUsize,
    /// How many [`OnlyWaits`] there are.
    wait: AtomicUsize,
    pub events_received: AtomicU64,
    /// Counts the events that change what a goal can do, such as an object coming into view.
    pub changes: AtomicU64,
    gate_jumps: Mutex<Vec<GateJump>>,
    /// The system the last cast came down in. 0 when the ship has jumped since.
    cast_to: AtomicU64,
    /// The same for the owner loop, until it takes it.
    cast_arrived: Mutex<Option<u64>>,
    /// Set when the last `cast_arrived` event reported `outcome: "off_target"`.
    cast_off_target: AtomicBool,
    /// Deadline while the ship is known to be under a post-gate-jump cloak.
    cloaked_until: Mutex<Option<Instant>>,
    /// Every event, for the client whose waits inside a step end when theirs arrives.
    pub feed: Arc<EventFeed>,
    combat_messages: Mutex<VecDeque<(u64, Value)>>,
    wrecks: Mutex<WreckWatch>,
    wake: tokio::sync::Notify,
}

/// Keeps the daemon's orders to printers and refineries back for as long as it lives, because the game answers nothing
/// at all for up to some seconds while it empties one. A Leap under way and an escape cannot wait that long.
#[derive(Debug)]
pub struct NeedsAnswers(Arc<EventSignals>);

impl NeedsAnswers {
    pub fn new(signals: Option<&Arc<EventSignals>>) -> Option<Self> {
        let signals = Arc::clone(signals?);
        signals.need_answers.fetch_add(1, Ordering::AcqRel);
        Some(Self(signals))
    }
}

impl Drop for NeedsAnswers {
    fn drop(&mut self) {
        self.0.need_answers.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Tells for as long as it lives that the step does nothing but wait, as while a cast takes the ship along. So the daemon
/// can give an order now that nothing hurries, and none of the step's own has to wait for the answer to it.
#[derive(Debug)]
pub struct OnlyWaits(Arc<EventSignals>);

impl OnlyWaits {
    pub fn new(signals: Option<&Arc<EventSignals>>) -> Option<Self> {
        let signals = Arc::clone(signals?);
        signals.wait.fetch_add(1, Ordering::AcqRel);
        Some(Self(signals))
    }
}

impl Drop for OnlyWaits {
    fn drop(&mut self) {
        self.0.wait.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Whether one of these `ships`, by ball id, locks or attacks the ship as the game tells it.
pub(super) fn is_by_one_of(ships: &HashSet<String>, attack: &Value) -> bool {
    attack["ball_id"].as_str().is_some_and(|id| ships.contains(id))
}

impl EventSignals {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Whether something is under way that needs every answer of the game at once.
    pub fn needs_answers(&self) -> bool {
        self.need_answers.load(Ordering::Acquire) > 0
    }

    /// Whether the step under way does nothing but wait.
    pub fn only_waits(&self) -> bool {
        self.wait.load(Ordering::Acquire) > 0
    }

    /// Classifies a subscribed Ghost Protocol event JSON frame, updating lock-free threat/wakeup
    /// signals and forwarding the event verbatim to `LogSink` when present.
    pub fn ingest(&self, message: &Value, sink: Option<&LogSink>) {
        self.ingest_at(crate::telemetry::now_us(), message, sink);
    }

    fn ingest_at(&self, observed_us: u64, message: &Value, sink: Option<&LogSink>) {
        let body = if message.get("params").is_some_and(Value::is_object) {
            &message["params"]
        } else {
            message
        };
        let event_name = body["event"]
            .as_str()
            .or_else(|| message["method"].as_str())
            .unwrap_or("event");
        let payload = body
            .get("payload")
            .cloned()
            .unwrap_or_else(|| body.clone());
        // Seconds by the clock of the game's machine. The message may arrive much later.
        let game_time = body["time"].as_f64();
        let at_ms = game_time.map_or_else(now_ms, |s| (s * 1_000.0) as u64);

        self.events_received.fetch_add(1, Ordering::Relaxed);
        let mut urgent_wake = false;
        let mut combat = false;
        match event_name {
            "game_message" => {
                if payload["kind"] == "notify"
                    && payload["text"].as_str().is_some_and(is_self_cloak_error)
                {
                    self.note_cloaked();
                }
                if is_incoming_combat_hit(&payload) {
                    self.incoming_combat_hit.store(true, Ordering::Release);
                    if let Ok(mut q) = self.combat_messages.lock() {
                        while q.len() >= 128 {
                            q.pop_front();
                        }
                        q.push_back((at_ms, payload.clone()));
                    }
                    combat = true;
                }
            }
            // The ship stays until such an attack hits.
            "attacked_by" | "locked_by" if is_by_one_of(&self.feed.harmless(), &payload) => {}
            "attacked_by" => {
                self.attacked_by.store(true, Ordering::Release);
                combat = true;
            }
            "locked_by" => {
                self.locked_by.store(true, Ordering::Release);
                combat = true;
            }
            "hull_low" | "hull_critical" => {
                self.hull_low.store(true, Ordering::Release);
                combat = true;
            }
            "industry_job_ready" => {
                self.industry_job_ready.store(true, Ordering::Release);
                urgent_wake = true;
            }
            "object_added" | "object_removed" => {
                self.object_changed.store(true, Ordering::Release);
            }
            "dock_changed" => {
                self.dock_changed.store(true, Ordering::Release);
                self.clear_cloak();
                urgent_wake = true;
            }
            "jumped" => {
                let system = |key: &str| payload[key].as_u64().unwrap_or(0);
                let (from, to) = (system("from_solar_system_id"), system("to_solar_system_id"));
                // A cast to another system ends with a jump, too. Only a gate jump grants a gate cloak.
                if self.cast_to.swap(0, Ordering::AcqRel) != to {
                    self.note_cloaked();
                    if let Ok(mut jumps) = self.gate_jumps.lock() {
                        let to_name = payload["to_solar_system_name"].as_str().map(str::to_owned);
                        jumps.push(GateJump { from, to, to_name });
                    }
                }
                urgent_wake = true;
            }
            "scan_finished" => {
                self.scan_finished.store(true, Ordering::Release);
                urgent_wake = true;
            }
            "cast_arrived" => {
                let landed_in = payload["solar_system_id"].as_u64().unwrap_or(0);
                self.cast_to.store(landed_in, Ordering::Release);
                if let Ok(mut arrived) = self.cast_arrived.lock() {
                    *arrived = Some(landed_in);
                }
                if payload["outcome"].as_str() == Some("off_target") {
                    self.cast_off_target.store(true, Ordering::Release);
                }
                if cast_got_away(&payload) {
                    self.clear_cloak();
                    // Whoever hit or locked the ship before the cast is not where it is now.
                    for signal in
                        [&self.incoming_combat_hit, &self.attacked_by, &self.locked_by, &self.hull_low]
                    {
                        signal.store(false, Ordering::Release);
                    }
                    self.got_away.store(true, Ordering::Release);
                }
                urgent_wake = true;
            }
            "came_to_rest" | "status_effect_armed" | "status_effect_disarmed"
            | "status_effect_triggered" | "shell_injured" | "fuel_low" => {
                urgent_wake = true;
            }
            "death_screen" | "respawn_map" => {
                self.respawn_event.store(true, Ordering::Release);
                urgent_wake = true;
            }
            "ship_lost" => {
                if !self.ascend_offered.load(Ordering::Acquire) {
                    self.respawn_event.store(true, Ordering::Release);
                }
                urgent_wake = true;
            }
            _ => {}
        }
        if let Ok(mut wrecks) = self.wrecks.lock() {
            wrecks.note(event_name, &payload, at_ms);
        }
        if matches!(
            event_name,
            "object_added" | "object_removed" | "scan_finished" | "industry_job_ready"
                | "dock_changed" | "jumped" | "cast_arrived" | "status_effect_disarmed"
        ) {
            self.changes.fetch_add(1, Ordering::Release);
        }
        self.feed.push(event_name, json!({"event": event_name, "payload": payload}), combat);
        if urgent_wake || combat {
            self.wake.notify_one();
        }
        if let Some(s) = sink {
            if self.tells_of_hit() {
                self.clear_ascend_suppression();
                self.flush_pending_loss(Some(s));
            }
            if matches!(event_name, "ship_lost" | "death_screen") && !self.tells_of_hit() {
                if self.is_ascend_suppressed() {
                    return;
                }
                if self.ascend_offered.load(Ordering::Acquire)
                    && let Ok(mut pending) = self.pending_loss.lock()
                {
                    let entry = pending.get_or_insert_with(|| PendingShipLoss {
                        started_at: Instant::now(),
                        events: Vec::new(),
                    });
                    entry
                        .events
                        .push((observed_us, event_name.to_owned(), payload, game_time));
                    return;
                }
            }
            s.event_at(observed_us, event_name, payload.clone(), game_time);
            if event_name == "ship_lost" {
                let cause = payload["cause"]
                    .as_str()
                    .or_else(|| payload["reason"].as_str())
                    .filter(|c| !c.is_empty())
                    .unwrap_or("ship lost event")
                    .to_owned();
                if let Ok(mut slot) = self.confirmed_ship_lost.lock() {
                    *slot = Some(cause);
                }
            }
            if let Some(skills_ev) = classify_skills_pipe_event(event_name, &payload) {
                s.write("decision", "skills_event", skills_ev);
            }
            if event_name == "game_message"
                && let Some(combat_ev) = parse_combat_game_message(&payload)
            {
                s.write("decision", "combat_event", combat_ev);
            }
            if event_name == "scan_finished" {
                s.write(
                    "decision",
                    "scan_event",
                    json!({
                        "source": "pipe1",
                        "outcome": payload["outcome"],
                        "reason": payload["reason"],
                        "signatures": payload["signatures"],
                    }),
                );
            }
        }
    }

    /// Updates whether the character sheet currently offers Ascension.
    pub fn set_ascend_offered(&self, offered: bool) {
        self.ascend_offered.store(offered, Ordering::Release);
    }

    pub fn is_ascend_suppressed(&self) -> bool {
        self.ascend_suppressed_until
            .lock()
            .ok()
            .and_then(|until| *until)
            .is_some_and(|until| Instant::now() < until)
    }

    /// Consumes a confirmed real `ship_lost` signal (never set on a confirmed Ascend).
    pub fn take_confirmed_ship_lost(&self) -> Option<String> {
        self.confirmed_ship_lost.lock().ok().and_then(|mut s| s.take())
    }

    fn clear_ascend_suppression(&self) {
        if let Ok(mut until) = self.ascend_suppressed_until.lock() {
            *until = None;
        }
    }

    /// Clears Pipe 1 death/respawn flags recorded during an intentional `Step::Respawn` so the
    /// next daemon observe tick does not mistake the planned ship loss for an unexpected death.
    pub fn clear_intentional_respawn(&self) {
        self.respawn_event.store(false, Ordering::Release);
        if let Ok(mut pending) = self.pending_loss.lock() {
            *pending = None;
        }
        if let Ok(mut confirmed) = self.confirmed_ship_lost.lock() {
            *confirmed = None;
        }
    }

    /// True while a `ship_lost` / `death_screen` burst is awaiting Ascend-vs-loss confirmation.
    pub fn has_pending_loss(&self) -> bool {
        self.pending_loss
            .lock()
            .is_ok_and(|pending| pending.is_some())
    }

    /// Resolves a deferred `ship_lost` / `death_screen` burst using `get_respawn_state`.
    ///
    /// Positive proof of Ascend requires `phase == "death_screen"` AND a parseable `death.died_at`
    /// strictly older than `ASCEND_STALE_DEATH_MIN_AGE_S` (the game replays the previous real death
    /// on Ascend). Any fresh death, missing/unparseable timestamp on `death_screen`, active combat,
    /// or timeout fails safe and emits the original `ship_lost` and `death_screen` events.
    pub fn resolve_pending_loss(
        &self,
        respawn: Option<&Value>,
        now_s: i64,
        solar_system_id: Option<u64>,
        sink: Option<&LogSink>,
    ) -> bool {
        if self.tells_of_hit() {
            self.clear_ascend_suppression();
            self.flush_pending_loss(sink);
            return false;
        }
        let Ok(mut guard) = self.pending_loss.lock() else {
            return false;
        };
        let Some(pending) = guard.as_ref() else {
            return false;
        };
        let phase = respawn.and_then(|r| r["phase"].as_str());
        if phase == Some("death_screen") {
            let died_at_str = respawn.and_then(|r| r["death"]["died_at"].as_str());
            let died_at_s = died_at_str.and_then(parse_death_timestamp_utc_s);
            if let Some(died_s) = died_at_s {
                let age_s = now_s.saturating_sub(died_s);
                if age_s > ASCEND_STALE_DEATH_MIN_AGE_S {
                    let held = guard.take().expect("checked Some");
                    drop(guard);
                    self.ascend_offered.store(false, Ordering::Release);
                    if let Ok(mut until) = self.ascend_suppressed_until.lock() {
                        *until = Some(Instant::now() + ASCEND_SUPPRESS_TRAILING_WINDOW);
                    }
                    let ship_item_id = held
                        .events
                        .iter()
                        .find(|(_, name, _, _)| name == "ship_lost")
                        .and_then(|(_, _, payload, _)| payload.get("ship_item_id").cloned())
                        .filter(|v| !v.is_null());
                    if let Some(s) = sink {
                        s.write(
                            "decision",
                            "pilot_ascended",
                            json!({
                                "ship_item_id": ship_item_id,
                                "solar_system_id": solar_system_id,
                                "stale_died_at": died_at_str,
                                "stale_death_age_s": age_s,
                            }),
                        );
                        s.write(
                            "decision",
                            "skills_event",
                            json!({
                                "event_type": "ascend",
                                "source": "pipe1",
                            }),
                        );
                    }
                    return true;
                }
            }
            // Fresh death timestamp or missing/unparseable died_at on death_screen -> real loss.
            let held = guard.take().expect("checked Some");
            drop(guard);
            self.ascend_offered.store(false, Ordering::Release);
            let cause = respawn
                .and_then(|r| r["death"]["cause"].as_str())
                .filter(|c| !c.is_empty())
                .unwrap_or("death_screen")
                .to_owned();
            if let Ok(mut slot) = self.confirmed_ship_lost.lock() {
                *slot = Some(cause);
            }
            emit_deferred_loss_events(held.events, sink);
            return false;
        }

        // Stay pending while phase is "none" / "dying" / absent until "death_screen" or timeout.
        if pending.started_at.elapsed() >= PENDING_SHIP_LOSS_TIMEOUT {
            let held = guard.take().expect("checked Some");
            drop(guard);
            self.ascend_offered.store(false, Ordering::Release);
            if let Ok(mut slot) = self.confirmed_ship_lost.lock() {
                *slot = Some("ship_lost timeout".to_owned());
            }
            emit_deferred_loss_events(held.events, sink);
        }
        false
    }

    /// Fail-safe flush of any unresolved deferred `ship_lost` / `death_screen` events on shutdown
    /// or disconnect so a real loss is never silently dropped.
    pub fn flush_pending_loss(&self, sink: Option<&LogSink>) {
        if let Ok(mut guard) = self.pending_loss.lock()
            && let Some(held) = guard.take()
        {
            drop(guard);
            self.ascend_offered.store(false, Ordering::Release);
            emit_deferred_loss_events(held.events, sink);
        }
    }

    /// Wakes the owner loop immediately when a Pipe 1 event arrives, or returns after `timeout`.
    /// Whether an event came.
    pub async fn wait_or_timeout(&self, timeout: Duration) -> bool {
        !timeout.is_zero() && tokio::time::timeout(timeout, self.wake.notified()).await.is_ok()
    }

    /// Ends the wait of the owner loop, or its next one.
    pub fn end_wait(&self) {
        self.wake.notify_one();
    }

    /// Consumes the one-shot `industry_job_ready` wakeup flag.
    pub fn take_industry_job_ready(&self) -> bool {
        self.industry_job_ready.swap(false, Ordering::AcqRel)
    }

    /// Consumes the one-shot `object_changed` wakeup flag.
    pub fn take_object_changed(&self) -> bool {
        self.object_changed.swap(false, Ordering::AcqRel)
    }

    /// Consumes the one-shot `dock_changed` flag (used to refresh cached fitted modules).
    pub fn take_dock_changed(&self) -> bool {
        self.dock_changed.swap(false, Ordering::AcqRel)
    }

    /// The gate jumps since the last call.
    pub fn take_gate_jumps(&self) -> Vec<GateJump> {
        self.gate_jumps.lock().map(|mut jumps| std::mem::take(&mut *jumps)).unwrap_or_default()
    }

    pub fn take_scan_finished(&self) -> bool {
        self.scan_finished.swap(false, Ordering::AcqRel)
    }

    pub fn take_respawn_event(&self) -> bool {
        self.respawn_event.swap(false, Ordering::AcqRel)
    }

    /// The system a cast has come down in since the last call, 0 when the game did not say.
    pub fn take_cast_arrived(&self) -> Option<u64> {
        self.cast_arrived.lock().ok().and_then(|mut arrived| arrived.take())
    }

    /// Whether a `cast_arrived` event with `outcome: "off_target"` arrived since the last call.
    pub fn take_cast_off_target(&self) -> bool {
        self.cast_off_target.swap(false, Ordering::AcqRel)
    }

    /// The last exchange of the wrecks around the ship that [`Self::take_exchange`] has not told of yet.
    pub fn last_exchange(&self) -> Option<Exchange> {
        self.wrecks.lock().ok().and_then(|mut wrecks| wrecks.last(now_ms()))
    }

    /// The last exchange of the wrecks around the ship since the last call.
    pub fn take_exchange(&self) -> Option<Exchange> {
        self.wrecks.lock().ok().and_then(|mut wrecks| wrecks.take(now_ms()))
    }

    pub fn take_got_away(&self) -> bool {
        self.got_away.swap(false, Ordering::AcqRel)
    }

    /// Marks the ship as under a post-gate-jump cloak until the 60 s timer (plus margin) elapses
    /// or [`Self::clear_cloak`] is called.
    pub fn note_cloaked(&self) {
        if let Ok(mut guard) = self.cloaked_until.lock() {
            *guard = Some(Instant::now() + GATE_CLOAK_DURATION);
        }
    }

    /// Clears the post-gate-jump cloak flag once the ship has moved, cast, docked, or uncloaked.
    pub fn clear_cloak(&self) {
        if let Ok(mut guard) = self.cloaked_until.lock() {
            *guard = None;
        }
    }

    /// Whether the ship is currently known to be under a post-gate-jump cloak.
    pub fn is_cloaked(&self) -> bool {
        if let Ok(mut guard) = self.cloaked_until.lock()
            && let Some(until) = *guard
        {
            if Instant::now() < until {
                return true;
            }
            *guard = None;
        }
        false
    }

    /// Receives game frames with the time of observation on the event connection.
    pub async fn subscribe(self: &Arc<Self>, client: gmind_client::Client, sink: Option<LogSink>)
        -> anyhow::Result<(Vec<String>, tokio::task::JoinHandle<()>)> {
        let (names, mut messages) = client.map_events(None, |frame| (crate::telemetry::now_us(), frame)).await?;
        let signals = Arc::clone(self);
        let task = tokio::spawn(async move {
            while let Some((at, message)) = messages.recv().await {
                signals.ingest_at(at, &message, sink.as_ref());
            }
        });
        Ok((names, task))
    }

    /// Feeds the signals from the messages of a subscribed connection until it closes.
    pub fn listen(
        self: &Arc<Self>,
        mut messages: tokio::sync::mpsc::Receiver<Value>,
        sink: Option<LogSink>,
    ) -> tokio::task::JoinHandle<()> {
        let signals = Arc::clone(self);
        tokio::spawn(async move {
            while let Some(message) = messages.recv().await {
                signals.ingest(&message, sink.as_ref());
            }
        })
    }

    /// Consumes transient combat-event triggers (`incoming_combat_hit || attacked_by || hull_low`).
    pub fn take_under_fire(&self) -> bool {
        let hit = self.incoming_combat_hit.swap(false, Ordering::AcqRel);
        let atk = self.attacked_by.swap(false, Ordering::AcqRel);
        let low = self.hull_low.swap(false, Ordering::AcqRel);
        hit || atk || low
    }

    /// Drops the attacks and locks by ships that the last look has found to be no danger, as if the game had not told of
    /// them.
    pub fn forget_harmless_attackers(&self) {
        let harmless = self.feed.harmless();
        for (name, told) in [("attacked_by", &self.attacked_by), ("locked_by", &self.locked_by)] {
            let any = self.feed.forget(name, |event| is_by_one_of(&harmless, &event["payload"]));
            if any && self.feed.recent(name, fight_so_far(self.feed.since_landing())).is_empty() {
                told.store(false, Ordering::Release);
            }
        }
    }

    pub fn tells_of_hull_low(&self) -> bool {
        self.hull_low.load(Ordering::Acquire)
    }

    /// Selectively clears Pipe 1 `attacked_by`, `locked_by`, and `incoming_combat_hit` flags that
    /// belong exclusively to harmless raiders already stood by the current snapshot, without ever
    /// clearing `hull_low` or any non-harmless / player event that raced in between `list_ships`
    /// and the snapshot check.
    ///
    /// Returns `Some(reason)` if `hull_low`, a non-harmless player attack/lock, or a non-raider
    /// hit is already present in Pipe 1.
    pub fn check_and_forget_stood_raiders(
        &self,
        raiders: &HashSet<&str>,
        stood_npc_ids: &HashSet<&str>,
        players_in_view: bool,
    ) -> Option<&'static str> {
        if self.tells_of_hull_low() {
            return Some("Pipe 1 hull warning (hull_low / hull_critical)");
        }
        self.forget_harmless_attackers();
        let within = fight_so_far(self.feed.since_landing());
        for (name, told) in [("attacked_by", &self.attacked_by), ("locked_by", &self.locked_by)] {
            if !told.load(Ordering::Acquire) {
                continue;
            }
            let recent = self.feed.recent(name, within);
            let mut has_anonymous = false;
            let has_non_stood = recent.iter().any(|event| {
                let id = &event["payload"]["ball_id"];
                if let Some(s) = id.as_str().filter(|s| !s.is_empty()) {
                    !stood_npc_ids.contains(s)
                } else if let Some(n) = id.as_u64() {
                    !stood_npc_ids.contains(n.to_string().as_str())
                } else {
                    has_anonymous = true;
                    false
                }
            });
            if has_non_stood {
                return Some(if name == "attacked_by" {
                    "Pipe 1 combat event (under active fire)"
                } else {
                    "Pipe 1 event (locked by another ship)"
                });
            }
            if !has_anonymous || !players_in_view {
                told.store(false, Ordering::Release);
            }
        }
        if self.incoming_combat_hit.load(Ordering::Acquire) {
            let recent = self.feed.recent("game_message", within);
            let is_raider_hit = |text: &str| {
                let by = text.split_once(" from ").and_then(|(_, by)| by.split_once(" - "));
                by.is_some_and(|(who, how)| raiders.contains(who) && !how.contains(" - "))
            };
            let is_player_weapon_hit = |text: &str| {
                text.split_once(" from ")
                    .and_then(|(_, by)| by.split_once(" - "))
                    .is_some_and(|(_, how)| how.contains(" - "))
            };
            let hits: Vec<&str> = recent
                .iter()
                .map(|event| &event["payload"])
                .filter(|payload| is_incoming_combat_hit(payload))
                .filter_map(|payload| payload["text"].as_str())
                .collect();
            if hits.iter().any(|text| {
                is_player_weapon_hit(text) || (players_in_view && !is_raider_hit(text))
            }) {
                return Some("Pipe 1 combat event (under active fire)");
            }
            if hits.iter().all(|text| is_raider_hit(text) || !players_in_view) {
                self.incoming_combat_hit.store(false, Ordering::Release);
            }
        }
        None
    }

    /// Clears Pipe 1 `attacked_by`, `locked_by`, and `incoming_combat_hit` events that came
    /// exclusively from a live tribe member during a harmless friendly-fire graze, while failing
    /// closed (returning `false`) on `hull_low`, unattributed hits, or any non-tribe attacker/hit.
    pub fn forget_tribe_graze(
        &self,
        tribe_ids: &HashSet<&str>,
        tribe_names: &HashSet<&str>,
        has_confirmed_tribe_aggressor: bool,
    ) -> bool {
        if self.tells_of_hull_low() || tribe_ids.is_empty() || !has_confirmed_tribe_aggressor {
            return false;
        }
        let within = fight_so_far(self.feed.since_landing());
        for (name, told) in [("attacked_by", &self.attacked_by), ("locked_by", &self.locked_by)] {
            if !told.load(Ordering::Acquire) {
                continue;
            }
            let recent = self.feed.recent(name, within);
            let has_other_or_anon = recent.iter().any(|event| {
                let id = &event["payload"]["ball_id"];
                if let Some(s) = id.as_str().filter(|s| !s.is_empty()) {
                    !tribe_ids.contains(s)
                } else if let Some(n) = id.as_u64() {
                    !tribe_ids.contains(n.to_string().as_str())
                } else {
                    true
                }
            });
            if has_other_or_anon {
                return false;
            }
        }
        let is_tribe_hit = |text: &str| {
            crate::friends::combat_hit_attacker(text).is_some_and(|who| {
                tribe_names
                    .iter()
                    .any(|name| !name.is_empty() && name.eq_ignore_ascii_case(&who))
            })
        };
        if self.incoming_combat_hit.load(Ordering::Acquire) {
            let recent = self.feed.recent("game_message", within);
            let hits: Vec<&str> = recent
                .iter()
                .map(|event| &event["payload"])
                .filter(|payload| is_incoming_combat_hit(payload))
                .filter_map(|payload| payload["text"].as_str())
                .collect();
            if hits.is_empty() || hits.iter().any(|text| !is_tribe_hit(text)) {
                return false;
            }
        }
        // Only clear flags once every pending Pipe 1 signal passed tribe-only verification.
        for (name, told) in [("attacked_by", &self.attacked_by), ("locked_by", &self.locked_by)] {
            if told.load(Ordering::Acquire) {
                self.feed.forget(name, |_| true);
                told.store(false, Ordering::Release);
            }
        }
        if self.incoming_combat_hit.load(Ordering::Acquire) {
            self.feed.forget("game_message", |event| {
                event["payload"]["text"]
                    .as_str()
                    .is_some_and(is_tribe_hit)
            });
            self.incoming_combat_hit.store(false, Ordering::Release);
        }
        true
    }

    pub fn tells_of_hit(&self) -> bool {
        let told = [&self.incoming_combat_hit, &self.attacked_by, &self.hull_low];
        told.into_iter().any(|told| told.load(Ordering::Acquire))
    }

    pub fn tells_of_lock(&self) -> bool {
        self.locked_by.load(Ordering::Acquire)
    }

    /// Consumes the transient `locked_by` flag.
    pub fn take_locked(&self) -> bool {
        self.locked_by.swap(false, Ordering::AcqRel)
    }

    /// Drains queued incoming `game_message` combat hit payloads recorded by Pipe 1.
    pub fn drain_combat_messages(&self) -> Vec<(u64, Value)> {
        if let Ok(mut q) = self.combat_messages.lock() {
            q.drain(..).collect()
        } else {
            Vec::new()
        }
    }
}

/// The record of a cast that has come down, whoever made it, from the system and place of the ship before
/// and `now`, and the system the game named. A ship cast to another system stays where it was until the jump
/// that ends the cast.
pub fn passive_cast(
    from: (Option<u64>, Option<Vec3>),
    landed_in: u64,
    now: (u64, Option<Vec3>),
) -> Value {
    let to = if landed_in == 0 { now.0 } else { landed_in };
    let within_system = from.0.is_none_or(|system| system == to);
    let places = from.1.zip(now.1).filter(|_| within_system);
    let distance_m = places.map(|(from, to)| norm(sub(to, from)));
    json!({
        "source": "passive",
        "origin_system_id": from.0,
        "dest_system_id": to,
        "distance_m": distance_m,
        "distance_ls": distance_m.map(|m| m / LIGHT_SECOND_M),
        "distance_ly": distance_m.map(|m| m / LIGHT_YEAR_M),
    })
}

/// Whether a `cast_arrived` event says that the ship came down where it was cast. One that broke or was
/// caught may have left it beside those it was casting away from.
pub fn cast_got_away(payload: &Value) -> bool {
    matches!(payload["outcome"].as_str(), Some("arrived" | "off_target"))
}

/// Detects incoming combat hits in `game_message` events (including manual Cutting Laser hits
/// that deal hull damage without setting `attacking_me` or `targeting_me` on `list_ships`).
pub fn is_incoming_combat_hit(payload: &Value) -> bool {
    if payload["kind"].as_str() != Some("combat") {
        return false;
    }
    let Some(text) = payload["text"].as_str() else {
        return false;
    };
    let lower = text.to_ascii_lowercase();
    lower.contains(" from ") && !lower.contains("misses") && !lower.contains("missed")
}

/// Classifies Pipe 1 game events that mark session resets, Ascension, Crown weaving, or
/// Memory card purchases so passive skills-progression analysis can cleanly exclude those
/// intervals from normal activity gains.
pub fn classify_skills_pipe_event(event_name: &str, payload: &Value) -> Option<Value> {
    match event_name {
        "death_screen" | "respawn_map" => Some(json!({
            "event_type": event_name,
            "source": "pipe1",
        })),
        "notification" | "game_message" => {
            let mut parts: Vec<&str> = Vec::new();
            for key in ["text", "message", "body", "title", "header", "name", "type"] {
                if let Some(s) = payload[key].as_str()
                    && !s.trim().is_empty()
                {
                    parts.push(s.trim());
                }
            }
            if parts.is_empty() {
                return None;
            }
            let joined = parts.join(" | ");
            let lower = joined.to_ascii_lowercase();
            let event_type = if lower.contains("ascend") || lower.contains("ascension") {
                "ascend"
            } else if lower.contains("crown woven")
                || lower.contains("weave crown")
                || lower.contains("created a crown")
                || lower.contains("crown created")
                || lower.contains("crown fitted")
                || lower.contains("fitted a crown")
            {
                "crown_woven"
            } else if lower.contains("memory card")
                || lower.contains("bought memory")
                || lower.contains("purchased memory")
            {
                "memory_card_bought"
            } else if lower.contains("implant") {
                if lower.contains("removed")
                    || lower.contains("unplugged")
                    || lower.contains("destroyed")
                    || lower.contains("uninstalled")
                {
                    "implant_removed"
                } else if lower.contains("fitted")
                    || lower.contains("installed")
                    || lower.contains("plugged")
                {
                    "implant_fitted"
                } else {
                    "implant_changed"
                }
            } else {
                return None;
            };
            Some(json!({
                "event_type": event_type,
                "source": "pipe1",
                "pipe_event": event_name,
                "text": joined,
            }))
        }
        _ => None,
    }
}

/// Parses a Pipe 1 `game_message` with `kind == "combat"` into a structured `decision/combat_event`
/// payload capturing damage dealt/taken, hit/miss, kill flag, and target label.
pub fn parse_combat_game_message(payload: &Value) -> Option<Value> {
    if payload["kind"].as_str() != Some("combat") {
        return None;
    }
    let text = payload["text"].as_str()?.trim();
    if text.is_empty() {
        return None;
    }
    let lower = text.to_ascii_lowercase();
    let direction = if lower.contains(" from ") || lower.contains("misses you") {
        "taken"
    } else {
        "dealt"
    };
    let miss = lower.contains("misses") || lower.contains("missed");
    let kill = lower.contains("destroyed") || lower.contains("killed") || lower.contains("wrecked");
    let damage = text
        .split_whitespace()
        .find_map(|tok| tok.trim_matches(|c: char| !c.is_ascii_digit() && c != '.').parse::<f64>().ok())
        .filter(|_| !miss)
        .unwrap_or(0.0);
    let hit = !miss
        && (damage > 0.0
            || kill
            || lower.contains("hit")
            || lower.contains("smash")
            || lower.contains("penetr")
            || lower.contains("graze")
            || lower.contains("glanc"));
    let target_type = if let Some(idx) = lower.find(" from ") {
        let rest = &text[idx + 6..];
        rest.split(" - ")
            .next()
            .and_then(|s| s.split(" (").next())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
    } else if let Some(idx) = lower.find(" to ") {
        let rest = &text[idx + 4..];
        rest.split(" - ")
            .next()
            .and_then(|s| s.split(" (").next())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
    } else {
        None
    };
    Some(json!({
        "source": "pipe1",
        "direction": direction,
        "damage": damage,
        "hit": hit,
        "kill": kill,
        "target_type": target_type,
        "text": text,
    }))
}

/// Summarizes a `list_signatures` reply into structured scan metrics (`signatures_count`,
/// `signatures_resolved`, `max_scan_strength`, and per-signature strengths) for `decision/scan_event`.
pub fn summarize_scan_signatures(sig_reply: &Value) -> Value {
    let entries = sig_reply["signatures"]
        .as_array()
        .or_else(|| sig_reply["items"].as_array());
    let mut count = 0usize;
    let mut resolved = 0usize;
    let mut max_strength = 0.0_f64;
    let mut details = Vec::new();
    for sig in entries.into_iter().flatten() {
        count += 1;
        let mut sig_max = sig["scan_strength"]
            .as_f64()
            .or_else(|| sig["signal_strength"].as_f64())
            .or_else(|| sig["strength"].as_f64())
            .unwrap_or(0.0);
        if let Some(bars) = sig["bars"].as_object().or_else(|| sig["signals"].as_object()) {
            for val in bars.values() {
                if let Some(v) = val.as_f64() {
                    sig_max = sig_max.max(v);
                }
            }
        } else if let Some(bars) = sig["bars"].as_array() {
            for b in bars {
                if let Some(v) = b["value"]
                    .as_f64()
                    .or_else(|| b["strength"].as_f64())
                    .or_else(|| b.as_f64())
                {
                    sig_max = sig_max.max(v);
                }
            }
        }
        let is_resolved = sig["resolved"] == true || sig_max >= 0.999;
        if is_resolved {
            resolved += 1;
        }
        max_strength = max_strength.max(sig_max);
        details.push(json!({
            "id": sig["scan_id"].as_u64().or_else(|| sig["id"].as_u64()),
            "title": sig["title"].as_str().or_else(|| sig["name"].as_str()),
            "scan_strength": sig_max,
            "resolved": is_resolved,
            "blur_radius_m": sig["blur_radius"].as_f64().or_else(|| sig["blur_radius_m"].as_f64()),
            "distance_m": sig["distance"].as_f64(),
        }));
    }
    json!({
        "source": "post_scan_poll",
        "signatures_count": count,
        "signatures_resolved": resolved,
        "max_scan_strength": max_strength,
        "signatures": details,
    })
}

/// Extracts `(system_name, security, status)` from a `get_map_info` reply.
pub fn extract_system_security(map_info: &Value) -> (Option<String>, Option<Value>, Option<String>) {
    let name = map_info["title"]
        .as_str()
        .or_else(|| map_info["name"].as_str())
        .or_else(|| map_info["solar_system_name"].as_str())
        .map(str::to_owned);
    let mut security = map_info
        .get("security")
        .or_else(|| map_info.get("security_status"))
        .filter(|v| !v.is_null())
        .cloned();
    let mut status = map_info["status"].as_str().map(str::to_owned);
    if let Some(chips) = map_info["chips"].as_array() {
        for chip in chips {
            let label = chip["label"]
                .as_str()
                .or_else(|| chip["name"].as_str())
                .or_else(|| chip["key"].as_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let val = chip.get("value").or_else(|| chip.get("text"));
            if label.contains("sec") && security.is_none() {
                security = val.filter(|v| !v.is_null()).cloned();
            } else if label.contains("status") && status.is_none() {
                status = val.and_then(Value::as_str).map(str::to_owned);
            } else if status.is_none()
                && let Some(s) = chip.as_str()
                && !s.trim().is_empty()
            {
                status = Some(s.trim().to_owned());
            }
        }
    } else if let Some(chips) = map_info["chips"].as_object() {
        if security.is_none() {
            security = chips
                .get("security")
                .or_else(|| chips.get("security_status"))
                .filter(|v| !v.is_null())
                .cloned();
        }
        if status.is_none() {
            status = chips
                .get("status")
                .and_then(Value::as_str)
                .map(str::to_owned);
        }
    }
    (name, security, status)
}

fn emit_deferred_loss_events(events: Vec<(u64, String, Value, Option<f64>)>, sink: Option<&LogSink>) {
    let Some(s) = sink else { return };
    for (observed_us, event_name, payload, game_time) in events {
        s.event_at(observed_us, &event_name, payload.clone(), game_time);
        if let Some(skills_ev) = classify_skills_pipe_event(&event_name, &payload) {
            s.write("decision", "skills_event", skills_ev);
        }
    }
}

/// Parses a `get_respawn_state.death.died_at` UTC timestamp in `DD-MM-YYYY HH:MM:SS` or
/// `YYYY-MM-DD[T ]HH:MM:SS[Z]` format into Unix seconds.
pub fn parse_death_timestamp_utc_s(raw: &str) -> Option<i64> {
    let s = raw.trim().strip_suffix('Z').unwrap_or(raw.trim());
    let (date_part, time_part) = s.split_once(' ').or_else(|| s.split_once('T'))?;
    let mut d = date_part.split('-');
    let p0 = d.next()?;
    let p1 = d.next()?;
    let p2 = d.next()?;
    if d.next().is_some() {
        return None;
    }
    let (year, month, day): (i64, u32, u32) = if p0.len() == 4 {
        (p0.parse().ok()?, p1.parse().ok()?, p2.parse().ok()?)
    } else if p2.len() == 4 {
        (p2.parse().ok()?, p1.parse().ok()?, p0.parse().ok()?)
    } else {
        return None;
    };
    if !(2020..=2100).contains(&year) || !(1..=12).contains(&month) || day == 0 {
        return None;
    }
    let leap = (year % 4 == 0 && year % 100 != 0) || year % 400 == 0;
    let max_day = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if leap => 29,
        2 => 28,
        _ => return None,
    };
    if day > max_day {
        return None;
    }
    let mut t = time_part.split(':');
    let hour: u32 = t.next()?.parse().ok()?;
    let min: u32 = t.next()?.parse().ok()?;
    let sec_part = t.next()?.split('.').next()?;
    let sec: u32 = sec_part.parse().ok()?;
    if t.next().is_some() || hour > 23 || min > 59 || sec > 59 {
        return None;
    }
    // Civil date to days since 1970-01-01 (Howard Hinnant algorithm).
    let y = year - i64::from(month <= 2);
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let m = i64::from(month);
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + i64::from(day) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    Some(days * 86_400 + i64::from(hour) * 3_600 + i64::from(min) * 60 + i64::from(sec))
}

#[cfg(test)]
mod ascend_tests {
    use super::*;

    fn sink_in(tag: &str) -> (tempfile::TempDir, LogSink) {
        let dir = tempfile::Builder::new()
            .prefix(&format!("gmind-ascend-{tag}-"))
            .tempdir()
            .unwrap();
        let path = dir.path().join("watch.ndjson");
        let sink = LogSink::spawn(&path, "test").unwrap();
        (dir, sink)
    }

    fn read_records(dir: &Path) -> Vec<Value> {
        let raw = std::fs::read_to_string(dir.join("watch.ndjson")).unwrap_or_default();
        raw.lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }

    #[test]
    fn parse_death_timestamp_handles_game_and_iso_formats() {
        assert_eq!(parse_death_timestamp_utc_s("24-12-2026 19:57:10"), Some(1_798_142_230));
        assert_eq!(parse_death_timestamp_utc_s("2026-12-24 19:57:10"), Some(1_798_142_230));
        assert_eq!(parse_death_timestamp_utc_s("2026-12-24T19:57:10Z"), Some(1_798_142_230));
        assert!(parse_death_timestamp_utc_s("29-02-2028 00:00:00").is_some());
        assert_eq!(parse_death_timestamp_utc_s("29-02-2026 00:00:00"), None);
        assert_eq!(parse_death_timestamp_utc_s("not-a-date"), None);
    }

    #[test]
    fn ascend_with_stale_death_emits_pilot_ascended_instead_of_ship_lost_and_death_screen() {
        let (dir, sink) = sink_in("stale");
        let signals = EventSignals::new();
        signals.set_ascend_offered(true);

        signals.ingest(
            &json!({"event": "ship_lost", "payload": {"ship_item_id": 42_000_001}}),
            Some(&sink),
        );
        signals.ingest(
            &json!({"event": "death_screen", "payload": {"cause": "NPC Guard", "title": "Shell Expired"}}),
            Some(&sink),
        );
        assert!(signals.has_pending_loss());
        // Still dying (even if a previous death's died_at is still present on the response)
        // must wait for phase == "death_screen" instead of confirming Ascend early.
        assert!(!signals.resolve_pending_loss(
            Some(&json!({
                "phase": "dying",
                "death": {"cause": "NPC Guard", "died_at": "24-12-2026 19:57:10"}
            })),
            1_798_603_850,
            Some(30_000_001),
            Some(&sink),
        ));
        assert!(signals.has_pending_loss());
        // Death screen shows 5-day-old previous death -> confirmed Ascend.
        assert!(signals.resolve_pending_loss(
            Some(&json!({
                "phase": "death_screen",
                "death": {"cause": "NPC Guard", "died_at": "24-12-2026 19:57:10"}
            })),
            1_798_603_850,
            Some(30_000_001),
            Some(&sink),
        ));
        assert!(!signals.has_pending_loss());
        // Trailing Pipe 1 death_screen arriving right after pilot_ascended is suppressed.
        signals.ingest(
            &json!({"event": "death_screen", "payload": {"cause": "NPC Guard", "title": "Shell Expired"}}),
            Some(&sink),
        );
        sink.flush();
        drop(sink);

        let recs = read_records(dir.path());
        assert!(recs.iter().all(|r| r["name"] != "ship_lost"), "must not emit ship_lost on Ascend: {recs:?}");
        assert!(recs.iter().all(|r| r["name"] != "death_screen"), "must not emit death_screen on Ascend: {recs:?}");
        assert!(
            recs.iter().all(|r| !(r["name"] == "skills_event" && r["payload"]["event_type"] == "death_screen")),
            "must not leak death_screen skills_event on Ascend: {recs:?}"
        );
        let ascended = recs.iter().find(|r| r["name"] == "pilot_ascended").expect("pilot_ascended missing");
        assert_eq!(ascended["payload"]["ship_item_id"], json!(42_000_001));
        assert_eq!(ascended["payload"]["stale_died_at"], json!("24-12-2026 19:57:10"));
        assert!(recs.iter().any(|r| r["name"] == "skills_event" && r["payload"]["event_type"] == "ascend"));
    }

    #[test]
    fn real_ship_loss_without_ascend_or_with_fresh_death_or_combat_or_uncertainty_is_reported() {
        // 1. ascend_offered=false -> logged immediately.
        let (dir1, sink1) = sink_in("no_offer");
        let s1 = EventSignals::new();
        s1.ingest(&json!({"event": "ship_lost", "payload": {"ship_item_id": 1}}), Some(&sink1));
        assert!(!s1.has_pending_loss());
        sink1.flush();
        drop(sink1);
        assert!(read_records(dir1.path()).iter().any(|r| r["name"] == "ship_lost"));

        // 2. ascend_offered=true + fresh died_at (30 s old) -> flushes real ship_lost + death_screen.
        let (dir2, sink2) = sink_in("fresh");
        let s2 = EventSignals::new();
        s2.set_ascend_offered(true);
        s2.ingest(&json!({"event": "ship_lost", "payload": {"ship_item_id": 2}}), Some(&sink2));
        s2.ingest(&json!({"event": "death_screen", "payload": {"cause": "Raider"}}), Some(&sink2));
        assert!(!s2.resolve_pending_loss(
            Some(&json!({"phase": "death_screen", "death": {"died_at": "24-12-2026 19:57:10"}})),
            1_798_142_260,
            Some(30_000_002),
            Some(&sink2),
        ));
        assert!(!s2.has_pending_loss());
        sink2.flush();
        drop(sink2);
        let recs2 = read_records(dir2.path());
        assert!(recs2.iter().any(|r| r["name"] == "ship_lost"));
        assert!(recs2.iter().any(|r| r["name"] == "death_screen"));
        assert!(recs2.iter().all(|r| r["name"] != "pilot_ascended"));

        // 3. ascend_offered=true + active hull_low -> logged immediately without deferring.
        let (dir3, sink3) = sink_in("combat");
        let s3 = EventSignals::new();
        s3.set_ascend_offered(true);
        s3.ingest(&json!({"event": "hull_low", "payload": {}}), Some(&sink3));
        s3.ingest(&json!({"event": "ship_lost", "payload": {"ship_item_id": 3}}), Some(&sink3));
        assert!(!s3.has_pending_loss());
        sink3.flush();
        drop(sink3);
        assert!(read_records(dir3.path()).iter().any(|r| r["name"] == "ship_lost"));

        // 4. Uncertain death_screen (missing died_at) -> fails safe and flushes ship_lost.
        let (dir4, sink4) = sink_in("uncertain");
        let s4 = EventSignals::new();
        s4.set_ascend_offered(true);
        s4.ingest(&json!({"event": "ship_lost", "payload": {"ship_item_id": 4}}), Some(&sink4));
        assert!(!s4.resolve_pending_loss(
            Some(&json!({"phase": "death_screen", "death": {}})),
            1_798_603_850,
            Some(30_000_004),
            Some(&sink4),
        ));
        sink4.flush();
        drop(sink4);
        let recs4 = read_records(dir4.path());
        assert!(recs4.iter().any(|r| r["name"] == "ship_lost"));
        assert!(recs4.iter().all(|r| r["name"] != "pilot_ascended"));

        // 5. Disconnect / shutdown flush -> emits pending ship_lost.
        let (dir5, sink5) = sink_in("flush");
        let s5 = EventSignals::new();
        s5.set_ascend_offered(true);
        s5.ingest(&json!({"event": "ship_lost", "payload": {"ship_item_id": 5}}), Some(&sink5));
        s5.flush_pending_loss(Some(&sink5));
        assert!(!s5.has_pending_loss());
        sink5.flush();
        drop(sink5);
        assert!(read_records(dir5.path()).iter().any(|r| r["name"] == "ship_lost"));

        // 6. attacked_by arriving while ship_lost is pending flushes ship_lost immediately, and
        //    attacked_by before ship_lost prevents deferring at all.
        let (dir6, sink6) = sink_in("attacked_mid_pending");
        let s6 = EventSignals::new();
        s6.set_ascend_offered(true);
        s6.ingest(&json!({"event": "ship_lost", "payload": {"ship_item_id": 6}}), Some(&sink6));
        assert!(s6.has_pending_loss());
        s6.ingest(&json!({"event": "attacked_by", "payload": {"ball_id": "99"}}), Some(&sink6));
        assert!(!s6.has_pending_loss(), "combat arriving mid-pending must flush immediately");
        sink6.flush();
        drop(sink6);
        assert!(read_records(dir6.path()).iter().any(|r| r["name"] == "ship_lost"));

        // 7. Passive Look::Skills handler populates ascend_offered on EventSignals.
        let (_dir7, sink7) = sink_in("passive_skills");
        let s7 = EventSignals::new();
        let mut tracker = CharacterSheetTracker::default();
        crate::telemetry::observe_skills_sheet(
            &mut tracker,
            &s7,
            &json!({"ascend_offered": true, "character_id": 7}),
            &sink7,
        );
        s7.ingest(&json!({"event": "ship_lost", "payload": {"ship_item_id": 7}}), Some(&sink7));
        assert!(s7.has_pending_loss(), "passive Look::Skills must wire ascend_offered");
    }
}


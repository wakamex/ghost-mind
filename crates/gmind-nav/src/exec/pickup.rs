//! Takes loose pieces aboard, such as the ore that a cut breaks off.
//!
//! The game reels in one piece at a time, which mostly takes 2 to 5 s whatever its size. A `take` in between ends the
//! reel before it, and that piece stays outside. No event tells that a piece has come aboard: it is gone from
//! space then, but also when it has joined another one or somebody else has taken it. So only the hold tells.

use crate::exec::ExecContext;
use crate::exec::dock::{is_full_hold_error, room_needed_m3, see_emptied};
use crate::exec::flight::{break_cloak, ensure_uncloaked, is_cloak_refusal};
use crate::exec::nav::{NoWay, check_here};
use crate::exec::pace::{Patience, up_to};
use crate::resolve::{ball_id_json_value, cargo_qty, count_cargo_qty};
use anyhow::Result;
use ghost_world::shapes::{Vec3, norm, parse_id_string, sub};
use gmind_client::{GhostClient, MAX_BATCH_CALLS};
use gmind_spec::track::place_in_view;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;
use tokio::time::Instant;

/// `take` reaches 2.5 km.
pub const REACH_M: f64 = 2_400.0;
/// Time between looks at a piece on its way, and how many there are at most, which is some 30 s.
const REEL_LOOK: Duration = Duration::from_millis(500);
const REEL_LOOKS: usize = 50;
/// How long to keep checking `list_cargo` after `get_direction` reports the piece gone from space:
/// the server removes the loose ball from space ~25-750 ms before the inventory update arrives.
const CARGO_SETTLE_LOOK: Duration = Duration::from_millis(250);
const CARGO_SETTLE_LOOKS: usize = 6;

/// Distance at the `take` order and elapsed seconds until the piece left space.
#[derive(Debug, Clone, PartialEq)]
pub struct PieceTiming {
    pub ball_id: String,
    pub distance_m: f64,
    pub gone_s: f64,
}

/// A piece that has already left space while we wait briefly for `list_cargo` to reflect its units.
#[derive(Debug, Clone)]
pub struct AwaitingPiece {
    pub ball_id: String,
    pub type_name: String,
    pub gone_at: Instant,
}

/// Checks `list_cargo` once for pieces in `awaiting`, credits arrived pieces, and marks entries
/// missed once `settle_after` elapses with no hold gain. Returns the number of pieces credited.
pub async fn settle_awaiting_cargo(
    client: &mut impl GhostClient,
    awaiting: &mut Vec<AwaitingPiece>,
    last_cargo: &mut BTreeMap<String, f64>,
    missed: &mut BTreeMap<String, String>,
    settle_after: Duration,
) -> usize {
    if awaiting.is_empty() {
        return 0;
    }
    let mut arrived = 0usize;
    if let Ok(cargo) = client.call("list_cargo", json!({})).await {
        let types: BTreeSet<String> = awaiting.iter().map(|p| p.type_name.clone()).collect();
        for type_name in types {
            let now_qty = cargo_qty(&cargo, &type_name);
            let prev = last_cargo.get(&type_name).copied().unwrap_or(now_qty);
            let delta = (now_qty - prev).max(0.0);
            last_cargo.insert(type_name.clone(), now_qty);
            if delta > 0.0 {
                let before_len = awaiting.len();
                awaiting.retain(|p| p.type_name != type_name);
                arrived += before_len - awaiting.len();
            }
        }
    }
    let mut expired = Vec::new();
    let mut keep = Vec::new();
    for piece in awaiting.drain(..) {
        if piece.gone_at.elapsed() >= settle_after {
            expired.push(piece.ball_id);
        } else {
            keep.push(piece);
        }
    }
    *awaiting = keep;
    for id in expired {
        missed.insert(id, "it was gone, and the hold had gained nothing".to_owned());
    }
    arrived
}

/// What came aboard of one piece, and why not all of it did.
#[derive(Debug, PartialEq)]
pub struct Reeled {
    pub units: f64,
    pub left: Option<String>,
}

/// Whether `kind` harvests non-ore salvage debris rather than asteroid ore/regoliths.
pub fn is_debris_harvest_kind(kind: &str) -> bool {
    kind.to_ascii_lowercase().contains("debris")
}

/// Whether a cargo container from `list_cargo` can accept the yield of harvesting `kind`.
///
/// General (`dedicated != true`) holds accept everything. Dedicated `Ore Hold`s accept
/// asteroid ore (and fill first with it), while non-ore salvage debris requires a general hold
/// and other dedicated holds (such as Crude Matter Hold or Fuel Bay) cannot take asteroid ore.
pub fn hold_accepts_harvest(hold: &Value, kind: &str) -> bool {
    if hold["dedicated"] != true {
        return true;
    }
    if is_debris_harvest_kind(kind) {
        return false;
    }
    hold["name"]
        .as_str()
        .is_some_and(|n| n.to_ascii_lowercase().contains("ore hold"))
}

/// Returns true when `cargo` reports bounded free space across holds accepting `item_type` and
/// the largest accepting hold cannot fit the space required by `full_msg`.
pub fn accepting_hold_is_short(cargo: &Value, item_type: &str, full_msg: &str) -> bool {
    let Some(holds) = cargo["containers"].as_array() else {
        return false;
    };
    let mut best_free: Option<f64> = None;
    for hold in holds {
        if !crate::exec::can::container_accepts_item(hold, item_type) {
            continue;
        }
        match hold["free"].as_f64() {
            Some(f) if f.is_finite() => {
                best_free = Some(best_free.map_or(f.max(0.0), |cur| cur.max(f.max(0.0))));
            }
            _ => return false,
        }
    }
    let Some(free) = best_free else {
        return false;
    };
    match room_needed_m3(full_msg) {
        Some(needed) => free + 1e-6 < needed,
        None => free < 1.0,
    }
}

/// Outcome of checking a `prompt_opened` event against an in-flight `take` reel.
#[derive(Debug, PartialEq)]
pub enum FullHoldPrompt {
    /// Not a full-hold box caused by this reel (no event, non-full prompt, type-mismatched
    /// `NotEnoughCargoSpaceFor1Unit`, or accepting holds still have room).
    Ignored,
    /// The piece already left space and added units to the hold before or as the prompt arrived.
    PieceAboard { units: f64 },
    /// Our accepting holds cannot fit the piece; the prompt has been answered and the reel ended.
    HoldFull { message: String, units: f64 },
}

/// Checks whether a `prompt_opened` event is a full-hold refusal caused by our own in-flight
/// `take` reel (ignoring boxes from other orders, type-mismatched `NotEnoughCargoSpaceFor1Unit`
/// prompts, boxes arriving after our piece already came aboard, or boxes while our accepting holds
/// still have room). Answers the prompt only when it belongs to this reel.
pub async fn check_reel_full_hold_prompt(
    client: &mut impl GhostClient,
    event: Option<&Value>,
    ball_id: &str,
    type_name: &str,
    before_qty: f64,
    already_gone: bool,
) -> FullHoldPrompt {
    let Some(event) = event else {
        return FullHoldPrompt::Ignored;
    };
    if event["event"].as_str() != Some("prompt_opened") {
        return FullHoldPrompt::Ignored;
    }
    let payload = &event["payload"];
    let id = payload["prompt_id"].as_str().unwrap_or("");
    if !is_full_hold_error(id) {
        return FullHoldPrompt::Ignored;
    }
    let text = payload["text"].as_str().unwrap_or("");
    if id.to_ascii_lowercase().contains("notenoughcargospacefor1unit")
        && !text.is_empty()
        && !text
            .to_ascii_lowercase()
            .contains(&type_name.to_ascii_lowercase())
    {
        return FullHoldPrompt::Ignored;
    }
    let full_msg = format!("{id}: {text}");
    let cargo = client.call("list_cargo", json!({})).await.ok();
    let units = cargo
        .as_ref()
        .map(|c| (cargo_qty(c, type_name) - before_qty).max(0.0))
        .unwrap_or(0.0);
    let is_gone = already_gone
        || matches!(
            client.call("get_direction", json!({"ball_id": ball_id})).await,
            Err(err) if err.to_string().contains("No object")
        );
    if is_gone && units > 0.0 {
        return FullHoldPrompt::PieceAboard { units };
    }
    if !cargo
        .as_ref()
        .is_some_and(|c| accepting_hold_is_short(c, type_name, &full_msg))
    {
        return FullHoldPrompt::Ignored;
    }
    let _ = client
        .call("answer_prompt", json!({"prompt_id": id, "option": "ok"}))
        .await;
    FullHoldPrompt::HoldFull {
        message: full_msg,
        units,
    }
}

/// Takes one piece in reach aboard, and waits until it is in.
pub async fn reel_in(
    client: &mut impl GhostClient,
    ball_id: &str,
    type_name: &str,
    ctx: &mut ExecContext<'_>,
) -> Result<Reeled> {
    ensure_uncloaked(client, ctx, "taking loose item").await?;
    let before = count_cargo_qty(client, type_name).await?;
    // Forgets the boxes that came before.
    client.wait_event(&[], Duration::ZERO).await?;
    let take_started = tokio::time::Instant::now();
    if let Err(err) = client.call("take", json!({"ball_id": ball_id})).await {
        let err_text = format!("{err:#}");
        let within = take_started.elapsed().min(Duration::from_secs(12));
        if is_cloak_refusal(client, Some(&err_text), within).is_some() {
            if break_cloak(client, ctx, "take refused while cloaked").await? {
                let retry_started = tokio::time::Instant::now();
                if let Err(retry_err) = client.call("take", json!({"ball_id": ball_id})).await {
                    let retry_text = format!("{retry_err:#}");
                    let retry_within = retry_started.elapsed().min(Duration::from_secs(12));
                    if is_cloak_refusal(client, Some(&retry_text), retry_within).is_some() {
                        return Err(retry_err);
                    }
                    return Ok(Reeled { units: 0.0, left: Some(retry_text) });
                }
            } else {
                return Err(err);
            }
        } else {
            return Ok(Reeled { units: 0.0, left: Some(err_text) });
        }
    }
    let look = up_to(REEL_LOOK, ctx.options.poll_interval);
    let mut patience = Patience::new(REEL_LOOKS, look);
    let settle_look = up_to(CARGO_SETTLE_LOOK, ctx.options.poll_interval);
    let mut gone_since: Option<Patience> = None;
    loop {
        let step = if gone_since.is_some() { settle_look } else { look };
        let events: &[&str] = if gone_since.is_some() {
            &["prompt_opened"]
        } else {
            &["prompt_opened", "object_removed"]
        };
        let started = tokio::time::Instant::now();
        let news = ctx.watch(client, events, step, "reeling in a piece").await?;
        let waited = if news.is_some() { started.elapsed().min(step) } else { step };
        let removed_here = news.as_ref().is_some_and(|ev| {
            ev["event"].as_str() == Some("object_removed")
                && parse_id_string(&ev["payload"]["ball_id"]).as_deref() == Some(ball_id)
        });
        match check_reel_full_hold_prompt(
            client,
            news.as_ref(),
            ball_id,
            type_name,
            before,
            gone_since.is_some() || removed_here,
        )
        .await
        {
            FullHoldPrompt::HoldFull { message, units } => {
                return Ok(Reeled { units, left: Some(message) });
            }
            FullHoldPrompt::PieceAboard { units } => {
                return Ok(Reeled { units, left: None });
            }
            FullHoldPrompt::Ignored => {}
        }
        // The hold after the piece: one that is gone has come aboard by then, or arrives in
        // `list_cargo` a few hundred milliseconds later.
        let is_gone = if gone_since.is_some() || removed_here {
            true
        } else {
            match client.call("get_direction", json!({"ball_id": ball_id})).await {
                Ok(_) => false,
                Err(err) if err.to_string().contains("No object") => true,
                Err(err) => return Err(err),
            }
        };
        let units = (count_cargo_qty(client, type_name).await? - before).max(0.0);
        let left = if is_gone {
            if units > 0.0 {
                None
            } else {
                let settle = gone_since.get_or_insert_with(|| Patience::new(CARGO_SETTLE_LOOKS, settle_look));
                if settle.lasts(waited) {
                    continue;
                }
                Some("it was gone, and the hold had gained nothing".to_owned())
            }
        } else if patience.lasts(waited) {
            continue;
        } else if units > 0.0 {
            Some("not enough cargo room for the rest of it".to_owned())
        } else {
            Some("it did not come".to_owned())
        };
        return Ok(Reeled { units, left });
    }
}

/// Candidate intervals (s) between `take` orders when adaptive beat pickup is enabled.
pub const BEAT_CANDIDATES_S: &[f64] = &[1.3, 1.5, 1.8];
/// Minimum elapsed time (s) for a candidate beat trial before evaluating its throughput.
const BEAT_TRIAL_MIN_S: f64 = 10.0;
/// Minimum `take` orders sent during a candidate beat trial before evaluating it.
const BEAT_TRIAL_MIN_ORDERS: usize = 4;
/// Elapsed time (s) with orders sent and zero arrivals before abandoning a beat candidate.
const BEAT_ZERO_ARRIVAL_S: f64 = 6.0;
/// Timeout (s) for an in-flight `take` order in beat mode.
const BEAT_IN_FLIGHT_TIMEOUT: Duration = Duration::from_secs(25);
/// Grace period (s) after a piece leaves space for `list_cargo` to reflect the gained units.
const BEAT_CARGO_SETTLE: Duration = Duration::from_secs(2);
/// Poll interval cap (s) while waiting for beat arrivals or the next beat tick.
const BEAT_LOOK: Duration = Duration::from_millis(250);

#[derive(Debug, Clone, Copy, PartialEq)]
enum BeatPhase {
    Probing { index: usize },
    Settled { beat_s: f64 },
    WaitForReel,
}

#[derive(Debug, Clone, Copy)]
struct BeatScore {
    beat_s: f64,
    orders: usize,
    pieces: usize,
    units: f64,
    elapsed_s: f64,
}

/// Outcome of attempting to issue one `take` order on the beat.
#[derive(Debug, PartialEq)]
pub enum BeatTake {
    Sent,
    Missed,
    HoldFull(String),
}

#[derive(Debug, Clone)]
struct InFlightPiece {
    type_name: String,
    ordered_at: Instant,
    beat_s: Option<f64>,
    distance_m: f64,
}

/// Adaptive beat scheduler for `take` orders shared across cutting and between-cuts pickup.
///
/// Cycles through [`BEAT_CANDIDATES_S`], credits each arriving piece back to the beat that ordered
/// it, keeps the interval that brings in the most, and falls back to waiting for each reel when
/// every candidate brings in zero arrivals (for example when a later `take` cancels an earlier one).
#[derive(Debug)]
pub struct BeatPickup {
    phase: BeatPhase,
    scores: Vec<BeatScore>,
    trial_started: Option<Instant>,
    trial_orders: usize,
    trial_pieces: usize,
    trial_units: f64,
    last_order_at: Option<Instant>,
    cursor: usize,
    in_flight: BTreeMap<String, InFlightPiece>,
    awaiting_cargo: BTreeMap<String, (String, Instant, Option<f64>)>,
    last_cargo: BTreeMap<String, f64>,
    pub piece_timings: Vec<PieceTiming>,
}

impl Default for BeatPickup {
    fn default() -> Self {
        Self::new()
    }
}

impl BeatPickup {
    pub fn new() -> Self {
        Self {
            phase: BeatPhase::Probing { index: 0 },
            scores: BEAT_CANDIDATES_S
                .iter()
                .map(|&beat_s| BeatScore { beat_s, orders: 0, pieces: 0, units: 0.0, elapsed_s: 0.0 })
                .collect(),
            trial_started: None,
            trial_orders: 0,
            trial_pieces: 0,
            trial_units: 0.0,
            last_order_at: None,
            cursor: 0,
            in_flight: BTreeMap::new(),
            awaiting_cargo: BTreeMap::new(),
            last_cargo: BTreeMap::new(),
            piece_timings: Vec::new(),
        }
    }

    /// Resets per-cut counters before a new cut starts while keeping the learned beat.
    pub fn reset_cut_counts(&mut self) {
        self.piece_timings.clear();
    }

    /// Checks a `prompt_opened` event against in-flight or cargo-settling beat pieces, answers it
    /// if accepting holds are short, and returns the full-hold message.
    pub async fn handle_full_hold_prompt(
        &self,
        client: &mut impl GhostClient,
        event: Option<&Value>,
    ) -> Option<String> {
        let event = event?;
        if event["event"].as_str() != Some("prompt_opened") {
            return None;
        }
        let payload = &event["payload"];
        let id = payload["prompt_id"].as_str().unwrap_or("");
        if !is_full_hold_error(id) {
            return None;
        }
        let text = payload["text"].as_str().unwrap_or("");
        let full_msg = format!("{id}: {text}");
        let cargo = client.call("list_cargo", json!({})).await.ok()?;
        let any_short = self
            .in_flight
            .values()
            .map(|entry| entry.type_name.as_str())
            .chain(self.awaiting_cargo.values().map(|(t, _, _)| t.as_str()))
            .any(|t| accepting_hold_is_short(&cargo, t, &full_msg));
        if !any_short {
            return None;
        }
        let _ = client
            .call("answer_prompt", json!({"prompt_id": id, "option": "ok"}))
            .await;
        Some(full_msg)
    }

    /// Marks an in-flight piece as gone immediately when an `object_removed` event arrives for it.
    pub fn note_removed(&mut self, ball_id: &str) -> bool {
        let Some(entry) = self.in_flight.remove(ball_id) else {
            return false;
        };
        self.piece_timings.push(PieceTiming {
            ball_id: ball_id.to_owned(),
            distance_m: entry.distance_m,
            gone_s: entry.ordered_at.elapsed().as_secs_f64(),
        });
        self.awaiting_cargo
            .insert(ball_id.to_owned(), (entry.type_name, Instant::now(), entry.beat_s));
        true
    }

    /// The active or settled beat interval in seconds, or `None` after falling back to sequential
    /// one-at-a-time pickup.
    pub fn current_beat_s(&self) -> Option<f64> {
        match self.phase {
            BeatPhase::Probing { index } => Some(BEAT_CANDIDATES_S[index]),
            BeatPhase::Settled { beat_s } => Some(beat_s),
            BeatPhase::WaitForReel => None,
        }
    }

    /// True once all candidate beats brought in zero arrivals and pickup fell back to sequential waiting.
    pub fn is_waiting_for_reel(&self) -> bool {
        matches!(self.phase, BeatPhase::WaitForReel)
    }

    /// True when beat mode still has active scheduling or pieces in flight to watch.
    pub fn has_active_work(&self) -> bool {
        !self.is_waiting_for_reel() || !self.in_flight.is_empty() || !self.awaiting_cargo.is_empty()
    }

    /// True when no orders remain in flight or awaiting cargo confirmation.
    pub fn is_idle(&self) -> bool {
        self.in_flight.is_empty() && self.awaiting_cargo.is_empty()
    }

    /// True when the current beat interval has elapsed since the previous `take` order.
    pub fn order_due(&self) -> bool {
        let Some(beat_s) = self.current_beat_s() else {
            return false;
        };
        match self.last_order_at {
            None => true,
            Some(at) => at.elapsed().as_secs_f64() >= beat_s,
        }
    }

    /// How long to wait before the next beat check.
    pub fn next_tick_wait(&self, poll: Duration) -> Duration {
        let cap = up_to(BEAT_LOOK, poll);
        let Some(beat_s) = self.current_beat_s() else {
            return cap;
        };
        let beat = Duration::from_secs_f64(beat_s);
        let until_order = match self.last_order_at {
            None => Duration::ZERO,
            Some(at) => beat.saturating_sub(at.elapsed()),
        };
        if !self.is_idle() {
            until_order.min(cap)
        } else {
            until_order.min(up_to(Duration::from_millis(500), poll))
        }
    }

    /// Picks the next piece to order from `candidates` (already sorted by kind and distance),
    /// skipping ones currently in flight or awaiting cargo and advancing a round-robin cursor.
    /// Returns `None` when every candidate is already in flight or awaiting cargo.
    pub fn pick_next(&mut self, candidates: &[(String, String)]) -> Option<(String, String)> {
        if candidates.is_empty() {
            return None;
        }
        let len = candidates.len();
        for offset in 0..len {
            let idx = (self.cursor + offset) % len;
            if !self.in_flight.contains_key(&candidates[idx].0)
                && !self.awaiting_cargo.contains_key(&candidates[idx].0)
            {
                self.cursor = (idx + 1) % len;
                return Some(candidates[idx].clone());
            }
        }
        None
    }

    /// Sends one `take` order on the beat and tracks it in `in_flight`.
    pub async fn order_take(
        &mut self,
        client: &mut impl GhostClient,
        piece_id: String,
        type_name: String,
        distance_m: f64,
        missed: &mut BTreeMap<String, String>,
    ) -> BeatTake {
        if !self.last_cargo.contains_key(&type_name)
            && let Ok(qty) = count_cargo_qty(client, &type_name).await
        {
            self.last_cargo.insert(type_name.clone(), qty);
        }
        let _ = client.wait_event(&[], Duration::ZERO).await;
        match client.call("take", json!({"ball_id": &piece_id})).await {
            Ok(_) => {
                let now = Instant::now();
                let beat_s = self.current_beat_s();
                self.last_order_at = Some(now);
                if let BeatPhase::Probing { index } = self.phase {
                    if self.trial_started.is_none() {
                        self.trial_started = Some(now);
                    }
                    self.trial_orders += 1;
                    self.scores[index].orders += 1;
                }
                self.in_flight.insert(
                    piece_id,
                    InFlightPiece { type_name, ordered_at: now, beat_s, distance_m },
                );
                BeatTake::Sent
            }
            Err(err) => {
                let why = format!("{err:#}");
                if is_full_hold_error(&why) {
                    return BeatTake::HoldFull(why);
                }
                missed.insert(piece_id, why);
                BeatTake::Missed
            }
        }
    }

    /// Updates in-flight and awaiting-cargo pieces from the latest `list_nearby` snapshot, credits
    /// newly arrived pieces and units back to the beat that ordered them, and advances the beat
    /// trial when enough evidence has arrived. Returns how many pieces arrived during this tick.
    pub async fn update_arrivals(
        &mut self,
        client: &mut impl GhostClient,
        objects: &[Value],
        missed: &mut BTreeMap<String, String>,
    ) -> usize {
        let present: BTreeSet<String> = objects
            .iter()
            .filter_map(|o| parse_id_string(&o["ball_id"]))
            .collect();
        let now = Instant::now();
        let mut gone = Vec::new();
        let mut timed_out = Vec::new();
        for (id, entry) in &self.in_flight {
            if !present.contains(id) {
                gone.push(id.clone());
            } else if entry.ordered_at.elapsed() >= BEAT_IN_FLIGHT_TIMEOUT {
                timed_out.push(id.clone());
            }
        }
        for id in gone {
            if let Some(entry) = self.in_flight.remove(&id) {
                self.piece_timings.push(PieceTiming {
                    ball_id: id.clone(),
                    distance_m: entry.distance_m,
                    gone_s: entry.ordered_at.elapsed().as_secs_f64(),
                });
                self.awaiting_cargo.insert(id, (entry.type_name, now, entry.beat_s));
            }
        }
        for id in timed_out {
            self.in_flight.remove(&id);
            missed.insert(id, "it did not come".to_owned());
        }

        let mut arrived = 0usize;
        if !self.awaiting_cargo.is_empty()
            && let Ok(cargo) = client.call("list_cargo", json!({})).await
        {
            let types: BTreeSet<String> =
                self.awaiting_cargo.values().map(|(t, _, _)| t.clone()).collect();
            for type_name in types {
                let now_qty = cargo_qty(&cargo, &type_name);
                let prev = self.last_cargo.get(&type_name).copied().unwrap_or(now_qty);
                let delta = (now_qty - prev).max(0.0);
                self.last_cargo.insert(type_name.clone(), now_qty);
                if delta > 0.0 {
                    let matched_ids: Vec<String> = self
                        .awaiting_cargo
                        .iter()
                        .filter(|(_, (t, _, _))| t == &type_name)
                        .map(|(id, _)| id.clone())
                        .collect();
                    let count = matched_ids.len();
                    let share = if count > 0 { delta / count as f64 } else { 0.0 };
                    let active_beat = self.current_beat_s();
                    for id in matched_ids {
                        if let Some((_, _, entry_beat)) = self.awaiting_cargo.remove(&id) {
                            arrived += 1;
                            if let Some(beat_s) = entry_beat
                                && let Some(score) =
                                    self.scores.iter_mut().find(|s| (s.beat_s - beat_s).abs() < 1e-6)
                            {
                                score.pieces += 1;
                                score.units += share;
                            }
                            if active_beat == entry_beat {
                                self.trial_pieces += 1;
                                self.trial_units += share;
                            }
                        }
                    }
                }
            }
        }

        let settled_out: Vec<String> = self
            .awaiting_cargo
            .iter()
            .filter(|(_, (_, gone_at, _))| gone_at.elapsed() >= BEAT_CARGO_SETTLE)
            .map(|(id, _)| id.clone())
            .collect();
        for id in settled_out {
            self.awaiting_cargo.remove(&id);
            missed.insert(id, "it was gone, and the hold had gained nothing".to_owned());
        }

        self.evaluate_trial();
        arrived
    }

    fn evaluate_trial(&mut self) {
        let BeatPhase::Probing { index } = self.phase else {
            return;
        };
        let Some(started) = self.trial_started else {
            return;
        };
        let elapsed_s = started.elapsed().as_secs_f64();
        let zero_arrivals = self.trial_pieces == 0
            && self.trial_units <= 0.0
            && elapsed_s >= BEAT_ZERO_ARRIVAL_S
            && self.trial_orders >= 2;
        let window_done =
            elapsed_s >= BEAT_TRIAL_MIN_S && self.trial_orders >= BEAT_TRIAL_MIN_ORDERS;
        if !zero_arrivals && !window_done {
            return;
        }
        self.scores[index].elapsed_s = elapsed_s;
        if zero_arrivals {
            // Cancelled pieces stay in space; clear in_flight so the next candidate can order them.
            self.in_flight.clear();
        }
        self.trial_started = None;
        self.trial_orders = 0;
        self.trial_pieces = 0;
        self.trial_units = 0.0;
        if index + 1 < BEAT_CANDIDATES_S.len() {
            self.phase = BeatPhase::Probing { index: index + 1 };
        } else {
            let best = self
                .scores
                .iter()
                .filter(|s| s.pieces > 0 || s.units > 0.0)
                .max_by(|a, b| {
                    let span_a = (a.orders as f64 * a.beat_s).max(a.elapsed_s.max(1e-6));
                    let span_b = (b.orders as f64 * b.beat_s).max(b.elapsed_s.max(1e-6));
                    let rate_a = a.pieces as f64 / span_a;
                    let rate_b = b.pieces as f64 / span_b;
                    rate_a
                        .total_cmp(&rate_b)
                        .then_with(|| (a.units / span_a).total_cmp(&(b.units / span_b)))
                });
            self.phase = match best {
                Some(score) => BeatPhase::Settled { beat_s: score.beat_s },
                None => {
                    self.in_flight.clear();
                    BeatPhase::WaitForReel
                }
            };
        }
    }
}

/// What a pickup brought, and the reason when it ended because the hold is full.
#[derive(Debug, Default)]
pub struct Pickup {
    pub pieces: usize,
    pub orders: usize,
    pub hold_full: Option<String>,
    pub piece_timings: Vec<PieceTiming>,
}

/// Takes the pieces around the ship aboard that `is_wanted` picks, until none is left or the hold is full. Leaves
/// out those in `missed`, and adds the ones that do not come, with the reason.
pub async fn pick_up(
    client: &mut impl GhostClient,
    is_wanted: impl Fn(&Value) -> bool,
    missed: &mut BTreeMap<String, String>,
    ctx: &mut ExecContext<'_>,
) -> Result<Pickup> {
    let mut picked = Pickup::default();
    loop {
        // Anew after each piece, because small ones that lie close together join.
        let around = json!({"distance": 4_000.0, "skip_category_ids": [2]});
        let nearby = client.call("list_nearby", around).await?;
        let objects = nearby["objects"].as_array().into_iter().flatten();
        let wanted = objects.filter(|object| is_wanted(object)).filter_map(|object| {
            let id = parse_id_string(&object["ball_id"]).filter(|id| !missed.contains_key(id))?;
            Some(Loose {
                id,
                type_name: object["type_name"].as_str()?.to_owned(),
                distance_m: object["distance"].as_f64().unwrap_or(0.0),
            })
        });
        let Some(piece) = next_piece(client, wanted.collect()).await? else {
            return Ok(picked);
        };
        if let Some(why) = come_into_reach(client, &piece.id, piece.distance_m, ctx).await? {
            missed.insert(piece.id, why);
            continue;
        }
        picked.orders += 1;
        let reeled = reel_in(client, &piece.id, &piece.type_name, ctx).await?;
        picked.pieces += usize::from(reeled.units > 0.0);
        if let Some(why) = reeled.left {
            if is_full_hold_error(&why) {
                picked.hold_full = Some(why);
                return Ok(picked);
            }
            missed.insert(piece.id, why);
        }
    }
}

/// Takes wanted loose pieces one at a time, nearest first, ordering the next piece as soon as the
/// running piece leaves space (noticed via `object_removed` when available, or polling otherwise)
/// without waiting for `list_cargo` to settle before issuing the next `take`.
pub async fn pick_up_nearest(
    client: &mut impl GhostClient,
    is_wanted: impl Fn(&Value) -> bool,
    missed: &mut BTreeMap<String, String>,
    ctx: &mut ExecContext<'_>,
) -> Result<Pickup> {
    let mut picked = Pickup::default();
    let mut awaiting: Vec<AwaitingPiece> = Vec::new();
    let mut last_cargo: BTreeMap<String, f64> = BTreeMap::new();
    let look = up_to(REEL_LOOK, ctx.options.poll_interval);
    let settle_look = up_to(CARGO_SETTLE_LOOK, ctx.options.poll_interval);
    loop {
        picked.pieces += settle_awaiting_cargo(
            client,
            &mut awaiting,
            &mut last_cargo,
            missed,
            BEAT_CARGO_SETTLE,
        )
        .await;
        let around = json!({"distance": 4_000.0, "skip_category_ids": [2]});
        let nearby = client.call("list_nearby", around).await?;
        let mut loose: Vec<Loose> = nearby["objects"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|object| is_wanted(object))
            .filter_map(|object| {
                let id = parse_id_string(&object["ball_id"]).filter(|id| {
                    !missed.contains_key(id) && !awaiting.iter().any(|p| p.ball_id == *id)
                })?;
                Some(Loose {
                    id,
                    type_name: object["type_name"].as_str()?.to_owned(),
                    distance_m: object["distance"].as_f64().unwrap_or(0.0),
                })
            })
            .collect();
        loose.sort_by(|a, b| a.distance_m.total_cmp(&b.distance_m));
        let Some(piece) = loose.into_iter().next() else {
            // Wait briefly for any just-removed pieces to show up in cargo before returning.
            let mut settle_patience = Patience::new(CARGO_SETTLE_LOOKS, settle_look);
            while !awaiting.is_empty() {
                picked.pieces += settle_awaiting_cargo(
                    client,
                    &mut awaiting,
                    &mut last_cargo,
                    missed,
                    BEAT_CARGO_SETTLE,
                )
                .await;
                if awaiting.is_empty() || !settle_patience.lasts(settle_look) {
                    break;
                }
                let _ = ctx
                    .watch(client, &[], settle_look, "settling loose piece cargo")
                    .await?;
            }
            picked.pieces += settle_awaiting_cargo(
                client,
                &mut awaiting,
                &mut last_cargo,
                missed,
                BEAT_CARGO_SETTLE,
            )
            .await;
            return Ok(picked);
        };
        if let Some(why) = come_into_reach(client, &piece.id, piece.distance_m, ctx).await? {
            missed.insert(piece.id, why);
            continue;
        }
        let order_distance_m = if piece.distance_m > REACH_M {
            client
                .call("get_direction", json!({"ball_id": &piece.id}))
                .await
                .ok()
                .and_then(|d| d["distance"].as_f64())
                .unwrap_or(piece.distance_m)
        } else {
            piece.distance_m
        };
        ensure_uncloaked(client, ctx, "taking loose item").await?;
        let mut before = if let Some(&qty) = last_cargo.get(&piece.type_name) {
            qty
        } else {
            let qty = count_cargo_qty(client, &piece.type_name).await?;
            last_cargo.insert(piece.type_name.clone(), qty);
            qty
        };
        // Forget boxes that came before.
        client.wait_event(&[], Duration::ZERO).await?;
        let take_started = Instant::now();
        if let Err(err) = client.call("take", json!({"ball_id": &piece.id})).await {
            let err_text = format!("{err:#}");
            let within = take_started.elapsed().min(Duration::from_secs(12));
            if is_cloak_refusal(client, Some(&err_text), within).is_some() {
                if break_cloak(client, ctx, "take refused while cloaked").await? {
                    let retry_started = Instant::now();
                    if let Err(retry_err) = client.call("take", json!({"ball_id": &piece.id})).await {
                        let retry_text = format!("{retry_err:#}");
                        let retry_within = retry_started.elapsed().min(Duration::from_secs(12));
                        if is_cloak_refusal(client, Some(&retry_text), retry_within).is_some() {
                            return Err(retry_err);
                        }
                        if is_full_hold_error(&retry_text) {
                            picked.hold_full = Some(retry_text);
                            return Ok(picked);
                        }
                        missed.insert(piece.id, retry_text);
                        continue;
                    }
                } else {
                    return Err(err);
                }
            } else if is_full_hold_error(&err_text) {
                picked.hold_full = Some(err_text);
                return Ok(picked);
            } else {
                missed.insert(piece.id, err_text);
                continue;
            }
        }
        picked.orders += 1;
        let ordered_at = Instant::now();
        let mut patience = Patience::new(REEL_LOOKS, look);
        loop {
            let step_started = Instant::now();
            let news = ctx
                .watch(client, &["prompt_opened", "object_removed"], look, "reeling in a piece")
                .await?;
            let waited = if news.is_some() { step_started.elapsed().min(look) } else { look };
            let removed_here = news.as_ref().is_some_and(|ev| {
                ev["event"].as_str() == Some("object_removed")
                    && parse_id_string(&ev["payload"]["ball_id"]).as_deref()
                        == Some(piece.id.as_str())
            });
            if !awaiting.is_empty()
                && news.as_ref().is_some_and(|ev| ev["event"].as_str() == Some("prompt_opened"))
            {
                picked.pieces += settle_awaiting_cargo(
                    client,
                    &mut awaiting,
                    &mut last_cargo,
                    missed,
                    BEAT_CARGO_SETTLE,
                )
                .await;
                if let Some(&qty) = last_cargo.get(&piece.type_name) {
                    before = before.max(qty);
                }
            }
            match check_reel_full_hold_prompt(
                client,
                news.as_ref(),
                &piece.id,
                &piece.type_name,
                before,
                removed_here,
            )
            .await
            {
                FullHoldPrompt::HoldFull { message, units } => {
                    picked.pieces += usize::from(units > 0.0);
                    picked.hold_full = Some(message);
                    return Ok(picked);
                }
                FullHoldPrompt::PieceAboard { units } => {
                    picked.pieces += usize::from(units > 0.0);
                    last_cargo.insert(piece.type_name.clone(), before + units);
                    picked.piece_timings.push(PieceTiming {
                        ball_id: piece.id,
                        distance_m: order_distance_m,
                        gone_s: ordered_at.elapsed().as_secs_f64(),
                    });
                    break;
                }
                FullHoldPrompt::Ignored => {}
            }
            let is_gone = if removed_here {
                true
            } else {
                match client.call("get_direction", json!({"ball_id": &piece.id})).await {
                    Ok(_) => false,
                    Err(err) if err.to_string().contains("No object") => true,
                    Err(err) => return Err(err),
                }
            };
            if is_gone {
                picked.piece_timings.push(PieceTiming {
                    ball_id: piece.id.clone(),
                    distance_m: order_distance_m,
                    gone_s: ordered_at.elapsed().as_secs_f64(),
                });
                awaiting.push(AwaitingPiece {
                    ball_id: piece.id,
                    type_name: piece.type_name,
                    gone_at: Instant::now(),
                });
                break;
            }
            if !patience.lasts(waited) {
                if !awaiting.is_empty() {
                    picked.pieces += settle_awaiting_cargo(
                        client,
                        &mut awaiting,
                        &mut last_cargo,
                        missed,
                        BEAT_CARGO_SETTLE,
                    )
                    .await;
                    if let Some(&qty) = last_cargo.get(&piece.type_name) {
                        before = before.max(qty);
                    }
                }
                let qty = count_cargo_qty(client, &piece.type_name).await.unwrap_or(before);
                let units = (qty - before).max(0.0);
                last_cargo.insert(piece.type_name.clone(), qty);
                if units > 0.0 {
                    picked.pieces += 1;
                    missed.insert(
                        piece.id,
                        "not enough cargo room for the rest of it".to_owned(),
                    );
                } else {
                    missed.insert(piece.id, "it did not come".to_owned());
                }
                break;
            }
        }
    }
}

/// Like [`pick_up_nearest`], and when `beat` is `Some` and has not fallen back to sequential waiting,
/// orders wanted loose pieces on its adaptive beat instead of waiting for each reel to finish.
pub async fn pick_up_with_beat(
    client: &mut impl GhostClient,
    is_wanted: impl Fn(&Value) -> bool,
    missed: &mut BTreeMap<String, String>,
    beat: Option<&mut BeatPickup>,
    ctx: &mut ExecContext<'_>,
) -> Result<Pickup> {
    let Some(beat) = beat else {
        return pick_up_nearest(client, is_wanted, missed, ctx).await;
    };
    if beat.is_waiting_for_reel() {
        return pick_up_nearest(client, is_wanted, missed, ctx).await;
    }
    ensure_uncloaked(client, ctx, "taking loose item").await?;
    let mut picked = Pickup::default();
    loop {
        let around = json!({"distance": 4_000.0, "skip_category_ids": [2]});
        let nearby = client.call("list_nearby", around).await?;
        let objects = nearby["objects"].as_array().map(Vec::as_slice).unwrap_or(&[]);
        picked.pieces += beat.update_arrivals(client, objects, missed).await;
        if beat.is_waiting_for_reel() && beat.is_idle() {
            let rest = pick_up_nearest(client, is_wanted, missed, ctx).await?;
            picked.pieces += rest.pieces;
            picked.orders += rest.orders;
            picked.piece_timings.extend(rest.piece_timings);
            picked.hold_full = rest.hold_full;
            return Ok(picked);
        }

        let mut in_reach: Vec<(String, String, f64)> = Vec::new();
        let mut far: Vec<(String, f64)> = Vec::new();
        for object in objects {
            if !is_wanted(object) {
                continue;
            }
            let Some(id) = parse_id_string(&object["ball_id"]).filter(|id| !missed.contains_key(id))
            else {
                continue;
            };
            let Some(type_name) = object["type_name"].as_str() else {
                continue;
            };
            let dist = object["distance"].as_f64().unwrap_or(0.0);
            if dist <= REACH_M {
                in_reach.push((id, type_name.to_owned(), dist));
            } else {
                far.push((id, dist));
            }
        }
        in_reach.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.2.total_cmp(&b.2)));
        let dist_by_id: BTreeMap<String, f64> =
            in_reach.iter().map(|(id, _, d)| (id.clone(), *d)).collect();
        let candidates: Vec<(String, String)> =
            in_reach.into_iter().map(|(id, name, _)| (id, name)).collect();

        if candidates.is_empty() && beat.is_idle() {
            far.sort_by(|a, b| a.1.total_cmp(&b.1));
            let Some((id, dist)) = far.into_iter().next() else {
                return Ok(picked);
            };
            if let Some(why) = come_into_reach(client, &id, dist, ctx).await? {
                missed.insert(id, why);
            }
            continue;
        }

        if !candidates.is_empty()
            && !beat.is_waiting_for_reel()
            && beat.order_due()
            && let Some((piece_id, type_name)) = beat.pick_next(&candidates)
        {
            let dist_m = dist_by_id.get(&piece_id).copied().unwrap_or(0.0);
            match beat.order_take(client, piece_id, type_name, dist_m, missed).await {
                BeatTake::Sent => picked.orders += 1,
                BeatTake::Missed => {}
                BeatTake::HoldFull(why) => {
                    picked.hold_full = Some(why);
                    return Ok(picked);
                }
            }
        }

        let wait = beat.next_tick_wait(ctx.options.poll_interval);
        let news = ctx
            .watch(client, &["prompt_opened", "object_removed"], wait, "reeling in pieces on beat")
            .await?;
        if let Some(full_msg) = beat.handle_full_hold_prompt(client, news.as_ref()).await {
            picked.hold_full = Some(full_msg);
            return Ok(picked);
        }
        if let Some(event) = news
            && event["event"].as_str() == Some("object_removed")
            && let Some(id) = parse_id_string(&event["payload"]["ball_id"])
        {
            beat.note_removed(&id);
        }
    }
}

/// Flies to where the ship can take or open an object that is `distance_m` away. The reason when it does not get
/// there, or when a step that [flees raiders](crate::safety::SafetyLimits::flee_raiders) had better
/// [leave alone](check_here) what is within reach already.
pub async fn come_into_reach(
    client: &mut impl GhostClient,
    ball_id: &str,
    distance_m: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<Option<String>> {
    let came = if distance_m > REACH_M {
        see_emptied(client, Some(json!({"ball_id": ball_id_json_value(ball_id)})), ctx).await?;
        Box::pin(approach_object_for_harvest(client, ball_id, 1_800.0, REACH_M, ctx)).await
    } else if ctx.limits.flee_raiders {
        check_here(client, ctx).await
    } else {
        Ok(())
    };
    match came {
        Err(err) if err.is::<NoWay>() => Ok(Some(err.to_string())),
        came => came.map(|()| None),
    }
}

struct Loose {
    id: String,
    type_name: String,
    distance_m: f64,
}

/// The biggest piece in reach, because it takes no longer than a small one, or else the nearest.
async fn next_piece(client: &mut impl GhostClient, mut loose: Vec<Loose>) -> Result<Option<Loose>> {
    loose.sort_by(|a, b| a.distance_m.total_cmp(&b.distance_m));
    let in_reach = loose.iter().take_while(|piece| piece.distance_m <= REACH_M).take(MAX_BATCH_CALLS);
    let asks: Vec<(&str, Value)> =
        in_reach.map(|piece| ("get_direction", json!({"ball_id": piece.id}))).collect();
    if asks.len() < 2 {
        return Ok(loose.into_iter().next());
    }
    let radius_m = |way: Result<Value>| {
        let way = way.unwrap_or_default();
        way["centre_distance"].as_f64().unwrap_or(0.0) - way["distance"].as_f64().unwrap_or(0.0)
    };
    let sizes: Vec<f64> = client.call_batch(&asks).await?.into_iter().map(radius_m).collect();
    let biggest = (0..sizes.len()).max_by(|a, b| sizes[*a].total_cmp(&sizes[*b]));
    Ok(biggest.map(|i| loose.swap_remove(i)))
}

/// What the ship could loot within `radius_m`: non-celestial containers from `list_nearby`, plus
/// category-2 `Wreck` and `Cargo Container` objects from `list_overview(lootable_only: true)`.
/// When `include_own_cans` is false (untyped `loot_nearby` or `kite_drill` kill looting), cans
/// thrown out by this ship itself (`list_nearby(mine: true)`) are excluded; when `include_own_cans`
/// is true (explicit `type: "Cargo Container"`), our own cans are included too (with a short-range
/// unfiltered `list_nearby` fallback if `list_overview` has not listed a freshly jettisoned can yet).
pub async fn lootable_within(
    client: &mut impl GhostClient,
    radius_m: f64,
    include_own_cans: bool,
) -> Result<Vec<Value>> {
    let nearby = client.call("list_nearby", json!({"distance": radius_m, "skip_category_ids": [2]})).await?;
    let mut objects = nearby["objects"].as_array().cloned().unwrap_or_default();
    let overview = client
        .call("list_overview", json!({"lootable_only": true, "limit": 100}))
        .await
        .unwrap_or_default();
    let overview_objs = overview["objects"].as_array().map(Vec::as_slice).unwrap_or(&[]);
    let is_can = |o: &Value| o["group_name"] == "Cargo Container";
    let push_unique = |objects: &mut Vec<Value>, object: &Value| {
        let want_id = parse_id_string(&object["ball_id"]);
        let exists = objects.iter().any(|o| match (&want_id, parse_id_string(&o["ball_id"])) {
            (Some(a), Some(b)) => a == &b,
            _ => o["ball_id"] == object["ball_id"],
        });
        if !exists {
            objects.push(object.clone());
        }
    };

    let own_cans: Option<Vec<Value>> = if include_own_cans || overview_objs.iter().any(is_can) {
        client
            .call("list_nearby", json!({"distance": radius_m, "mine": true}))
            .await
            .ok()
            .and_then(|res| res["objects"].as_array().cloned())
    } else {
        None
    };
    let is_own_can = |obj: &Value| {
        let Some(id) = parse_id_string(&obj["ball_id"]) else {
            return false;
        };
        own_cans.as_ref().is_none_or(|ours| {
            ours.iter().any(|o| parse_id_string(&o["ball_id"]).as_deref() == Some(id.as_str()))
        })
    };

    let mut overview_had_can = false;
    for object in overview_objs {
        let within = object["distance"].as_f64().is_some_and(|m| m <= radius_m);
        if !within {
            continue;
        }
        if is_can(object) {
            overview_had_can = true;
        }
        if object["group_name"] == "Wreck" || (is_can(object) && (include_own_cans || !is_own_can(object))) {
            push_unique(&mut objects, object);
        }
    }

    if include_own_cans {
        for object in own_cans.into_iter().flatten() {
            let within = object["distance"].as_f64().is_some_and(|m| m <= radius_m);
            if is_can(&object) && within {
                push_unique(&mut objects, &object);
            }
        }
        if !overview_had_can {
            let all = client
                .call("list_nearby", json!({"distance": radius_m.min(5_000.0)}))
                .await
                .unwrap_or_default();
            for object in all["objects"].as_array().into_iter().flatten() {
                let within = object["distance"].as_f64().is_some_and(|m| m <= radius_m);
                if is_can(object) && within {
                    push_unique(&mut objects, object);
                }
            }
        }
    }
    Ok(objects)
}

/// How the error begins of a loot that found nothing to open.
pub const NOTHING_THERE: &str = "nothing to loot";

/// What a ship destroyed at `at` left: the wreck or spawn container within `radius_m` that is nearest to it, as seen from
/// `here`, with its id and place. With `object_type`, the nearest thing of that type that a loot opens.
pub async fn left_at(
    client: &mut impl GhostClient,
    at: Vec3,
    radius_m: f64,
    here: Vec3,
    object_type: Option<&str>,
) -> Result<Option<(String, Value, Vec3)>> {
    let to_m = norm(sub(at, here));
    let lootable = lootable_within(client, to_m + radius_m, wants_cargo_container(object_type)).await?;
    let is_left = |object: &Value| matches!(object["group_name"].as_str(), Some("Wreck" | "Spawn Container"));
    let mut nearest: Option<(f64, (String, Value, Vec3))> = None;
    for (id, object) in matching_loot_targets(&lootable, object_type) {
        // The game tells how far away the surface of each is, so one much nearer than the place is not there.
        let is_near = object["distance"].as_f64().is_some_and(|m| m >= to_m - 2.0 * radius_m);
        if !is_near || (object_type.is_none() && !is_left(object)) {
            continue;
        }
        let Some(place) = place_in_view(client, object, here).await else { continue };
        let off_m = norm(sub(place, at));
        if off_m <= radius_m && nearest.as_ref().is_none_or(|(least_m, _)| off_m < *least_m) {
            nearest = Some((off_m, (id, object.clone(), place)));
        }
    }
    Ok(nearest.map(|(_, found)| found))
}

/// Whether `object_type` explicitly asks for a jettisoned cargo container ("can").
pub fn wants_cargo_container(object_type: Option<&str>) -> bool {
    object_type.is_some_and(|want| want.eq_ignore_ascii_case("Cargo Container"))
}

/// The objects among `objects` that a loot opens, with their ids, the nearest first: containers, caches, lockers, tanks
/// and what dead raiders leave, of `object_type` when it is given. The game marks those that somebody has emptied.
pub fn matching_loot_targets<'a>(objects: &'a [Value], object_type: Option<&str>) -> Vec<(String, &'a Value)> {
    let opens = |object: &Value| {
        matches!(
            object["group_name"].as_str(),
            Some("Spawn Container" | "Wreck" | "Cargo Container")
        ) || object["type_name"].as_str().is_some_and(|name| {
            ["Container", "Cache", "Locker", "Tank"].iter().any(|word| name.contains(word))
        })
    };
    let wanted = |object: &Value| {
        let kind = object["type_name"].as_str();
        let group = object["group_name"].as_str();
        object_type.is_none_or(|want| {
            kind.is_some_and(|kind| kind.eq_ignore_ascii_case(want))
                || group.is_some_and(|group| group.eq_ignore_ascii_case(want))
        })
    };
    let mut found: Vec<&Value> =
        objects.iter().filter(|object| wanted(object) && opens(object) && object["emptied"] != true).collect();
    let far_m = |object: &Value| object["distance"].as_f64().unwrap_or(f64::INFINITY);
    found.sort_by(|a, b| far_m(a).total_cmp(&far_m(b)));
    found.into_iter().filter_map(|object| Some((parse_id_string(&object["ball_id"])?, object))).collect()
}




use crate::exec::flight::wait_for_flight_unsuppressed;
use crate::exec::gate::{check_signals, verify_snapshot};
use crate::exec::leap::coast_tau_s;
use crate::exec::nav::{
    clear_held_throttle, go_beside, is_held_throttle_end, order_flight, safe_unit_toward,
    travel_near,
};
use crate::exec::pace::{SOON, arrival_due};
use crate::exec::route::back_off_if_touching;
use crate::resolve::{add, scale};
use crate::runner::on_heap;
use crate::safety::{SafetySnapshot, read_safety_snapshot, verify_unknown_player_speeds};
use anyhow::{Context, bail};
use ghost_world::shapes::Sphere;

/// Tells parked players from moving ones, which takes two looks at ships whose speed the game does not
/// give. That matters only where their distance and speed decide.
pub async fn tell_parked_from_moving(
    client: &mut impl GhostClient,
    snap: &mut SafetySnapshot,
    ctx: &mut ExecContext<'_>,
) {
    if ctx.limits.parked_ok
        && snap.nearby_players.iter().any(|p| !p.speed_known)
        && snap.danger.is_none()
    {
        let sample_wait = up_to(Duration::from_secs(2), ctx.options.poll_interval);
        let mut samples = ctx.options.known_ship_speeds();
        verify_unknown_player_speeds(client, snap, &mut samples, sample_wait).await;
        ctx.options.keep_ship_speeds(samples);
    }
}

/// Flies toward `ball_id`, most of a long way by Leap, and waits until the ship is within `arrive_range_m`
/// (or comes to rest), checking in-flight safety on every poll, so `start_mining` and
/// `take` never fire prematurely from out of range. Goes to its safest side when players make the near one
/// dangerous. When guided flight ends blocked against a touched structure, backs straight into open space
/// once and retries; if still blocked or short of `arrive_range_m`, fails with [`NoWay`].
pub async fn approach_object_for_harvest(
    client: &mut impl GhostClient,
    ball_id: &str,
    fly_gap_m: f64,
    arrive_range_m: f64,
    ctx: &mut ExecContext<'_>,
) -> Result<()> {
    let near_side = |body: &Sphere, here: Vec3| {
        add(body.center, scale(safe_unit_toward(body.center, here), body.radius + fly_gap_m))
    };
    // A flight off other players keeps the lasers dark.
    ctx.darken_early_beams(client).await;
    let early_beams = ctx.early_beams.take();
    if on_heap(|| go_beside(client, ball_id, near_side, arrive_range_m, ctx)).await? {
        return Ok(());
    }
    ctx.early_beams = early_beams;
    travel_near(client, ball_id, fly_gap_m, ctx).await?;
    // With its lasers lit, a ship that comes to rest in reach needs no further flight order, for which they would go out.
    if ctx.has_early_beams_lit() {
        let snap = ctx.look(client, "arriving with the lasers lit").await?;
        let drift_m = snap.speed * coast_tau_s(client).await;
        let way = client.call("get_direction", json!({"ball_id": ball_id})).await.unwrap_or_default();
        if way["distance"]
            .as_f64()
            .is_some_and(|left_m| left_m <= arrive_range_m + 300.0 && left_m + drift_m <= arrive_range_m.max(2_500.0))
        {
            return Ok(());
        }
    }
    crate::exec::route::check_sunlit_object_approach(
        client,
        ball_id,
        fly_gap_m,
        arrive_range_m,
        "harvest approach",
        ctx,
    )
    .await?;

    let mut backed_off = false;
    let mut throttle_retries = 0u8;
    let mut suggested_backoff: Option<Vec3> = None;
    'approach: loop {
        wait_for_flight_unsuppressed(client, ctx.options).await;
        let flight = json!({"ball_id": ball_id, "distance": fly_gap_m, "go_around": true});
        ctx.darken_early_beams(client).await;
        order_flight(client, flight).await.context("fly_to harvest object failed")?;
        ctx.allow_early_beams();

        let tau_s = coast_tau_s(client).await;
        let poll = ctx.options.poll_interval;
        let mut patience = Patience::new(ctx.options.max_flight_polls.max(1), poll);
        let mut wait = SOON.min(poll);
        let mut last_dist: Option<f64> = None;
        loop {
            check_signals(client, ctx.options, &ctx.limits, "harvest approach", true).await?;
            if !patience.wait(client, &["came_to_rest", "collision"], wait).await {
                let _ = client.call("stop", json!({})).await;
                return Err(NoWay("the approach did not end in time".into()).into());
            }

            let mut snap = read_safety_snapshot(client, &ctx.limits).await?;
            tell_parked_from_moving(client, &mut snap, ctx).await;
            verify_snapshot(
                client,
                &snap,
                ctx.baseline_hull_damage,
                &ctx.limits,
                ctx.options,
                "aborted while approaching harvest target",
            )
            .await?;
            ctx.tend_early_beams(client, &snap).await;

            wait = poll;
            if let Ok(dir) = client.call("get_direction", json!({"ball_id": ball_id})).await
                && let Some(cur_dist) = dir["distance"]
                    .as_f64()
                    .or_else(|| dir["centre_distance"].as_f64())
            {
                last_dist = Some(cur_dist);
                if cur_dist <= arrive_range_m {
                    return Ok(());
                }
                let (left_m, within_m) = (cur_dist - fly_gap_m, arrive_range_m - fly_gap_m);
                wait = arrival_due(left_m, within_m, snap.speed, tau_s, poll);
            }

            let fi = client.call("get_flight_input", json!({})).await.ok();
            let guided_done = fi.as_ref().is_some_and(|fi| fi["guided"]["flight"].is_null());
            if guided_done && snap.speed <= 2.0 {
                let end = fi
                    .as_ref()
                    .and_then(|fi| fi["guided"]["last_end"].as_str())
                    .unwrap_or_default();
                if is_held_throttle_end(end) && throttle_retries < 2 {
                    throttle_retries += 1;
                    clear_held_throttle(client, ctx.options).await;
                    continue 'approach;
                }
                let is_blocked = end.contains("blocked") || end.contains("no_way_round");
                if is_blocked && !backed_off {
                    backed_off = true;
                    ctx.darken_early_beams(client).await;
                    if let Ok(Some(outcome)) =
                        back_off_if_touching(client, 150.0, 120.0, ctx).await
                    {
                        suggested_backoff = outcome.clear_point;
                        if outcome.moved_m >= 15.0 {
                            continue 'approach;
                        }
                    }
                }
                if !end.is_empty() && !end.starts_with("arrived") {
                    let msg = match suggested_backoff {
                        Some([x, y, z]) => format!(
                            "the flight ended short: {end} (clear backoff point [{x:.1}, {y:.1}, {z:.1}])"
                        ),
                        None => format!("the flight ended short: {end}"),
                    };
                    bail!(NoWay(msg));
                }
                if let Some(d) = last_dist
                    && d > arrive_range_m
                {
                    bail!(NoWay(format!(
                        "the flight ended short: blocked {d:.0} m from target (need <= {arrive_range_m:.0} m)"
                    )));
                }
                return Ok(());
            }
        }
    }
}

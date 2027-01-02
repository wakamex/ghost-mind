//! Cuts rock with a mining beam and keeps the beam on it. The beam cuts where its line first meets rock
//! that is left, so one held on the same point bores a hole and then cuts nothing.


pub use gmind_spec::run_options::{Faces, Rock};

use crate::exec::ExecContext;
use crate::exec::dock::is_full_hold_error;
use crate::exec::escape::{Interrupted, break_off};
use crate::exec::gate::{check_signals, check_step_snapshot};
use crate::exec::harvest::{NextRock, is_cannot_activate, tell_parked_from_moving};
use crate::exec::pace::{Patience, SOON, up_to, wait_for};
use crate::exec::pickup::{
    AwaitingPiece, BeatPickup, BeatTake, FullHoldPrompt, PieceTiming,
    check_reel_full_hold_prompt, settle_awaiting_cargo,
};
use crate::resolve::count_cargo_qty;
use crate::runner::RunOptions;
use crate::safety::{
    SafetySnapshot, certify_aim_mining_live, certify_start_mining_live,
    ensure_certified, near_the_beam,
};
use anyhow::{Context, Result, anyhow, bail};
use ghost_world::shapes::{Vec3, add, norm, parse_id_string, sub};
use gmind_client::{GhostClient, MAX_BATCH_CALLS};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashSet};
use std::time::Duration;
use tokio::time::Instant;

/// Within this time after a small swing the beam reports whether it hits (28 of 31 swings).
const SETTLES: Duration = Duration::from_millis(500);
/// How often a beam gets that time when there is no other point to go to. One that slips off its rock is
/// back on it within 3.1 s (30 cuts), or not at all.
const LOOKS_IN_PLACE: usize = 7;
/// How often its line is looked at while a ship keeps the beam off, and how many times at most. Half of the Silphids
/// moved on within 6 to 15 s, and nine of ten within 13 to 33 s.
const SHIP_LOOK: Duration = Duration::from_secs(1);
const SHIP_LOOKS: usize = 30;
/// Minimum time a multi-laser beam stays lit before checking `list_modules.active` for silent server drops.
const ACTIVE_SETTLE: Duration = Duration::from_secs(12);
/// Cadence for checking `list_modules.active` during multi-laser cuts.
const ACTIVE_CHECK_INTERVAL: Duration = Duration::from_secs(12);
/// Backoff before retrying an unlit laser after cooldown/stopping/active vs heat/capacitor refusal.
const RETRY_COOLDOWN: Duration = Duration::from_secs(2);
const RETRY_HEAT_OR_CAP: Duration = Duration::from_secs(5);
/// Minimum capacitor fraction required before relighting dark extra lasers during a multi-laser cut.
const MIN_RELIGHT_CAP_RATIO: f64 = 0.25;
/// Maximum distance (m) for reeling loose ore while beams stay lit without moving the ship.
const LIVE_TAKE_REACH_M: f64 = 2_400.0;
/// Maximum time to wait on one in-flight `take` reel before treating it as stuck.
const LIVE_REEL_TIMEOUT: Duration = Duration::from_secs(25);
/// Time between looks at a piece on its way while the beams stay lit. Most come in within 2.3 s, so
/// the next `take` must not wait for the slower look at the ship.
const LIVE_REEL_LOOK: Duration = Duration::from_millis(500);
/// Grace period after a reeled piece leaves space for `list_cargo` to reflect the gained units.
const LIVE_CARGO_SETTLE: Duration = Duration::from_secs(2);
/// Poll intervals used when finishing an in-flight reel after the beams stop.
const FINISH_REEL_LOOK: Duration = Duration::from_millis(500);
const FINISH_REEL_LOOKS: usize = 50;
const FINISH_SETTLE_LOOK: Duration = Duration::from_millis(250);
const FINISH_SETTLE_LOOKS: usize = 6;
/// Minimum time to hold a working aim on a composite rock before re-aiming.
const MIN_AIM_HOLD: Duration = Duration::from_secs(10);
/// Time without a solid block breaking in `get_rock_analysis.solid` before letting go and
/// relighting on a fresh solid point.
const STALL_RELIGHT_AFTER: Duration = Duration::from_secs(20);
/// Consecutive stall relights without any block breaking before stopping the cut.
const MAX_STALL_RELIGHTS: usize = 3;
/// Poll cadence and maximum wait for beams to finish `stopping: true` before relighting.
const STOP_DARK_LOOK: Duration = Duration::from_secs(1);
const STOP_DARK_LOOKS: usize = 60;
/// Turret heat fraction (0..1) at which a mining laser firing with dry coolant rests to cool
/// before hitting hard `TooHot` lockout.
pub const LASER_HEAT_REST_LEVEL: f64 = 0.92;
/// Cooling rest duration when stopping proactively at `>= LASER_HEAT_REST_LEVEL` with dry coolant.
const LASER_HEAT_COOL_WAIT: Duration = Duration::from_secs(10);

/// Whether `get_beam_state` reports empty coolant (or no online Handling Room) for this turret.
pub fn beam_coolant_dry(state: &Value) -> bool {
    let Some(cool) = state.get("coolant").filter(|c| !c.is_null()) else {
        return false;
    };
    cool["room_id"].is_null()
        || cool["units"].as_f64().is_some_and(|u| u <= 0.0)
        || cool["percent"].as_f64().is_some_and(|p| p <= 0.0)
}

/// Returns `Some((heat_level, overheated, release_in_s, coolant_dry))` when `get_beam_state`
/// shows a laser should rest to cool (`overheated == true`, or `heat.level >= 0.92` while
/// coolant is dry).
pub fn beam_needs_heat_rest(state: &Value) -> Option<(f64, bool, f64, bool)> {
    let dry = beam_coolant_dry(state);
    let heat = state.get("heat").filter(|h| !h.is_null())?;
    let level = heat["level"].as_f64().unwrap_or(0.0);
    let overheated = heat["overheated"] == true;
    let release_in_s = heat["release_in_s"].as_f64().unwrap_or(0.0).max(0.0);
    if overheated || (dry && level >= LASER_HEAT_REST_LEVEL) {
        Some((level, overheated, release_in_s, dry))
    } else {
        None
    }
}

/// Ore filter and missed-piece state shared between `harvest` and `beam::cut_many_with_pickup`
/// so freed loose pieces within reach are reeled in while the mining beams stay lit.
pub struct LivePickup<'a> {
    pub yields: &'a BTreeMap<String, f64>,
    pub missed: &'a mut BTreeMap<String, String>,
    pub next_rock: NextRock<'a>,
    pub beat: Option<&'a mut BeatPickup>,
}

/// One in-flight `take` reel running while the beams stay lit (only one at a time so a second
/// `take` never cancels the first).
struct ActiveReel {
    ball_id: String,
    type_name: String,
    before_qty: f64,
    distance_m: f64,
    started: Instant,
    gone_since: Option<Instant>,
}

/// Classification of the rock's state across a single cut, distinguishing rocks that were
/// already 0-solid empty or never struck by the beam from rocks that were actively cut or cut
/// empty.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RockCutState {
    /// Normal cut that hit the rock without exhausting it.
    #[default]
    Active,
    /// Rock hit solid material during cutting and ran out.
    CutEmpty,
    /// Rock reported `get_rock_analysis.solid == 0` before any positive solid was ever seen
    /// (or vanished before any laser could light).
    AlreadyEmpty,
    /// Beam fired without ever striking solid rock (and no 0-solid analysis was observed).
    NeverHit,
}

impl RockCutState {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::CutEmpty => "cut_empty",
            Self::AlreadyEmpty => "already_empty",
            Self::NeverHit => "never_hit",
        }
    }
}

/// Classifies a cut's rock outcome from its observed solid-block analysis and beam contact.
/// Returns `None` when no beam ever lit and the rock was not reported empty/vanished (for example,
/// a cut blocked before `start_mining`). Only an actual beam hit (`hit`) or observed solid-block
/// break (`blocks_broken`) counts as cutting the rock; pre-existing loose pieces picked up nearby
/// do not turn a missed rock into `CutEmpty`, and a rock is never marked `CutEmpty` while
/// `used_up` is false (e.g. an adjacent fragment is still being cut).
pub fn classify_rock_cut_state(
    initial_solid: Option<u64>,
    ever_positive_solid: bool,
    lasers_fired: usize,
    struck: bool,
    used_up: bool,
) -> Option<RockCutState> {
    if (initial_solid == Some(0) && !ever_positive_solid && used_up)
        || (lasers_fired == 0 && used_up)
    {
        Some(RockCutState::AlreadyEmpty)
    } else if lasers_fired == 0 {
        None
    } else if struck {
        if used_up {
            Some(RockCutState::CutEmpty)
        } else {
            Some(RockCutState::Active)
        }
    } else {
        Some(RockCutState::NeverHit)
    }
}

/// How a cut went.
#[derive(Debug, Default)]
pub struct Cut {
    pub seconds: f64,
    /// How often the beam was moved.
    pub moves: usize,
    /// Whether the beam was seen on the rock.
    pub hit: bool,
    /// Whether no aim at the rock hit it any more.
    pub used_up: bool,
    /// How long the beam waited for ships to leave its line, and who did not, which ended the cut.
    pub waited_s: f64,
    pub blocked_by: Option<String>,
    /// How many distinct lasers lit at least once during this cut.
    pub lasers_fired: usize,
    /// How many loose pieces came aboard during the cut (or when finishing its in-flight reel).
    pub pieces_taken: usize,
    /// How many `take` orders were sent while cutting.
    pub take_orders: usize,
    /// Per-piece distance at `take` order and seconds until gone from space.
    pub piece_timings: Vec<PieceTiming>,
    /// Full-hold message if cargo filled during an in-cut pickup.
    pub hold_full: Option<String>,
    /// First `get_rock_analysis.solid` observed on the target rock during this cut, if available.
    pub initial_solid: Option<u64>,
    /// Last `get_rock_analysis.solid` observed on the target rock during this cut, if available.
    pub final_solid: Option<u64>,
    /// Whether this rock was already 0-solid empty, never hit, cut empty, or still active (`None`
    /// when no beam lit and the rock was not reported empty/vanished).
    pub rock_state: Option<RockCutState>,
    /// True when any `get_beam_state` sample during this cut reported dry coolant / no Handling Room.
    pub coolant_dry: bool,
    /// Number of times a laser rested for turret heat or `overheated` during this cut.
    pub heat_rests: usize,
}

/// One laser that needs a turret-heat rest during a cut.
struct HotLaser {
    idx: usize,
    heat_level: f64,
    overheated: bool,
    release_in_s: f64,
    coolant_dry: bool,
}

/// Summary of one `get_beam_state` poll across all currently lit lasers.
struct BeamLook {
    any_firing: bool,
    any_hitting: bool,
    all_miss: bool,
    hit_empty_leftover: bool,
    hitting_positive_solid: bool,
    dark_lit: Vec<usize>,
    hot_lit: Vec<HotLaser>,
}

/// One or more mining lasers held together on a shared point of a rock.
struct Beam<'a> {
    lasers: &'a [Value],
    /// Lasers for which `start_mining` succeeded and `stop_mining` has not yet been sent.
    lit: Vec<bool>,
    /// Distinct lasers that lit at least once during this cut.
    ever_lit: Vec<bool>,
    /// Lasers that hit a non-transient refusal on `start_mining` and should not be hammered again.
    refused: Vec<bool>,
    /// Lasers currently resting for turret heat / dry coolant before relighting.
    heat_rested: Vec<bool>,
    /// True when any `get_beam_state` sample observed dry coolant / no Handling Room.
    coolant_dry: bool,
    /// Total proactive or overheat laser rests taken during this cut.
    heat_rests: usize,
    /// When each currently lit laser was started.
    lit_since: Vec<Option<Instant>>,
    /// Earliest time to retry lighting an unlit laser after a transient refusal or drop.
    next_retry: Vec<Option<Instant>>,
    /// Last time `list_modules.active` was checked for silent drops in a multi-laser cut.
    last_active_check: Option<Instant>,
    ball_id: &'a str,
    rock: Option<Rock>,
    /// The point, given from the rock's centre.
    aim: Vec3,
    /// When the current aim was started or set.
    aim_since: Instant,
    /// Whether the current aim has hit/broken solid blocks on this rock (enforces `MIN_AIM_HOLD`).
    aim_hit_solid: bool,
    moves: usize,
    /// Whether `get_rock_analysis` is supported on this target/client (cached `false` if unsupported).
    rock_analysis_supported: bool,
    /// First `get_rock_analysis.solid` observed per composite rock `ball_id`.
    initial_solid_by_ball: BTreeMap<String, u64>,
    /// Latest `get_rock_analysis.solid` observed per composite rock `ball_id` (both `ball_id`
    /// and any adjacent struck `hit_ball_id`).
    solid_by_ball: BTreeMap<String, u64>,
    /// True once any checked rock reported `solid > 0` during this cut.
    ever_positive_solid: bool,
    /// True once `solid` decreased on any checked rock during this cut.
    blocks_broken: bool,
    /// When `solid` last decreased on any tracked rock (or was first seen positive).
    last_block_at: Option<Instant>,
    /// Ball IDs confirmed via `get_rock_analysis` to have `solid == 0` (empty leftover fragments).
    empty_leftovers: HashSet<String>,
    /// Ball IDs for which `get_rock_analysis` reported unanalyzed/lost state (do not re-poll each tick).
    unanalyzed_rocks: HashSet<String>,
    /// Aim offsets already tried during stall relights so each relight moves to a fresh point.
    tried_aims: Vec<Vec3>,
    /// Consecutive stall relights without any solid block breaking.
    stall_relights: usize,
    /// How the ship and its company were at the last look, and whether the line of the beam was looked at since.
    snap: SafetySnapshot,
    is_checked: bool,
    /// How long ships near its line have interrupted it, and who did not leave.
    paused: Duration,
    blocked_by: Option<String>,
}

fn is_rock_vanished(why: &str) -> bool {
    why.contains("no object") || why.contains("unknown_object") || why.contains("near your ship")
}

/// The reason of a `beam_failed` event by which the game says that it cannot activate the laser now.
fn not_activated(event: &Value) -> Option<String> {
    let why = event["payload"]["reason"].as_str()?;
    (event["event"] == "beam_failed" && is_cannot_activate(why)).then(|| why.to_owned())
}

fn is_manual_turret_busy(reason: &str) -> bool {
    let low = reason.to_ascii_lowercase();
    low.contains("manualturretbusy") || low.contains("manual turret busy")
}

/// If `event` is a `beam_failed` reporting `ManualTurretBusy`, returns its `module_id`.
fn manual_turret_busy_module(event: &Value) -> Option<Value> {
    if event["event"] != "beam_failed" {
        return None;
    }
    let payload = &event["payload"];
    let why = payload["reason"].as_str()?;
    is_manual_turret_busy(why).then(|| payload.get("module_id").cloned()).flatten()
}

fn is_shield_sealed(why: &str) -> bool {
    why.contains("displacementshieldsealed") || why.contains("displacement shield")
}

fn is_transient_laser_error(why: &str) -> bool {
    [
        "cooldown",
        "active",
        "stopping",
        "cannot activate",
        "cannotactivate",
        "toohot",
        "too hot",
        "overheat",
        "notenoughenergy",
        "not enough energy",
        "capacitor",
    ]
    .iter()
    .any(|reason| why.contains(reason))
}

fn retry_backoff(why: &str) -> Duration {
    if why.contains("toohot")
        || why.contains("too hot")
        || why.contains("overheat")
        || why.contains("notenoughenergy")
        || why.contains("not enough energy")
        || why.contains("capacitor")
    {
        RETRY_HEAT_OR_CAP
    } else {
        RETRY_COOLDOWN
    }
}

/// Holds a single mining laser on a rock for `length`. See [`cut_many`] for the multi-laser version.
pub async fn cut(
    client: &mut impl GhostClient,
    laser: &Value,
    ball_id: &str,
    rock: Option<Rock>,
    length: Duration,
    snap: &SafetySnapshot,
    ctx: &mut ExecContext<'_>,
) -> Result<Cut> {
    cut_many(client, std::slice::from_ref(laser), ball_id, rock, length, snap, ctx).await
}

/// Holds every laser in `lasers` on a shared point of a rock for `length`, from where the last cut there ended.
/// When the beams hit nothing any more they move together across the rock until they hit again, and the time
/// for that is added. Every laser is stopped on normal finish, ship-near-line pause, escape, or error; one
/// laser that is cooling, too hot, or refused does not stop the others.
pub async fn cut_many(
    client: &mut impl GhostClient,
    lasers: &[Value],
    ball_id: &str,
    rock: Option<Rock>,
    length: Duration,
    snap: &SafetySnapshot,
    ctx: &mut ExecContext<'_>,
) -> Result<Cut> {
    cut_many_with_pickup(client, lasers, ball_id, rock, length, snap, None, ctx).await
}

/// Like [`cut_many`], and when `pickup` is `Some`, reels in freed loose ore pieces within 2.4 km
/// one at a time while the beams stay lit.
#[allow(clippy::too_many_arguments)]
pub async fn cut_many_with_pickup(
    client: &mut impl GhostClient,
    lasers: &[Value],
    ball_id: &str,
    rock: Option<Rock>,
    length: Duration,
    snap: &SafetySnapshot,
    mut pickup: Option<&mut LivePickup<'_>>,
    ctx: &mut ExecContext<'_>,
) -> Result<Cut> {
    if lasers.is_empty() {
        bail!("no cutting laser selected");
    }
    let options = ctx.options;
    let aim = rock.map_or([0.0; 3], |rock| options.faces.of(&rock));
    let n = lasers.len();
    let (snap, paused, since) = (snap.clone(), Duration::ZERO, Instant::now());
    let mut beam = Beam {
        lasers,
        lit: vec![false; n],
        ever_lit: vec![false; n],
        refused: vec![false; n],
        heat_rested: vec![false; n],
        coolant_dry: false,
        heat_rests: 0,
        lit_since: vec![None; n],
        next_retry: vec![None; n],
        last_active_check: None,
        ball_id,
        rock,
        aim,
        aim_since: since,
        aim_hit_solid: false,
        moves: 0,
        rock_analysis_supported: true,
        initial_solid_by_ball: BTreeMap::new(),
        solid_by_ball: BTreeMap::new(),
        ever_positive_solid: false,
        blocks_broken: false,
        last_block_at: None,
        empty_leftovers: HashSet::new(),
        unanalyzed_rocks: HashSet::new(),
        tried_aims: Vec::new(),
        stall_relights: 0,
        snap,
        is_checked: true,
        paused,
        blocked_by: None,
    };
    // What the flight has lit burns on. One that the game has put out since is lit again like any other.
    if let Some(early) = ctx.early_beams.take() {
        for (laser, at) in early.lit {
            let state = client.call("get_beam_state", json!({"module_id": laser})).await.unwrap_or_default();
            if state["firing"] != false
                && let Some(idx) = lasers.iter().position(|other| *other == laser)
            {
                (beam.lit[idx], beam.ever_lit[idx], beam.lit_since[idx]) = (true, true, Some(at));
                beam.aim = early.aim;
            }
        }
    }
    let is_free = match beam.has_free_line(client, ctx).await {
        Ok(is_free) => is_free,
        Err(err) => {
            beam.stop_or_defer_for_escape(client, ctx, err.is::<Interrupted>()).await;
            return Err(err);
        }
    };
    if !is_free {
        beam.stop_all_urgent(client).await;
    }
    let (waited, mut cut) = (since.elapsed(), Cut::default());
    if is_free {
        let zones = &options.overlay.avoid_zones;
        let start = certify_start_mining_live(client, &beam.snap, ball_id, beam.target(beam.aim), zones).await;
        if let Err(err) = ensure_certified("harvest", start) {
            beam.stop_all_urgent(client).await;
            return Err(err);
        }
        match beam.turn_on(client, ctx).await {
            Ok(true) => {
                let mut active_reel: Option<ActiveReel> = None;
                let mut awaiting_cargo: Vec<AwaitingPiece> = Vec::new();
                let mut last_cargo: BTreeMap<String, f64> = BTreeMap::new();
                match beam
                    .hold(
                        client,
                        length,
                        pickup.as_deref_mut(),
                        &mut active_reel,
                        &mut awaiting_cargo,
                        &mut last_cargo,
                        ctx,
                    )
                    .await
                {
                    Ok(held) => {
                        if let Err(err) = beam.stop_all_normal(client, ctx).await {
                            beam.stop_or_defer_for_escape(client, ctx, err.is::<Interrupted>()).await;
                            return Err(err);
                        }
                        cut = held;
                        if cut.hold_full.is_none()
                            && let Some(pick) = pickup
                        {
                            if active_reel.is_some() || !awaiting_cargo.is_empty() {
                                finish_active_reel(
                                    client,
                                    active_reel,
                                    &mut awaiting_cargo,
                                    &mut last_cargo,
                                    pick,
                                    &mut cut,
                                    ctx,
                                )
                                .await?;
                            }
                            if cut.hold_full.is_none()
                                && let Some(beat) = pick.beat.as_deref_mut()
                                && !beat.is_idle()
                            {
                                finish_beat_reels(client, beat, pick.missed, &mut cut, ctx).await?;
                            }
                        }
                    }
                    Err(err) => {
                        beam.stop_or_defer_for_escape(client, ctx, err.is::<Interrupted>()).await;
                        return Err(err);
                    }
                }
            }
            Ok(false) => {
                cut.used_up = true;
            }
            Err(err) => {
                beam.stop_or_defer_for_escape(client, ctx, err.is::<Interrupted>()).await;
                return Err(err);
            }
        }
    }
    let lasers_fired = beam.ever_lit_count();
    let initial_solid = beam.initial_solid_by_ball.get(ball_id).copied();
    let final_solid = beam.solid_by_ball.get(ball_id).copied();
    let rock_state = classify_rock_cut_state(
        initial_solid,
        beam.ever_positive_solid,
        lasers_fired,
        cut.hit || beam.blocks_broken,
        cut.used_up,
    );
    Ok(Cut {
        waited_s: (waited + beam.paused).as_secs_f64(),
        blocked_by: beam.blocked_by,
        lasers_fired,
        initial_solid,
        final_solid,
        rock_state,
        coolant_dry: beam.coolant_dry,
        heat_rests: beam.heat_rests,
        ..cut
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RockSolid {
    Solid(u64),
    /// `get_rock_analysis` returned an unanalyzed or lost response (`lost == true`, or
    /// `solid == 0` with no analyzer dwell, samples, share, SNR, or materials). Unknown solid
    /// count must never be treated as an empty leftover.
    Unanalyzed,
    NotARock,
    Unsupported,
}

fn parse_rock_solid(res: &Value) -> RockSolid {
    if res["lost"] == true {
        return RockSolid::Unanalyzed;
    }
    match res["solid"].as_u64() {
        Some(0) => {
            let has_analysis = res["dwell_s"].as_f64().is_some_and(|v| v > 0.0)
                || res["snr"].as_f64().is_some_and(|v| v > 0.0)
                || res["analyzed"].as_u64().is_some_and(|v| v > 0)
                || res["analyzed_share"].as_f64().is_some_and(|v| v > 0.0)
                || res["materials"]
                    .as_array()
                    .is_some_and(|m| !m.is_empty());
            if has_analysis {
                RockSolid::Solid(0)
            } else {
                RockSolid::Unanalyzed
            }
        }
        Some(solid) => RockSolid::Solid(solid),
        None => RockSolid::Unsupported,
    }
}

async fn read_rock_solid(client: &mut impl GhostClient, ball_id: &str) -> RockSolid {
    let id_val = ball_id.parse::<u64>().map_or_else(|_| json!(ball_id), |n| json!(n));
    match client
        .call("get_rock_analysis", json!({"ball_id": id_val}))
        .await
    {
        Ok(res) => parse_rock_solid(&res),
        Err(err) => {
            let why = format!("{err:#}").to_ascii_lowercase();
            if why.contains("not_a_rock") || why.contains("no composite rock") {
                RockSolid::NotARock
            } else {
                RockSolid::Unsupported
            }
        }
    }
}

/// Checks whether a `prompt_opened` event is a full-hold refusal caused by our own in-flight
/// `active_reel`, sharing the same prompt check as `pickup::reel_in`. Credits any units already
/// brought aboard by the in-flight reel.
async fn handle_full_hold_prompt(
    client: &mut impl GhostClient,
    event: Option<&Value>,
    active_reel: &mut Option<ActiveReel>,
    last_cargo: &mut BTreeMap<String, f64>,
    cut: &mut Cut,
) -> Option<String> {
    let reel = active_reel.as_ref()?;
    match check_reel_full_hold_prompt(
        client,
        event,
        &reel.ball_id,
        &reel.type_name,
        reel.before_qty,
        reel.gone_since.is_some(),
    )
    .await
    {
        FullHoldPrompt::Ignored => None,
        FullHoldPrompt::PieceAboard { units } => {
            cut.pieces_taken += 1;
            let qty = reel.before_qty + units;
            last_cargo
                .entry(reel.type_name.clone())
                .and_modify(|v| *v = v.max(qty))
                .or_insert(qty);
            *active_reel = None;
            None
        }
        FullHoldPrompt::HoldFull { message, units } => {
            if units > 0.0 {
                cut.pieces_taken += 1;
                let qty = reel.before_qty + units;
                last_cargo
                    .entry(reel.type_name.clone())
                    .and_modify(|v| *v = v.max(qty))
                    .or_insert(qty);
            }
            *active_reel = None;
            Some(message)
        }
    }
}

/// Waits for an already-in-flight `take` reel (and any just-removed pieces still settling in
/// cargo) to finish after the beams stop, without sending a second `take` that would cancel it.
async fn finish_active_reel(
    client: &mut impl GhostClient,
    mut active: Option<ActiveReel>,
    awaiting: &mut Vec<AwaitingPiece>,
    last_cargo: &mut BTreeMap<String, f64>,
    pickup: &mut LivePickup<'_>,
    cut: &mut Cut,
    ctx: &mut ExecContext<'_>,
) -> Result<()> {
    let look = up_to(FINISH_REEL_LOOK, ctx.options.poll_interval);
    let mut patience = Patience::new(FINISH_REEL_LOOKS, look);
    let settle_look = up_to(FINISH_SETTLE_LOOK, ctx.options.poll_interval);
    if active.is_some() {
        loop {
            let events: &[&str] = &["prompt_opened", "object_removed"];
            let news = ctx
                .watch(client, events, look, "finishing in-cut reel")
                .await?;
            if !awaiting.is_empty()
                && news.as_ref().is_some_and(|ev| ev["event"].as_str() == Some("prompt_opened"))
            {
                cut.pieces_taken += settle_awaiting_cargo(
                    client,
                    awaiting,
                    last_cargo,
                    pickup.missed,
                    LIVE_CARGO_SETTLE,
                )
                .await;
                if let Some(reel) = active.as_mut()
                    && let Some(&qty) = last_cargo.get(&reel.type_name)
                {
                    reel.before_qty = reel.before_qty.max(qty);
                }
            }
            if let Some(full) =
                handle_full_hold_prompt(client, news.as_ref(), &mut active, last_cargo, cut).await
            {
                cut.hold_full = Some(full);
                return Ok(());
            }
            let Some(reel_ref) = active.as_ref() else {
                break;
            };
            let removed_here = news.as_ref().is_some_and(|ev| {
                ev["event"].as_str() == Some("object_removed")
                    && parse_id_string(&ev["payload"]["ball_id"]).as_deref()
                        == Some(reel_ref.ball_id.as_str())
            });
            let is_gone = if removed_here || reel_ref.gone_since.is_some() {
                true
            } else {
                match client.call("get_direction", json!({"ball_id": reel_ref.ball_id})).await {
                    Ok(_) => false,
                    Err(err) if err.to_string().contains("No object") => true,
                    Err(err) => return Err(err),
                }
            };
            if is_gone {
                if let Some(reel) = active.take() {
                    cut.piece_timings.push(PieceTiming {
                        ball_id: reel.ball_id.clone(),
                        distance_m: reel.distance_m,
                        gone_s: reel.started.elapsed().as_secs_f64(),
                    });
                    awaiting.push(AwaitingPiece {
                        ball_id: reel.ball_id,
                        type_name: reel.type_name,
                        gone_at: Instant::now(),
                    });
                }
                break;
            }
            if patience.lasts(look) {
                continue;
            }
            if !awaiting.is_empty() {
                cut.pieces_taken += settle_awaiting_cargo(
                    client,
                    awaiting,
                    last_cargo,
                    pickup.missed,
                    LIVE_CARGO_SETTLE,
                )
                .await;
                if let Some(reel) = active.as_mut()
                    && let Some(&qty) = last_cargo.get(&reel.type_name)
                {
                    reel.before_qty = reel.before_qty.max(qty);
                }
            }
            let Some(reel) = active.take() else {
                break;
            };
            let qty = count_cargo_qty(client, &reel.type_name).await.unwrap_or(reel.before_qty);
            let units = (qty - reel.before_qty).max(0.0);
            last_cargo.insert(reel.type_name, qty);
            if units > 0.0 {
                cut.pieces_taken += 1;
                pickup.missed.insert(
                    reel.ball_id,
                    "not enough cargo room for the rest of it".to_owned(),
                );
            } else {
                pickup.missed.insert(reel.ball_id, "it did not come".to_owned());
            }
            break;
        }
    }
    let mut settle_patience = Patience::new(FINISH_SETTLE_LOOKS, settle_look);
    while !awaiting.is_empty() {
        cut.pieces_taken += settle_awaiting_cargo(
            client,
            awaiting,
            last_cargo,
            pickup.missed,
            LIVE_CARGO_SETTLE,
        )
        .await;
        if awaiting.is_empty() || !settle_patience.lasts(settle_look) {
            break;
        }
        let _ = ctx
            .watch(client, &["prompt_opened"], settle_look, "settling in-cut reel cargo")
            .await?;
    }
    cut.pieces_taken += settle_awaiting_cargo(
        client,
        awaiting,
        last_cargo,
        pickup.missed,
        LIVE_CARGO_SETTLE,
    )
    .await;
    Ok(())
}

/// Waits for in-flight beat-mode `take` orders to finish after the beams stop.
async fn finish_beat_reels(
    client: &mut impl GhostClient,
    beat: &mut BeatPickup,
    missed: &mut BTreeMap<String, String>,
    cut: &mut Cut,
    ctx: &mut ExecContext<'_>,
) -> Result<()> {
    let look = up_to(FINISH_REEL_LOOK, ctx.options.poll_interval);
    let mut patience = Patience::new(FINISH_REEL_LOOKS, look);
    while !beat.is_idle() {
        let step = beat.next_tick_wait(ctx.options.poll_interval).min(look);
        let news = ctx
            .watch(
                client,
                &["prompt_opened", "object_removed"],
                step,
                "finishing in-cut beat reels",
            )
            .await?;
        if let Some(full) = beat.handle_full_hold_prompt(client, news.as_ref()).await {
            cut.hold_full = Some(full);
            return Ok(());
        }
        if let Some(ev) = news.as_ref()
            && ev["event"].as_str() == Some("object_removed")
            && let Some(id) = parse_id_string(&ev["payload"]["ball_id"])
        {
            beat.note_removed(&id);
        }
        let Ok(nearby) = client
            .call("list_nearby", json!({"distance": LIVE_TAKE_REACH_M + 50.0, "skip_category_ids": [2]}))
            .await
        else {
            if !patience.lasts(step) {
                break;
            }
            continue;
        };
        let objects = nearby["objects"].as_array().map(Vec::as_slice).unwrap_or(&[]);
        cut.pieces_taken += beat.update_arrivals(client, objects, missed).await;
        if !patience.lasts(step) {
            break;
        }
    }
    Ok(())
}

impl Beam<'_> {
    /// Where in space a point of the rock is.
    fn target(&self, aim: Vec3) -> Option<Vec3> {
        self.rock.map(|rock| add(rock.centre, aim))
    }

    fn any_lit(&self) -> bool {
        self.lit.iter().any(|&on| on)
    }

    fn ever_lit_count(&self) -> usize {
        self.ever_lit.iter().filter(|&&on| on).count()
    }

    fn capacitor_ok(&self) -> bool {
        self.snap.capacitor_capacity <= 0.0
            || self.snap.capacitor / self.snap.capacitor_capacity >= MIN_RELIGHT_CAP_RATIO
    }

    fn has_positive_solid(&self) -> bool {
        self.solid_by_ball.values().any(|&s| s > 0)
    }

    fn record_rock_solid(&mut self, ball_id: &str, solid: u64, now: Instant) {
        self.initial_solid_by_ball
            .entry(ball_id.to_owned())
            .or_insert(solid);
        if solid == 0 {
            self.empty_leftovers.insert(ball_id.to_owned());
        } else {
            self.ever_positive_solid = true;
        }
        match self.solid_by_ball.get(ball_id).copied() {
            None => {
                self.solid_by_ball.insert(ball_id.to_owned(), solid);
                if solid > 0 && self.last_block_at.is_none() {
                    self.last_block_at = Some(now);
                }
            }
            Some(prev) if solid < prev => {
                self.solid_by_ball.insert(ball_id.to_owned(), solid);
                self.blocks_broken = true;
                self.last_block_at = Some(now);
                self.aim_hit_solid = true;
                self.stall_relights = 0;
            }
            Some(prev) if solid != prev => {
                self.solid_by_ball.insert(ball_id.to_owned(), solid);
            }
            Some(_) => {}
        }
    }

    async fn poll_rock_solid(&mut self, client: &mut impl GhostClient, ball_id: &str) {
        match read_rock_solid(client, ball_id).await {
            RockSolid::Solid(solid) => {
                self.record_rock_solid(ball_id, solid, Instant::now());
            }
            RockSolid::Unanalyzed => {
                self.unanalyzed_rocks.insert(ball_id.to_owned());
            }
            RockSolid::NotARock => {}
            RockSolid::Unsupported if self.solid_by_ball.is_empty() => {
                self.rock_analysis_supported = false;
            }
            RockSolid::Unsupported => {}
        }
    }

    async fn read_beam_states(
        &self,
        client: &mut impl GhostClient,
        indices: &[usize],
    ) -> Vec<(usize, Value)> {
        let mut states = Vec::with_capacity(indices.len());
        if indices.len() == 1 {
            let idx = indices[0];
            let state = client
                .call("get_beam_state", json!({"module_id": self.lasers[idx]}))
                .await
                .unwrap_or_default();
            states.push((idx, state));
            return states;
        }
        for chunk in indices.chunks(MAX_BATCH_CALLS) {
            let asks: Vec<(&str, Value)> = chunk
                .iter()
                .map(|&idx| ("get_beam_state", json!({"module_id": self.lasers[idx]})))
                .collect();
            match client.call_batch(&asks).await {
                Ok(replies) => {
                    for (&idx, reply) in chunk.iter().zip(replies) {
                        states.push((idx, reply.unwrap_or_default()));
                    }
                }
                Err(_) => {
                    for &idx in chunk {
                        let state = client
                            .call("get_beam_state", json!({"module_id": self.lasers[idx]}))
                            .await
                            .unwrap_or_default();
                        states.push((idx, state));
                    }
                }
            }
        }
        states
    }

    /// Waits until `get_beam_state` reports `!firing && !stopping` across all lasers (bounded to
    /// 60 s at 1 s polls, checking danger/signals while waiting) before sending `start_mining`.
    async fn wait_until_dark(
        &mut self,
        client: &mut impl GhostClient,
        ctx: &mut ExecContext<'_>,
    ) -> Result<bool> {
        let all_indices: Vec<usize> = (0..self.lasers.len()).collect();
        let look = up_to(STOP_DARK_LOOK, ctx.options.poll_interval);
        let mut patience = Patience::new(STOP_DARK_LOOKS, look);
        loop {
            let states = self.read_beam_states(client, &all_indices).await;
            let still_busy = states
                .iter()
                .any(|(_, state)| state["firing"] == true || state["stopping"] == true);
            if !still_busy {
                return Ok(true);
            }
            self.check_danger(client, ctx, true).await?;
            if !patience.wait(client, &[], look).await {
                return Ok(false);
            }
            self.check_danger(client, ctx, true).await?;
        }
    }

    async fn stop_one(&mut self, client: &mut impl GhostClient, idx: usize) {
        if self.lit[idx] {
            let _ = client.call("stop_mining", json!({"module_id": self.lasers[idx]})).await;
            self.lit[idx] = false;
            self.lit_since[idx] = None;
        }
    }

    /// Stops every lit laser sequentially on `client` (used for non-escape errors or when no outer
    /// session owns deferred cleanup).
    async fn stop_all_urgent(&mut self, client: &mut impl GhostClient) {
        for idx in 0..self.lasers.len() {
            self.stop_one(client, idx).await;
        }
    }

    /// Handles lit lasers when an error aborts a cut.
    ///
    /// On a danger break-off (`Interrupted`) inside a session with `auto_escape` on a multi-laser
    /// ship, defers `stop_mining` to `ctx.options.pending_beam_stops` so the escape's first order
    /// goes out immediately instead of queueing behind sequential 3 s `stop_mining` settle windows
    /// in the game client's single command worker. Single-laser fits stop their one beam as before,
    /// and non-escape errors (or bare calls outside a session) stop every lit laser right away.
    async fn stop_or_defer_for_escape(
        &mut self,
        client: &mut impl GhostClient,
        ctx: &ExecContext<'_>,
        is_interrupted: bool,
    ) {
        if is_interrupted && ctx.options.defer_beam_stops_on_escape && self.lasers.len() > 1 {
            let mut deferred = Vec::new();
            for idx in 0..self.lasers.len() {
                if self.lit[idx] {
                    deferred.push(self.lasers[idx].clone());
                    self.lit[idx] = false;
                    self.lit_since[idx] = None;
                }
            }
            ctx.options.defer_beam_stops(deferred);
        } else {
            self.stop_all_urgent(client).await;
        }
    }

    /// Stops every lit laser at a normal cut finish, checking danger/signals between sequential
    /// stops and after stopping.
    async fn stop_all_normal(
        &mut self,
        client: &mut impl GhostClient,
        ctx: &mut ExecContext<'_>,
    ) -> Result<()> {
        let lit_indices: Vec<usize> = (0..self.lasers.len()).filter(|&i| self.lit[i]).collect();
        if lit_indices.is_empty() {
            return Ok(());
        }
        if lit_indices.len() == 1 {
            self.stop_one(client, lit_indices[0]).await;
            return Ok(());
        }
        for (pos, idx) in lit_indices.into_iter().enumerate() {
            if pos > 0 {
                self.check_danger(client, ctx, true).await?;
            }
            self.stop_one(client, idx).await;
        }
        self.check_danger(client, ctx, true).await?;
        Ok(())
    }

    /// Whether the beam hits nothing, or something in front of the asteroid or behind it. The far side of
    /// its other rocks is at most two radii away, and the ship moves between two reads.
    fn misses(&self, state: &Value) -> bool {
        let seen = self.rock.zip(self.snap.position).zip(state["reach"].as_f64());
        let elsewhere = seen.is_some_and(|((rock, ship), reach)| {
            (reach - norm(sub(rock.centre, ship))).abs() > 3.0 * rock.radius_m
        });
        elsewhere || state["hitting"] == false
    }

    fn refuse_manual_turret_busy(&mut self, module_id: &Value, ctx: &ExecContext<'_>) {
        let wanted_id = parse_id_string(module_id);
        if let Some(idx) = self.lasers.iter().position(|laser| {
            laser == module_id || (wanted_id.is_some() && parse_id_string(laser) == wanted_id)
        })
            && !self.refused[idx]
        {
            self.refused[idx] = true;
            self.lit[idx] = false;
            self.lit_since[idx] = None;
            self.next_retry[idx] = None;
            ctx.options.log_decision(
                "harvest_laser_refused",
                json!({"module_id": self.lasers[idx], "error": "ManualTurretBusy"}),
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn hold(
        &mut self,
        client: &mut impl GhostClient,
        length: Duration,
        mut pickup: Option<&mut LivePickup<'_>>,
        active_reel: &mut Option<ActiveReel>,
        awaiting: &mut Vec<AwaitingPiece>,
        last_cargo: &mut BTreeMap<String, f64>,
        ctx: &mut ExecContext<'_>,
    ) -> Result<Cut> {
        let options = ctx.options;
        let started = Instant::now();
        let looks = length.as_secs().div_ceil(2).clamp(1, options.max_flight_polls.max(1) as u64);
        let poll = options.poll_interval;
        let mut patience = Patience::new(looks as usize, up_to(Duration::from_secs(2), poll));
        let mut searched = Duration::ZERO;
        let mut cut = Cut::default();
        let mut refused: Option<String> = None;
        loop {
            let ends = length + searched + self.paused;
            let left = ends.saturating_sub(started.elapsed());
            let beat_wait = pickup
                .as_deref()
                .and_then(|p| p.beat.as_deref())
                .filter(|b| b.has_active_work())
                .map(|b| b.next_tick_wait(poll));
            let reel_busy = active_reel.is_some() || !awaiting.is_empty() || beat_wait.is_some();
            let mut tick_wait = if poll.is_zero() { Duration::ZERO } else { ctx.look_due().min(poll) };
            if active_reel.is_some() || !awaiting.is_empty() {
                tick_wait = tick_wait.min(LIVE_REEL_LOOK);
            }
            if let Some(wait) = beat_wait {
                tick_wait = tick_wait.min(wait);
            }
            let events: &[&str] = if reel_busy {
                &["prompt_opened", "object_removed", "beam_failed", "beam_hit_changed", "module_empty"]
            } else {
                &["beam_failed", "beam_hit_changed", "module_empty"]
            };
            let Some(event) = patience.wait_event(client, events, left.min(tick_wait)).await else {
                break;
            };
            if !awaiting.is_empty()
                && event.as_ref().is_some_and(|ev| ev["event"].as_str() == Some("prompt_opened"))
                && let Some(pick) = pickup.as_deref_mut()
            {
                cut.pieces_taken += settle_awaiting_cargo(
                    client,
                    awaiting,
                    last_cargo,
                    pick.missed,
                    LIVE_CARGO_SETTLE,
                )
                .await;
                if let Some(reel) = active_reel.as_mut()
                    && let Some(&qty) = last_cargo.get(&reel.type_name)
                {
                    reel.before_qty = reel.before_qty.max(qty);
                }
            }
            if let Some(full) =
                handle_full_hold_prompt(client, event.as_ref(), active_reel, last_cargo, &mut cut).await
            {
                cut.hold_full = Some(full);
                break;
            }
            if active_reel.is_none()
                && let Some(pick) = pickup.as_deref()
                && let Some(beat) = pick.beat.as_deref()
                && let Some(full) = beat.handle_full_hold_prompt(client, event.as_ref()).await
            {
                cut.hold_full = Some(full);
                break;
            }
            if started.elapsed() >= ends {
                break;
            }
            // React immediately to `object_removed` for the active piece without waiting for the next poll.
            if let Some(ev) = event.as_ref()
                && ev["event"].as_str() == Some("object_removed")
            {
                let removed_id = parse_id_string(&ev["payload"]["ball_id"]);
                let mut handled = false;
                if let Some(id) = removed_id.as_deref() {
                    if let Some(pick) = pickup.as_deref_mut()
                        && let Some(beat) = pick.beat.as_deref_mut()
                        && beat.note_removed(id)
                    {
                        handled = true;
                    }
                    if active_reel.as_ref().is_some_and(|r| r.ball_id == id)
                        && let Some(reel) = active_reel.take()
                    {
                        cut.piece_timings.push(PieceTiming {
                            ball_id: reel.ball_id.clone(),
                            distance_m: reel.distance_m,
                            gone_s: reel.started.elapsed().as_secs_f64(),
                        });
                        awaiting.push(AwaitingPiece {
                            ball_id: reel.ball_id,
                            type_name: reel.type_name,
                            gone_at: Instant::now(),
                        });
                        handled = true;
                    }
                }
                if handled
                    && let Some(pick) = pickup.as_deref_mut()
                    && !self
                        .step_live_pickup(
                            client,
                            pick,
                            active_reel,
                            awaiting,
                            last_cargo,
                            &mut cut,
                            options,
                        )
                        .await?
                {
                    break;
                }
                continue;
            }
            // Between two looks at the ship only the piece on its way is looked at.
            if event.is_none() && reel_busy && !ctx.look_due().is_zero() {
                if let Some(pick) = pickup.as_deref_mut()
                    && !self
                        .step_live_pickup(
                            client,
                            pick,
                            active_reel,
                            awaiting,
                            last_cargo,
                            &mut cut,
                            options,
                        )
                        .await?
                {
                    break;
                }
                continue;
            }
            refused = event.as_ref().and_then(not_activated).or(refused);
            if let Some(module_id) = event.as_ref().and_then(manual_turret_busy_module) {
                self.refuse_manual_turret_busy(&module_id, ctx);
            }
            while let Ok(Some(queued)) = client.wait_event(&["beam_failed"], Duration::ZERO).await {
                if let Some(module_id) = manual_turret_busy_module(&queued) {
                    self.refuse_manual_turret_busy(&module_id, ctx);
                } else if refused.is_none() {
                    refused = not_activated(&queued);
                }
            }
            let look = self.look(client, None, ctx).await?;
            // A beam that the game would not activate has cut nothing, which says nothing about the rock.
            if !look.any_firing && !cut.hit && cut.pieces_taken == 0
                && let Some(why) = &refused
            {
                bail!("beam_failed: {why}");
            }
            if !look.hot_lit.is_empty() {
                let now = Instant::now();
                for hot in look.hot_lit {
                    if self.lit[hot.idx] {
                        self.stop_one(client, hot.idx).await;
                    }
                    self.heat_rested[hot.idx] = true;
                    self.heat_rests += 1;
                    let wait = if hot.release_in_s > 0.0 {
                        Duration::from_secs_f64((hot.release_in_s + 1.0).min(120.0))
                    } else {
                        LASER_HEAT_COOL_WAIT
                    };
                    self.next_retry[hot.idx] = Some(now + up_to(wait, poll));
                    ctx.options.log_decision(
                        "harvest_laser_heat_rest",
                        json!({
                            "module_id": self.lasers[hot.idx],
                            "heat_level": hot.heat_level,
                            "overheated": hot.overheated,
                            "coolant_dry": hot.coolant_dry,
                            "wait_s": (wait.as_secs_f64() * 10.0).round() / 10.0,
                        }),
                    );
                }
            }
            if !look.dark_lit.is_empty() {
                let now = Instant::now();
                for idx in look.dark_lit {
                    self.lit[idx] = false;
                    self.lit_since[idx] = None;
                    if !self.refused[idx] && self.next_retry[idx].is_none() {
                        self.next_retry[idx] = Some(now + RETRY_COOLDOWN);
                    }
                }
            }
            if !self.any_lit() {
                let earliest_cool = self
                    .heat_rested
                    .iter()
                    .enumerate()
                    .filter(|&(_, &resting)| resting)
                    .filter_map(|(i, _)| self.next_retry[i])
                    .min();
                let Some(retry_at) = earliest_cool else {
                    break;
                };
                let left_now = ends.saturating_sub(started.elapsed());
                if left_now.is_zero() {
                    break;
                }
                let cool_wait = retry_at.saturating_duration_since(Instant::now()).min(left_now);
                if !cool_wait.is_zero() {
                    let _ = ctx
                        .watch(client, &[], cool_wait, "resting overheated mining laser")
                        .await?;
                }
                if let Some(pick) = pickup.as_deref_mut()
                    && !self
                        .step_live_pickup(
                            client,
                            pick,
                            active_reel,
                            awaiting,
                            last_cargo,
                            &mut cut,
                            options,
                        )
                        .await?
                {
                    break;
                }
                self.relight_dark(client, ctx).await?;
                if self.any_lit() {
                    let now = Instant::now();
                    self.last_block_at = Some(now);
                    self.aim_since = now;
                    continue;
                }
                break;
            }
            if !self.spares_ships(client, ctx).await? {
                break;
            }
            if self.lasers.len() > 1 {
                self.relight_dark(client, ctx).await?;
            }
            if !look.all_miss {
                cut.hit |= look.any_hitting;
                if self.has_positive_solid()
                    && self
                        .last_block_at
                        .is_some_and(|at| at.elapsed() >= STALL_RELIGHT_AFTER)
                    && self.aim_since.elapsed() >= MIN_AIM_HOLD
                {
                    let since = Instant::now();
                    if !self.relight_on_fresh_point(client, ctx).await? {
                        break;
                    }
                    searched += since.elapsed();
                    continue;
                }
                if let Some(pick) = pickup.as_deref_mut()
                    && !self
                        .step_live_pickup(
                            client,
                            pick,
                            active_reel,
                            awaiting,
                            last_cargo,
                            &mut cut,
                            options,
                        )
                        .await?
                {
                    break;
                }
                continue;
            }
            // Hold a working aim on a composite rock for at least 10 s before re-aiming, unless
            // the beam is hitting a 0-block leftover (which must move immediately).
            if self.has_positive_solid()
                && self.aim_hit_solid
                && !look.hit_empty_leftover
                && self.aim_since.elapsed() < MIN_AIM_HOLD
            {
                if let Some(pick) = pickup.as_deref_mut()
                    && !self
                        .step_live_pickup(
                            client,
                            pick,
                            active_reel,
                            awaiting,
                            last_cargo,
                            &mut cut,
                            options,
                        )
                        .await?
                {
                    break;
                }
                continue;
            }
            // Among crumbs the search takes longer than the cutting.
            if searched >= length {
                break;
            }
            let since = Instant::now();
            if !self.find_rock(client, ctx).await? {
                cut.used_up = self.blocked_by.is_none();
                break;
            }
            cut.hit = true;
            searched += since.elapsed();
        }
        cut.seconds = started.elapsed().saturating_sub(self.paused).as_secs_f64();
        cut.moves = self.moves;
        Ok(cut)
    }

    /// Advances one non-blocking pickup tick while the beams stay lit: tracks an in-flight `take`
    /// reel without cancelling it, settles cargo for already-removed pieces, and immediately starts
    /// the next nearest wanted loose piece within 2.4 km. Returns `Ok(false)` if the hold filled
    /// and cutting should stop.
    #[allow(clippy::too_many_arguments)]
    async fn step_live_pickup(
        &self,
        client: &mut impl GhostClient,
        pickup: &mut LivePickup<'_>,
        active_reel: &mut Option<ActiveReel>,
        awaiting: &mut Vec<AwaitingPiece>,
        last_cargo: &mut BTreeMap<String, f64>,
        cut: &mut Cut,
        options: &RunOptions,
    ) -> Result<bool> {
        pickup.next_rock.choose(client, options).await;
        cut.pieces_taken += settle_awaiting_cargo(
            client,
            awaiting,
            last_cargo,
            pickup.missed,
            LIVE_CARGO_SETTLE,
        )
        .await;
        if let Some(reel) = active_reel.as_mut()
            && let Some(&qty) = last_cargo.get(&reel.type_name)
        {
            reel.before_qty = reel.before_qty.max(qty);
        }
        let Ok(nearby) = client
            .call("list_nearby", json!({"distance": LIVE_TAKE_REACH_M + 50.0, "skip_category_ids": [2]}))
            .await
        else {
            return Ok(true);
        };
        let objects = nearby["objects"].as_array().map(Vec::as_slice).unwrap_or(&[]);

        if let Some(beat) = pickup.beat.as_deref_mut()
            && beat.has_active_work()
        {
            cut.pieces_taken += beat.update_arrivals(client, objects, pickup.missed).await;
            if beat.is_waiting_for_reel() {
                if !beat.is_idle() {
                    return Ok(true);
                }
            } else {
                if beat.order_due() {
                    let mut ranked: Vec<(u8, f64, f64, String, String)> = Vec::new();
                    for object in objects {
                        let Some(id) = parse_id_string(&object["ball_id"]) else {
                            continue;
                        };
                        if id == self.ball_id || pickup.missed.contains_key(&id) {
                            continue;
                        }
                        let dist = object["distance"].as_f64().unwrap_or(f64::INFINITY);
                        if dist > LIVE_TAKE_REACH_M {
                            continue;
                        }
                        let Some(name) = object["type_name"].as_str() else {
                            continue;
                        };
                        let (rank, worth) = if let Some(&w) = pickup.yields.get(name) {
                            (0u8, w)
                        } else if ghost_world::chemistry::is_known_regolith(name) {
                            (1u8, 0.0)
                        } else {
                            continue;
                        };
                        ranked.push((rank, worth, dist, id, name.to_owned()));
                    }
                    ranked.sort_by(|a, b| {
                        a.0.cmp(&b.0)
                            .then_with(|| b.1.total_cmp(&a.1))
                            .then_with(|| a.2.total_cmp(&b.2))
                    });
                    let dist_by_id: BTreeMap<String, f64> =
                        ranked.iter().map(|(_, _, dist, id, _)| (id.clone(), *dist)).collect();
                    let candidates: Vec<(String, String)> =
                        ranked.into_iter().map(|(_, _, _, id, name)| (id, name)).collect();
                    if let Some((piece_id, type_name)) = beat.pick_next(&candidates) {
                        let dist_m = dist_by_id.get(&piece_id).copied().unwrap_or(0.0);
                        match beat
                            .order_take(client, piece_id, type_name, dist_m, pickup.missed)
                            .await
                        {
                            BeatTake::Sent => cut.take_orders += 1,
                            BeatTake::Missed => {}
                            BeatTake::HoldFull(why) => {
                                cut.hold_full = Some(why);
                                return Ok(false);
                            }
                        }
                    }
                }
                return Ok(true);
            }
        }

        if let Some(reel) = active_reel.as_mut() {
            let still_outside = objects
                .iter()
                .any(|o| parse_id_string(&o["ball_id"]).as_deref() == Some(reel.ball_id.as_str()));
            if still_outside {
                if reel.started.elapsed() < LIVE_REEL_TIMEOUT {
                    return Ok(true);
                }
                let qty = count_cargo_qty(client, &reel.type_name).await.unwrap_or(reel.before_qty);
                let units = (qty - reel.before_qty).max(0.0);
                last_cargo.insert(reel.type_name.clone(), qty);
                if units > 0.0 {
                    cut.pieces_taken += 1;
                    pickup.missed.insert(
                        reel.ball_id.clone(),
                        "not enough cargo room for the rest of it".to_owned(),
                    );
                } else {
                    pickup.missed.insert(reel.ball_id.clone(), "it did not come".to_owned());
                }
                *active_reel = None;
            } else if let Some(reel) = active_reel.take() {
                cut.piece_timings.push(PieceTiming {
                    ball_id: reel.ball_id.clone(),
                    distance_m: reel.distance_m,
                    gone_s: reel.started.elapsed().as_secs_f64(),
                });
                awaiting.push(AwaitingPiece {
                    ball_id: reel.ball_id,
                    type_name: reel.type_name,
                    gone_at: Instant::now(),
                });
            }
        }

        if active_reel.is_none() {
            let mut best: Option<(u8, f64, String, String)> = None;
            for object in objects {
                let Some(id) = parse_id_string(&object["ball_id"]) else {
                    continue;
                };
                if id == self.ball_id
                    || pickup.missed.contains_key(&id)
                    || awaiting.iter().any(|p| p.ball_id == id)
                {
                    continue;
                }
                let dist = object["distance"].as_f64().unwrap_or(f64::INFINITY);
                if dist > LIVE_TAKE_REACH_M {
                    continue;
                }
                let Some(name) = object["type_name"].as_str() else {
                    continue;
                };
                let rank = if pickup.yields.contains_key(name) {
                    0u8
                } else if ghost_world::chemistry::is_known_regolith(name) {
                    1u8
                } else {
                    continue;
                };
                let better = best
                    .as_ref()
                    .is_none_or(|cur| rank < cur.0 || (rank == cur.0 && dist < cur.1));
                if better {
                    best = Some((rank, dist, id, name.to_owned()));
                }
            }
            if let Some((_, distance_m, piece_id, type_name)) = best {
                let before_qty = if let Some(&qty) = last_cargo.get(&type_name) {
                    qty
                } else {
                    let Ok(qty) = count_cargo_qty(client, &type_name).await else {
                        return Ok(true);
                    };
                    last_cargo.insert(type_name.clone(), qty);
                    qty
                };
                // Forget stale prompt boxes opened before our take starts (as pickup::reel_in does).
                let _ = client.wait_event(&[], Duration::ZERO).await;
                match client.call("take", json!({"ball_id": &piece_id})).await {
                    Ok(_) => {
                        cut.take_orders += 1;
                        *active_reel = Some(ActiveReel {
                            ball_id: piece_id,
                            type_name,
                            before_qty,
                            distance_m,
                            started: Instant::now(),
                            gone_since: None,
                        });
                    }
                    Err(err) => {
                        let why = format!("{err:#}");
                        if is_full_hold_error(&why) {
                            cut.hold_full = Some(why);
                            return Ok(false);
                        }
                        pickup.missed.insert(piece_id, why);
                    }
                }
            }
        }
        Ok(true)
    }

    /// Waits until no ship is near the line of the beam, which is off. False when one stays there.
    async fn has_free_line(&mut self, client: &mut impl GhostClient, ctx: &mut ExecContext<'_>) -> Result<bool> {
        let look = up_to(SHIP_LOOK, ctx.options.poll_interval);
        let mut patience = Patience::new(SHIP_LOOKS, look);
        let mut blocked = None;
        while let Some(who) = near_the_beam(client, &self.snap, self.target(self.aim)).await {
            self.stop_all_urgent(client).await;
            if let Some(log) = &ctx.options.log {
                blocked.get_or_insert_with(|| crate::telemetry::Interval::new(log, crate::telemetry::Wait::AnotherAsset,
                    json!({"until":"beam_line_clear","timeout_ms":look.as_millis()*SHIP_LOOKS as u128})));
            }
            if !patience.wait(client, &[], look).await {
                self.blocked_by = Some(who);
                return Ok(false);
            }
            self.look(client, None, ctx).await?;
        }
        Ok(true)
    }

    /// Interrupts every beam while a ship is near its line, of which each look at the company tells anew.
    /// False when one stays there.
    async fn spares_ships(&mut self, client: &mut impl GhostClient, ctx: &mut ExecContext<'_>) -> Result<bool> {
        if std::mem::replace(&mut self.is_checked, true)
            || near_the_beam(client, &self.snap, self.target(self.aim)).await.is_none()
        {
            return Ok(true);
        }
        let since = Instant::now();
        self.stop_all_urgent(client).await;
        let is_free = self.has_free_line(client, ctx).await?;
        let resumed = if is_free {
            self.turn_on(client, ctx).await?
        } else {
            false
        };
        self.paused += since.elapsed();
        Ok(resumed)
    }

    /// Moves all lit beams together when they hit nothing until rock is found again. False when no aim hits,
    /// and when ships near the line keep it from finding out.
    async fn find_rock(
        &mut self,
        client: &mut impl GhostClient,
        ctx: &mut ExecContext<'_>,
    ) -> Result<bool> {
        let options = ctx.options;
        let seen = self.rock.zip(self.snap.position);
        let around = seen.map_or_else(Vec::new, |(rock, ship)| rock.aims_around(self.aim, ship));
        let in_place = if around.is_empty() { LOOKS_IN_PLACE } else { 1 };
        let mut in_the_way = None;
        for aim in std::iter::repeat_n(self.aim, in_place).chain(around) {
            if aim != self.aim {
                let (Some(from), Some(to)) = (self.target(self.aim), self.target(aim)) else {
                    break;
                };
                let zones = &options.overlay.avoid_zones;
                let id = self.ball_id;
                let swing = certify_aim_mining_live(client, &self.snap, id, from, to, zones).await;
                let is_refused = ensure_certified("harvest", swing).is_err();
                let near = near_the_beam(client, &self.snap, Some(to)).await;
                if is_refused || near.is_some() {
                    in_the_way = near.or(in_the_way);
                    continue;
                }
                let lit_now: Vec<usize> = (0..self.lasers.len()).filter(|&i| self.lit[i]).collect();
                let mut moved = 0usize;
                for idx in lit_now {
                    let point = json!({"module_id": self.lasers[idx], "x": aim[0], "y": aim[1], "z": aim[2]});
                    if client.call("aim_mining", point).await.is_ok() {
                        moved += 1;
                    } else if self.lasers.len() > 1 {
                        self.lit[idx] = false;
                        self.lit_since[idx] = None;
                        self.next_retry[idx] = Some(Instant::now() + RETRY_COOLDOWN);
                    }
                }
                if moved == 0 {
                    // The game has dropped the beam(s), which the next look shows.
                    return Ok(true);
                }
                self.aim = aim;
                self.moves += 1;
            }
            // What the beam crosses on its way says nothing about the aim, so no event ends this wait.
            wait_for(client, &[], up_to(SETTLES, options.poll_interval)).await;
            let look = self.look(client, None, ctx).await?;
            if !look.any_firing {
                return Ok(true);
            }
            if !look.all_miss {
                if let Some((rock, face)) = self.rock.zip(self.target(self.aim)) {
                    options.faces.keep(rock, face);
                }
                self.aim_since = Instant::now();
                self.aim_hit_solid = look.hitting_positive_solid;
                return Ok(true);
            }
        }
        self.blocked_by = in_the_way;
        Ok(false)
    }

    /// Lets go of all lit beams after 20 s without a new block breaking (`get_rock_analysis.solid`)
    /// and relights on a fresh solid aim point. Returns `Ok(false)` once `MAX_STALL_RELIGHTS` pass
    /// without progress or no safe fresh point remains.
    async fn relight_on_fresh_point(
        &mut self,
        client: &mut impl GhostClient,
        ctx: &mut ExecContext<'_>,
    ) -> Result<bool> {
        if self.stall_relights >= MAX_STALL_RELIGHTS {
            return Ok(false);
        }
        self.tried_aims.push(self.aim);
        self.stop_all_normal(client, ctx).await?;
        if !self.wait_until_dark(client, ctx).await? {
            return Ok(false);
        }

        let options = ctx.options;
        let seen = self.rock.zip(self.snap.position);
        let around = seen.map_or_else(Vec::new, |(rock, ship)| rock.aims_around(self.aim, ship));
        let zones = &options.overlay.avoid_zones;
        let mut chosen = None;
        let mut fallback = None;
        for candidate in around {
            let Some(to) = self.target(candidate) else {
                break;
            };
            let start = certify_start_mining_live(client, &self.snap, self.ball_id, Some(to), zones).await;
            if ensure_certified("harvest", start).is_err()
                || near_the_beam(client, &self.snap, Some(to)).await.is_some()
            {
                continue;
            }
            let fresh = self
                .tried_aims
                .iter()
                .all(|prev| norm(sub(candidate, *prev)) > 10.0);
            if fresh {
                chosen = Some(candidate);
                break;
            }
            if fallback.is_none() {
                fallback = Some(candidate);
            }
        }
        if let Some(next_aim) = chosen.or(fallback) {
            self.aim = next_aim;
            self.moves += 1;
            if let Some((rock, face)) = self.rock.zip(self.target(self.aim)) {
                options.faces.keep(rock, face);
            }
        }
        self.stall_relights += 1;
        let relit = self.turn_on(client, ctx).await?;
        let now = Instant::now();
        self.aim_since = now;
        self.aim_hit_solid = false;
        self.last_block_at = Some(now);
        Ok(relit)
    }

    /// Relights dark lasers during a cut once off cooldown/heat-rest and with healthy capacitor.
    async fn relight_dark(&mut self, client: &mut impl GhostClient, ctx: &mut ExecContext<'_>) -> Result<()> {
        let any_heat_rested = self.heat_rested.iter().any(|&r| r);
        if self.lasers.len() <= 1 && !any_heat_rested {
            return Ok(());
        }
        let now = Instant::now();
        let due_active_check = self.lasers.len() > 1
            && self
                .last_active_check
                .is_none_or(|t| now.saturating_duration_since(t) >= ACTIVE_CHECK_INTERVAL)
            && self
                .lit_since
                .iter()
                .enumerate()
                .any(|(i, t)| self.lit[i] && t.is_some_and(|at| now.saturating_duration_since(at) >= ACTIVE_SETTLE));
        if due_active_check {
            self.last_active_check = Some(now);
            if let Ok(mods) = client.call("list_modules", json!({})).await
                && let Some(arr) = mods["modules"].as_array()
            {
                let dropped: Vec<usize> = (0..self.lasers.len())
                    .filter(|&i| {
                        self.lit[i]
                            && self.lit_since[i]
                                .is_some_and(|at| now.saturating_duration_since(at) >= ACTIVE_SETTLE)
                            && arr.iter().any(|m| {
                                m["module_id"] == self.lasers[i] && m.get("active") == Some(&json!(false))
                            })
                    })
                    .collect();
                for idx in dropped {
                    self.stop_one(client, idx).await;
                    self.next_retry[idx] = Some(now + RETRY_COOLDOWN);
                }
            }
        }

        let candidates: Vec<usize> = (0..self.lasers.len())
            .filter(|&i| {
                !self.lit[i]
                    && !self.refused[i]
                    && self.next_retry[i].is_none_or(|at| at <= now)
            })
            .collect();
        if candidates.is_empty() || !self.capacitor_ok() {
            return Ok(());
        }

        let cooling = self.cooling_set(client).await;
        let [x, y, z] = self.aim;
        let mut attempted = 0usize;
        for idx in candidates {
            if cooling.contains(&idx) {
                continue;
            }
            if attempted > 0 {
                self.check_danger(client, ctx, true).await?;
            }
            attempted += 1;
            let on = json!({"module_id": self.lasers[idx], "ball_id": self.ball_id, "x": x, "y": y, "z": z});
            match client.call("start_mining", on).await {
                Ok(_) => {
                    self.lit[idx] = true;
                    self.ever_lit[idx] = true;
                    self.heat_rested[idx] = false;
                    self.lit_since[idx] = Some(now);
                    self.next_retry[idx] = None;
                }
                Err(err) => {
                    let why = format!("{err:#}").to_ascii_lowercase();
                    if is_rock_vanished(&why) || is_shield_sealed(&why) {
                        break;
                    }
                    if is_transient_laser_error(&why) {
                        if why.contains("active") {
                            let _ = client.call("stop_mining", json!({"module_id": self.lasers[idx]})).await;
                        }
                        self.next_retry[idx] = Some(now + retry_backoff(&why));
                    } else {
                        self.refused[idx] = true;
                        ctx.options.log_decision(
                            "harvest_laser_refused",
                            json!({"module_id": self.lasers[idx], "error": format!("{err:#}")}),
                        );
                    }
                }
            }
        }
        if attempted > 1 {
            self.check_danger(client, ctx, true).await?;
        }
        Ok(())
    }

    /// Turns on every ready laser on the shared aim point. Returns `Ok(true)` once at least one laser
    /// lights (skipping any individual laser that is cooling, too hot, or refused without stopping the
    /// others). Returns `Ok(false)` when the target rock vanished before cutting started.
    async fn turn_on(
        &mut self,
        client: &mut impl GhostClient,
        ctx: &mut ExecContext<'_>,
    ) -> Result<bool> {
        let poll = ctx.options.poll_interval;
        let mut patience = Patience::new(3, poll.min(Duration::from_secs(3)));
        let [x, y, z] = self.aim;
        let mut refused_err = None;
        loop {
            let cooling = self.cooling_set(client).await;
            let now = Instant::now();
            let mut attempted = 0usize;
            for idx in 0..self.lasers.len() {
                if self.lit[idx] || self.refused[idx] || cooling.contains(&idx) {
                    continue;
                }
                if attempted > 0 {
                    self.check_danger(client, ctx, true).await?;
                }
                attempted += 1;
                let on = json!({"module_id": self.lasers[idx], "ball_id": self.ball_id, "x": x, "y": y, "z": z});
                match client.call("start_mining", on).await {
                    Ok(_) => {
                        self.lit[idx] = true;
                        self.ever_lit[idx] = true;
                        self.lit_since[idx] = Some(now);
                        self.next_retry[idx] = None;
                    }
                    Err(err) => {
                        let why = format!("{err:#}").to_ascii_lowercase();
                        if is_rock_vanished(&why) {
                            self.stop_all_urgent(client).await;
                            return Ok(false);
                        }
                        if is_shield_sealed(&why) {
                            self.stop_all_urgent(client).await;
                            return Err(err).context("start_mining failed");
                        }
                        if is_transient_laser_error(&why) {
                            if why.contains("active") {
                                let _ = client.call("stop_mining", json!({"module_id": self.lasers[idx]})).await;
                            }
                            self.next_retry[idx] = Some(now + retry_backoff(&why));
                            refused_err = Some(err);
                        } else {
                            self.refused[idx] = true;
                            ctx.options.log_decision(
                                "harvest_laser_refused",
                                json!({"module_id": self.lasers[idx], "error": format!("{err:#}")}),
                            );
                            refused_err = Some(err);
                        }
                    }
                }
            }
            if attempted > 1 {
                self.check_danger(client, ctx, true).await?;
            }
            if self.any_lit() {
                self.aim_since = Instant::now();
                return Ok(true);
            }
            if self.refused.iter().all(|&r| r) {
                let err = refused_err.unwrap_or_else(|| anyhow!("all lasers refused"));
                return Err(err).context("start_mining failed");
            }
            let _cooldown = ctx.options.log.as_ref().map(|log| crate::telemetry::Interval::new(
                log, crate::telemetry::Wait::Cooldown, json!({"until":"laser_ready","retry":refused_err.is_some()})
            ));
            // No event tells when the laser is ready.
            if !patience.wait(client, &[], SOON.min(poll)).await {
                let err = refused_err.unwrap_or_else(|| anyhow!("the laser stays on cooldown"));
                return Err(err).context("start_mining failed");
            }
            if let Err(err) = check_signals(client, ctx.options, &ctx.limits, "harvest", false).await {
                self.stop_or_defer_for_escape(client, ctx, err.is::<Interrupted>()).await;
                return Err(err);
            }
        }
    }

    async fn cooling_set(&self, client: &mut impl GhostClient) -> HashSet<usize> {
        let abilities = client.call("list_abilities", json!({})).await.unwrap_or_default();
        let mut out = HashSet::new();
        for module in abilities["modules"].as_array().into_iter().flatten() {
            if module["cooldown"] != true {
                continue;
            }
            for (idx, laser) in self.lasers.iter().enumerate() {
                if module["module_id"] == *laser {
                    out.insert(idx);
                }
            }
        }
        out
    }

    /// Checks signals and refreshes the safety snapshot when due or when a Pipe 1 combat hit/lock
    /// arrived while `stands_raiders` defers blind `check_signals` cuts to `check_step_snapshot`.
    /// Stops or defers lit lasers before returning any abort error.
    async fn check_danger(
        &mut self,
        client: &mut impl GhostClient,
        ctx: &mut ExecContext<'_>,
        between_orders: bool,
    ) -> Result<()> {
        if let Err(err) = check_signals(client, ctx.options, &ctx.limits, "harvest", false).await {
            self.stop_or_defer_for_escape(client, ctx, err.is::<Interrupted>()).await;
            return Err(err);
        }
        let combat_pending = ctx
            .options
            .signals
            .as_ref()
            .is_some_and(|s| s.tells_of_hit() || s.tells_of_lock());
        let due = ctx.look_due().is_zero() && (!between_orders || !ctx.options.poll_interval.is_zero());
        if due || combat_pending {
            (self.snap, self.is_checked) = (ctx.read(client).await?, false);
            tell_parked_from_moving(client, &mut self.snap, ctx).await;
        }
        if let Err(reasons) = check_step_snapshot(
            client,
            &self.snap,
            ctx.baseline_hull_damage,
            &ctx.limits,
            ctx.options,
        ) {
            self.stop_or_defer_for_escape(client, ctx, true).await;
            let label = "aborted during harvest";
            return Err(break_off(client, label, &reasons).await);
        }
        Ok(())
    }

    /// Looks after the ship during a cut, as often as in flight, and reads the state of every lit beam.
    /// Turns every beam off before the step ends for a stop or a signal from the game, and before the
    /// ship gets away from a danger.
    async fn look(
        &mut self,
        client: &mut impl GhostClient,
        _signal: Option<(bool, String)>,
        ctx: &mut ExecContext<'_>,
    ) -> Result<BeamLook> {
        self.check_danger(client, ctx, false).await?;
        let lit_indices: Vec<usize> = (0..self.lasers.len()).filter(|&i| self.lit[i]).collect();
        if lit_indices.is_empty() {
            return Ok(BeamLook {
                any_firing: false,
                any_hitting: false,
                all_miss: true,
                hit_empty_leftover: false,
                hitting_positive_solid: false,
                dark_lit: Vec::new(),
                hot_lit: Vec::new(),
            });
        }
        let states = self.read_beam_states(client, &lit_indices).await;
        if self.rock_analysis_supported {
            let mut to_check: Vec<String> = Vec::new();
            let mut seen: HashSet<String> = HashSet::new();
            for (_, state) in &states {
                if state["firing"] == false || state["hitting"] != true {
                    continue;
                }
                let struck = parse_id_string(&state["hit_ball_id"])
                    .unwrap_or_else(|| self.ball_id.to_owned());
                if !self.empty_leftovers.contains(&struck)
                    && !self.unanalyzed_rocks.contains(&struck)
                    && seen.insert(struck.clone())
                {
                    to_check.push(struck);
                }
            }
            if to_check.is_empty()
                && self.solid_by_ball.is_empty()
                && !self.empty_leftovers.contains(self.ball_id)
                && !self.unanalyzed_rocks.contains(self.ball_id)
            {
                to_check.push(self.ball_id.to_owned());
            }
            for id in to_check {
                if !self.rock_analysis_supported {
                    break;
                }
                self.poll_rock_solid(client, &id).await;
            }
        }
        let mut any_firing = false;
        let mut any_hitting = false;
        let mut all_miss = true;
        let mut hit_empty_leftover = false;
        let mut hitting_positive_solid = false;
        let mut dark_lit = Vec::new();
        let mut hot_lit = Vec::new();
        for (idx, state) in states {
            if beam_coolant_dry(&state) {
                self.coolant_dry = true;
            }
            if let Some((heat_level, overheated, release_in_s, coolant_dry)) =
                beam_needs_heat_rest(&state)
            {
                hot_lit.push(HotLaser {
                    idx,
                    heat_level,
                    overheated,
                    release_in_s,
                    coolant_dry,
                });
            }
            if state["firing"] == false {
                dark_lit.push(idx);
                continue;
            }
            any_firing = true;
            if state["hitting"] == true {
                let struck = parse_id_string(&state["hit_ball_id"])
                    .unwrap_or_else(|| self.ball_id.to_owned());
                if self.empty_leftovers.contains(&struck) {
                    hit_empty_leftover = true;
                    continue;
                }
                if !self.misses(&state) {
                    all_miss = false;
                    any_hitting = true;
                    if self.solid_by_ball.get(&struck).is_some_and(|&s| s > 0) {
                        hitting_positive_solid = true;
                        self.aim_hit_solid = true;
                    }
                }
            } else if !self.misses(&state) {
                all_miss = false;
            }
        }
        Ok(BeamLook {
            any_firing,
            any_hitting,
            all_miss,
            hit_empty_leftover,
            hitting_positive_solid,
            dark_lit,
            hot_lit,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_rock_cut_state_distinguishes_already_empty_never_hit_cut_empty_and_active() {
        assert_eq!(
            classify_rock_cut_state(Some(0), false, 1, false, true),
            Some(RockCutState::AlreadyEmpty)
        );
        assert_eq!(
            classify_rock_cut_state(None, false, 0, false, true),
            Some(RockCutState::AlreadyEmpty)
        );
        // Blocked before any laser lit: no rock_state.
        assert_eq!(classify_rock_cut_state(None, false, 0, false, false), None);
        assert_eq!(
            classify_rock_cut_state(None, false, 1, false, true),
            Some(RockCutState::NeverHit)
        );
        assert_eq!(
            classify_rock_cut_state(Some(100), true, 1, false, false),
            Some(RockCutState::NeverHit)
        );
        assert_eq!(
            classify_rock_cut_state(Some(50), true, 1, true, true),
            Some(RockCutState::CutEmpty)
        );
        // Target rock at 0 solid while an adjacent fragment is still actively being cut (used_up=false):
        // must remain Active, never CutEmpty.
        assert_eq!(
            classify_rock_cut_state(Some(0), true, 1, true, false),
            Some(RockCutState::Active)
        );
        assert_eq!(
            classify_rock_cut_state(None, false, 1, true, true),
            Some(RockCutState::CutEmpty)
        );
        assert_eq!(
            classify_rock_cut_state(Some(500), true, 1, true, false),
            Some(RockCutState::Active)
        );
    }

    #[test]
    fn parse_rock_solid_treats_unanalyzed_and_lost_zero_solid_as_unknown() {
        // Exact live payload for a rock never scanned by a Material Analyzer: solid=0 means
        // unanalyzed, NOT empty.
        assert_eq!(
            parse_rock_solid(&json!({
                "ball_id": "101",
                "lost": false,
                "analyzed": 0,
                "analyzed_share": 0.0,
                "solid": 0,
                "dwell_s": 0.0,
                "snr": 0.0,
                "materials": []
            })),
            RockSolid::Unanalyzed
        );
        // Lost analysis must also be treated as unknown regardless of solid.
        assert_eq!(
            parse_rock_solid(&json!({
                "ball_id": "101",
                "lost": true,
                "analyzed": 0,
                "analyzed_share": 0.0,
                "solid": 0,
                "dwell_s": 5.0,
                "snr": 1.2,
                "materials": []
            })),
            RockSolid::Unanalyzed
        );
        // Analyzed empty rock (dwell_s > 0 or analyzed_share > 0 or materials non-empty) stays Solid(0).
        assert_eq!(
            parse_rock_solid(&json!({
                "ball_id": "101",
                "lost": false,
                "analyzed": 0,
                "analyzed_share": 0.0,
                "solid": 0,
                "dwell_s": 3.5,
                "snr": 0.8,
                "materials": []
            })),
            RockSolid::Solid(0)
        );
        assert_eq!(
            parse_rock_solid(&json!({
                "ball_id": "101",
                "lost": false,
                "analyzed": 0,
                "analyzed_share": 1.0,
                "solid": 0,
                "dwell_s": 0.0,
                "snr": 0.0,
                "materials": []
            })),
            RockSolid::Solid(0)
        );
        // Positive solid count and missing solid field.
        assert_eq!(
            parse_rock_solid(&json!({"solid": 42, "lost": false})),
            RockSolid::Solid(42)
        );
        assert_eq!(parse_rock_solid(&json!({"lost": false})), RockSolid::Unsupported);
    }

    #[test]
    fn beam_heat_and_coolant_helpers_flag_dry_coolant_and_overheat() {
        assert!(!beam_coolant_dry(&json!({"firing": true})));
        assert!(!beam_coolant_dry(&json!({"coolant": {"room_id": 10, "units": 40.0, "percent": 0.5}})));
        assert!(beam_coolant_dry(&json!({"coolant": {"room_id": 10, "units": 0.0, "percent": 0.0}})));
        assert!(beam_coolant_dry(&json!({"coolant": {"room_id": null, "units": 0.0, "percent": 0.0}})));

        // Healthy coolant at 95% heat does not trigger proactive dry-coolant rest unless overheated.
        assert!(beam_needs_heat_rest(&json!({
            "heat": {"level": 0.95, "overheated": false, "release_in_s": 0.0},
            "coolant": {"room_id": 10, "units": 25.0, "percent": 0.3}
        })).is_none());
        // Dry coolant below 92% does not rest yet.
        assert!(beam_needs_heat_rest(&json!({
            "heat": {"level": 0.85, "overheated": false, "release_in_s": 0.0},
            "coolant": {"room_id": 10, "units": 0.0, "percent": 0.0}
        })).is_none());
        // Dry coolant at >= 92% rests proactively.
        let rest = beam_needs_heat_rest(&json!({
            "heat": {"level": 0.93, "overheated": false, "release_in_s": 0.0},
            "coolant": {"room_id": 10, "units": 0.0, "percent": 0.0}
        })).unwrap();
        assert!(!rest.1 && rest.3 && rest.0 >= 0.92);
        // Hard overheated always triggers rest with release_in_s.
        let hot = beam_needs_heat_rest(&json!({
            "heat": {"level": 1.0, "overheated": true, "release_in_s": 18.0},
            "coolant": {"room_id": 10, "units": 0.0, "percent": 0.0}
        })).unwrap();
        assert!(hot.1 && (hot.2 - 18.0).abs() < 1e-6 && hot.3);
    }
}


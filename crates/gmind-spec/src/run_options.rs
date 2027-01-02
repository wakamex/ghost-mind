//! Shared `RunOptions`, step outcomes, shared per-session state holders, and pure mission helpers.

use crate::daemon_core::{EventSignals, LeaseHeartbeat};
use crate::detour::WaypointDetourHook;
use crate::gun_power::GunPower;
use crate::overlay::{AvoidZone, LocalOverlay, avoided};
use crate::resolve::parse_vec3;
use crate::safety::{SafetyLimits, SafetySnapshot};
use crate::script_ipc::{CheckInReply, CheckInReport};
use crate::stack_file::StackManifestCache;
use crate::step::{FlightTo, MissionStep, ModuleTarget, Step};
use crate::telemetry::LogSink;
use crate::track::FightTrack;
use crate::wreck_clock::WreckClock;
use anyhow::{Result, bail};
use ghost_world::safety_filter::{SafetyCalibration, WorldState};
use ghost_world::shapes::{Vec3, add, cross, dot, norm, normalize, parse_id_string, scale, sub};
use gmind_client::{GhostClient, ObservedShipSample};
use serde::de::DeserializeOwned;
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::f64::consts::PI;
use std::fmt;
use std::future::Future;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::time::Instant;

const BESIDE_M: f64 = 25.0;
/// A rock, which can be part of an asteroid made of several: the beam cuts whichever is in front.
#[derive(Debug, Clone, Copy)]
pub struct Rock {
    pub system: u64,
    pub centre: Vec3,
    pub radius_m: f64,
}

impl Rock {
    /// The rock as the ship sees it. `None` when the game does not say where it is.
    pub async fn see(
        client: &mut impl GhostClient,
        ball_id: &str,
        snap: &SafetySnapshot,
    ) -> Option<Self> {
        let ship = snap.position?;
        let way = client.call("get_direction", json!({"ball_id": ball_id})).await.ok()?;
        let surface_m = way["distance"].as_f64()?;
        let centre_m = way["centre_distance"].as_f64().unwrap_or(surface_m);
        Some(Self {
            system: snap.solar_system_id,
            centre: add(ship, scale(parse_vec3(&way["direction"])?, centre_m)),
            radius_m: centre_m - surface_m,
        })
    }

    /// Whether both are parts of the same asteroid, which overlap.
    pub fn is_at(&self, other: &Self) -> bool {
        let overlap_m = self.radius_m.max(other.radius_m);
        self.system == other.system && norm(sub(self.centre, other.centre)) < overlap_m
    }

    /// Points to aim at when the beam is through at `face`, all given from the rock's centre: ever farther
    /// around it, across the line of sight. They find what is left of the rock wherever it is, unless
    /// that is less than a third as wide.
    pub fn aims_around(&self, face: Vec3, ship: Vec3) -> Vec<Vec3> {
        let Some(sight) = normalize(sub(self.centre, ship)) else {
            return Vec::new();
        };
        let up = if sight[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
        let right = normalize(cross(sight, up)).unwrap_or(up);
        let up = cross(right, sight);
        let golden_angle = PI * (3.0 - 5f64.sqrt());
        (1..)
            .map(f64::from)
            .map(|n| (BESIDE_M * n.powf(0.7), n * golden_angle))
            .take_while(|(away_m, _)| *away_m <= 2.0 * self.radius_m)
            .map(|(away_m, turn)| add(scale(right, away_m * turn.cos()), scale(up, away_m * turn.sin())))
            .map(|beside| add(face, beside))
            .filter(|aim| norm(sub(*aim, scale(sight, dot(*aim, sight)))) <= self.radius_m)
            .collect()
    }
}

/// Where in space the beam last hit each asteroid. The next cut there starts at that point, whichever of
/// its rocks is the target.
#[derive(Debug, Default)]
pub struct Faces(Mutex<Vec<(Rock, Vec3)>>);

impl Faces {
    /// The point as seen from the centre of `rock`, which is itself the aim for a rock not cut yet.
    pub fn of(&self, rock: &Rock) -> Vec3 {
        let faces = self.0.lock().expect("nothing panics while holding it");
        let cut = faces.iter().find(|(cut, _)| cut.is_at(rock));
        cut.map_or([0.0; 3], |(_, face)| sub(*face, rock.centre))
    }

    pub fn keep(&self, rock: Rock, face: Vec3) {
        let mut faces = self.0.lock().expect("nothing panics while holding it");
        faces.retain(|(cut, _)| !cut.is_at(&rock));
        faces.push((rock, face));
    }
}

/// Where the ship last saw each rock from. The game lists only what the ship has a clear line to. Neither rocks
/// nor what hides them move, so a rock that is not listed from the same place again is gone.
#[derive(Debug, Default)]
pub struct RocksSeen(pub Mutex<HashMap<String, RockSeen>>);

#[derive(Debug)]
pub struct RockSeen {
    pub system: u64,
    pub from: Vec3,
    pub at: SystemTime,
    /// The rock as the game listed it.
    pub listed: Value,
}

impl RocksSeen {
    /// Keeps the rocks in a `listing`, except those that the harvest is done with.
    pub fn keep(&self, system: u64, from: Vec3, listing: &Value, spent: &BTreeSet<String>) {
        let mut seen = self.0.lock().expect("nothing panics while holding it");
        let objects = listing["objects"].as_array().into_iter().flatten();
        for rock in objects.filter(|object| object["category_name"] == "Asteroid") {
            if let Some(id) = parse_id_string(&rock["ball_id"]).filter(|id| !spent.contains(id)) {
                seen.insert(id, RockSeen { system, from, at: SystemTime::now(), listed: rock.clone() });
            }
        }
    }

    /// The rocks of this system, with the distance by way of the place that each was seen from.
    pub fn listing(&self, system: u64, here: Vec3) -> Value {
        let seen = self.0.lock().expect("nothing panics while holding it");
        let today = server_day(SystemTime::now());
        let known = seen.values().filter(|rock| rock.system == system && server_day(rock.at) == today);
        let known = known.map(|rock| {
            let mut listed = rock.listed.clone();
            let from_there_m = listed["distance"].as_f64().unwrap_or(0.0);
            listed["distance"] = json!(norm(sub(rock.from, here)) + from_there_m);
            listed
        });
        json!({"objects": known.collect::<Vec<_>>()})
    }

    pub fn forget(&self, ball_id: &str) -> Option<Vec3> {
        let mut seen = self.0.lock().expect("nothing panics while holding it");
        seen.remove(ball_id).map(|rock| rock.from)
    }
}

/// Counts the days from one restart of the server to the next, at 11:00 UTC. All rocks are other ones after it.
pub fn server_day(time: SystemTime) -> u64 {
    let since = time.duration_since(UNIX_EPOCH).unwrap_or_default();
    since.saturating_sub(Duration::from_secs(11 * 3_600)).as_secs() / 86_400
}

const MAX_RECENT_ESCAPE_POINTS: usize = 12;
/// Per-session escape anti-repeat memory and entropy counter (no process-global statics).
#[derive(Debug, Default)]
pub struct EscapeMemory {
    state: Mutex<EscapeMemoryState>,
}

#[derive(Debug)]
struct EscapeMemoryState {
    points: VecDeque<Vec3>,
    seq: u64,
}

impl Default for EscapeMemoryState {
    fn default() -> Self {
        Self {
            points: VecDeque::with_capacity(MAX_RECENT_ESCAPE_POINTS),
            seq: 1,
        }
    }
}

pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

pub fn u64_unit_f64(x: u64) -> f64 {
    ((x >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

impl EscapeMemory {
    /// Returns a fresh per-escape entropy seed from wall clock, process ID, and per-instance counter.
    pub fn next_seed(&self) -> u64 {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        let pid = std::process::id() as u64;
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let seq = guard.seq;
        guard.seq = guard.seq.wrapping_add(1);
        splitmix64(
            nanos
                ^ pid.wrapping_mul(0x9e37_79b9_7f4a_7c15)
                ^ seq.wrapping_mul(0xbf58_476d_1ce4_e5b9),
        )
    }

    /// Records an escape destination in this session's anti-repeat ring buffer.
    pub fn record(&self, point: Vec3) {
        if !point.iter().all(|c| c.is_finite()) {
            return;
        }
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        guard.points.push_back(point);
        while guard.points.len() > MAX_RECENT_ESCAPE_POINTS {
            guard.points.pop_front();
        }
    }

    /// Returns the most recently used escape points (oldest to newest).
    pub fn recent(&self) -> Vec<Vec3> {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .points
            .iter()
            .copied()
            .collect()
    }

    /// Seeds this session's recent-escape ring buffer from persisted state (e.g. `daemon_state.json`).
    pub fn seed(&self, points: &[Vec3]) {
        if points.is_empty() {
            return;
        }
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        for &pt in points {
            if !pt.iter().all(|c| c.is_finite()) {
                continue;
            }
            if guard.points.iter().all(|&existing| norm(sub(existing, pt)) > 1.0) {
                guard.points.push_back(pt);
            }
        }
        while guard.points.len() > MAX_RECENT_ESCAPE_POINTS {
            guard.points.pop_front();
        }
    }
}

/// Places in the system of the ship where it was to find shade and stood in the sun, or to which it found no
/// way.
#[derive(Debug, Default)]
pub struct NoShade(Mutex<(u64, Vec<Vec3>)>);

impl NoShade {
    /// The places in this system. Those in any other are forgotten.
    fn known_in(&self, solar_system_id: u64) -> MutexGuard<'_, (u64, Vec<Vec3>)> {
        let mut known = self.0.lock().expect("nothing panics while holding it");
        if known.0 != solar_system_id {
            *known = (solar_system_id, Vec::new());
        }
        known
    }

    /// Has `ws` look for shade elsewhere.
    pub fn leave_out(&self, solar_system_id: u64, ws: &mut WorldState) {
        let known = self.known_in(solar_system_id);
        ws.no_shade.clone_from(&known.1);
        ws.failed_shades_in_system = known.1.len() as u32;
    }

    /// Adds a place after a flight there is over, which has ended with `end`.
    pub fn add(
        &self,
        client: &mut impl GhostClient,
        goal_id: Option<&str>,
        snap: &SafetySnapshot,
        point: Vec3,
        end: &str,
    ) {
        self.known_in(snap.solar_system_id).1.push(point);
        let what = json!({
            "goal_id": goal_id, "point": point, "end": end, "external_k": snap.external_k,
            "position": snap.position,
        });
        client.log_change("no_shade", &format!("{point:?}"), what);
    }
}

/// How far a step has come, in a form of its own. When danger or an error has ended the step, the next try goes on from
/// there.
#[derive(Debug, Default)]
pub struct Progress(Mutex<Value>);

impl Progress {
    pub fn from(kept: Value) -> Self {
        Self(Mutex::new(kept))
    }

    /// What the last try has left, or the default for a step that begins.
    pub fn get<T: Default + DeserializeOwned>(&self) -> T {
        serde_json::from_value(self.value()).unwrap_or_default()
    }

    pub fn set(&self, so_far: &impl Serialize) {
        let value = json!(so_far);
        let mut previous = self.0.lock().expect("nothing panics while holding it");
        if *previous != value {
            crate::telemetry::Action::progress(&value);
            *previous = value;
        }
    }

    pub fn value(&self) -> Value {
        self.0.lock().expect("nothing panics while holding it").clone()
    }
}

/// The loop on one set of connections, and all that it keeps from tick to tick.
/// Tracks the active `loss_forecast` decision so external supervisors receive immediate urgent
/// alerts on predicted ship/Shell loss (by position formula, temperature formula, or damage rate)
/// and a single clearing record (`left_s: null`) once the danger is over.
#[derive(Debug, Clone, PartialEq)]
pub struct LossForecastSnapshot {
    pub cause: &'static str,
    pub left_s: f64,
    /// Seconds until Shell heat/strain injury begins (`0.0` if already triggered; `None` for hull/fuel).
    pub injury_s: Option<f64>,
    /// Seconds to the nearest known shade as the ship would really fly there (Leap + engine tail or
    /// sublight, shield drop included), or `None` when no shade is known.
    pub shade_s: Option<f64>,
    pub death_s: Option<f64>,
    pub basis: &'static str,
    pub escape: Option<&'static str>,
    pub escape_error: Option<String>,
    pub escape_eta_s: Option<f64>,
    /// Seconds to planned arrival in shade when firing during an active flight, if any.
    pub planned_arrival_s: Option<f64>,
    /// Predicted peak internal temperature (K) on the active flight, if any.
    pub predicted_peak_k: Option<f64>,
}

/// Whether a ship currently reading cold in shade will coast or Leap out of its shade (so an
/// active heat loss forecast must not be withdrawn).
pub fn will_leave_shade(
    leaping: bool,
    speed_mps: f64,
    cruise_speed_mps: f64,
    tau_s: f64,
) -> bool {
    if leaping {
        return true;
    }
    if !speed_mps.is_finite() || speed_mps <= 1.0 {
        return false;
    }
    let cruise = cruise_speed_mps.max(20.0);
    if speed_mps > cruise * 1.1 {
        return true;
    }
    speed_mps * tau_s.max(0.0) > 150.0
}

/// Estimates real flight time (s) from `ws` to `shade_point` (shield drop + turn + Leap with
/// residual 400 m engine tail, or sublight cruise), returning `None` when no shade is known.
///
/// When `allow_leap` is `false` (for example because the flight ordered is sublight or Leap is
/// barred/backed off), prices the trip as sublight flight. When `allow_leap` is `true` and
/// `escape_shade_uses_leap` selects a Leap, caps powered Leap time by available capacitor
/// (`ws.cap_mj / ws.ship_params.leap_cap_drain_mw`) and prices any unpowered remainder at sublight
/// cruise speed.
pub fn estimate_shade_time_s(
    ws: &ghost_world::safety_filter::WorldState,
    shade_point: Option<ghost_world::shapes::Vec3>,
    shield_drop_s: f64,
    is_pure_shade: bool,
    indoors: bool,
    allow_leap: bool,
) -> Option<f64> {
    let pt = shade_point?;
    let here = ws.rests();
    let dist = ghost_world::shapes::norm(ghost_world::shapes::sub(pt, here));
    if !dist.is_finite() {
        return None;
    }
    if dist <= 150.0 {
        return Some(LossForecastTracker::round1(shield_drop_s.max(0.0)));
    }
    let leaps = allow_leap
        && ghost_world::safety_filter::escape_shade_uses_leap(
            ws,
            dist,
            is_pure_shade,
            indoors,
            Some(ws.cap_mj),
        );
    let legs = ghost_world::thermal::point_flight_heat_legs(
        &ws.ship_params,
        dist,
        150.0,
        None,
        leaps,
        ghost_world::thermal::LEAP_INTO_RESIDUAL_TAIL_M,
        None,
    );
    let mut cap_left_mj = ws.cap_mj.max(0.0);
    let drain_mw = ws.ship_params.leap_cap_drain_mw;
    let cruise_mps = ws.ship_params.cruise_speed_mps.max(20.0);
    let mut leg_s = 0.0;
    for l in &legs {
        if matches!(l.offset, ghost_world::thermal::HeatOffsetMode::Leap) && drain_mw > 0.0 {
            let powered_s = l.seconds.max(0.0).min((cap_left_mj / drain_mw).max(0.0));
            cap_left_mj = (cap_left_mj - powered_s * drain_mw).max(0.0);
            leg_s += powered_s;
            let unpowered_s = (l.seconds.max(0.0) - powered_s).max(0.0);
            if unpowered_s > 0.0 {
                let rem_m = unpowered_s * ws.ship_params.leap_speed_mps.max(cruise_mps);
                leg_s += rem_m / cruise_mps;
            }
        } else {
            leg_s += l.seconds.max(0.0);
        }
    }
    Some(LossForecastTracker::round1(shield_drop_s.max(0.0) + leg_s))
}

#[derive(Debug, Default)]
pub struct LossForecastTracker {
    active: Option<(LossForecastSnapshot, Instant)>,
}

impl LossForecastTracker {
    pub fn round1(v: f64) -> f64 {
        (v.max(0.0) * 10.0).round() / 10.0
    }

    pub fn has_active_heat(&self) -> bool {
        self.active.as_ref().is_some_and(|(prev, _)| prev.cause == "heat")
    }

    /// Emits `decision/loss_forecast` while a blocking mission step runs whenever the ship is
    /// exposed to overheating sunlight or rising heat grace/trigger, clearing once back in shade.
    pub fn update_step_heat(&mut self, snap: &SafetySnapshot, options: &RunOptions) {
        self.update_step_heat_with_context(snap, options, None, false, None);
    }

    /// Like [`Self::update_step_heat`], suppressing false mortal heat forecasts while an active
    /// Leap to a verified shade is on schedule (`shaded_leap_rem_s = Some(rem_s)`) and stays within
    /// the Shell grace budget (`SAFE_PEAK_GRACE = 0.80`, 0 injuries).
    pub fn update_step_heat_with_plan(
        &mut self,
        snap: &SafetySnapshot,
        options: &RunOptions,
        shaded_leap_rem_s: Option<f64>,
    ) {
        self.update_step_heat_with_context(snap, options, shaded_leap_rem_s, true, None);
    }

    /// Full step-level heat forecast update carrying whether the active Leap destination is a
    /// verified shade plus an optional fallback shade point (such as the departure shade).
    pub fn update_step_heat_with_context(
        &mut self,
        snap: &SafetySnapshot,
        options: &RunOptions,
        shaded_leap_rem_s: Option<f64>,
        dest_is_verified_shade: bool,
        fallback_shade: Option<ghost_world::shapes::Vec3>,
    ) {
        if !snap.in_space {
            if let Some(payload) = self.update(None, Instant::now()) {
                options.log_decision("loss_forecast", payload);
            }
            return;
        }
        let cal = SafetyCalibration::default();
        let thermal = snap.thermal_model_for(snap.external_k);
        let shield_drop_s = if snap.cannot_move() { 11.1 } else { 0.0 };
        let cast_settle_s = snap.since_landing_s.map_or(0.0, |s| (20.0 - s).max(0.0));
        let active_plan = options
            .planned_flight
            .lock()
            .ok()
            .and_then(|pf| pf.clone());

        // Find nearest known shade (atlas shades + optional fallback shade) for `shade_s`.
        let mut ws = snap.to_world_state(&options.overlay.avoid_zones);
        if let Some(atlas) = options.atlas.as_ref()
            && snap.solar_system_id != 0
        {
            atlas.populate_world_state(snap.solar_system_id, &mut ws);
        }
        let nearest_shade = snap.position.and_then(|here| {
            ws.atlas_shades
                .iter()
                .copied()
                .chain(fallback_shade)
                .min_by(|a, b| {
                    ghost_world::shapes::norm(ghost_world::shapes::sub(*a, here))
                        .total_cmp(&ghost_world::shapes::norm(ghost_world::shapes::sub(*b, here)))
                })
        });
        let shade_s = estimate_shade_time_s(&ws, nearest_shade, shield_drop_s, true, ws.indoors, true);

        let has_cast_gear =
            !snap.stranded && options.has_cast_gear.load(std::sync::atomic::Ordering::Relaxed);
        let heat_forecast = ghost_world::thermal::forecast_heat_loss(
            snap.internal_k,
            snap.external_k,
            snap.overheat_at_k,
            snap.heat_grace,
            snap.heat_triggered,
            0.0,
            snap.shell_points,
            snap.shell_points_cap,
            thermal.tau_heat_s,
            cal.idle_heat_offset_k,
            shield_drop_s,
            cast_settle_s,
            has_cast_gear,
            &cal,
        );

        let live_plan = active_plan.as_ref().map(|p| p.live_remaining(&ws, &cal));
        let planned_arrival_s = shaded_leap_rem_s
            .filter(|_| dest_is_verified_shade)
            .or_else(|| {
                active_plan
                    .as_ref()
                    .filter(|p| p.goal_in_shade)
                    .and(live_plan.map(|l| l.remaining_s))
            })
            .filter(|s| s.is_finite() && *s >= 0.0);
        let predicted_peak_k = live_plan
            .map(|l| l.peak_internal_k)
            .or_else(|| {
                shaded_leap_rem_s
                    .filter(|s| s.is_finite() && *s >= 0.0)
                    .map(|rem_s| {
                        ghost_world::thermal::predict_temp_after(
                            snap.internal_k,
                            snap.external_k + thermal.leap_offset_k,
                            rem_s + 5.0,
                            thermal.tau_heat_s,
                        )
                    })
            });

        // Suppress false alarms when the active planned flight reaches shade safely within the
        // Shell grace budget (0 injuries), or while a scheduled Leap still has >= 60 s margin to a
        // known fallback shade (Look-back 845 Fix 1).
        let safe_planned_flight = active_plan
            .as_ref()
            .zip(live_plan)
            .is_some_and(|(p, l)| p.goal_in_shade && l.within_grace_budget);
        let safe_shaded_leap = shaded_leap_rem_s.is_some_and(|rem_s| {
            if !rem_s.is_finite() || rem_s < 0.0 || snap.overheat_at_k <= 0.0 {
                return false;
            }
            if dest_is_verified_shade {
                let mut leap_tm = thermal;
                leap_tm.flight_offset_k = thermal.leap_offset_k;
                let proj = ghost_world::thermal::predict_shell_heat_exposure(
                    &leap_tm,
                    snap.internal_k,
                    snap.heat_grace,
                    snap.heat_triggered,
                    snap.overheat_at_k,
                    rem_s + 5.0,
                    0,
                    30.0,
                    true,
                );
                !proj.triggers_injury
                    && proj.peak_grace <= ghost_world::thermal::SAFE_PEAK_GRACE + 1e-4
                    && proj.peak_internal_k < cal.critical_temp_ceiling_k
            } else {
                snap.heat_grace <= 0.0
                    && !snap.heat_triggered
                    && shade_s.is_some_and(|sh_s| {
                        heat_forecast
                            .as_ref()
                            .is_some_and(|hf| hf.left_s > sh_s + 60.0)
                    })
            }
        });
        let threatening = !safe_planned_flight
            && !safe_shaded_leap
            && snap.overheat_at_k > 0.0
            && (snap.external_k + cal.idle_heat_offset_k >= snap.overheat_at_k
                || snap.heat_grace > 0.0
                || snap.heat_triggered
                || snap.internal_k >= snap.overheat_at_k);
        let next = if threatening {
            heat_forecast.map(|hf| LossForecastSnapshot {
                cause: "heat",
                left_s: Self::round1(hf.left_s),
                injury_s: Some(Self::round1(hf.injury_s)),
                shade_s,
                death_s: Some(Self::round1(hf.death_s)),
                basis: "temperature",
                escape: None,
                escape_error: None,
                escape_eta_s: None,
                planned_arrival_s: planned_arrival_s.map(Self::round1),
                predicted_peak_k: predicted_peak_k.map(Self::round1),
            })
        } else {
            None
        };
        if next.is_none()
            && !safe_planned_flight
            && !safe_shaded_leap
            && self.has_active_heat()
            && will_leave_shade(
                snap.max_speed.is_some_and(|mps| mps > ws.ship_params.cruise_speed_mps.max(20.0) * 1.5),
                snap.speed,
                ws.ship_params.cruise_speed_mps,
                ws.ship_params.tau_s(),
            )
        {
            return;
        }
        if let Some(payload) = self.update(next, Instant::now()) {
            options.log_decision("loss_forecast", payload);
        }
    }

    pub fn update(&mut self, next: Option<LossForecastSnapshot>, now: Instant) -> Option<Value> {
        let build_payload = |cur: &LossForecastSnapshot| {
            let mut payload = json!({
                "cause": cur.cause,
                "left_s": cur.left_s,
                "injury_s": cur.injury_s,
                "shade_s": cur.shade_s,
                "death_s": cur.death_s,
                "basis": cur.basis,
                "escape": cur.escape,
            });
            if cur.escape == Some("escape_failed")
                && let Some(err) = cur.escape_error.as_deref()
            {
                payload["escape_error"] = json!(err);
            }
            if let Some(eta_s) = cur.escape_eta_s {
                payload["escape_eta_s"] = json!(eta_s);
            }
            if let Some(arr_s) = cur.planned_arrival_s {
                payload["planned_arrival_s"] = json!(arr_s);
            }
            if let Some(pk) = cur.predicted_peak_k {
                payload["predicted_peak_k"] = json!(pk);
            }
            payload
        };
        match (self.active.as_ref(), next) {
            (None, None) => None,
            (Some((prev, _)), None) => {
                let clear = json!({
                    "cause": prev.cause,
                    "left_s": Value::Null,
                    "injury_s": Value::Null,
                    "shade_s": Value::Null,
                    "death_s": Value::Null,
                    "basis": prev.basis,
                    "escape": Value::Null,
                });
                self.active = None;
                Some(clear)
            }
            (None, Some(cur)) => {
                let payload = build_payload(&cur);
                self.active = Some((cur, now));
                Some(payload)
            }
            (Some((prev, last_at)), Some(cur)) => {
                let changed = prev.cause != cur.cause
                    || prev.basis != cur.basis
                    || prev.escape != cur.escape
                    || prev.escape_error != cur.escape_error
                    || (prev.left_s - cur.left_s).abs() >= 10.0
                    || (prev.left_s > 0.0 && cur.left_s == 0.0)
                    || prev.escape_eta_s.is_some() != cur.escape_eta_s.is_some()
                    || prev.shade_s.is_some() != cur.shade_s.is_some()
                    || now.saturating_duration_since(*last_at) >= Duration::from_secs(15);
                if !changed {
                    return None;
                }
                let payload = build_payload(&cur);
                self.active = Some((cur, now));
                Some(payload)
            }
        }
    }
}

/// Live verdict returned by a mission's `on_stranger` / `on_escape` policy evaluator when
/// re-evaluated against a fresh mid-step [`SafetySnapshot`] inside a blocking step (`carry_out`).
#[derive(Debug, Clone, Default)]
pub struct LivePolicyVerdict {
    /// True when `on_escape` chose `stay` (suppresses thermal and stranger cuts for this snapshot).
    pub suppress_all_escape: bool,
    /// True when `on_stranger` or `on_escape` chose `stay` or `fight` (suppresses stranger cuts).
    pub suppress_stranger_escape: bool,
    /// Non-`None` when the policy chose `escape`, `fight` (with `AttackPlayer`), or `stop`, so a
    /// running blocking step interrupts immediately and hands control back to `Session::shield`.
    pub interrupt_reason: Option<String>,
}

/// Shared callback wrapper attached to [`RunOptions`] when the active goal defines `on_stranger`
/// or `on_escape`, allowing step-level safety gates (`gate.rs`) to evaluate live policy
/// transitions mid-step without waiting for `Session::shield`.
#[derive(Clone)]
pub struct LivePolicyHook(
    pub Arc<dyn Fn(&SafetySnapshot) -> LivePolicyVerdict + Send + Sync>,
);

impl fmt::Debug for LivePolicyHook {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("LivePolicyHook(..)")
    }
}

pub const POINT_GAP_M: f64 = 50.0;
pub const OBJECT_GAP_M: f64 = 200.0;
pub const MAX_CARRY_GAP_M: f64 = 150.0;
pub const MIN_WAIT_S: u64 = 10;
pub const DEFAULT_WAIT_PEER_TIMEOUT_S: u64 = 600;
pub const DEFAULT_CAST_OVER_M: f64 = 370_000.0;
pub const LAUNCH_S: f64 = 0.035;
pub const DEFAULT_SLUG_SPEED_MPS: f64 = 8_000.0;
pub const SLUG_REACH_M: f64 = 45_000.0;
pub const DRILL_MAX_RANGE_M: f64 = SLUG_REACH_M - 2_000.0;
pub const NAMED_SHIP_MIN_M: f64 = 1_000.0;
pub const NAMED_SHIP_KEEP_MIN_M: f64 = 1_500.0;
pub const SLUG_MJ: f64 = 30.0;
pub const SHOT_MIN_CAP_MJ: f64 = SLUG_MJ + ghost_world::cast::ESCAPE_LEAP_MIN_CAP_MJ;
pub const CRUISE_MPS: f64 = 80.0;
pub const LAID_CAST_BESIDE_M: f64 = 500.0;
pub const LAID_CAST_FORMS_S: f64 = 7.2;
pub const LONGEST_LOOK_M: f64 = 50_000.0;

/// Coordinator check-in channel used during coordinator missions. Returning `Ok(None)` or `Err(_)`
/// means no answer arrived and the mission continues undisturbed.
pub trait CheckInResponder: Send + Sync + fmt::Debug {
    fn check_in<'a>(
        &'a self,
        report: CheckInReport,
    ) -> std::pin::Pin<Box<dyn Future<Output = Result<Option<CheckInReply>>> + Send + 'a>>;
}

/// The place to which a mission has an escape cast.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EscapePlace {
    pub at: Vec3,
    /// Whether the ship casts there even when that gives away home to a stranger, or a hidden base.
    pub may_reveal: bool,
}

/// Active or cooling-tail flight tracked so one `flight_shell_injuries` decision row compares
/// forecast Shell injuries against real injuries once the flight and its post-arrival heat tail end.
#[derive(Debug, Clone)]
pub struct PendingFlightShell {
    pub source: &'static str,
    pub shell_before: f64,
    pub shell_cap: f64,
    pub forecast: f64,
    /// True once the flight actually left (e.g. `fly_to` succeeded, cast landed, or escape started).
    /// Unarmed/refused flights (`departed == false`) are dropped silently with zero rows logged.
    pub departed: bool,
    pub ended: bool,
    /// True when the flight completed normally rather than being aborted, interrupted, or cancelled.
    pub completed: bool,
    /// True for a landed cast whose `forecast_cast_commit` includes the post-landing flight to
    /// shade: stays open until the ship reaches shade/cool space and absorbs the recovery travel
    /// or escape into the same row.
    pub await_shade: bool,
}

/// Shared tracker bridging flight executors (`travel`, `cast`, `laid_cast`) and `Session` so
/// post-arrival cooling-tail injuries and post-cast escapes to shade are included in one row.
#[derive(Debug, Default)]
pub struct FlightShellWatch {
    /// True when `Session` owns post-flight polling and flushes once `!heat_triggered`.
    pub managed_by_session: bool,
    pub pending: Option<PendingFlightShell>,
}

/// RAII guard for a running flight future (`travel_styled`). Guarantees that dropping the future
/// through any cancellation path marks an already-departed flight ended with `completed: false`
/// (and clears an un-departed flight with no row logged).
pub struct FlightShellGuard {
    options: RunOptions,
    /// True when this guard attached to an already-open `await_shade` cast row rather than
    /// creating a new travel row.
    attached_to_cast: bool,
    finished: bool,
}

impl FlightShellGuard {
    /// Whether this guard attached to an already-open `await_shade` cast row.
    pub fn is_attached_to_cast(&self) -> bool {
        self.attached_to_cast
    }

    /// Disarms this guard without touching `RunOptions::flight_shell` (used when an attached
    /// `await_shade` cast row already settled at a shade stop and a fresh travel guard replaces it).
    pub fn disarm(&mut self) {
        self.finished = true;
    }

    /// Finishes the guarded flight explicitly on normal return (`completed = true`) or post-departure
    /// error (`completed = false`). If the flight never departed, clears the unarmed slot silently.
    pub fn finish(mut self, completed: bool, shell_after: f64, shell_cap: f64) {
        self.finished = true;
        self.options
            .finish_guarded_flight_shell(completed, self.attached_to_cast, shell_after, shell_cap);
    }
}

impl Drop for FlightShellGuard {
    fn drop(&mut self) {
        if !self.finished {
            self.options.drop_guarded_flight_shell(self.attached_to_cast);
        }
    }
}

/// Options controlling mission execution.
#[derive(Debug, Clone)]
pub struct RunOptions {
    /// When true, resolves targets and runs preflight checks without claiming a lease or moving.
    pub dry_run: bool,
    /// When true, allows `{"do": "call", ...}` steps to run.
    pub allow_raw_call: bool,
    /// When true (default), the loop gets the ship away from whoever attacks it and from the heat, by the best plan of
    /// `ghost_world::safety_filter`. When false, it only stops the ship, and the mission is over.
    pub auto_escape: bool,
    /// When true (default), a mission goes on after an escape from heat, Strain or players who did nothing. After an
    /// attack one that flies is over in any case.
    pub auto_resume: bool,
    /// The pilot's own settings: places to keep away from, the fuel policy, the ways through the creches, and what is
    /// known of other pilots.
    pub overlay: Arc<LocalOverlay>,
    /// Safety thresholds checked before and during execution, as `overlay` has [tightened](LocalOverlay::tighten_limits)
    /// them.
    pub limits: SafetyLimits,
    /// Connected game client process ID (from registry), used in `client_stuck` alerts so external
    /// recovery targets only this profile's client when multiple accounts run.
    pub client_pid: Option<u64>,
    /// Connected character name (from registry), persisted in `daemon.status.json` so auto-update
    /// swaps and restarts bind back to the same client when multiple game instances run.
    pub character_name: Option<String>,
    /// Last jettison can `ball_id` put out by `Step::CanPut` in this mission, used by `Step::CanTake`
    /// when `ball_id` is omitted.
    pub last_can_ball_id: Arc<std::sync::Mutex<Option<String>>>,
    /// The Sections that the last `Step::MergeSection` of this mission brought, which later steps
    /// with `merged: true` go by.
    pub merged_section_ids: Vec<u64>,
    /// The Section that the last `Step::DeliverSection` of this mission attached, which later
    /// `install` and `install_exterior` steps with `delivered: true` go by.
    pub delivered_section_id: Arc<std::sync::Mutex<Option<u64>>>,
    /// Recent jettison timestamps shared across steps and missions in this session to pace `can_put`
    /// and jettison helpers under the game's 5-in-5-minutes rate limit.
    pub jettison_times: Arc<std::sync::Mutex<std::collections::VecDeque<tokio::time::Instant>>>,
    /// Latest observed sunlit `(solar_system_id, position, external_k)` in this session so shaded
    /// pre-departure thermal checks know the local sunlight temperature even before atlas frostline
    /// calibration (scoped within 1,000 km of the observed position).
    pub last_sunlit_k: Arc<std::sync::Mutex<Option<(u64, ghost_world::shapes::Vec3, f64)>>>,
    /// Poll interval while waiting for guided flight or wait steps.
    pub poll_interval: Duration,
    /// Maximum poll iterations for one guided flight leg before timing out.
    pub max_flight_polls: usize,
    /// Optional `watch.ndjson` telemetry sink for recording `psf_snapshot` certifier decisions.
    pub log: Option<LogSink>,
    /// Takes a line for a person who watches, about what happens now.
    pub tell: Option<fn(&str)>,
    /// Optional local persistent spatial atlas (remembered verified shades, stars, kill/hazard zones).
    pub atlas: Option<ghost_world::Atlas>,
    /// Where to look for a file with the wreck fields that [others know
    /// of](crate::exec::wreck_fields::wreck_table_beside).
    pub wreck_table: Option<PathBuf>,
    /// When the wrecks of the system are exchanged, as far as the daemon has seen it.
    pub wreck_clock: Option<WreckClock>,
    /// Optional daemon control file checked between steps and inside poll loops so `--stop` halts
    /// active missions and crafts immediately.
    pub control_file: Option<PathBuf>,
    /// Optional Pipe 1 `EventSignals` feed for immediate combat-event preemption and wakeup.
    pub signals: Option<Arc<EventSignals>>,
    /// Messages with the peers on the roster of gmind comms, for a step that agrees on something with another ship.
    pub messenger: Option<Arc<dyn crate::spar::Messenger>>,
    /// Optional coordinator check-in responder called periodically during coordinator missions.
    pub check_in: Option<Arc<dyn CheckInResponder>>,
    /// What the task that keeps the writer lease tells of it: that it was claimed anew, or is lost.
    pub heartbeat: Arc<LeaseHeartbeat>,
    /// Optional external timed collision/octree detour hook (`--detour-hook CMD`).
    pub detour_hook: Option<WaypointDetourHook>,
    /// Optional `stack.toml` manifest path monitored while a mission step is running so removing
    /// `active_goal_id` from the manifest interrupts the running step immediately.
    pub stack_file: Option<PathBuf>,
    /// Mtime-cached view of `stack_file` active mission IDs to avoid per-poll TOML parsing.
    pub stack_cache: Arc<StackManifestCache>,
    /// Mission ID in `stack_file` currently executing this delegated step. Leave unset for goals
    /// that are never listed there, such as the daemon's own `bingo-home` return.
    pub active_goal_id: Option<String>,
    /// True when `active_goal_id` is an `order_id`-backed script order (not listed in `stack.toml`,
    /// so `stop_asked` skips the `stack.toml` removal check while `MachineWork::beside` still runs).
    pub is_script_order: bool,
    /// True when the active mission/order explicitly carries `override_escape: true` (rescue order
    /// taking over from `EscapeMode`, bypassing 450 K pre-flight refusals while keeping anti-star
    /// hard stops and Thermal Salve protection active).
    pub override_escape: bool,
    /// Shared live flag set while the active mission's `on_escape` policy function chooses `stay`,
    /// updated every tick in `Session::shield` so already-running steps see mid-step transitions
    /// (both entering `stay` and returning to `default`) immediately.
    pub policy_override_escape: Arc<std::sync::atomic::AtomicBool>,
    /// Shared live flag set while the active mission's `on_stranger` (or `on_escape`) policy
    /// function chooses `stay` or `fight`, updated every tick in `Session::shield` so
    /// already-running steps do not overrule the mission on stranger/combat triggers (while
    /// keeping thermal and manual-stop checks active unless `escape_overridden()` is also true).
    pub policy_suppress_stranger_escape: Arc<std::sync::atomic::AtomicBool>,
    /// Optional live mid-step evaluator for the active mission's `on_stranger`/`on_escape`
    /// functions so blocking steps (`travel`, `route`, `cast`, `harvest`) react to mid-step
    /// transitions to/from `"stay"` on every live snapshot.
    pub live_policy: Option<LivePolicyHook>,
    /// True when the active mission defines `on_stranger` or `on_escape`, deferring blind Pipe 1
    /// `combat_signal` cuts in `pending_cut`/`check_signals` to `check_step_snapshot` so the
    /// policy function sees the stranger's identity and duel odds before deciding.
    pub policy_defers_combat_signal: bool,
    /// Shared `loss_forecast` tracker between the daemon loop (`Session::watch_loss_forecast`) and
    /// blocking step executors (`ExecContext::read`) so step-level alerts and clearing records stay
    /// in sync without duplicates or orphaned active records.
    pub loss_forecast: Arc<std::sync::Mutex<LossForecastTracker>>,
    /// Where ships were whose speed the game does not tell. The daemon loop and the step that flies go by the same, as
    /// one of them would else stop the ship over and over for a player whom the other has seen to be parked.
    pub ship_speeds: Arc<std::sync::Mutex<HashMap<String, ObservedShipSample>>>,
    /// Active planned flight path currently under way, shared between flight execution and the
    /// safety filter so PSF compares continuing on path against turning back to shade.
    pub planned_flight: Arc<std::sync::Mutex<Option<ghost_world::PlannedFlightPath>>>,
    /// Shared flight Shell-injury tracker emitting one `flight_shell_injuries` row after each
    /// flight that had a forecast or took real Shell injuries.
    pub flight_shell: Arc<std::sync::Mutex<FlightShellWatch>>,
    /// Whether the ship has online cast gear (updated by the daemon loop when fitted modules are
    /// read) so in-step and out-of-step `loss_forecast` compute identical `left_s`.
    pub has_cast_gear: Arc<std::sync::atomic::AtomicBool>,
    /// Runtime least-privilege scope ceiling from the active mission's `allow.scopes` block.
    /// Empty for internal daemon duties or unrestricted CLI `--step` commands.
    pub allowed_scopes: Vec<String>,
    /// What the mission that flies says of looting its kills (`None` = use `overlay.loot_kills`).
    pub loot_kills_override: Option<crate::kills::LootKills>,
    /// Optional fight-back policy override scoped to the currently active mission (`None` = use
    /// `overlay.when_attacked`). Never persisted; reverts automatically when the mission ends.
    pub when_attacked_override: Option<crate::duel::WhenAttacked>,
    /// Optional mission-level fuel reserve (kg, finite >= 0.0, including 0.0) replacing
    /// `overlay.fuel.escape_reserve_kg` for the active mission.
    pub fuel_reserve_kg: Option<f64>,
    /// Optional mission-level return-cast count (including 0) replacing
    /// `overlay.fuel.estimate_return_casts` for the active mission.
    pub return_casts: Option<u32>,
    /// Optional mission-level Shell injury limit for flights (`None` = no cap beyond Shell
    /// survival; `Some(0.0)` = refuse flights forecasting Shell injuries; `Some(n)` = accept up to
    /// `n` new injuries while the Shell survives).
    pub max_shell_injuries: Option<f64>,
    /// Optional number of online Leap engines to keep when trimming spare Leaps (`None` = keep 1
    /// when unboosted, or all booster-linked Leaps).
    pub max_online_leaps: Option<usize>,
    /// The share of fuel and charge, against time, in the choice between a Leap and the engines: what the `flight` under
    /// way says as its `economy`.
    pub flight_economy: f64,
    /// Lets casts commit below the bingo-fuel floor because they are part of the trip home.
    pub exempt_from_bingo: bool,
    /// The mission itself brings the ship home, so its casts keep only the escape reserve and no fuel for a way back.
    pub is_way_home: bool,
    /// The step under way and those of its mission after it, which tell how far from home it ends. Empty when unknown.
    pub steps_left: Vec<Step>,
    /// Lets casts go although they take somebody along, because the ship is in danger where it is.
    pub is_fleeing: bool,
    /// Where the mission has an escape from raiders cast first. When that cast is refused or fails, the escape goes where it
    /// would have gone without it.
    pub escape_to: Option<EscapePlace>,
    /// Keeps the ship from breaking its cast off for a Leap, because it casts for want of the charge for one.
    pub casts_anyway: bool,
    /// Lets a cast home go straight there although a stranger could follow it, because the ship cannot go by an [empty
    /// place](crate::exec::unseen) first.
    pub goes_straight: bool,
    /// The ships that the cast of this step has to take along, by their names or those of their pilots.
    pub along: Vec<String>,
    /// Where the beam last hit each rock. Runs with clones of the same options share it.
    pub faces: Arc<Faces>,
    /// Where the ship last saw each rock from, shared in the same way.
    pub rocks_seen: Arc<RocksSeen>,
    /// Where the ship was to find shade and stood in the sun, shared in the same way.
    pub no_shade: Arc<NoShade>,
    /// Per-session escape anti-repeat ring buffer and entropy counter.
    pub escape_memory: Arc<EscapeMemory>,
    /// The wrecks that a round leaves out, because one before it has been to them.
    pub known_wrecks: Vec<String>,
    /// How far the targets of the `kite_drill` that comes after the step under way may be. A travel to a ship that the
    /// game lists is over once that ship is within this reach and no Leap drives ours.
    pub drill_reach_m: Option<f64>,
    /// Preferred standoff distance (m) of the `kite_drill` that comes after the step under way.
    pub drill_standoff_m: Option<f64>,
    /// Whether an armed `kite_drill` follows later in the same mission (attack transit mode).
    pub has_following_drill: bool,
    /// Explicit player `pilot_id` targeted by a later `kite_drill` in the same mission.
    pub next_drill_pilot: Option<u64>,
    /// How far the step under way has come, shared by its tries.
    pub progress: Arc<Progress>,
    /// Where fight-back has seen the ship it shoots at, shared in the same way.
    pub fight_track: Arc<FightTrack>,
    /// When the ship switched its gun on for a fight that may come, shared in the same way.
    pub gun_power: Arc<GunPower>,
    /// Cargo fuel mass (kg) reserved for upcoming `can_put` delivery steps in the active mission.
    /// When positive, casts skip opportunistic post-landing tank top-ups and cap pre-cast safety
    /// refuels at the cast floor so delivery fuel is not drained into already-adequate fuel bays.
    pub reserved_cargo_fuel_kg: f64,
    /// Which running game client this is, by the id in its registry entry. One that starts again gets another.
    pub instance_id: Option<String>,
    /// When true (set by `Session` when `auto_escape` is enabled), a multi-laser cut interrupted by
    /// danger defers its `stop_mining` calls into `pending_beam_stops` so the escape's first order
    /// goes out immediately instead of waiting behind sequential 3 s `stop_mining` settle windows.
    pub defer_beam_stops_on_escape: bool,
    /// Mining laser module IDs left lit when a multi-laser cut broke off for an emergency escape.
    /// Drained once the ship has escaped, or immediately if the server refuses an escape order while
    /// beams are lit.
    pub pending_beam_stops: Arc<std::sync::Mutex<Vec<Value>>>,
    /// Weapon module IDs held by `cut_ship` whose `stop_weapon` cleanup must run after cancellation
    /// or drop so triggers are always released.
    pub pending_weapon_stops: Arc<std::sync::Mutex<Vec<Value>>>,
}

impl Default for RunOptions {
    fn default() -> Self {
        Self {
            dry_run: false,
            allow_raw_call: false,
            auto_escape: true,
            auto_resume: true,
            overlay: Arc::default(),
            limits: SafetyLimits::default(),
            client_pid: None,
            character_name: None,
            last_can_ball_id: Arc::new(std::sync::Mutex::new(None)),
            merged_section_ids: Vec::new(),
            delivered_section_id: Arc::new(std::sync::Mutex::new(None)),
            jettison_times: Arc::new(std::sync::Mutex::new(std::collections::VecDeque::new())),
            last_sunlit_k: Arc::new(std::sync::Mutex::new(None)),
            poll_interval: Duration::from_secs(2),
            max_flight_polls: 180,
            log: None,
            tell: None,
            atlas: None,
            wreck_table: None,
            wreck_clock: None,
            control_file: None,
            signals: None,
            messenger: None,
            check_in: None,
            heartbeat: Arc::default(),
            detour_hook: None,
            stack_file: None,
            stack_cache: Arc::default(),
            active_goal_id: None,
            is_script_order: false,
            override_escape: false,
            policy_override_escape: Arc::default(),
            policy_suppress_stranger_escape: Arc::default(),
            live_policy: None,
            policy_defers_combat_signal: false,
            loss_forecast: Arc::default(),
            ship_speeds: Arc::default(),
            planned_flight: Arc::default(),
            flight_shell: Arc::default(),
            has_cast_gear: Arc::default(),
            allowed_scopes: Vec::new(),
            loot_kills_override: None,
            when_attacked_override: None,
            fuel_reserve_kg: None,
            return_casts: None,
            max_shell_injuries: None,
            max_online_leaps: None,
            flight_economy: ghost_world::leap::DEFAULT_FLIGHT_ECONOMY,
            exempt_from_bingo: false,
            is_way_home: false,
            steps_left: Vec::new(),
            is_fleeing: false,
            escape_to: None,
            casts_anyway: false,
            goes_straight: false,
            along: Vec::new(),
            faces: Arc::default(),
            rocks_seen: Arc::default(),
            no_shade: Arc::default(),
            escape_memory: Arc::default(),
            known_wrecks: Vec::new(),
            drill_reach_m: None,
            drill_standoff_m: None,
            has_following_drill: false,
            next_drill_pilot: None,
            progress: Arc::default(),
            fight_track: Arc::default(),
            gun_power: Arc::default(),
            reserved_cargo_fuel_kg: 0.0,
            instance_id: None,
            defer_beam_stops_on_escape: false,
            pending_beam_stops: Arc::new(std::sync::Mutex::new(Vec::new())),
            pending_weapon_stops: Arc::new(std::sync::Mutex::new(Vec::new())),
        }
    }
}

impl RunOptions {
    /// The options of a run that goes by the pilot's settings.
    pub fn by(overlay: LocalOverlay) -> Self {
        let limits = overlay.tighten_limits(SafetyLimits::default());
        Self { limits, overlay: Arc::new(overlay), ..Self::default() }
    }

    pub fn out_of(avoid_zones: Vec<AvoidZone>) -> Self {
        Self::by(LocalOverlay { avoid_zones, ..LocalOverlay::default() })
    }

    /// True when the active mission carries static `override_escape: true` or its `on_escape`
    /// policy function currently suppresses built-in escape (`stay`).
    pub fn escape_overridden(&self) -> bool {
        self.override_escape
            || self
                .policy_override_escape
                .load(std::sync::atomic::Ordering::Acquire)
    }

    /// True while the active mission's `on_stranger` (or `on_escape`) policy function currently
    /// suppresses stranger/combat escape cuts (`stay` or `fight`).
    pub fn stranger_escape_suppressed(&self) -> bool {
        self.policy_suppress_stranger_escape
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Marks `flight_shell` as owned by `Session`, which flushes ended flights once post-arrival
    /// heat-injury cooling tails finish (or on next flight / shutdown).
    pub fn enable_session_flight_shell_watch(&self) {
        if let Ok(mut watch) = self.flight_shell.lock() {
            watch.managed_by_session = true;
        }
    }

    /// True when `Session` owns post-flight `flight_shell_injuries` flushing.
    pub fn is_flight_shell_managed_by_session(&self) -> bool {
        self.flight_shell.lock().is_ok_and(|w| w.managed_by_session)
    }

    /// True when a flight is currently tracked in `flight_shell`.
    pub fn has_pending_flight_shell(&self) -> bool {
        self.flight_shell.lock().is_ok_and(|w| w.pending.is_some())
    }

    /// Arms tracking for a top-level travel flight before `fly_to` is sent (`departed: false`) and
    /// returns an RAII [`FlightShellGuard`] that ends the row on any future drop. If an `await_shade`
    /// cast row is already open and the ship is still in hot sunlight (`!in_shade_or_cool`),
    /// attaches to that cast row so the post-landing flight to shade is measured together with the
    /// cast's forecast. When the ship is already in shade or cool space (`in_shade_or_cool`),
    /// closes any open `await_shade` cast row and arms a fresh row for the new travel. A replaced
    /// row is marked `completed: false` when `heat_triggered` is still `true`.
    pub fn arm_flight_shell(
        &self,
        source: &'static str,
        shell_before: f64,
        shell_cap: f64,
        forecast: f64,
        in_shade_or_cool: bool,
        heat_triggered: bool,
    ) -> FlightShellGuard {
        let cap = shell_cap.max(1.0);
        let mut attached_to_cast = false;
        let prev = self.flight_shell.lock().ok().and_then(|mut w| {
            if !in_shade_or_cool
                && let Some(existing) = w.pending.as_mut()
                && existing.departed
                && existing.await_shade
                && existing.ended
            {
                existing.ended = false;
                attached_to_cast = true;
                return None;
            }
            w.pending.replace(PendingFlightShell {
                source,
                shell_before,
                shell_cap: cap,
                forecast: if forecast.is_finite() { forecast.max(0.0) } else { 0.0 },
                departed: false,
                ended: false,
                completed: false,
                await_shade: false,
            })
        });
        if let Some(prev) = prev
            && prev.departed
        {
            let completed = !heat_triggered
                && ((prev.ended && prev.completed && !prev.await_shade)
                    || (prev.await_shade && in_shade_or_cool));
            self.emit_flight_shell_row(&prev, shell_before, cap, completed);
        }
        FlightShellGuard {
            options: self.clone(),
            attached_to_cast,
            finished: false,
        }
    }

    /// Closes an open `await_shade` cast row as soon as the ship is in shade or cool space and no
    /// longer `heat_triggered` (or hit Shell cap), even while an attached travel/escape is still
    /// running. Returns `true` when an awaiting cast row was flushed.
    pub fn settle_awaiting_cast_shell(
        &self,
        shell_now: f64,
        shell_cap: f64,
        heat_triggered: bool,
        in_shade_or_cool: bool,
    ) -> bool {
        let cap = shell_cap.max(1.0);
        let ready = self.flight_shell.lock().ok().and_then(|mut w| {
            let should_flush = w.pending.as_ref().is_some_and(|p| {
                p.departed
                    && p.await_shade
                    && (shell_now >= cap || (!heat_triggered && in_shade_or_cool))
            });
            if should_flush { w.pending.take() } else { None }
        });
        if let Some(done) = ready {
            self.emit_flight_shell_row(&done, shell_now, cap, in_shade_or_cool);
            true
        } else {
            false
        }
    }

    /// Marks the currently armed flight as having actually left (after `fly_to` succeeds).
    pub fn mark_flight_shell_departed(&self) {
        if let Ok(mut w) = self.flight_shell.lock()
            && let Some(pending) = w.pending.as_mut()
        {
            pending.departed = true;
        }
    }

    /// Records a cast that actually landed. Inside a daemon session (`managed_by_session`), keeps
    /// the row open with `await_shade: true` so the post-landing Leap/escape to shade and its
    /// cooling tail are measured in the same row as `forecast_cast_commit`. `heat_triggered` is
    /// the ship's state before the commit; any previous pending row replaced while it is `true`
    /// is emitted as `completed: false`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_landed_cast_shell(
        &self,
        source: &'static str,
        shell_before: f64,
        shell_cap: f64,
        forecast: f64,
        shell_after: f64,
        in_shade_or_cool: bool,
        heat_triggered: bool,
    ) {
        let cap = shell_cap.max(1.0);
        let row = PendingFlightShell {
            source,
            shell_before,
            shell_cap: cap,
            forecast: if forecast.is_finite() { forecast.max(0.0) } else { 0.0 },
            departed: true,
            ended: true,
            completed: true,
            await_shade: !in_shade_or_cool,
        };
        let mut immediate = None;
        let prev = self.flight_shell.lock().ok().and_then(|mut w| {
            let prev = w.pending.take();
            if w.managed_by_session {
                w.pending = Some(row);
            } else {
                immediate = Some(row);
            }
            prev
        });
        if let Some(prev) = prev
            && prev.departed
        {
            let completed = !heat_triggered && prev.ended && prev.completed && !prev.await_shade;
            self.emit_flight_shell_row(&prev, shell_before, cap, completed);
        }
        if let Some(done) = immediate {
            self.emit_flight_shell_row(&done, shell_after, cap, in_shade_or_cool);
        }
    }

    /// Starts tracking an escape flight. When an `await_shade` cast row is already open (the ship
    /// just landed from a hot cast and `EscapeMode` is flying the post-landing Leap to shade),
    /// merges into that cast row instead of splitting the cast forecast and recovery injuries.
    /// Any previous pending row replaced while `heat_triggered` is `true` is emitted as
    /// `completed: false`.
    pub fn begin_escape_flight_shell(
        &self,
        shell_before: f64,
        shell_cap: f64,
        forecast: f64,
        heat_triggered: bool,
    ) {
        let cap = shell_cap.max(1.0);
        let prev = self.flight_shell.lock().ok().and_then(|mut w| {
            if let Some(existing) = w.pending.as_mut()
                && existing.departed
                && existing.await_shade
            {
                existing.ended = false;
                return None;
            }
            w.pending.replace(PendingFlightShell {
                source: "escape",
                shell_before,
                shell_cap: cap,
                forecast: if forecast.is_finite() { forecast.max(0.0) } else { 0.0 },
                departed: true,
                ended: false,
                completed: false,
                await_shade: false,
            })
        });
        if let Some(prev) = prev
            && prev.departed
        {
            let completed = !heat_triggered && prev.ended && prev.completed && !prev.await_shade;
            self.emit_flight_shell_row(&prev, shell_before, cap, completed);
        }
    }

    /// Marks the active tracked flight (e.g. escape) as ended. Standalone runs log immediately;
    /// daemon sessions keep waiting until `!heat_triggered` (and shade if `await_shade`).
    pub fn finish_flight_shell(&self, completed: bool, shell_after: f64, shell_cap: f64) {
        let immediate = self.flight_shell.lock().ok().and_then(|mut w| {
            let pending = w.pending.as_mut()?;
            if !pending.departed {
                w.pending = None;
                return None;
            }
            pending.ended = true;
            pending.completed = completed;
            if !completed {
                pending.await_shade = false;
            }
            if w.managed_by_session {
                None
            } else {
                w.pending.take()
            }
        });
        if let Some(done) = immediate {
            self.emit_flight_shell_row(&done, shell_after, shell_cap.max(1.0), done.completed);
        }
    }

    fn finish_guarded_flight_shell(
        &self,
        completed: bool,
        attached_to_cast: bool,
        shell_after: f64,
        shell_cap: f64,
    ) {
        let immediate = self.flight_shell.lock().ok().and_then(|mut w| {
            let pending = w.pending.as_mut()?;
            if attached_to_cast && !pending.await_shade {
                return None;
            }
            if !pending.departed {
                w.pending = None;
                return None;
            }
            pending.ended = true;
            pending.completed = completed;
            if !completed {
                pending.await_shade = false;
            }
            if w.managed_by_session {
                None
            } else {
                w.pending.take()
            }
        });
        if let Some(done) = immediate {
            self.emit_flight_shell_row(&done, shell_after, shell_cap.max(1.0), done.completed);
        }
    }

    fn drop_guarded_flight_shell(&self, attached_to_cast: bool) {
        if let Ok(mut w) = self.flight_shell.lock() {
            if attached_to_cast
                && w.pending.as_ref().is_none_or(|p| !p.await_shade)
            {
                return;
            }
            let clear = w
                .pending
                .as_ref()
                .is_some_and(|p| !p.departed && !attached_to_cast);
            if clear {
                w.pending = None;
            } else if let Some(pending) = w.pending.as_mut() {
                // If an escape already superseded this travel, do not clobber the escape row.
                if pending.source != "escape" && !pending.ended {
                    pending.ended = true;
                    pending.completed = false;
                    pending.await_shade = false;
                }
            }
        }
    }

    /// Called on each `Session` observe tick; flushes an ended flight (or an `await_shade` cast
    /// row that has reached shade/cool space even while an attached flight runs on) once heat
    /// injuries are no longer accruing (`!heat_triggered`) or the Shell hit its cap.
    pub fn poll_flight_shell(
        &self,
        shell_now: f64,
        shell_cap: f64,
        heat_triggered: bool,
        in_shade_or_cool: bool,
    ) {
        let cap = shell_cap.max(1.0);
        let ready = self.flight_shell.lock().ok().and_then(|mut w| {
            let should_flush = w.pending.as_ref().is_some_and(|p| {
                p.departed
                    && (p.ended || p.await_shade)
                    && (shell_now >= cap
                        || (!heat_triggered && (!p.await_shade || in_shade_or_cool)))
            });
            if should_flush { w.pending.take() } else { None }
        });
        if let Some(done) = ready {
            let completed =
                (done.completed || done.await_shade) && (!done.await_shade || in_shade_or_cool);
            self.emit_flight_shell_row(&done, shell_now, cap, completed);
        }
    }

    /// Flushes any tracked departed flight unconditionally (used on session shutdown or ship loss).
    pub fn flush_flight_shell(
        &self,
        shell_now: f64,
        shell_cap: f64,
        in_shade_or_cool: bool,
        force_incomplete: bool,
    ) {
        let pending = self.flight_shell.lock().ok().and_then(|mut w| w.pending.take());
        if let Some(done) = pending
            && done.departed
        {
            let completed = !force_incomplete
                && done.ended
                && done.completed
                && (!done.await_shade || in_shade_or_cool);
            self.emit_flight_shell_row(&done, shell_now, shell_cap.max(1.0), completed);
        }
    }

    fn emit_flight_shell_row(
        &self,
        flight: &PendingFlightShell,
        shell_after: f64,
        shell_cap: f64,
        completed: bool,
    ) {
        let real = (shell_after - flight.shell_before).max(0.0);
        if flight.forecast <= 0.01 && real <= 0.01 {
            return;
        }
        let r1 = |v: f64| (v * 10.0).round() / 10.0;
        self.log_decision(
            "flight_shell_injuries",
            json!({
                "source": flight.source,
                "forecast": r1(flight.forecast),
                "real": r1(real),
                "shell_before": r1(flight.shell_before),
                "shell_after": r1(shell_after),
                "shell_cap": r1(shell_cap.max(flight.shell_cap)),
                "completed": completed,
            }),
        );
    }

    /// Queues lit mining laser IDs to be stopped after the escape's first order has gone out (or
    /// immediately on escape refusal fallback).
    pub fn defer_beam_stops(&self, module_ids: Vec<Value>) {
        if module_ids.is_empty() {
            return;
        }
        let Ok(mut pending) = self.pending_beam_stops.lock() else {
            return;
        };
        for id in module_ids {
            if !pending.contains(&id) {
                pending.push(id);
            }
        }
    }

    /// True when one or more mining lasers are still awaiting deferred `stop_mining` cleanup.
    pub fn has_pending_beam_stops(&self) -> bool {
        self.pending_beam_stops
            .lock()
            .is_ok_and(|pending| !pending.is_empty())
    }

    /// Stops every deferred mining laser in `pending_beam_stops`, clearing the queue first so
    /// the lock is never held across an `.await`.
    pub async fn drain_pending_beam_stops(&self, client: &mut impl gmind_client::GhostClient) {
        let ids: Vec<Value> = match self.pending_beam_stops.lock() {
            Ok(mut pending) => std::mem::take(&mut *pending),
            Err(_) => return,
        };
        for id in ids {
            let _ = client.call("stop_mining", json!({"module_id": id})).await;
        }
    }

    /// Queues held beam weapon module IDs to be released with `stop_weapon` on cleanup.
    pub fn defer_weapon_stops(&self, module_ids: Vec<Value>) {
        if module_ids.is_empty() {
            return;
        }
        let Ok(mut pending) = self.pending_weapon_stops.lock() else {
            return;
        };
        for id in module_ids {
            if !pending.contains(&id) {
                pending.push(id);
            }
        }
    }

    /// True when one or more held beam weapons are still awaiting deferred `stop_weapon` cleanup.
    pub fn has_pending_weapon_stops(&self) -> bool {
        self.pending_weapon_stops
            .lock()
            .is_ok_and(|pending| !pending.is_empty())
    }

    /// Releases every deferred beam weapon in `pending_weapon_stops`, clearing the queue first so
    /// the lock is never held across an `.await`.
    pub async fn drain_pending_weapon_stops(&self, client: &mut impl gmind_client::GhostClient) {
        let ids: Vec<Value> = match self.pending_weapon_stops.lock() {
            Ok(mut pending) => std::mem::take(&mut *pending),
            Err(_) => return,
        };
        for id in ids {
            let _ = client.call("stop_weapon", json!({"module_id": id})).await;
        }
    }

    /// Re-evaluates the attached mission `on_stranger`/`on_escape` hook against `snap`, updating
    /// the live `AtomicBool` flags immediately and returning an interrupt reason when the policy
    /// actively requests `escape`, `fight`, or `stop`.
    pub fn evaluate_live_policy(&self, snap: &SafetySnapshot) -> Option<String> {
        let hook = self.live_policy.as_ref()?;
        let verdict = (hook.0)(snap);
        self.policy_override_escape
            .store(verdict.suppress_all_escape, std::sync::atomic::Ordering::Release);
        self.policy_suppress_stranger_escape
            .store(verdict.suppress_stranger_escape, std::sync::atomic::Ordering::Release);
        verdict.interrupt_reason
    }

    /// Effective `when_attacked` rule: active mission override when present, else `overlay.when_attacked`.
    pub fn when_attacked(&self) -> crate::duel::WhenAttacked {
        self.when_attacked_override.unwrap_or(self.overlay.when_attacked)
    }

    /// Whether the ship loots what its kills leave, and its limits for that: what the mission that flies says, or else the
    /// overlay.
    pub fn loot_kills(&self) -> crate::kills::LootKills {
        self.loot_kills_override.unwrap_or(self.overlay.loot_kills)
    }

    /// True when the active mission explicitly replaces either `fuel_reserve_kg` or `return_casts`.
    pub fn has_fuel_override(&self) -> bool {
        self.fuel_reserve_kg.is_some() || self.return_casts.is_some()
    }

    /// Effective fuel reserve (kg): mission override when set, else `overlay.fuel.effective_escape_reserve_kg()`.
    pub fn effective_fuel_reserve_kg(&self) -> f64 {
        self.fuel_reserve_kg
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or_else(|| self.overlay.fuel.effective_escape_reserve_kg())
    }

    /// Effective new-Shell-injury budget for the flight planner (`None` = unbounded beyond Shell
    /// survival; `Some(n)` = accept up to `n` new Shell injuries).
    pub fn effective_max_shell_injuries(&self) -> f64 {
        self.max_shell_injuries
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(f64::INFINITY)
    }

    /// Effective return casts: mission override when set, else 0 on a mission that brings the ship
    /// home (`is_way_home`), else those that [`FuelPolicy::trip_casts`](crate::fuel::FuelPolicy::trip_casts) keeps for the
    /// steps after the one under way. That one leaves the ship at `pos` in the system `landing`, `None` when unknown.
    pub fn effective_return_casts(&self, landing: Option<u64>, pos: Option<Vec3>) -> u32 {
        if let Some(casts) = self.return_casts {
            return casts;
        }
        if self.is_way_home {
            return 0;
        }
        self.trip_after_step(landing, pos).kept
    }

    /// What the steps after the one under way take, when that one leaves the ship at `pos` in the system `landing`.
    pub fn trip_after_step(&self, landing: Option<u64>, pos: Option<Vec3>) -> crate::fuel::TripCasts<'_> {
        let next = self.steps_left.len().min(1);
        self.overlay.fuel.trip_casts(self.atlas.as_ref(), &self.steps_left, next, landing, pos)
    }

    /// The system that the ship is in after a cast from the system `here`. One to a Stargate counts as the jump through
    /// it, unless the step under way is only that cast. `None` for another system that nobody knows, or from which nobody
    /// knows the way home, as the home system is not known.
    pub fn system_after_cast(&self, here: u64, gate_to: Option<&str>, target_id: Option<u64>) -> Option<u64> {
        let (fuel, atlas) = (&self.overlay.fuel, self.atlas.as_ref());
        let only_casts = matches!(self.steps_left.first(), Some(Step::Cast { .. } | Step::DuoCast { .. }));
        let to = match gate_to.filter(|_| !only_casts) {
            Some(name) => fuel.system_id_of(name, atlas),
            None => match target_id.filter(|id| *id != here && fuel.is_system(*id, atlas)) {
                Some(id) => Some(id),
                None => return Some(here),
            },
        };
        to.filter(|_| fuel.home_id(atlas).is_some())
    }

    /// What is known so far of ships whose speed the game does not tell.
    pub fn known_ship_speeds(&self) -> HashMap<String, ObservedShipSample> {
        self.ship_speeds.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }

    /// Keeps what a look told of ships whose speed the game does not tell.
    pub fn keep_ship_speeds(&self, samples: HashMap<String, ObservedShipSample>) {
        *self.ship_speeds.lock().unwrap_or_else(PoisonError::into_inner) = samples;
    }

    /// Records the latest observed sunlit external temperature at `position` in `solar_system_id`.
    pub fn note_sunlit_temp(
        &self,
        solar_system_id: u64,
        position: Option<ghost_world::shapes::Vec3>,
        external_k: f64,
    ) {
        let Some(pos) = position else {
            return;
        };
        if solar_system_id == 0 || !external_k.is_finite() || external_k <= 0.0 {
            return;
        }
        if let Ok(mut guard) = self.last_sunlit_k.lock() {
            *guard = Some((solar_system_id, pos, external_k));
        }
    }

    /// Returns the latest observed sunlit external temperature for `solar_system_id` when `here` is
    /// within local range (`<= 1,000 km`) of where it was measured so a stale inner-system reading
    /// never overrides a distant outer-belt location in the same solar system.
    pub fn known_sunlit_k(
        &self,
        solar_system_id: u64,
        here: ghost_world::shapes::Vec3,
    ) -> Option<f64> {
        const LOCAL_SUNLIT_RANGE_M: f64 = 1_000_000.0;
        self.last_sunlit_k.lock().ok().and_then(|g| {
            (*g).filter(|(sys, pos, _)| {
                *sys == solar_system_id
                    && ghost_world::shapes::norm(ghost_world::shapes::sub(here, *pos))
                        <= LOCAL_SUNLIT_RANGE_M
            })
            .map(|(_, _, k)| k)
        })
    }

    /// Writes a decision into the log, if there is one.
    pub fn log_decision(&self, what: &str, payload: Value) {
        if let Some(sink) = &self.log {
            sink.write("decision", what, payload);
        }
    }

    /// Says to a person who watches what happens now.
    pub fn say(&self, line: &str) {
        if let Some(tell) = self.tell {
            tell(line);
        }
    }

    /// Adds the shade that the atlas knows of in this system, and leaves out where the ship found none.
    pub fn add_known_shade(&self, solar_system_id: u64, ws: &mut WorldState) {
        if let Some(ref atlas) = self.atlas {
            atlas.populate_world_state(solar_system_id, ws);
        }
        self.no_shade.leave_out(solar_system_id, ws);
    }

    /// Avoid zones enforced for destinations on this step: empty on the way home (`exempt_from_bingo`).
    pub fn effective_avoid_zones(&self) -> &[crate::overlay::AvoidZone] {
        if self.exempt_from_bingo { &[] } else { &self.overlay.avoid_zones }
    }

    /// Refuses a destination inside one of the overlay's avoid zones. The way home stays open, and escapes do not ask.
    pub fn check_destination(&self, solar_system_id: u64, point: [f64; 3]) -> Result<()> {
        match avoided(&self.overlay.avoid_zones, solar_system_id, point) {
            Some(why) if !self.exempt_from_bingo => bail!(why),
            _ => Ok(()),
        }
    }
}

/// What a step of a flight has come to, or would do in a dry run.
#[derive(Debug, Clone, Serialize)]
pub struct StepOutcome {
    /// The mission that the step belongs to.
    pub mission: String,
    pub index: usize,
    pub step: String,
    pub status: String,
    pub detail: Value,
}

/// A mission that was given up, at which step and why.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FailedMission {
    pub mission: String,
    pub error: String,
}

impl fmt::Display for FailedMission {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}: {}", self.mission, self.error)
    }
}

/// Makes the future of a step on the heap. Made in `execute_step` itself, those of all kinds of steps would take their
/// room on the stack while any step runs.
#[inline(never)]
pub fn on_heap<F: Future>(step: impl FnOnce() -> F) -> std::pin::Pin<Box<F>> {
    Box::pin(step())
}

/// Whether a jump casts to its gate, which `is_far` from where the ship is now, after the steps `before` it.
pub fn casts_to_gate<'a>(
    gate_to: Option<&str>,
    is_far: bool,
    before: impl DoubleEndedIterator<Item = &'a Step>,
) -> bool {
    match before.rev().find(|step| step.goes_far()) {
        None => is_far,
        Some(Step::Cast { gate_to: Some(at), .. }) => gate_to.is_some_and(|to| !to.eq_ignore_ascii_case(at)),
        // An id in front of a jump is that of its gate.
        Some(Step::Cast { target_id: Some(_), .. }) => false,
        Some(_) => gate_to.is_some(),
    }
}

/// The most casts that `steps` take fuel for. How many a `go_home` flies depends on where home is, so the caller gives
/// that as `casts_home`. A wreck round is left out, because it casts for as long as its fuel lasts.
pub fn most_casts(steps: &[MissionStep], casts_home: usize) -> usize {
    let casts = steps.iter().enumerate().map(|(idx, step)| match &step.step {
        Step::Cast { .. } => 1,
        // Only the game knows whether the gate of a first jump is near.
        Step::Jump { gate_to, .. } => {
            let before = steps[..idx].iter().map(|step| &step.step);
            usize::from(casts_to_gate(gate_to.as_deref(), gate_to.is_some(), before))
        }
        Step::Extract { cast_away, .. } => usize::from(*cast_away != Some(false)),
        Step::Flight(FlightTo::Home { .. }) => casts_home,
        _ => 0,
    });
    casts.sum()
}

/// Whether `command` is a strictly read-only Ghost Protocol `observe`-scope query safe to run via
/// `Step::Inspect` (including in strict/co-pilot missions). Excludes `observe`-scope commands that
/// dismiss UI state, answer prompts, or build transactions.
pub fn is_read_only_observe_command(command: &str) -> bool {
    let cmd = command.trim();
    if gmind_client::catalog::scope_of(cmd) != Some("observe") {
        return false;
    }
    if matches!(
        cmd,
        "answer_prompt"
            | "build_move_call"
            | "dismiss_keeper_message"
            | "get_chain_account"
            | "get_wallet"
            | "get_wallet_overview"
            | "list_contacts"
            | "list_keys"
            | "list_notifications"
            | "list_wallet_transactions"
            | "read_dapp_page"
            | "restart_tutorial"
            | "skip_objective"
            | "skip_tutorial"
    ) {
        return false;
    }
    cmd.starts_with("get_")
        || cmd.starts_with("list_")
        || matches!(
            cmd,
            "available_commands"
                | "audit_tribe_member"
                | "check_placement"
                | "find_character"
                | "find_services"
                | "look_around"
                | "preview_recipe"
                | "show_info"
        )
}

/// Whether a game message or error string says our own ship's cloak is blocking an action
/// (excluding target-cloaked lock refusals such as `DeniedTargetingTargetCloaked`).
pub fn is_self_cloak_error(text: &str) -> bool {
    let low = text.to_ascii_lowercase();
    if low.contains("targetcloaked")
        || low.contains("target_cloaked")
        || low.contains("target is cloaked")
    {
        return false;
    }
    low.contains("cloaking")
        || low.contains("whilecloaked")
        || low.contains("while_cloaked")
        || low.contains("while cloaked")
        || low.contains("deniedtargetingcloaked")
}

pub fn is_cutting_laser_name(name: &str) -> bool {
    name.to_ascii_lowercase().contains("cutting laser")
}

pub fn is_beam_weapon_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("cutting laser") || lower.contains("needle")
}

pub fn target_is_beam_weapon(target: &ModuleTarget) -> bool {
    match target {
        ModuleTarget::ByName(name) => is_beam_weapon_name(name),
        ModuleTarget::ByType(by) => is_beam_weapon_name(&by.type_name),
        ModuleTarget::ById(_) => false,
    }
}

/// Effective firing range (m) for a `kite_drill` weapon, including Cutting Lasers (`LASER_KILL_RANGE_M`).
/// Kept separate from `ghost_world::wire::combat_weapon_range_m` so `gun_power` does not power down
/// mining ships' Cutting Lasers at rest.
pub fn drill_weapon_range_m(name: &str) -> Option<f64> {
    if is_cutting_laser_name(name) {
        Some(ghost_world::cast::LASER_KILL_RANGE_M)
    } else {
        ghost_world::wire::combat_weapon_range_m(name)
    }
}

/// Default firing reach (m) for a `kite_drill` step when `max_range_m` is omitted.
pub fn default_drill_reach_m(weapon: Option<&ModuleTarget>) -> f64 {
    let name = match weapon {
        Some(ModuleTarget::ByName(name)) => Some(name.as_str()),
        Some(ModuleTarget::ByType(by)) => Some(by.type_name.as_str()),
        Some(ModuleTarget::ById(_)) | None => None,
    };
    name.and_then(drill_weapon_range_m)
        .map(|reach| reach.min(DRILL_MAX_RANGE_M))
        .unwrap_or(DRILL_MAX_RANGE_M)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn test_log_path(tag: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("gmind_run_options_{tag}_{}_{n}.ndjson", std::process::id()))
    }

    fn read_decisions(path: &std::path::Path) -> Vec<Value> {
        std::fs::read_to_string(path)
            .unwrap_or_default()
            .lines()
            .filter_map(|line| serde_json::from_str::<Value>(line).ok())
            .filter(|row| row["kind"] == "decision" && row["name"] == "flight_shell_injuries")
            .map(|row| row["payload"].clone())
            .collect()
    }

    #[test]
    fn flight_shell_watch_logs_standalone_waits_for_cooling_tail_in_session_and_skips_zero() {
        let path = test_log_path("flight_shell");
        let _ = std::fs::remove_file(&path);
        let sink = LogSink::spawn(&path, "test").unwrap();

        // 1. Standalone: unarmed (refused before departure) and zero-forecast zero-real emit nothing.
        let opts = RunOptions { log: Some(sink.clone()), ..RunOptions::default() };
        {
            let _refused = opts.arm_flight_shell("travel", 5.0, 100.0, 9.0, true, false);
        }
        {
            let zero = opts.arm_flight_shell("travel", 5.0, 100.0, 0.0, true, false);
            opts.mark_flight_shell_departed();
            zero.finish(true, 5.0, 100.0);
        }
        {
            let flown = opts.arm_flight_shell("travel", 5.0, 100.0, 8.4, true, false);
            opts.mark_flight_shell_departed();
            flown.finish(true, 11.0, 100.0);
        }
        sink.flush();
        let rows = read_decisions(&path);
        assert_eq!(rows.len(), 1, "expected 1 standalone row: {rows:?}");
        assert_eq!(rows[0]["source"], "travel");
        assert_eq!(rows[0]["forecast"], 8.4);
        assert_eq!(rows[0]["real"], 6.0);
        assert_eq!(rows[0]["shell_before"], 5.0);
        assert_eq!(rows[0]["completed"], true);

        // 2. Session-managed: waits while heat_triggered is true, then logs full cooling-tail cost.
        opts.enable_session_flight_shell_watch();
        {
            let g = opts.arm_flight_shell("travel", 11.0, 100.0, 12.5, true, false);
            opts.mark_flight_shell_departed();
            g.finish(true, 16.0, 100.0);
        }
        opts.poll_flight_shell(18.0, 100.0, true, true);
        sink.flush();
        assert_eq!(read_decisions(&path).len(), 1, "must wait while heat_triggered is still true");
        opts.poll_flight_shell(21.0, 100.0, false, true);
        sink.flush();
        let rows = read_decisions(&path);
        assert_eq!(rows.len(), 2, "expected cooling-tail row once !heat_triggered: {rows:?}");
        assert_eq!(rows[1]["forecast"], 12.5);
        assert_eq!(rows[1]["real"], 10.0);
        assert_eq!(rows[1]["shell_before"], 11.0);
        assert_eq!(rows[1]["shell_after"], 21.0);
        assert_eq!(rows[1]["completed"], true);

        // 3. Hot cast landing in sun stays open across cold poll + follow-up travel to shade -> ONE row.
        opts.record_landed_cast_shell("cast", 21.0, 100.0, 20.0, 21.0, false, false);
        opts.poll_flight_shell(21.0, 100.0, false, false);
        sink.flush();
        assert_eq!(read_decisions(&path).len(), 2, "hot cast must wait until ship reaches shade");
        {
            let g = opts.arm_flight_shell("travel", 21.0, 100.0, 0.0, false, false);
            opts.mark_flight_shell_departed();
            g.finish(true, 35.0, 100.0);
        }
        opts.poll_flight_shell(39.0, 100.0, false, true);
        sink.flush();
        let rows = read_decisions(&path);
        assert_eq!(rows.len(), 3, "hot cast + recovery travel must produce ONE merged row: {rows:?}");
        assert_eq!(
            (&rows[2]["source"], &rows[2]["forecast"], &rows[2]["real"], &rows[2]["shell_before"], &rows[2]["completed"]),
            (&json!("cast"), &json!(20.0), &json!(18.0), &json!(21.0), &json!(true))
        );

        // 4. Dropped guard (cancellation) closes row incomplete immediately so later standing injuries are not counted.
        {
            let _cancelled = opts.arm_flight_shell("travel", 39.0, 100.0, 5.0, true, false);
            opts.mark_flight_shell_departed();
        }
        opts.poll_flight_shell(39.0, 100.0, false, false);
        opts.poll_flight_shell(61.0, 100.0, false, true);
        sink.flush();
        let rows = read_decisions(&path);
        assert_eq!(rows.len(), 4, "cancelled flight must flush before later standing injuries: {rows:?}");
        assert_eq!(
            (&rows[3]["source"], &rows[3]["forecast"], &rows[3]["real"], &rows[3]["completed"]),
            (&json!("travel"), &json!(5.0), &json!(0.0), &json!(false))
        );

        // 5. Escape interrupting an in-flight travel closes travel as completed=false and tracks escape.
        let _interrupted = opts.arm_flight_shell("travel", 61.0, 100.0, 4.0, true, false);
        opts.mark_flight_shell_departed();
        opts.begin_escape_flight_shell(64.0, 100.0, 6.2, false);
        drop(_interrupted);
        opts.finish_flight_shell(true, 68.0, 100.0);
        opts.flush_flight_shell(69.0, 100.0, true, false);
        sink.flush();
        let rows = read_decisions(&path);
        assert_eq!(rows.len(), 6, "expected interrupted travel + escape rows: {rows:?}");
        assert_eq!(
            (&rows[4]["source"], &rows[4]["forecast"], &rows[4]["real"], &rows[4]["completed"]),
            (&json!("travel"), &json!(4.0), &json!(3.0), &json!(false))
        );
        assert_eq!(
            (&rows[5]["source"], &rows[5]["forecast"], &rows[5]["real"], &rows[5]["completed"]),
            (&json!("escape"), &json!(6.2), &json!(5.0), &json!(true))
        );

        // 6. Hot cast settles at shade stop even while an attached travel runs, and a subsequent
        //    travel departing from shade gets its own separate row with its own forecast.
        opts.record_landed_cast_shell("cast", 0.0, 100.0, 11.1, 0.0, false, false);
        let mut attached = opts.arm_flight_shell("travel", 0.0, 100.0, 29.0, false, false);
        assert!(attached.is_attached_to_cast());
        opts.mark_flight_shell_departed();
        assert!(!opts.settle_awaiting_cast_shell(10.0, 100.0, true, true));
        assert!(opts.settle_awaiting_cast_shell(13.0, 100.0, false, true));
        attached.disarm();
        {
            let next = opts.arm_flight_shell("travel", 13.0, 100.0, 29.0, true, false);
            assert!(!next.is_attached_to_cast());
            opts.mark_flight_shell_departed();
            next.finish(true, 34.0, 100.0);
        }
        opts.poll_flight_shell(34.0, 100.0, false, true);
        sink.flush();
        let rows = read_decisions(&path);
        assert_eq!(rows.len(), 8, "expected separate cast + travel rows: {rows:?}");
        assert_eq!(
            (&rows[6]["source"], &rows[6]["forecast"], &rows[6]["real"], &rows[6]["completed"]),
            (&json!("cast"), &json!(11.1), &json!(13.0), &json!(true))
        );
        assert_eq!(
            (&rows[7]["source"], &rows[7]["forecast"], &rows[7]["real"], &rows[7]["shell_before"], &rows[7]["completed"]),
            (&json!("travel"), &json!(29.0), &json!(21.0), &json!(13.0), &json!(true))
        );

        // 7. A finished row replaced while heat_triggered is still true is emitted incomplete.
        {
            let g = opts.arm_flight_shell("travel", 34.0, 100.0, 11.5, true, false);
            opts.mark_flight_shell_departed();
            g.finish(true, 34.0, 100.0);
        }
        opts.record_landed_cast_shell("cast", 34.0, 100.0, 5.4, 34.0, true, true);
        opts.poll_flight_shell(39.0, 100.0, false, true);
        sink.flush();
        let rows = read_decisions(&path);
        assert_eq!(rows.len(), 10, "expected incomplete travel + cast rows: {rows:?}");
        assert_eq!(
            (&rows[8]["source"], &rows[8]["forecast"], &rows[8]["real"], &rows[8]["completed"]),
            (&json!("travel"), &json!(11.5), &json!(0.0), &json!(false))
        );
        assert_eq!(
            (&rows[9]["source"], &rows[9]["forecast"], &rows[9]["real"], &rows[9]["completed"]),
            (&json!("cast"), &json!(5.4), &json!(5.0), &json!(true))
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn estimate_shade_time_s_respects_barred_leap_and_capacitor() {
        let mut ws = ghost_world::safety_filter::WorldState {
            pos: [0.0, 0.0, 0.0],
            vel: [0.0, 0.0, 0.0],
            external_k: 620.0,
            overheat_at_k: 500.0,
            cap_mj: 1_000.0,
            ..Default::default()
        };
        ws.ship_params.has_online_leap = true;
        ws.ship_params.leap_speed_mps = 10_000.0;
        ws.ship_params.cruise_speed_mps = 100.0;
        ws.ship_params.leap_cap_drain_mw = 20.0;
        let shade = Some([35_000.0, 0.0, 0.0]);

        let leap_s = estimate_shade_time_s(&ws, shade, 0.0, true, false, true).unwrap();
        let barred_s = estimate_shade_time_s(&ws, shade, 0.0, true, false, false).unwrap();
        assert!(
            barred_s > leap_s + 200.0,
            "barred Leap must estimate sublight flight time, not Leap time (leap={leap_s}s, barred={barred_s}s)"
        );

        // Low capacitor (40 MJ at 20 MW = 2 s of Leap = 20 km) forces the remaining distance at sublight.
        ws.cap_mj = 40.0;
        let low_cap_s = estimate_shade_time_s(&ws, shade, 0.0, true, false, true).unwrap();
        assert!(
            low_cap_s > leap_s + 100.0 && low_cap_s < barred_s,
            "low capacitor must price unpowered remainder at sublight (leap={leap_s}s, low_cap={low_cap_s}s, barred={barred_s}s)"
        );
    }

    #[test]
    fn loss_forecast_does_not_clear_heat_while_leaping_or_coasting_through_shade() {
        let path = test_log_path("loss_forecast_cold_reading");
        let _ = std::fs::remove_file(&path);
        let sink = LogSink::spawn(&path, "test").unwrap();
        let opts = RunOptions { log: Some(sink.clone()), ..RunOptions::default() };
        let mut tracker = LossForecastTracker::default();
        let limits = SafetyLimits::default();
        let read_forecasts = |p: &std::path::Path| -> Vec<Value> {
            std::fs::read_to_string(p)
                .unwrap_or_default()
                .lines()
                .filter_map(|line| serde_json::from_str::<Value>(line).ok())
                .filter(|row| row["kind"] == "decision" && row["name"] == "loss_forecast")
                .map(|row| row["payload"].clone())
                .collect()
        };

        // 1. Hot reading opens an active heat loss forecast.
        let hot = crate::safety::snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [0.0, 0.0, 0.0], "speed": 500.0, "max_speed": 10_000.0}),
            &json!({"external": 640.0, "internal": 510.0, "overheat_at": 500.0}),
            &json!({"shell_points": 5.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
            &json!({"ships": []}),
            &limits,
        );
        tracker.update_step_heat_with_context(&hot, &opts, None, false, None);
        sink.flush();
        assert_eq!(read_forecasts(&path).len(), 1);
        assert!(tracker.has_active_heat());

        // 2. Single cold reading while crossing shadow under Leap/fast coast must NOT clear it.
        let cold_leaping = crate::safety::snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [5_000.0, 0.0, 0.0], "speed": 4_000.0, "max_speed": 10_000.0}),
            &json!({"external": 80.0, "internal": 490.0, "overheat_at": 500.0}),
            &json!({"shell_points": 5.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 200.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
            &json!({"ships": []}),
            &limits,
        );
        tracker.update_step_heat_with_context(&cold_leaping, &opts, None, false, None);
        sink.flush();
        assert_eq!(read_forecasts(&path).len(), 1, "cold reading under Leap must not emit all-clear");
        assert!(tracker.has_active_heat());

        // 3. Once stopped in shade (speed 0, normal max_speed), all-clear IS emitted.
        let cold_stopped = crate::safety::snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [5_000.0, 0.0, 0.0], "speed": 0.0, "max_speed": 100.0}),
            &json!({"external": 80.0, "internal": 450.0, "overheat_at": 500.0}),
            &json!({"shell_points": 5.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 200.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
            &json!({"ships": []}),
            &limits,
        );
        tracker.update_step_heat_with_context(&cold_stopped, &opts, None, false, None);
        sink.flush();
        let rows = read_forecasts(&path);
        assert_eq!(rows.len(), 2, "stopped cold reading must emit all-clear: {rows:?}");
        assert!(rows[1]["left_s"].is_null());
        assert!(!tracker.has_active_heat());

        let _ = std::fs::remove_file(&path);
    }
}


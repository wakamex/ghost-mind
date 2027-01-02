//! The helm of a drill, or of fire-back, that moves round its target while the guns fire at it, by the lines of a
//! `ghost_world::strategy`, whose orders it flies by `ghost_world::steer`, as the duel simulator does.
//!
//! It flies by looks four a second, each of which tells where the ship and the target are, how the ship moves and where its
//! nose points, and it gives its orders on another connection than they take, so that a slow order delays no look: the keys
//! that turn the nose in manual flight, the throttle and the Leap. Once a second it checks the strategy's lines for the
//! order, and at every look for a line that leaves, which ends a drill. No slug leaves during a Leap, so the helm lets go
//! of the Leap while a gun may fire and starts none until the slug has left.

use crate::daemon_core::now_ms;
use crate::resolve::{centre_told, parse_vec3};
use crate::safety::NearbyShipSummary;
use crate::sightings::Sightings;
use anyhow::Result;
use ghost_world::circle::Friend;
use ghost_world::flight::{Flyer, Held, Keys, Moving, UP};
use ghost_world::leap::LeapShipParams;
use ghost_world::shapes::{Vec3, add, cross, dot, norm, normalize, parse_id_string, scale, sub};
use ghost_world::steer::{Steer, SteerLook};
use ghost_world::strategy::{self, Go, Length, Order, Strategy};
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::time::Duration;
use tokio::time::Instant;

/// Speed limit (m/s) above which a ship is treated as leaping when no higher engine limit is known.
pub const LEAPING_MPS: f64 = 500.0;
/// Maximum follow-up checks when `release_leap` repeats a release that left the Leap running.
const MAX_RELEASE_RETRIES: u32 = 10;

/// Sends `deactivate_module` for `module_id` and `stop`, returning how long `deactivate_module`
/// took to answer (s).
pub async fn send_leap_release(client: &mut impl GhostClient, module_id: &Value) -> f64 {
    let ordered_at = Instant::now();
    let _ = client.call("deactivate_module", json!({"module_id": module_id})).await;
    let reply_s = ordered_at.elapsed().as_secs_f64();
    let _ = client.call("stop", json!({})).await;
    reply_s
}

/// Lets go of a Leap, checks that the ship's speed limit is back below `leaping_mps`, and repeats
/// `deactivate_module` and `stop` while it stays at or above that limit. When `stop_first` is
/// false, the first attempt omits `stop` so a working release preserves the ship's flight, and
/// `stop` is only added if a retry is needed.
/// Returns how long the first `deactivate_module` answer took (s).
pub async fn release_leap(
    client: &mut impl GhostClient,
    module_id: &Value,
    leaping_mps: f64,
    stop_first: bool,
) -> f64 {
    let threshold = leaping_mps.max(LEAPING_MPS);
    let first_reply_s = if stop_first {
        send_leap_release(client, module_id).await
    } else {
        let ordered_at = Instant::now();
        let _ = client.call("deactivate_module", json!({"module_id": module_id})).await;
        ordered_at.elapsed().as_secs_f64()
    };
    for _ in 0..MAX_RELEASE_RETRIES {
        let Ok(ship) = client.call("get_ship_state", json!({})).await else {
            break;
        };
        let Some(max_speed) = ship["max_speed"].as_f64() else {
            break;
        };
        if max_speed < threshold {
            break;
        }
        // Give a normal release (~0.11 s) a moment to take effect before treating it as lost.
        let settle = Duration::from_millis(150);
        let _ = client.wait_event(&[], settle).await;
        let Ok(ship) = client.call("get_ship_state", json!({})).await else {
            break;
        };
        let Some(max_speed) = ship["max_speed"].as_f64() else {
            break;
        };
        if max_speed < threshold {
            break;
        }
        // The game accepts one `stop` per second.
        let _ = client.wait_event(&[], Duration::from_secs(1) - settle).await;
        let _ = send_leap_release(client, module_id).await;
    }
    first_reply_s
}

/// The eyes look so often while the helm flies, as its rules want.
pub const LOOK: Duration = Duration::from_millis(250);
/// The helm's orders count so long after the look that they answer.
const COUNTS_AFTER_S: f64 = 0.2;
/// The charge that a Leap draws each second, and how often the helm asks how much the capacitor holds and the hull has left.
const LEAP_MW: f64 = ghost_world::leap::DEFAULT_LEAP_CAP_DRAIN_MW;
const CHARGE_EVERY: Duration = Duration::from_secs(1);
/// How often it checks the strategy's lines.
const RULES_EVERY: Duration = Duration::from_secs(1);
/// How fast a target is taken to lose speed when nothing drives it, as the drill's aim takes it.
const TARGET_TAU_S: f64 = 4.0;
/// How fast a ship turns with a key at full, in radians a second: as one on Root 04 turned in 17 turns by yaw on 2026-12-26,
/// 9% faster than [`Flyer::new`] has it for that hull. The keys go by it on every hull, and each look corrects them where it
/// is off.
pub const TURNS_RAD_S: f64 = 1.59;
/// A Leap that the ship's state does not show so long after the helm engaged it has ended by itself.
const SHOWN_WITHIN: Duration = Duration::from_millis(600);
/// The helm lets go of a Leap that it would have to hold for longer than this without a new look.
const BLIND_FOR: Duration = Duration::from_secs(1);
/// How near a friend has to be in `list_ships` before the eyes ask where they are (covers the 45 km
/// antipodal slug-reach corridor as well as close collision avoidance).
const FRIEND_WATCH_M: f64 = 50_000.0;
/// Shortest gap between friend `get_direction` calls on the eyes' connection: at most one every second look, keeping the
/// connection at 18 requests a second out of 20.
const FRIEND_POLL: Duration = Duration::from_millis(450);
/// A friend beyond this range (once velocity is known) is refreshed less often so close friends keep a 0.5 s cadence.
const FRIEND_FAR_M: f64 = 15_000.0;
const FRIEND_FAR_POLL: Duration = Duration::from_secs(2);
/// Readings older than this drop out, and positions are projected forward by at most [`FRIEND_PROJECT_S`].
const FRIEND_STALE: Duration = Duration::from_secs(3);
const FRIEND_PROJECT_S: f64 = 1.5;
/// Shortest span between two readings from which a friend's velocity is taken.
const FRIEND_VEL_DT_S: f64 = 0.05;
const FRIEND_VEL_PREF_S: f64 = 0.15;

/// What one look of the eyes tells the helm.
pub struct Look {
    pub asked: Instant,
    pub ship_ball_id: Option<String>,
    pub ship: Vec3,
    pub velocity: Vec3,
    pub nose: Vec3,
    /// Where the top of the ship points.
    pub up: Vec3,
    pub to_target: Vec3,
    /// Friends' world positions and velocities at `asked`, from the eyes' and drill's looks.
    pub friends: Vec<(Vec3, Vec3)>,
    /// Whether the ship's state shows the speed limit of a Leap, and whether Assisted Flight is on.
    pub shows_leap: bool,
    pub assisted: bool,
}

impl Look {
    /// Reads a look from the game's answers to `get_ship_state`, `get_direction` and `get_flight_input`.
    pub fn read(asked: Instant, state: &Value, way: &Value, input: &Value, friends: Vec<(Vec3, Vec3)>) -> Option<Self> {
        let to_target = scale(parse_vec3(&way["direction"])?, way["centre_distance"].as_f64()?);
        let shows_leap = shows_leap(state);
        Some(Self {
            asked,
            ship_ball_id: parse_id_string(&state["ball_id"]),
            ship: parse_vec3(&state["position"])?,
            velocity: parse_vec3(&state["velocity"]).unwrap_or([0.0; 3]),
            nose: parse_vec3(&input["forward"])?,
            up: parse_vec3(&input["up"]).unwrap_or(UP),
            to_target,
            friends,
            shows_leap,
            assisted: input["assisted_flight"] == true,
        })
    }
}

#[derive(Debug, Clone)]
struct TrackedFriend {
    id: Value,
    key: String,
    distance_m: f64,
    samples: Vec<(Instant, Vec3)>,
}

/// Tracks the places and velocities of friends' ships in view for the helm, pacing `get_direction` polls so the eyes'
/// connection stays below 20 requests a second and reusing readings already taken by `list_ships` or shot-line checks.
#[derive(Debug, Default)]
pub struct FriendTracks {
    friends: Vec<TrackedFriend>,
    last_asked: Option<Instant>,
}

fn id_key(id: &Value) -> Option<String> {
    id.as_str().map(str::to_owned).or_else(|| id.as_u64().map(|n| n.to_string()))
}

impl FriendTracks {
    /// Updates which ships are friends from `list_ships` entries already filtered by [`crate::friends::Friends::is_friend`].
    /// Drops any ship no longer listed as a friend, and takes a `position` field directly if the reply holds one.
    pub fn set_listed(&mut self, listed: &[Value], asked: Instant) {
        let prev = std::mem::take(&mut self.friends);
        for ship in listed {
            let distance_m = ship["distance"].as_f64().unwrap_or(f64::INFINITY);
            if distance_m > FRIEND_WATCH_M {
                continue;
            }
            let id = ship["ball_id"].clone();
            let Some(key) = id_key(&id) else { continue };
            let mut samples = prev.iter().find(|f| f.key == key).map(|f| f.samples.clone()).unwrap_or_default();
            if let Some(pos) = parse_vec3(&ship["position"]) {
                record_sample(&mut samples, asked, pos);
            }
            self.friends.push(TrackedFriend { id, key, distance_m, samples });
        }
    }

    /// Updates which ships are friends from [`NearbyShipSummary`] entries (such as `SafetySnapshot::friends`).
    pub fn set_summaries(&mut self, listed: &[NearbyShipSummary], asked: Instant) {
        let prev = std::mem::take(&mut self.friends);
        for ship in listed {
            if ship.distance_m > FRIEND_WATCH_M || ship.ball_id.is_empty() {
                continue;
            }
            let key = ship.ball_id.clone();
            let mut samples = prev.iter().find(|f| f.key == key).map(|f| f.samples.clone()).unwrap_or_default();
            if let Some(pos) = ship.position {
                record_sample(&mut samples, asked, pos);
            }
            self.friends.push(TrackedFriend { id: json!(ship.ball_id), key, distance_m: ship.distance_m, samples });
        }
    }

    /// The next friend whose direction the eyes should ask for at `now`, at most one every [`FRIEND_POLL`].
    pub fn next_to_ask(&mut self, now: Instant) -> Option<Value> {
        if self.friends.is_empty() || self.last_asked.is_some_and(|at| now.saturating_duration_since(at) < FRIEND_POLL) {
            return None;
        }
        let due = |f: &&TrackedFriend| {
            let every = if f.distance_m > FRIEND_FAR_M && f.samples.len() >= 2 { FRIEND_FAR_POLL } else { FRIEND_POLL };
            f.samples.last().is_none_or(|(at, _)| now.saturating_duration_since(*at) >= every)
        };
        let pick = self.friends.iter().filter(due).min_by(|a, b| {
            let age = |f: &TrackedFriend| f.samples.last().map(|(at, _)| *at);
            age(a).cmp(&age(b)).then_with(|| a.distance_m.total_cmp(&b.distance_m))
        })?;
        self.last_asked = Some(now);
        Some(pick.id.clone())
    }

    /// Records a `get_direction` reading for `ball_id` taken from `ship` at `asked`, if `ball_id` is a watched friend.
    pub fn saw(&mut self, ball_id: &Value, asked: Instant, ship: Vec3, way: &Value) {
        let Some(key) = id_key(ball_id) else { return };
        let Some(friend) = self.friends.iter_mut().find(|f| f.key == key) else { return };
        let Some(centre) = centre_told(way, ship) else { return };
        friend.distance_m = norm(sub(centre, ship));
        record_sample(&mut friend.samples, asked, centre);
    }

    /// Records what one look, asked at `asked`, told of the directions `found` to each of `ships`, in that order, with the
    /// ship's own `state` of the same tick.
    pub fn saw_all(&mut self, ships: &[Value], asked: Instant, state: Option<&Value>, found: &[Option<Value>]) {
        let Some(here) = state.and_then(|state| parse_vec3(&state["position"])) else { return };
        for (ship, way) in ships.iter().zip(found) {
            if let Some(way) = way {
                self.saw(&ship["ball_id"], asked, here, way);
            }
        }
    }

    /// World `(position, velocity)` of each tracked friend projected to `now`.
    pub fn at(&self, now: Instant) -> Vec<(Vec3, Vec3)> {
        let mut out = Vec::new();
        for friend in &self.friends {
            let Some(&(t1, p1)) = friend.samples.last() else { continue };
            if now.saturating_duration_since(t1) > FRIEND_STALE {
                continue;
            }
            let prev = friend
                .samples
                .iter()
                .rev()
                .skip(1)
                .find(|(t, _)| t1.saturating_duration_since(*t).as_secs_f64() >= FRIEND_VEL_PREF_S)
                .or_else(|| {
                    friend
                        .samples
                        .iter()
                        .rev()
                        .skip(1)
                        .find(|(t, _)| t1.saturating_duration_since(*t).as_secs_f64() >= FRIEND_VEL_DT_S)
                });
            let vel = match prev {
                Some(&(t0, p0)) => scale(sub(p1, p0), 1.0 / t1.saturating_duration_since(t0).as_secs_f64()),
                None => [0.0; 3],
            };
            let dt = now.saturating_duration_since(t1).as_secs_f64().min(FRIEND_PROJECT_S);
            out.push((add(p1, scale(vel, dt)), vel));
        }
        out
    }
}

fn record_sample(samples: &mut Vec<(Instant, Vec3)>, asked: Instant, pos: Vec3) {
    if samples.last().is_some_and(|(at, _)| *at >= asked) {
        return;
    }
    if samples.last().is_some_and(|(at, _)| asked.saturating_duration_since(*at) > FRIEND_STALE) {
        samples.clear();
    }
    samples.push((asked, pos));
    if samples.len() > 4 {
        samples.remove(0);
    }
}

/// Whether the ship's state `state` shows the speed limit of a Leap.
pub fn shows_leap(state: &Value) -> bool {
    state["max_speed"].as_f64().is_some_and(|max_mps| max_mps > 500.0)
}

/// The nose as the held keys have left it, and since when.
#[derive(Default)]
pub struct StillNose(Option<(Instant, Vec3)>);

/// The game can go on reporting held keys that turn the ship no more, for example where it was still stopping the ship
/// when they came. A nose that moves less than `STILL_RAD` in this time is not turning.
pub const STILL_AFTER: Duration = Duration::from_secs(1);
const STILL_RAD: f64 = 2e-4;
/// A heavy ship may turn less than that on a key held lighter than this.
pub const TURNS_FOR_SURE: f64 = 0.2;

impl StillNose {
    /// Whether the ship does not answer the keys that it holds. A Leap turns it too slowly to tell.
    pub fn is_stuck(&mut self, held: Keys, leaps: bool, now: Instant, nose: Vec3) -> bool {
        if leaps || held.pitch.abs().max(held.yaw.abs()) < TURNS_FOR_SURE {
            self.0 = None;
            return false;
        }
        match self.0 {
            Some((since, was)) if norm(sub(nose, was)) < STILL_RAD => now.saturating_duration_since(since) >= STILL_AFTER,
            _ => {
                self.0 = Some((now, nose));
                false
            }
        }
    }
}

/// The orders that a look calls for, each only where it changes what the ship holds.
#[derive(Debug, Default)]
pub struct Orders {
    /// Whether to let go of keys that the ship does not answer. The next look takes it in hand again.
    lets_go: bool,
    manual: bool,
    throttle: Option<f64>,
    keys: Option<Keys>,
    leap: Option<bool>,
    charge: bool,
}

/// How the ship moved round one target, for the `drill_moved` record.
struct Flown {
    target: Value,
    /// When the first look and the last were asked for, and where the ship was then.
    began: Instant,
    last: Instant,
    from: Vec3,
    at: Vec3,
    distances_m: Vec<f64>,
    speeds_mps: Vec<f64>,
    cross_mps_sum: f64,
    within_20pct_s: f64,
    leaps: usize,
    leap_looks: usize,
    evades: usize,
    /// How many looks each line of the strategy gave the order for, and none.
    rule_looks: Vec<usize>,
}

pub struct Helm {
    strategy: Strategy,
    /// How far the drill shoots, which is `my reach` to the strategy.
    reach_m: f64,
    /// Minimum distance to keep from the target (0 unless flying round a named ship).
    min_distance_m: f64,
    leap_id: Value,
    flyer: Flyer,
    /// How the ship steers at the target at which the helm flies, set up at its first look at it, and the order by the line
    /// of the strategy that held when the helm last checked them, and when that was.
    steer: Option<(Value, Steer)>,
    order: Option<(Instant, Option<usize>, Order)>,
    began: Instant,
    /// What the ship holds by the helm's orders, and how it moves then by the rules of flight, from which come the turn rates of
    /// its nose, which two looks tell badly.
    held: Held,
    model: Option<(Instant, Moving)>,
    still_nose: StillNose,
    leap_since: Option<Instant>,
    leap_dropped_at: Option<Instant>,
    steered: Option<Instant>,
    /// Whether the helm turned Assisted Flight off, and where it set the throttle.
    manual: bool,
    throttle: Option<f64>,
    /// What the capacitor held when the helm last asked, and when, and the shares of the hull and of the capacitor left.
    charge: Option<(Instant, f64)>,
    leap_mw: f64,
    hull: f64,
    battery: f64,
    /// The way round for a ship that does not yet go round, and how the target moves by the drill's track.
    side: Option<Vec3>,
    pub target_velocity: Vec3,
    pub target_speed_mps: Option<f64>,
    pub misses: u32,
    last_distance_m: Option<f64>,
    /// Whether the drill fires now, for which no Leap may be on.
    pub fires: bool,
    flown: Option<Flown>,
    /// The `drill_moved` records that the drill has yet to log.
    pub records: Vec<Value>,
    /// The line of the strategy that said to leave, once one did, after which the helm flies no more.
    leaves: Option<String>,
}

/// How the ship flies by the rules of flight, from its answer to `get_ship_stats` and the speed of its Leap.
pub fn flyer(stats: &Value, leap_mps: f64) -> Option<Flyer> {
    let ship = LeapShipParams::from_ship_stats_json(stats, leap_mps, true, 1)?;
    // Root 04's root Section, though the turn rate is the measured one.
    Some(Flyer { turns_rad_s: TURNS_RAD_S, ..Flyer::new(&ship, 8.03) })
}

/// The strategy of a pilot's in the duel policy, as our ship flies it in a fight by [`Strategy::parse_ours`].
pub fn strategy(lines: &[String]) -> Result<Strategy> {
    Strategy::parse_ours("moves", &lines.join("\n"))
}

/// A drill's `moves`, as our ship flies them by [`Strategy::parse_ours_leaving`]: a line that leaves ends the drill.
pub fn drill_strategy(lines: &[String]) -> Result<Strategy> {
    Strategy::parse_ours_leaving("moves", &lines.join("\n"))
}

impl Helm {
    pub fn new(strategy: Strategy, reach_m: f64, leap_id: Value, flyer: Flyer) -> Self {
        Self {
            strategy,
            reach_m,
            min_distance_m: 0.0,
            leap_id,
            flyer,
            steer: None,
            order: None,
            began: Instant::now(),
            held: Held { engines: true, ..Held::default() },
            model: None,
            still_nose: StillNose::default(),
            leap_since: None,
            leap_dropped_at: None,
            steered: None,
            manual: false,
            throttle: None,
            charge: None,
            leap_mw: LEAP_MW,
            hull: 1.0,
            battery: 1.0,
            side: None,
            target_velocity: [0.0; 3],
            target_speed_mps: None,
            misses: 0,
            last_distance_m: None,
            fires: false,
            flown: None,
            records: Vec::new(),
            leaves: None,
        }
    }

    /// Sets the Leap capacitor drain (MW) across all online Leaps fitted on the ship.
    pub fn with_leap_mw(mut self, leap_mw: f64) -> Self {
        self.leap_mw = leap_mw.max(LEAP_MW);
        self
    }

    /// Sets the minimum distance to keep from the target, in metres.
    pub fn set_min_distance(&mut self, min_distance_m: f64) {
        self.min_distance_m = min_distance_m;
    }

    /// The line of the strategy that said to leave, once one did.
    pub fn leaving(&self) -> Option<&str> {
        self.leaves.as_deref()
    }

    /// Whether the helm is currently tracking `ball_id` and has a recent distance reading for it.
    pub fn tracks_target(&self, ball_id: &Value) -> bool {
        self.last_distance_m.is_some() && self.steer.as_ref().is_some_and(|(id, _)| id == ball_id)
    }

    fn strategy_look(&self, distance_m: f64, at: Instant) -> strategy::Look {
        let began = self.flown.as_ref().map_or(at, |flown| flown.began);
        strategy::Look {
            distance_m,
            my_reach_m: self.reach_m,
            hull: self.hull,
            battery: self.battery,
            time_s: at.saturating_duration_since(began).as_secs_f64(),
            target_speed_mps: self.target_speed_mps.unwrap_or(f64::NAN),
            misses: self.misses,
            // A drill's moves ask for nothing else.
            their_reach_m: f64::NAN,
            their_hull: f64::NAN,
            since_hit_s: f64::INFINITY,
            ready: false,
            reloading: false,
            can_cast: false,
            safe_to_cast: false,
        }
    }

    /// Immediately updates target speed and consecutive misses for `ball_id` and checks whether a
    /// `leave` rule now holds (used between 4 Hz looks when a resolved shot bumps `misses`).
    pub fn check_leave_now(
        &mut self,
        ball_id: &Value,
        target_speed_mps: Option<f64>,
        misses: u32,
    ) -> Option<(String, f64)> {
        self.target_speed_mps = target_speed_mps;
        self.misses = misses;
        if self.leaves.is_some() || !self.tracks_target(ball_id) {
            return None;
        }
        let distance_m = self.last_distance_m?;
        let seen = self.strategy_look(distance_m, Instant::now());
        let rule = self.strategy.rule(&seen).filter(|rule| self.strategy.rules[*rule].order.go == Go::Leave)?;
        let line = self.strategy.rules[rule].to_string();
        self.leaves = Some(line.clone());
        Some((line, distance_m))
    }

    /// Whether the helm holds the keys, a Leap or the flight mode, which it has to let go of before anything else flies the
    /// ship.
    pub fn holds(&self) -> bool {
        self.held.keys != Keys::default() || self.held.leap || self.manual
    }

    pub fn leaps(&self) -> bool {
        self.held.leap
    }

    /// Whether the helm's last look is older than it may fly by.
    pub fn is_blind(&self) -> bool {
        self.steered.is_some_and(|at| at.elapsed() > BLIND_FOR)
    }

    /// When [`Self::is_blind`] becomes true if no newer look arrives.
    pub fn blind_at(&self) -> Option<Instant> {
        self.steered.map(|at| at + BLIND_FOR + Duration::from_millis(1))
    }

    /// What to do after `look` at the target `ball_id`: where the nose has to point, whether to Leap and where the throttle
    /// stands, as the ship will be when the orders count, which the keys bring it to as fast as the rules of flight let them.
    pub fn steer(
        &mut self,
        ball_id: &Value,
        look: &Look,
        keeps_mj: f64,
        sightings: Option<&Sightings>,
    ) -> Orders {
        let mut orders = Orders { manual: look.assisted, ..Orders::default() };
        self.steered = Some(Instant::now());
        if self.held.leap && !look.shows_leap && self.leap_since.is_some_and(|since| since.elapsed() >= SHOWN_WITHIN) {
            (self.held.leap, self.leap_since) = (false, None);
        }
        let repeat_drop = !self.held.leap
            && look.shows_leap
            && self.leap_dropped_at.is_some_and(|at| at.elapsed() >= SHOWN_WITHIN);
        if !look.shows_leap {
            self.leap_dropped_at = None;
        }
        let distance_m = norm(look.to_target);
        if self.steer.as_ref().is_none_or(|(id, _)| id != ball_id) {
            self.end_record();
            // Each drill a beat of its own.
            let seed = self.began.elapsed().as_nanos() as u64 ^ distance_m.to_bits();
            self.steer = Some((ball_id.clone(), Steer::new(self.flyer, self.leap_mw, keeps_mj, LOOK.as_secs_f64(), seed)));
            self.order = None;
            self.side = normalize(cross(look.to_target, [0.0, 1.0, 0.0]));
            self.flown = Some(Flown {
                target: ball_id.clone(),
                began: look.asked,
                last: look.asked,
                from: look.ship,
                at: look.ship,
                distances_m: Vec::new(),
                speeds_mps: Vec::new(),
                cross_mps_sum: 0.0,
                within_20pct_s: 0.0,
                leaps: 0,
                leap_looks: 0,
                evades: 0,
                rule_looks: vec![0; self.strategy.rules.len() + 1],
            });
        }
        self.last_distance_m = Some(distance_m);
        let seen = self.strategy_look(distance_m, look.asked);
        // A line that leaves counts from the look at which it holds, as a target that Leaps comes 2 km nearer in a second.
        let holds = self.strategy.rule(&seen);
        if let Some(rule) = holds.filter(|rule| self.strategy.rules[*rule].order.go == Go::Leave) {
            self.leaves = Some(self.strategy.rules[rule].to_string());
            return Orders::default();
        }
        if self.still_nose.is_stuck(self.held.keys, self.held.leap || look.shows_leap, look.asked, look.nose) {
            return Orders { lets_go: true, ..Orders::default() };
        }
        if self.order.as_ref().is_none_or(|(at, ..)| at.elapsed() >= RULES_EVERY) {
            let order = holds.map_or(Order { go: Go::Hold, dodge: None }, |rule| self.strategy.rules[rule].order.in_metres(&seen));
            self.order = Some((Instant::now(), holds, order));
        }
        let turns = self.model.map_or([0.0; 2], |(at, model)| {
            let since_s = look.asked.saturating_duration_since(at).as_secs_f64();
            self.flyer.flies(&model, &self.held, since_s).turns
        });
        let now = Moving { at: look.ship, velocity: look.velocity, nose: look.nose, up: look.up, turns };
        let then = self.flyer.flies(&now, &self.held, COUNTS_AFTER_S);
        let drawn_mj = if self.held.leap { self.leap_mw * COUNTS_AFTER_S } else { 0.0 };
        let charge_mj = self.charge.map_or(0.0, |(at, charge_mj)| {
            charge_mj - if self.held.leap { self.leap_mw * at.elapsed().as_secs_f64() } else { 0.0 }
        });
        let friends: Vec<Friend> = look
            .friends
            .iter()
            .map(|&(pos, velocity)| Friend { to_friend: sub(add(pos, scale(velocity, COUNTS_AFTER_S)), then.at), velocity })
            .collect();
        let asked_age_ms = look.asked.elapsed().as_secs_f64() * 1_000.0;
        let eval_ms = now_ms() as f64 - asked_age_ms + COUNTS_AFTER_S * 1_000.0;
        let incoming = sightings
            .map(|s| s.incoming_slugs(then.at, eval_ms, look.ship_ball_id.as_deref()))
            .unwrap_or_default();
        let seen = SteerLook {
            to_target: sub(add(look.to_target, scale(self.target_velocity, COUNTS_AFTER_S)), sub(then.at, look.ship)),
            velocity: then.velocity,
            target_velocity: self.target_velocity,
            target_course: self.target_velocity,
            target_tau_s: TARGET_TAU_S,
            their_fire: None,
            nose: then.nose,
            charge_mj: charge_mj - drawn_mj,
            leaping: self.held.leap,
            side: self.side.unwrap_or([0.0, 0.0, 1.0]),
            friends: &friends,
            incoming: &incoming,
        };
        let time_s = (look.asked - self.began).as_secs_f64() + COUNTS_AFTER_S;
        let (Some((_, steer)), Some((_, rule, order))) = (self.steer.as_mut(), self.order.as_ref()) else {
            unreachable!("both were set up above")
        };
        let mut effective = *order;
        if self.min_distance_m > 0.0 {
            let floor_m = self.min_distance_m + 500.0;
            let clamp = |to: Length| Length::metres(to.plus.max(floor_m));
            effective.go = match effective.go {
                Go::Close(to) => Go::Close(clamp(to)),
                Go::Keep(to) => Go::Keep(clamp(to)),
                Go::Open(to) => Go::Open(clamp(to)),
                go => go,
            };
            let line = normalize(seen.to_target).unwrap_or([1.0, 0.0, 0.0]);
            let closing_mps = dot(seen.velocity, line).max(0.0);
            let rests_m = norm(seen.to_target) - closing_mps * self.flyer.tau_s;
            if distance_m < self.min_distance_m + 200.0 || rests_m < self.min_distance_m + 100.0 {
                effective = Order { go: Go::Open(Length::metres(self.min_distance_m + 1_000.0)), dodge: None };
            }
        }
        let (mut wants, rule, base_order) = (steer.order(time_s, &effective, &seen), *rule, *order);
        if self.min_distance_m > 0.0 && wants.leap {
            let line = normalize(seen.to_target).unwrap_or([1.0, 0.0, 0.0]);
            let closing_mps = dot(seen.velocity, line).max(0.0);
            let rests_m = norm(seen.to_target) - closing_mps * self.flyer.tau_s;
            let inward = wants.heading.map_or(0.0, |heading| dot(heading, line).max(0.0));
            let after_leap_m = rests_m - inward * self.flyer.leap_mps * LOOK.as_secs_f64();
            if inward > 0.0 && after_leap_m < self.min_distance_m + 300.0 {
                wants.leap = false;
            }
        }
        let leap = if repeat_drop { false } else { wants.leap && !self.fires && self.charge.is_some() };
        let key = |heading| self.flyer.keys(&then, heading, wants.turns, leap, LOOK.as_secs_f64());
        let keys = wants.heading.map_or(Keys::default(), key);
        let throttle = if wants.engines { 1.0 } else { 0.0 };
        orders.throttle = (self.throttle != Some(throttle)).then_some(throttle);
        // Keys that came while Assisted Flight was still on do not count, so they go out again with manual flight.
        orders.keys = (keys != self.held.keys || orders.manual && keys != Keys::default()).then_some(keys);
        orders.leap = (repeat_drop || leap != self.held.leap).then_some(leap);
        orders.charge = self.charge.is_none_or(|(at, _)| at.elapsed() >= CHARGE_EVERY);
        self.held = Held { keys, leap, engines: wants.engines, ..Held::default() };
        self.model = Some((look.asked + Duration::from_secs_f64(COUNTS_AFTER_S), then));
        if let Some(flown) = self.flown.as_mut() {
            let dt_s = look.asked.saturating_duration_since(flown.last).as_secs_f64();
            let line = normalize(look.to_target).unwrap_or([1.0, 0.0, 0.0]);
            let rel = sub(look.velocity, self.target_velocity);
            let cross_mps = norm(sub(rel, scale(line, dot(rel, line))));
            flown.cross_mps_sum += cross_mps;
            let wanted_m = match base_order.go {
                Go::Keep(to) | Go::Close(to) | Go::Open(to) => to.plus,
                Go::Hold | Go::Cast(_) | Go::Leave => flown.distances_m.first().copied().unwrap_or(distance_m),
            };
            if wanted_m > 0.0 && (distance_m - wanted_m).abs() <= 0.20 * wanted_m {
                flown.within_20pct_s += dt_s;
            }
            (flown.last, flown.at) = (look.asked, look.ship);
            flown.distances_m.push(distance_m);
            flown.speeds_mps.push(norm(look.velocity));
            flown.leaps += usize::from(orders.leap == Some(true));
            flown.leap_looks += usize::from(leap);
            flown.evades += usize::from(wants.evading);
            flown.rule_looks[rule.unwrap_or(self.strategy.rules.len())] += 1;
        }
        orders
    }

    /// Gives `orders` on `link`, and takes in what came of them.
    pub async fn give(&mut self, link: &mut impl GhostClient, orders: Orders) {
        if orders.lets_go {
            let _ = link.call("set_flight_input", keys_json(Keys::default())).await;
            let _ = link.call("set_flight_mode", json!({"assisted": true})).await;
            (self.held.keys, self.model, self.manual, self.throttle) = (Keys::default(), None, false, None);
            self.still_nose = StillNose::default();
            return;
        }
        if orders.manual && link.call("set_flight_mode", json!({"assisted": false})).await.is_ok() {
            self.manual = true;
        }
        if let Some(fraction) = orders.throttle
            && link.call("set_throttle", json!({"fraction": fraction})).await.is_ok()
        {
            self.throttle = Some(fraction);
        }
        if let Some(keys) = orders.keys {
            let _ = link.call("set_flight_input", keys_json(keys)).await;
        }
        match orders.leap {
            Some(true) => {
                let engaged = link.call("activate_module", json!({"module_id": self.leap_id})).await;
                self.held.leap = engaged.is_ok_and(|reply| reply["active"] != false);
                self.leap_since = self.held.leap.then(Instant::now);
                self.leap_dropped_at = None;
            }
            // A Leap that has dropped out by itself is refused here, which ends nothing.
            Some(false) => {
                let _ = link.call("deactivate_module", json!({"module_id": self.leap_id})).await;
                self.leap_dropped_at = Some(Instant::now());
            }
            None => {}
        }
        if orders.charge {
            let vitals = link.call("get_vitals", json!({})).await.unwrap_or_default();
            self.charge = vitals["capacitor"].as_f64().map(|charge_mj| (Instant::now(), charge_mj));
            let share = |part: f64, of: &str| vitals[of].as_f64().filter(|of| *of > 0.0).map(|of| (part / of).clamp(0.0, 1.0));
            if let Some(battery) = self.charge.and_then(|(_, charge_mj)| share(charge_mj, "capacitor_capacity")) {
                self.battery = battery;
            }
            let damage = vitals["hull_damage"].as_f64().unwrap_or(0.0);
            if let Some(hull) = vitals["hull_hp"].as_f64().and_then(|hull_hp| share(hull_hp - damage, "hull_hp")) {
                self.hull = hull;
            }
        }
    }

    /// Lets go of the Leap at once. If the ship's state still shows Leap speed on later looks,
    /// [`Self::steer`] repeats the release without waiting here.
    pub async fn drop_leap(&mut self, link: &mut impl GhostClient) {
        let _ = link.call("deactivate_module", json!({"module_id": self.leap_id})).await;
        (self.held.leap, self.leap_since, self.leap_dropped_at) = (false, None, Some(Instant::now()));
    }

    /// Lets go of the keys and the Leap, turns Assisted Flight on again where the helm turned it off, and stops the ship, so
    /// that what flies it next starts from the engines' own speed. `deactivate_module` alone can leave a Leap engaged, so
    /// `stop` follows it.
    pub async fn let_go(&mut self, link: &mut impl GhostClient) {
        let _ = link.call("set_flight_input", keys_json(Keys::default())).await;
        if self.held.leap {
            let _ = link.call("deactivate_module", json!({"module_id": self.leap_id})).await;
        }
        if self.manual {
            let _ = link.call("set_flight_mode", json!({"assisted": true})).await;
        }
        let _ = link.call("stop", json!({})).await;
        (self.held, self.model, self.leap_since, self.leap_dropped_at, self.steered, self.manual, self.throttle) =
            (Held { engines: true, ..Held::default() }, None, None, None, None, false, None);
        (self.steer, self.order, self.still_nose) = (None, None, StillNose::default());
        self.end_record();
    }

    /// Lets go of the keys, and of the Leap unless what flies the ship next `keeps_leap`, and turns Assisted Flight on again
    /// where the helm turned it off, so that what flies the ship next takes it as it moves. Unlike [`Helm::let_go`] it does
    /// not stop the ship.
    pub async fn release(&mut self, link: &mut impl GhostClient, keeps_leap: bool) {
        if self.held.keys != Keys::default() {
            let _ = link.call("set_flight_input", keys_json(Keys::default())).await;
        }
        if self.held.leap && !keeps_leap {
            let _ = link.call("deactivate_module", json!({"module_id": self.leap_id})).await;
        }
        if self.manual {
            let _ = link.call("set_flight_mode", json!({"assisted": true})).await;
        }
        (self.held, self.model, self.leap_since, self.leap_dropped_at, self.steered, self.manual, self.throttle) =
            (Held { engines: true, ..Held::default() }, None, None, None, None, false, None);
        (self.steer, self.order, self.still_nose) = (None, None, StillNose::default());
        self.end_record();
    }

    /// How far the guns reach, which is `my reach` to the strategy.
    pub fn reach_m(&self) -> f64 {
        self.reach_m
    }

    /// How fast the ship slows down when coasting, from `get_ship_stats`.
    pub fn tau_s(&self) -> f64 {
        self.flyer.tau_s
    }

    /// Puts down how the ship moved round its last target.
    fn end_record(&mut self) {
        let Some(flown) = self.flown.take().filter(|flown| !flown.distances_m.is_empty()) else {
            return;
        };
        let moves: Vec<String> = self.strategy.rules.iter().map(ToString::to_string).collect();
        let looks = flown.distances_m.len();
        let (first_m, last_m) = (flown.distances_m[0], flown.distances_m[looks - 1]);
        self.records.push(json!({
            "target_ball_id": flown.target,
            "moves": moves,
            "flown_s": (flown.last - flown.began).as_secs_f64(),
            "looks": looks,
            "distance_m": spread(flown.distances_m, json!({"first": first_m, "last": last_m})),
            "speed_mps": spread(flown.speeds_mps, json!({})),
            "mean_cross_mps": flown.cross_mps_sum / looks as f64,
            "within_20pct_s": flown.within_20pct_s,
            "leaps": flown.leaps,
            "leap_share": flown.leap_looks as f64 / looks as f64,
            "evades": flown.evades,
            "rule_looks": flown.rule_looks,
            "moved_m": norm(sub(flown.at, flown.from)),
        }));
    }
}

/// The least, middle and most of `values`, with `more`.
fn spread(mut values: Vec<f64>, mut more: Value) -> Value {
    values.sort_by(f64::total_cmp);
    let at = |share: f64| values[((values.len() - 1) as f64 * share).round() as usize];
    more["least"] = json!(at(0.0));
    more["median"] = json!(at(0.5));
    more["most"] = json!(at(1.0));
    more
}

fn keys_json(keys: Keys) -> Value {
    json!({"pitch": keys.pitch, "yaw": keys.yaw, "roll": 0, "horizontal_strafe": 0, "vertical_strafe": 0, "brake": 0})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn friend_tracks_paces_polls_projects_velocity_and_drops_unlisted_ships() {
        let mut tracks = FriendTracks::default();
        let t0 = Instant::now();
        // No friends -> never asks.
        assert_eq!(tracks.next_to_ask(t0), None);
        // One close friend and one beyond watch range (60 km).
        let listed = [
            json!({"ball_id": "mate-1", "distance": 4_000.0}),
            json!({"ball_id": "far-2", "distance": 60_000.0}),
        ];
        tracks.set_listed(&listed, t0);
        // First ask goes out at once, next look (250 ms) is skipped to stay at 18 req/s, third look (500 ms) asks again.
        assert_eq!(tracks.next_to_ask(t0), Some(json!("mate-1")));
        assert_eq!(tracks.next_to_ask(t0 + Duration::from_millis(250)), None);
        tracks.saw(&json!("mate-1"), t0, [0.0; 3], &json!({"direction": [1.0, 0.0, 0.0], "centre_distance": 4_000.0}));
        let t1 = t0 + Duration::from_millis(500);
        assert_eq!(tracks.next_to_ask(t1), Some(json!("mate-1")));
        tracks.saw(&json!("mate-1"), t1, [0.0; 3], &json!({"direction": [1.0, 0.0, 0.0], "centre_distance": 3_000.0}));
        // Friend moved -1,000 m along X in 0.5 s -> velocity [-2,000, 0, 0], projected 0.25 s later to [2,500, 0, 0].
        let seen = tracks.at(t1 + Duration::from_millis(250));
        assert_eq!(seen.len(), 1);
        assert!((seen[0].0[0] - 2_500.0).abs() < 1e-6 && (seen[0].1[0] + 2_000.0).abs() < 1e-6, "{seen:?}");
        // A list_ships entry that already carries a position updates without an extra get_direction call.
        let t2 = t1 + Duration::from_millis(500);
        tracks.set_listed(&[json!({"ball_id": "mate-1", "distance": 2_000.0, "position": [2_000.0, 0.0, 0.0]})], t2);
        assert_eq!(tracks.next_to_ask(t2), None);
        // Dropping the friend clears its track immediately.
        tracks.set_listed(&[], t2 + Duration::from_millis(500));
        assert!(tracks.at(t2 + Duration::from_millis(500)).is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn helm_steer_reactively_evades_incoming_slug_from_sightings() {
        let path = std::env::temp_dir().join(format!("gmind_helm_slug_{}.ndjson", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let t0 = now_ms() as f64;
        std::fs::write(
            &path,
            format!(
                "{{\"at_ms\":{t0},\"ship\":\"enemy-1\",\"shot\":{{\"fired_ms\":{t0},\"arrives_ms\":{},\"from\":[30000.0,0.0,0.0],\"to\":[0.0,0.0,0.0],\"tolerance_m\":86.5}}}}\n",
                t0 + 3_000.0
            ),
        )
        .unwrap();
        let sightings = Sightings::of(std::slice::from_ref(&path)).unwrap();
        let strat = drill_strategy(&["otherwise: keep 30 km".to_owned()]).unwrap();
        let flyer = Flyer { leap_mps: 7_000.0, engine_mps: 78.0, tau_s: 4.6, drag_aside: 1.5, turns_rad_s: 1.6, turn_lag_s: 2.3 };
        let mut helm = Helm::new(strat, 45_000.0, json!(99), flyer);
        helm.charge = Some((Instant::now(), 100.0));
        let look = Look {
            asked: Instant::now(),
            ship_ball_id: Some("self-1".to_owned()),
            ship: [0.0; 3],
            velocity: [0.0; 3],
            nose: [0.0, 1.0, 0.0],
            up: [1.0, 0.0, 0.0],
            to_target: [30_000.0, 0.0, 0.0],
            friends: Vec::new(),
            shows_leap: false,
            assisted: false,
        };
        let orders = helm.steer(&json!("enemy-1"), &look, 5.0, Some(&sightings));
        assert_eq!(orders.leap, Some(true), "nose already off slug line must engage evade Leap: {orders:?}");
        assert_eq!(helm.flown.as_ref().unwrap().evades, 1);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn only_a_ship_that_has_to_turn_and_does_not_is_stuck() {
        let begun = Instant::now();
        let is_stuck = |keys, leap, turned: f64| {
            let mut nose = StillNose::default();
            assert!(!nose.is_stuck(keys, leap, begun, [0.0, 0.0, 1.0]));
            nose.is_stuck(keys, leap, begun + STILL_AFTER, [turned, 0.0, 1.0])
        };
        let full = Keys { pitch: 0.0, yaw: -1.0 };
        assert!(is_stuck(full, false, 0.0));
        assert!(!is_stuck(full, false, 1e-3));
        assert!(!is_stuck(full, true, 0.0));
        assert!(!is_stuck(Keys { pitch: 0.05, yaw: 0.0 }, false, 0.0));
        assert!(!is_stuck(Keys::default(), false, 0.0));
    }

    #[tokio::test(start_paused = true)]
    async fn a_helm_whose_keys_do_nothing_lets_go_and_takes_the_ship_in_hand_again() {
        let strat = drill_strategy(&["otherwise: keep 30 km".to_owned()]).unwrap();
        let flyer = Flyer { leap_mps: 7_000.0, engine_mps: 78.0, tau_s: 4.6, drag_aside: 1.5, turns_rad_s: 1.6, turn_lag_s: 2.3 };
        let mut helm = Helm::new(strat, 45_000.0, json!(99), flyer);
        let mut game = gmind_client::MockClient::new();
        for command in ["set_flight_input", "set_flight_mode", "set_throttle", "get_vitals"] {
            game.set_default(command, json!({}));
        }
        let mut assisted = true;
        let mut late = vec![];
        // The nose points away from the target, and stays there whatever the keys say.
        let look = |assisted| Look {
            asked: Instant::now(),
            ship_ball_id: None,
            ship: [0.0; 3],
            velocity: [0.0; 3],
            nose: [-1.0, 0.0, 0.0],
            up: UP,
            to_target: [60_000.0, 0.0, 0.0],
            friends: Vec::new(),
            shows_leap: false,
            assisted,
        };
        for _ in 0..8 {
            let orders = helm.steer(&json!("enemy-1"), &look(assisted), 5.0, None);
            late.push((orders.manual, orders.keys.is_some()));
            helm.give(&mut game, orders).await;
            assisted = game.history().iter().rfind(|call| call.command == "set_flight_mode").unwrap().arguments["assisted"] == true;
            tokio::time::advance(LOOK).await;
        }
        let modes: Vec<bool> = game
            .history()
            .iter()
            .filter(|call| call.command == "set_flight_mode")
            .map(|call| call.arguments["assisted"] == true)
            .collect();
        assert_eq!(modes, [false, true, false]);
        assert!(late.iter().all(|(manual, keys)| *keys || !manual), "manual flight begins with its keys: {late:?}");

        // A look from just before the ship was let go of still shows manual flight, and the keys that it brings are lost.
        helm.give(&mut game, Orders { lets_go: true, ..Orders::default() }).await;
        let stale = helm.steer(&json!("enemy-1"), &look(false), 5.0, None);
        assert!(!stale.manual && stale.keys.is_some());
        helm.give(&mut game, stale).await;
        let next = helm.steer(&json!("enemy-1"), &look(true), 5.0, None);
        assert!(next.manual && next.keys.is_some(), "{next:?}");
    }

    #[test]
    fn helm_counts_multi_leap_capacitor_drain_when_deciding_to_leap() {
        let strat = drill_strategy(&["otherwise: keep 30 km".to_owned()]).unwrap();
        let flyer = Flyer {
            leap_mps: 7_000.0,
            engine_mps: 78.0,
            tau_s: 4.6,
            drag_aside: 1.5,
            turns_rad_s: 1.6,
            turn_lag_s: 2.3,
        };
        let look = Look {
            asked: Instant::now(),
            ship_ball_id: None,
            ship: [0.0; 3],
            velocity: [0.0; 3],
            nose: [1.0, 0.0, 0.0],
            up: UP,
            to_target: [80_000.0, 0.0, 0.0],
            friends: Vec::new(),
            shows_leap: false,
            assisted: false,
        };
        // 37 MJ with 35 MJ reserve (2 MJ spare): covers 1 online Leap (2 MW * 0.25 s = 0.5 MJ),
        // not 9 online Leaps (18 MW * 0.25 s = 4.5 MJ).
        let mut one_leap = Helm::new(strat.clone(), 45_000.0, json!(99), flyer);
        one_leap.charge = Some((Instant::now(), 37.0));
        let mut nine_leaps =
            Helm::new(strat, 45_000.0, json!(99), flyer).with_leap_mw(ghost_world::leap::leaps_drain_mw(9));
        nine_leaps.charge = Some((Instant::now(), 37.0));
        assert_eq!(
            one_leap.steer(&json!("enemy-1"), &look, 35.0, None).leap,
            Some(true),
            "1 online Leap (2 MW) should Leap with 2 MJ spare above reserve"
        );
        assert_ne!(
            nine_leaps.steer(&json!("enemy-1"), &look, 35.0, None).leap,
            Some(true),
            "9 online Leaps (18 MW) must not start a Leap when 2 MJ spare cannot cover 4.5 MJ step drain"
        );
    }

    struct LostReleaseClient {
        drop_first: bool,
        deactivates: usize,
        stops: usize,
        max_speed: f64,
    }

    impl LostReleaseClient {
        fn new(max_speed: f64) -> Self {
            Self {
                drop_first: true,
                deactivates: 0,
                stops: 0,
                max_speed,
            }
        }
    }

    impl GhostClient for LostReleaseClient {
        type Beside = Self;
        async fn beside(&self) -> Result<Self::Beside> {
            anyhow::bail!("unused")
        }
        async fn call(&mut self, command: &str, _arguments: Value) -> Result<Value> {
            match command {
                "deactivate_module" => {
                    self.deactivates += 1;
                    if self.drop_first {
                        self.drop_first = false;
                    } else {
                        self.max_speed = 76.0;
                    }
                    Ok(json!({"issued": true}))
                }
                "stop" => {
                    self.stops += 1;
                    Ok(json!({"issued": true}))
                }
                "get_ship_state" => Ok(json!({"max_speed": self.max_speed})),
                _ => Ok(json!({})),
            }
        }
        fn kept(&mut self) -> Option<gmind_client::KeptGuard<'_>> {
            None
        }
        fn since_landing(&self) -> Option<Duration> {
            None
        }
        fn recent_events(&self, _name: &str, _within: Duration) -> Option<Vec<Value>> {
            None
        }
        fn set_harmless(&self, _ships: std::collections::HashSet<String>) {}
        fn is_in_front(&self) -> Option<bool> {
            None
        }
        fn holds_lease(&self) -> bool {
            true
        }
        async fn try_claim(&mut self, _controller_id: &str, _ttl_seconds: u32) -> Result<Value> {
            Ok(json!({}))
        }
        async fn release(&mut self) -> Result<()> {
            Ok(())
        }
        async fn wait_event(&mut self, _names: &[&str], timeout: Duration) -> Result<Option<Value>> {
            tokio::time::advance(timeout).await;
            Ok(None)
        }
    }

    #[tokio::test(start_paused = true)]
    async fn release_leap_and_helm_methods_repeat_a_lost_release() {
        let strat = drill_strategy(&["otherwise: keep 30 km".to_owned()]).unwrap();
        let flyer = Flyer {
            leap_mps: 7_000.0,
            engine_mps: 78.0,
            tau_s: 4.6,
            drag_aside: 1.5,
            turns_rad_s: 1.6,
            turn_lag_s: 2.3,
        };

        let mut direct = LostReleaseClient::new(7_100.0);
        release_leap(&mut direct, &json!(99), LEAPING_MPS, true).await;
        assert_eq!((direct.deactivates, direct.stops), (2, 2), "release_leap must repeat lost release");

        let mut helm = Helm::new(strat.clone(), 45_000.0, json!(99), flyer);
        helm.held.leap = true;
        let mut drop_client = LostReleaseClient::new(7_100.0);
        let dropped_at = Instant::now();
        helm.drop_leap(&mut drop_client).await;
        assert_eq!(drop_client.deactivates, 1, "drop_leap sends one deactivate without waiting");
        assert_eq!(dropped_at.elapsed(), Duration::ZERO, "drop_leap must not wait");

        let look = |shows_leap| Look {
            asked: Instant::now(),
            ship_ball_id: None,
            ship: [0.0; 3],
            velocity: [0.0; 3],
            nose: [1.0, 0.0, 0.0],
            up: UP,
            to_target: [0.0, 0.0, 45_000.0],
            friends: Vec::new(),
            shows_leap,
            assisted: false,
        };
        tokio::time::advance(Duration::from_millis(250)).await;
        let early = helm.steer(&json!("enemy-1"), &look(true), 5.0, None);
        assert_eq!(early.leap, None, "must not repeat before SHOWN_WITHIN elapses");

        tokio::time::advance(Duration::from_millis(400)).await;
        let repeat = helm.steer(&json!("enemy-1"), &look(true), 5.0, None);
        assert_eq!(repeat.leap, Some(false), "steer must repeat a lost release after SHOWN_WITHIN");
        helm.give(&mut drop_client, repeat).await;
        assert_eq!(drop_client.deactivates, 2, "give must send the repeated deactivate");

        tokio::time::advance(Duration::from_millis(250)).await;
        let cool = helm.steer(&json!("enemy-1"), &look(true), 5.0, None);
        assert_eq!(cool.leap, None, "must not repeat on every look");

        tokio::time::advance(Duration::from_millis(400)).await;
        let cleared = helm.steer(&json!("enemy-1"), &look(false), 5.0, None);
        assert_eq!(cleared.leap, None, "must clear once shows_leap is false");

        let mut helm = Helm::new(strat.clone(), 45_000.0, json!(99), flyer);
        helm.held.leap = true;
        let mut let_go_client = LostReleaseClient::new(7_100.0);
        let let_go_at = Instant::now();
        helm.let_go(&mut let_go_client).await;
        assert_eq!((let_go_client.deactivates, let_go_client.stops), (1, 1), "let_go sends deactivate and stop");
        assert_eq!(let_go_at.elapsed(), Duration::ZERO, "let_go must not wait");

        let mut helm = Helm::new(strat, 45_000.0, json!(99), flyer);
        helm.held.leap = true;
        let mut release_client = LostReleaseClient::new(7_100.0);
        let release_at = Instant::now();
        helm.release(&mut release_client, false).await;
        assert_eq!(release_client.deactivates, 1, "release sends one deactivate without waiting");
        assert_eq!(release_at.elapsed(), Duration::ZERO, "release must not wait");
    }

    #[tokio::test(start_paused = true)]
    async fn helm_gives_keys_in_the_look_that_repeats_a_lost_release() {
        let strat = drill_strategy(&["otherwise: keep 30 km".to_owned()]).unwrap();
        let flyer = Flyer {
            leap_mps: 7_000.0,
            engine_mps: 78.0,
            tau_s: 4.6,
            drag_aside: 1.5,
            turns_rad_s: 1.6,
            turn_lag_s: 2.3,
        };
        let mut helm = Helm::new(strat, 45_000.0, json!(99), flyer);
        helm.charge = Some((Instant::now(), 1_000.0));
        helm.held.leap = true;
        let mut client = LostReleaseClient::new(7_100.0);
        helm.drop_leap(&mut client).await;

        tokio::time::advance(SHOWN_WITHIN + Duration::from_millis(50)).await;
        let look = Look {
            asked: Instant::now(),
            ship_ball_id: None,
            ship: [0.0; 3],
            velocity: [0.0; 3],
            nose: [1.0, 0.0, 0.0],
            up: UP,
            to_target: [0.0, 0.0, 45_000.0],
            friends: Vec::new(),
            shows_leap: true,
            assisted: false,
        };
        let orders = helm.steer(&json!("enemy-1"), &look, 5.0, None);
        assert_eq!(orders.leap, Some(false), "must repeat the lost release");
        assert!(
            orders.keys.is_some_and(|keys| keys != Keys::default()),
            "helm must still give steering keys in the look that repeats the release: {orders:?}"
        );
    }
}

//! A circle round another ship by short Leaps.
//!
//! [`Circle::order`] takes what one look at the two ships tells, and says where to point the nose and whether to Leap until
//! the next one. It keeps nothing and calls nothing, so that a mission and a simulator can fly by the same rules.
//!
//! The ship goes round as fast as its Leaps can hold it, and in short bursts: a course that never stays straight or even is
//! hard to lead. Its nose turns late and slower still during a Leap, so a small circle comes out wider than the one that it
//! steers for. By the laws of [`crate::flight`], a ship that Leaps at 7 km/s and turns fully round in 4.5 s flies round a ship at
//! rest at 3.3 to 4 km if it steers for 2, and at 10.5 to 12.7 if it steers for 10.

use crate::flight::Flyer;
use crate::shapes::{Vec3, add, cross, dot, norm, normalize, scale, sub};

/// On its way to the circle a ship would be there in so many seconds, with at most this share of its Leap's speed.
const CLOSES_S: f64 = 2.0;
const CLOSES_WITH: f64 = 0.45;
/// It corrects its speed in so many seconds.
const CORRECTS_S: f64 = 2.0;
/// It Leaps when it needs more than this share of its Leap's push.
const LEAPS_FROM: f64 = 0.05;
/// A Leap starts once the nose is so near the heading, 10 degrees, and ends when it is off by 20.
const LEAPS_WITHIN: f64 = 0.17;
const LEAPS_ON_WITHIN: f64 = 0.35;
/// A Leap starts with the charge that it draws in so many seconds, without which the game holds it back, and goes on with
/// what it draws until the next look.
const STARTS_WITH_S: f64 = 1.0;
const GOES_ON_WITH_S: f64 = 0.5;
/// How near a friend's ship ours may come, how far ahead we look for a close pass, and how hard we break symmetry to the
/// right when two ships meet head-on.
const CLEAR_MIN_M: f64 = 1_000.0;
const OPEN_FIRST_M: f64 = 1_500.0;
const CLEAR_OF_M: f64 = 2_600.0;
const CLEAR_AHEAD_S: f64 = 5.0;
const RIGHT_BIAS_M: f64 = 600.0;
/// Clearance gate below which a Leap or engine burn that moves closer to a friend is not started.
const GATE_CLEAR_M: f64 = 1_400.0;
/// A Leap started from rest is held for at least one look, and longer when a look is late.
const LEAP_GATE_START_S: f64 = 0.5;
const LEAP_GATE_STEP_S: f64 = 0.25;
/// A ship that crosses the line more slowly may still choose the side by which to go round.
const GOES_ROUND_FROM_MPS: f64 = 100.0;
/// Every slug hits a ship at rest. So a ship whose nose is ahead Leaps as soon as it is 20 degrees off the line, wherever it has
/// to point after that, until the ship crosses the line with this share of its Leap's speed.
const SETS_OFF_FROM: f64 = 0.35;
const SETS_OFF_TO: f64 = 0.2;

/// The circle, and what the ship that flies it can do.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Circle {
    /// How far from the other ship the circle is for which it steers.
    pub steers_for_m: f64,
    pub ship: Flyer,
    /// The charge that the Leaps draw each second, and the charge that they leave for something else, such as a cast.
    pub leap_mw: f64,
    pub keeps_mj: f64,
}

/// What a look at the two ships tells. Orders take effect some 0.2 s after the look, and it should tell where the ships will be
/// and how they will move by then, as [`Flyer::flies`] has it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CircleLook<'a> {
    /// The way from the ship to the other one.
    pub to_target: Vec3,
    pub velocity: Vec3,
    pub target_velocity: Vec3,
    /// Where the ship's nose points.
    pub nose: Vec3,
    pub charge_mj: f64,
    pub leaping: bool,
    /// The way to go round while the ship does not yet.
    pub side: Vec3,
    /// Friends' ships in view, which the ship keeps clear of.
    pub friends: &'a [Friend],
}

/// A friend's ship in view, as a look shows it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Friend {
    /// The way from our ship to the friend's, and how the friend's moves.
    pub to_friend: Vec3,
    pub velocity: Vec3,
}

/// What to do until the next look.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CircleOrder {
    /// Where the nose has to point.
    pub heading: Vec3,
    /// How the heading turns with the line between the ships: the axis, as long as it turns in radians a second.
    pub turns: Vec3,
    /// Whether to Leap. Keep the throttle at full all the while: a Leap raises it over a second from where it stands, so that
    /// a Leap of half a second from rest does a sixth of its work.
    pub leap: bool,
}

impl Circle {
    /// The speed at which Leaps without a break could hold the ship on the circle: on the curve, v^2 / r, and against the
    /// drag, v / tau. The stronger drag across the nose changes it by less than 2%.
    fn fastest_mps(&self) -> f64 {
        let (drag, push) = (self.ship.tau_s.powi(-2), self.ship.leap_mps / self.ship.tau_s);
        self.steers_for_m * (0.5 * (drag.hypot(2.0 * push / self.steers_for_m) - drag)).sqrt()
    }

    /// What the ship that `look` shows does until the next look.
    pub fn order(&self, look: &CircleLook<'_>) -> CircleOrder {
        let Flyer { leap_mps, tau_s, drag_aside, .. } = self.ship;
        let distance_m = norm(look.to_target).max(1.0);
        let line = normalize(look.to_target).unwrap_or([1.0, 0.0, 0.0]);
        let across = |way: Vec3| sub(way, scale(line, dot(way, line)));
        let moves = sub(look.velocity, look.target_velocity);
        // Only its own course tells on which side it goes round. By the course of a target that weaves, a ship at rest would turn
        // its nose back and forth and never Leap.
        let crosses = across(look.velocity);
        let way = normalize(if norm(crosses) > GOES_ROUND_FROM_MPS { crosses } else { across(look.side) })
            .or_else(|| normalize(cross(line, [0.0, 0.0, 1.0])))
            .unwrap_or([0.0, 1.0, 0.0]);

        // How fast it closes in and goes round, and should.
        let (closes, round) = (dot(moves, line), dot(moves, way));
        let most = CLOSES_WITH * leap_mps;
        let wants_closes = ((distance_m - self.steers_for_m) / CLOSES_S).clamp(-most, most);
        // The line turns meanwhile, and with it what counts as closing in.
        let turns = round / distance_m;
        let inward = (wants_closes - closes) / CORRECTS_S + turns * round;
        let onward = (self.fastest_mps() - round) / CORRECTS_S - turns * closes;
        let speeds_up = add(scale(line, inward), scale(way, onward));
        let (speeds_up, avoiding) = avoid_friends(self.ship, look.velocity, speeds_up, look.friends);
        // The nose points where the push has to go: against the drag, as if all of it were the stronger one across the nose.
        // Along the nose it is weaker, and the push may be less by that.
        let drive = add(scale(look.velocity, drag_aside), scale(speeds_up, tau_s));
        let ahead = normalize(drive).unwrap_or(line);
        let push_mps = norm(drive) - (drag_aside - 1.0) * dot(look.velocity, ahead);

        let (within, seconds) = if look.leaping { (LEAPS_ON_WITHIN, GOES_ON_WITH_S) } else { (LEAPS_WITHIN, STARTS_WITH_S) };
        let charged = look.charge_mj - self.keeps_mj >= self.leap_mw * seconds;
        let points_aside = dot(look.nose, line) > 0.0 && dot(look.nose, way) > SETS_OFF_FROM.sin();
        let sets_off = !avoiding && points_aside && norm(crosses) < SETS_OFF_TO * leap_mps;
        let heading = if charged && sets_off { look.nose } else { ahead };
        let hold_s = if look.leaping { LEAP_GATE_STEP_S } else { LEAP_GATE_START_S };
        let blocked = leap_blocked(self.ship, look.velocity, look.nose, hold_s, look.friends);
        let leap = charged && !blocked && push_mps > LEAPS_FROM * leap_mps && dot(heading, look.nose) > within.cos();
        let turns = if avoiding { [0.0; 3] } else { scale(cross(way, line), turns) };
        CircleOrder { heading, turns, leap }
    }
}

/// Odd unit vector square to `u`: opposite for two ships that see each other along `u` and `-u`, so neither needs to know the
/// other's identity to dodge the other way.
fn right_of(u: Vec3) -> Vec3 {
    let axis = if u[1].abs() < 0.99 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
    normalize(cross(u, axis)).unwrap_or([0.0, 0.0, 1.0])
}

/// Avoidance push away from friends in view that are near or whose closest approach over [`CLEAR_AHEAD_S`] falls below
/// [`CLEAR_OF_M`]. Returns `(desired_accel, active)` where `active` is false when no friend is near, leaving `speeds_up`
/// untouched.
pub(crate) fn avoid_friends(ship: Flyer, velocity: Vec3, speeds_up: Vec3, friends: &[Friend]) -> (Vec3, bool) {
    if friends.is_empty() {
        return (speeds_up, false);
    }
    let a_max = ship.leap_mps / ship.tau_s;
    let (mut open_dir, mut open_first) = ([0.0; 3], false);
    let (mut avoid_dir, mut max_share) = ([0.0; 3], 0.0_f64);
    for friend in friends {
        let d = friend.to_friend;
        let dist_m = norm(d);
        let u = normalize(d).unwrap_or([1.0, 0.0, 0.0]);
        let w = sub(friend.velocity, velocity);
        let w_sq = dot(w, w);
        let opening_mps = dot(w, u);
        if dist_m < CLEAR_MIN_M || (dist_m < OPEN_FIRST_M && dist_m + opening_mps * ship.tau_s < CLEAR_OF_M) {
            open_first = true;
            let weight = (OPEN_FIRST_M - dist_m).max(100.0) / OPEN_FIRST_M;
            let away = if opening_mps < -300.0 {
                // Closing fast at short range: dodge right across the closing line rather than braking head-on.
                let r = right_of(u);
                let r_perp = normalize(sub(r, scale(w, dot(r, w) / w_sq.max(1e-9)))).unwrap_or(r);
                normalize(sub(r_perp, scale(u, 0.5))).unwrap_or(r_perp)
            } else {
                scale(u, -1.0)
            };
            open_dir = add(open_dir, scale(away, weight));
            continue;
        }
        let t_raw = if w_sq > 1e-6 { (-dot(d, w) / w_sq).max(0.0) } else { 0.0 };
        let t_cpa = t_raw.min(CLEAR_AHEAD_S);
        let nearest = add(d, scale(w, t_cpa));
        let near_m = norm(nearest);
        if near_m >= CLEAR_OF_M {
            continue;
        }
        let share = ((CLEAR_OF_M - near_m) / (CLEAR_OF_M - CLEAR_MIN_M)).clamp(0.0, 1.0);
        let away = if t_cpa <= 1e-6 {
            scale(u, -1.0)
        } else {
            // Use the unclamped perpendicular miss vector so clamping `t_cpa` never steers downstream along `w`.
            let lateral = add(d, scale(w, t_raw));
            let r = right_of(u);
            let r_perp = normalize(sub(r, scale(w, dot(r, w) / w_sq))).unwrap_or(r);
            normalize(add(scale(lateral, -1.0), scale(r_perp, RIGHT_BIAS_M))).unwrap_or(r_perp)
        };
        avoid_dir = add(avoid_dir, scale(away, share));
        max_share = max_share.max(share);
    }
    if open_first {
        let away = normalize(open_dir).unwrap_or([0.0, 0.0, 1.0]);
        // Push directly away from friends within minimum range, canceling inward velocity.
        let away_mps = dot(velocity, away);
        let wants_mps = (CLEAR_OF_M - OPEN_FIRST_M).max(400.0) / ship.tau_s;
        let push = ((wants_mps - away_mps) / CORRECTS_S).clamp(0.25 * a_max, a_max);
        return (scale(away, push), true);
    }
    if max_share <= 0.0 {
        return (speeds_up, false);
    }
    let away = normalize(avoid_dir).unwrap_or([0.0, 0.0, 1.0]);
    let want_away = max_share * a_max;
    let along = dot(speeds_up, away);
    let keep = (1.0 - max_share).clamp(0.0, 1.0);
    let perp = scale(sub(speeds_up, scale(away, along)), keep);
    (add(perp, scale(away, along.max(want_away))), true)
}

/// Whether starting or holding a Leap along `nose` for `hold_s` would take the ship within [`GATE_CLEAR_M`] of a friend and
/// closer than coasting without the Leap.
pub(crate) fn leap_blocked(ship: Flyer, velocity: Vec3, nose: Vec3, hold_s: f64, friends: &[Friend]) -> bool {
    burn_blocked(ship, velocity, nose, ship.leap_mps, hold_s, friends)
}

/// Whether driving on engines along `nose` would take the ship within [`GATE_CLEAR_M`] of a friend and closer than coasting.
pub(crate) fn engine_blocked(ship: Flyer, velocity: Vec3, nose: Vec3, hold_s: f64, friends: &[Friend]) -> bool {
    burn_blocked(ship, velocity, nose, ship.engine_mps, hold_s, friends)
}

/// Whether pushing at `push_mps` along `nose` for `hold_s` and then coasting brings the closest approach to any friend inside
/// [`GATE_CLEAR_M`] and closer than coasting with no push.
fn burn_blocked(ship: Flyer, velocity: Vec3, nose: Vec3, push_mps: f64, hold_s: f64, friends: &[Friend]) -> bool {
    if friends.is_empty() || push_mps <= 0.0 {
        return false;
    }
    let tau = ship.tau_s;
    let tau_aside = tau / ship.drag_aside;
    let v_along = dot(velocity, nose);
    let v_aside = sub(velocity, scale(nose, v_along));
    let (k_a, k_s) = ((-hold_s / tau).exp(), (-hold_s / tau_aside).exp());
    let sample_at = |push: f64, t: f64| -> Vec3 {
        if t <= hold_s {
            let (ka, ks) = ((-t / tau).exp(), (-t / tau_aside).exp());
            let along_m = push * t + (v_along - push) * tau * (1.0 - ka);
            add(scale(nose, along_m), scale(v_aside, tau_aside * (1.0 - ks)))
        } else {
            let p1_along = push * hold_s + (v_along - push) * tau * (1.0 - k_a);
            let v1_along = push + (v_along - push) * k_a;
            let p1_aside = scale(v_aside, tau_aside * (1.0 - k_s));
            let v1_aside = scale(v_aside, k_s);
            let s = t - hold_s;
            let along_m = p1_along + v1_along * tau * (1.0 - (-s / tau).exp());
            let aside = add(p1_aside, scale(v1_aside, tau_aside * (1.0 - (-s / tau_aside).exp())));
            add(scale(nose, along_m), aside)
        }
    };
    let times = [0.0, hold_s, hold_s + 0.5, hold_s + 1.0, hold_s + 2.0, hold_s + 3.5, hold_s + 5.5, hold_s + 9.0];
    let with_pts = times.map(|t| sample_at(push_mps, t));
    let free_pts = times.map(|t| sample_at(0.0, t));
    let min_gap = |pts: &[Vec3; 8], friend: &Friend| -> f64 {
        let mut best = f64::INFINITY;
        for i in 0..7 {
            let r0 = sub(add(friend.to_friend, scale(friend.velocity, times[i])), pts[i]);
            let r1 = sub(add(friend.to_friend, scale(friend.velocity, times[i + 1])), pts[i + 1]);
            let step = sub(r1, r0);
            let u = (-dot(r0, step) / dot(step, step).max(1e-9)).clamp(0.0, 1.0);
            best = best.min(norm(add(r0, scale(step, u))));
        }
        best
    };
    for friend in friends {
        let with_m = min_gap(&with_pts, friend);
        if with_m >= GATE_CLEAR_M {
            continue;
        }
        let free_m = min_gap(&free_pts, friend);
        let end_with = norm(sub(add(friend.to_friend, scale(friend.velocity, hold_s)), with_pts[1]));
        let end_free = norm(sub(add(friend.to_friend, scale(friend.velocity, hold_s)), free_pts[1]));
        if with_m < free_m - 1.0 || (with_m <= free_m + 1.0 && end_with < end_free - 0.1) {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::steer::{SteerLook, SteerOrder};

    /// A ship that turns fully round in 4.5 s, and one that is lighter and has Leaps three times as strong.
    const SHIP: Flyer =
        Flyer { leap_mps: 7_000.0, engine_mps: 78.0, tau_s: 4.6, drag_aside: 1.5, turns_rad_s: 1.6, turn_lag_s: 2.3 };
    const STRONG: Flyer = Flyer { leap_mps: 21_000.0, tau_s: 2.4, turn_lag_s: 1.2, ..SHIP };
    const CIRCLE: Circle = Circle { steers_for_m: 8_000.0, ship: SHIP, leap_mw: 2.0, keeps_mj: 0.0 };
    const LOOK: CircleLook<'static> = CircleLook {
        to_target: [13_000.0, 0.0, 0.0],
        velocity: [0.0, 3_600.0, 0.0],
        target_velocity: [0.0; 3],
        nose: [1.0, 0.0, 0.0],
        charge_mj: 10.0,
        leaping: false,
        side: [0.0, 1.0, 0.0],
        friends: &[],
    };

    /// Flies for two minutes from `at` by flight keys and Leaps, as [`crate::steer::tests::flies`] does.
    fn fly(circle: &Circle, at: Vec3, target: impl Fn(f64) -> Vec3) -> ([f64; 2], [f64; 2], f64, f64) {
        crate::steer::tests::flies(circle.ship, at, target, |_, look| {
            let SteerLook { to_target, velocity, target_velocity, nose, charge_mj, leaping, side, friends, .. } = *look;
            let order = circle.order(&CircleLook { to_target, velocity, target_velocity, nose, charge_mj, leaping, side, friends });
            SteerOrder { heading: Some(order.heading), turns: order.turns, leap: order.leap, engines: true, ..SteerOrder::default() }
        })
    }

    #[test]
    fn a_ship_goes_round_without_a_pause_from_wherever_it_starts() {
        let (far, near, aside) = ([40_000.0, 0.0, 0.0], [-900.0, 1_200.0, 1_400.0], [9_000.0, 0.0, 9_000.0]);
        for (steers_for_m, least_m, most_m) in [(2_000.0, 2_500.0, 7_500.0), (10_000.0, 8_000.0, 16_000.0)] {
            for (at, target_velocity) in [(far, [0.0; 3]), (near, [0.0; 3]), (aside, [300.0, -500.0, 1_800.0])] {
                let circle = Circle { steers_for_m, ..CIRCLE };
                let (distances, turns, leapt, _) = fly(&circle, at, |_| target_velocity);
                let flown = format!("for {steers_for_m} from {at:?}: {distances:.0?} m, {turns:.1?} degrees a second, {leapt:.2}");
                assert!(distances[0] > least_m && distances[1] < most_m, "{flown}");
                assert!(turns[0] > 5.0 && turns[1] < 45.0 && (0.5..0.95).contains(&leapt), "{flown}");
            }
        }
    }

    #[test]
    fn a_ship_with_a_stronger_leap_goes_round_nearer_and_faster() {
        let circle = Circle { steers_for_m: 1_000.0, ship: STRONG, leap_mw: 6.0, ..CIRCLE };
        let (distances, turns, leapt, _) = fly(&circle, [40_000.0, 0.0, 0.0], |_| [0.0; 3]);
        let flown = format!("{distances:.0?} m, {turns:.1?} degrees a second, leapt {leapt:.2}");
        assert!(distances[0] > 4_500.0 && distances[1] < 7_500.0 && turns[0] > 30.0 && leapt < 0.6, "{flown}");
    }

    #[test]
    fn a_ship_at_rest_sets_off_at_once_however_its_target_weaves() {
        // The target is ahead and comes at 3 km/s, 10 degrees to one side and then to the other for 3 s each.
        for (km, side) in [(36.0, 1.0), (36.0, -1.0), (10.0, 1.0), (10.0, -1.0)] {
            let weaves = |t: f64| [-2_950.0, 520.0 * side * if t % 6.0 < 3.0 { 1.0 } else { -1.0 }, 0.0];
            let (.., off_s) = fly(&CIRCLE, [-1_000.0 * km, 0.0, 0.0], weaves);
            assert!(off_s <= 3.0, "{km} km, {side}: {off_s} s");
        }
    }

    #[test]
    fn a_leap_needs_a_nose_that_points_the_right_way_and_charge() {
        let heading = CIRCLE.order(&LOOK).heading;
        let leaps = |off_deg: f64, leaping: bool, charge_mj: f64, circle: Circle| {
            let nose = normalize(add(heading, scale(cross([0.0, 0.0, 1.0], heading), off_deg.to_radians().tan()))).unwrap();
            circle.order(&CircleLook { nose, leaping, charge_mj, ..LOOK }).leap
        };
        assert!(leaps(9.0, false, 2.1, CIRCLE) && !leaps(11.0, false, 2.1, CIRCLE) && !leaps(9.0, false, 1.9, CIRCLE));
        assert!(leaps(19.0, true, 1.1, CIRCLE) && !leaps(21.0, true, 1.1, CIRCLE) && !leaps(19.0, true, 0.9, CIRCLE));
        let keeps = Circle { keeps_mj: 5.0, ..CIRCLE };
        assert!(leaps(0.0, false, 7.1, keeps) && !leaps(0.0, false, 6.9, keeps));
        // A ship that coasts onto its circle by itself saves the Leap.
        let coasts = CircleLook { to_target: [4_000.0, 0.0, 0.0], velocity: [1_593.0, 2_408.0, 0.0], ..LOOK };
        let nose = CIRCLE.order(&coasts).heading;
        assert!(!CIRCLE.order(&CircleLook { nose, ..coasts }).leap);
    }

    #[test]
    fn a_ship_at_rest_goes_round_by_the_side_that_it_is_told() {
        let at_rest = CircleLook { velocity: [0.0; 3], ..LOOK };
        for side in [[0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [3.0, 0.0, -2.0]] {
            let order = CIRCLE.order(&CircleLook { side, ..at_rest });
            assert!(dot(order.heading, sub(side, [side[0], 0.0, 0.0])) > 0.0 && order.heading[0] > 0.0, "{side:?}: {order:?}");
        }
        // One that already goes round keeps its side.
        assert!(CIRCLE.order(&CircleLook { side: [0.0, -1.0, 0.0], ..LOOK }).heading[1] > 0.0);
        for (to_target, side) in [([5_000.0, 0.0, 0.0], [1.0, 0.0, 0.0]), ([0.0, 0.0, 5_000.0], [0.0; 3]), ([0.0; 3], [0.0; 3])] {
            let order = CIRCLE.order(&CircleLook { to_target, side, ..at_rest });
            assert!((norm(order.heading) - 1.0).abs() < 1e-9 && norm(order.turns).is_finite(), "{order:?}");
        }
    }

    const COUNTS_AFTER_S: f64 = 0.2;

    /// Flies two ships with the same moves round one target at the origin for `minutes` minutes. When `stale_every > 1`, each
    /// ship reads the other's place only every `stale_every` looks and projects it from the last two readings, as the live
    /// drill does. Returns `(nearest_after_open_m, opened_within_s, bands)` where `nearest_after_open_m` is the smallest true
    /// distance once the two have been more than 1 km apart, and `bands` is `[min, max]` target distance per ship after 30 s.
    fn fly_two_moves(
        moves: &str,
        at: [Vec3; 2],
        sides: [Vec3; 2],
        minutes: f64,
        stale_every: usize,
    ) -> (f64, Option<f64>, [[f64; 2]; 2]) {
        use crate::flight::{Held, Keys, Moving};
        use crate::steer::tests::LOOK_S;
        use crate::steer::Steer;
        use crate::strategy::Strategy;

        let order = Strategy::parse("test", &format!("otherwise: {moves}")).unwrap().rules[0].order;
        let ship = Flyer { turns_rad_s: 1.59, ..SHIP };
        let mut steers = [Steer::new(ship, 2.0, 0.0, LOOK_S, 1), Steer::new(ship, 2.0, 0.0, LOOK_S, 2)];
        let mut ships = at.map(|at| (Moving { at, velocity: [0.0; 3], nose: [1.0, 0.0, 0.0], up: crate::flight::UP, turns: [0.0; 2] }, Held::default()));
        // Last two observed places `(time_s, pos)` of the other ship, for stale tracking.
        let mut seen_other: [Vec<(f64, Vec3)>; 2] = [Vec::new(), Vec::new()];
        let mut been_apart = norm(sub(at[1], at[0])) > CLEAR_MIN_M;
        let mut opened_at = been_apart.then_some(0.0);
        let (mut nearest_m, mut bands) = (f64::INFINITY, [[f64::INFINITY, 0.0]; 2]);
        let looks = (minutes * 60.0 / LOOK_S).round() as usize;
        for look in 0..looks {
            let now_s = LOOK_S * look as f64;
            let was = sub(ships[1].0.at, ships[0].0.at);
            if look % stale_every == 0 {
                for n in 0..2 {
                    let other_at = ships[1 - n].0.at;
                    seen_other[n].push((now_s, other_at));
                    if seen_other[n].len() > 2 {
                        seen_other[n].remove(0);
                    }
                }
            }
            let thens = [0, 1].map(|n| ship.flies(&ships[n].0, &ships[n].1, COUNTS_AFTER_S));
            let order_s = now_s + COUNTS_AFTER_S;
            for n in 0..2 {
                let then = &thens[n];
                let friend = if stale_every <= 1 {
                    let other = &thens[1 - n];
                    Friend { to_friend: sub(other.at, then.at), velocity: other.velocity }
                } else {
                    let samples = &seen_other[n];
                    let (t1, p1) = *samples.last().unwrap();
                    let vel = if samples.len() >= 2 {
                        let (t0, p0) = samples[0];
                        scale(sub(p1, p0), 1.0 / (t1 - t0).max(1e-6))
                    } else {
                        [0.0; 3]
                    };
                    let pred = add(p1, scale(vel, (order_s - t1).max(0.0)));
                    Friend { to_friend: sub(pred, then.at), velocity: vel }
                };
                let seen = SteerLook {
                    to_target: scale(then.at, -1.0),
                    velocity: then.velocity,
                    target_velocity: [0.0; 3],
                    target_course: [0.0; 3],
                    target_tau_s: 4.0,
                    their_fire: None,
                    nose: then.nose,
                    charge_mj: 50.0,
                    leaping: ships[n].1.leap,
                    side: sides[n],
                    friends: std::slice::from_ref(&friend),
                    incoming: &[],
                };
                let wanted = steers[n].order(order_s, &order, &seen);
                let keys = wanted.heading.map_or(Keys::default(), |h| ship.keys(then, h, wanted.turns, wanted.leap, LOOK_S));
                ships[n].1 = Held { keys, leap: wanted.leap, engines: wanted.engines, strafe: wanted.strafe };
                ships[n].0 = ship.flies(then, &ships[n].1, LOOK_S - COUNTS_AFTER_S);
            }
            let now_gap = sub(ships[1].0.at, ships[0].0.at);
            let step = sub(now_gap, was);
            let part = (-dot(was, step) / dot(step, step).max(1e-9)).clamp(0.0, 1.0);
            let min_step_m = norm(add(was, scale(step, part)));
            if !been_apart && norm(now_gap) > CLEAR_MIN_M {
                been_apart = true;
                opened_at = Some(now_s + LOOK_S);
            } else if been_apart {
                nearest_m = nearest_m.min(min_step_m);
            }
            if now_s >= 30.0 {
                for (band, (moving, _)) in bands.iter_mut().zip(&ships) {
                    *band = [band[0].min(norm(moving.at)), band[1].max(norm(moving.at))];
                }
            }
        }
        (nearest_m, opened_at, bands)
    }

    #[test]
    fn two_ships_circling_from_all_starts_stay_more_than_1_km_apart_over_five_minutes() {
        let up = [0.0, 0.0, 1.0];
        let down = [0.0, 0.0, -1.0];
        let side = [0.0, 1.0, 0.0];
        let cases = [
            ("behind each other", [[40_000.0, 0.0, 0.0], [42_500.0, 0.0, 0.0]], [side, side]),
            ("opposite same plane", [[40_000.0, 0.0, 0.0], [-40_000.0, 0.0, 0.0]], [side, side]),
            ("opposite reverse way", [[40_000.0, 0.0, 0.0], [-40_000.0, 0.0, 0.0]], [side, scale(side, -1.0)]),
            ("200 m apart sideways", [[40_000.0, 0.0, 0.0], [40_000.0, 200.0, 0.0]], [up, up]),
            ("200 m apart sideways opposite", [[40_000.0, 0.0, 0.0], [40_000.0, 0.0, 200.0]], [side, side]),
            ("crossing planes", [[40_000.0, 0.0, 0.0], [0.0, 40_000.0, 0.0]], [up, up]),
            ("crossing opposite sides", [[40_000.0, 0.0, 0.0], [0.0, 0.0, 40_000.0]], [side, down]),
        ];
        for (name, at, sides) in cases {
            let (nearest_m, opened_at, bands) = fly_two_moves("keep 2 km, circle", at, sides, 5.0, 1);
            let msg = format!("{name}: nearest {nearest_m:.0} m, opened {opened_at:?} s, bands {bands:.0?}");
            assert!(opened_at.is_some_and(|s| s < 10.0), "{msg}");
            assert!(nearest_m > CLEAR_MIN_M, "{msg}");
            for band in bands {
                assert!(band[0] > 1_800.0 && band[1] < 9_500.0, "{msg}");
            }
        }
    }

    #[test]
    fn two_ships_that_read_each_other_only_every_second_look_seldom_come_within_1_km() {
        // One pair of paths says little, as a small change of the start gives others: so many starts spread over all sides.
        const STARTS: usize = 200;
        let share = |n: usize, by: f64| (n as f64 * by).fract();
        let way = |n: usize, by: [f64; 2]| {
            let (height, round) = (2.0 * share(n, by[0]) - 1.0, 2.0 * std::f64::consts::PI * share(n, by[1]));
            let level = (1.0 - height * height).sqrt();
            [level * round.cos(), height, level * round.sin()]
        };
        let near = (1..=STARTS).filter(|&n| {
            let at = [scale(way(n, [0.618, 0.414]), 40_000.0), scale(way(n, [0.732, 0.236]), 41_000.0)];
            let sides = [way(n, [0.317, 0.606]), way(n, [0.123, 0.359])];
            let (nearest_m, _, _) = fly_two_moves("keep 2 km, circle", at, sides, 5.0, 2);
            assert!(nearest_m > 200.0, "start {n}: nearest {nearest_m:.0} m");
            nearest_m < CLEAR_MIN_M
        });
        let near = near.count();
        assert!(near <= STARTS / 20, "{near} of {STARTS} pairs came within 1 km");
    }

    #[test]
    fn no_friend_near_gives_exact_same_circle_order_as_alone() {
        let far = Friend { to_friend: [10_000.0, 0.0, 0.0], velocity: [0.0; 3] };
        let receding = Friend { to_friend: [3_000.0, 0.0, 0.0], velocity: [2_000.0, 0.0, 0.0] };
        assert_eq!(CIRCLE.order(&LOOK), CIRCLE.order(&CircleLook { friends: &[far, receding], ..LOOK }));
    }

    #[test]
    fn a_leap_or_burn_through_a_friends_place_within_reach_is_not_started() {
        // Ship at rest pointing +X, friend 2 km ahead on +X. A Leap would pass through the friend.
        let ahead = Friend { to_friend: [2_000.0, 0.0, 0.0], velocity: [0.0; 3] };
        assert!(leap_blocked(SHIP, [0.0; 3], [1.0, 0.0, 0.0], LEAP_GATE_START_S, &[ahead]));
        // Nose pointing away from friend: Leap is allowed.
        assert!(!leap_blocked(SHIP, [0.0; 3], [-1.0, 0.0, 0.0], LEAP_GATE_START_S, &[ahead]));
        // Friend 20 km ahead: beyond single-pulse Leap reach from rest.
        let far = Friend { to_friend: [20_000.0, 0.0, 0.0], velocity: [0.0; 3] };
        assert!(!leap_blocked(SHIP, [0.0; 3], [1.0, 0.0, 0.0], LEAP_GATE_START_S, &[far]));
        // Friend 1.1 km ahead: engine burn toward them is blocked; burning away is allowed.
        let close = Friend { to_friend: [1_100.0, 0.0, 0.0], velocity: [0.0; 3] };
        assert!(engine_blocked(SHIP, [0.0; 3], [1.0, 0.0, 0.0], 0.25, &[close]));
        assert!(!engine_blocked(SHIP, [0.0; 3], [-1.0, 0.0, 0.0], 0.25, &[close]));
    }
}

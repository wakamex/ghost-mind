//! A circle around another ship by short Leaps.
//!
//! [`Circle::order`] takes what one look at the two ships tells, and says where to point the nose and whether to Leap until
//! the next one. It keeps nothing and calls nothing, so that a mission and a simulator can fly by the same rules.
//!
//! The ship goes round as fast as its Leaps can hold it, and in short bursts: a course that never stays straight or even is
//! hard to lead. Its nose hardly turns during a Leap and falls behind, so the circle that it flies is wider than the one it
//! steers for. By the model of the tests, a ship that Leaps at 7.1 km/s and steers for 8 km flies round at some 13.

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
    /// The speed that the ship's Leaps reach in the end.
    pub leap_mps: f64,
    /// The time in which the ship loses 63% of its speed when nothing drives it, as [`crate::LeapShipParams::tau_s`] has it.
    pub tau_s: f64,
    /// The charge that the Leaps draw each second, and the charge that they leave for something else, such as a cast.
    pub leap_mw: f64,
    pub keeps_mj: f64,
}

/// What a look at the two ships tells. If orders take effect late, it should tell where the ships will be by then.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CircleLook {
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
    /// drag, v / tau.
    fn fastest_mps(&self) -> f64 {
        let (drag, push) = (self.tau_s.powi(-2), self.leap_mps / self.tau_s);
        self.steers_for_m * (0.5 * (drag.hypot(2.0 * push / self.steers_for_m) - drag)).sqrt()
    }

    /// What the ship that `look` shows does until the next look.
    pub fn order(&self, look: &CircleLook) -> CircleOrder {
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
        let most = CLOSES_WITH * self.leap_mps;
        let wants_closes = ((distance_m - self.steers_for_m) / CLOSES_S).clamp(-most, most);
        // The line turns meanwhile, and with it what counts as closing in.
        let turns = round / distance_m;
        let inward = (wants_closes - closes) / CORRECTS_S + turns * round;
        let onward = (self.fastest_mps() - round) / CORRECTS_S - turns * closes;
        let push = add(scale(line, inward), scale(way, onward));
        let drive = add(look.velocity, scale(push, self.tau_s));

        let (within, seconds) = if look.leaping { (LEAPS_ON_WITHIN, GOES_ON_WITH_S) } else { (LEAPS_WITHIN, STARTS_WITH_S) };
        let charged = look.charge_mj - self.keeps_mj >= self.leap_mw * seconds;
        let points_aside = dot(look.nose, line) > 0.0 && dot(look.nose, way) > SETS_OFF_FROM.sin();
        let sets_off = points_aside && norm(crosses) < SETS_OFF_TO * self.leap_mps;
        let heading = if charged && sets_off { look.nose } else { normalize(drive).unwrap_or(line) };
        let leap = charged && norm(drive) > LEAPS_FROM * self.leap_mps && dot(heading, look.nose) > within.cos();
        CircleOrder { heading, turns: scale(cross(way, line), turns), leap }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CIRCLE: Circle = Circle { steers_for_m: 8_000.0, leap_mps: 7_100.0, tau_s: 2.0, leap_mw: 2.0, keeps_mj: 0.0 };
    const LOOK: CircleLook = CircleLook {
        to_target: [13_000.0, 0.0, 0.0],
        velocity: [0.0, 3_600.0, 0.0],
        target_velocity: [0.0; 3],
        nose: [1.0, 0.0, 0.0],
        charge_mj: 10.0,
        leaping: false,
        side: [0.0, 1.0, 0.0],
    };

    /// Flies for two minutes from `at`, with four looks a second, whose orders to Leap take effect `late` looks later. The nose
    /// follows the heading by 62 degrees a second at most, and by 6 during a Leap. Gives the least and the greatest distance
    /// and turn of the line in degrees a second after the first 20 s, the share of the time that the ship Leaps, and after how
    /// many seconds it first crosses the line at 1 km/s.
    fn fly(circle: &Circle, at: Vec3, target: impl Fn(f64) -> Vec3, late: usize) -> ([f64; 2], [f64; 2], f64, f64) {
        const DT: f64 = 0.01;
        let (mut to_target, mut velocity, mut nose) = (scale(at, -1.0), [0.0; 3], [1.0, 0.0, 0.0]);
        let mut orders = vec![false; late];
        let (mut distances, mut turns, mut leapt) = ([f64::INFINITY, 0.0], [f64::INFINITY, 0.0], 0);
        let (mut leaping, mut off_s) = (false, f64::INFINITY);
        for look in 0..480 {
            let target_velocity = target(0.25 * f64::from(look));
            let seen = CircleLook { to_target, velocity, target_velocity, nose, leaping, side: [0.0, 0.0, 1.0], ..LOOK };
            let CircleOrder { mut heading, turns: axis, leap } = circle.order(&seen);
            orders.push(leap);
            leaping = orders.remove(0);
            for _ in 0..25 {
                heading = add(heading, scale(cross(axis, heading), DT));
                let off = cross(nose, heading);
                let turn = add(scale(off, 1.0 / norm(off).max(1e-9) * norm(off).atan2(dot(nose, heading))), axis);
                let most = if leaping { 0.108 } else { 1.08 };
                nose = normalize(add(nose, scale(cross(scale(turn, (most / norm(turn).max(1e-9)).min(1.0)), nose), DT))).unwrap();
                let drive = scale(nose, if leaping { circle.leap_mps } else { 0.0 });
                velocity = add(velocity, scale(sub(drive, velocity), DT / circle.tau_s));
                to_target = add(to_target, scale(sub(target_velocity, velocity), DT));
            }
            let distance_m = norm(to_target);
            if norm(cross(to_target, velocity)) > 1_000.0 * distance_m {
                off_s = off_s.min(0.25 * f64::from(look + 1));
            }
            if look >= 80 {
                let turns_deg_s = (norm(cross(to_target, sub(velocity, target_velocity))) / distance_m.powi(2)).to_degrees();
                for (range, now) in [(&mut distances, distance_m), (&mut turns, turns_deg_s)] {
                    *range = [range[0].min(now), range[1].max(now)];
                }
                leapt += usize::from(leaping);
            }
        }
        (distances, turns, leapt as f64 / 400.0, off_s)
    }

    #[test]
    fn a_ship_goes_round_without_a_pause_from_wherever_it_starts() {
        let (far, near, aside) = ([40_000.0, 0.0, 0.0], [-900.0, 1_200.0, 1_400.0], [9_000.0, 0.0, 9_000.0]);
        for late in [0, 1, 2] {
            for (at, target_velocity) in [(far, [0.0; 3]), (near, [0.0; 3]), (aside, [300.0, -500.0, 1_800.0])] {
                let (distances, turns, leapt, _) = fly(&CIRCLE, at, |_| target_velocity, late);
                let flown = format!("{late} looks late from {at:?}: {distances:.0?} m, {turns:.1?} degrees a second, leapt {leapt:.2}");
                assert!(distances[0] > 10_000.0 && distances[1] < 18_000.0, "{flown}");
                assert!(turns[0] > 6.0 && turns[1] < 30.0 && (0.5..0.7).contains(&leapt), "{flown}");
            }
        }
    }

    #[test]
    fn a_ship_with_a_stronger_leap_goes_round_nearer_and_faster() {
        let circle = Circle { steers_for_m: 1_000.0, leap_mps: 21_400.0, tau_s: 2.3, leap_mw: 6.0, ..CIRCLE };
        let (distances, turns, leapt, _) = fly(&circle, [40_000.0, 0.0, 0.0], |_| [0.0; 3], 0);
        let flown = format!("{distances:.0?} m, {turns:.1?} degrees a second, leapt {leapt:.2}");
        assert!(distances[0] > 5_000.0 && distances[1] < 13_000.0 && turns[0] > 15.0 && leapt < 0.5, "{flown}");
    }

    #[test]
    fn a_ship_at_rest_sets_off_at_once_however_its_target_weaves() {
        // The target is ahead and comes at 3 km/s, 10 degrees to one side and then to the other for 3 s each.
        for (km, side) in [(36.0, 1.0), (36.0, -1.0), (10.0, 1.0), (10.0, -1.0)] {
            let weaves = |t: f64| [-2_950.0, 520.0 * side * if t % 6.0 < 3.0 { 1.0 } else { -1.0 }, 0.0];
            let (.., off_s) = fly(&CIRCLE, [-1_000.0 * km, 0.0, 0.0], weaves, 0);
            assert!(off_s <= 1.5, "{km} km, {side}: {off_s} s");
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
        let coasts = CircleLook { to_target: [4_000.0, 0.0, 0.0], velocity: [4_640.0, 2_000.0, 0.0], ..LOOK };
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
}

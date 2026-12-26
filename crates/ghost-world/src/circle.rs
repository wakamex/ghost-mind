//! Two ways round another ship by short Leaps: a circle, and Leaps aside now and then.
//!
//! [`Circle::order`] takes what one look at the two ships tells, and says where to point the nose and whether to Leap until
//! the next one. It keeps nothing and calls nothing, so that a mission and a simulator can fly by the same rules.
//! [`SideLeaps::order`] says the same for a ship that Leaps square to the line to the other one for a moment every second or
//! so, and keeps only when it Leaps.
//!
//! The ship goes round as fast as its Leaps can hold it, and in short bursts: a course that never stays straight or even is
//! hard to lead. Its nose turns late and slower still during a Leap, so a small circle comes out wider than the one that it
//! steers for. By the laws of [`crate::flight`], a ship that Leaps at 7 km/s and turns fully round in 4.5 s flies round a ship at
//! rest at 3.3 to 4 km if it steers for 2, and at 10.5 to 12.7 if it steers for 10.

use crate::flight::Flyer;
use crate::shapes::{Vec3, add, cross, dot, norm, normalize, scale, sub};
use std::f64::consts::FRAC_PI_2;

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
/// A ship that Leaps aside turns its Leaps towards the distance that it keeps by a right angle times the share of this that it is
/// off, and once it is off by more, it Leaps straight back.
pub(crate) const JUMPS_WITHIN_M: f64 = 8_000.0;
/// Its orders are made for four looks a second: a Leap that would end within half of the time to the next look ends now.
const LOOK_S: f64 = 0.25;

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

/// A ship that Leaps square to the line to the other one for `for_s` every `every_s` or so, never quite on the beat, to the side to
/// which its nose points, so that it seldom has to turn far and each Leap carries it on round the other ship.
#[derive(Debug, Clone, PartialEq)]
pub struct SideLeaps {
    pub for_s: f64,
    pub every_s: f64,
    /// How far from the other ship it keeps.
    pub keeps_m: f64,
    pub ship: Flyer,
    /// The charge that its Leaps draw each second, and the charge that they leave for something else.
    pub leap_mw: f64,
    pub keeps_mj: f64,
    /// When the next Leap may start, and when the one under way ends.
    next_s: f64,
    until_s: f64,
    dice: u64,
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
    pub fn order(&self, look: &CircleLook) -> CircleOrder {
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
        // The nose points where the push has to go: against the drag, as if all of it were the stronger one across the nose.
        // Along the nose it is weaker, and the push may be less by that.
        let drive = add(scale(look.velocity, drag_aside), scale(speeds_up, tau_s));
        let ahead = normalize(drive).unwrap_or(line);
        let push_mps = norm(drive) - (drag_aside - 1.0) * dot(look.velocity, ahead);

        let (within, seconds) = if look.leaping { (LEAPS_ON_WITHIN, GOES_ON_WITH_S) } else { (LEAPS_WITHIN, STARTS_WITH_S) };
        let charged = look.charge_mj - self.keeps_mj >= self.leap_mw * seconds;
        let points_aside = dot(look.nose, line) > 0.0 && dot(look.nose, way) > SETS_OFF_FROM.sin();
        let sets_off = points_aside && norm(crosses) < SETS_OFF_TO * leap_mps;
        let heading = if charged && sets_off { look.nose } else { ahead };
        let leap = charged && push_mps > LEAPS_FROM * leap_mps && dot(heading, look.nose) > within.cos();
        CircleOrder { heading, turns: scale(cross(way, line), turns), leap }
    }
}

impl SideLeaps {
    /// Leaps that start as soon as the nose has come round, at the time 0. Equal seeds give equal beats.
    pub fn new(for_s: f64, every_s: f64, keeps_m: f64, ship: Flyer, leap_mw: f64, keeps_mj: f64, seed: u64) -> Self {
        let dice = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        Self { for_s, every_s, keeps_m, ship, leap_mw, keeps_mj, next_s: 0.0, until_s: f64::NEG_INFINITY, dice }
    }

    /// What the ship that `look` shows does until the next look, `time_s` being when its order counts. A Leap starts once the
    /// nose is within 10 degrees of the heading with the charge for the whole of it.
    pub fn order(&mut self, time_s: f64, look: &CircleLook) -> CircleOrder {
        let distance_m = norm(look.to_target).max(1.0);
        let line = normalize(look.to_target).unwrap_or([1.0, 0.0, 0.0]);
        let across = |way: Vec3| sub(way, scale(line, dot(way, line)));
        let way = normalize(across(look.nose))
            .or_else(|| normalize(across(look.side)))
            .or_else(|| normalize(cross(line, [0.0, 0.0, 1.0])))
            .unwrap_or([0.0, 1.0, 0.0]);
        // How much farther than it keeps it would come to rest from the other ship, both coasting from now.
        let moves = sub(look.velocity, look.target_velocity);
        let over_m = distance_m - dot(moves, line) * self.ship.tau_s - self.keeps_m;
        let charged = |seconds: f64| look.charge_mj - self.keeps_mj >= self.leap_mw * seconds;
        let (heading, leap) = if over_m.abs() > JUMPS_WITHIN_M {
            let heading = if over_m > 0.0 { line } else { scale(line, -1.0) };
            let within = if look.leaping { LEAPS_ON_WITHIN } else { LEAPS_WITHIN };
            (heading, charged(GOES_ON_WITH_S) && dot(heading, look.nose) > within.cos())
        } else {
            let heading = aside(line, way, over_m);
            let comes = time_s >= self.next_s && time_s >= self.until_s;
            if comes && dot(heading, look.nose) > LEAPS_WITHIN.cos() && charged(self.for_s) {
                self.until_s = time_s + self.for_s;
                self.next_s = time_s + self.every_s * (0.75 + 0.5 * rolls(&mut self.dice));
            }
            (heading, self.until_s > time_s + 0.5 * LOOK_S)
        };
        // The heading turns with the line between the ships.
        CircleOrder { heading, turns: scale(cross(across(moves), line), 1.0 / distance_m), leap }
    }
}

/// The way square to `line` towards `side`, turned towards the line by a right angle times the share of [`JUMPS_WITHIN_M`] by
/// which a ship that Leaps that way would come to rest `over_m` too far from the other one, or away from it where too near.
pub(crate) fn aside(line: Vec3, side: Vec3, over_m: f64) -> Vec3 {
    let angle = FRAC_PI_2 - over_m / JUMPS_WITHIN_M;
    add(scale(line, angle.cos()), scale(side, angle.sin()))
}

/// Evenly from 0 to 1 (xorshift64*).
pub(crate) fn rolls(dice: &mut u64) -> f64 {
    *dice ^= *dice >> 12;
    *dice ^= *dice << 25;
    *dice ^= *dice >> 27;
    (dice.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flight::{Held, Moving};

    /// A ship that turns fully round in 4.5 s, and one that is lighter and has Leaps three times as strong.
    const SHIP: Flyer =
        Flyer { leap_mps: 7_000.0, engine_mps: 78.0, tau_s: 4.6, drag_aside: 1.5, turns_rad_s: 1.6, turn_lag_s: 2.3 };
    const STRONG: Flyer = Flyer { leap_mps: 21_000.0, tau_s: 2.4, turn_lag_s: 1.2, ..SHIP };
    const CIRCLE: Circle = Circle { steers_for_m: 8_000.0, ship: SHIP, leap_mw: 2.0, keeps_mj: 0.0 };
    const LOOK: CircleLook = CircleLook {
        to_target: [13_000.0, 0.0, 0.0],
        velocity: [0.0, 3_600.0, 0.0],
        target_velocity: [0.0; 3],
        nose: [1.0, 0.0, 0.0],
        charge_mj: 10.0,
        leaping: false,
        side: [0.0, 1.0, 0.0],
    };
    /// From one look to the next, and from a look until its order counts.
    const LOOK_S: f64 = 0.25;
    const COUNTS_AFTER_S: f64 = 0.2;

    /// Flies for two minutes from `at` by flight keys and Leaps, with four looks a second whose orders count a little later.
    /// Gives the least and the greatest distance and turn of the line in degrees a second after the first 20 s, the share of the
    /// time that the ship Leaps, and after how many seconds it first crosses the line at 1 km/s.
    fn fly(circle: &Circle, at: Vec3, target: impl Fn(f64) -> Vec3) -> ([f64; 2], [f64; 2], f64, f64) {
        flies(circle.ship, at, target, |_, look| circle.order(look))
    }

    /// The same for the ship `ship` by any `order`, which takes the time when the order counts as well.
    fn flies(
        ship: Flyer,
        at: Vec3,
        target: impl Fn(f64) -> Vec3,
        mut order: impl FnMut(f64, &CircleLook) -> CircleOrder,
    ) -> ([f64; 2], [f64; 2], f64, f64) {
        let mut moving = Moving { at, velocity: [0.0; 3], nose: [1.0, 0.0, 0.0], turns: [0.0; 2] };
        let (mut held, mut target_at) = (Held { engines: true, ..Held::default() }, [0.0; 3]);
        let (mut distances, mut turns, mut leapt) = ([f64::INFINITY, 0.0], [f64::INFINITY, 0.0], 0);
        let mut off_s = f64::INFINITY;
        for look in 0..480 {
            let target_velocity = target(LOOK_S * f64::from(look));
            let then = ship.flies(&moving, &held, COUNTS_AFTER_S);
            let to_target = sub(add(target_at, scale(target_velocity, COUNTS_AFTER_S)), then.at);
            let (velocity, nose, leaping) = (then.velocity, then.nose, held.leap);
            let look_s = LOOK_S * f64::from(look) + COUNTS_AFTER_S;
            let order =
                order(look_s, &CircleLook { to_target, velocity, target_velocity, nose, leaping, side: [0.0, 0.0, 1.0], ..LOOK });
            held.keys = ship.keys(&then, order.heading, order.turns, order.leap, LOOK_S);
            held.leap = order.leap;
            moving = ship.flies(&then, &held, LOOK_S - COUNTS_AFTER_S);
            target_at = add(target_at, scale(target_velocity, LOOK_S));
            let (to_target, moves) = (sub(target_at, moving.at), sub(moving.velocity, target_velocity));
            let distance_m = norm(to_target);
            if norm(cross(to_target, moving.velocity)) > 1_000.0 * distance_m {
                off_s = off_s.min(LOOK_S * f64::from(look + 1));
            }
            if look >= 80 {
                let turns_deg_s = (norm(cross(to_target, moves)) / distance_m.powi(2)).to_degrees();
                for (range, now) in [(&mut distances, distance_m), (&mut turns, turns_deg_s)] {
                    *range = [range[0].min(now), range[1].max(now)];
                }
                leapt += usize::from(held.leap);
            }
        }
        (distances, turns, leapt as f64 / 400.0, off_s)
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
    fn a_ship_that_leaps_aside_holds_its_distance_and_goes_round() {
        // From 3 km it flies out to where its Leaps hold it.
        for (keeps_m, least_m, most_m) in [(3_000.0, 5_500.0, 8_000.0), (10_000.0, 10_000.0, 13_500.0), (40_000.0, 40_000.0, 42_000.0)] {
            for target_velocity in [[0.0; 3], [0.0, 60.0, 0.0]] {
                let mut side = SideLeaps::new(0.25, 1.0, keeps_m, SHIP, 2.0, 0.0, 1);
                let at = [-keeps_m, 0.0, 0.0];
                let (distances, turns, leapt, _) = flies(SHIP, at, |_| target_velocity, |time_s, look| side.order(time_s, look));
                let flown = format!("{keeps_m} m, {target_velocity:?}: {distances:.0?} m, {turns:.1?} degrees a second, {leapt:.2}");
                assert!(distances[0] > least_m && distances[1] < most_m, "{flown}");
                assert!(turns[0] > 1.5 && (0.15..0.35).contains(&leapt), "{flown}");
            }
        }
    }

    #[test]
    fn side_leaps_come_about_every_second_never_quite_on_the_beat_and_need_their_charge() {
        // The nose points square to the line, where the Leaps go.
        let aside = CircleLook { to_target: [10_000.0, 0.0, 0.0], velocity: [0.0; 3], nose: [0.0, 1.0, 0.0], ..LOOK };
        let starts = |for_s: f64, charge_mj: f64| {
            let mut side = SideLeaps::new(for_s, 1.0, 10_000.0, SHIP, 2.0, 5.0, 7);
            let leaps: Vec<bool> =
                (0..200).map(|look| side.order(LOOK_S * f64::from(look), &CircleLook { charge_mj, ..aside }).leap).collect();
            let began: Vec<usize> = (0..leaps.len()).filter(|&look| leaps[look] && (look == 0 || !leaps[look - 1])).collect();
            let lasts = leaps.iter().filter(|leap| **leap).count() as f64 / began.len().max(1) as f64;
            (began, lasts)
        };
        let (began, lasts) = starts(0.25, 10.0);
        let gaps: Vec<usize> = began.windows(2).map(|two| two[1] - two[0]).collect();
        assert!(gaps.iter().all(|gap| (3..=6).contains(gap)) && gaps.iter().any(|gap| *gap != gaps[0]), "{gaps:?}");
        assert_eq!((began[0], lasts), (0, 1.0));
        assert_eq!(starts(0.5, 10.0).1, 2.0);
        // It keeps 5 MJ and a Leap of half a second draws 1.
        assert!(starts(0.5, 5.9).0.is_empty() && !starts(0.5, 6.1).0.is_empty());
        // One 9 km too far Leaps straight back, once its nose is there.
        let mut side = SideLeaps::new(0.25, 1.0, 10_000.0, SHIP, 2.0, 0.0, 7);
        let far = CircleLook { to_target: [19_000.0, 0.0, 0.0], velocity: [0.0; 3], nose: [1.0, 0.0, 0.0], ..LOOK };
        let order = side.order(0.0, &far);
        assert!(order.leap && order.heading == [1.0, 0.0, 0.0], "{order:?}");
        assert!(!side.order(0.0, &CircleLook { nose: [0.0, 1.0, 0.0], ..far }).leap);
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

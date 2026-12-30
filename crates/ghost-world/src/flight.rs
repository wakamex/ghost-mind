//! How a ship flies by held flight keys and short Leaps, and which keys bring its nose onto a heading.
//!
//! Speed: a ship's engines and Leap push along its nose, and a strafe pushes it sideways on its engines without turning it. Drag
//! takes its speed along the nose with the time constant `tau_s`, and its speed across the nose faster, `drag_aside` times as
//! fast, so that a strafe square to the nose drives it to a speed `drag_aside` times as low as the same push along it.
//!
//! Turning: the keys turn the nose about axes that are level in the game's world, however the hull is rolled or banked: yaw about
//! the vertical axis, and pitch about the level line across the nose. A key drives the rate about its axis towards its share of the
//! top rate, with the time constant `turn_lag_s`. A key that is let go, or held against the turn, works against it with full
//! strength. A Leap leaves only a tenth of the top rate, but the rate falls to that with `turn_lag_s`, so the nose goes on turning
//! through a short Leap.
//!
//! Keys in proportion to the angle that is left would swing the nose from one side of a heading to the other, because the rate
//! answers so late. [`Flyer::keys`] goes by the rate.

use crate::leap::LeapShipParams;
use crate::safety_filter::{ASSEMBLY_ANGULAR_AGILITY, ASSEMBLY_BASE_TORQUE, max_angular_speed};
use crate::shapes::{Vec3, add, cross, dot, normalize, scale, sub};

/// The game world's vertical axis.
pub const UP: Vec3 = [0.0, 1.0, 0.0];
/// Extra arrival hit radius (m) added to the ship's hull radius for ballistic projectiles.
pub const PROJECTILE_HIT_MARGIN_M: f64 = 25.0;
/// How many times as strong the drag of a ship is across its nose as along it, in the coasts after 8 short Leaps (2026-12-26).
pub const DRAG_ASIDE: f64 = 1.5;
/// The share of the top turn rate that is left during a Leap.
pub const LEAP_TURNS: f64 = 0.1;
/// The parts of a second in which [`Flyer::flies`] works.
const PART_S: f64 = 0.02;
/// The keys bring the nose onto a heading over so many orders. In one, a Leap that starts next would carry it past.
const NEARS_IN: f64 = 3.0;

/// Lateral displacement (m) off a shooter's predicted aim point over projectile `flight_s` when the
/// ship changes velocity by `dv_mps` under exponential inertia time constant `tau_s`:
/// `dx(t) = dv * (t - tau * (1 - exp(-t / tau)))`.
pub fn dodge_displacement_m(dv_mps: f64, tau_s: f64, flight_s: f64) -> f64 {
    if !dv_mps.is_finite() || !flight_s.is_finite() || dv_mps <= 0.0 || flight_s <= 0.0 {
        return 0.0;
    }
    if tau_s.is_finite() && tau_s > 1e-6 {
        dv_mps * (flight_s - tau_s * (1.0 - (-flight_s / tau_s).exp()))
    } else {
        dv_mps * flight_s
    }
}

/// Minimum time (s) for velocity change `dv_mps` under inertia `tau_s` to clear `hit_radius_m`.
pub fn dodge_clear_time_s(dv_mps: f64, tau_s: f64, hit_radius_m: f64) -> Option<f64> {
    if !dv_mps.is_finite() || !hit_radius_m.is_finite() || dv_mps <= 1e-3 || hit_radius_m <= 0.0 {
        return None;
    }
    let tau = if tau_s.is_finite() && tau_s > 0.0 { tau_s } else { 0.0 };
    let mut hi = (hit_radius_m / dv_mps + tau).max(1.0);
    while dodge_displacement_m(dv_mps, tau, hi) < hit_radius_m {
        hi *= 2.0;
        if hi > 1_000.0 {
            return None;
        }
    }
    let mut lo = 0.0;
    for _ in 0..50 {
        let mid = 0.5 * (lo + hi);
        if dodge_displacement_m(dv_mps, tau, mid) < hit_radius_m {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Some(hi)
}

/// Minimum range (m) at which a +/-45 deg lateral weave (`dv = sqrt(2) * max_speed_mps`) clears
/// `ship_radius_m + PROJECTILE_HIT_MARGIN_M` before a projectile at `slug_speed_mps` arrives.
pub fn weave_dodge_cutoff_m(
    max_speed_mps: f64,
    tau_s: f64,
    ship_radius_m: f64,
    slug_speed_mps: f64,
) -> Option<f64> {
    if !slug_speed_mps.is_finite() || slug_speed_mps <= 1.0 || !ship_radius_m.is_finite() || ship_radius_m < 0.0 {
        return None;
    }
    let hit_radius_m = ship_radius_m + PROJECTILE_HIT_MARGIN_M;
    let t_s = dodge_clear_time_s(std::f64::consts::SQRT_2 * max_speed_mps, tau_s, hit_radius_m)?;
    Some(t_s * slug_speed_mps)
}

/// Minimum time (s) for a stationary ship accelerating at `max_speed_mps` (`dv = max_speed_mps`)
/// under inertia `tau_s` to clear `ship_radius_m + PROJECTILE_HIT_MARGIN_M` off its resting aim point.
pub fn rest_dodge_clear_s(max_speed_mps: f64, tau_s: f64, ship_radius_m: f64) -> Option<f64> {
    if !ship_radius_m.is_finite() || ship_radius_m < 0.0 {
        return None;
    }
    dodge_clear_time_s(max_speed_mps, tau_s, ship_radius_m + PROJECTILE_HIT_MARGIN_M)
}

/// Hull agility and current motion state used to determine whether ballistic projectiles can be
/// dodged at a given range.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DodgeProfile {
    /// Sublight top speed (m/s) when engines are free to move (not Leap speed).
    pub max_speed_mps: f64,
    /// Exponential inertia time constant `tau` (s).
    pub tau_s: f64,
    /// Hull bounding radius (m).
    pub radius_m: f64,
    /// Current ship speed (m/s).
    pub speed_mps: f64,
    /// True when the ship is currently held still (such as behind a raised Displacement Shield).
    pub held_still: bool,
}

impl DodgeProfile {
    /// Minimum range (m) at which +/-45 deg weaving dodges a projectile flying at `slug_speed_mps`.
    pub fn cutoff_m(&self, slug_speed_mps: f64) -> Option<f64> {
        weave_dodge_cutoff_m(self.max_speed_mps, self.tau_s, self.radius_m, slug_speed_mps)
    }

    /// Time (s) to clear the hit radius when accelerating from rest perpendicular to a shot line.
    pub fn rest_clear_s(&self) -> Option<f64> {
        rest_dodge_clear_s(self.max_speed_mps, self.tau_s, self.radius_m)
    }

    /// Whether the ship is already moving fast enough to weave without accelerating from rest.
    pub fn is_moving(&self) -> bool {
        !self.held_still && self.max_speed_mps > 1.0 && self.speed_mps >= 0.5 * self.max_speed_mps
    }

    /// Maximum effective arrival time (s) during which ballistic slugs at `slug_speed_mps` fired from
    /// `distance_m` can hit this ship, or `None` when slugs cannot be dodged (inside cutoff, unknown
    /// agility, or held still with no pending release).
    ///
    /// Beyond the +/-45 deg cutoff:
    /// - A moving ship already weaving (`is_moving() && busy_s <= 0`) returns `Some(0.0)`.
    /// - A ship starting from rest (or held busy for `busy_s > 0`, such as dropping a shield) can be
    ///   hit until `move_at_s + rest_clear_s()`, after which it has cleared the aim point and weaves.
    pub fn projectile_exposure_cap_s(
        &self,
        distance_m: f64,
        slug_speed_mps: f64,
        busy_s: f64,
        react_s: f64,
    ) -> Option<f64> {
        if self.max_speed_mps <= 1.0 || self.tau_s <= 0.0 {
            return None;
        }
        if self.held_still && busy_s <= 0.0 {
            return None;
        }
        let cutoff_m = self.cutoff_m(slug_speed_mps)?;
        if distance_m < cutoff_m {
            return None;
        }
        if self.is_moving() && busy_s <= 0.0 {
            return Some(0.0);
        }
        let move_at_s = if busy_s > 0.0 { busy_s } else { react_s.max(0.0) };
        Some(move_at_s + self.rest_clear_s()?)
    }
}

/// What a ship can do.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Flyer {
    /// The speeds that its Leaps and its engines at full reach in the end.
    pub leap_mps: f64,
    pub engine_mps: f64,
    /// The time in which it loses 63% of its speed along the nose when nothing drives it.
    pub tau_s: f64,
    /// How many times faster it loses speed across the nose.
    pub drag_aside: f64,
    /// The rate at which a key at full turns it in the end, in radians a second, and the time in which it comes within 37% of a
    /// rate that its keys ask for.
    pub turns_rad_s: f64,
    pub turn_lag_s: f64,
}

/// The flight keys, as `set_flight_input` takes them: pitch -1 lifts the nose, and yaw -1 swings it to the right.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Keys {
    pub pitch: f64,
    pub yaw: f64,
}

/// What holds until the next order.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Held {
    pub keys: Keys,
    pub leap: bool,
    /// Whether the throttle is at full.
    pub engines: bool,
    /// Where a strafe pushes the ship, as a share of the push of its engines at full.
    pub strafe: Vec3,
}

/// How a ship moves at one moment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Moving {
    pub at: Vec3,
    pub velocity: Vec3,
    pub nose: Vec3,
    /// Where the top of the ship points, as `up` in `get_flight_input`. A ship may lie on its side or upside down, and does
    /// so after merges: the keys turn it about its own axes, whichever way those point.
    pub up: Vec3,
    /// How fast the nose rises toward the ship's top, and swings to the ship's right, in radians a second. Keep it from what
    /// [`Flyer::flies`] gave last: two looks tell it badly, as each shows the ship at the last tick.
    pub turns: [f64; 2],
}

/// The ship's top and its right, each square to `nose` and to the other. Right is forward x up.
fn axes(nose: Vec3, up: Vec3) -> (Vec3, Vec3) {
    let square = |up: Vec3| normalize(cross(nose, up));
    let right = square(up).or_else(|| square(UP)).or_else(|| square([1.0, 0.0, 0.0])).unwrap_or([0.0, 0.0, 1.0]);
    (cross(right, nose), right)
}

impl Flyer {
    /// A ship without an Attitude Controller. Its top turn rate falls with `root_radius_m`, how far the collision shape of its
    /// root Section, the one nearest the ship's origin, reaches from that Section's origin: 8.03 m for Root 04. Its other
    /// Sections do not count. One on Root 04 turned 9% faster than this (17 turns by yaw, 2026-12-26), so set `turns_rad_s`
    /// where it was measured. Pitch is taken to be alike and has not been flown.
    pub fn new(ship: &LeapShipParams, root_radius_m: f64) -> Self {
        let tau_s = ship.tau_s();
        Self {
            leap_mps: ship.leap_speed_mps,
            engine_mps: ship.cruise_speed_mps,
            tau_s,
            drag_aside: DRAG_ASIDE,
            turns_rad_s: max_angular_speed(ASSEMBLY_BASE_TORQUE, root_radius_m),
            turn_lag_s: ASSEMBLY_ANGULAR_AGILITY * tau_s,
        }
    }

    /// How the ship moves after `seconds` in which it holds what `held` says.
    pub fn flies(&self, moving: &Moving, held: &Held, seconds: f64) -> Moving {
        self.flies_at(moving, held, if held.engines { 1.0 } else { 0.0 }, seconds)
    }

    /// How the ship moves after `seconds` with continuous engine `throttle` in `0.0..=1.0`
    /// (ignored while `held.leap` is true, when Leap drives at `leap_mps`).
    pub fn flies_at(&self, moving: &Moving, held: &Held, throttle: f64, seconds: f64) -> Moving {
        let parts = (seconds / PART_S).ceil().max(1.0);
        let part_s = seconds / parts;
        let (keeps, keeps_aside) = ((-part_s / self.tau_s).exp(), (-part_s * self.drag_aside / self.tau_s).exp());
        let keeps_turning = (-part_s / self.turn_lag_s).exp();
        let (coasts, coasts_aside) = (self.tau_s * (1.0 - keeps), self.tau_s / self.drag_aside * (1.0 - keeps_aside));
        let push = if held.leap {
            self.leap_mps
        } else {
            self.engine_mps * throttle.clamp(0.0, 1.0)
        };
        let strafe = scale(held.strafe, self.engine_mps);
        let mut now = *moving;
        for _ in 0..parts as u32 {
            let [rises, swings] = [(now.turns[0], held.keys.pitch), (now.turns[1], held.keys.yaw)]
                .map(|(rate, key)| self.rate_after(rate, -key, held.leap, keeps_turning));
            let (above, right) = axes(now.nose, now.up);
            let sweep = add(scale(above, rises), scale(right, swings));
            let tips = sub(above, scale(now.nose, rises * part_s));
            now.nose = normalize(add(now.nose, scale(sweep, part_s))).unwrap_or(now.nose);
            now.up = axes(now.nose, tips).0;
            now.turns = [rises, swings];

            // The speed that the drive takes the ship to along the nose and across it, and what it has besides.
            let goes_ahead = scale(now.nose, push + dot(strafe, now.nose));
            let goes_aside = scale(sub(strafe, scale(now.nose, dot(strafe, now.nose))), 1.0 / self.drag_aside);
            let ahead = scale(now.nose, dot(now.velocity, now.nose));
            let (extra, aside) = (sub(ahead, goes_ahead), sub(sub(now.velocity, ahead), goes_aside));
            let goes = add(goes_ahead, goes_aside);
            let moved = add(scale(goes, part_s), add(scale(extra, coasts), scale(aside, coasts_aside)));
            now.at = add(now.at, moved);
            now.velocity = add(goes, add(scale(extra, keeps), scale(aside, keeps_aside)));
        }
        now
    }

    /// The turn rate about one axis with its key at `key`, after a time in which a steady push leaves the share `keeps` of what
    /// it works against: `exp(-seconds / turn_lag_s)`.
    pub fn rate_after(&self, rate: f64, key: f64, leaping: bool, keeps: f64) -> f64 {
        let top = self.turns_rad_s * if leaping { LEAP_TURNS } else { 1.0 };
        let nears = |goal: f64| goal + (rate - goal) * keeps;
        if rate == 0.0 || key * rate > 0.0 {
            return nears(key * top);
        }
        // A key that is let go or held against the turn first stops it with full strength, in `turn_lag_s * ln(1 + rate / top)`,
        // and then has the rest of the time.
        let lacks = keeps * (1.0 + rate.abs() / top);
        if lacks < 1.0 { key * top * (1.0 - lacks) } else { nears(-rate.signum() * top) }
    }

    /// The keys that bring the nose onto `heading` and keep it there, if they hold for `holds_s`. `moving` is how the ship
    /// will move when they begin to count, and `turns` the axis about which the heading turns meanwhile, as long as it turns in
    /// radians a second.
    pub fn keys(&self, moving: &Moving, heading: Vec3, turns: Vec3, leaping: bool, holds_s: f64) -> Keys {
        // How far the heading is off toward the ship's top and to its right. One straight behind is on the side to
        // which the nose swings already.
        let (above, right) = axes(moving.nose, moving.up);
        let sides = [dot(heading, above), dot(heading, right)];
        let aside = sides[0].hypot(sides[1]);
        let off_by = aside.atan2(dot(heading, moving.nose));
        let off = if aside > 1e-6 {
            sides.map(|side| side / aside * off_by)
        } else {
            [0.0, if moving.turns[1] > 0.0 { off_by } else { -off_by }]
        };
        let moves = cross(turns, heading);
        let goes = [dot(moves, above), dot(moves, right)];
        let keeps = (-holds_s / self.turn_lag_s).exp();
        let key = |axis: usize| {
            // As fast as the ship can still stop on the heading.
            let off = off[axis];
            let nears = (2.0 * self.turns_rad_s / self.turn_lag_s * off.abs()).sqrt().min(off.abs() / (NEARS_IN * holds_s));
            let wants = goes[axis] + nears.copysign(off);
            let after = |key: f64| self.rate_after(moving.turns[axis], -key, leaping, keeps);
            let misses = |key: f64| (after(key) - wants).abs();
            // In steps of a twentieth, so that not every look needs an order. The rate runs evenly from the first step of a side
            // to its last, so each side has one that can be the best. Of two as good the smaller.
            let nearest = |side: f64| {
                let (first, last) = (after(0.05 * side), after(side));
                0.05 * side * (1.0 + (19.0 * (wants - first) / (last - first)).clamp(0.0, 19.0).round())
            };
            let steps = [0.0, nearest(1.0), nearest(-1.0)].into_iter();
            steps.min_by(|a, b| misses(*a).total_cmp(&misses(*b))).unwrap_or(0.0)
        };
        Keys { pitch: key(0), yaw: key(1) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safety_filter::WorldState;
    use crate::shapes::norm;
    use std::f64::consts::PI;

    const SHIP: Flyer =
        Flyer { leap_mps: 7_000.0, engine_mps: 78.0, tau_s: 4.6, drag_aside: 1.5, turns_rad_s: 1.6, turn_lag_s: 2.3 };
    const REST: Moving = Moving { at: [0.0; 3], velocity: [0.0; 3], nose: [1.0, 0.0, 0.0], up: UP, turns: [0.0; 2] };

    fn off_deg(a: Vec3, b: Vec3) -> f64 {
        norm(cross(a, b)).atan2(dot(a, b)).to_degrees()
    }

    #[test]
    fn a_ship_speeds_up_along_its_nose_and_loses_speed_across_it_faster() {
        let leaps = Held { leap: true, engines: true, ..Held::default() };
        let after = SHIP.flies(&REST, &leaps, 1.0);
        assert!((after.velocity[0] - 7_000.0 * (1.0 - (-1.0_f64 / 4.6).exp())).abs() < 1e-6 && after.at[0] > 700.0, "{after:?}");
        let coasts = Moving { velocity: [1_000.0, 1_000.0, 0.0], ..REST };
        let after = SHIP.flies(&coasts, &Held::default(), 4.6);
        assert!((after.velocity[0] - 1_000.0 * (-1.0_f64).exp()).abs() < 1e-6, "{after:?}");
        assert!((after.velocity[1] - 1_000.0 * (-1.5_f64).exp()).abs() < 1e-6, "{after:?}");
    }

    #[test]
    fn a_key_against_the_turn_stops_it_first_and_the_keys_are_the_best_of_all_steps() {
        let top = |leaping: bool| SHIP.turns_rad_s * if leaping { LEAP_TURNS } else { 1.0 };
        let nears = |rate: f64, goal: f64, seconds: f64| goal + (rate - goal) * (-seconds / SHIP.turn_lag_s).exp();
        for step in 0..4_000 {
            // Rates, headings and times spread over all that can happen.
            let share = |by: f64| (f64::from(step) * by).fract();
            let (rate, key, leaping) = (3.0 * share(0.618) - 1.5, 2.0 * share(0.414) - 1.0, step % 3 == 0);
            let (seconds, goal) = (0.02 + share(0.732), key * top(leaping));
            let after = |key: f64| SHIP.rate_after(rate, key, leaping, (-seconds / SHIP.turn_lag_s).exp());
            let stops_s = SHIP.turn_lag_s * (rate.abs() / top(leaping)).ln_1p();
            let wants = match key * rate > 0.0 {
                true => nears(rate, goal, seconds),
                false if stops_s < seconds => nears(0.0, goal, seconds - stops_s),
                false => nears(rate, -rate.signum() * top(leaping), seconds),
            };
            assert!((after(key) - wants).abs() < 1e-12, "{rate} {key} {leaping} {seconds}");

            let round = 2.0 * PI * share(0.236);
            let (heading, moving) = ([round.cos(), 0.0, round.sin()], Moving { turns: [0.0, rate], ..REST });
            let yaw = SHIP.keys(&moving, heading, [0.0; 3], leaping, seconds).yaw;
            // One straight behind is on the side to which the nose swings.
            let off = if round == PI && rate > 0.0 { PI } else { (round + PI).rem_euclid(2.0 * PI) - PI };
            let nears = (2.0 * SHIP.turns_rad_s / SHIP.turn_lag_s * off.abs()).sqrt().min(off.abs() / (NEARS_IN * seconds));
            let misses = |key: f64| (after(-key) - nears.copysign(off)).abs();
            let best = (-20..=20).map(|step| misses(0.05 * f64::from(step))).fold(f64::INFINITY, f64::min);
            assert!((yaw * 20.0 - (yaw * 20.0).round()).abs() < 1e-9 && misses(yaw) < best + 1e-9, "{rate} {round} {yaw}");
        }
    }

    #[test]
    fn a_strafe_drives_the_ship_sideways_without_turning_it_and_slower_than_along_its_nose() {
        let strafes = |engines: bool| Held { engines, strafe: [0.0, 0.0, 0.4], ..Held::default() };
        let after = SHIP.flies(&REST, &strafes(false), 60.0);
        assert!((after.velocity[2] - 0.4 * 78.0 / 1.5).abs() < 0.01 && after.velocity[0].abs() < 1e-9, "{after:?}");
        assert_eq!(after.nose, REST.nose);
        let after = SHIP.flies(&REST, &strafes(true), 60.0);
        assert!((after.velocity[0] - 78.0).abs() < 0.01 && (after.velocity[2] - 20.8).abs() < 0.01, "{after:?}");
        // Along the nose, a strafe adds to the engines.
        let ahead = SHIP.flies(&REST, &Held { strafe: [0.4, 0.0, 0.0], ..Held::default() }, 60.0);
        assert!((ahead.velocity[0] - 0.4 * 78.0).abs() < 0.01, "{ahead:?}");
    }

    #[test]
    fn a_ship_on_a_larger_root_section_turns_slower_but_answers_as_soon() {
        let params = LeapShipParams { mass_kg: 2_000_000.0, agility: 2.1, ..WorldState::default().ship_params };
        let (small, large) = (Flyer::new(&params, 8.03), Flyer::new(&params, 26.65));
        assert!((small.turns_rad_s.to_degrees() - 83.5).abs() < 0.1 && (large.turns_rad_s.to_degrees() - 25.2).abs() < 0.1);
        assert!((small.turn_lag_s - 2.1).abs() < 1e-9 && small.turn_lag_s == large.turn_lag_s, "{small:?} {large:?}");
    }

    #[test]
    fn a_nose_turns_about_the_ships_axes_and_goes_on_turning_through_a_short_leap() {
        let holds = |pitch: f64, yaw: f64, leap: bool| Held { keys: Keys { pitch, yaw }, leap, engines: true, ..Held::default() };
        let turning = SHIP.flies(&REST, &holds(0.0, -1.0, false), 2.3);
        assert!((turning.turns[1] - 1.6 * (1.0 - (-1.0_f64).exp())).abs() < 1e-9, "{turning:?}");
        // Right is forward x up.
        assert!(dot(SHIP.flies(&REST, &holds(0.0, -1.0, false), 0.5).nose, cross(REST.nose, UP)) > 0.05);
        let leapt = SHIP.flies(&turning, &holds(0.0, -1.0, true), 0.5);
        assert!(leapt.turns[1] > 0.8 * turning.turns[1], "{leapt:?}");
        assert_eq!(SHIP.flies(&turning, &Held::default(), 2.0).turns, [0.0; 2]);
        // Pitch lifts a nose toward the top of the ship, and a yaw key swings it to the right of the ship: upside down, that is
        // down and to the other side.
        let lifted = SHIP.flies(&REST, &holds(-1.0, 0.0, false), 1.0);
        assert!(lifted.nose[1] > 0.1 && lifted.nose[2] == 0.0, "{lifted:?}");
        assert!(dot(lifted.nose, lifted.up).abs() < 1e-9 && (norm(lifted.up) - 1.0).abs() < 1e-9, "{lifted:?}");
        let over = Moving { up: scale(UP, -1.0), ..REST };
        assert!(SHIP.flies(&over, &holds(-1.0, 0.0, false), 1.0).nose[1] < -0.1);
        assert!(dot(SHIP.flies(&over, &holds(0.0, -1.0, false), 0.5).nose, cross(REST.nose, UP)) < -0.05);
    }

    #[test]
    fn the_keys_bring_the_nose_onto_a_heading_and_keep_it_there_also_when_the_heading_turns() {
        // Four orders a second, each of which counts 0.2 s after the look.
        for (rate, leaps_half, most_deg) in [(0.0, false, 0.5), (0.4, false, 3.0), (0.4, true, 4.0), (0.6, false, 5.0)] {
            for axis in [UP, [0.0, 0.8, 0.6], [0.6, -0.8, 0.0]] {
                let heading_turns = scale(axis, rate);
                let turned =
                    |heading: Vec3, s: f64| normalize(add(heading, scale(cross(heading_turns, heading), s))).unwrap();
                // One that swings by the vertical turns faster than any key.
                let mut heading = normalize(cross(axis, [0.6, 0.2, 0.8])).unwrap();
                let (mut ship, mut held, mut worst) = (REST, Held::default(), 0.0_f64);
                for look in 0..80 {
                    let leap = leaps_half && look % 4 < 2;
                    let then = SHIP.flies(&ship, &held, 0.2);
                    let keys = SHIP.keys(&then, turned(heading, 0.2), heading_turns, leap, 0.25);
                    held = Held { keys, leap, engines: true, ..Held::default() };
                    ship = SHIP.flies(&then, &held, 0.05);
                    for _ in 0..25 {
                        heading = turned(heading, 0.01);
                    }
                    if look >= 40 {
                        worst = worst.max(off_deg(ship.nose, heading));
                    }
                }
                assert!(worst < most_deg, "{rate} rad/s about {axis:?}, leaps {leaps_half}: {worst:.1} degrees off");
            }
        }
        // A heading straight behind is reached too.
        assert!(turned_off_deg(REST, [-1.0, 0.0, 0.0]) < 2.0);
    }

    /// How far off `heading` the nose of `ship` is after 8 s of keys toward it.
    fn turned_off_deg(mut ship: Moving, heading: Vec3) -> f64 {
        let mut held = Held::default();
        for _ in 0..32 {
            held.keys = SHIP.keys(&ship, heading, [0.0; 3], false, 0.25);
            ship = SHIP.flies(&ship, &held, 0.25);
        }
        off_deg(ship.nose, heading)
    }

    #[test]
    fn a_ship_that_lies_on_its_side_or_upside_down_turns_onto_a_heading_as_an_upright_one_does() {
        for up in [UP, [0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [0.0, 0.6, -0.8]] {
            for heading in [[0.6, 0.8, 0.0], [0.0, 0.6, 0.8], [0.0, -1.0, 0.0], [-0.8, 0.0, 0.6], [-0.6, -0.8, 0.0]] {
                let off = turned_off_deg(Moving { up, ..REST }, heading);
                assert!(off < 2.0, "up {up:?}, toward {heading:?}: {off:.1} degrees off");
            }
        }
    }

    #[test]
    fn projectile_dodge_cutoffs_match_hull_inertia_physics() {
        for (name, max_speed, tau_s, radius_m, expected_km) in [
            ("1-sec scout", 120.0, 1.5, 16.0, 7.5),
            ("2-sec fast runner", 110.0, 3.4, 28.0, 13.2),
            ("2-sec starter runner", 100.0, 4.0, 28.0, 14.9),
            ("3-sec gunship", 120.0, 5.5, 35.0, 16.8),
            ("heavy industrial", 75.0, 9.0, 45.0, 29.5),
        ] {
            let cutoff_km = weave_dodge_cutoff_m(max_speed, tau_s, radius_m, 8_000.0).unwrap() / 1_000.0;
            assert!((cutoff_km - expected_km).abs() < 0.2, "{name}: got {cutoff_km:.2} km, want {expected_km:.1} km");
        }

        let runner = DodgeProfile { max_speed_mps: 100.0, tau_s: 4.0, radius_m: 28.0, speed_mps: 95.0, held_still: false };
        assert_eq!(runner.projectile_exposure_cap_s(10_000.0, 8_000.0, 0.0, 1.0), None);
        assert_eq!(runner.projectile_exposure_cap_s(20_000.0, 8_000.0, 0.0, 1.0), Some(0.0));

        let parked = DodgeProfile { speed_mps: 0.0, ..runner };
        let cap = parked.projectile_exposure_cap_s(20_000.0, 8_000.0, 0.0, 1.0).unwrap();
        assert!((cap - 3.26).abs() < 0.1, "parked cap {cap:.2} s");

        let shielded = DodgeProfile { speed_mps: 0.0, held_still: true, ..runner };
        assert_eq!(shielded.projectile_exposure_cap_s(36_000.0, 8_000.0, 0.0, 1.0), None);
        let dropping = shielded.projectile_exposure_cap_s(36_000.0, 8_000.0, 11.1, 1.0).unwrap();
        assert!((dropping - 13.36).abs() < 0.1, "dropping cap {dropping:.2} s");
    }
}

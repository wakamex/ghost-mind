//! Where a slug has to go to meet a ship that is speeding up or slowing down.
//!
//! A ship's velocity runs towards what its drive would give it in the end. One that begins or ends a Leap is far from where its
//! present velocity would take it by the time a slug arrives. Its drive shows in how the velocity changed since the last look.

use crate::shapes::{Vec3, add, dot, norm, normalize, scale, sub};

/// A ship slower than this does not tell the time by how far it has come.
const SLOW_MPS: f64 = 500.0;

/// How a ship moves.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Course {
    pub velocity: Vec3,
    /// The velocity that its drive gives it in the end, 0 if nothing drives it.
    pub drive: Vec3,
    /// The time in which it comes 63% nearer to that, as [`crate::LeapShipParams::tau_s`] has it.
    pub tau_s: f64,
}

impl Course {
    /// The course of a ship that moved by `before` when seen `seconds` ago, and moves by `velocity` now.
    pub fn seen(before: Vec3, velocity: Vec3, seconds: f64, tau_s: f64) -> Self {
        let keeps = (-seconds.max(1e-3) / tau_s).exp();
        let drive = scale(sub(velocity, scale(before, keeps)), 1.0 / (1.0 - keeps));
        Self { velocity, drive, tau_s }
    }

    /// The course that comes nearest to the last looks at a ship, each with its time in seconds and where the ship was, the
    /// newest last, as if its drive had stayed the same since the first. It takes three looks or more. Four of them 0.25 s apart
    /// notice soon that the drive changed, and stand a time that is off by some ms. For the times see [`flown_s`].
    pub fn through(looks: &[(f64, Vec3)], tau_s: f64) -> Option<Self> {
        let ((now, at), before) = looks.split_last()?;
        // A place is the newest one, plus the velocity there times `a`, plus the drive times `b`.
        let parts = before.iter().map(|(then, was)| {
            let a = tau_s * (1.0 - ((now - then) / tau_s).exp());
            (a, then - now - a, sub(*was, *at))
        });
        let (mut aa, mut ab, mut bb, mut ay, mut by) = (0.0, 0.0, 0.0, [0.0; 3], [0.0; 3]);
        for (a, b, way) in parts {
            (aa, ab, bb) = (aa + a * a, ab + a * b, bb + b * b);
            (ay, by) = (add(ay, scale(way, a)), add(by, scale(way, b)));
        }
        let det = aa * bb - ab * ab;
        (det > 1e-9 * aa * bb).then(|| Self {
            velocity: scale(sub(scale(ay, bb), scale(by, ab)), 1.0 / det),
            drive: scale(sub(scale(by, aa), scale(ay, ab)), 1.0 / det),
            tau_s,
        })
    }

    /// The way of a slug that meets the ship, which is `to` away, if the drive goes on, and how many seconds it flies. The slug
    /// leaves the gun at `slug_mps`, on top of which comes `gun_velocity`. `None` if the ship runs away faster.
    pub fn meets(&self, to: Vec3, gun_velocity: Vec3, slug_mps: f64) -> Option<(Vec3, f64)> {
        let extra = sub(self.velocity, self.drive);
        let mut flight_s = norm(to) / slug_mps;
        // Newton's method on how far the ship is after the flight, less how far the slug gets.
        for _ in 0..20 {
            let keeps = (-flight_s / self.tau_s).exp();
            let drifts = add(scale(sub(self.drive, gun_velocity), flight_s), scale(extra, self.tau_s * (1.0 - keeps)));
            let way = add(to, drifts);
            let short_m = norm(way) - slug_mps * flight_s;
            if short_m.abs() < 0.1 {
                return Some((normalize(way)?, flight_s));
            }
            let velocity = sub(add(self.drive, scale(extra, keeps)), gun_velocity);
            let gains_mps = slug_mps - dot(velocity, normalize(way)?);
            if gains_mps <= 0.0 {
                return None;
            }
            flight_s = (flight_s + short_m / gains_mps).max(0.0);
        }
        None
    }
}

/// The seconds between two looks, by how far the ship that looks has come from one to the other, each with its place and its
/// velocity then. The game answers with the places of its last tick, so by the clock they are off by up to a tick. `None` for a
/// ship that is too slow to tell.
pub fn flown_s((from, before): (Vec3, Vec3), (to, now): (Vec3, Vec3)) -> Option<f64> {
    let mean = scale(add(before, now), 0.5);
    let squared = dot(mean, mean);
    (squared > SLOW_MPS * SLOW_MPS).then(|| dot(sub(to, from), mean) / squared)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_slug_meets_a_ship_that_has_just_begun_or_ended_a_leap() {
        const TAU_S: f64 = 2.0;
        let gun_velocity = [300.0, 900.0, -500.0];
        for (at, before, drive) in [
            ([24_000.0, 0.0, 0.0], [0.0; 3], [0.0, 7_100.0, 0.0]),
            ([-6_000.0, 3_000.0, 1_000.0], [1_000.0, 4_000.0, -2_000.0], [0.0; 3]),
        ] {
            // Its velocity and place after so many seconds.
            let velocity = |s: f64| add(drive, scale(sub(before, drive), (-s / TAU_S).exp()));
            let place = |s: f64| add(at, add(scale(drive, s), scale(sub(before, velocity(s)), TAU_S)));
            let course = Course::seen(before, velocity(0.25), 0.25, TAU_S);
            assert!(norm(sub(course.drive, drive)) < 1e-6);
            let misses_m = |slug: Vec3, flight_s: f64| {
                let slug_velocity = add(scale(slug, 8_000.0), gun_velocity);
                norm(sub(place(0.25 + flight_s), scale(slug_velocity, flight_s)))
            };
            let to = place(0.25);
            let (slug, flight_s) = course.meets(to, gun_velocity, 8_000.0).unwrap();
            assert!(misses_m(slug, flight_s) < 0.2, "{:.1} m", misses_m(slug, flight_s));
            // By its present velocity alone the slug would pass far from it.
            let steady = Course { drive: course.velocity, ..course };
            let (slug, flight_s) = steady.meets(to, gun_velocity, 8_000.0).unwrap();
            assert!(misses_m(slug, flight_s) > 400.0, "{:.1} m", misses_m(slug, flight_s));
        }
    }

    /// Where a ship is and how it moves so many seconds after `drive` took over from a drive that gave it `before`.
    fn flown(at: Vec3, before: Vec3, drive: Vec3, tau_s: f64, s: f64) -> (Vec3, Vec3) {
        let velocity = add(drive, scale(sub(before, drive), (-s / tau_s).exp()));
        (add(at, add(scale(drive, s), scale(sub(before, velocity), tau_s))), velocity)
    }

    #[test]
    fn the_last_looks_at_a_ship_tell_its_course() {
        // It has turned at the full speed of its Leaps.
        let (before, drive) = ([-3_600.0, 4_300.0, 0.0], [-3_600.0, -4_300.0, 1_000.0]);
        let sees = |s: f64| flown([24_000.0, 0.0, 0.0], before, drive, 2.8, s);
        let misses_m = |course: Course| {
            let (slug, flight_s) = course.meets(sees(1.0).0, [0.0; 3], 8_000.0).unwrap();
            norm(sub(sees(1.0 + flight_s).0, scale(slug, 8_000.0 * flight_s)))
        };
        let looks = [0.25, 0.5, 0.75, 1.0].map(|s| (s, sees(s).0));
        for looks in [&looks[..], &looks[1..]] {
            let course = Course::through(looks, 2.8).unwrap();
            assert!(norm(sub(course.velocity, sees(1.0).1)) < 0.1 && norm(sub(course.drive, drive)) < 0.1, "{course:?}");
        }
        // Times off by 1 ms, and a ship that is taken for a little heavier than it is.
        let late = [0.001, -0.001, 0.001, -0.001];
        let seen = [0, 1, 2, 3].map(|i| (looks[i].0 + late[i], looks[i].1));
        let missed_m = misses_m(Course::through(&seen, 3.0).unwrap());
        assert!(missed_m < 150.0, "{missed_m:.0} m");
        // Its mean speed over the time, taken to stay, is far off.
        let velocity = scale(sub(looks[3].1, looks[0].1), 1.0 / 0.75);
        assert!(misses_m(Course { velocity, drive: velocity, tau_s: 2.8 }) > 1_000.0);
        assert_eq!(Course::through(&looks[2..], 2.8), None);
    }

    #[test]
    fn a_ship_tells_the_time_by_its_own_way() {
        let fast = [5_000.0, 1_000.0, 0.0];
        for drive in [[0.0; 3], [6_000.0, 3_800.0, 0.0]] {
            let told_s = flown_s(([0.0; 3], fast), flown([0.0; 3], fast, drive, 2.0, 0.25)).unwrap();
            assert!((told_s - 0.25).abs() < 0.001, "{told_s} s");
        }
        assert_eq!(flown_s(([0.0; 3], [80.0, 0.0, 0.0]), ([20.0, 0.0, 0.0], [80.0, 0.0, 0.0])), None);
    }

    #[test]
    fn nothing_meets_a_ship_that_runs_away_faster() {
        let flight_s = |mps: f64| {
            let velocity = [mps, 0.0, 0.0];
            let way = Course { velocity, drive: velocity, tau_s: 2.0 }.meets([1_000.0, 0.0, 0.0], [0.0; 3], 8_000.0);
            way.map(|(_, flight_s)| flight_s.round())
        };
        assert_eq!([-2_000.0, 7_000.0, 9_000.0].map(flight_s), [Some(0.0), Some(1.0), None]);
    }
}

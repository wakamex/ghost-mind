//! Where another ship will be, by the last looks at it.
//!
//! Each look tells where the ship was at the game's tick that it showed. The course through the looks of the last
//! [`WINDOW_S`] turns as fast as the straight line that comes nearest to the older half of them turns into the line through
//! the newer half, and it is the circle with that turn that comes nearest to all of them, or the line through them where
//! they tell no turn. Over five days of our looks at ferals, 519 times with enough looks for every way below to tell, it put
//! a feral 4 s on within 25 m in 9 of 10 cases and within 164 m in 99 of 100, where the velocity between two looks at least
//! 0.9 s apart put it within 35 and 183. A straight line did as well in 9 of 10 cases and within 195 m in 99 of 100, but on
//! a circle that a Leap's speed takes round in 9 s it is kilometres off. A quadratic through the looks, the line through the
//! newer half alone and a drive like [`crate::lead::Course`] did worse. Of 13 such times at players, 9 in 10 were within
//! 36 m, and within 77 by two looks.

use crate::shapes::{Vec3, add, cross, dot, norm, scale, sub};

/// How far back from the newest look the looks count.
pub const WINDOW_S: f64 = 3.0;
/// A course takes at least so many looks, so far apart from the first to the last, and a turn more.
const LINE_LOOKS: (usize, f64) = (3, 0.8);
const TURN_LOOKS: (usize, f64) = (4, 1.2);
/// A line slower than this tells no turn.
const TURNS_FROM_MPS: f64 = 1.0;
/// Maximum fit residual tolerated before trimming older pre-maneuver looks: at least 25 m or 50 ms of travel
/// (2x typical 25 ms tick jitter).
const FIT_RESIDUAL_MIN_M: f64 = 25.0;
const FIT_RESIDUAL_S: f64 = 0.05;

/// How a ship moves by the looks at it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Course {
    /// The time of the newest look, where the course has the ship then, and how it moves there.
    pub at_s: f64,
    pub place: Vec3,
    pub velocity: Vec3,
    /// The axis about which its way turns, as long as the rate in radians a second.
    pub turns: Vec3,
}

impl Course {
    /// The course through the looks of the last [`WINDOW_S`] of `looks`, each the time of its tick in seconds and the
    /// ship's place then, the oldest first. `None` where they are too few or too near in time to tell. When a sharp
    /// heading or speed change (such as a fast weave flip, dodge reversal, or the end of a Leap) causes at least two looks
    /// to violate the fit tolerance, older looks are trimmed down to the longest recent suffix that fits cleanly while
    /// keeping [`TURN_LOOKS`] whenever the full window spanned [`TURN_LOOKS`] (preserving [`Self::tells_turn`]). Falls
    /// back to the full window when no suffix fits within tolerance, and leaves slow targets below the 25 m floor untouched.
    pub fn through(looks: &[(f64, Vec3)]) -> Option<Self> {
        let part = window(looks);
        let full = Self::fit(part)?;
        let tol = |course: &Self| FIT_RESIDUAL_MIN_M.max(FIT_RESIDUAL_S * norm(course.velocity));
        // Require at least two looks to exceed tolerance so a single-tick poll/lag outlier cannot trigger over-trimming.
        if second_max_residual(&full, part) <= tol(&full) {
            return Some(full);
        }
        let least = if line(part, TURN_LOOKS).is_some() { TURN_LOOKS } else { LINE_LOOKS };
        for start in 1..part.len().saturating_sub(least.0 - 1) {
            let sub = &part[start..];
            if line(sub, least).is_none() {
                break;
            }
            let Some(cand) = Self::fit(sub) else {
                break;
            };
            if max_residual(&cand, sub) <= tol(&cand) {
                return Some(cand);
            }
        }
        Some(full)
    }

    fn fit(part: &[(f64, Vec3)]) -> Option<Self> {
        let &(at_s, _) = part.last()?;
        let (middle_s, middle, velocity) = line(part, LINE_LOOKS)?;
        let straight = Self { at_s, place: add(middle, scale(velocity, at_s - middle_s)), velocity, turns: [0.0; 3] };
        let half = part.len() / 2;
        let halves = line(&part[..=half], (2, 0.0)).zip(line(&part[half..], (2, 0.0)));
        let turns = halves.filter(|_| line(part, TURN_LOOKS).is_some()).and_then(|((older_s, _, older), (newer_s, _, newer))| {
            let axis = cross(older, newer);
            let slow = norm(older).min(norm(newer)) < TURNS_FROM_MPS;
            (!slow && norm(axis) > 0.0 && newer_s > older_s)
                .then(|| scale(axis, norm(axis).atan2(dot(older, newer)) / (newer_s - older_s) / norm(axis)))
        });
        Some(turns.and_then(|turns| circle(part, turns)).unwrap_or(straight))
    }

    /// Whether the looks of the last [`WINDOW_S`] of `looks` are enough to tell a turn, so that a course through them that
    /// goes straight on was seen to.
    pub fn tells_turn(looks: &[(f64, Vec3)]) -> bool {
        line(window(looks), TURN_LOOKS).is_some()
    }

    /// How the ship moves `seconds` after the newest look.
    pub fn velocity_after(&self, seconds: f64) -> Vec3 {
        let (along, across, aside, angle) = self.parts(seconds);
        add(along, add(scale(across, angle.cos()), scale(aside, angle.sin())))
    }

    /// Where the ship is `seconds` after the newest look.
    pub fn place_after(&self, seconds: f64) -> Vec3 {
        let (along, across, aside, angle) = self.parts(seconds);
        let rate = norm(self.turns);
        let (on, out) = if rate > 0.0 { (angle.sin() / rate, (1.0 - angle.cos()) / rate) } else { (seconds, 0.0) };
        add(self.place, add(scale(along, seconds), add(scale(across, on), scale(aside, out))))
    }

    /// The velocity that brings the ship in `seconds` from where it is at the newest look to where it is then.
    pub fn mean_velocity(&self, seconds: f64) -> Vec3 {
        if seconds <= 0.0 {
            return self.velocity;
        }
        scale(sub(self.place_after(seconds), self.place), 1.0 / seconds)
    }

    /// The velocity at the newest look along the axis of the turn and across it, the latter turned by a quarter, and the
    /// angle that it turns by in `seconds`.
    fn parts(&self, seconds: f64) -> (Vec3, Vec3, Vec3, f64) {
        let rate = norm(self.turns);
        if rate == 0.0 {
            return (self.velocity, [0.0; 3], [0.0; 3], 0.0);
        }
        let axis = scale(self.turns, 1.0 / rate);
        let along = scale(axis, dot(axis, self.velocity));
        let across = sub(self.velocity, along);
        (along, across, cross(axis, across), rate * seconds)
    }
}

/// The course through `looks` that comes nearest to them and turns by `turns`, at the newest look. Across the axis of the
/// turn the places are z = z0 + u (e^(i w t) - 1) / (i w) at t seconds from the newest look, with z0 and u the place and the
/// velocity then, as complex numbers in the plane, and along the axis they are a straight line.
fn circle(looks: &[(f64, Vec3)], turns: Vec3) -> Option<Course> {
    type Complex = (f64, f64);
    let times = |a: Complex, b: Complex| (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0);
    let less = |a: Complex, b: Complex| (a.0 - b.0, a.1 - b.1);
    let (&(at_s, _), rate) = (looks.last()?, norm(turns));
    let axis = scale(turns, 1.0 / rate);
    let first = if axis[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let across = scale(cross(axis, first), 1.0 / norm(cross(axis, first)));
    let aside = cross(axis, across);
    let (mut sum_g, mut sum_gg, mut sum_z, mut sum_gz) = ((0.0, 0.0), 0.0, (0.0, 0.0), (0.0, 0.0));
    let mut heights = Vec::with_capacity(looks.len());
    for &(time_s, place) in looks {
        let t = time_s - at_s;
        let g = ((rate * t).sin() / rate, (1.0 - (rate * t).cos()) / rate);
        let z = (dot(place, across), dot(place, aside));
        sum_g = (sum_g.0 + g.0, sum_g.1 + g.1);
        sum_gg += g.0 * g.0 + g.1 * g.1;
        sum_z = (sum_z.0 + z.0, sum_z.1 + z.1);
        let gz = times((g.0, -g.1), z);
        sum_gz = (sum_gz.0 + gz.0, sum_gz.1 + gz.1);
        heights.push((time_s, scale(axis, dot(place, axis))));
    }
    let count = looks.len() as f64;
    let det = count * sum_gg - (sum_g.0 * sum_g.0 + sum_g.1 * sum_g.1);
    if det <= 1e-9 * count * sum_gg {
        return None;
    }
    let z0 = less(times((sum_gg, 0.0), sum_z), times(sum_g, sum_gz));
    let u = less(times((count, 0.0), sum_gz), times((sum_g.0, -sum_g.1), sum_z));
    let (middle_s, middle, climbs) = line(&heights, (2, 0.0))?;
    let in_plane = |z: Complex| add(scale(across, z.0 / det), scale(aside, z.1 / det));
    let place = add(in_plane(z0), add(middle, scale(climbs, at_s - middle_s)));
    Some(Course { at_s, place, velocity: add(in_plane(u), climbs), turns })
}

/// Largest position residual between `course` and the looks it was fit to.
fn max_residual(course: &Course, looks: &[(f64, Vec3)]) -> f64 {
    looks.iter().map(|&(time_s, place)| norm(sub(place, course.place_after(time_s - course.at_s)))).fold(0.0, f64::max)
}

/// Second-largest position residual between `course` and `looks` (0.0 with fewer than two looks).
fn second_max_residual(course: &Course, looks: &[(f64, Vec3)]) -> f64 {
    let (mut first, mut second) = (0.0_f64, 0.0_f64);
    for &(time_s, place) in looks {
        let err = norm(sub(place, course.place_after(time_s - course.at_s)));
        if err >= first {
            (first, second) = (err, first);
        } else if err > second {
            second = err;
        }
    }
    second
}

/// The looks of the last [`WINDOW_S`] of `looks`.
fn window(looks: &[(f64, Vec3)]) -> &[(f64, Vec3)] {
    let at_s = looks.last().map_or(0.0, |&(at_s, _)| at_s);
    &looks[looks.partition_point(|(time_s, _)| at_s - time_s > WINDOW_S)..]
}

/// The straight line that comes nearest to `looks`: the middle of their times, the place there, and the velocity. `None`
/// with fewer than `least.0` looks, or with less than `least.1` seconds from the first to the last.
fn line(looks: &[(f64, Vec3)], least: (usize, f64)) -> Option<(f64, Vec3, Vec3)> {
    let (&(first_s, _), &(last_s, _)) = looks.first().zip(looks.last())?;
    if looks.len() < least.0.max(2) || last_s - first_s < least.1 || last_s <= first_s {
        return None;
    }
    let count = looks.len() as f64;
    let middle_s = looks.iter().map(|(time_s, _)| time_s).sum::<f64>() / count;
    let middle = scale(looks.iter().fold([0.0; 3], |sum, (_, place)| add(sum, *place)), 1.0 / count);
    let spread = looks.iter().map(|(time_s, _)| (time_s - middle_s).powi(2)).sum::<f64>();
    let moved = looks.iter().fold([0.0; 3], |sum, (time_s, place)| add(sum, scale(sub(*place, middle), time_s - middle_s)));
    Some((middle_s, middle, scale(moved, 1.0 / spread)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Looks every `every_s` for `seconds` at a ship that goes round the origin at `speed_mps` on a circle of `radius_m`,
    /// each timed off by up to `jitter_s`, the latest at 0 s.
    fn circling(radius_m: f64, speed_mps: f64, every_s: f64, seconds: f64, jitter_s: f64) -> Vec<(f64, Vec3)> {
        let rate = speed_mps / radius_m;
        let place = |time_s: f64| [radius_m * (rate * time_s).cos(), radius_m * (rate * time_s).sin(), 0.0];
        let count = (seconds / every_s).round() as i32;
        (-count..=0)
            .map(|step| {
                let time_s = f64::from(step) * every_s;
                // A spread of timing errors that repeats, so that the test is the same each time.
                let off_s = jitter_s * ((f64::from(step) * 2.39).sin());
                (time_s + off_s, place(time_s))
            })
            .collect()
    }

    #[test]
    fn a_ship_on_a_straight_course_is_where_its_line_goes() {
        let looks: Vec<_> = (0..10).map(|step| (f64::from(step) * 0.2, [100.0 + 40.0 * f64::from(step) * 0.2, 5.0, -3.0])).collect();
        let course = Course::through(&looks).unwrap();
        assert!(norm(course.turns) < 1e-9, "{course:?}");
        assert!(norm(sub(course.velocity, [40.0, 0.0, 0.0])) < 1e-9, "{course:?}");
        assert!(norm(sub(course.place_after(4.0), [100.0 + 40.0 * 5.8, 5.0, -3.0])) < 1e-6, "{course:?}");
        assert!(norm(sub(course.mean_velocity(4.0), [40.0, 0.0, 0.0])) < 1e-9, "{course:?}");
    }

    #[test]
    fn a_ship_that_goes_round_is_where_its_circle_goes() {
        // A player that circles at 10 km with a Leap's speed turns by 160 degrees in 4 s.
        for (radius_m, speed_mps) in [(10_000.0, 7_000.0), (2_000.0, 300.0), (30_000.0, 40.0)] {
            let looks = circling(radius_m, speed_mps, 0.2, 3.0, 0.0);
            let course = Course::through(&looks).unwrap();
            let rate = speed_mps / radius_m;
            let ahead = [radius_m * (rate * 4.0).cos(), radius_m * (rate * 4.0).sin(), 0.0];
            let off_m = norm(sub(course.place_after(4.0), ahead));
            assert!(off_m < 0.01 * speed_mps * 4.0, "{radius_m} m at {speed_mps} m/s: {off_m:.1} m off, {course:?}");
            assert!((norm(course.turns) - rate).abs() < 0.02 * rate, "{course:?}");
            let way = [-(rate * 4.0).sin() * speed_mps, (rate * 4.0).cos() * speed_mps, 0.0];
            assert!(norm(sub(course.velocity_after(4.0), way)) < 0.02 * speed_mps, "{course:?}");
        }
        // Looks that are timed off by up to 25 ms, as by the clock between two ticks, put a feral that circles within a few
        // metres.
        let looks = circling(2_000.0, 40.0, 0.2, 3.0, 0.025);
        let course = Course::through(&looks).unwrap();
        let rate: f64 = 40.0 / 2_000.0;
        let ahead = [2_000.0 * (rate * 4.0).cos(), 2_000.0 * (rate * 4.0).sin(), 0.0];
        assert!(norm(sub(course.place_after(4.0), ahead)) < 5.0, "{course:?}");
    }

    #[test]
    fn too_few_looks_or_looks_too_close_in_time_tell_no_course() {
        let looks = circling(2_000.0, 40.0, 0.2, 3.0, 0.0);
        assert!(Course::through(&[]).is_none());
        assert!(Course::through(&looks[looks.len() - 2..]).is_none());
        // Three looks 0.6 s apart from the first to the last.
        assert!(Course::through(&looks[looks.len() - 4..]).is_none());
        // Five looks 0.8 s apart tell a line, but no turn yet, and seven 1.2 s apart a turn.
        let course = Course::through(&looks[looks.len() - 5..]).unwrap();
        assert_eq!(course.turns, [0.0; 3]);
        assert!(!Course::tells_turn(&looks[looks.len() - 5..]) && Course::tells_turn(&looks[looks.len() - 7..]));
        // Looks older than the window before the newest do not count.
        let mut late = looks.clone();
        late.push((5.0, [0.0, 0.0, 0.0]));
        assert!(Course::through(&late).is_none());
    }

    #[test]
    fn a_ship_at_rest_stays_where_it_is() {
        let looks: Vec<_> = (0..15).map(|step| (f64::from(step) * 0.2, [7.0, 8.0, 9.0])).collect();
        let course = Course::through(&looks).unwrap();
        assert_eq!((course.velocity, course.turns), ([0.0; 3], [0.0; 3]));
        assert_eq!(course.place_after(4.0), [7.0, 8.0, 9.0]);
    }

    #[test]
    fn a_sudden_maneuver_trims_pre_maneuver_looks_without_degrading_jittered_circles_or_single_outliers() {
        // 1. Steady fast circle (10 km radius, 7 km/s) with 25 ms and 50 ms jitter must keep full-window accuracy.
        for jitter_s in [0.025, 0.050] {
            let looks = circling(10_000.0, 7_000.0, 0.2, 3.0, jitter_s);
            let course = Course::through(&looks).unwrap();
            let rate: f64 = 7_000.0 / 10_000.0;
            let ahead = [10_000.0 * (rate * 4.0).cos(), 10_000.0 * (rate * 4.0).sin(), 0.0];
            let off_m = norm(sub(course.place_after(4.0), ahead));
            assert!(off_m < 100.0, "jitter {jitter_s} s: expected < 100 m at 4 s, got {off_m:.1} m ({course:?})");
            assert!((norm(course.turns) - rate).abs() < 0.03 * rate, "jitter {jitter_s} s: {course:?}");
        }

        // 2. Single 100 ms (700 m) poll/tick outlier on the newest look of a steady 7 km/s line must not trigger trimming
        //    or blow up 4 s lead.
        let mut glitch: Vec<_> = (-15..=0)
            .map(|step| {
                let t = f64::from(step) * 0.2;
                (t, [7_000.0 * t, 0.0, 0.0])
            })
            .collect();
        glitch.last_mut().unwrap().0 += 0.100;
        let full = Course::fit(window(&glitch)).unwrap();
        let chosen = Course::through(&glitch).unwrap();
        assert_eq!(chosen, full, "single late outlier must keep full-window fit");
        let off_m = norm(sub(chosen.place_after(4.0), [7_000.0 * 4.0, 0.0, 0.0]));
        assert!(off_m < 600.0, "single late outlier blew up 4 s lead to {off_m:.1} m");

        // 3. Sudden 180-degree dodge reversal 1.2 s before the newest look (with 25 ms tick jitter) trims cleanly and
        //    preserves TURN_LOOKS / tells_turn.
        let reversal = |t: f64| if t <= -1.2 { [0.0, 1_500.0 * (t + 1.2), 0.0] } else { [0.0, -1_500.0 * (t + 1.2), 0.0] };
        let looks: Vec<_> = (-15..=0)
            .map(|step| {
                let t = f64::from(step) * 0.2;
                (t + 0.025 * (f64::from(step) * 2.39).sin(), reversal(t))
            })
            .collect();
        assert!(Course::tells_turn(&looks));
        let course = Course::through(&looks).unwrap();
        let off_m = norm(sub(course.place_after(2.0), reversal(2.0)));
        assert!(off_m < 80.0, "expected < 80 m after reversal, got {off_m:.1} m ({course:?})");

        // 4. Sudden 20-degree weave flip 1.2 s before the newest look.
        let weave = |t: f64| {
            let ang = if t <= -1.2 { 20.0_f64.to_radians() } else { -20.0_f64.to_radians() };
            [1_000.0 * ang.cos() * (t + 1.2), 1_000.0 * ang.sin() * (t + 1.2), 0.0]
        };
        let looks: Vec<_> = (-15..=0)
            .map(|step| {
                let t = f64::from(step) * 0.2;
                (t + 0.025 * (f64::from(step) * 2.39).sin(), weave(t))
            })
            .collect();
        let course = Course::through(&looks).unwrap();
        let off_m = norm(sub(course.place_after(2.0), weave(2.0)));
        assert!(off_m < 60.0, "expected < 60 m after weave flip, got {off_m:.1} m ({course:?})");

        // 5. Leap-end to coast transition 1.4 s before the newest look improves over the untrimmed 3 s fit.
        let leap_end = |t: f64| {
            if t <= -1.4 {
                [3_000.0 * (t + 1.4), 0.0, 0.0]
            } else {
                let dt = t + 1.4;
                [3_000.0 * 4.6 * (1.0 - (-dt / 4.6).exp()), 0.0, 0.0]
            }
        };
        let looks: Vec<_> = (-15..=0)
            .map(|step| {
                let t = f64::from(step) * 0.2;
                (t + 0.025 * (f64::from(step) * 2.39).sin(), leap_end(t))
            })
            .collect();
        let orig = Course::fit(window(&looks)).unwrap();
        let trimmed = Course::through(&looks).unwrap();
        let orig_err = norm(sub(orig.place_after(2.0), leap_end(2.0)));
        let trim_err = norm(sub(trimmed.place_after(2.0), leap_end(2.0)));
        assert!(trim_err < orig_err, "expected trimmed {trim_err:.1} m < untrimmed {orig_err:.1} m");
    }
}

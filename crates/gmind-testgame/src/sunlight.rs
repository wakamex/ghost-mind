//! Sunlight that heats the simulated ship as the live server does.
//!
//! Outside shade it is `150 K * sqrt(frostline / distance to the star)` hot. The ship follows with a time constant of
//! 48 s. Above 500 K a grace of 90 s runs out, and comes back within 45 s below it. From the moment it is gone until all
//! of it is back, the pilot's Shell takes injuries at [`SafetyCalibration::injury_rate_pts_per_s`].

use ghost_world::safety_filter::SafetyCalibration;
use ghost_world::shadow::ShadowScene;
use ghost_world::shapes::{Vec3, norm, sub};
use std::path::PathBuf;

const FROSTLINE_K: f64 = 150.0;
const SHADE_K: f64 = 2.7;
const FOLLOWS_IN_S: f64 = 48.0;
const OVERHEATS_AT_K: f64 = 500.0;
const GRACE_S: f64 = 90.0;
const GRACE_BACK_S: f64 = 45.0;
const DEADLY_INJURIES: f64 = 100.0;

/// The star is at the origin.
pub struct Sunlight {
    pub frostline_m: f64,
    /// Balls of shade: centre and radius.
    pub shades: Vec<(Vec3, f64)>,
    /// Optional 3D solid walls casting real solar shadows against the star at the origin.
    pub wall_scene: Option<ShadowScene>,
    pub internal_k: f64,
    /// How much of the grace is used up, from 0 to 1.
    pub grace: f64,
    pub injures: bool,
    pub injuries: f64,
    pub peak_k: f64,
    /// Where the flight should end, how near is near enough, and the control file in which the ship asks its daemon to
    /// stop once it rests there and heat injures its pilot no more, or its pilot is dead.
    pub goal: Option<(Vec3, f64, PathBuf)>,
    /// When the ship came to rest there, or its pilot died.
    pub ended_s: Option<f64>,
    pub(crate) told_to_stop: bool,
}

impl Sunlight {
    /// Sunlight of `sun_k` at `place`.
    pub fn of(sun_k: f64, place: Vec3, internal_k: f64) -> Self {
        Self {
            frostline_m: (sun_k / FROSTLINE_K).powi(2) * norm(place),
            shades: Vec::new(),
            wall_scene: None,
            internal_k,
            grace: 0.0,
            injures: false,
            injuries: 0.0,
            peak_k: internal_k,
            goal: None,
            ended_s: None,
            told_to_stop: false,
        }
    }

    pub fn shaded(&self, place: Vec3) -> bool {
        if self.wall_scene.as_ref().is_some_and(|scene| scene.is_point_shaded(place)) {
            return true;
        }
        // (the star is at the origin; what gives shade also gives it further out on the same line)
        self.shades.iter().any(|(centre, radius)| {
            let away = norm(*centre);
            let along = place.iter().zip(centre).map(|(p, c)| p * c / away).sum::<f64>();
            let aside = norm(sub(place, centre.map(|c| c * along / away)));
            norm(sub(place, *centre)) < *radius || (along > away && aside < *radius)
        })
    }

    pub fn external_k(&self, place: Vec3) -> f64 {
        if self.shaded(place) { SHADE_K } else { FROSTLINE_K * (self.frostline_m / norm(place)).sqrt() }
    }

    pub fn is_deadly(&self) -> bool {
        self.injuries >= DEADLY_INJURIES
    }

    pub(crate) fn heat(&mut self, place: Vec3, seconds: f64) {
        self.internal_k += (self.external_k(place) - self.internal_k) * (1.0 - (-seconds / FOLLOWS_IN_S).exp());
        self.peak_k = self.peak_k.max(self.internal_k);
        let change = if self.internal_k >= OVERHEATS_AT_K { 1.0 / GRACE_S } else { -1.0 / GRACE_BACK_S };
        self.grace = (self.grace + change * seconds).clamp(0.0, 1.0);
        self.injures = self.grace >= 1.0 || self.injures && self.grace > 0.0;
        if self.injures {
            let rate = SafetyCalibration::default().injury_rate_pts_per_s(self.internal_k, OVERHEATS_AT_K);
            self.injuries += seconds * rate;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PLACE: Vec3 = [1.5e10, 0.0, 0.0];

    #[test]
    fn a_cold_ship_in_the_sun_heats_up_as_the_live_one_did() {
        let mut sunlight = Sunlight::of(681.0, PLACE, 2.7);
        let cal = SafetyCalibration::default();
        assert!((sunlight.external_k(PLACE) - 681.0).abs() < 1e-6);
        let mut reached_s = [None; 2];
        let mut expected_injuries = 0.0;
        for second in 1..=250 {
            sunlight.heat(PLACE, 1.0);
            if sunlight.injures {
                expected_injuries += cal.injury_rate_pts_per_s(sunlight.internal_k, OVERHEATS_AT_K);
            }
            for (at, limit) in [(0, sunlight.internal_k >= OVERHEATS_AT_K), (1, sunlight.injures)] {
                reached_s[at] = reached_s[at].or(limit.then_some(second));
            }
        }
        assert_eq!(reached_s, [Some(64), Some(154)]);
        assert!((sunlight.injuries - expected_injuries).abs() < 1e-9, "{} vs {}", sunlight.injuries, expected_injuries);
        assert!(sunlight.injuries > 18.0 && sunlight.injuries < 21.0, "{}", sunlight.injuries);
    }

    #[test]
    fn injuries_go_on_in_shade_until_the_grace_is_back() {
        let mut sunlight = Sunlight::of(681.0, PLACE, 600.0);
        let cal = SafetyCalibration::default();
        sunlight.shades.push((PLACE, 100.0));
        (sunlight.grace, sunlight.injures) = (1.0, true);
        let mut expected_injuries = 0.0;
        for _ in 0..200 {
            sunlight.heat(PLACE, 1.0);
            if sunlight.injures {
                expected_injuries += cal.injury_rate_pts_per_s(sunlight.internal_k, OVERHEATS_AT_K);
            }
        }
        assert!((sunlight.injuries - expected_injuries).abs() < 1e-9, "{} vs {}", sunlight.injuries, expected_injuries);
        assert!((5.0..6.5).contains(&sunlight.injuries), "{}", sunlight.injuries);
        assert!(!sunlight.injures && sunlight.internal_k < 20.0);
    }

    #[test]
    fn injury_rate_equals_safety_calibration_across_temperatures() {
        let cal = SafetyCalibration::default();
        for temp_k in [500.0, 672.8, 725.0, 1_250.0] {
            let mut sunlight = Sunlight::of(temp_k, PLACE, temp_k);
            (sunlight.grace, sunlight.injures) = (1.0, true);
            sunlight.heat(PLACE, 1.0);
            let expected = cal.injury_rate_pts_per_s(temp_k, OVERHEATS_AT_K);
            assert!(
                (sunlight.injuries - expected).abs() < 1e-9,
                "at {temp_k} K: got {} expected {expected}",
                sunlight.injuries
            );
        }
    }

    #[test]
    fn a_rock_gives_shade_behind_it_and_nowhere_else() {
        let mut sunlight = Sunlight::of(681.0, PLACE, 2.7);
        sunlight.shades.push((PLACE, 700.0));
        let at = |out: f64, aside: f64| sunlight.shaded([PLACE[0] + out, aside, 0.0]);
        assert!(at(19_000.0, 0.0) && at(19_000.0, 650.0) && at(0.0, 650.0));
        assert!(!at(19_000.0, 750.0) && !at(-1_000.0, 0.0) && !at(0.0, 750.0));
    }
}

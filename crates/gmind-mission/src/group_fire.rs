//! Whether the ship could still get away if every player in reach opened fire at once.
//!
//! All players whose weapon reaches the ship start firing at the same moment. The ship notices after
//! [`REACT_S`], needs [`LEAP_START_S`] to turn and start its Leap, and then flies out of their reach.
//! Each player's damage adds up until the ship is out of that player's reach. A laser may carry a
//! stronger lens and a ship may fire several lasers as one, so the total is a distribution, and
//! [`Exposure::death_chance`] is the part of it at or above the hull points the ship has left.
//!
//! Every hit counts as landing and nobody needs time to lock. [`Arms`] holds what is known about the
//! weapons of other players. Anyone else counts as firing Cutting Lasers, which nearly every player
//! ship carries.

use crate::duel::{CuttingLens, LensDistribution};
use crate::guard::LASER_KILL_RANGE_M;
use crate::safety::NearbyShipSummary;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;

/// From the first hit until the ship acts: hits arrive as events, which end every wait.
const REACT_S: f64 = 1.0;
/// From the order until the ship is off at Leap speed, in the slowest tenth of 21 Leaps from rest. The
/// median was 6.5 s.
const LEAP_START_S: f64 = 8.0;
/// The ship leaves once its chance of dying, if they all fire, is above this.
const MAX_DEATH_CHANCE: f64 = 0.10;
/// Step of the damage distribution in hull points. Damage is rounded up to it.
const BIN_HP: f64 = 5.0;

const CUTTING_LASER: &str = "Cutting Laser";
/// A Cutting Laser with the standard lens, as in the attacks we logged: the first hit does 26 points of
/// damage, another follows every 0.46 s, and within 16 s of fire they grow to 2.3 times as much.
const FIRST_HIT_HP: f64 = 26.0;
const HIT_EVERY_S: f64 = 0.46;
const RAMP_PEAK: f64 = 2.3;
const RAMP_S: f64 = 16.0;

/// Average speed over the first 20 km of a Leap whose boosters give it `top_mps` by estimate. It was
/// 4,000 m/s with two Twin Boosters, estimated at 6,500 m/s.
pub(crate) fn leap_out_mps(top_mps: f64) -> f64 {
    top_mps * (4_000.0 / 6_500.0)
}

/// Damage from one laser with the standard lens by `t` seconds after it opens fire.
fn laser_damage_by(t: f64) -> f64 {
    (0..=(t / HIT_EVERY_S) as u32)
        .map(|n| 1.0 + (RAMP_PEAK - 1.0) * (f64::from(n) * HIT_EVERY_S / RAMP_S).min(1.0))
        .sum::<f64>()
        * FIRST_HIT_HP
}

/// A weapon other than the Cutting Laser.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Weapon {
    range_m: f64,
    /// Speed of its shots. Without one they arrive at once.
    speed_mps: Option<f64>,
    /// What one of them has done by 0, 1, 2 and more seconds after it opens fire, had its shots arrived
    /// at once.
    damage_by_s: Vec<f64>,
}

impl Weapon {
    fn damage_by(&self, t: f64, distance_m: f64) -> f64 {
        let since_first_s = t - self.speed_mps.map_or(0.0, |speed| distance_m / speed);
        if since_first_s < 0.0 {
            return 0.0;
        }
        let last = self.damage_by_s.len().saturating_sub(1);
        self.damage_by_s.get((since_first_s as usize).min(last)).copied().unwrap_or_default()
    }
}

/// What players shoot with, as far as it is known.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default)]
pub struct Arms {
    /// Chance and number of Cutting Lasers that fire as one, on a ship that is not listed.
    unknown: Vec<(f64, f64)>,
    /// By pilot: the weapons aboard, and how many of each fire as one.
    pilots: HashMap<String, HashMap<String, f64>>,
    /// By pilot: how likely each lens is, in the order of [`CuttingLens::ALL`].
    lens: HashMap<String, [f64; 5]>,
    weapons: HashMap<String, Weapon>,
}

/// Nobody is known, and linked lasers are as common as on the player ships whose modules are known.
impl Default for Arms {
    fn default() -> Self {
        Self {
            unknown: vec![(0.835, 1.0), (0.142, 2.0), (0.023, 4.0)],
            pilots: HashMap::new(),
            lens: HashMap::new(),
            weapons: HashMap::new(),
        }
    }
}

impl Arms {
    /// Reads the JSON file at `path`, if there is one.
    pub fn load(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading player weapons {}", path.display()))?;
        serde_json::from_str(&text)
            .with_context(|| format!("parsing player weapons {}", path.display()))
    }

    /// How many pilots are listed.
    pub fn known_pilots(&self) -> usize {
        self.pilots.len()
    }

    /// The weapons of `pilot` that reach the ship.
    fn in_reach<'a>(&'a self, pilot: &str, distance_m: f64) -> Vec<Shot<'a>> {
        let laser = |together| Shot { name: CUTTING_LASER, together, other: None };
        let listed = self.pilots.get(pilot).into_iter().flatten();
        let mut shots: Vec<Shot<'a>> = listed
            .filter_map(|(name, together)| {
                let together = vec![(1.0, *together)];
                if name == CUTTING_LASER {
                    return Some(laser(together));
                }
                Some(Shot { name, together, other: Some(self.weapons.get(name)?) })
            })
            .collect();
        if shots.is_empty() {
            shots.push(laser(self.unknown.clone()));
        }
        shots.retain(|shot| distance_m <= shot.range_m());
        shots
    }

    fn lenses(&self, pilot: &str) -> LensDistribution {
        self.lens.get(pilot).copied().map(LensDistribution::normalized).unwrap_or_default()
    }
}

/// A weapon that reaches the ship, with the chance of each number of them that fire as one.
struct Shot<'a> {
    name: &'a str,
    together: Vec<(f64, f64)>,
    other: Option<&'a Weapon>,
}

impl Shot<'_> {
    fn range_m(&self) -> f64 {
        self.other.map_or(LASER_KILL_RANGE_M, |weapon| weapon.range_m)
    }

    /// The likeliest number that fire as one.
    fn likeliest(&self) -> f64 {
        let likeliest = self.together.iter().max_by(|a, b| a.0.total_cmp(&b.0));
        likeliest.map_or(1.0, |(_, together)| *together)
    }

    /// Damage from one of them, with a standard lens.
    fn damage_by(&self, t: f64, distance_m: f64) -> f64 {
        self.other.map_or_else(|| laser_damage_by(t), |weapon| weapon.damage_by(t, distance_m))
    }
}

/// A player whose weapon reaches the ship.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InReach {
    pub ball_id: String,
    pub name: String,
    pub distance_m: f64,
    pub weapon: String,
    /// How many of them fire as one, where that is known.
    pub together: Option<f64>,
}

/// What the players around the ship could do to it before it got away.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Exposure {
    /// Those whose weapon reaches the ship, nearest first.
    pub in_reach: Vec<InReach>,
    pub hull_left: f64,
    /// Damage by the time the ship is out of everyone's reach, if they all use standard lenses and the
    /// likeliest number of weapons.
    pub damage_at_escape: f64,
    /// Seconds until then.
    pub seconds_to_safety: f64,
    pub death_chance: f64,
}

impl Exposure {
    /// `players` are the player ships around the ship, `leap_out_mps` is its [`leap_out_mps`].
    pub fn new(
        players: &[NearbyShipSummary],
        arms: &Arms,
        hull_left: f64,
        leap_out_mps: f64,
    ) -> Self {
        let mut players: Vec<(&NearbyShipSummary, Vec<Shot>)> = players
            .iter()
            .map(|player| (player, arms.in_reach(&player.name, player.distance_m)))
            .filter(|(_, shots)| !shots.is_empty())
            .collect();
        players.sort_by(|(a, _), (b, _)| a.distance_m.total_cmp(&b.distance_m));

        // The chance of each amount of damage. The last one is a dead ship.
        let dead = (hull_left / BIN_HP).ceil().max(0.0) as usize;
        let mut chances = vec![0.0; dead + 1];
        chances[0] = 1.0;
        let mut exposure = Self {
            in_reach: Vec::new(),
            hull_left,
            damage_at_escape: 0.0,
            seconds_to_safety: 0.0,
            death_chance: 0.0,
        };
        for (i, (player, shots)) in players.into_iter().enumerate() {
            let distance_m = player.distance_m;
            // The ship flies straight away from the nearest. Only distances are known, so the others
            // count as abeam of it.
            let lost_s = |range_m: f64| {
                let way_m = if i == 0 {
                    range_m - distance_m
                } else {
                    (range_m.powi(2) - distance_m.powi(2)).sqrt()
                };
                REACT_S + LEAP_START_S + way_m / leap_out_mps
            };
            // Everyone uses the weapon that does the most before the ship is out of its reach.
            let does = shots.into_iter().map(|shot| {
                let lost_s = lost_s(shot.range_m());
                let each = shot.damage_by(lost_s, distance_m);
                (each * shot.likeliest(), each, lost_s, shot)
            });
            let Some((damage, each, lost_s, shot)) = does.max_by(|a, b| a.0.total_cmp(&b.0)) else {
                continue;
            };

            let lenses = arms.lenses(&player.name);
            let mut next = vec![0.0; dead + 1];
            for lens in CuttingLens::ALL {
                // Only a Cutting Laser takes a lens.
                let (stronger, lens_chance) = match (shot.other, lens) {
                    (None, _) => (lens.default_damage_ratio(), lenses.prob(lens)),
                    (Some(_), CuttingLens::MLens) => (1.0, 1.0),
                    (Some(_), _) => continue,
                };
                for (count_chance, together) in &shot.together {
                    let step = (each * together * stronger / BIN_HP).ceil() as usize;
                    for (taken, chance) in chances.iter().enumerate() {
                        next[(taken + step).min(dead)] += chance * lens_chance * count_chance;
                    }
                }
            }
            chances = next;
            exposure.damage_at_escape += damage;
            exposure.seconds_to_safety = exposure.seconds_to_safety.max(lost_s);
            exposure.death_chance = chances[dead];
            exposure.in_reach.push(InReach {
                ball_id: player.ball_id.clone(),
                name: player.label().to_owned(),
                distance_m,
                weapon: shot.name.to_owned(),
                together: (shot.together.len() == 1).then(|| shot.likeliest()),
            });
        }
        exposure
    }

    /// Whether the weapon of the ship with this id reaches the ship.
    pub fn reached_by(&self, ball_id: &str) -> bool {
        self.in_reach.iter().any(|player| player.ball_id == ball_id)
    }

    pub fn must_leave(&self) -> bool {
        self.death_chance > MAX_DEATH_CHANCE
    }

    /// The numbers in words, for a refusal.
    pub fn reason(&self) -> String {
        let players = self.in_reach.iter().map(|p| {
            let known = p.together.map(|n| format!(" with {n} x {}", p.weapon)).unwrap_or_default();
            format!("\"{}\" {:.1} km{known}", p.name, p.distance_m / 1000.0)
        });
        format!(
            "if every player in reach fired ({}), the ship would take {:.0} damage on {:.0} hull points in the {:.1} s it needs to get away ({:.0}% chance of dying)",
            players.collect::<Vec<_>>().join(", "),
            self.damage_at_escape,
            self.hull_left,
            self.seconds_to_safety,
            100.0 * self.death_chance,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TWIN_BOOSTERS: f64 = 6_500.0;

    /// Weapons whose shots take 1 s for 5 km and do 300 points of damage every 4 s.
    const ARMS: &str = r#"{
        "unknown": [[0.9, 1.0], [0.1, 4.0]],
        "pilots": {
            "Single": {"Cutting Laser": 1},
            "Bright": {"Cutting Laser": 1},
            "Quad": {"Cutting Laser": 4},
            "Gunner": {"Cutting Laser": 1, "Long Gun": 2, "Never Described": 9}
        },
        "lens": {"Bright": [0.8, 0.0, 0.0, 0.0, 0.2]},
        "weapons": {
            "Long Gun": {"range_m": 40000, "speed_mps": 5000, "damage_by_s": [300, 300, 300, 300, 600, 600, 600, 600, 900]},
            "Ray": {"range_m": 30000, "speed_mps": null, "damage_by_s": [10, 20]}
        }
    }"#;

    fn around(players: &[(&str, f64)], hull_left: f64, top_mps: f64) -> Exposure {
        let arms = serde_json::from_str(ARMS).unwrap();
        Exposure::new(&ships(players), &arms, hull_left, leap_out_mps(top_mps))
    }

    fn ships(players: &[(&str, f64)]) -> Vec<NearbyShipSummary> {
        let ship = |(name, km): &(&str, f64)| NearbyShipSummary {
            name: (*name).into(),
            distance_m: km * 1_000.0,
            ..Default::default()
        };
        players.iter().map(ship).collect()
    }

    #[test]
    fn nobody_in_reach_is_no_danger() {
        for hull_left in [2_100.0, 0.0] {
            let e = around(&[("a", 12.1), ("Quad", 18.4), ("b", 22.9)], hull_left, TWIN_BOOSTERS);
            assert!(e.in_reach.is_empty() && !e.must_leave(), "{e:?}");
            assert_eq!((e.death_chance, e.damage_at_escape, e.seconds_to_safety), (0.0, 0.0, 0.0));
        }
    }

    #[test]
    fn a_laser_does_what_the_logged_ones_did() {
        // One laser, by the game's clock, and a ship that fired two as one.
        for (seconds, lasers, logged) in
            [(9.0, 1.0, 678.0), (11.0, 1.0, 897.0), (20.0, 1.0, 1_968.0), (9.0, 2.0, 1_406.0)]
        {
            let off = lasers * laser_damage_by(seconds) / logged - 1.0;
            assert!(off.abs() < 0.06, "{lasers} after {seconds} s: {:.0}% off", 100.0 * off);
        }
    }

    #[test]
    fn more_players_a_weaker_hull_or_a_slower_leap_make_the_ship_leave() {
        let one = around(&[("Single", 3.0)], 2_100.0, TWIN_BOOSTERS);
        assert!((0.01..0.05).contains(&one.death_chance) && !one.must_leave(), "{one:?}");
        let more = [("Single", 3.0); 3];
        assert!(!around(&more[1..], 2_100.0, TWIN_BOOSTERS).must_leave());
        assert!(around(&more, 2_100.0, TWIN_BOOSTERS).must_leave());
        assert!(around(&[("Single", 3.0)], 600.0, TWIN_BOOSTERS).must_leave());
        // Two plain boosters.
        assert!(around(&more[1..], 2_100.0, 2_000.0).must_leave());
    }

    #[test]
    fn linked_lasers_count_as_many_as_the_ship_has_or_may_have() {
        let quad = around(&[("Quad", 3.0)], 2_100.0, TWIN_BOOSTERS);
        assert!(quad.death_chance > 0.99, "{quad:?}");
        let words = quad.reason();
        assert!(words.contains("\"Quad\" 3.0 km with 4 x Cutting Laser"), "{words}");
        // One unknown ship in ten has four, and three single lasers in a hundred a lens that kills.
        let unknown = around(&[("Stranger", 3.0)], 2_100.0, TWIN_BOOSTERS);
        assert!((unknown.death_chance - (0.1 + 0.9 * 0.03)).abs() < 1e-9, "{unknown:?}");
        assert_eq!(unknown.in_reach[0].together, None);
        // One stranger is a small risk by default, two are not.
        let alone = |players: usize| {
            let players = ships(&vec![("Stranger", 3.0); players]);
            Exposure::new(&players, &Arms::default(), 2_100.0, leap_out_mps(TWIN_BOOSTERS))
        };
        assert!(!alone(1).must_leave() && alone(2).must_leave(), "{:?} {:?}", alone(1), alone(2));
    }

    #[test]
    fn a_pilot_known_for_strong_lenses_is_a_bigger_risk() {
        let bright = around(&[("Bright", 3.0)], 2_100.0, TWIN_BOOSTERS);
        assert!((bright.death_chance - 0.2).abs() < 1e-9 && bright.must_leave(), "{bright:?}");
    }

    #[test]
    fn a_weapon_that_reaches_farther_counts_from_farther() {
        let far = around(&[("Gunner", 30.0)], 2_100.0, TWIN_BOOSTERS);
        assert_eq!((&*far.in_reach[0].weapon, far.in_reach[0].together), ("Long Gun", Some(2.0)));
        // 10 km to go at 4 km/s after 9 s, less 6 s of flight: two guns with two shots each.
        assert_eq!((far.seconds_to_safety, far.damage_at_escape), (11.5, 1_200.0));
        assert_eq!(far.death_chance, 0.0);
        assert!(around(&[("Gunner", 40.1)], 2_100.0, TWIN_BOOSTERS).in_reach.is_empty());
        // Near by it is still the stronger of the two.
        assert_eq!(around(&[("Gunner", 5.0)], 2_100.0, TWIN_BOOSTERS).in_reach[0].weapon, "Long Gun");
    }

    #[test]
    fn the_nearest_player_is_left_behind_first() {
        let e = around(&[("Single", 9.0), ("Single", 3.0)], 2_100.0, TWIN_BOOSTERS);
        assert_eq!(e.in_reach[0].distance_m, 3_000.0);
        // 9 km from the nearest at 4 km/s, and sqrt(144 - 81) km abeam of the other, after 9 s.
        assert!((e.seconds_to_safety - (9.0 + 9.0 / 4.0)).abs() < 1e-9, "{e:?}");
        let expected = laser_damage_by(9.0 + 9.0 / 4.0) + laser_damage_by(9.0 + 63f64.sqrt() / 4.0);
        assert!((e.damage_at_escape - expected).abs() < 1e-9, "{e:?}");
    }
}

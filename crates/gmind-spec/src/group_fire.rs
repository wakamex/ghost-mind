//! Whether the ship could still get away if every player around it attacked at this moment.
//!
//! What goes in is how far away each player is now, what they fly, the hull points the ship has left
//! and its own Leap. What comes out is the damage it would take and its chance of dying. No distance is
//! a limit of its own.
//!
//! At 0 s everyone whose weapon reaches the ship opens fire. The others Leap toward it and open fire at
//! the edge of their reach, because nobody fires under Leap. The ship notices the first hit after
//! [`REACT_S`] and an approach after [`SEE_APPROACH_S`], needs one of [`LEAP_STARTS_S`] to turn and start
//! its Leap, and then flies out of their reach. Each player's damage adds up from the first shot until
//! then.
//!
//! The ship's Leap starts sooner or later, a laser hits as often as it was crafted to and may carry a
//! stronger lens, and a ship may fire several lasers as one. So the total is a distribution, and
//! [`Exposure::death_chance`] is the part of it at or above the hull points the ship has left.
//!
//! Every hit counts as landing, nobody needs time to lock, and attackers already point at the ship.
//! [`Arms`] holds what is known about other players. Anyone else counts as firing Cutting Lasers, which
//! nearly every player ship carries, and as flying with two plain Leap Boosters.
//!
//! [`Company`] tells the same for other places than the ship's own, so that it can go on working beside
//! players from a place where they are no danger.

use crate::duel::{CuttingLens, LensDistribution};
use ghost_world::cast::LASER_KILL_RANGE_M;
use crate::safety::{NearbyShipSummary, SafetyLimits};
use anyhow::{Context, Result};
use ghost_world::flight::DodgeProfile;
use ghost_world::shapes::{Sphere, Vec3, add, norm, normalize, scale, sub};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;
use std::path::Path;
use std::sync::Arc;

/// Another ship that ours would lose a whole fight against too often, by the odds in the pilot's own duel policy. It is
/// a reason to leave from the moment the game names it, however far away it is and before it has done anything.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Stronger {
    pub ball_id: String,
    pub name: String,
    pub distance_m: f64,
    /// The chance that ours is lost.
    pub loss: f64,
}

impl Stronger {
    /// Those among `players` who are no friends and against whom the ship is lost more often than `limits` allow, the
    /// nearest first.
    pub fn among(players: &[NearbyShipSummary], limits: &SafetyLimits) -> Vec<Self> {
        let Some(policy) = &limits.duel_policy else { return Vec::new() };
        let base = if limits.in_fight {
            PROBABLE_LOSS.max(limits.leave_on_sight_above)
        } else {
            limits.leave_on_sight_above
        };
        let ceiling = base.max(limits.max_death_chance);
        if ceiling >= 1.0 {
            return Vec::new();
        }
        let odds = |ship: &NearbyShipSummary| {
            let loss = policy.loss_to(&ship.ship_name, &ship.name).filter(|loss| *loss > ceiling)?;
            Some(Self { ball_id: ship.ball_id.clone(), name: ship.label().into(), distance_m: ship.distance_m, loss })
        };
        let mut stronger: Vec<_> = players
            .iter()
            .filter(|ship| !ship.friend && !ship.is_shielded_non_aggressor())
            .filter_map(odds)
            .collect();
        stronger.sort_by(|a, b| a.distance_m.total_cmp(&b.distance_m));
        stronger
    }

    pub fn reason(&self) -> String {
        let (name, km, percent) = (&self.name, self.distance_m / 1_000.0, 100.0 * self.loss);
        format!("\"{name}\" ({km:.1} km) would win a fight against the ship ({percent:.0}% likely)")
    }
}

/// From the first hit until the ship acts: hits arrive as events, which end every wait.
pub const REACT_S: f64 = 1.0;
/// Until a look shows that someone is coming, when nobody has hit the ship yet.
const SEE_APPROACH_S: f64 = 2.5;
/// From the order until the ship is off at Leap speed, turning included: 21 Leaps from rest, all equally
/// likely. The one in the middle is the usual one.
pub const LEAP_STARTS_S: [f64; 21] = [
    3.6, 3.9, 5.0, 5.2, 5.4, 5.8, 5.8, 5.9, 6.0, 6.3, 6.5, 6.6, 6.6, 6.7, 7.0, 7.1, 7.3, 7.9, 8.0, 8.2,
    15.8,
];
/// The same for an attacker, who already points at the ship: the median of nine Leaps from switching the
/// Leap on.
const ATTACKER_START_S: f64 = 0.5;
/// From a landing until the game lets the ship move, on average over 167 landings that took 6.1 to 18.8 s.
/// None of 44 orders sent before that moved the ship.
const LANDING_HOLD_S: f64 = 7.1;
/// Minimum measured time (s) for another ship to lower a raised Displacement Shield before it can
/// fire or move (measured min 8.02 s, median 10.18 s across 33 live drops; live-verified that
/// weapons cannot fire while the Displacement Shield is raised).
pub const MIN_SHIELD_DROP_S: f64 = 8.0;
/// The ship leaves once its chance of dying, if they all attack, is above this.
pub const MAX_DEATH_CHANCE: f64 = 0.10;
/// Default probability that a verified parked, non-locking, non-firing player who has never shot
/// and is not a known hostile opens fire unprovoked during a pass through their reach.
pub const PARKED_OPEN_FIRE_CHANCE: f64 = 0.15;
/// Loss/death probability threshold above which a newcomer would probably beat us during an active fight.
pub const PROBABLE_LOSS: f64 = 0.50;
/// Highest `group_fire` death-chance limit a mission, order, or overlay may set (1.0 turns off leaving).
pub const MAX_ORDER_DEATH_CHANCE: f64 = 1.0;
/// Step of the damage distribution in hull points. Damage is rounded up to it.
const BIN_HP: f64 = 5.0;

const CUTTING_LASER: &str = "Cutting Laser";
/// A Cutting Laser with the standard lens, as in the attacks we logged: the first hit does 26 points of
/// damage, and within 16 s of fire the hits grow to 2.3 times as much.
const FIRST_HIT_HP: f64 = 26.0;
const RAMP_PEAK: f64 = 2.3;
const RAMP_S: f64 = 16.0;

/// Average speed over the first 20 km of a Leap whose boosters give it `top_mps` by estimate. It was
/// 4,000 m/s with two Twin Boosters, estimated at 6,500 m/s.
pub fn leap_out_mps(top_mps: f64) -> f64 {
    top_mps * (4_000.0 / 6_500.0)
}

/// The same for another ship, whose top speed is known: 4,000 of 7,116 m/s with two Twin Boosters, and
/// 1,230 of 2,078 m/s with two plain ones.
fn leap_in_mps(top_mps: f64) -> f64 {
    top_mps * if top_mps > 5_000.0 { 0.562 } else { 0.592 }
}

/// Top speed of the Leap of a ship that is not listed, with two plain boosters, as most have.
const UNKNOWN_LEAP_MPS: f64 = 2_078.0;
/// What few ships go beyond: the top speed with two Twin Boosters, and the reach of a Railgun. A ship that is not listed
/// counts with these where ours could no longer turn away from it.
const FAST_LEAP_MPS: f64 = 7_118.0;
const LONG_REACH_M: f64 = 45_000.0;

/// How much longer the game holds a ship that landed so many seconds ago.
pub fn hold_left_s(since_landing_s: Option<f64>) -> f64 {
    since_landing_s.map_or(0.0, |since_s| (LANDING_HOLD_S - since_s).max(0.0))
}

/// Damage from one laser with the standard lens, hitting every `hit_s`, by `t` seconds after it opens
/// fire.
fn laser_damage_by(t: f64, hit_s: f64) -> f64 {
    (0..=(t / hit_s) as u32)
        .map(|n| 1.0 + (RAMP_PEAK - 1.0) * (f64::from(n) * hit_s / RAMP_S).min(1.0))
        .sum::<f64>()
        * FIRST_HIT_HP
}

/// Seconds between the hits of a laser: the least, the usual and the most, depending on how it was
/// crafted.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
struct Cadence(f64, f64, f64);

/// The three lasers that hit us.
impl Default for Cadence {
    fn default() -> Self {
        Self(0.39, 0.45, 0.52)
    }
}

impl Cadence {
    /// Five equally likely ones: the middles of five equal shares of the triangle between the least and
    /// the most with its tip at the usual one.
    fn likely(self) -> [f64; 5] {
        let Self(least, usual, most) = self;
        let width = most - least;
        [0.1, 0.3, 0.5, 0.7, 0.9].map(|share| {
            if share * width < usual - least {
                least + (share * width * (usual - least)).sqrt()
            } else {
                most - ((1.0 - share) * width * (most - usual)).sqrt()
            }
        })
    }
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

/// What players shoot with and how fast they Leap, as far as it is known.
#[derive(Debug, Clone, PartialEq)]
pub struct Arms(Arc<ArmsInner>);

impl<'de> Deserialize<'de> for Arms {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        ArmsInner::deserialize(deserializer).map(|inner| Self(Arc::new(inner)))
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default)]
struct ArmsInner {
    /// Chance and number of Cutting Lasers that fire as one, on a ship that is not listed.
    unknown: Vec<(f64, f64)>,
    /// By pilot: the weapons aboard, and how many of each fire as one.
    /// An empty weapon map (`{}`) marks a pilot listed in shared records as unarmed.
    pilots: HashMap<String, HashMap<String, f64>>,
    /// Pilots explicitly listed in shared records as unarmed (by decimal `pilot_id` or pilot name).
    unarmed: HashSet<String>,
    /// By pilot: how likely each lens is, in the order of [`CuttingLens::ALL`].
    lens: HashMap<String, [f64; 5]>,
    /// By pilot: top speed of their Leap, 0 without one.
    leap_mps: HashMap<String, f64>,
    laser_hit_s: Cadence,
    weapons: HashMap<String, Weapon>,
}

/// Nobody is known, and linked lasers are as common as on the player ships whose modules are known.
impl Default for ArmsInner {
    fn default() -> Self {
        Self {
            unknown: vec![(0.835, 1.0), (0.142, 2.0), (0.023, 4.0)],
            pilots: HashMap::new(),
            unarmed: HashSet::new(),
            lens: HashMap::new(),
            leap_mps: HashMap::new(),
            laser_hit_s: Cadence::default(),
            weapons: HashMap::new(),
        }
    }
}

impl Default for Arms {
    fn default() -> Self {
        Self(Arc::new(ArmsInner::default()))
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
        self.0.pilots.len()
    }

    /// Whether shared weapon records list `player` (by decimal `pilot_id` or pilot name).
    pub fn knows_pilot(&self, player: &NearbyShipSummary) -> bool {
        self.lookup(&self.0.pilots, player).is_some()
    }

    /// Whether shared weapon records explicitly list `player` as unarmed (either an empty weapon
    /// map in `pilots` or an entry in `unarmed`, checked by decimal `pilot_id` first and then
    /// pilot name). An explicit armed entry in `pilots` always overrides `unarmed`.
    pub fn is_unarmed(&self, player: &NearbyShipSummary) -> bool {
        if let Some(weapons) = self.lookup(&self.0.pilots, player) {
            return weapons.is_empty();
        }
        player
            .pilot_id
            .is_some_and(|id| self.0.unarmed.contains(&id.to_string()))
            || (!player.name.is_empty() && self.0.unarmed.contains(&player.name))
    }

    /// Longest-range ballistic projectile weapon `(range_m, speed_mps)` carried by `player`, if known.
    pub fn projectile_weapon(&self, player: &NearbyShipSummary) -> Option<(f64, f64)> {
        self.lookup(&self.0.pilots, player)?
            .keys()
            .filter_map(|name| self.0.weapons.get(name))
            .filter_map(|w| Some((w.range_m, w.speed_mps?)))
            .max_by(|a, b| a.0.total_cmp(&b.0))
    }

    /// Looks up `player` by decimal `pilot_id` first, falling back to `pilot_name` for backwards
    /// compatibility with name-keyed weapon tables.
    fn lookup<'a, V>(&self, map: &'a HashMap<String, V>, player: &NearbyShipSummary) -> Option<&'a V> {
        player
            .pilot_id
            .and_then(|id| map.get(&id.to_string()))
            .or_else(|| map.get(&player.name))
    }

    /// In how many seconds `player` could have the ship in reach at the soonest: they come at the top speed of their Leap
    /// from now on.
    fn comes_in_s(&self, player: &NearbyShipSummary) -> f64 {
        let reach_m = |name: &String| match &name[..] {
            CUTTING_LASER => LASER_KILL_RANGE_M,
            other => self.0.weapons.get(other).map_or(LONG_REACH_M, |weapon| weapon.range_m),
        };
        let listed = self.lookup(&self.0.pilots, player).into_iter().flatten();
        let reach_m = listed.map(|(name, _)| reach_m(name)).reduce(f64::max).unwrap_or(LONG_REACH_M);
        let leap_mps = self.lookup(&self.0.leap_mps, player).copied().unwrap_or(FAST_LEAP_MPS);
        let short_m = player.distance_m - reach_m;
        if short_m > 0.0 { short_m / leap_mps } else { 0.0 }
    }

    /// In how many seconds the first of these `players` around a ship at `here` could have one at `place` in reach at the
    /// soonest, 0 when one has. A player without a position counts as being as near to it as they can be.
    pub fn first_comes_in_s(&self, players: &[NearbyShipSummary], here: Vec3, place: Vec3) -> f64 {
        let active: Vec<NearbyShipSummary> =
            players.iter().filter(|player| !player.is_shielded_non_aggressor()).cloned().collect();
        seen_from(&active, here, place).iter().map(|player| self.comes_in_s(player)).fold(f64::INFINITY, f64::min)
    }

    /// The weapons of `player`, each weighted by `fire_chance` (in `0.0..=1.0`).
    fn shots<'a>(&'a self, player: &'a NearbyShipSummary, fire_chance: f64) -> Vec<Shot<'a>> {
        let leap_mps = self.lookup(&self.0.leap_mps, player).copied().unwrap_or(UNKNOWN_LEAP_MPS);
        let fire_chance = if fire_chance.is_finite() { fire_chance.clamp(0.0, 1.0) } else { 1.0 };
        let shot = |name, together, other: Option<&'a Weapon>, assumed: bool| {
            let range_m = other.map_or(LASER_KILL_RANGE_M, |weapon| weapon.range_m);
            let short_m = player.distance_m - range_m;
            let from_s = if short_m > 0.0 {
                ATTACKER_START_S + short_m / leap_in_mps(leap_mps)
            } else {
                0.0
            };
            Shot { player, name, together, other, assumed, range_m, from_s, until_s: f64::INFINITY, fire_chance }
        };
        let listed = self.lookup(&self.0.pilots, player).into_iter().flatten();
        let mut shots: Vec<Shot<'a>> = listed
            .filter_map(|(name, together)| {
                let together = vec![(1.0, *together)];
                if name == CUTTING_LASER {
                    return Some(shot(CUTTING_LASER, together, None, false));
                }
                Some(shot(name, together, Some(self.0.weapons.get(name)?), false))
            })
            .collect();
        if shots.is_empty() {
            shots.push(shot(CUTTING_LASER, self.0.unknown.clone(), None, true));
        }
        shots
    }

    fn lenses(&self, player: &NearbyShipSummary) -> LensDistribution {
        self.lookup(&self.0.lens, player)
            .copied()
            .map(LensDistribution::normalized)
            .unwrap_or_default()
    }

    /// Damage from one of the weapons of `shot`, with a standard lens. A laser hits every `hit_s`.
    fn damage(shot: &Shot, hit_s: f64) -> f64 {
        let t = shot.until_s - shot.from_s;
        let distance_m = shot.player.distance_m.min(shot.range_m);
        shot.other
            .map_or_else(|| laser_damage_by(t, hit_s), |weapon| weapon.damage_by(t, distance_m))
    }

    /// Damage from all weapons of `shot`, with standard lenses, the usual cadence and the likeliest
    /// number of them.
    fn usual_damage(&self, shot: &Shot) -> f64 {
        shot.likeliest() * Self::damage(shot, self.0.laser_hit_s.1)
    }

    /// The chance that `shots` together do `hull_left` points of damage or more.
    fn death_chance(&self, shots: &[Shot], hull_left: f64) -> f64 {
        if shots.is_empty() {
            return 0.0;
        }
        // The chance of each amount of damage. The last one is a dead ship.
        let dead = (hull_left / BIN_HP).ceil().max(0.0) as usize;
        let mut chances = vec![0.0; dead + 1];
        chances[0] = 1.0;
        for shot in shots {
            let lenses = self.lenses(shot.player);
            // Only a Cutting Laser takes a lens and is crafted to a cadence.
            let each: Vec<(f64, f64)> = if shot.other.is_some() {
                vec![(1.0, Self::damage(shot, 0.0))]
            } else {
                let crafted = self.0.laser_hit_s.likely().map(|hit_s| Self::damage(shot, hit_s));
                let share = 1.0 / crafted.len() as f64;
                let lens = |lens: CuttingLens| {
                    let chance = lenses.prob(lens) * share;
                    crafted.map(|damage| (chance, damage * lens.default_damage_ratio()))
                };
                CuttingLens::ALL.into_iter().flat_map(lens).collect()
            };
            let mut next = vec![0.0; dead + 1];
            let fire_chance = shot.fire_chance.clamp(0.0, 1.0);
            let stay_quiet = 1.0 - fire_chance;
            if stay_quiet > 0.0 {
                for (taken, chance) in chances.iter().enumerate().filter(|(_, c)| **c > 0.0) {
                    next[taken] += chance * stay_quiet;
                }
            }
            if fire_chance > 0.0 {
                for (count_chance, together) in &shot.together {
                    for (each_chance, damage) in &each {
                        let step = (damage * together / BIN_HP).ceil() as usize;
                        for (taken, chance) in chances.iter().enumerate().filter(|(_, c)| **c > 0.0) {
                            next[(taken + step).min(dead)] += chance * fire_chance * count_chance * each_chance;
                        }
                    }
                }
            }
            chances = next;
        }
        chances[dead]
    }
}

/// A player's weapon, and when it fires on the ship.
#[derive(Clone)]
struct Shot<'a> {
    player: &'a NearbyShipSummary,
    name: &'a str,
    /// The chance of each number of them that fire as one.
    together: Vec<(f64, f64)>,
    other: Option<&'a Weapon>,
    /// True when the weapon was assumed because the pilot was not listed in the weapons file.
    assumed: bool,
    range_m: f64,
    /// Seconds until it can open fire, and until the ship is out of its reach.
    from_s: f64,
    until_s: f64,
    /// Probability in `[0.0, 1.0]` that this player opens fire during the pass.
    fire_chance: f64,
}

impl Shot<'_> {
    /// The likeliest number that fire as one.
    fn likeliest(&self) -> f64 {
        let likeliest = self.together.iter().max_by(|a, b| a.0.total_cmp(&b.0));
        likeliest.map_or(1.0, |(_, together)| *together)
    }
}

/// The weapons of each player who can engage, nearest first.
/// When `count_shielded_after_drop` is false (unshielded ship), non-attacking ships with a freshly
/// raised Displacement Shield are excluded; when true (busy window such as dropping our own shield),
/// they are kept with [`MIN_SHIELD_DROP_S`] added to `from_s` because they must lower their own
/// shield before firing or moving.
fn weapons<'a>(
    players: &'a [NearbyShipSummary],
    arms: &'a Arms,
    count_shielded_after_drop: bool,
    fire_chance_of: impl Fn(&NearbyShipSummary) -> f64,
) -> Vec<Vec<Shot<'a>>> {
    let mut nearest_first: Vec<&NearbyShipSummary> = players
        .iter()
        .filter(|player| count_shielded_after_drop || !player.is_shielded_non_aggressor())
        .collect();
    nearest_first.sort_by(|a, b| a.distance_m.total_cmp(&b.distance_m));
    nearest_first
        .into_iter()
        .map(|player| {
            let mut shots = arms.shots(player, fire_chance_of(player));
            if count_shielded_after_drop && player.is_shielded_non_aggressor() {
                for shot in &mut shots {
                    shot.from_s += MIN_SHIELD_DROP_S;
                }
            }
            shots
        })
        .collect()
}

/// What `players`, nearest first and each with their weapons, fire at the ship before it is out of their
/// reach, if it can give no order for `busy_s` and its Leap starts `start_s` after the order.
fn fired_on<'a>(
    players: &[Vec<Shot<'a>>],
    arms: &Arms,
    leap_out_mps: f64,
    busy_s: f64,
    start_s: f64,
    dodge: Option<DodgeProfile>,
) -> Vec<Shot<'a>> {
    let first_shot_s = players.iter().flatten().map(|shot| shot.from_s).fold(f64::INFINITY, f64::min);
    let off_s = (first_shot_s + REACT_S).min(SEE_APPROACH_S).max(busy_s) + start_s;
    let fired = players.iter().enumerate().filter_map(|(i, shots)| {
        // Everyone uses the weapon that does the most before the ship is out of its reach.
        let in_time = shots.iter().filter_map(|shot| {
            let (range_m, distance_m) = (shot.range_m, shot.player.distance_m);
            // Whoever has to come closer has the ship at the edge of their reach, which it leaves as soon
            // as it moves. It flies straight away from the nearest player. Only distances are known, so
            // the others count as abeam of it.
            let way_m = if distance_m > range_m {
                0.0
            } else if i == 0 {
                range_m - distance_m
            } else {
                (range_m.powi(2) - distance_m.powi(2)).sqrt()
            };
            let mut until_s = off_s + way_m / leap_out_mps;
            if let Some(slug_mps) = shot.other.and_then(|weapon| weapon.speed_mps)
                && let Some(cap_s) = dodge.and_then(|profile| {
                    profile.projectile_exposure_cap_s(distance_m.min(range_m), slug_mps, busy_s, REACT_S)
                })
            {
                until_s = until_s.min(cap_s);
            }
            (shot.from_s < until_s).then(|| Shot { until_s, ..shot.clone() })
        });
        in_time.max_by(|a, b| arms.usual_damage(a).total_cmp(&arms.usual_damage(b)))
    });
    fired.collect()
}

/// The chance that `players` kill a ship that stays where it is for `gone_s` more seconds, and is then gone.
pub fn chance_to_die_by(gone_s: f64, players: &[NearbyShipSummary], arms: &Arms, hull_left: f64) -> f64 {
    let players = weapons(players, arms, false, |_| 1.0);
    let fired_on = players.iter().filter_map(|shots| {
        let in_time = shots.iter().filter(|shot| shot.from_s < gone_s).map(|shot| Shot { until_s: gone_s, ..shot.clone() });
        in_time.max_by(|a, b| arms.usual_damage(a).total_cmp(&arms.usual_damage(b)))
    });
    arms.death_chance(&fired_on.collect::<Vec<_>>(), hull_left)
}

/// A player who could hit the ship before it got away (hypothetical exposure, not an observed attack).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Attacker {
    pub ball_id: String,
    pub name: String,
    pub distance_m: f64,
    pub weapon: String,
    /// True when `weapon` is an assumed default because the pilot is not listed in the weapons file.
    #[serde(default)]
    pub weapon_assumed: bool,
    /// How many of them fire as one, where that is known.
    pub together: Option<f64>,
    /// Seconds until they have the ship in reach.
    pub from_s: f64,
}

/// What the players around the ship could do to it before it got away.
///
/// All but `death_chance` is for a Leap that starts as fast as usual.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Exposure {
    /// Those who could hit the ship before it got away, nearest first.
    #[serde(rename = "could_fire", alias = "attackers")]
    pub attackers: Vec<Attacker>,
    pub hull_left: f64,
    /// How fast the ship's Leap would carry it away, in m/s on average.
    pub leap_out_mps: f64,
    /// Seconds for which the game still holds the ship after a landing. The other numbers leave them out,
    /// because until then the ship can no more leave than decide to stay.
    pub held_s: f64,
    /// Expected damage by the time the ship is out of everyone's reach if they all attacked now,
    /// using standard lenses and the likeliest number of weapons.
    #[serde(rename = "expected_damage_if_attacked", alias = "damage_at_escape")]
    pub damage_at_escape: f64,
    /// Seconds until then.
    pub seconds_to_safety: f64,
    pub death_chance: f64,
    /// Death-chance ceiling above which `must_leave()` triggers (defaults to `MAX_DEATH_CHANCE`).
    #[serde(skip, default = "default_max_death_chance")]
    pub max_death_chance: f64,
    /// True when a mission, step, or overlay explicitly set `max_death_chance`.
    #[serde(skip)]
    pub explicit_max_death_chance: bool,
    /// Estimated harm of fleeing into heat from the current place (0.0 when cold, mild, or immune).
    #[serde(skip)]
    pub heat_death_chance: f64,
    /// True when any counted player is active (attacking, locking, closing, unverified speed,
    /// previously seen firing, or known hostile). Defaults to true for callers that assume all
    /// players attack.
    #[serde(skip, default = "default_true")]
    pub has_active_threat: bool,
}

fn default_max_death_chance() -> f64 {
    MAX_DEATH_CHANCE
}

fn default_true() -> bool {
    true
}

impl Exposure {
    /// `players` are the player ships around the ship, and `leap_out_mps` is its [`leap_out_mps`].
    pub fn new(players: &[NearbyShipSummary], arms: &Arms, hull_left: f64, leap_out_mps: f64) -> Self {
        Self::when_busy(players, arms, hull_left, leap_out_mps, 0.0)
    }

    /// The same for a ship that can give no order to leave for `busy_s` from now.
    pub fn when_busy(
        players: &[NearbyShipSummary],
        arms: &Arms,
        hull_left: f64,
        leap_out_mps: f64,
        busy_s: f64,
    ) -> Self {
        Self::with_dodge(players, arms, hull_left, leap_out_mps, busy_s, None)
    }

    /// Evaluates exposure with optional ship agility/motion (`dodge`) so ballistic projectiles
    /// (such as Railguns) beyond the hull's weave cutoff count only until the ship clears the aim point.
    pub fn with_dodge(
        players: &[NearbyShipSummary],
        arms: &Arms,
        hull_left: f64,
        leap_out_mps: f64,
        busy_s: f64,
        dodge: Option<DodgeProfile>,
    ) -> Self {
        Self::with_odds(players, arms, hull_left, leap_out_mps, busy_s, dodge, |_| 1.0)
    }

    /// Evaluates exposure with per-player probability of opening fire (`fire_chance_of`).
    /// Players with probability `1.0` count as active threats; lower values apply only to
    /// verified parked, quiet players who have not fired and are not known hostiles.
    pub fn with_odds(
        players: &[NearbyShipSummary],
        arms: &Arms,
        hull_left: f64,
        leap_out_mps: f64,
        busy_s: f64,
        dodge: Option<DodgeProfile>,
        fire_chance_of: impl Fn(&NearbyShipSummary) -> f64,
    ) -> Self {
        let count_shielded_after_drop = busy_s > 0.0;
        let players = weapons(players, arms, count_shielded_after_drop, fire_chance_of);
        let fired_on = LEAP_STARTS_S.map(|start_s| fired_on(&players, arms, leap_out_mps, busy_s, start_s, dodge));
        let has_active_threat = fired_on.iter().flatten().any(|shot| shot.fire_chance >= 1.0);
        let chances = fired_on.iter().map(|shots| arms.death_chance(shots, hull_left));
        let death_chance = chances.sum::<f64>() / LEAP_STARTS_S.len() as f64;
        // When only a slow start would let anyone hit the ship, the slowest one tells who.
        let usual = &fired_on[LEAP_STARTS_S.len() / 2];
        let shots = if usual.is_empty() { &fired_on[LEAP_STARTS_S.len() - 1] } else { usual };
        let attackers = shots.iter().map(|shot| Attacker {
            ball_id: shot.player.ball_id.clone(),
            name: shot.player.label().to_owned(),
            distance_m: shot.player.distance_m,
            weapon: shot.name.to_owned(),
            weapon_assumed: shot.assumed,
            together: (!shot.assumed && shot.together.len() == 1).then(|| shot.likeliest()),
            from_s: shot.from_s,
        });
        Self {
            attackers: attackers.collect(),
            hull_left,
            leap_out_mps,
            held_s: 0.0,
            damage_at_escape: shots.iter().fold(0.0, |sum, shot| sum + arms.usual_damage(shot)),
            seconds_to_safety: shots.iter().map(|shot| shot.until_s).fold(0.0, f64::max),
            death_chance,
            max_death_chance: MAX_DEATH_CHANCE,
            explicit_max_death_chance: false,
            heat_death_chance: 0.0,
            has_active_threat,
        }
    }

    /// Applies an explicit `group_fire` death-chance ceiling (clamped to `0.0..=MAX_ORDER_DEATH_CHANCE`).
    pub fn with_max_death_chance(mut self, max_death_chance: f64) -> Self {
        if max_death_chance.is_finite() {
            self.max_death_chance = max_death_chance.clamp(0.0, MAX_ORDER_DEATH_CHANCE);
        }
        self
    }

    /// Marks whether a mission, step, or overlay explicitly set `max_death_chance`.
    pub fn with_explicit_max_death_chance(mut self, explicit: bool) -> Self {
        self.explicit_max_death_chance = explicit;
        self
    }

    /// Records the estimated heat harm of fleeing from this place (clamped to `0.0..=1.0`).
    pub fn with_heat_death_chance(mut self, heat_death_chance: f64) -> Self {
        if heat_death_chance.is_finite() {
            self.heat_death_chance = heat_death_chance.clamp(0.0, 1.0);
        }
        self
    }

    /// The players to leave behind, nearest first: those who have the ship in reach now, or else all who
    /// would come.
    pub fn to_leave(&self) -> impl Iterator<Item = &Attacker> {
        let in_reach = self.attackers.iter().any(|player| player.from_s == 0.0);
        self.attackers.iter().filter(move |player| !in_reach || player.from_s == 0.0)
    }

    /// Whether the player ship with this id could hit the ship before it got away.
    pub fn counts(&self, ball_id: &str) -> bool {
        self.attackers.iter().any(|player| player.ball_id == ball_id)
    }

    pub fn must_leave(&self) -> bool {
        if self.max_death_chance >= 1.0 || self.death_chance <= self.max_death_chance {
            return false;
        }
        if self.explicit_max_death_chance || self.has_active_threat {
            return true;
        }
        self.death_chance > self.heat_death_chance
    }

    /// Who could fire on the ship, in words (marking assumed weapons explicitly).
    pub fn who(&self) -> String {
        let players = self.attackers.iter().map(|p| {
            let weapon = if p.weapon_assumed {
                format!(" (assumed {})", p.weapon)
            } else if let Some(n) = p.together {
                format!(" with {n} x {}", p.weapon)
            } else {
                format!(" with {}", p.weapon)
            };
            let comes = if p.from_s > 0.0 {
                format!(", in reach after {:.1} s", p.from_s)
            } else {
                String::new()
            };
            format!("\"{}\" {:.1} km{weapon}{comes}", p.name, p.distance_m / 1000.0)
        });
        players.collect::<Vec<_>>().join("; ")
    }

    /// The hypothetical exposure estimate in words, phrased explicitly so it cannot be mistaken for an observed hit.
    pub fn reason(&self) -> String {
        format!(
            "estimate only (no hit): if every player who could fire attacked now ({}), expected damage is {:.0} on {:.0} hull points in the {:.1} s needed to get away ({:.0}% estimated chance of dying)",
            self.who(),
            self.damage_at_escape,
            self.hull_left,
            self.seconds_to_safety,
            100.0 * self.death_chance,
        )
    }
}

/// How far apart the places are at which the danger on a way is worked out.
const WAY_STEP_M: f64 = 2_000.0;

/// Directions spread evenly all round.
pub fn all_round() -> impl Iterator<Item = Vec3> {
    const COUNT: u32 = 32;
    let golden_angle = PI * (3.0 - 5f64.sqrt());
    (0..COUNT).map(f64::from).map(move |n| {
        let up = 1.0 - (2.0 * n + 1.0) / f64::from(COUNT);
        let (sin, cos) = (n * golden_angle).sin_cos();
        let out = (1.0 - up * up).sqrt();
        [out * cos, up, out * sin]
    })
}

/// The players around the ship and where they are, to work out the danger at other places than its own.
#[derive(Debug, Clone)]
pub struct Company {
    here: Vec3,
    players: Vec<NearbyShipSummary>,
    arms: Arc<Arms>,
    hull_left: f64,
    leap_out_mps: f64,
    max_death_chance: f64,
    explicit_max_death_chance: bool,
    heat_death_chance: f64,
    fire_chances: HashMap<String, f64>,
}

impl Company {
    /// `danger` is the danger at `here`, where the ship is. A player without a position counts as being as
    /// near to any other place as they can be.
    pub fn new(here: Vec3, players: Vec<NearbyShipSummary>, arms: Arc<Arms>, danger: &Exposure) -> Self {
        let Exposure {
            hull_left,
            leap_out_mps,
            max_death_chance,
            explicit_max_death_chance,
            heat_death_chance,
            ..
        } = *danger;
        Self {
            here,
            players,
            arms,
            hull_left,
            leap_out_mps,
            max_death_chance,
            explicit_max_death_chance,
            heat_death_chance,
            fire_chances: HashMap::new(),
        }
    }

    /// Attaches per-player open-fire probabilities (by `ball_id`) for parked, quiet players.
    pub fn with_fire_chances(mut self, fire_chances: HashMap<String, f64>) -> Self {
        self.fire_chances = fire_chances;
        self
    }

    /// The danger to the ship at `place` while everyone else stays where they are.
    pub fn danger_at(&self, place: Vec3) -> Exposure {
        let seen = self.seen_from(place);
        Exposure::with_odds(&seen, &self.arms, self.hull_left, self.leap_out_mps, 0.0, None, |p| {
            self.fire_chances.get(&p.ball_id).copied().unwrap_or(1.0)
        })
        .with_max_death_chance(self.max_death_chance)
        .with_explicit_max_death_chance(self.explicit_max_death_chance)
        .with_heat_death_chance(self.heat_death_chance)
    }

    /// The danger at `place`, or where the ship would first have to leave on the straight way there.
    pub fn danger_up_to(&self, place: Vec3) -> Exposure {
        let way = sub(place, self.here);
        let steps = (norm(way) / WAY_STEP_M).ceil();
        // Once the ship has flown as far as the farthest player is from it now, it only gets farther from them all. One
        // without a position counts as right there from then on.
        let far_m = |player: &NearbyShipSummary| player.position.map_or(player.distance_m, |at| norm(sub(at, self.here)));
        let farthest_m = self.players.iter().map(far_m).fold(0.0, f64::max);
        let last = (farthest_m / norm(way) * steps).ceil();
        let mut on_it = (1..steps.min(last + 1.0) as u32).map(|n| add(self.here, scale(way, f64::from(n) / steps)));
        let first = on_it.find_map(|there| Some(self.danger_at(there)).filter(Exposure::must_leave));
        first.unwrap_or_else(|| self.danger_at(place))
    }

    /// Whether nobody could hit the ship before it got away, wherever within `around_m` of `place` it is.
    pub fn is_out_of_reach(&self, place: Vec3, around_m: f64) -> bool {
        let slowest_s = LEAP_STARTS_S[LEAP_STARTS_S.len() - 1];
        let mut players = self.seen_from(place);
        for player in &mut players {
            player.distance_m = (player.distance_m - around_m).max(0.0);
        }
        fired_on(&weapons(&players, &self.arms, false, |_| 1.0), &self.arms, self.leap_out_mps, 0.0, slowest_s, None).is_empty()
    }

    /// Where the ship can go and stay to work on `body`: `wanted`, or else the safest place `gap_m` from its
    /// surface. When there is none, the danger that keeps the ship from the safest one.
    pub fn place_beside(&self, body: &Sphere, wanted: Vec3, gap_m: f64) -> Result<Vec3, Exposure> {
        let is_safe = |place: Vec3| !self.danger_up_to(place).must_leave();
        if is_safe(wanted) {
            return Ok(wanted);
        }
        let behind = self.players.iter().filter_map(|player| normalize(sub(body.center, player.position?)));
        let around = behind.chain(all_round()).map(|way| {
            let place = add(body.center, scale(way, body.radius + gap_m));
            let danger = self.danger_at(place);
            (danger.death_chance, danger.must_leave(), place)
        });
        let mut around: Vec<(f64, bool, Vec3)> = around.collect();
        around.sort_by(|a, b| a.0.total_cmp(&b.0));
        let place = around
            .iter()
            .filter(|(_, must_leave, _)| !*must_leave)
            .map(|(_, _, place)| *place)
            .find(|place| is_safe(*place));
        place.ok_or_else(|| {
            let danger = self.danger_at(around[0].2);
            if danger.must_leave() { danger } else { self.danger_up_to(around[0].2) }
        })
    }

    fn seen_from(&self, place: Vec3) -> Vec<NearbyShipSummary> {
        seen_from(&self.players, self.here, place)
    }
}

/// These `players` around a ship at `here`, each as far away as from `place`, or as they are at least.
fn seen_from(players: &[NearbyShipSummary], here: Vec3, place: Vec3) -> Vec<NearbyShipSummary> {
    let way_m = norm(sub(place, here));
    let seen = players.iter().map(|player| {
        let least_m = (player.distance_m - way_m).max(0.0);
        let distance_m = player.position.map_or(least_m, |at| norm(sub(at, place)));
        NearbyShipSummary { distance_m, ..player.clone() }
    });
    seen.collect()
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
            "Quick Quad": {"Cutting Laser": 4},
            "Slow Quad": {"Cutting Laser": 4},
            "Gunner": {"Cutting Laser": 1, "Long Gun": 2, "Never Described": 9}
        },
        "lens": {"Bright": [0.6, 0.0, 0.0, 0.0, 0.4]},
        "leap_mps": {"Quad": 2078, "Quick Quad": 7116.5, "Slow Quad": 0},
        "weapons": {
            "Long Gun": {"range_m": 40000, "speed_mps": 5000, "damage_by_s": [300, 300, 300, 300, 600, 600, 600, 600, 900]},
            "Ray": {"range_m": 30000, "speed_mps": null, "damage_by_s": [10, 20]}
        }
    }"#;

    #[test]
    fn a_player_can_be_there_as_soon_as_their_leap_and_their_longest_weapon_allow() {
        let arms: Arms = serde_json::from_str(ARMS).unwrap();
        for (name, km, comes_s) in [
            ("Quad", 12.0, 0.0),
            ("Quad", 93.0, 81_000.0 / 2_078.0),
            ("Quick Quad", 93.0, 81_000.0 / 7_116.5),
            ("Slow Quad", 12.0, 0.0),
            ("Slow Quad", 12.1, f64::INFINITY),
            // One of its weapons, and all of a ship that is not listed, are as good as any that is common.
            ("Gunner", 45.0, 0.0),
            ("Stranger", 45.0, 0.0),
            ("Stranger", 323.0, 278_000.0 / 7_118.0),
        ] {
            assert_eq!(arms.first_comes_in_s(&ships(&[(name, km)]), [0.0; 3], [0.0; 3]), comes_s, "{name} at {km} km");
        }
        // Where the ship goes counts, for one whose place nobody knows as if they were ahead, and the first of several.
        let mut players = ships(&[("Quad", 60.0), ("Slow Quad", 50.0)]);
        let comes_in_s = |players: &[NearbyShipSummary]| arms.first_comes_in_s(players, [0.0; 3], [0.0, 0.0, -33_000.0]);
        assert_eq!(comes_in_s(&players), 15_000.0 / 2_078.0);
        players[0].position = Some([0.0, 0.0, 60_000.0]);
        assert_eq!(comes_in_s(&players), 81_000.0 / 2_078.0);
        players[1].position = Some([0.0, 0.0, -20_000.0]);
        assert_eq!(comes_in_s(&players), 81_000.0 / 2_078.0, "13 km from where one without a Leap is");
        players[1].position = Some([0.0, 0.0, -30_000.0]);
        assert_eq!(comes_in_s(&players), 0.0);
    }

    fn around(players: &[(&str, f64)], hull_left: f64, top_mps: f64) -> Exposure {
        let arms = serde_json::from_str(ARMS).unwrap();
        Exposure::new(&ships(players), &arms, hull_left, leap_out_mps(top_mps))
    }

    fn ships(players: &[(&str, f64)]) -> Vec<NearbyShipSummary> {
        let ship = |(name, km): &(&str, f64)| NearbyShipSummary {
            ball_id: (*name).into(),
            name: (*name).into(),
            distance_m: km * 1_000.0,
            ..Default::default()
        };
        players.iter().map(ship).collect()
    }

    #[test]
    fn nobody_who_could_come_in_time_is_no_danger() {
        for hull_left in [2_100.0, 0.0] {
            let far = [("a", 34.4), ("Slow Quad", 12.1), ("Quad", 34.4), ("Quick Quad", 83.7)];
            let e = around(&far, hull_left, TWIN_BOOSTERS);
            assert!(e.attackers.is_empty() && !e.must_leave(), "{e:?}");
            assert_eq!((e.death_chance, e.damage_at_escape, e.seconds_to_safety), (0.0, 0.0, 0.0));
        }
    }

    #[test]
    fn a_player_out_of_reach_counts_by_what_they_could_do_once_they_have_leapt_in() {
        for (name, km, damage, chance) in [
            ("Single", 3.0, 791.6, 0.015),
            ("Quad", 14.0, 2_120.3, 0.493),
            ("Quad", 20.0, 558.0, 0.053),
            ("Quad", 40.0, 0.0, 0.0),
            ("Quick Quad", 20.0, 1_959.3, 0.365),
            ("Quick Quad", 30.0, 1_072.9, 0.079),
        ] {
            let e = around(&[(name, km)], 2_100.0, TWIN_BOOSTERS);
            let off = (e.damage_at_escape - damage, e.death_chance - chance);
            assert!(off.0.abs() < 0.1 && off.1.abs() < 0.001, "{name} at {km} km: {e:?}");
        }
        // 8 km at 1,230 m/s. The ship saw them come and was away 2.5 + 6.5 s after they started.
        let e = around(&[("Quad", 20.0)], 2_100.0, TWIN_BOOSTERS);
        assert!((e.attackers[0].from_s - 7.0).abs() < 0.01, "{e:?}");
        assert_eq!(e.seconds_to_safety, 9.0);
        let words = e.reason();
        assert!(words.contains("\"Quad\" 20.0 km with 4 x Cutting Laser, in reach after 7.0 s"), "{words}");
    }

    #[test]
    fn a_ship_that_stays_is_hit_until_it_is_gone_by_those_who_can_reach_it_by_then() {
        let arms = serde_json::from_str(ARMS).unwrap();
        let chance = |name, km, gone_s, hull_left| chance_to_die_by(gone_s, &ships(&[(name, km)]), &arms, hull_left);
        let staying = [5.0, 10.0, 15.0, 20.0, 25.0, 30.0].map(|gone_s| chance("Single", 3.0, gone_s, 2_100.0));
        assert!(staying.is_sorted() && staying[0] == 0.0 && staying[5] > 0.9, "{staying:?}");
        // 28 km at 1,230 m/s take 23.3 s.
        assert_eq!(chance("Quad", 40.0, 23.0, 1.0), 0.0);
        assert!(chance("Quad", 40.0, 33.0, 2_100.0) > 0.9);
        // Each player fires what does the most: two guns 1,800 points in 13 s, where a laser does some 1,200.
        assert_eq!(chance("Gunner", 3.0, 13.0, 1_800.0), 1.0);
        assert!(chance("Single", 3.0, 13.0, 1_800.0) < 0.1);
        assert_eq!(chance("Gunner", 3.0, 13.0, 1_810.0), 0.0);
    }

    #[test]
    fn a_slow_start_of_the_leap_is_a_risk_of_its_own() {
        // They would be too late for all but the slowest of 21 starts, by which time they have done enough.
        let e = around(&[("Quick Quad", 50.0)], 2_100.0, TWIN_BOOSTERS);
        assert!((e.death_chance - 1.0 / 21.0).abs() < 1e-9 && !e.must_leave(), "{e:?}");
        assert!(e.counts("Quick Quad") && e.damage_at_escape > 2_100.0, "{e:?}");
        assert!((e.seconds_to_safety - (2.5 + 15.8)).abs() < 1e-9, "{e:?}");
    }

    #[test]
    fn a_landing_holds_the_ship_for_seven_seconds() {
        assert_eq!([None, Some(20.0)].map(hold_left_s), [0.0, 0.0]);
        assert!((hold_left_s(Some(2.0)) - 5.1).abs() < 1e-9);
    }

    #[test]
    fn a_laser_does_what_the_logged_ones_did() {
        // One laser and two that fired as one, by the game's clock, each with the cadence it showed.
        for (seconds, lasers, hit_s, logged) in [
            (9.0, 1.0, 0.45, 678.0),
            (11.0, 1.0, 0.45, 897.0),
            (20.0, 1.0, 0.45, 1_968.0),
            (9.0, 2.0, 0.52, 1_406.0),
        ] {
            let off = lasers * laser_damage_by(seconds, hit_s) / logged - 1.0;
            assert!(off.abs() < 0.11, "{lasers} after {seconds} s: {:.0}% off", 100.0 * off);
        }
    }

    #[test]
    fn a_laser_may_be_crafted_to_hit_more_or_less_often() {
        let likely = Cadence(0.3, 0.4, 0.6).likely();
        assert!(likely.windows(2).all(|w| w[0] < w[1]) && likely[0] > 0.3 && likely[4] < 0.6, "{likely:?}");
        // Half of the triangle lies below 0.4268.
        assert!((likely[2] - (0.6 - 0.03_f64.sqrt())).abs() < 1e-9, "{likely:?}");

        let with = |laser_hit_s: &str| {
            let arms = ARMS.replacen('{', &format!("{{\"laser_hit_s\": {laser_hit_s},"), 1);
            let arms = serde_json::from_str(&arms).unwrap();
            let quad = ships(&[("Quad", 20.0)]);
            Exposure::new(&quad, &arms, 2_100.0, leap_out_mps(TWIN_BOOSTERS))
        };
        assert_eq!(with("[0.39, 0.45, 0.52]"), around(&[("Quad", 20.0)], 2_100.0, TWIN_BOOSTERS));
        let (quick, slow) = (with("[0.2, 0.21, 0.22]"), with("[0.8, 0.81, 0.82]"));
        assert!(quick.damage_at_escape > 2.0 * slow.damage_at_escape, "{quick:?} {slow:?}");
        assert!(quick.death_chance > slow.death_chance, "{quick:?} {slow:?}");
    }

    #[test]
    fn more_players_a_weaker_hull_or_a_slower_leap_make_the_ship_leave() {
        let one = around(&[("Single", 3.0)], 2_100.0, TWIN_BOOSTERS);
        assert!(one.death_chance > 0.01 && !one.must_leave(), "{one:?}");
        assert!(around(&[("Single", 3.0); 2], 2_100.0, TWIN_BOOSTERS).must_leave());
        assert!(around(&[("Single", 3.0)], 900.0, TWIN_BOOSTERS).must_leave());
        // Two plain boosters.
        let slower = around(&[("Single", 3.0)], 2_100.0, 2_000.0);
        assert!(slower.death_chance > 2.0 * one.death_chance, "{slower:?}");
    }

    #[test]
    fn linked_lasers_count_as_many_as_the_ship_has_or_may_have() {
        let near = |name| around(&[(name, 3.0)], 2_100.0, TWIN_BOOSTERS);
        let (single, quad, unknown) = (near("Single"), near("Quad"), near("Stranger"));
        assert!(quad.death_chance > 0.9, "{quad:?}");
        let words = quad.reason();
        assert!(words.starts_with("estimate only (no hit): if every player who could fire attacked now "), "{words}");
        assert!(words.contains("\"Quad\" 3.0 km with 4 x Cutting Laser)"), "{words}");
        assert!(!quad.attackers[0].weapon_assumed);
        // One unknown ship in ten has four, and its weapon is explicitly marked as assumed.
        let mixed = 0.1 * quad.death_chance + 0.9 * single.death_chance;
        assert!((unknown.death_chance - mixed).abs() < 1e-9, "{unknown:?}");
        assert_eq!(unknown.attackers[0].together, None);
        assert!(unknown.attackers[0].weapon_assumed);
        assert!(unknown.reason().contains("\"Stranger\" 3.0 km (assumed Cutting Laser)"), "{}", unknown.reason());
        let encoded = serde_json::to_value(&unknown).unwrap();
        assert!(encoded.get("could_fire").is_some() && encoded.get("attackers").is_none());
        assert!(encoded.get("expected_damage_if_attacked").is_some() && encoded.get("damage_at_escape").is_none());
        assert_eq!(encoded["could_fire"][0]["weapon_assumed"], true);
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
        assert!(bright.must_leave() && bright.death_chance < 0.5, "{bright:?}");
    }

    #[test]
    fn a_weapon_that_reaches_farther_counts_from_farther() {
        let far = around(&[("Gunner", 30.0)], 2_100.0, TWIN_BOOSTERS);
        assert_eq!((&*far.attackers[0].weapon, far.attackers[0].together), ("Long Gun", Some(2.0)));
        // 10 km to go at 4 km/s after 7.5 s, less 6 s of flight: two guns with two shots each.
        assert_eq!((far.seconds_to_safety, far.damage_at_escape), (10.0, 1_200.0));
        assert_eq!(far.death_chance, 0.0);
        // Near by it is still the stronger of the two.
        assert_eq!(around(&[("Gunner", 5.0)], 2_100.0, TWIN_BOOSTERS).attackers[0].weapon, "Long Gun");
    }

    /// Players at these places, in km from a ship at the origin that has 2,100 hull points left.
    fn company(players: &[(&str, Vec3)]) -> Company {
        let arms: Arms = serde_json::from_str(ARMS).unwrap();
        let ship = |(name, km): &(&str, Vec3)| NearbyShipSummary {
            position: Some(scale(*km, 1_000.0)),
            ..ships(&[(*name, norm(*km))]).remove(0)
        };
        let players: Vec<_> = players.iter().map(ship).collect();
        let danger = Exposure::new(&players, &arms, 2_100.0, leap_out_mps(TWIN_BOOSTERS));
        Company::new([0.0; 3], players, Arc::new(arms), &danger)
    }

    #[test]
    fn the_danger_at_another_place_is_that_of_a_ship_there() {
        let mut company = company(&[("Quad", [30.0, 0.0, 0.0]), ("Single", [0.0, 9.0, 0.0])]);
        let there = company.danger_at([10_000.0, 0.0, 0.0]);
        let expected = around(&[("Quad", 20.0), ("Single", 181f64.sqrt())], 2_100.0, TWIN_BOOSTERS);
        let (Exposure { attackers, .. }, Exposure { attackers: others, .. }) = (&there, &expected);
        assert_eq!(attackers.len(), others.len());
        assert!((there.death_chance - expected.death_chance).abs() < 1e-9, "{there:?} {expected:?}");
        // The game may not tell where someone is. They could be right there.
        for player in &mut company.players {
            player.position = None;
        }
        let there = company.danger_at([10_000.0, 0.0, 0.0]);
        let expected = around(&[("Quad", 20.0), ("Single", 0.0)], 2_100.0, TWIN_BOOSTERS);
        assert!((there.death_chance - expected.death_chance).abs() < 1e-9, "{there:?} {expected:?}");
    }

    #[test]
    fn the_ship_works_from_the_side_of_a_rock_where_players_are_no_danger() {
        // Four lasers in line hit from 12 km, and their Leap is slow.
        let rock = |km: Vec3| Sphere { center: scale(km, 1_000.0), radius: 500.0 };
        let beside = |player: Vec3, rock: &Sphere, wanted: Vec3| {
            company(&[("Quad", player)]).place_beside(rock, scale(wanted, 1_000.0), 2_000.0)
        };
        let (near, far) = (rock([5.0, 0.0, 0.0]), [7.5, 0.0, 0.0]);
        // They are little enough danger from 17 km on.
        let must_leave = |km: f64| around(&[("Quad", km)], 2_100.0, TWIN_BOOSTERS).must_leave();
        assert!(must_leave(16.0) && !must_leave(17.0));
        assert_eq!(beside([26.0, 0.0, 0.0], &near, far).unwrap(), [7_500.0, 0.0, 0.0], "as it wanted to");
        let place = beside([22.0, 0.0, 0.0], &near, far).unwrap();
        assert!(norm(sub(place, [2_500.0, 0.0, 0.0])) < 1.0, "{place:?} is not on the far side from them");
        let danger = beside([18.0, 0.0, 0.0], &near, far).unwrap_err();
        assert!(danger.must_leave() && (danger.attackers[0].distance_m - 15_500.0).abs() < 1.0, "{danger:?}");
        // Far enough from them, but the way there leads past them.
        let danger = beside([20.0, 10.0, 0.0], &rock([40.0, 0.0, 0.0]), [42.5, 0.0, 0.0]).unwrap_err();
        assert!(danger.must_leave() && danger.attackers[0].distance_m < 17_000.0, "{danger:?}");
    }

    #[test]
    fn the_danger_on_a_way_across_a_whole_system_is_known_at_once() {
        let began = std::time::Instant::now();
        let far = [1.4e12, 0.0, 0.0];
        assert!(!company(&[("Quad", [20.0, 30.0, 0.0])]).danger_up_to(far).must_leave());
        // The way leads right past this one.
        assert!(company(&[("Quad", [40.0, 5.0, 0.0])]).danger_up_to(far).must_leave());
        assert!(began.elapsed().as_secs_f64() < 1.0, "{:?}", began.elapsed());
    }

    #[test]
    fn directions_all_round_leave_no_wide_gap() {
        let ways: Vec<Vec3> = all_round().collect();
        assert!(ways.iter().all(|way| (norm(*way) - 1.0).abs() < 1e-9));
        for to in (0..500).map(|n| f64::from(n) * 0.7).map(|n| [n.sin(), (1.3 * n).cos(), (0.6 * n).sin()]) {
            let to = normalize(to).unwrap();
            let nearest = ways.iter().map(|way| norm(sub(*way, to))).fold(f64::INFINITY, f64::min);
            assert!(nearest < 0.5, "nothing within 29 degrees of {to:?}");
        }
    }

    #[test]
    fn the_nearest_player_is_left_behind_first() {
        let e = around(&[("Single", 9.0), ("Single", 3.0)], 2_100.0, TWIN_BOOSTERS);
        assert_eq!(e.attackers[0].distance_m, 3_000.0);
        // 9 km from the nearest at 4 km/s, and sqrt(144 - 81) km abeam of the other, after 7.5 s.
        assert!((e.seconds_to_safety - (7.5 + 9.0 / 4.0)).abs() < 1e-9, "{e:?}");
        let by = |t| laser_damage_by(t, 0.45);
        let expected = by(7.5 + 9.0 / 4.0) + by(7.5 + 63f64.sqrt() / 4.0);
        assert!((e.damage_at_escape - expected).abs() < 1e-9, "{e:?}");
    }

    #[test]
    fn arms_looks_up_pilot_id_first_and_falls_back_to_pilot_name() {
        let arms: Arms = serde_json::from_str(
            r#"{
              "pilots": {
                "42001": {"Cutting Laser": 4},
                "OldName": {"Cutting Laser": 1}
              },
              "leap_mps": {
                "42001": 1500.0,
                "OldName": 5000.0
              }
            }"#,
        )
        .unwrap();
        let renamed = NearbyShipSummary {
            pilot_id: Some(42001),
            name: "RenamedPilot".into(),
            ..ships(&[("RenamedPilot", 10.0)]).remove(0)
        };
        let legacy = NearbyShipSummary {
            pilot_id: Some(99999),
            name: "OldName".into(),
            ..ships(&[("OldName", 10.0)]).remove(0)
        };
        let renamed_shots = arms.shots(&renamed, 1.0);
        assert_eq!(renamed_shots.len(), 1);
        assert_eq!(renamed_shots[0].likeliest(), 4.0);
        assert_eq!(arms.comes_in_s(&NearbyShipSummary { distance_m: 15_000.0, ..renamed }), 2.0);

        let legacy_shots = arms.shots(&legacy, 1.0);
        assert_eq!(legacy_shots.len(), 1);
        assert_eq!(legacy_shots[0].likeliest(), 1.0);
        assert_eq!(arms.comes_in_s(&NearbyShipSummary { distance_m: 17_000.0, ..legacy }), 1.0);
    }

    #[test]
    fn raised_shield_non_aggressor_is_excluded_and_in_fight_only_leaves_probable_losses() {
        use crate::duel::DuelPolicy;
        use crate::shields::{ShieldState, TargetShieldReading};

        let arms: Arms = serde_json::from_str(ARMS).unwrap();
        let raised = TargetShieldReading {
            state: ShieldState::Raised,
            read_ms: Some(1_000),
            age_s: Some(1.0),
            power_until_ms: None,
            power_left_s: None,
        };
        let lowered = TargetShieldReading { state: ShieldState::Lowered, ..raised.clone() };

        // 1. A non-attacking player with a fresh raised shield cannot fire or chase before a cast.
        let mut quad = ships(&[("Quad", 10.0)]).remove(0);
        quad.target_shield = Some(raised.clone());
        let exp_shielded = Exposure::new(std::slice::from_ref(&quad), &arms, 2_100.0, leap_out_mps(TWIN_BOOSTERS));
        assert!(exp_shielded.attackers.is_empty() && !exp_shielded.must_leave(), "{exp_shielded:?}");
        assert_eq!(arms.first_comes_in_s(std::slice::from_ref(&quad), [0.0; 3], [0.0; 3]), f64::INFINITY);

        // Once the same ship locks/attacks us, or lowers its shield, it counts immediately.
        let mut quad_locking = quad.clone();
        quad_locking.targeting_me = true;
        assert!(Exposure::new(&[quad_locking], &arms, 2_100.0, leap_out_mps(TWIN_BOOSTERS)).must_leave());
        let mut quad_lowered = quad.clone();
        quad_lowered.target_shield = Some(lowered.clone());
        assert!(Exposure::new(&[quad_lowered], &arms, 2_100.0, leap_out_mps(TWIN_BOOSTERS)).must_leave());

        // 2. Stronger::among respects PROBABLE_LOSS (0.50) during an active fight and skips raised shields.
        let policy: DuelPolicy = serde_json::from_str(
            r#"{
                "schema": "ghost.duel_policy.v1",
                "valid_until_utc": "2099-01-01T00:00:00Z",
                "us_hull_hp": 5000.0,
                "ships": {
                    "Moderate": {"pilot": "Moderate", "loss_as_flown": 0.35},
                    "Dangerous": {"pilot": "Dangerous", "loss_as_flown": 0.65}
                }
            }"#,
        )
        .unwrap();
        let moderate = NearbyShipSummary {
            ball_id: "b-mod".into(),
            name: "Moderate".into(),
            ship_name: "Moderate".into(),
            distance_m: 35_000.0,
            ..Default::default()
        };
        let dangerous = NearbyShipSummary {
            ball_id: "b-dan".into(),
            name: "Dangerous".into(),
            ship_name: "Dangerous".into(),
            distance_m: 40_000.0,
            ..Default::default()
        };
        let mut dangerous_shielded = dangerous.clone();
        dangerous_shielded.target_shield = Some(raised);

        let peace = SafetyLimits { duel_policy: Some(Arc::new(policy.clone())), ..SafetyLimits::default() };
        let fight = SafetyLimits { in_fight: true, ..peace.clone() };

        // Outside a fight: 35% loss > 10% leave_on_sight_above -> leaves.
        assert_eq!(Stronger::among(std::slice::from_ref(&moderate), &peace).len(), 1);
        // Inside a fight: 35% loss <= 50% -> stays in the fight!
        assert!(Stronger::among(std::slice::from_ref(&moderate), &fight).is_empty());
        // Inside a fight: 65% loss > 50% ("would probably beat us") -> leaves!
        assert_eq!(Stronger::among(std::slice::from_ref(&dangerous), &fight).len(), 1);
        // Even a 65% stronger ship with a fresh raised shield (and not attacking) does not force retreat.
        assert!(Stronger::among(&[dangerous_shielded], &fight).is_empty());
    }

    #[test]
    fn railgun_dodge_cutoff_reduces_exposure_beyond_cutoff_while_keeping_shielded_and_close_in_full() {
        let arms: Arms = serde_json::from_str(
            r#"{
                "pilots": {"Sniper": {"Railgun": 4}},
                "weapons": {
                    "Railgun": {
                        "range_m": 45000,
                        "speed_mps": 8000,
                        "damage_by_s": [600,600,600,600,1200,1200,1200,1200,1800,1800,1800,1800,2400,2400,2400,2400,2400,3000]
                    }
                }
            }"#,
        )
        .unwrap();
        let sniper_359 = ships(&[("Sniper", 35.916)]);
        let sniper_10 = ships(&[("Sniper", 10.0)]);
        let hull_left = 5_676.7;
        let leap_mps = 2_461.5;

        // Without dodge profile: 19% death chance unshielded (4/21 slow Leap starts take 7,200 dmg),
        // and 100% death chance while dropping shield (9,600 dmg over 21.3 s).
        let raw = Exposure::with_dodge(&sniper_359, &arms, hull_left, leap_mps, 0.0, None);
        assert!((raw.death_chance - 4.0 / 21.0).abs() < 1e-6, "{raw:?}");

        // Moving ship beyond cutoff (110.5 m/s, tau 8.54 s, r 27.06 m -> cutoff 20.0 km): 0% death chance!
        let moving = DodgeProfile { max_speed_mps: 110.5, tau_s: 8.54, radius_m: 27.06, speed_mps: 100.0, held_still: false };
        let exp_moving = Exposure::with_dodge(&sniper_359, &arms, hull_left, leap_mps, 0.0, Some(moving));
        assert_eq!(exp_moving.death_chance, 0.0);
        assert_eq!(exp_moving.damage_at_escape, 0.0);

        // Starting from rest beyond cutoff (110.5 m/s): clears in 3.0 s (+1 s react = 4.0 s < 4.49 s slug flight) -> 0%!
        let parked_fast = DodgeProfile { speed_mps: 0.0, ..moving };
        let exp_rest_fast = Exposure::with_dodge(&sniper_359, &arms, hull_left, leap_mps, 0.0, Some(parked_fast));
        assert_eq!(exp_rest_fast.death_chance, 0.0);
        assert_eq!(exp_rest_fast.damage_at_escape, 0.0);

        // Starting from rest at 45 m/s (Thrusters off, cutoff 32.1 km): clears in 4.86 s (+1 s = 5.86 s) -> 1 volley (2,400) -> 0%!
        let parked_slow = DodgeProfile { max_speed_mps: 45.0, tau_s: 8.54, radius_m: 27.06, speed_mps: 0.0, held_still: false };
        let exp_rest_slow = Exposure::with_dodge(&sniper_359, &arms, hull_left, leap_mps, 0.0, Some(parked_slow));
        assert_eq!(exp_rest_slow.death_chance, 0.0);
        assert!((exp_rest_slow.damage_at_escape - 2_400.0).abs() < 1.0, "{exp_rest_slow:?}");

        // Behind raised Displacement Shield (held_still, busy_s = 0): stays counted in full (cannot dodge).
        let shielded = DodgeProfile { speed_mps: 0.0, held_still: true, ..moving };
        let exp_shielded = Exposure::with_dodge(&sniper_359, &arms, hull_left, leap_mps, 0.0, Some(shielded));
        assert!((exp_shielded.death_chance - raw.death_chance).abs() < 1e-6, "{exp_shielded:?}");

        // Inside cutoff (10 km < 20.0 km): even moving ship stays counted in full!
        let exp_close = Exposure::with_dodge(&sniper_10, &arms, hull_left, leap_mps, 0.0, Some(moving));
        let exp_close_raw = Exposure::with_dodge(&sniper_10, &arms, hull_left, leap_mps, 0.0, None);
        assert!((exp_close.death_chance - exp_close_raw.death_chance).abs() < 1e-6);

        // Dropping our own shield (busy_s = 11.1 s) beside a freshly raised-shield Railgun sniper at 35.9 km:
        // sniper must drop their own shield first (+8.0 s) plus 4.49 s slug flight -> at most 1 volley (2,400 dmg) -> 0%!
        use crate::shields::{ShieldState, TargetShieldReading};
        let mut sniper_shielded = sniper_359.clone();
        sniper_shielded[0].target_shield = Some(TargetShieldReading {
            state: ShieldState::Raised,
            age_s: Some(1.5),
            power_left_s: Some(3_600.0),
            read_ms: Some(1_000),
            power_until_ms: Some(3_601_000),
        });
        let exp_drop_vs_shielded =
            Exposure::with_dodge(&sniper_shielded, &arms, hull_left, leap_mps, 11.1, Some(shielded));
        assert_eq!(exp_drop_vs_shielded.death_chance, 0.0, "{exp_drop_vs_shielded:?}");
        assert!(exp_drop_vs_shielded.damage_at_escape <= 2_400.0, "{exp_drop_vs_shielded:?}");
    }

    #[test]
    fn arms_identifies_unarmed_pilots_by_empty_map_or_unarmed_list_while_armed_wins() {
        let arms: Arms = serde_json::from_str(
            r#"{
                "pilots": {
                    "42001": {},
                    "42002": {"Cutting Laser": 1},
                    "EmptyByName": {}
                },
                "unarmed": ["42002", "42003", "ListedByName"]
            }"#,
        )
        .unwrap();

        let mk = |name: &str, pilot_id: Option<u64>| NearbyShipSummary {
            pilot_id,
            name: name.into(),
            ..NearbyShipSummary::default()
        };
        assert!(arms.is_unarmed(&mk("Any", Some(42001))));
        assert!(arms.is_unarmed(&mk("EmptyByName", None)));
        assert!(arms.is_unarmed(&mk("Any", Some(42003))));
        assert!(arms.is_unarmed(&mk("ListedByName", None)));
        // An explicit armed entry in `pilots` overrides a stale entry in `unarmed`.
        assert!(!arms.is_unarmed(&mk("ArmedPilot", Some(42002))));
        // An unlisted pilot is NOT considered unarmed.
        assert!(!arms.is_unarmed(&mk("Stranger", Some(99999))));
    }

    #[test]
    fn parked_group_odds_heat_and_explicit_limit_decide_must_leave() {
        let arms: Arms = serde_json::from_str(
            r#"{
                "pilots": {
                    "B1": {"Cutting Laser": 1},
                    "B2": {"Cutting Laser": 1},
                    "B3": {"Cutting Laser": 1},
                    "B4": {"Cutting Laser": 1},
                    "B5": {"Cutting Laser": 1}
                }
            }"#,
        )
        .unwrap();
        let goal = [65_000.0, 0.0, 0.0];
        let players: Vec<NearbyShipSummary> = [("B1", 2.0), ("B2", 5.0), ("B3", 8.0), ("B4", 11.0), ("B5", 17.0)]
            .into_iter()
            .map(|(name, km)| NearbyShipSummary {
                ball_id: format!("id-{name}"),
                name: name.into(),
                distance_m: km * 1_000.0,
                speed_mps: 0.0,
                speed_known: true,
                position: Some([goal[0] + km * 1_000.0, 0.0, 0.0]),
                ..NearbyShipSummary::default()
            })
            .collect();

        // All five firing at once gives a materially higher death chance than parked quiet odds.
        let all_attack = Exposure::new(&players, &arms, 4_900.0, leap_out_mps(TWIN_BOOSTERS));
        let parked = Exposure::with_odds(&players, &arms, 4_900.0, leap_out_mps(TWIN_BOOSTERS), 0.0, None, |_| {
            PARKED_OPEN_FIRE_CHANCE
        });
        assert!(parked.death_chance < all_attack.death_chance, "{parked:?} vs {all_attack:?}");
        assert!(parked.death_chance > 0.0, "estimate must remain positive: {parked:?}");
        assert!(!parked.has_active_threat);
        assert!(!parked.must_leave(), "{parked:?}");

        // Even if death_chance exceeds default MAX_DEATH_CHANCE, heat harm larger than it holds the flight.
        let hot_hold = parked
            .clone()
            .with_max_death_chance(0.0)
            .with_heat_death_chance(0.50);
        assert!(!hot_hold.must_leave(), "larger heat harm must keep ship from fleeing: {hot_hold:?}");

        // An explicit mission max_death_chance below the estimate overrides heat harm and turns back.
        let mission_override = hot_hold.with_explicit_max_death_chance(true);
        assert!(mission_override.must_leave(), "explicit max_death_chance must win: {mission_override:?}");

        // An out-of-reach 6th player (120 km away) with fire_chance = 1.0 must not set has_active_threat.
        let mut with_distant = players.clone();
        with_distant.push(NearbyShipSummary {
            ball_id: "id-far".into(),
            name: "FarStranger".into(),
            distance_m: 120_000.0,
            ..NearbyShipSummary::default()
        });
        let parked_with_distant = Exposure::with_odds(
            &with_distant,
            &arms,
            4_900.0,
            leap_out_mps(TWIN_BOOSTERS),
            0.0,
            None,
            |p| if p.ball_id == "id-far" { 1.0 } else { PARKED_OPEN_FIRE_CHANCE },
        );
        assert!(!parked_with_distant.has_active_threat, "distant player must not set has_active_threat: {parked_with_distant:?}");

        // Company carries per-player fire chances and heat/limit flags to the goal.
        let fire_chances: HashMap<String, f64> =
            players.iter().map(|p| (p.ball_id.clone(), PARKED_OPEN_FIRE_CHANCE)).collect();
        let company = Company::new([0.0; 3], players, Arc::new(arms), &parked)
            .with_fire_chances(fire_chances);
        let at_goal = company.danger_at(goal);
        assert!(!at_goal.must_leave(), "{at_goal:?}");
        assert!(!company.danger_up_to(goal).must_leave());
    }
}

//! What the raiders around the ship could do to it before it got away, if they all attacked now.
//!
//! A raider's shot lands at once, so the ship cannot evade it, but many miss, and more of them from farther away. In
//! eight days of logs, Cairds hit with all 16 shots from within 8 km, with 19 of 121 from 12 to 60 km and with none of 26
//! from beyond. Frail Mycenas hit only from beside the ship, and Wrights from farthest away. A hit does between half
//! and one and a half times the usual damage of its kind.
//!
//! So [`Raid`] goes through the shots that they would fire until the ship is gone, and works out the chance of each
//! number of hull points that it may have left. It does so for five equally likely cases, from guns weaker than they look
//! to stronger ones. The less was seen of a kind, the farther apart these lie.
//!
//! Their guns still hit the ship after a Leap, so it gets away from them by cast.

use crate::exec::repair::{RUN_HP, RUN_S};
use crate::group_fire::MAX_DEATH_CHANCE;
use crate::safety::{LONGEST_BEAM_M, NearbyShipSummary};
use serde::Serialize;

/// From a raider's first shot until a cast has taken the ship away: 43 to 48 s in five escapes.
const CAST_AWAY_S: f64 = 48.0;
/// By when a run of the repair unit has to end. The transit of the cast cuts it off, and while the cast forms, the
/// reactor hardly charges the capacitor for another one.
const REPAIRS_UNTIL_S: f64 = 40.0;
/// How fast raiders who attack come nearer: 40 to 90 m/s.
const APPROACH_MPS: f64 = 60.0;
/// Step of the hull points that the ship may have left.
const STEP_HP: f64 = 10.0;
/// The middles of five equal shares of all cases, in standard deviations.
const CASES: [f64; 5] = [-1.28, -0.52, 0.0, 0.52, 1.28];
/// The same for the damage of a hit, as shares of the usual one.
const HITS: [f64; 5] = [0.6, 0.8, 1.0, 1.2, 1.4];

/// The gun of a kind of raider, by what the game told of its shots.
struct Gun {
    /// How many shots were seen, and how many of them hit.
    shots: f64,
    hits: f64,
    /// Hull points that a usual hit takes.
    hit_hp: f64,
    /// Seconds between two shots.
    every_s: f64,
    /// From how far away every second shot hits.
    half_m: f64,
}

impl Gun {
    fn of(kind: &str) -> Self {
        let (shots, hits, hit_hp, every_s, half_m) = match kind {
            "Frail Mycena" => (389.0, 85.0, 28.0, 8.7, 1_900.0),
            "Caird" => (328.0, 83.0, 30.0, 7.3, 11_200.0),
            "Ostler" => (72.0, 9.0, 44.0, 6.0, 16_700.0),
            "Luthier" => (36.0, 11.0, 37.0, 6.6, 9_900.0),
            "Shambler" => (48.0, 13.0, 107.0, 10.0, 9_600.0),
            "Watcher" => (20.0, 1.0, 125.0, 12.0, 6_100.0),
            "Wright" => (9.0, 9.0, 48.0, 5.0, 56_000.0),
            "Silphid Guard" => (8.0, 8.0, 260.0, 2.1, 10_000.0),
            // The middle of these, and a wide guess.
            _ => (0.0, 0.0, 47.0, 7.0, 10_000.0),
        };
        Self { shots, hits, hit_hp, every_s, half_m }
    }

    /// The chance that a shot from this far away hits, and the damage of a usual hit, in one of the [`CASES`].
    fn at(&self, distance_m: f64, case: f64) -> (f64, f64) {
        let half_m = self.half_m * doubt(self.shots / 5.0).powf(case);
        (1.0 / (1.0 + (distance_m / half_m).powi(2)), self.hit_hp * doubt(11.0 * self.hits).powf(case))
    }
}

/// By what factor a guess may be wrong after so much was seen: 2.7 after nothing, 1.1 after 500 shots or 10 hits.
fn doubt(seen: f64) -> f64 {
    (1.0 + seen).sqrt().recip().exp()
}

/// The hull that raiders would shoot at.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Hull {
    pub points_left: f64,
    /// Hull points of the whole ship.
    pub points: f64,
    /// Seconds until a run of the ship's repair unit could have given it points back.
    pub repaired_in_s: Option<f64>,
}

/// A shot of a raider: when, its chance to hit, and the damage of a usual hit.
struct Shot {
    at_s: f64,
    hits: f64,
    hit_hp: f64,
}

/// The shots that `raider` could fire until the ship is gone, in one of the [`CASES`].
fn shots(raider: &NearbyShipSummary, case: f64) -> impl Iterator<Item = Shot> {
    let (gun, from_m) = (Gun::of(&raider.type_name), raider.distance_m);
    (0..(CAST_AWAY_S / gun.every_s).ceil() as u32).map(move |shot| {
        let at_s = f64::from(shot) * gun.every_s;
        let (hits, hit_hp) = gun.at((from_m - APPROACH_MPS * at_s).max(0.0), case);
        Shot { at_s, hits, hit_hp }
    })
}

/// Hull points that these shots take on average.
fn expected(shots: impl Iterator<Item = Shot>) -> f64 {
    shots.map(|shot| shot.hits * shot.hit_hp).sum()
}

/// The chance that `raiders` leave the ship no hull points before it is gone, in one of the [`CASES`].
fn death_chance(raiders: &[NearbyShipSummary], hull: Hull, case: f64) -> f64 {
    let steps = |points: f64| (points / STEP_HP).ceil().max(0.0) as usize;
    // The chance of each number of steps of hull points left. With none left the ship is gone.
    let mut chances = vec![0.0; steps(hull.points.max(hull.points_left)) + 1];
    chances[steps(hull.points_left)] = 1.0;
    let repairs = hull.repaired_in_s.into_iter().flat_map(|first_s| [first_s, first_s + RUN_S]);
    let repairs = repairs.filter(|ends_s| *ends_s < REPAIRS_UNTIL_S).map(|ends_s| (ends_s, vec![(1.0, -RUN_HP)]));
    let shots = raiders.iter().flat_map(|raider| shots(raider, case)).map(|Shot { at_s, hits, hit_hp }| {
        let hit = HITS.iter().map(|share| (hits / HITS.len() as f64, share * hit_hp));
        (at_s, hit.chain([(1.0 - hits, 0.0)]).collect())
    });
    let mut changes: Vec<(f64, Vec<(f64, f64)>)> = shots.chain(repairs).collect();
    changes.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (_, takes) in changes {
        chances = after(&chances, &takes);
    }
    chances[0]
}

/// The chances after something that takes so many hull points, each number with a chance of its own.
fn after(chances: &[f64], takes: &[(f64, f64)]) -> Vec<f64> {
    let mut next = vec![0.0; chances.len()];
    next[0] = chances[0];
    for (chance, points) in takes {
        let steps = (points / STEP_HP).round() as i64;
        for (left, before) in (1..).zip(&chances[1..]) {
            next[(left - steps).clamp(0, chances.len() as i64 - 1) as usize] += chance * before;
        }
    }
    next
}

/// Whether a ship of the game leaves ours alone as long as no laser touches one of its kind. Silphids hovered beside
/// ships for hours, and their Guard opened fire 30 s after a laser had hit one of them.
fn is_peaceful(ship: &NearbyShipSummary) -> bool {
    ship.type_name.starts_with("Silphid") && !ship.attacking_me && !ship.targeting_me
}

/// What a pilot has to know of the ships of the game around: which of them could destroy the ship, and which could be
/// provoked by a laser.
pub(crate) fn warnings(npcs: &[NearbyShipSummary], hull: Hull) -> Vec<String> {
    let raid = Raid::new(npcs.iter().cloned(), hull);
    let silphids = listed(npcs.iter().filter(|ship| is_peaceful(ship) && ship.distance_m < LONGEST_BEAM_M));
    let provoked = format!(
        "{silphids} leave a ship alone until a laser touches one of them, but then a Silphid Guard took 2,100 hull \
         points in 15 s. A `harvest` step keeps its beam off them, a raw `start_mining` call does not"
    );
    let raid = raid.must_leave().then(|| raid.reason());
    raid.into_iter().chain((!silphids.is_empty()).then_some(provoked)).collect()
}

/// Ships and their distances, for a text.
fn listed<'a>(ships: impl Iterator<Item = &'a NearbyShipSummary>) -> String {
    let ships = ships.map(|ship| format!("\"{}\" {:.1} km", ship.label(), ship.distance_m / 1000.0));
    ships.collect::<Vec<_>>().join("; ")
}

/// What the raiders around the ship could do to it before a cast got it away, if they all attacked now. Silphids that
/// leave it alone are none.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Raid {
    /// Those who would do a point of damage or more on average, nearest first.
    pub raiders: Vec<NearbyShipSummary>,
    /// Hull points that they would take together on average.
    pub damage: f64,
    pub hull_left: f64,
    pub death_chance: f64,
}

impl Raid {
    pub fn new(raiders: impl Iterator<Item = NearbyShipSummary>, hull: Hull) -> Self {
        let mean = |of: &dyn Fn(f64) -> f64| CASES.into_iter().map(of).sum::<f64>() / CASES.len() as f64;
        let damage_by = |raider: &NearbyShipSummary| mean(&|case| expected(shots(raider, case)));
        let mut raiders: Vec<_> = raiders.filter(|raider| !is_peaceful(raider) && damage_by(raider) >= 1.0).collect();
        raiders.sort_by(|a, b| a.distance_m.total_cmp(&b.distance_m));
        let death_chance = if raiders.is_empty() { 0.0 } else { mean(&|case| death_chance(&raiders, hull, case)) };
        Self { damage: raiders.iter().map(damage_by).sum(), death_chance, hull_left: hull.points_left, raiders }
    }

    pub fn must_leave(&self) -> bool {
        self.death_chance > MAX_DEATH_CHANCE
    }

    /// The numbers in words, for a refusal.
    pub fn reason(&self) -> String {
        format!(
            "if every raider attacked now ({}), the ship would take some {:.0} damage on {:.0} hull points in the {CAST_AWAY_S:.0} s until a cast has taken it away ({:.0}% chance of dying)",
            listed(self.raiders.iter()),
            self.damage,
            self.hull_left,
            100.0 * self.death_chance,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safety::{SafetyLimits, snapshot_from_values};
    use serde_json::json;

    fn raiders(raiders: &[(&str, f64)]) -> Vec<NearbyShipSummary> {
        let raider = |(kind, km): &(&str, f64)| NearbyShipSummary {
            type_name: (*kind).to_owned(),
            npc: true,
            distance_m: km * 1_000.0,
            ..NearbyShipSummary::default()
        };
        raiders.iter().map(raider).collect()
    }

    /// What these raiders could do to a whole ship with so many hull points and no repair unit.
    fn raid(kinds: &[(&str, f64)], points: f64) -> Raid {
        Raid::new(raiders(kinds).into_iter(), Hull { points_left: points, points, repaired_in_s: None })
    }

    /// The fight that cost the most in eight days of logs: 1,535 hull points in 48 s.
    const WORST: [(&str, f64); 5] =
        [("Luthier", 0.4), ("Shambler", 2.0), ("Caird", 4.0), ("Caird", 5.0), ("Shambler", 7.0)];
    /// Those beside whom a drill came to rest. They took 901 hull points in 46 s, of 3,850.
    const AT_THE_DRILL: [(&str, f64); 7] = [
        ("Shambler", 22.4),
        ("Luthier", 23.1),
        ("Wright", 24.0),
        ("Shambler", 24.4),
        ("Caird", 25.4),
        ("Shambler", 29.3),
        ("Watcher", 31.0),
    ];

    #[test]
    fn raiders_are_expected_to_do_what_they_did_in_the_logs() {
        // Some shots of the second fight were still to come when the ship was gone.
        for (kinds, took) in [(&WORST[..], 1_535.0), (&AT_THE_DRILL[..], 901.0)] {
            let expected = raid(kinds, 3_850.0).damage;
            assert!((0.85..1.15).contains(&(expected / took)), "{expected:.0} for {took}");
        }
    }

    #[test]
    fn a_ship_stays_beside_raiders_who_could_not_kill_it_and_leaves_when_its_hull_is_down() {
        let chance = |kinds: &[(&str, f64)], points| (100.0 * raid(kinds, points).death_chance).round();
        let chances = |kinds: &[(&str, f64)]| [3_850.0, 2_100.0, 1_000.0, 500.0].map(|points| chance(kinds, points));
        assert_eq!([chances(&AT_THE_DRILL), chances(&WORST)], [[0.0, 0.0, 25.0, 77.0], [0.0, 1.0, 100.0, 100.0]]);
        // Twice as many are more than twice as deadly.
        let twice: Vec<_> = AT_THE_DRILL.iter().chain(&AT_THE_DRILL).copied().collect();
        assert_eq!(chance(&twice, 2_100.0), 21.0);
        // The most beside whom a ship with 2,100 points stays, and how near four Shamblers may come.
        let leaves = |kind, km, number| raid(&vec![(kind, km); number], 2_100.0).must_leave();
        for (kind, km, most) in
            [("Frail Mycena", 0.0, 11), ("Shambler", 0.0, 3), ("Shambler", 7.0, 3), ("Shambler", 8.0, 4)]
        {
            assert_eq!([most, most + 1].map(|number| leaves(kind, km, number)), [false, true], "{kind} from {km} km");
        }
    }

    #[test]
    fn a_shot_misses_more_often_from_farther_away_and_from_a_smaller_gun() {
        let damage = |kind, km| raid(&[(kind, km)], 2_100.0).damage.round();
        let from = [0.0, 5.0, 10.0, 20.0, 40.0, 80.0];
        assert_eq!(from.map(|km| damage("Caird", km)), [210.0, 189.0, 131.0, 56.0, 17.0, 4.0]);
        let kinds = ["Frail Mycena", "Caird", "Wright", "Mycena"];
        assert_eq!(kinds.map(|kind| damage(kind, 20.0)), [2.0, 56.0, 420.0, 254.0]);
        // Who would not do a point of damage is no raider to count.
        assert!(raid(&[("Frail Mycena", 60.0), ("Shambler", 600.0)], 100.0).raiders.is_empty());
    }

    #[test]
    fn the_less_was_seen_of_a_kind_the_wider_is_the_guess() {
        let factors = [0.0, 1.0, 10.0, 100.0].map(|seen| (100.0 * doubt(seen)).round() / 100.0);
        assert_eq!(factors, [2.72, 2.03, 1.35, 1.1]);
        // Hardly less damage is expected of a pack that nobody knows, but it is far more likely to kill.
        let packs = [("Shambler", 4.0), ("Mycena", 0.0)].map(|raider| raid(&[raider; 3], 2_100.0));
        let found = packs.map(|raid| (raid.damage.round(), (100.0 * raid.death_chance).round()));
        assert_eq!(found, [(1_467.0, 0.0), (1_412.0, 20.0)]);
    }

    #[test]
    fn a_run_of_the_repair_unit_gives_points_back_when_it_ends_in_time() {
        let chance = |repaired_in_s| {
            let hull = Hull { points_left: 800.0, points: 3_850.0, repaired_in_s };
            (100.0 * Raid::new(raiders(&AT_THE_DRILL).into_iter(), hull).death_chance).round()
        };
        assert_eq!([None, Some(39.0), Some(30.0), Some(14.0)].map(chance), [44.0, 26.0, 22.0, 6.0]);
        // A whole hull takes no points, so there only the second run counts.
        let chance = |points| {
            let hull = Hull { points_left: 500.0, points, repaired_in_s: Some(-1.0) };
            (100.0 * Raid::new(raiders(&AT_THE_DRILL).into_iter(), hull).death_chance).round()
        };
        assert_eq!([3_850.0, 500.0].map(chance), [19.0, 54.0]);
    }

    #[test]
    fn a_run_of_the_repair_unit_waits_for_its_charge() {
        let none = json!({});
        for (charge_mj, has_repair_unit, chance) in
            [(250.0, true, 6.0), (170.0, true, 22.0), (0.0, true, 44.0), (250.0, false, 44.0)]
        {
            let mut vitals = json!({"hull_hp": 3_850.0, "hull_damage": 3_050.0, "capacitor_capacity": 250.0});
            vitals["capacitor"] = json!(charge_mj);
            let limits = SafetyLimits { has_repair_unit, ..SafetyLimits::default() };
            let snap = snapshot_from_values(&none, &none, &none, &vitals, &none, &limits);
            let raid = snap.raid_by(raiders(&AT_THE_DRILL).into_iter(), &limits);
            assert_eq!((100.0 * raid.death_chance).round(), chance, "{charge_mj} MJ, {has_repair_unit}");
        }
    }

    #[test]
    fn silphids_count_only_once_one_of_them_was_provoked() {
        let guards = [("Silphid Guard", 0.1); 3];
        for nobody in [raid(&[], 0.0), raid(&guards, 0.0)] {
            assert!(!nobody.must_leave() && nobody.raiders.is_empty(), "{nobody:?}");
        }
        for (attacking_me, targeting_me) in [(true, false), (false, true)] {
            let guard = NearbyShipSummary { attacking_me, targeting_me, ..raiders(&guards)[0].clone() };
            let hull = Hull { points_left: 3_850.0, points: 3_850.0, repaired_in_s: None };
            // It took 2,100 hull points in 15 s.
            let raid = Raid::new([guard].into_iter(), hull);
            assert!(raid.must_leave() && raid.damage > 5_000.0, "{raid:?}");
        }
    }

    #[test]
    fn the_reason_tells_who_how_much_and_how_likely() {
        let reason = raid(&[("Shambler", 7.0), ("Frail Mycena", 0.8)], 600.0).reason();
        let told = "if every raider attacked now (\"Frail Mycena\" 0.8 km; \"Shambler\" 7.0 km), the ship would take some 554 \
                    damage on 600 hull points in the 48 s until a cast has taken it away (41% chance of dying)";
        assert_eq!(reason, told);
    }

    #[test]
    fn a_pilot_is_warned_of_raiders_who_could_destroy_the_ship_and_of_silphids_that_a_laser_could_reach() {
        let hull = Hull { points_left: 900.0, points: 2_100.0, repaired_in_s: None };
        let warned = |npcs: &[(&str, f64)]| warnings(&raiders(npcs), hull);
        assert!(warned(&[("Frail Mycena", 3.0), ("Silphid", 15.1)]).is_empty());
        let silphids = [("Silphid Guard", 0.126), ("Silphid", 14.0)];
        let raiders = [("Shambler", 1.0), ("Watcher", 1.5), ("Shambler", 2.0)];
        assert_eq!((warned(&silphids).len(), warned(&raiders).len()), (1, 1));
        let told = warned(&[&silphids[..], &raiders[..]].concat());
        assert_eq!(told.len(), 2, "{told:?}");
        let raiders = "if every raider attacked now (\"Shambler\" 1.0 km; \"Watcher\" 1.5 km; \"Shambler\" 2.0 km), ";
        assert!(told[0].starts_with(raiders), "{told:?}");
        let silphids = "\"Silphid Guard\" 0.1 km; \"Silphid\" 14.0 km leave a ship alone until a laser touches one ";
        assert!(told[1].starts_with(silphids), "{told:?}");
    }
}

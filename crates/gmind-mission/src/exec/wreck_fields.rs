//! Which field of wrecks a round goes to next when its mission does not name any lookouts.
//!
//! About once an hour the game puts out new wrecks in all fields of a system. Of 1,128 wrecks in one system nine in ten
//! stood where an earlier one had been, at one of the 14 to 24 places of their field, and all fields had the same odds of
//! Feral Data. So a round goes where it finds the most wrecks a minute: it lands beside one of the known places, scans
//! toward the others and loots what is in reach of the Leap, nearest first.

use crate::exec::nav::safe_unit_toward;
use crate::exec::wreck::{DEFAULT_LOOT_STANDOFF_M, scan_aims};
use crate::step::WreckLookout;
use ghost_world::atlas::{WreckField, WreckVisit};
use ghost_world::shapes::{Vec3, add, norm, scale, sub};
use std::path::{Path, PathBuf};

/// How long things take on a round, as means of those flown. A cast: from the last loot until the ship can scan or loot
/// where it has landed. A leg to the next place with wrecks: so much for each, and so much for each metre.
const CAST_S: f64 = 62.0;
const LEG_S: f64 = 24.0;
pub(crate) const LEG_S_PER_M: f64 = 0.17e-3;
/// How much longer such a leg takes when something stands in its way: the mean of 125 flights.
pub(crate) const SHUT_S: f64 = 40.0;
pub(crate) const LOOT_S: f64 = 6.0;
const SCAN_S: f64 = 7.3;
/// A field with fewer known places probably has more, as all that were seen often do. So the ship looks for wrecks on
/// all sides of it too, with scans aimed this far from the landing.
const PLACES_OF_A_FIELD: usize = 14;
const ALL_AROUND_M: f64 = 100_000.0;

/// The file with the wreck fields that others know of. It has the form of an atlas and lies beside the ship's own.
pub fn wreck_table_beside(atlas: &Path) -> PathBuf {
    atlas.with_file_name("wreck-fields.json")
}

/// A lookout ahead, and what the ship should find there.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Ahead {
    pub(crate) lookout: WreckLookout,
    /// How many wrecks it loots there, and how many a minute. Both are 0 for a lookout that the mission names.
    pub(crate) wrecks: f64,
    pub(crate) per_min: f64,
}

/// The fields that the ship has seen `own`, together with those of a `table`. The round under way is done with those that
/// it has been to on its `visits`. In a system where none is known, the ship looks for one from where it is `here`.
pub(crate) fn known_fields(
    own: &[WreckField],
    table: &[WreckField],
    visits: &[WreckVisit],
    here: Vec3,
) -> Vec<WreckField> {
    let mut fields = table.to_vec();
    for seen in own {
        match fields.iter_mut().find(|field| seen.places.iter().any(|&place| field.is_at(place))) {
            Some(field) => field.count_with(seen),
            None => fields.push(seen.clone()),
        }
    }
    if fields.is_empty() {
        fields.push(WreckField { places: vec![here], wrecks: 1.0, exchanges: 1.0, ..WreckField::default() });
    }
    for visit in visits {
        for field in fields.iter_mut().filter(|field| field.is_at(visit.at)) {
            field.emptied_ms = field.emptied_ms.max(visit.at_ms);
        }
    }
    fields
}

/// Where to go from `here`, the best first. `renewed` tells the chance that a field which a ship emptied at a time (Unix
/// ms) has new wrecks.
pub(crate) fn fields_ahead(
    fields: &[WreckField],
    here: Vec3,
    renewed: impl Fn(u64) -> f64,
    cast_over_m: f64,
) -> Vec<Ahead> {
    let landing = |field: &WreckField| best_landing(field, renewed(field.emptied_ms), here, cast_over_m);
    let mut ahead: Vec<_> = fields.iter().filter_map(landing).collect();
    ahead.sort_by(|a, b| b.per_min.total_cmp(&a.per_min));
    ahead
}

/// The place in a field from which the ship should loot the most wrecks a minute: beside one of those where wrecks have
/// been, or where it is already. `None` for a field that has none.
fn best_landing(field: &WreckField, renewed: f64, here: Vec3, cast_over_m: f64) -> Option<Ahead> {
    if renewed * field.wrecks <= 0.0 {
        return None;
    }
    let beside = |&place: &Vec3| add(place, scale(safe_unit_toward(place, here), 0.7 * DEFAULT_LOOT_STANDOFF_M));
    // From a place that is out of reach of the field the ship loots nothing.
    let landings = field.places.iter().map(beside).chain([here]);
    let of = field.places.len() as f64;
    // The chance that a place holds wrecks. The fewer do, the farther they are apart.
    let held = 1.0 - (-field.wrecks_per_exchange() / of).exp();
    let worth = |landing: Vec3| {
        let is_out_of_view = |&place: &Vec3| norm(sub(place, landing)) > DEFAULT_LOOT_STANDOFF_M;
        let mut beacons: Vec<_> = field.places.iter().copied().filter(is_out_of_view).collect();
        if field.places.len() < PLACES_OF_A_FIELD {
            let sides = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]].map(|side| scale(side, ALL_AROUND_M));
            beacons.extend(sides.iter().flat_map(|&side| [add(landing, side), sub(landing, side)]));
        }
        let way = Way::through(&field.places, landing, cast_over_m);
        let wrecks = field.wrecks_per_exchange() * way.places as f64 / of;
        let loots_s =
            LOOT_S * wrecks + LEG_S * held * way.legs as f64 + LEG_S_PER_M * held.powf(2.0 / 3.0) * way.long_m;
        let wrecks = renewed * wrecks;
        let takes_s = leg_s(norm(sub(landing, here)), cast_over_m)
            + SCAN_S * scan_aims(landing, &beacons).len() as f64
            + renewed * loots_s;
        let name = Some(field.name.clone()).filter(|name| !name.is_empty());
        let lookout = WreckLookout { name, point: landing, beacons };
        Ahead { lookout, wrecks, per_min: 60.0 * wrecks / takes_s }
    };
    landings.map(worth).max_by(|a, b| a.per_min.total_cmp(&b.per_min))
}

/// How many wrecks a minute the ship loots that goes to one of them, `there` and `far_m` away. After a cast it goes on to
/// those of the `wrecks` that are in reach from there.
pub(crate) fn wrecks_per_min(there: Vec3, far_m: f64, wrecks: &[Vec3], cast_over_m: f64) -> f64 {
    let more = if far_m > cast_over_m { wrecks } else { &[there] };
    let way = Way::through(more, there, cast_over_m);
    let takes_s = leg_s(far_m, cast_over_m)
        + LOOT_S * way.places as f64
        + LEG_S * way.legs as f64
        + LEG_S_PER_M * way.long_m;
    60.0 * way.places as f64 / takes_s
}

/// How long the ship takes to a place `far_m` away.
pub(crate) fn leg_s(far_m: f64, cast_over_m: f64) -> f64 {
    if far_m > cast_over_m {
        CAST_S
    } else if far_m > DEFAULT_LOOT_STANDOFF_M {
        LEG_S + LEG_S_PER_M * far_m
    } else {
        0.0
    }
}

/// The way that a ship takes without a cast, to the nearest place each time.
struct Way {
    /// How many places it gets to, with so many legs that are together so long.
    places: usize,
    legs: usize,
    long_m: f64,
}

impl Way {
    fn through(places: &[Vec3], from: Vec3, cast_over_m: f64) -> Self {
        let (mut left, mut at) = (places.to_vec(), from);
        let mut way = Self { places: 0, legs: 0, long_m: 0.0 };
        let far_m = |at: Vec3, place: Vec3| norm(sub(place, at));
        while let Some(next) = (0..left.len()).min_by(|&a, &b| far_m(at, left[a]).total_cmp(&far_m(at, left[b])))
            && far_m(at, left[next]) <= cast_over_m
        {
            let leg_m = far_m(at, left[next]);
            if leg_m > DEFAULT_LOOT_STANDOFF_M {
                way.legs += 1;
                way.long_m += leg_m;
            }
            way.places += 1;
            at = left.swap_remove(next);
        }
        way
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KM: f64 = 1_000.0;
    const OVER_M: f64 = 370.0 * KM;

    /// A field `x_gm` from the star with so many wrecks after each exchange, and with its places in a row.
    fn field(name: &str, x_gm: f64, places: usize, apart_km: f64, per_exchange: f64) -> WreckField {
        let places = (0..places).map(|n| [x_gm * 1e9, 0.0, n as f64 * apart_km * KM]).collect();
        WreckField { name: name.into(), places, wrecks: 10.0 * per_exchange, exchanges: 10.0, emptied_ms: 0 }
    }

    #[test]
    fn the_fields_with_the_most_wrecks_a_minute_go_first() {
        let mut fields = [
            field("in parts", 1.0, 16, 400.0, 8.0),
            field("poor", 2.0, 16, 20.0, 3.0),
            field("strung out", 3.0, 16, 120.0, 8.0),
            field("dense", 4.0, 16, 20.0, 8.0),
            field("empty", 5.0, 16, 20.0, 0.0),
        ];
        let from = |fields: &[WreckField], here, renewed: &dyn Fn(u64) -> f64| {
            let ahead = fields_ahead(fields, here, renewed, OVER_M);
            let told = |ahead: &Ahead| {
                (ahead.lookout.name.clone().unwrap(), (10.0 * ahead.wrecks).round(), (100.0 * ahead.per_min).round())
            };
            ahead.iter().map(told).collect::<Vec<_>>()
        };
        // Ten times the wrecks, and a hundred times those of a minute.
        let named = |name: &str, wrecks: f64, per_min: f64| (name.to_owned(), wrecks, per_min);
        // Of the one in parts the ship gets to one place in 16 without another cast.
        let (dense, strung_out) = (named("dense", 80.0, 168.0), named("strung out", 80.0, 113.0));
        let in_parts = named("in parts", 5.0, 41.0);
        let expected = vec![dense.clone(), strung_out.clone(), named("poor", 30.0, 109.0), in_parts.clone()];
        assert_eq!(from(&fields, [0.0; 3], &|_| 1.0), expected);
        // To the one where it is already, it takes no cast.
        let expected = vec![named("poor", 30.0, 176.0), dense, strung_out.clone(), in_parts.clone()];
        assert_eq!(from(&fields, [2e9, 0.0, 0.0], &|_| 1.0), expected);
        // A field that a ship has been to may have no new wrecks yet.
        (fields[1].emptied_ms, fields[3].emptied_ms) = (500, 700);
        let renewed = |emptied_ms| match emptied_ms {
            500 => 0.0,
            700 => 0.25,
            _ => 1.0,
        };
        assert_eq!(from(&fields, [0.0; 3], &renewed), [strung_out, named("dense", 20.0, 97.0), in_parts]);
    }

    #[test]
    fn the_ship_lands_beside_a_known_place_and_scans_toward_the_others() {
        let lookout = |field, here| fields_ahead(std::slice::from_ref(field), here, |_| 1.0, OVER_M).remove(0).lookout;
        let row = field("row", 1.0, 14, 20.0, 7.0);
        // One scan shows the whole row from either end of it, on the side from where the ship comes.
        let far = lookout(&row, [0.0; 3]);
        let end = if far.point[2] < 100.0 * KM { row.places[0] } else { row.places[13] };
        assert!(norm(sub(far.point, sub(end, [1_680.0, 0.0, 0.0]))) < 1.0, "{:?}", far.point);
        let others: Vec<_> = row.places.iter().copied().filter(|&place| place != end).collect();
        assert_eq!((far.name.as_deref(), &far.beacons), (Some("row"), &others));
        let there = lookout(&row, [1e9, 0.0, 0.0]);
        assert_eq!((there.point, &there.beacons), (row.places[0], &row.places[1..].to_vec()));
        // Of a field that has shown fewer places, there may be more on every side.
        let new = lookout(&field("", 1.0, 2, 20.0, 1.0), [1e9, 0.0, 0.0]);
        assert_eq!((new.name, new.beacons.len(), scan_aims(new.point, &new.beacons).len()), (None, 7, 6));
    }

    #[test]
    fn a_field_is_known_from_visits_from_the_table_or_from_neither() {
        let table = [field("north", 1.0, 2, 20.0, 9.0), field("south", 2.0, 2, 20.0, 4.0)];
        // The ship itself has found three wrecks a time in the south, and a field that the table does not know.
        let own = [field("", 2.0, 3, 20.0, 3.0), field("", 3.0, 1, 0.0, 5.0)];
        let visit = |x_gm: f64, at_ms| WreckVisit { at: [x_gm * 1e9, 0.0, 1_000.0 * KM], at_ms, wrecks: None };
        let known = |own: &[WreckField], table: &[WreckField], visits: &[WreckVisit]| {
            let fields = known_fields(own, table, visits, [7e9, 0.0, 0.0]);
            let told = |f: &WreckField| (f.places[0][0] / 1e9, f.places.len(), f.wrecks_per_exchange(), f.emptied_ms);
            fields.iter().map(told).collect::<Vec<_>>()
        };
        let south = 34.0 / 11.0;
        assert_eq!(known(&own, &table, &[]), [(1.0, 2, 9.0, 0), (2.0, 3, south, 0), (3.0, 1, 5.0, 0)]);
        // The round is done with a field of the table also when it has seen nothing there.
        let visits = [visit(1.0, 300), visit(3.0, 400), visit(5.0, 500)];
        assert_eq!(known(&own, &table, &visits), [(1.0, 2, 9.0, 300), (2.0, 3, south, 0), (3.0, 1, 5.0, 400)]);
        // Where nothing is known, the ship looks around once.
        assert_eq!(known(&[], &[], &visits), [(7.0, 1, 1.0, 0)]);
        assert_eq!(known(&[], &[], &[visit(7.0, 600)]), [(7.0, 1, 1.0, 600)]);
    }

    #[test]
    fn a_cast_to_a_wreck_counts_those_in_reach_from_there() {
        let place = |km: f64| [km * KM, 0.0, 0.0];
        let wrecks = [500.0, 501.0, 600.0, 1_000.0, 50.0, 60.0].map(place);
        for (to_km, per_min) in [
            // The ship goes to a near one for its own sake, whatever is beside it.
            (50.0, 60.0 / (24.0 + 8.5 + 6.0)),
            (1_000.0, 60.0 / (62.0 + 6.0)),
            // Two are together, and the third is 99 km from the second.
            (500.0, 180.0 / (62.0 + 24.0 + 16.83 + 18.0)),
        ] {
            let found = wrecks_per_min(place(to_km), to_km * KM, &wrecks, OVER_M);
            assert!((found - per_min).abs() < 1e-9, "{to_km}: {found}, not {per_min}");
        }
    }
}

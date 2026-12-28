//! Which field of wrecks a round goes to next when its mission does not name any lookouts.
//!
//! About once an hour the game puts out new wrecks in all fields of a system. Of 1,128 wrecks in one system nine in ten
//! stood where an earlier one had been, at one of the 14 to 24 places of their field, and all fields had the same odds of
//! Feral Data. So a round goes where it finds the most wrecks a minute: it lands beside one of the known places, scans
//! toward the others and loots what is in reach of the Leap, nearest first.

use crate::exec::dock::{DropGoods, Keep};
use crate::exec::nav::safe_unit_toward;
use crate::exec::wreck::{DEFAULT_LOOT_STANDOFF_M, scan_aims};
use crate::step::{Step, WreckLookout};
use ghost_world::atlas::{WreckField, WreckVisit};
use ghost_world::shapes::{Vec3, add, norm, scale, sub};
use serde::{Deserialize, Serialize};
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

/// Default single-hop cast distance ceiling (m) when no star enters the Thales sphere.
pub const CAST_MAX_SINGLE_HOP_M: f64 = 12_000_000_000_000.0;
/// Default D-Fuel estimate per cast hop (kg) for tour planning summaries.
pub const TOUR_CAST_FUEL_KG: f64 = 168.0;
/// Maximum span (m) within which beacons/places are grouped into one wreck field / Garden.
pub const MAX_GARDEN_SPAN_M: f64 = 50_000_000.0;
/// Default close-range scan ceiling (m) for clustered lookouts.
pub const DEFAULT_MAX_SCAN_M: f64 = 320_000.0;
/// Default safe standoff (m) from every beacon when placing a lookout.
pub const DEFAULT_SAFE_STANDOFF_M: f64 = 130_000.0;
/// Default exclusion radius (m) around avoid points / kill zones / excluded fields.
pub const DEFAULT_AVOID_RADIUS_M: f64 = 5_000_000.0;

/// Options for planning a multi-field `Step::WreckRound` tour from known wreck fields.
#[derive(Debug, Clone)]
pub struct WreckRoundPlanOptions {
    pub start_pos: Vec3,
    pub avoid_points: Vec<Vec3>,
    pub avoid_radius_m: f64,
    pub room_m3: f64,
    pub return_to: Option<Vec3>,
    pub drop: DropGoods,
    pub cast_over_m: f64,
    pub fuel_floor_kg: f64,
    pub sun_positions: Vec<Vec3>,
    pub max_scan_m: f64,
    pub safe_standoff_m: f64,
}

impl Default for WreckRoundPlanOptions {
    fn default() -> Self {
        Self {
            start_pos: [0.0; 3],
            avoid_points: Vec::new(),
            avoid_radius_m: DEFAULT_AVOID_RADIUS_M,
            room_m3: 60.0,
            return_to: None,
            drop: DropGoods::default(),
            cast_over_m: 370_000.0,
            fuel_floor_kg: 400.0,
            sun_positions: Vec::new(),
            max_scan_m: DEFAULT_MAX_SCAN_M,
            safe_standoff_m: DEFAULT_SAFE_STANDOFF_M,
        }
    }
}

/// Summary of one planned wreck-field stop in a tour.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WreckRoundStop {
    pub centroid: Vec3,
    pub beacon_count: usize,
    pub lookouts: Vec<WreckLookout>,
    pub transit_hops: u32,
}

/// Output of `plan_wreck_tour`: ready-to-fly `Step::WreckRound` steps plus route/fuel summary.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WreckRoundPlan {
    pub steps: Vec<Step>,
    pub stops: Vec<WreckRoundStop>,
    pub total_hops: u32,
    pub return_hops: u32,
    pub estimated_fuel_kg: f64,
}

fn centroid_of(points: &[Vec3]) -> Vec3 {
    if points.is_empty() {
        return [0.0; 3];
    }
    let n = points.len() as f64;
    let sum = points.iter().fold([0.0; 3], |acc, p| [acc[0] + p[0], acc[1] + p[1], acc[2] + p[2]]);
    [sum[0] / n, sum[1] / n, sum[2] / n]
}

fn round1(p: Vec3) -> Vec3 {
    [(p[0] * 10.0).round() / 10.0, (p[1] * 10.0).round() / 10.0, (p[2] * 10.0).round() / 10.0]
}

/// Estimates the number of cast hops for leg `a -> b`.
/// Returns `0` for Leap legs (`<= cast_over_m`). For casts, accounts for the Thales-sphere
/// cross-star split (`dist(sun, midpoint) < dist / 2`) and distance splitting above
/// `CAST_MAX_SINGLE_HOP_M`.
pub fn estimate_cast_hops(a: Vec3, b: Vec3, sun_positions: &[Vec3], cast_over_m: f64) -> u32 {
    let d = norm(sub(b, a));
    if d <= cast_over_m {
        return 0;
    }
    let mut hops = (d / CAST_MAX_SINGLE_HOP_M).ceil().max(1.0) as u32;
    let mid = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, (a[2] + b[2]) * 0.5];
    let half = d * 0.5;
    if sun_positions.iter().any(|&sun| norm(sub(sun, mid)) < half) {
        hops = hops.max(2);
    }
    hops
}

/// Filters out any `WreckField` whose places fall within `exclude_radius_m` of any point in
/// `exclude_centers` (generic equivalent of excluding fields owned by other pilots).
pub fn filter_wreck_fields(
    fields: &[WreckField],
    exclude_centers: &[Vec3],
    exclude_radius_m: f64,
) -> Vec<WreckField> {
    if exclude_centers.is_empty() {
        return fields.to_vec();
    }
    fields
        .iter()
        .filter(|field| {
            !field.places.iter().any(|&place| {
                exclude_centers.iter().any(|&ex| norm(sub(place, ex)) <= exclude_radius_m)
            })
        })
        .cloned()
        .collect()
}

fn pick_safe_lookout(
    ref_pt: Vec3,
    stand: Vec3,
    group: &[Vec3],
    all_beacons: &[Vec3],
    safe_standoff_m: f64,
    max_scan_m: f64,
) -> Option<Vec3> {
    let centroid = centroid_of(group);
    let mut vec = sub(stand, centroid);
    if norm(vec) < 1.0 {
        vec = [0.0, 1.0, 0.0];
    }
    let ux = safe_unit_toward([0.0; 3], vec);
    let diag = |x: f64, y: f64, z: f64| safe_unit_toward([0.0; 3], [x, y, z]);
    let dirs = [
        ux,
        [-ux[0], -ux[1], -ux[2]],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        diag(1.0, 1.0, 0.0),
        diag(-1.0, 1.0, 0.0),
        diag(0.0, 1.0, 1.0),
        diag(0.0, 1.0, -1.0),
        diag(1.0, 0.0, 1.0),
        diag(-1.0, 0.0, 1.0),
    ];
    let mut cands = Vec::with_capacity(1 + 5 * dirs.len());
    cands.push(centroid);
    for dist_m in [140_000.0, 165_000.0, 195_000.0, 230_000.0, 270_000.0] {
        for d in dirs {
            cands.push(add(centroid, scale(d, dist_m)));
        }
    }
    let mut best: Option<(f64, f64, Vec3)> = None;
    for cand in cands {
        if all_beacons.iter().any(|&b| norm(sub(cand, b)) < safe_standoff_m) {
            continue;
        }
        let max_g = group.iter().map(|&b| norm(sub(cand, b))).fold(0.0_f64, f64::max);
        if max_g <= max_scan_m {
            let d_ref = norm(sub(ref_pt, cand));
            let better = best.is_none_or(|(bg, br, _)| (max_g, d_ref) < (bg, br));
            if better {
                best = Some((max_g, d_ref, cand));
            }
        }
    }
    best.map(|(_, _, pt)| pt)
}

/// Partitions `beacon_coords` into close-range scan clusters so every beacon is scanned from
/// `<= max_scan_m` while every lookout stays `>= safe_standoff_m` clear of all beacons.
pub fn cluster_lookouts(
    stand: Vec3,
    beacon_coords: &[Vec3],
    max_scan_m: f64,
    safe_standoff_m: f64,
) -> Vec<WreckLookout> {
    let mut remaining: Vec<Vec3> = beacon_coords.to_vec();
    let mut clusters: Vec<WreckLookout> = Vec::new();
    while !remaining.is_empty() {
        let ref_pt = clusters.last().map_or(stand, |c| c.point);
        let seed_idx = remaining
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| norm(sub(ref_pt, **a)).total_cmp(&norm(sub(ref_pt, **b))))
            .map(|(i, _)| i)
            .unwrap_or(0);
        let seed = remaining.remove(seed_idx);
        let mut group = vec![seed];
        let mut lookout = pick_safe_lookout(ref_pt, stand, &group, beacon_coords, safe_standoff_m, max_scan_m);
        while !remaining.is_empty() {
            let centroid = centroid_of(&group);
            let mut order: Vec<(usize, f64)> = remaining
                .iter()
                .enumerate()
                .map(|(i, &b)| (i, norm(sub(centroid, b))))
                .collect();
            order.sort_by(|a, b| a.1.total_cmp(&b.1));
            let mut added = false;
            for (idx, d) in order {
                if d > 2.0 * max_scan_m {
                    break;
                }
                let mut trial = group.clone();
                trial.push(remaining[idx]);
                if let Some(pt) = pick_safe_lookout(ref_pt, stand, &trial, beacon_coords, safe_standoff_m, max_scan_m)
                {
                    group = trial;
                    lookout = Some(pt);
                    remaining.remove(idx);
                    added = true;
                    break;
                }
            }
            if !added {
                break;
            }
        }
        let chosen = lookout
            .or_else(|| pick_safe_lookout(ref_pt, stand, &group, beacon_coords, safe_standoff_m, 450_000.0))
            .unwrap_or([seed[0], seed[1] + safe_standoff_m + 10_000.0, seed[2]]);
        group.sort_by(|a, b| norm(sub(chosen, *a)).total_cmp(&norm(sub(chosen, *b))));
        clusters.push(WreckLookout {
            name: None,
            point: round1(chosen),
            beacons: group.into_iter().map(round1).collect(),
        });
    }
    clusters
}

/// Groups a system's wreck-field places into distinct Gardens (`> MAX_GARDEN_SPAN_M` apart),
/// filters out `opts.avoid_points` within `opts.avoid_radius_m`, orders them greedily by fewest
/// cast hops (then distance), and builds ready-to-fly `Step::WreckRound` steps.
pub fn plan_wreck_tour(fields: &[WreckField], opts: &WreckRoundPlanOptions) -> WreckRoundPlan {
    let mut gardens: Vec<Vec<Vec3>> = Vec::new();
    for field in fields {
        for &pt in &field.places {
            if let Some(g) = gardens.iter_mut().find(|g| norm(sub(pt, g[0])) < MAX_GARDEN_SPAN_M) {
                g.push(pt);
            } else {
                gardens.push(vec![pt]);
            }
        }
    }
    let mut rem: Vec<(Vec3, Vec<Vec3>)> = gardens
        .into_iter()
        .map(|pts| (centroid_of(&pts), pts))
        .filter(|(c, _)| opts.avoid_points.iter().all(|&ap| norm(sub(*c, ap)) > opts.avoid_radius_m))
        .collect();
    if rem.is_empty() {
        return WreckRoundPlan {
            steps: Vec::new(),
            stops: Vec::new(),
            total_hops: 0,
            return_hops: 0,
            estimated_fuel_kg: 0.0,
        };
    }

    let mut ordered = Vec::with_capacity(rem.len());
    let mut cur = opts.start_pos;
    let mut total_hops = 0u32;
    while !rem.is_empty() {
        let best_idx = rem
            .iter()
            .enumerate()
            .min_by(|(_, (ca, _)), (_, (cb, _))| {
                let ha = estimate_cast_hops(cur, *ca, &opts.sun_positions, opts.cast_over_m);
                let hb = estimate_cast_hops(cur, *cb, &opts.sun_positions, opts.cast_over_m);
                ha.cmp(&hb).then_with(|| norm(sub(cur, *ca)).total_cmp(&norm(sub(cur, *cb))))
            })
            .map(|(i, _)| i)
            .unwrap_or(0);
        let (centroid, beacons) = rem.remove(best_idx);
        let hops = estimate_cast_hops(cur, centroid, &opts.sun_positions, opts.cast_over_m);
        total_hops = total_hops.saturating_add(hops);
        ordered.push((centroid, beacons, hops));
        cur = centroid;
    }

    let return_hops = opts
        .return_to
        .map_or(0, |ret| estimate_cast_hops(cur, ret, &opts.sun_positions, opts.cast_over_m));
    total_hops = total_hops.saturating_add(return_hops);

    let mut steps = Vec::with_capacity(ordered.len());
    let mut stops = Vec::with_capacity(ordered.len());
    let last_idx = ordered.len().saturating_sub(1);
    for (gi, (centroid, beacons, transit_hops)) in ordered.iter().enumerate() {
        let ref_pt = if gi > 0 { ordered[gi - 1].0 } else { opts.start_pos };
        let lookouts = cluster_lookouts(ref_pt, beacons, opts.max_scan_m, opts.safe_standoff_m);
        let return_to = (gi == last_idx).then_some(opts.return_to.map(round1)).flatten();
        steps.push(Step::WreckRound {
            lookouts: Some(lookouts.clone()),
            return_to,
            room: Some(opts.room_m3),
            keep: Keep::default(),
            drop: opts.drop.clone(),
            standoff_m: None,
            refuel: Some(true),
            fuel_floor_kg: Some(opts.fuel_floor_kg),
            min_fd_per_min: None,
            cast_over_m: Some(opts.cast_over_m),
            nearby_m: None,
            scanner_id: None,
            repeat: None,
            clear: None,
            avoid_zones: Vec::new(),
        });
        stops.push(WreckRoundStop {
            centroid: round1(*centroid),
            beacon_count: beacons.len(),
            lookouts,
            transit_hops: *transit_hops,
        });
    }

    WreckRoundPlan {
        steps,
        stops,
        total_hops,
        return_hops,
        estimated_fuel_kg: (f64::from(total_hops) * TOUR_CAST_FUEL_KG * 10.0).round() / 10.0,
    }
}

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

    #[test]
    fn estimate_cast_hops_accounts_for_leap_thales_sun_split_and_distance() {
        let a = [0.0, 0.0, 0.0];
        let sun = [5e9, 0.0, 0.0];
        // Within cast_over_m -> 0 hops (Leap).
        assert_eq!(estimate_cast_hops(a, [200_000.0, 0.0, 0.0], &[sun], 370_000.0), 0);
        // Same side of sun -> 1 hop.
        assert_eq!(estimate_cast_hops(a, [2e9, 0.0, 0.0], &[sun], 370_000.0), 1);
        // Across sun (sun inside Thales sphere) -> 2 hops.
        assert_eq!(estimate_cast_hops(a, [10e9, 0.0, 0.0], &[sun], 370_000.0), 2);
    }

    #[test]
    fn plan_wreck_tour_filters_kill_zones_orders_by_hops_and_clusters_lookouts() {
        let sun = [0.0, 0.0, 0.0];
        let same_side = WreckField {
            name: "near".into(),
            places: vec![[1e10, 0.0, 0.0], [1e10 + 100_000.0, 0.0, 0.0]],
            wrecks: 5.0,
            exchanges: 1.0,
            emptied_ms: 0,
        };
        let cross_sun = WreckField {
            name: "far".into(),
            places: vec![[-1e10, 0.0, 0.0]],
            wrecks: 5.0,
            exchanges: 1.0,
            emptied_ms: 0,
        };
        let kill_zone_field = WreckField {
            name: "danger".into(),
            places: vec![[2e10, 0.0, 0.0]],
            wrecks: 5.0,
            exchanges: 1.0,
            emptied_ms: 0,
        };
        let filtered = filter_wreck_fields(
            &[same_side, cross_sun, kill_zone_field],
            &[[2e10 + 100_000.0, 0.0, 0.0]],
            DEFAULT_AVOID_RADIUS_M,
        );
        assert_eq!(filtered.len(), 2);

        let opts = WreckRoundPlanOptions {
            start_pos: [5e9, 0.0, 0.0],
            sun_positions: vec![sun],
            return_to: Some([5e9, 0.0, 0.0]),
            ..WreckRoundPlanOptions::default()
        };
        let plan = plan_wreck_tour(&filtered, &opts);
        assert_eq!(plan.steps.len(), 2);
        // Same-side field (1 hop) comes before cross-sun field (2 hops).
        assert_eq!(plan.stops[0].transit_hops, 1);
        assert_eq!(plan.stops[1].transit_hops, 2);
        assert_eq!(plan.return_hops, 2);
        assert_eq!(plan.total_hops, 5);
        // Every lookout stays >= safe_standoff_m from all beacons in its cluster.
        for lk in &plan.stops[0].lookouts {
            for &b in &lk.beacons {
                let d = norm(sub(lk.point, b));
                assert!((DEFAULT_SAFE_STANDOFF_M - 1.0..=DEFAULT_MAX_SCAN_M + 1.0).contains(&d), "d={d}");
            }
        }
    }
}

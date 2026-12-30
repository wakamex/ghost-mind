//! Pure scouting route planners: inter-system Graph TSP over Stargate links and in-system
//! 1-cone directional-scan standoff clustering with sun-safe angular ordering.

use crate::atlas::Atlas;
use crate::cast::sun_in_cast_gabriel_sphere;
use crate::shapes::{Vec3, add, norm, normalize, scale, sub};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

/// Maximum active directional-scan range (m): 100,000 km.
pub const MAX_DSCAN_RANGE_M: f64 = 100_000_000.0;
/// Maximum directional-scan cone half-angle (degrees).
pub const MAX_DSCAN_HALF_ANGLE_DEG: f64 = 45.0;
/// Minimum directional-scan cone half-angle (degrees).
pub const MIN_DSCAN_HALF_ANGLE_DEG: f64 = 2.5;
/// Theoretical maximum spherical cluster radius (m) coverable by one 45-degree cone inside
/// `MAX_DSCAN_RANGE_M`: `100,000 km / (1 + sqrt(2)) = 41,421.36 km`.
pub const MAX_SINGLE_CONE_CLUSTER_RADIUS_M: f64 = 41_421_356.0;
/// Conservative clustering radius cap (m) leaving angular and range margin inside one 45-degree cone.
const CLUSTER_MERGE_RADIUS_CAP_M: f64 = 38_000_000.0;
/// Default minimum standoff distance (m) from a cluster center (2,000 km: outside aggro and passive resolve).
pub const DEFAULT_MIN_STANDOFF_M: f64 = 2_000_000.0;
/// Safety margin half-angle (degrees) used to pick standoff distance inside a 45-degree cone.
const STANDOFF_DESIGN_ANGLE_DEG: f64 = 42.0;
/// Target count ceiling for exact Held-Karp dynamic programming (`2^15 * 15` states).
const HELD_KARP_LIMIT: usize = 15;

/// One shortest-path Stargate leg between consecutive tour targets.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TourLeg {
    pub from: u64,
    pub to: u64,
    pub hops: Vec<(u64, String)>,
    pub hop_count: usize,
}

/// Ordered inter-system scouting tour over a Stargate graph (Graph TSP: visits every reachable
/// target node at least once with minimum total Stargate hops).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SystemTour {
    pub start: u64,
    pub visited_targets: Vec<u64>,
    pub unreachable_targets: Vec<u64>,
    pub legs: Vec<TourLeg>,
    pub full_hops: Vec<(u64, String)>,
    pub total_hops: usize,
    pub returned_home: bool,
}

/// One in-system point of interest to cover with a directional scan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SweepSite {
    pub id: String,
    pub position: Vec3,
    #[serde(default)]
    pub radius_m: f64,
}

/// One optimized in-system standoff scan stop covering a cluster of sites in a single cone.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SweepStop {
    pub standoff: Vec3,
    pub center: Vec3,
    pub cluster_radius_m: f64,
    pub aim_direction: Vec3,
    pub angle_deg: f64,
    pub standoff_distance_m: f64,
    pub site_ids: Vec<String>,
    pub sun_dogleg: bool,
}

/// Complete ordered in-system scan sweep plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClusterSweepPlan {
    pub stops: Vec<SweepStop>,
    pub total_scans: usize,
    pub sun_doglegs: usize,
}

/// Plans a minimum-hop inter-system Graph TSP tour over remembered Stargate links in `atlas`.
pub fn plan_system_tour(
    atlas: &Atlas,
    start: u64,
    targets: &[u64],
    return_home: bool,
) -> SystemTour {
    let (adj, names) = atlas.gate_graph_and_names();
    solve_tour_from_adj(&adj, &names, start, targets, return_home)
}

/// Plans a minimum-hop inter-system Graph TSP tour over an explicit undirected edge list.
pub fn plan_graph_tour(
    edges: &[(u64, u64)],
    start: u64,
    targets: &[u64],
    return_home: bool,
) -> SystemTour {
    let mut adj: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
    for &(u, v) in edges {
        if u == 0 || v == 0 || u == v {
            continue;
        }
        adj.entry(u).or_default().push(v);
        adj.entry(v).or_default().push(u);
    }
    solve_tour_from_adj(&adj, &HashMap::new(), start, targets, return_home)
}

fn solve_tour_from_adj(
    raw_adj: &BTreeMap<u64, Vec<u64>>,
    names: &HashMap<u64, String>,
    start: u64,
    targets: &[u64],
    return_home: bool,
) -> SystemTour {
    // Deduplicate and sort adjacency lists for deterministic BFS tie-breaking.
    let mut adj: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
    for (&u, nbrs) in raw_adj {
        let mut uniq: Vec<u64> = nbrs.clone();
        uniq.sort_unstable();
        uniq.dedup();
        adj.insert(u, uniq);
    }

    let mut unique_targets: Vec<u64> = Vec::new();
    let mut seen_t: BTreeSet<u64> = BTreeSet::new();
    for &t in targets {
        if t != 0 && t != start && seen_t.insert(t) {
            unique_targets.push(t);
        }
    }
    unique_targets.sort_unstable();

    if start == 0 || unique_targets.is_empty() {
        return SystemTour {
            start,
            visited_targets: Vec::new(),
            unreachable_targets: if start == 0 { unique_targets } else { Vec::new() },
            legs: Vec::new(),
            full_hops: Vec::new(),
            total_hops: 0,
            returned_home: return_home && start != 0,
        };
    }

    let start_tree = bfs_tree(&adj, start);
    let mut reachable: Vec<u64> = Vec::new();
    let mut unreachable_targets: Vec<u64> = Vec::new();
    for t in unique_targets {
        if start_tree.contains_key(&t) {
            reachable.push(t);
        } else {
            unreachable_targets.push(t);
        }
    }

    let k = reachable.len();
    if k == 0 {
        return SystemTour {
            start,
            visited_targets: Vec::new(),
            unreachable_targets,
            legs: Vec::new(),
            full_hops: Vec::new(),
            total_hops: 0,
            returned_home: return_home,
        };
    }

    // Nodes 0..=k: 0 is `start`, 1..=k are `reachable`.
    let mut nodes: Vec<u64> = Vec::with_capacity(k + 1);
    nodes.push(start);
    nodes.extend_from_slice(&reachable);

    let mut trees: Vec<HashMap<u64, (u64, usize)>> = Vec::with_capacity(k + 1);
    trees.push(start_tree);
    for &t in &reachable {
        trees.push(bfs_tree(&adj, t));
    }

    let n = nodes.len();
    let mut dist = vec![vec![usize::MAX / 4; n]; n];
    for i in 0..n {
        for (j, &dst) in nodes.iter().enumerate() {
            if let Some(&(_, d)) = trees[i].get(&dst) {
                dist[i][j] = d;
            }
        }
    }

    let order = if k <= HELD_KARP_LIMIT {
        solve_held_karp(&dist, return_home)
    } else {
        solve_nn_two_opt(&dist, return_home)
    };

    let mut visited_targets = Vec::with_capacity(k);
    let mut legs = Vec::with_capacity(k + usize::from(return_home));
    let mut full_hops: Vec<(u64, String)> = Vec::new();
    let mut total_hops = 0usize;
    let mut cur_idx = 0usize;

    let mut push_leg = |from_idx: usize, to_idx: usize| {
        let from_id = nodes[from_idx];
        let to_id = nodes[to_idx];
        let raw_path = reconstruct_bfs_path(&trees[from_idx], from_id, to_id);
        let hops: Vec<(u64, String)> = raw_path
            .into_iter()
            .map(|id| {
                let label = names
                    .get(&id)
                    .filter(|s| !s.is_empty())
                    .cloned()
                    .unwrap_or_else(|| id.to_string());
                (id, label)
            })
            .collect();
        let hop_count = hops.len();
        total_hops += hop_count;
        full_hops.extend(hops.iter().cloned());
        legs.push(TourLeg {
            from: from_id,
            to: to_id,
            hops,
            hop_count,
        });
    };

    for next_idx in order {
        visited_targets.push(nodes[next_idx]);
        push_leg(cur_idx, next_idx);
        cur_idx = next_idx;
    }
    if return_home && cur_idx != 0 {
        push_leg(cur_idx, 0);
    }

    SystemTour {
        start,
        visited_targets,
        unreachable_targets,
        legs,
        full_hops,
        total_hops,
        returned_home: return_home,
    }
}

pub(crate) fn bfs_tree(adj: &BTreeMap<u64, Vec<u64>>, origin: u64) -> HashMap<u64, (u64, usize)> {
    let mut parent: HashMap<u64, (u64, usize)> = HashMap::new();
    let mut queue: VecDeque<u64> = VecDeque::new();
    parent.insert(origin, (0, 0));
    queue.push_back(origin);
    while let Some(u) = queue.pop_front() {
        let d = parent[&u].1;
        if let Some(nbrs) = adj.get(&u) {
            for &v in nbrs {
                if let std::collections::hash_map::Entry::Vacant(e) = parent.entry(v) {
                    e.insert((u, d + 1));
                    queue.push_back(v);
                }
            }
        }
    }
    parent
}

pub(crate) fn reconstruct_bfs_path(
    tree: &HashMap<u64, (u64, usize)>,
    from_id: u64,
    to_id: u64,
) -> Vec<u64> {
    let mut path = Vec::new();
    let mut cur = to_id;
    while cur != from_id {
        path.push(cur);
        match tree.get(&cur) {
            Some(&(prev, _)) if prev != 0 => cur = prev,
            _ => break,
        }
    }
    path.reverse();
    path
}

/// Exact Held-Karp DP over `1..=k` starting at node `0`. Returns ordered target indices in `1..=k`.
fn solve_held_karp(dist: &[Vec<usize>], return_home: bool) -> Vec<usize> {
    let k = dist.len() - 1;
    let states = 1usize << k;
    let inf = usize::MAX / 4;
    let mut dp = vec![vec![inf; k]; states];
    let mut prev = vec![vec![usize::MAX; k]; states];

    for i in 0..k {
        dp[1 << i][i] = dist[0][i + 1];
    }

    for mask in 1..states {
        for last in 0..k {
            let cur_cost = dp[mask][last];
            if cur_cost >= inf {
                continue;
            }
            let mut rem = ((states - 1) ^ mask) as u32;
            while rem != 0 {
                let next = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                let nmask = mask | (1 << next);
                let cand = cur_cost + dist[last + 1][next + 1];
                if cand < dp[nmask][next] {
                    dp[nmask][next] = cand;
                    prev[nmask][next] = last;
                }
            }
        }
    }

    let full = states - 1;
    let mut best_cost = inf;
    let mut best_last = 0usize;
    for last in 0..k {
        let end_cost = dp[full][last] + if return_home { dist[last + 1][0] } else { 0 };
        if end_cost < best_cost {
            best_cost = end_cost;
            best_last = last;
        }
    }

    let mut order = Vec::with_capacity(k);
    let mut mask = full;
    let mut cur = best_last;
    while cur < k {
        order.push(cur + 1);
        let p = prev[mask][cur];
        mask ^= 1 << cur;
        if p == usize::MAX {
            break;
        }
        cur = p;
    }
    order.reverse();
    order
}

/// Nearest-neighbor + exhaustive 2-opt local search for larger target sets (`k > HELD_KARP_LIMIT`).
fn solve_nn_two_opt(dist: &[Vec<usize>], return_home: bool) -> Vec<usize> {
    let k = dist.len() - 1;
    let mut unvisited: Vec<bool> = vec![true; k + 1];
    unvisited[0] = false;
    let mut order = Vec::with_capacity(k);
    let mut cur = 0usize;
    for _ in 0..k {
        let mut best_next = 0usize;
        let mut best_d = usize::MAX;
        for (cand, &avail) in unvisited.iter().enumerate().skip(1) {
            if avail && dist[cur][cand] < best_d {
                best_d = dist[cur][cand];
                best_next = cand;
            }
        }
        unvisited[best_next] = false;
        order.push(best_next);
        cur = best_next;
    }

    let route_cost = |seq: &[usize]| -> usize {
        if seq.is_empty() {
            return 0;
        }
        let mut sum = dist[0][seq[0]];
        for w in seq.windows(2) {
            sum += dist[w[0]][w[1]];
        }
        if return_home {
            sum += dist[*seq.last().unwrap()][0];
        }
        sum
    };

    let mut improved = true;
    while improved {
        improved = false;
        let mut best = route_cost(&order);
        for i in 0..k {
            for j in (i + 1)..k {
                order[i..=j].reverse();
                let cand = route_cost(&order);
                if cand < best {
                    best = cand;
                    improved = true;
                } else {
                    order[i..=j].reverse();
                }
            }
        }
    }
    order
}

/// Groups in-system sites into minimal 1-cone directional-scan standoff stops and orders them in
/// the sun-safest angular direction around `star` from `entry` to `exit`.
pub fn plan_cluster_sweep(
    sites: &[SweepSite],
    entry: Option<Vec3>,
    exit: Option<Vec3>,
    star: Vec3,
    min_standoff_m: Option<f64>,
) -> ClusterSweepPlan {
    if sites.is_empty() {
        return ClusterSweepPlan {
            stops: Vec::new(),
            total_scans: 0,
            sun_doglegs: 0,
        };
    }

    let min_standoff = min_standoff_m
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(DEFAULT_MIN_STANDOFF_M);

    // 1. Greedy set-cover clustering bounded by the 1-cone cluster radius cap.
    let mut assigned = vec![false; sites.len()];
    let mut raw_clusters: Vec<(Vec3, f64, Vec<String>)> = Vec::new();
    for seed in 0..sites.len() {
        if assigned[seed] {
            continue;
        }
        assigned[seed] = true;
        let mut members = vec![seed];
        let (mut center, mut radius) = bounding_sphere(sites, &members);

        loop {
            // Find nearest unassigned site whose inclusion keeps the enclosing sphere inside the cap.
            let mut best_idx = None;
            let mut best_dist = f64::INFINITY;
            let mut best_sphere = (center, radius);
            for (cand, taken) in assigned.iter().enumerate() {
                if *taken {
                    continue;
                }
                let d = norm(sub(sites[cand].position, center));
                if d >= best_dist || d > CLUSTER_MERGE_RADIUS_CAP_M * 2.0 {
                    continue;
                }
                members.push(cand);
                let (c2, r2) = bounding_sphere(sites, &members);
                members.pop();
                if r2 <= CLUSTER_MERGE_RADIUS_CAP_M {
                    best_dist = d;
                    best_idx = Some(cand);
                    best_sphere = (c2, r2);
                }
            }
            if let Some(idx) = best_idx {
                assigned[idx] = true;
                members.push(idx);
                center = best_sphere.0;
                radius = best_sphere.1;
            } else {
                break;
            }
        }

        let mut ids: Vec<String> = members.into_iter().map(|i| sites[i].id.clone()).collect();
        ids.sort();
        raw_clusters.push((center, radius, ids));
    }

    // 2. Build standoff position for each cluster, offset out of the ecliptic (+Y) so planets or
    //    belts in the orbital plane do not occlude the far side of the cluster.
    let sin_design = STANDOFF_DESIGN_ANGLE_DEG.to_radians().sin();
    let sin_max = MAX_DSCAN_HALF_ANGLE_DEG.to_radians().sin();
    let mut stops: Vec<SweepStop> = raw_clusters
        .into_iter()
        .map(|(center, radius, site_ids)| {
            let d_min_cone = if radius > 0.0 { radius / sin_max } else { 0.0 };
            let d_design = if radius > 0.0 { radius / sin_design } else { 0.0 };
            let max_in_range = (MAX_DSCAN_RANGE_M - radius).max(d_min_cone);
            let standoff_dist = d_design.max(min_standoff).min(max_in_range).max(d_min_cone);
            let offset_dir = [0.0, 1.0, 0.0];
            let standoff = add(center, scale(offset_dir, standoff_dist));
            let aim_direction = normalize(sub(center, standoff)).unwrap_or([0.0, -1.0, 0.0]);
            SweepStop {
                standoff,
                center,
                cluster_radius_m: radius,
                aim_direction,
                angle_deg: MAX_DSCAN_HALF_ANGLE_DEG,
                standoff_distance_m: standoff_dist,
                site_ids,
                sun_dogleg: false,
            }
        })
        .collect();

    // 3. Order stops angularly around `star` (comparing CCW vs CW from `entry`) to minimize
    //    Gabriel-sphere sun doglegs along the full entry -> stops -> exit chain.
    if stops.len() > 1 {
        let ref_angle = entry
            .map(|p| (p[2] - star[2]).atan2(p[0] - star[0]))
            .unwrap_or(0.0);
        let azimuth = |p: Vec3| -> f64 {
            let raw = (p[2] - star[2]).atan2(p[0] - star[0]) - ref_angle;
            raw.rem_euclid(std::f64::consts::TAU)
        };

        let mut ccw_idx: Vec<usize> = (0..stops.len()).collect();
        ccw_idx.sort_by(|&a, &b| {
            azimuth(stops[a].standoff)
                .total_cmp(&azimuth(stops[b].standoff))
                .then_with(|| stops[a].site_ids.cmp(&stops[b].site_ids))
        });
        let mut cw_idx = ccw_idx.clone();
        cw_idx.reverse();

        let score_order = |indices: &[usize]| -> (usize, f64) {
            let mut doglegs = 0usize;
            let mut dist_sum = 0.0f64;
            let mut prev = entry;
            for &i in indices {
                let p = stops[i].standoff;
                if let Some(a) = prev {
                    if sun_in_cast_gabriel_sphere(sub(a, star), sub(p, star)) {
                        doglegs += 1;
                    }
                    dist_sum += norm(sub(p, a));
                }
                prev = Some(p);
            }
            if let (Some(a), Some(b)) = (prev, exit) {
                if sun_in_cast_gabriel_sphere(sub(a, star), sub(b, star)) {
                    doglegs += 1;
                }
                dist_sum += norm(sub(b, a));
            }
            (doglegs, dist_sum)
        };

        let ccw_score = score_order(&ccw_idx);
        let cw_score = score_order(&cw_idx);
        let best_idx = if cw_score.0 < ccw_score.0
            || (cw_score.0 == ccw_score.0 && cw_score.1 < ccw_score.1)
        {
            cw_idx
        } else {
            ccw_idx
        };
        stops = best_idx.into_iter().map(|i| stops[i].clone()).collect();
    }

    let mut sun_doglegs = 0usize;
    let mut prev = entry;
    for stop in &mut stops {
        if let Some(a) = prev
            && sun_in_cast_gabriel_sphere(sub(a, star), sub(stop.standoff, star))
        {
            stop.sun_dogleg = true;
            sun_doglegs += 1;
        }
        prev = Some(stop.standoff);
    }

    let total_scans = stops.len();
    ClusterSweepPlan {
        stops,
        total_scans,
        sun_doglegs,
    }
}

/// Computes an enclosing sphere `(center, radius_m)` covering all listed sites (including each
/// site's own `radius_m`) using the centroid + farthest-pair midpoint refinement.
fn bounding_sphere(sites: &[SweepSite], members: &[usize]) -> (Vec3, f64) {
    if members.len() == 1 {
        let s = &sites[members[0]];
        return (s.position, s.radius_m.max(0.0));
    }
    let mut best_pair = (members[0], members[1]);
    let mut max_span = -1.0f64;
    for (ai, &a) in members.iter().enumerate() {
        for &b in &members[(ai + 1)..] {
            let d = norm(sub(sites[a].position, sites[b].position));
            if d > max_span {
                max_span = d;
                best_pair = (a, b);
            }
        }
    }
    let mid = scale(add(sites[best_pair.0].position, sites[best_pair.1].position), 0.5);
    let mut center = mid;
    let mut radius = 0.0f64;
    for &m in members {
        let r = norm(sub(sites[m].position, center)) + sites[m].radius_m.max(0.0);
        if r > radius {
            radius = r;
        }
    }
    // Check centroid too and keep whichever yields the tighter bounding sphere.
    let inv = 1.0 / members.len() as f64;
    let centroid = [
        members.iter().map(|&m| sites[m].position[0]).sum::<f64>() * inv,
        members.iter().map(|&m| sites[m].position[1]).sum::<f64>() * inv,
        members.iter().map(|&m| sites[m].position[2]).sum::<f64>() * inv,
    ];
    let c_radius = members
        .iter()
        .map(|&m| norm(sub(sites[m].position, centroid)) + sites[m].radius_m.max(0.0))
        .fold(0.0f64, f64::max);
    if c_radius < radius {
        center = centroid;
        radius = c_radius;
    }
    (center, radius)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graph_tsp_beats_chinese_postman_on_square_with_diagonal() {
        // Square 1-2-3-4-1 plus diagonal 1-3: visiting all 4 nodes takes 3 hops (not 5+).
        let edges = [(1, 2), (2, 3), (3, 4), (4, 1), (1, 3)];
        let open = plan_graph_tour(&edges, 1, &[2, 3, 4], false);
        assert_eq!(open.total_hops, 3);
        assert_eq!(open.visited_targets.len(), 3);
        assert!(open.unreachable_targets.is_empty());

        let closed = plan_graph_tour(&edges, 1, &[2, 3, 4], true);
        assert_eq!(closed.total_hops, 4);
        assert!(closed.returned_home);
    }

    #[test]
    fn held_karp_puts_longest_dead_end_spoke_last_when_open_tour() {
        // Hub 1 connects to short spoke 1-2 (1 hop) and long spoke 1-3-4-5 (3 hops).
        // Open tour from 1 visiting {2, 5}: 1 -> 2 -> 1 -> 3 -> 4 -> 5 = 5 hops
        // (doing 5 first would cost 3 + 3 + 1 = 7 hops).
        let edges = [(1, 2), (1, 3), (3, 4), (4, 5)];
        let tour = plan_graph_tour(&edges, 1, &[5, 2], false);
        assert_eq!(tour.visited_targets, vec![2, 5]);
        assert_eq!(tour.total_hops, 5);
        assert_eq!(
            tour.full_hops.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            vec![2, 1, 3, 4, 5]
        );
    }

    #[test]
    fn system_tour_uses_atlas_names_and_reports_unreachable_targets() {
        let mut atlas = Atlas::default();
        atlas.record_gate_link(10, Some("SYS-A"), 20, Some("SYS-B"), 1);
        atlas.record_gate_link(20, Some("SYS-B"), 30, Some("SYS-C"), 1);
        let tour = plan_system_tour(&atlas, 10, &[30, 20, 999], false);
        assert_eq!(tour.visited_targets, vec![20, 30]);
        assert_eq!(tour.unreachable_targets, vec![999]);
        assert_eq!(tour.total_hops, 2);
        assert_eq!(tour.full_hops, vec![(20, "SYS-B".into()), (30, "SYS-C".into())]);
    }

    #[test]
    fn large_graph_tour_falls_back_to_nn_two_opt_cleanly() {
        // Linear chain 1..=20: visiting 18 targets out of order must still find the 19-hop optimal walk.
        let edges: Vec<(u64, u64)> = (1..20).map(|i| (i, i + 1)).collect();
        let targets: Vec<u64> = (2..=20).rev().collect();
        let tour = plan_graph_tour(&edges, 1, &targets, false);
        assert_eq!(tour.visited_targets.len(), 19);
        assert_eq!(tour.total_hops, 19);
    }

    #[test]
    fn cluster_sweep_collapses_nearby_sites_into_one_cone_and_avoids_sun_doglegs() {
        let au = 149_597_870_700.0;
        let sites = vec![
            // Cluster A: two sites 1,200 km apart -> collapses into 1 standoff stop!
            SweepSite { id: "a1".into(), position: [au, 0.0, 0.0], radius_m: 10_000.0 },
            SweepSite { id: "a2".into(), position: [au + 1_200_000.0, 0.0, 0.0], radius_m: 10_000.0 },
            // Cluster B at +90 deg
            SweepSite { id: "b1".into(), position: [0.0, 0.0, au], radius_m: 20_000.0 },
            // Cluster C at +180 deg
            SweepSite { id: "c1".into(), position: [-au, 0.0, 0.0], radius_m: 20_000.0 },
        ];
        let entry = Some([au * 0.9, 0.0, -au * 0.5]);
        let exit = Some([-au * 0.9, 0.0, -au * 0.5]);
        let plan = plan_cluster_sweep(&sites, entry, exit, [0.0, 0.0, 0.0], None);
        assert_eq!(plan.total_scans, 3, "a1 and a2 must merge into 1 standoff stop");
        assert_eq!(plan.sun_doglegs, 0, "angular sweep around star must avoid sun doglegs");
        // Every stop's standoff must satisfy both 45-deg cone containment and 100,000 km ceiling.
        for stop in &plan.stops {
            assert!(stop.standoff_distance_m >= DEFAULT_MIN_STANDOFF_M - 1.0);
            assert!(stop.standoff_distance_m + stop.cluster_radius_m <= MAX_DSCAN_RANGE_M + 1.0);
            assert!(stop.standoff[1] > stop.center[1], "standoff offsets out of ecliptic (+Y)");
            assert_eq!(stop.angle_deg, MAX_DSCAN_HALF_ANGLE_DEG);
        }
        // Check angular order: A -> B -> C (not A -> C through the star!).
        assert_eq!(plan.stops[0].site_ids, vec!["a1", "a2"]);
        assert_eq!(plan.stops[1].site_ids, vec!["b1"]);
        assert_eq!(plan.stops[2].site_ids, vec!["c1"]);
    }
}

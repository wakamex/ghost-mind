//! Real 3D solid-wall geometry (`OrientedBox` slabs), exact continuous swept-hull collision checks,
//! solar shadow construction, and a deterministic 3D grid A* wall pathfinder for `LeapGame` evals.

use anyhow::Result;
use ghost_world::shadow::ShadowScene;
use ghost_world::shapes::{
    Hull, OrientedBox, Vec3, add, dot, norm, parse_collision_shapes_world, scale, sub,
};
use gmind_spec::detour::{DetourQuery, DetourReply, WaypointDetourHook};
use serde_json::{Value, json};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

const CLEARANCE_MARGIN_M: f64 = 12.0;

#[derive(Debug, Clone)]
struct PreparedBox {
    raw: OrientedBox,
    u: [Vec3; 3],
    half: [f64; 3],
    aabb_min: Vec3,
    aabb_max: Vec3,
}

impl PreparedBox {
    fn from_box(raw: OrientedBox) -> Option<Self> {
        let mut u = [[0.0; 3]; 3];
        let mut half = [0.0; 3];
        for k in 0..3 {
            let len = norm(raw.axes[k]);
            if !len.is_finite() || len <= 1e-6 {
                return None;
            }
            half[k] = len;
            u[k] = scale(raw.axes[k], 1.0 / len);
        }
        let ext = [
            raw.axes[0][0].abs() + raw.axes[1][0].abs() + raw.axes[2][0].abs(),
            raw.axes[0][1].abs() + raw.axes[1][1].abs() + raw.axes[2][1].abs(),
            raw.axes[0][2].abs() + raw.axes[1][2].abs() + raw.axes[2][2].abs(),
        ];
        let aabb_min = sub(raw.center, ext);
        let aabb_max = add(raw.center, ext);
        Some(Self { raw, u, half, aabb_min, aabb_max })
    }

    #[inline]
    fn to_local(&self, p: Vec3) -> Vec3 {
        let d = sub(p, self.raw.center);
        [dot(d, self.u[0]), dot(d, self.u[1]), dot(d, self.u[2])]
    }

    #[inline]
    fn signed_distance_local(&self, l: Vec3) -> f64 {
        let q = [
            l[0].abs() - self.half[0],
            l[1].abs() - self.half[1],
            l[2].abs() - self.half[2],
        ];
        let ox = q[0].max(0.0);
        let oy = q[1].max(0.0);
        let oz = q[2].max(0.0);
        let outside = (ox * ox + oy * oy + oz * oz).sqrt();
        let inside = q[0].max(q[1]).max(q[2]).min(0.0);
        outside + inside
    }

    #[inline]
    fn signed_distance(&self, p: Vec3) -> f64 {
        self.signed_distance_local(self.to_local(p))
    }

    #[inline]
    fn aabb_seg_overlaps(&self, a: Vec3, b: Vec3, pad: f64) -> bool {
        for k in 0..3 {
            let lo = a[k].min(b[k]);
            let hi = a[k].max(b[k]);
            if hi < self.aabb_min[k] - pad || lo > self.aabb_max[k] + pad {
                return false;
            }
        }
        true
    }

    /// Exact continuous penetration depth (> 0) of a sphere of radius `radius_m` swept along
    /// segment `[a, b]` against this OBB. Because Euclidean distance to a convex OBB is convex and
    /// unimodal along any line segment, golden-section search on the expanded slab interval finds
    /// the global minimum distance without thin-wall tunneling or rounded-corner false positives.
    fn segment_penetration(&self, a: Vec3, b: Vec3, radius_m: f64) -> Option<f64> {
        if !self.aabb_seg_overlaps(a, b, radius_m) {
            return None;
        }
        let la = self.to_local(a);
        let lb = self.to_local(b);
        let delta = sub(lb, la);

        let mut t0 = 0.0_f64;
        let mut t1 = 1.0_f64;
        for k in 0..3 {
            let bound = self.half[k] + radius_m;
            let d = delta[k];
            if d.abs() < 1e-12 {
                if la[k] < -bound || la[k] > bound {
                    return None;
                }
            } else {
                let inv = 1.0 / d;
                let mut near = (-bound - la[k]) * inv;
                let mut far = (bound - la[k]) * inv;
                if near > far {
                    std::mem::swap(&mut near, &mut far);
                }
                t0 = t0.max(near);
                t1 = t1.min(far);
                if t0 > t1 {
                    return None;
                }
            }
        }

        let eval = |t: f64| self.signed_distance_local(add(la, scale(delta, t)));
        let mut lo = t0;
        let mut hi = t1;
        if hi - lo > 1e-9 {
            const INV_PHI: f64 = 0.618_033_988_749_894_9;
            let mut c = hi - (hi - lo) * INV_PHI;
            let mut d = lo + (hi - lo) * INV_PHI;
            let mut fc = eval(c);
            let mut fd = eval(d);
            for _ in 0..22 {
                if fc < fd {
                    hi = d;
                    d = c;
                    fd = fc;
                    c = hi - (hi - lo) * INV_PHI;
                    fc = eval(c);
                } else {
                    lo = c;
                    c = d;
                    fc = fd;
                    d = lo + (hi - lo) * INV_PHI;
                    fd = eval(d);
                }
            }
        }
        let min_d = eval(0.5 * (lo + hi)).min(eval(t0)).min(eval(t1));
        if min_d < radius_m {
            Some(radius_m - min_d)
        } else {
            None
        }
    }

    /// Distance `t` along unit ray `origin + t * dir` (in `(0, reach_m)`) to the box inflated by
    /// `width_m`, or `None` if missed.
    fn raycast(&self, origin: Vec3, dir: Vec3, reach_m: f64, width_m: f64) -> Option<f64> {
        let lo = self.to_local(origin);
        let ld = [dot(dir, self.u[0]), dot(dir, self.u[1]), dot(dir, self.u[2])];
        let mut tmin = 0.0_f64;
        let mut tmax = reach_m;
        for k in 0..3 {
            let bound = self.half[k] + width_m;
            if ld[k].abs() < 1e-12 {
                if lo[k] < -bound || lo[k] > bound {
                    return None;
                }
            } else {
                let inv = 1.0 / ld[k];
                let mut t0 = (-bound - lo[k]) * inv;
                let mut t1 = (bound - lo[k]) * inv;
                if t0 > t1 {
                    std::mem::swap(&mut t0, &mut t1);
                }
                tmin = tmin.max(t0);
                tmax = tmax.min(t1);
                if tmin > tmax {
                    return None;
                }
            }
        }
        (tmin > 0.0 && tmin < reach_m).then_some(tmin)
    }
}

/// Real 3D solid structure walls (`OrientedBox` slabs) for end-to-end flight, shadow, and wall
/// collision simulation inside `LeapGame`.
#[derive(Debug, Clone)]
pub struct WallWorld {
    pub ball_id: String,
    pub type_name: String,
    boxes: Vec<PreparedBox>,
    world_min: Vec3,
    world_max: Vec3,
}

impl WallWorld {
    pub fn new(
        ball_id: impl Into<String>,
        type_name: impl Into<String>,
        raw_boxes: Vec<OrientedBox>,
    ) -> Self {
        let boxes: Vec<PreparedBox> = raw_boxes
            .into_iter()
            .filter_map(PreparedBox::from_box)
            .collect();
        let mut world_min = [f64::INFINITY; 3];
        let mut world_max = [f64::NEG_INFINITY; 3];
        for b in &boxes {
            for k in 0..3 {
                world_min[k] = world_min[k].min(b.aabb_min[k]);
                world_max[k] = world_max[k].max(b.aabb_max[k]);
            }
        }
        Self {
            ball_id: ball_id.into(),
            type_name: type_name.into(),
            boxes,
            world_min,
            world_max,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.boxes.is_empty()
    }

    pub fn box_count(&self) -> usize {
        self.boxes.len()
    }

    pub fn boxes(&self) -> impl Iterator<Item = &OrientedBox> {
        self.boxes.iter().map(|b| &b.raw)
    }

    pub fn bounds(&self) -> (Vec3, Vec3) {
        (self.world_min, self.world_max)
    }

    pub fn as_hull(&self) -> Hull {
        Hull {
            ball_id: self.ball_id.clone(),
            type_name: self.type_name.clone(),
            spheres: Vec::new(),
            boxes: self.boxes.iter().map(|b| b.raw.clone()).collect(),
            faces: Vec::new(),
        }
    }

    /// Builds a `ShadowScene` for real 3D solar occlusion by these walls against a star at `[0, 0, 0]`.
    pub fn shadow_scene(&self, origin: Vec3, frostline_m: f64) -> ShadowScene {
        ShadowScene::build(origin, &[([0.0; 3], frostline_m)], &[self.as_hull()])
    }

    /// Exact minimum signed distance from `p` to any wall box surface (negative if inside a wall).
    pub fn point_clearance_m(&self, p: Vec3) -> f64 {
        self.boxes
            .iter()
            .map(|b| b.signed_distance(p))
            .fold(f64::INFINITY, f64::min)
    }

    /// Maximum penetration depth (> 0) of a ship of radius `hull_radius_m` swept along `[a, b]`
    /// into any wall box, or `None` if completely clear.
    pub fn segment_penetrates(&self, a: Vec3, b: Vec3, hull_radius_m: f64) -> Option<f64> {
        let mut worst: Option<f64> = None;
        for bx in &self.boxes {
            if let Some(depth) = bx.segment_penetration(a, b, hull_radius_m) {
                worst = Some(worst.map_or(depth, |w| w.max(depth)));
            }
        }
        worst
    }

    /// Nearest ray hit distance against all wall boxes inflated by `width_m`, or `None`.
    pub fn raycast(&self, origin: Vec3, dir: Vec3, reach_m: f64, width_m: f64) -> Option<f64> {
        self.boxes
            .iter()
            .filter_map(|b| b.raycast(origin, dir, reach_m, width_m))
            .min_by(f64::total_cmp)
    }

    /// Whether a probe of radius `width_m` at `origin` already touches a wall box.
    pub fn touches_at(&self, origin: Vec3, width_m: f64) -> bool {
        self.point_clearance_m(origin) < width_m
    }

    /// Distance from `pos` to the structure's enclosing AABB (`0.0` when inside the structure).
    pub fn aabb_gap_m(&self, pos: Vec3) -> f64 {
        if self.boxes.is_empty() {
            return f64::INFINITY;
        }
        let mut sq = 0.0_f64;
        for (k, &p) in pos.iter().enumerate() {
            if p < self.world_min[k] {
                let d = self.world_min[k] - p;
                sq += d * d;
            } else if p > self.world_max[k] {
                let d = p - self.world_max[k];
                sq += d * d;
            }
        }
        sq.sqrt()
    }

    pub fn bounding_radius_m(&self) -> f64 {
        if self.boxes.is_empty() {
            return 0.0;
        }
        0.5 * norm(sub(self.world_max, self.world_min))
    }

    /// `list_collision_objects` entry for this structure from `ship_pos`.
    pub fn collision_object_json(&self, ship_pos: Vec3) -> Value {
        json!({
            "ball_id": self.ball_id,
            "type_name": self.type_name,
            "boxes": self.boxes.len(),
            "pieces": 0,
            "radius": self.bounding_radius_m(),
            "gap": self.aabb_gap_m(ship_pos),
        })
    }

    /// `get_collision_shapes` reply in ship-relative coordinates, matching Ghost Protocol's schema.
    pub fn collision_shapes_json(&self, ship_pos: Vec3) -> Value {
        let boxes: Vec<Value> = self
            .boxes
            .iter()
            .map(|b| {
                let rel = sub(b.raw.center, ship_pos);
                json!([rel, b.raw.axes[0], b.raw.axes[1], b.raw.axes[2]])
            })
            .collect();
        json!({
            "objects": [{
                "ball_id": self.ball_id,
                "type_name": self.type_name,
                "spheres": [],
                "boxes": boxes,
                "faces": [],
            }],
            "truncated": false,
            "next_skip_triangles": 0,
        })
    }

    /// Builds a `WallWorld` from the `samples` inside a `DetourQuery::surroundings` payload.
    pub fn from_surroundings(
        samples: &[Value],
        ship_world: Vec3,
    ) -> Result<Self> {
        let mut boxes = Vec::new();
        let mut ball_id = "structure".to_owned();
        let mut type_name = "Structure".to_owned();
        for sample in samples {
            for hull in parse_collision_shapes_world(sample, ship_world)? {
                if !hull.boxes.is_empty() {
                    ball_id = hull.ball_id;
                    type_name = hull.type_name;
                    boxes.extend(hull.boxes);
                }
            }
        }
        Ok(Self::new(ball_id, type_name, boxes))
    }

    /// Builds an in-process `WaypointDetourHook` backed by the real 3D A* wall pathfinder.
    /// Plans from `query.surroundings` shapes whenever provided, and falls back to this world's
    /// boxes for `saved_site` and open-space detour checks.
    pub fn detour_hook(&self) -> WaypointDetourHook {
        let saved = self.clone();
        WaypointDetourHook::in_process(move |query| plan_wall_detour(query, &saved))
    }
}

/// Plans a collision-free 3D `DetourReply` for `query` against the boxes from `query.surroundings`
/// (or `saved` when `saved_site` or open-space queries omit surroundings).
pub fn plan_wall_detour(query: &DetourQuery, saved: &WallWorld) -> Result<DetourReply> {
    let world_owned;
    let world = if let Some(around) = &query.surroundings {
        world_owned = WallWorld::from_surroundings(&around.samples, query.from)?;
        if world_owned.is_empty() {
            saved
        } else {
            &world_owned
        }
    } else if query.saved_site {
        saved
    } else {
        // Open-space query (e.g. `travel_styled_inner` Leap check): return Clear if unobstructed,
        // otherwise route around the walls.
        let inflate = query.ship_radius_m.max(10.0) + CLEARANCE_MARGIN_M;
        if saved.segment_penetrates(query.from, query.to, inflate).is_none() {
            return Ok(DetourReply::Clear);
        }
        saved
    };

    match plan_wall_path(world, query.from, query.to, query.ship_radius_m) {
        Some((waypoints, turn_radii_m)) => Ok(DetourReply::RockPath {
            waypoints,
            turn_radii_m: Some(turn_radii_m),
        }),
        None => Ok(DetourReply::Shut {
            reason: Some("no collision-free path through wall geometry".into()),
        }),
    }
}

/// Deterministic 26-connected 3D grid A* planner with exact continuous swept-segment checks,
/// greedy string-pulling, and per-waypoint safe turn radii.
pub fn plan_wall_path(
    world: &WallWorld,
    from: Vec3,
    to: Vec3,
    ship_radius_m: f64,
) -> Option<(Vec<Vec3>, Vec<f64>)> {
    let hull_r = ship_radius_m.max(10.0);
    let inflate = hull_r + CLEARANCE_MARGIN_M;
    let start_r = (world.point_clearance_m(from) - 1.0).clamp(hull_r + 1.0, inflate);
    let goal_r = (world.point_clearance_m(to) - 1.0).clamp(hull_r + 1.0, inflate);

    if world.point_clearance_m(from) < hull_r || world.point_clearance_m(to) < hull_r {
        return None;
    }
    if world.segment_penetrates(from, to, inflate.min(start_r).min(goal_r)).is_none() {
        return Some((vec![to], vec![0.0]));
    }

    let (wmin, wmax) = world.bounds();
    let pad = 1_200.0;
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for k in 0..3 {
        lo[k] = from[k].min(to[k]).min(wmin[k]) - pad;
        hi[k] = from[k].max(to[k]).max(wmax[k]) + pad;
    }

    let raw = astar_grid(world, from, to, lo, hi, 120.0, inflate, start_r, goal_r, 60_000)
        .or_else(|| astar_grid(world, from, to, lo, hi, 60.0, inflate, start_r, goal_r, 120_000))
        .or_else(|| astar_grid(world, from, to, lo, hi, 30.0, inflate, start_r, goal_r, 160_000))?;

    let smoothed = string_pull(world, from, &raw, inflate, start_r, goal_r);
    let mut turn_radii_m = Vec::with_capacity(smoothed.len());
    for (i, &wp) in smoothed.iter().enumerate() {
        if i + 1 == smoothed.len() {
            turn_radii_m.push(0.0);
        } else {
            let clear = world.point_clearance_m(wp);
            // Leave headroom for inertial turn arc so gmind never clips an inner corner.
            let safe = (clear - hull_r - 8.0).clamp(4.0, 50.0);
            turn_radii_m.push(safe);
        }
    }
    Some((smoothed, turn_radii_m))
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct HeapItem {
    f_mm: i64,
    g_mm: i64,
    node: (i32, i32, i32),
}

impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other.f_mm.cmp(&self.f_mm).then_with(|| other.g_mm.cmp(&self.g_mm))
    }
}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[allow(clippy::too_many_arguments)]
fn astar_grid(
    world: &WallWorld,
    from: Vec3,
    to: Vec3,
    lo: Vec3,
    hi: Vec3,
    cell: f64,
    inflate: f64,
    start_r: f64,
    goal_r: f64,
    max_expansions: usize,
) -> Option<Vec<Vec3>> {
    let pos_of = |k: (i32, i32, i32)| -> Vec3 {
        [
            from[0] + f64::from(k.0) * cell,
            from[1] + f64::from(k.1) * cell,
            from[2] + f64::from(k.2) * cell,
        ]
    };
    let in_bounds = |p: Vec3| {
        (0..3).all(|axis| p[axis] >= lo[axis] && p[axis] <= hi[axis])
    };
    let snap_radius = (cell * 1.8).max(120.0);
    let mut open = BinaryHeap::new();
    let mut g_best: HashMap<(i32, i32, i32), f64> = HashMap::new();
    let mut parent: HashMap<(i32, i32, i32), (i32, i32, i32)> = HashMap::new();
    let start_key = (0, 0, 0);
    g_best.insert(start_key, 0.0);
    open.push(HeapItem {
        f_mm: (norm(sub(to, from)) * 1_000.0) as i64,
        g_mm: 0,
        node: start_key,
    });

    let mut dirs: Vec<(i32, i32, i32, f64)> = Vec::with_capacity(26);
    for dx in -1..=1 {
        for dy in -1..=1 {
            for dz in -1..=1 {
                if dx == 0 && dy == 0 && dz == 0 {
                    continue;
                }
                let step_m = ((dx * dx + dy * dy + dz * dz) as f64).sqrt() * cell;
                dirs.push((dx, dy, dz, step_m));
            }
        }
    }

    let mut expanded = 0usize;
    while let Some(HeapItem { g_mm, node, .. }) = open.pop() {
        let cur_g = g_best.get(&node).copied().unwrap_or(f64::INFINITY);
        if (g_mm as f64) > cur_g * 1_000.0 + 1.0 {
            continue;
        }
        let cur_p = pos_of(node);
        let to_dist = norm(sub(to, cur_p));
        let end_r = if node == start_key { start_r.min(goal_r) } else { goal_r };
        if to_dist <= snap_radius && world.segment_penetrates(cur_p, to, end_r).is_none() {
            let mut chain = vec![to];
            let mut k = node;
            while k != start_key {
                chain.push(pos_of(k));
                k = parent[&k];
            }
            chain.reverse();
            return Some(chain);
        }
        expanded += 1;
        if expanded >= max_expansions {
            return None;
        }
        let edge_r = if node == start_key { start_r } else { inflate };
        for &(dx, dy, dz, step_m) in &dirs {
            let nk = (node.0 + dx, node.1 + dy, node.2 + dz);
            let next_g = cur_g + step_m;
            if next_g >= g_best.get(&nk).copied().unwrap_or(f64::INFINITY) - 1e-6 {
                continue;
            }
            let np = pos_of(nk);
            if !in_bounds(np) {
                continue;
            }
            if world.point_clearance_m(np) < inflate {
                continue;
            }
            if world.segment_penetrates(cur_p, np, edge_r).is_some() {
                continue;
            }
            g_best.insert(nk, next_g);
            parent.insert(nk, node);
            let h = norm(sub(to, np)) * 1.15;
            open.push(HeapItem {
                f_mm: ((next_g + h) * 1_000.0) as i64,
                g_mm: (next_g * 1_000.0) as i64,
                node: nk,
            });
        }
    }
    None
}

fn string_pull(
    world: &WallWorld,
    from: Vec3,
    raw: &[Vec3],
    inflate: f64,
    start_r: f64,
    goal_r: f64,
) -> Vec<Vec3> {
    if raw.len() <= 1 {
        return raw.to_vec();
    }
    let mut full = Vec::with_capacity(raw.len() + 1);
    full.push(from);
    full.extend_from_slice(raw);

    let mut out = Vec::new();
    let mut i = 0usize;
    while i + 1 < full.len() {
        let mut best = i + 1;
        for j in (i + 2..full.len()).rev() {
            let leg_r = if i == 0 && j + 1 == full.len() {
                start_r.min(goal_r)
            } else if i == 0 {
                start_r
            } else if j + 1 == full.len() {
                goal_r
            } else {
                inflate
            };
            if world.segment_penetrates(full[i], full[j], leg_r).is_none() {
                best = j;
                break;
            }
        }
        out.push(full[best]);
        i = best;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn axis_box(center: Vec3, half: Vec3) -> OrientedBox {
        OrientedBox {
            center,
            axes: [[half[0], 0.0, 0.0], [0.0, half[1], 0.0], [0.0, 0.0, half[2]]],
        }
    }

    #[test]
    fn swept_segment_catches_thin_wall_and_clears_open_portal() {
        let wall = WallWorld::new(
            "wall-1",
            "Structure",
            vec![
                axis_box([0.0, -350.0, 0.0], [15.0, 250.0, 400.0]),
                axis_box([0.0, 350.0, 0.0], [15.0, 250.0, 400.0]),
            ],
        );
        // Through solid slab: caught even though slab is only 30 m thick and segment is 1,000 m long.
        let hit = wall.segment_penetrates([-500.0, 300.0, 0.0], [500.0, 300.0, 0.0], 28.3);
        assert!(hit.is_some_and(|d| d > 28.0), "expected wall penetration, got {hit:?}");
        // Through 200 m center portal (y in [-100, +100]): clear for 28.3 m ship.
        assert_eq!(wall.segment_penetrates([-500.0, 0.0, 0.0], [500.0, 0.0, 0.0], 28.3), None);
    }

    #[test]
    fn astar_wall_planner_threads_baffle_portal_with_zero_penetration() {
        let wall = WallWorld::new(
            "baffle",
            "Structure",
            vec![
                axis_box([0.0, -500.0, 0.0], [40.0, 400.0, 500.0]),
                axis_box([0.0, 500.0, 0.0], [40.0, 400.0, 500.0]),
                axis_box([0.0, 0.0, 500.0], [40.0, 900.0, 300.0]),
                axis_box([0.0, 0.0, -500.0], [40.0, 900.0, 300.0]),
            ],
        );
        let from = [-400.0, 450.0, 0.0];
        let to = [400.0, 450.0, 0.0];
        assert!(wall.segment_penetrates(from, to, 28.3).is_some());
        let (wps, radii) = plan_wall_path(&wall, from, to, 28.3).expect("portal path");
        assert_eq!(wps.len(), radii.len());
        assert_eq!(wps.last().copied(), Some(to));
        let mut prev = from;
        for wp in wps {
            assert_eq!(wall.segment_penetrates(prev, wp, 28.3), None);
            prev = wp;
        }
    }

    #[test]
    fn collision_shapes_roundtrip_matches_parse_collision_shapes_world() {
        let wall = WallWorld::new("hull", "Structure", vec![axis_box([1_000.0, 200.0, -50.0], [30.0, 80.0, 40.0])]);
        let ship_pos = [900.0, 0.0, 0.0];
        let json = wall.collision_shapes_json(ship_pos);
        let parsed = parse_collision_shapes_world(&json, ship_pos).unwrap();
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].boxes.len(), 1);
        assert!(norm(sub(parsed[0].boxes[0].center, [1_000.0, 200.0, -50.0])) < 1e-6);
    }
}

//! Solar shadow solver and umbra geometry for EVE Frontier.
//!
//! Computes safe shade points behind nearby static collision hulls (`spheres`, `boxes`, and convex
//! `faces`), checks whether any world point is occluded from the sun, and generates extruded
//! shadow-volume edges for Ghost Glass visualization.

use crate::safety_filter::point_to_segment_distance;
use crate::shapes::{Hull, Vec3, add, cross, dot, norm, normalize, scale, sub};
use crate::thermal::star_external_temp_k;

/// How far a ship reaches to each side of the line it flies.
pub const SHIP_REACH_M: f64 = 25.0;

/// Options controlling solar shadow candidate selection.
#[derive(Debug, Clone)]
pub struct ShadowOptions {
    /// Minimum stand-off distance from any solid hull surface (metres).
    pub clearance_m: f64,
    /// Ship bounding radius (metres), used to size the 5-ray deep-umbra pad independently of
    /// `clearance_m`.
    pub ship_radius_m: f64,
    /// Set to `true` when the live temperature sensor already reads direct sunlight (> 300 K),
    /// disabling the 0 m stay-put branch so stale or offset geometry never traps a fleeing guard.
    pub measured_sunlit: bool,
    /// Dynamic object `ball_id`s (for example from `list_ships`) that must never be used as shade.
    pub exclude_ball_ids: Vec<String>,
}

impl ShadowOptions {
    pub fn new(clearance_m: f64) -> Self {
        Self {
            clearance_m,
            ship_radius_m: 24.5,
            measured_sunlit: false,
            exclude_ball_ids: Vec::new(),
        }
    }
}

/// A ranked safe shadow destination behind one static hull.
#[derive(Debug, Clone, PartialEq)]
pub struct ShadowCandidate {
    pub ball_id: String,
    pub type_name: String,
    pub point: Vec3,
    pub distance_m: f64,
    pub clearance_m: f64,
    pub deep_umbra: bool,
}

/// Returns the world point nearest `ship` that sits in some static hull's umbra with at least
/// `clearance_m` metres of clearance from every static hull surface, or `None` if no occluding
/// hull exists. All positions (`sun`, `ship`, and `hulls`) are in world metres.
pub fn shadow_point(
    sun: [f64; 3],
    ship: [f64; 3],
    hulls: &[Hull],
    clearance_m: f64,
) -> Option<[f64; 3]> {
    shadow_candidates(sun, ship, hulls, clearance_m)
        .into_iter()
        .next()
        .map(|c| c.point)
}

/// Returns whether a ray from `point` strictly toward `sun` intersects any static occluding hull.
/// Rocks or boxes behind `point` along `+sun_dir` are ignored.
pub fn is_in_shadow(sun: [f64; 3], point: [f64; 3], hulls: &[Hull]) -> bool {
    let Some(basis) = SunBasis::from_sun_and_origin(sun, point) else {
        return false;
    };
    let scene = PreparedScene::build(hulls, point, &basis, &[], false);
    scene.has_sunward_occluder(0.0, 0.0, 0.0).is_some()
}

/// Returns whether `point` is occluded by static hulls from EVERY star in `suns`.
/// Returns `false` if `suns` is empty.
pub fn is_in_shadow_all_suns(suns: &[Vec3], point: [f64; 3], hulls: &[Hull]) -> bool {
    !suns.is_empty() && suns.iter().all(|&sun| is_in_shadow(sun, point, hulls))
}

/// Maximum sideways offset (m) searched when estimating the way round a blocked straight line.
const MAX_AROUND_RADIUS_M: f64 = 25_000.0;
/// Number of primitives grouped per chunk AABB in `ShadowScene`.
const SOLID_CHUNK_SIZE: usize = 32;

/// Whether a straight line from `from` to `to` is clear of solid matter, or how far round the
/// nearest edge a ship must fly.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WayClearance {
    /// The straight line keeps `beside_m` off every solid; shade along it can be credited.
    Open,
    /// Something solid crosses the straight line; the shortest clear way found around its edge has
    /// this length in metres (at least `norm(to - from)`).
    Around(f64),
    /// Something solid crosses the straight line and no clear passage was found within reach.
    Shut,
}

/// The shadows that a set of static hulls throws, prepared once and then asked about many points.
///
/// The rays to a star are taken as parallel to the one from `origin`. At a distance `r` from `origin` a
/// shadow edge is off by at most `r * r / star distance`: 0.2 m at 50 km, with the star 15 million km away.
pub struct ShadowScene {
    origin: Vec3,
    suns: Vec<SunScene>,
    hulls: Vec<Hull>,
    solids: Vec<SolidEntry>,
    chunks: Vec<SolidChunk>,
}

struct SolidEntry {
    center: Vec3,
    radius: f64,
    min: Vec3,
    max: Vec3,
    hull_idx: usize,
    geom: SolidGeom,
}

enum SolidGeom {
    Sphere {
        radius: f64,
    },
    Box {
        box_idx: usize,
        inv_axes: Option<[[f64; 3]; 3]>,
        unit_axes: [(Vec3, f64); 3],
    },
    Face {
        face_idx: usize,
    },
}

struct SolidChunk {
    min: Vec3,
    max: Vec3,
    start: usize,
    end: usize,
}

struct SunScene {
    star: Vec3,
    frostline_m: f64,
    basis: SunBasis,
    scene: PreparedScene,
}

impl ShadowScene {
    /// `suns` holds each star's place and frostline, `hulls` and `origin` are in world metres.
    pub fn build(origin: Vec3, suns: &[(Vec3, f64)], hulls: &[Hull]) -> Self {
        let suns = suns
            .iter()
            .filter_map(|&(star, frostline_m)| {
                let basis = SunBasis::from_sun_and_origin(star, origin)?;
                let scene = PreparedScene::build(hulls, origin, &basis, &[], false);
                Some(SunScene { star, frostline_m, basis, scene })
            })
            .collect();
        let hulls = hulls.to_vec();
        let (solids, chunks) = build_solid_index(&hulls);
        Self { origin, suns, hulls, solids, chunks }
    }

    /// Whether a ship that reaches `beside_m` to each side gets from one point straight to the other without touching
    /// anything solid.
    pub fn is_way_open(&self, from: Vec3, to: Vec3, beside_m: f64) -> bool {
        let Some(basis) = SunBasis::from_sun_and_origin(from, to) else {
            return true;
        };
        let far_m = norm(sub(to, from));
        !self.any_solid_hits_segment(from, to, &basis, far_m, beside_m, false)
    }

    fn is_way_open_from_endpoints(&self, from: Vec3, to: Vec3, beside_m: f64) -> bool {
        let Some(basis) = SunBasis::from_sun_and_origin(from, to) else {
            return true;
        };
        let far_m = norm(sub(to, from));
        !self.any_solid_hits_segment(from, to, &basis, far_m, beside_m, true)
    }

    /// Checks whether the straight line `from -> to` is clear of solids with `beside_m` lateral
    /// clearance, and when blocked estimates the shortest clear path length around the nearest
    /// edge. Every `WayClearance::Around(len)` is the Euclidean length of a collision-free
    /// polyline verified against all static solids in the scene. Solids already standing closer
    /// than `beside_m` to `from` or `to` are checked with the clearance actually available at
    /// those endpoints so departing away from a close wall or rock does not report `Shut`.
    pub fn way_clearance(&self, from: Vec3, to: Vec3, beside_m: f64) -> WayClearance {
        let Some(basis) = SunBasis::from_sun_and_origin(from, to) else {
            return WayClearance::Open;
        };
        let far_m = norm(sub(to, from));
        let (blocking, hit_w_min, hit_w_max) =
            self.collect_blocking_solids(from, to, &basis, far_m, beside_m, true);
        if blocking.is_empty() {
            return WayClearance::Open;
        }
        let pad = beside_m + 2.0;
        let mut best_len: Option<f64> = None;

        // Candidate generator A: exact expanded-edge wraps for blocking boxes and tangent wraps
        // for blocking spheres. Handles arbitrarily tilted walls and thick blocks accurately.
        for &idx in &blocking {
            let entry = &self.solids[idx];
            match entry.geom {
                SolidGeom::Box { box_idx, .. } => {
                    let b = &self.hulls[entry.hull_idx].boxes[box_idx];
                    self.try_box_detours(from, to, b, beside_m, pad, &mut best_len);
                }
                SolidGeom::Sphere { radius } => {
                    self.try_sphere_detours(
                        from,
                        to,
                        &basis,
                        far_m,
                        entry.center,
                        radius,
                        beside_m,
                        pad,
                        &mut best_len,
                    );
                }
                SolidGeom::Face { .. } => {}
            }
        }

        // Candidate generator B: 16-angle geometric radial sweep with branch-and-bound pruning
        // and binary search refinement. Handles multi-box walls and convex-face meshes (Creches).
        let w1 = (hit_w_min - pad).max(-far_m);
        let w2 = (hit_w_max + pad).min(0.0);
        let w_mid = 0.5 * (w1 + w2);
        let d_from_w = (w1 + far_m).max(0.0);
        let d_mid_w = (w2 - w1).max(0.0);
        let d_to_w = (-w2).max(0.0);
        const ANGLES: usize = 16;
        const RADII: [f64; 10] = [
            50.0, 100.0, 200.0, 400.0, 800.0, 1_600.0, 3_200.0, 6_400.0, 12_800.0,
            MAX_AROUND_RADIUS_M,
        ];
        for angle_idx in 0..ANGLES {
            let theta = std::f64::consts::TAU * (angle_idx as f64) / (ANGLES as f64);
            let (sin_t, cos_t) = theta.sin_cos();
            let rad = add(scale(basis.u, cos_t), scale(basis.v, sin_t));
            let mut last_blocked_r = 0.0_f64;
            let mut first_clear_r: Option<f64> = None;
            for &r in &RADII {
                let lb = d_from_w.hypot(r) + d_mid_w + d_to_w.hypot(r);
                if best_len.is_some_and(|best| lb >= best) {
                    break;
                }
                if self.try_radial_detour(from, to, &basis, rad, r, w1, w2, w_mid, beside_m, &mut best_len) {
                    first_clear_r = Some(r);
                    break;
                }
                last_blocked_r = r;
            }
            if let Some(mut hi) = first_clear_r {
                let mut lo = last_blocked_r;
                for _ in 0..6 {
                    let mid = 0.5 * (lo + hi);
                    let lb = d_from_w.hypot(mid) + d_mid_w + d_to_w.hypot(mid);
                    if best_len.is_some_and(|best| lb >= best) {
                        break;
                    }
                    if self.try_radial_detour(from, to, &basis, rad, mid, w1, w2, w_mid, beside_m, &mut best_len) {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
            }
        }

        match best_len {
            Some(len_m) => WayClearance::Around(len_m.max(far_m)),
            None => WayClearance::Shut,
        }
    }

    fn any_solid_hits_segment(
        &self,
        from: Vec3,
        to: Vec3,
        basis: &SunBasis,
        far_m: f64,
        beside_m: f64,
        relax_endpoints: bool,
    ) -> bool {
        let pad = beside_m + 1e-3;
        for chunk in &self.chunks {
            if !segment_hits_aabb(from, to, chunk.min, chunk.max, pad) {
                continue;
            }
            for entry in &self.solids[chunk.start..chunk.end] {
                if self
                    .solid_hit_interval(entry, from, to, basis, far_m, beside_m, relax_endpoints)
                    .is_some()
                {
                    return true;
                }
            }
        }
        false
    }

    fn collect_blocking_solids(
        &self,
        from: Vec3,
        to: Vec3,
        basis: &SunBasis,
        far_m: f64,
        beside_m: f64,
        relax_endpoints: bool,
    ) -> (Vec<usize>, f64, f64) {
        let pad = beside_m + 1e-3;
        let mut blocking = Vec::new();
        let mut hit_w_min = 0.0_f64;
        let mut hit_w_max = -far_m;
        for chunk in &self.chunks {
            if !segment_hits_aabb(from, to, chunk.min, chunk.max, pad) {
                continue;
            }
            for (offset, entry) in self.solids[chunk.start..chunk.end].iter().enumerate() {
                if let Some((enter_w, leave_w)) =
                    self.solid_hit_interval(entry, from, to, basis, far_m, beside_m, relax_endpoints)
                {
                    blocking.push(chunk.start + offset);
                    hit_w_min = hit_w_min.min(enter_w.max(-far_m));
                    hit_w_max = hit_w_max.max(leave_w.min(0.0));
                }
            }
        }
        (blocking, hit_w_min, hit_w_max)
    }

    fn solid_point_distance_capped(&self, entry: &SolidEntry, p: Vec3, cap: f64) -> f64 {
        let aabb_d = point_to_aabb_distance(p, entry.min, entry.max);
        if aabb_d >= cap {
            return cap;
        }
        match &entry.geom {
            SolidGeom::Sphere { radius } => (norm(sub(p, entry.center)) - *radius).max(0.0).min(cap),
            SolidGeom::Box { box_idx, unit_axes, .. } => {
                let d = sub(p, entry.center);
                let (u0, l0) = unit_axes[0];
                let (u1, l1) = unit_axes[1];
                let (u2, l2) = unit_axes[2];
                if l0 > 1e-9
                    && l1 > 1e-9
                    && l2 > 1e-9
                    && dot(u0, u1).abs() < 1e-6
                    && dot(u0, u2).abs() < 1e-6
                    && dot(u1, u2).abs() < 1e-6
                {
                    let e0 = (dot(d, u0).abs() - l0).max(0.0);
                    let e1 = (dot(d, u1).abs() - l1).max(0.0);
                    let e2 = (dot(d, u2).abs() - l2).max(0.0);
                    norm([e0, e1, e2]).min(cap)
                } else {
                    let axes = self.hulls[entry.hull_idx].boxes[*box_idx].axes;
                    let mut best = aabb_d;
                    for i in 0..3 {
                        let j = (i + 1) % 3;
                        let k = (i + 2) % 3;
                        if let Some(n) = normalize(cross(axes[j], axes[k])) {
                            let half = dot(axes[i], n).abs();
                            let excess = (dot(d, n).abs() - half).max(0.0);
                            best = best.max(excess);
                        }
                    }
                    best.min(cap)
                }
            }
            SolidGeom::Face { .. } => aabb_d.min(cap),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn solid_hit_interval(
        &self,
        entry: &SolidEntry,
        from: Vec3,
        to: Vec3,
        basis: &SunBasis,
        far_m: f64,
        beside_m: f64,
        relax_endpoints: bool,
    ) -> Option<(f64, f64)> {
        let eff_beside = if relax_endpoints && beside_m > 0.0 {
            let d_from = self.solid_point_distance_capped(entry, from, beside_m);
            let d_to = self.solid_point_distance_capped(entry, to, beside_m);
            let end_d = d_from.min(d_to);
            if end_d < beside_m { (end_d - 0.5).max(0.0) } else { beside_m }
        } else {
            beside_m
        };
        let pad = eff_beside + 1e-3;
        if !segment_hits_aabb(from, to, entry.min, entry.max, pad)
            || point_to_segment_distance(entry.center, from, to) > entry.radius + pad
        {
            return None;
        }
        let rays_all = [
            (0.0, 0.0),
            (eff_beside, 0.0),
            (-eff_beside, 0.0),
            (0.0, eff_beside),
            (0.0, -eff_beside),
        ];
        let rays: &[(f64, f64)] = if eff_beside <= 1e-6 { &rays_all[..1] } else { &rays_all };
        let mut hit: Option<(f64, f64)> = None;
        let mut record = |enters_w: f64, leaves_w: f64| {
            if enters_w < 0.0 && leaves_w > -far_m {
                hit = Some(match hit {
                    Some((lo, hi)) => (lo.min(enters_w), hi.max(leaves_w)),
                    None => (enters_w, leaves_w),
                });
            }
        };
        match &entry.geom {
            SolidGeom::Sphere { radius } => {
                let c = sub(entry.center, to);
                let bu = dot(c, basis.u);
                let bv = dot(c, basis.v);
                let bw = dot(c, basis.w);
                let r2 = radius * radius;
                for &(qu, qv) in rays {
                    let du = qu - bu;
                    let dv = qv - bv;
                    let rem = r2 - du * du - dv * dv;
                    if rem >= 0.0 {
                        let h = rem.sqrt();
                        record(bw - h, bw + h);
                    }
                }
            }
            SolidGeom::Box { inv_axes, unit_axes, .. } => {
                let c = sub(entry.center, to);
                for &(qu, qv) in rays {
                    let origin = add(scale(basis.u, qu), scale(basis.v, qv));
                    if let Some((enters_w, leaves_w)) =
                        ray_obb_interval(origin, basis.w, c, *inv_axes, unit_axes)
                    {
                        record(enters_w, leaves_w);
                    }
                }
            }
            SolidGeom::Face { face_idx } => {
                let face = &self.hulls[entry.hull_idx].faces[*face_idx];
                let corners: Vec<Vec3> = face
                    .corners
                    .iter()
                    .map(|&p| sub(p, to))
                    .map(|c| [dot(c, basis.u), dot(c, basis.v), dot(c, basis.w)])
                    .collect();
                let mut low = [f64::INFINITY; 3];
                let mut high = [f64::NEG_INFINITY; 3];
                for c in &corners {
                    for axis in 0..3 {
                        low[axis] = low[axis].min(c[axis]);
                        high[axis] = high[axis].max(c[axis]);
                    }
                }
                let outline = convex_outline(corners.clone());
                if outline.len() < 3 {
                    return None;
                }
                let bu = 0.5 * (low[0] + high[0]);
                let bv = 0.5 * (low[1] + high[1]);
                let bw = 0.5 * (low[2] + high[2]);
                let eu = 0.5 * (high[0] - low[0]);
                let ev = 0.5 * (high[1] - low[1]);
                let ew = 0.5 * (high[2] - low[2]);
                for &(qu, qv) in rays {
                    if (qu - bu).abs() > eu + 1e-9 || (qv - bv).abs() > ev + 1e-9 {
                        continue;
                    }
                    if let Some(start) = triangle_around(qu, qv, &outline) {
                        let exit = surface_w(qu, qv, start, &corners, 1.0).unwrap_or(bw + ew);
                        let enter = surface_w(qu, qv, start, &corners, -1.0).unwrap_or(bw - ew);
                        record(enter, exit);
                    }
                }
            }
        }
        hit
    }

    fn try_polyline(&self, pts: &[Vec3], beside_m: f64, best_len: &mut Option<f64>) -> bool {
        let mut total = 0.0_f64;
        for seg in pts.windows(2) {
            total += norm(sub(seg[1], seg[0]));
        }
        if best_len.is_some_and(|best| total >= best) {
            return false;
        }
        for seg in pts.windows(2) {
            if !self.is_way_open_from_endpoints(seg[0], seg[1], beside_m) {
                return false;
            }
        }
        *best_len = Some(total);
        true
    }

    fn try_box_detours(
        &self,
        from: Vec3,
        to: Vec3,
        b: &crate::shapes::OrientedBox,
        beside_m: f64,
        pad: f64,
        best_len: &mut Option<f64>,
    ) {
        let axes = b.axes;
        let mut exp = [[0.0; 3]; 3];
        for i in 0..3 {
            let j = (i + 1) % 3;
            let k = (i + 2) % 3;
            let Some(face_n) = normalize(cross(axes[j], axes[k])) else {
                return;
            };
            let half_thick = dot(axes[i], face_n).abs();
            if half_thick <= 1e-6 {
                return;
            }
            exp[i] = scale(axes[i], 1.0 + pad / half_thick);
        }
        let from_rel = sub(from, b.center);
        let to_rel = sub(to, b.center);
        const PHI_INV: f64 = 0.618_033_988_749_894_9;
        for i in 0..3 {
            for j in 0..3 {
                if j == i {
                    continue;
                }
                let k = 3 - i - j;
                let sign_j = if dot(from_rel, exp[j]) <= dot(to_rel, exp[j]) {
                    -1.0
                } else {
                    1.0
                };
                for s in [-1.0_f64, 1.0] {
                    let base = add(b.center, scale(exp[i], s));
                    let a0 = add(base, scale(exp[j], sign_j));
                    let b0 = add(base, scale(exp[j], -sign_j));
                    let cost = |t: f64| {
                        let off = scale(exp[k], t);
                        norm(sub(add(a0, off), from)) + norm(sub(to, add(b0, off)))
                    };
                    let mut lo = -1.0_f64;
                    let mut hi = 1.0_f64;
                    let mut c1 = hi - PHI_INV * (hi - lo);
                    let mut c2 = lo + PHI_INV * (hi - lo);
                    let mut f1 = cost(c1);
                    let mut f2 = cost(c2);
                    for _ in 0..16 {
                        if f1 < f2 {
                            hi = c2;
                            c2 = c1;
                            f2 = f1;
                            c1 = hi - PHI_INV * (hi - lo);
                            f1 = cost(c1);
                        } else {
                            lo = c1;
                            c1 = c2;
                            f1 = f2;
                            c2 = lo + PHI_INV * (hi - lo);
                            f2 = cost(c2);
                        }
                    }
                    let t_opt = 0.5 * (lo + hi);
                    let off = scale(exp[k], t_opt);
                    let p1 = add(a0, off);
                    let p2 = add(b0, off);
                    self.try_polyline(&[from, p1, p2, to], beside_m, best_len);
                    self.try_polyline(&[from, p1, to], beside_m, best_len);
                    self.try_polyline(&[from, p2, to], beside_m, best_len);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn try_sphere_detours(
        &self,
        from: Vec3,
        to: Vec3,
        basis: &SunBasis,
        far_m: f64,
        center: Vec3,
        radius: f64,
        beside_m: f64,
        pad: f64,
        best_len: &mut Option<f64>,
    ) {
        let c_proj = dot(sub(center, from), basis.w);
        let x1 = -c_proj;
        let x2 = far_m - c_proj;
        let c_off = sub(sub(from, center), scale(basis.w, x1));
        let y0 = norm(c_off);
        let e1 = if y0 > 1e-6 { scale(c_off, 1.0 / y0) } else { basis.u };
        let r1 = x1.hypot(y0);
        let r2 = x2.hypot(y0);
        let end_pad = (r1 - radius - 0.5).min(r2 - radius - 0.5).min(pad);
        if end_pad <= 0.0 {
            return;
        }
        let r_eff = radius + end_pad;
        let phi1 = (r_eff / r1).clamp(-1.0, 1.0).acos();
        let phi2 = (r_eff / r2).clamp(-1.0, 1.0).acos();
        for (side_e, sy) in [(e1, y0), (scale(e1, -1.0), -y0)] {
            let mut a1 = sy.atan2(x1);
            let a2 = sy.atan2(x2);
            if a1 < a2 {
                a1 += std::f64::consts::TAU;
            }
            let t1 = a1 - phi1;
            let t2 = a2 + phi2;
            let arc = t1 - t2;
            if arc <= 1e-6 || arc >= std::f64::consts::TAU - 1e-6 {
                continue;
            }
            let segs = if arc >= std::f64::consts::PI { 3 } else { 2 };
            let step = arc / (segs as f64);
            let r_out = r_eff / (0.5 * step).cos();
            let mut pts = Vec::with_capacity(segs + 2);
            pts.push(from);
            for s in 0..segs {
                let ang = t1 - step * (s as f64 + 0.5);
                let (sin_a, cos_a) = ang.sin_cos();
                pts.push(add(
                    center,
                    add(scale(basis.w, r_out * cos_a), scale(side_e, r_out * sin_a)),
                ));
            }
            pts.push(to);
            self.try_polyline(&pts, beside_m, best_len);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn try_radial_detour(
        &self,
        from: Vec3,
        to: Vec3,
        basis: &SunBasis,
        rad: Vec3,
        r: f64,
        w1: f64,
        w2: f64,
        w_mid: f64,
        beside_m: f64,
        best_len: &mut Option<f64>,
    ) -> bool {
        let side = scale(rad, r);
        let p1 = add(to, add(side, scale(basis.w, w1)));
        if (w2 - w1) <= 1.0 {
            return self.try_polyline(&[from, p1, to], beside_m, best_len);
        }
        let p2 = add(to, add(side, scale(basis.w, w2)));
        let mut ok = self.try_polyline(&[from, p1, p2, to], beside_m, best_len);
        let pm = add(to, add(side, scale(basis.w, w_mid)));
        ok |= self.try_polyline(&[from, pm, to], beside_m, best_len);
        ok
    }

    /// Whether solid matter stands between `pos` and every star. A hull around `pos` shades it only
    /// with its pieces on the way to the star, never by its bounding box.
    pub fn is_point_shaded(&self, pos: Vec3) -> bool {
        !self.suns.is_empty() && self.suns.iter().all(|sun| sun.shades(self.origin, pos))
    }

    /// The shade nearest to `from`, about, that reaches `margin_m` around the ship there and is `clearance_m` off
    /// anything solid. It is `within_m`, but not where the ship is already. Unlike [`shadow_candidates`], which looks
    /// behind the whole of each hull, this also finds the shade between the walls of a hollow structure.
    pub fn nearest_shade(&self, from: Vec3, margin_m: f64, clearance_m: f64, within_m: f64) -> Option<Vec3> {
        const WAYS: usize = 96;
        let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
        let way = |i: usize| {
            let y = 1.0 - (2 * i + 1) as f64 / WAYS as f64;
            let (sin, cos) = (golden * i as f64).sin_cos();
            let level = (1.0 - y * y).sqrt();
            [cos * level, y, sin * level]
        };
        let is_good = |place: &Vec3| {
            let at = sub(*place, self.origin);
            self.suns.iter().all(|sun| {
                let [u, v, w] = [sun.basis.u, sun.basis.v, sun.basis.w].map(|axis| dot(at, axis));
                sun.scene.in_padded_umbra(u, v, w, margin_m)
                    && sun.scene.min_dist_and_push(u, v, w, clearance_m).0 >= clearance_m
            })
        };
        std::iter::successors(Some(250.0_f64), |far_m| Some(far_m * 1.25))
            .take_while(|&far_m| far_m <= within_m)
            .find_map(|far_m| (0..WAYS).map(|i| add(from, scale(way(i), far_m))).find(is_good))
    }

    /// The outside temperature at `pos` from the stars that reach it, `SHADOW_TEMP_K` when none does.
    pub fn external_temp_k(&self, pos: Vec3) -> f64 {
        let light: Vec<_> = self
            .suns
            .iter()
            .filter(|sun| !sun.shades(self.origin, pos))
            .map(|sun| (sun.frostline_m, norm(sub(pos, sun.star)), f64::INFINITY))
            .collect();
        star_external_temp_k(&light)
    }
}

impl SunScene {
    fn shades(&self, origin: Vec3, pos: Vec3) -> bool {
        let at = sub(pos, origin);
        let (u, v, w) = (dot(at, self.basis.u), dot(at, self.basis.v), dot(at, self.basis.w));
        self.scene.has_sunward_occluder(u, v, w).is_some()
    }
}

fn build_solid_index(hulls: &[Hull]) -> (Vec<SolidEntry>, Vec<SolidChunk>) {
    let mut solids = Vec::new();
    for (hull_idx, hull) in hulls.iter().enumerate() {
        if !hull.is_static_occluder() {
            continue;
        }
        for s in &hull.spheres {
            if s.radius <= 0.0 {
                continue;
            }
            let r = s.radius;
            solids.push(SolidEntry {
                center: s.center,
                radius: r,
                min: [s.center[0] - r, s.center[1] - r, s.center[2] - r],
                max: [s.center[0] + r, s.center[1] + r, s.center[2] + r],
                hull_idx,
                geom: SolidGeom::Sphere { radius: r },
            });
        }
        for (box_idx, b) in hull.boxes.iter().enumerate() {
            let mut min = [0.0; 3];
            let mut max = [0.0; 3];
            for d in 0..3 {
                let ext = b.axes[0][d].abs() + b.axes[1][d].abs() + b.axes[2][d].abs();
                min[d] = b.center[d] - ext;
                max[d] = b.center[d] + ext;
            }
            let inv_axes = invert_3x3_cols(b.axes);
            let unit_axes = b.axes.map(|a| {
                let l = norm(a);
                if l > 1e-12 { (scale(a, 1.0 / l), l) } else { ([0.0; 3], 0.0) }
            });
            solids.push(SolidEntry {
                center: b.center,
                radius: b.bounding_radius(),
                min,
                max,
                hull_idx,
                geom: SolidGeom::Box { box_idx, inv_axes, unit_axes },
            });
        }
        for (face_idx, f) in hull.faces.iter().enumerate() {
            if f.corners.len() < 3 {
                continue;
            }
            let mut min = [f64::INFINITY; 3];
            let mut max = [f64::NEG_INFINITY; 3];
            for c in &f.corners {
                for d in 0..3 {
                    min[d] = min[d].min(c[d]);
                    max[d] = max[d].max(c[d]);
                }
            }
            let center = [
                0.5 * (min[0] + max[0]),
                0.5 * (min[1] + max[1]),
                0.5 * (min[2] + max[2]),
            ];
            let radius = f
                .corners
                .iter()
                .map(|&c| norm(sub(c, center)))
                .fold(0.0_f64, f64::max);
            solids.push(SolidEntry {
                center,
                radius,
                min,
                max,
                hull_idx,
                geom: SolidGeom::Face { face_idx },
            });
        }
    }

    if solids.len() > SOLID_CHUNK_SIZE {
        let mut smin = [f64::INFINITY; 3];
        let mut smax = [f64::NEG_INFINITY; 3];
        for s in &solids {
            for d in 0..3 {
                smin[d] = smin[d].min(s.center[d]);
                smax[d] = smax[d].max(s.center[d]);
            }
        }
        let span = [
            (smax[0] - smin[0]).max(1.0),
            (smax[1] - smin[1]).max(1.0),
            (smax[2] - smin[2]).max(1.0),
        ];
        solids.sort_unstable_by_key(|s| {
            let q = |d: usize| -> u32 {
                (((s.center[d] - smin[d]) / span[d]).clamp(0.0, 1.0) * 1023.0) as u32
            };
            part1by2(q(0)) | (part1by2(q(1)) << 1) | (part1by2(q(2)) << 2)
        });
    }

    let mut chunks = Vec::with_capacity(solids.len().div_ceil(SOLID_CHUNK_SIZE));
    for start in (0..solids.len()).step_by(SOLID_CHUNK_SIZE) {
        let end = (start + SOLID_CHUNK_SIZE).min(solids.len());
        let mut min = [f64::INFINITY; 3];
        let mut max = [f64::NEG_INFINITY; 3];
        for s in &solids[start..end] {
            for d in 0..3 {
                min[d] = min[d].min(s.min[d]);
                max[d] = max[d].max(s.max[d]);
            }
        }
        chunks.push(SolidChunk { min, max, start, end });
    }
    (solids, chunks)
}

#[inline]
fn part1by2(mut n: u32) -> u32 {
    n &= 0x0000_03ff;
    n = (n ^ (n << 16)) & 0xff00_00ff;
    n = (n ^ (n << 8)) & 0x0300_f00f;
    n = (n ^ (n << 4)) & 0x030c_30c3;
    n = (n ^ (n << 2)) & 0x0924_9249;
    n
}

#[inline]
fn point_to_aabb_distance(p: Vec3, min: Vec3, max: Vec3) -> f64 {
    let mut sum = 0.0_f64;
    for i in 0..3 {
        let d = if p[i] < min[i] {
            min[i] - p[i]
        } else if p[i] > max[i] {
            p[i] - max[i]
        } else {
            0.0
        };
        sum += d * d;
    }
    sum.sqrt()
}

#[inline]
fn segment_hits_aabb(a: Vec3, b: Vec3, min: Vec3, max: Vec3, pad: f64) -> bool {
    let d = sub(b, a);
    let mut tmin = 0.0_f64;
    let mut tmax = 1.0_f64;
    for i in 0..3 {
        let lo = min[i] - pad;
        let hi = max[i] + pad;
        if d[i].abs() <= 1e-12 {
            if a[i] < lo || a[i] > hi {
                return false;
            }
        } else {
            let inv = 1.0 / d[i];
            let mut t1 = (lo - a[i]) * inv;
            let mut t2 = (hi - a[i]) * inv;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            tmin = tmin.max(t1);
            tmax = tmax.min(t2);
            if tmin > tmax {
                return false;
            }
        }
    }
    true
}

/// Returns ranked safe shadow candidates that are dark for EVERY star in `suns` (for binary and
/// multi-star systems where stars S1 and S2 sit on different bearings).
/// Searches both the nearest star's shadow basis and the multi-star anti-sun bisector basis,
/// keeping only points occluded from every star in `suns`.
pub fn shadow_candidates_multi_sun(
    suns: &[Vec3],
    ship: [f64; 3],
    hulls: &[Hull],
    opts: &ShadowOptions,
) -> Vec<ShadowCandidate> {
    let Some(&primary) = suns
        .iter()
        .min_by(|a, b| norm(sub(**a, ship)).total_cmp(&norm(sub(**b, ship))))
    else {
        return Vec::new();
    };
    if suns.len() == 1 {
        return shadow_candidates_with_options(primary, ship, hulls, opts);
    }
    let mut bases = vec![primary];
    let mut sum_away = [0.0; 3];
    for &s in suns {
        if let Some(u) = normalize(sub(ship, s)) {
            sum_away = add(sum_away, u);
        }
    }
    let mut out: Vec<ShadowCandidate> = Vec::new();
    if let Some(bisector_away) = normalize(sum_away) {
        let bisector_sun = sub(ship, scale(bisector_away, 1.0e12));
        bases.push(bisector_sun);
        // Also test the center of each static hull's bisector umbra (not just the rim nearest
        // `ship`, which can step outside one star's cone when the two stars diverge by 20-40 deg).
        if let Some(basis) = SunBasis::from_sun_and_origin(bisector_sun, ship) {
            let clearance = opts.clearance_m.max(0.0);
            let deep_pad = opts.ship_radius_m.max(1.0);
            let scene = PreparedScene::build(
                hulls,
                ship,
                &basis,
                &opts.exclude_ball_ids,
                opts.measured_sunlit,
            );
            for &(hull_idx, cu, cv) in &scene.hull_centroids {
                let Some((exit_w, _)) = scene.has_sunward_occluder(cu, cv, f64::INFINITY) else {
                    continue;
                };
                let qw = scene.push_clear_w(cu, cv, exit_w + clearance, clearance);
                let (md, _) = scene.min_dist_and_push(cu, cv, qw, clearance);
                if md < clearance - 1e-3 {
                    continue;
                }
                let pt = basis.to_world(ship, cu, cv, qw);
                if is_in_shadow_all_suns(suns, pt, hulls) {
                    let h = &hulls[hull_idx];
                    let cand = ShadowCandidate {
                        ball_id: h.ball_id.clone(),
                        type_name: h.type_name.clone(),
                        point: pt,
                        distance_m: norm(sub(pt, ship)),
                        clearance_m: md,
                        deep_umbra: scene.in_padded_umbra(cu, cv, qw, deep_pad),
                    };
                    out.push(cand);
                }
            }
        }
    }
    for sun_basis in bases {
        for cand in shadow_candidates_with_options(sun_basis, ship, hulls, opts) {
            if !is_in_shadow_all_suns(suns, cand.point, hulls) {
                continue;
            }
            if let Some(existing) = out.iter_mut().find(|e| e.ball_id == cand.ball_id) {
                if cand.distance_m < existing.distance_m {
                    *existing = cand;
                }
            } else {
                out.push(cand);
            }
        }
    }
    out.sort_by(|a, b| a.distance_m.total_cmp(&b.distance_m));
    out
}

/// Returns the best safe shadow point for each static occluding hull, ordered nearest to `ship`
/// first, using default `ShadowOptions::new(clearance_m)`.
pub fn shadow_candidates(
    sun: [f64; 3],
    ship: [f64; 3],
    hulls: &[Hull],
    clearance_m: f64,
) -> Vec<ShadowCandidate> {
    shadow_candidates_with_options(sun, ship, hulls, &ShadowOptions::new(clearance_m))
}

/// Returns ranked safe shadow candidates using full `ShadowOptions` (`ship_radius_m`,
/// `measured_sunlit`, and `exclude_ball_ids`).
pub fn shadow_candidates_with_options(
    sun: [f64; 3],
    ship: [f64; 3],
    hulls: &[Hull],
    opts: &ShadowOptions,
) -> Vec<ShadowCandidate> {
    let clearance = opts.clearance_m.max(0.0);
    let Some(basis) = SunBasis::from_sun_and_origin(sun, ship) else {
        return Vec::new();
    };
    let scene = PreparedScene::build(
        hulls,
        ship,
        &basis,
        &opts.exclude_ball_ids,
        opts.measured_sunlit,
    );
    if scene.prims.is_empty() {
        return Vec::new();
    }

    let deep_pad = opts.ship_radius_m.max(1.0);
    let mut results = Vec::new();
    let mut stay_put_hull: Option<usize> = None;

    // Only consider staying put when the caller has NOT measured direct sunlight.
    if !opts.measured_sunlit
        && let Some((exit_w, hull_idx)) = scene.has_sunward_occluder(0.0, 0.0, 0.0)
    {
        let deep = scene.in_padded_umbra(0.0, 0.0, 0.0, deep_pad);
        let (md, push_w) = scene.min_dist_and_push(0.0, 0.0, 0.0, clearance);
        if md >= clearance - 1e-6 {
            let h = &hulls[hull_idx];
            results.push(ShadowCandidate {
                ball_id: h.ball_id.clone(),
                type_name: h.type_name.clone(),
                point: ship,
                distance_m: 0.0,
                clearance_m: md,
                deep_umbra: deep,
            });
            stay_put_hull = Some(hull_idx);
        } else {
            let qw = scene.push_clear_w(0.0, 0.0, push_w.max(exit_w + clearance), clearance);
            let (final_md, _) = scene.min_dist_and_push(0.0, 0.0, qw, clearance);
            if final_md >= clearance - 1e-3 {
                let deep_pushed = scene.in_padded_umbra(0.0, 0.0, qw, deep_pad);
                let pt = add(ship, scale(basis.w, qw));
                let h = &hulls[hull_idx];
                results.push(ShadowCandidate {
                    ball_id: h.ball_id.clone(),
                    type_name: h.type_name.clone(),
                    point: pt,
                    distance_m: qw.abs(),
                    clearance_m: final_md,
                    deep_umbra: deep_pushed,
                });
                stay_put_hull = Some(hull_idx);
            }
        }
    }

    // Tier 1: deep padded umbra (pad = ship_radius_m); Tier 2: exact single-ray fallback.
    let mut per_hull = solve_per_hull(ship, hulls, &basis, &scene, clearance, deep_pad, true);
    if per_hull.is_empty() {
        per_hull = solve_per_hull(ship, hulls, &basis, &scene, clearance, 0.0, false);
    }
    per_hull.sort_by(|a, b| a.distance_m.total_cmp(&b.distance_m));

    // Append all other-hull candidates (and non-zero fallbacks) after any stay-put entry.
    for cand in per_hull {
        if opts.measured_sunlit && cand.distance_m < 1.0 {
            continue;
        }
        if let Some(sp_idx) = stay_put_hull
            && cand.ball_id == hulls[sp_idx].ball_id
        {
            continue;
        }
        results.push(cand);
    }

    results
}

/// Projects deep-shadow standoff candidates along each static occluder's verified anti-sun umbra
/// axis (`+basis.w`) at each distance in `standoff_distances_m` (for example `&[30_000.0, 45_000.0]`),
/// filtering out any point within `min_avoid_dist_m` (for example `25_000.0` m) of `avoid_points`
/// (live player or hostile positions).
///
/// Gives the guard and PSF safe cover far down a large rock's shadow away from players camping
/// right behind an Ingot or Pitch.
pub fn deep_shadow_candidates(
    sun: Vec3,
    ship: Vec3,
    hulls: &[Hull],
    opts: &ShadowOptions,
    standoff_distances_m: &[f64],
    avoid_points: &[Vec3],
    min_avoid_dist_m: f64,
) -> Vec<ShadowCandidate> {
    let Some(basis) = SunBasis::from_sun_and_origin(sun, ship) else {
        return Vec::new();
    };
    let base = shadow_candidates_with_options(sun, ship, hulls, opts);
    let min_avoid = min_avoid_dist_m.max(0.0);
    let mut out = Vec::new();

    for cand in &base {
        for &standoff in standoff_distances_m {
            if standoff <= 0.0 {
                continue;
            }
            let pt = add(cand.point, scale(basis.w, standoff));
            let too_close = avoid_points
                .iter()
                .any(|&ap| norm(sub(pt, ap)) < min_avoid);
            if too_close {
                continue;
            }
            out.push(ShadowCandidate {
                ball_id: cand.ball_id.clone(),
                type_name: format!("{} (deep {:.0}km)", cand.type_name, standoff * 0.001),
                point: pt,
                distance_m: norm(sub(pt, ship)),
                clearance_m: cand.clearance_m + standoff,
                deep_umbra: cand.deep_umbra,
            });
        }
    }
    out.sort_by(|a, b| a.distance_m.total_cmp(&b.distance_m));
    out
}

struct SunBasis {
    u: Vec3,
    v: Vec3,
    /// Unit vector pointing AWAY from the sun (the direction shadows are cast).
    w: Vec3,
}

impl SunBasis {
    fn from_sun_and_origin(sun: Vec3, origin: Vec3) -> Option<Self> {
        let w = normalize(sub(origin, sun))?;
        let ref_axis = if w[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
        let u = normalize(cross(ref_axis, w))?;
        let v = cross(w, u);
        Some(Self { u, v, w })
    }

    #[inline]
    fn to_rel(&self, u: f64, v: f64, w: f64) -> Vec3 {
        [
            u * self.u[0] + v * self.v[0] + w * self.w[0],
            u * self.u[1] + v * self.v[1] + w * self.w[1],
            u * self.u[2] + v * self.v[2] + w * self.w[2],
        ]
    }

    #[inline]
    fn to_world(&self, origin: Vec3, u: f64, v: f64, w: f64) -> Vec3 {
        add(origin, self.to_rel(u, v, w))
    }
}

enum PreparedGeom {
    Sphere {
        center: Vec3,
        radius: f64,
    },
    Box {
        center: Vec3,
        inv_axes: Option<[[f64; 3]; 3]>,
        unit_axes: [(Vec3, f64); 3],
    },
    /// A convex piece in sun axes: its outline as the sun sees it, and all its corners.
    Face {
        outline: Vec<Vec3>,
        corners: Vec<Vec3>,
    },
}

struct PreparedPrim {
    hull_idx: usize,
    bu: f64,
    bv: f64,
    bw: f64,
    eu: f64,
    ev: f64,
    ew: f64,
    geom: PreparedGeom,
}

struct PreparedScene {
    prims: Vec<PreparedPrim>,
    hull_centroids: Vec<(usize, f64, f64)>,
    w_axis: Vec3,
    u_axis: Vec3,
    v_axis: Vec3,
}

impl PreparedScene {
    fn build(
        hulls: &[Hull],
        origin: Vec3,
        basis: &SunBasis,
        exclude_ids: &[String],
        skip_enclosing_hulls: bool,
    ) -> Self {
        let mut prims = Vec::new();
        let mut hull_centroids = Vec::new();

        for (hull_idx, hull) in hulls.iter().enumerate() {
            if !hull.is_static_occluder() {
                continue;
            }
            if exclude_ids.iter().any(|id| id == &hull.ball_id) {
                continue;
            }
            let start = prims.len();

            for s in &hull.spheres {
                if s.radius <= 0.0 {
                    continue;
                }
                let c = sub(s.center, origin);
                let bu = dot(c, basis.u);
                let bv = dot(c, basis.v);
                let bw = dot(c, basis.w);
                prims.push(PreparedPrim {
                    hull_idx,
                    bu,
                    bv,
                    bw,
                    eu: s.radius,
                    ev: s.radius,
                    ew: s.radius,
                    geom: PreparedGeom::Sphere { center: c, radius: s.radius },
                });
            }

            for b in &hull.boxes {
                let c = sub(b.center, origin);
                let bu = dot(c, basis.u);
                let bv = dot(c, basis.v);
                let bw = dot(c, basis.w);
                let eu = b.extent_along(basis.u);
                let ev = b.extent_along(basis.v);
                let ew = b.extent_along(basis.w);
                let inv_axes = invert_3x3_cols(b.axes);
                let unit_axes = b.axes.map(|a| {
                    let l = norm(a);
                    if l > 1e-12 { (scale(a, 1.0 / l), l) } else { ([0.0; 3], 0.0) }
                });
                prims.push(PreparedPrim {
                    hull_idx,
                    bu,
                    bv,
                    bw,
                    eu,
                    ev,
                    ew,
                    geom: PreparedGeom::Box { center: c, inv_axes, unit_axes },
                });
            }

            for f in &hull.faces {
                if f.corners.len() < 3 {
                    continue;
                }
                let corners: Vec<Vec3> = f
                    .corners
                    .iter()
                    .map(|&p| sub(p, origin))
                    .map(|c| [dot(c, basis.u), dot(c, basis.v), dot(c, basis.w)])
                    .collect();
                let mut low = [f64::INFINITY; 3];
                let mut high = [f64::NEG_INFINITY; 3];
                for c in &corners {
                    for axis in 0..3 {
                        low[axis] = low[axis].min(c[axis]);
                        high[axis] = high[axis].max(c[axis]);
                    }
                }
                let outline = convex_outline(corners.clone());
                if outline.len() < 3 {
                    continue;
                }
                prims.push(PreparedPrim {
                    hull_idx,
                    bu: 0.5 * (low[0] + high[0]),
                    bv: 0.5 * (low[1] + high[1]),
                    bw: 0.5 * (low[2] + high[2]),
                    eu: 0.5 * (high[0] - low[0]),
                    ev: 0.5 * (high[1] - low[1]),
                    ew: 0.5 * (high[2] - low[2]),
                    geom: PreparedGeom::Face { outline, corners },
                });
            }

            let count = prims.len() - start;
            if count > 0 {
                // Check if the ship (origin = 0,0,0) lies inside this hull's overall bounding box.
                // When the ship is measured sunlit while enclosed inside a hull (hollow decor /
                // skybox / giant concave structure), skip that hull so it never fakes shade.
                if skip_enclosing_hulls {
                    let mut min_u = f64::INFINITY;
                    let mut max_u = f64::NEG_INFINITY;
                    let mut min_v = f64::INFINITY;
                    let mut max_v = f64::NEG_INFINITY;
                    let mut min_w = f64::INFINITY;
                    let mut max_w = f64::NEG_INFINITY;
                    for p in &prims[start..] {
                        min_u = min_u.min(p.bu - p.eu);
                        max_u = max_u.max(p.bu + p.eu);
                        min_v = min_v.min(p.bv - p.ev);
                        max_v = max_v.max(p.bv + p.ev);
                        min_w = min_w.min(p.bw - p.ew);
                        max_w = max_w.max(p.bw + p.ew);
                    }
                    if min_u <= 0.0
                        && max_u >= 0.0
                        && min_v <= 0.0
                        && max_v >= 0.0
                        && min_w <= 0.0
                        && max_w >= 0.0
                    {
                        prims.truncate(start);
                        continue;
                    }
                }
                let mut su = 0.0;
                let mut sv = 0.0;
                for p in &prims[start..] {
                    su += p.bu;
                    sv += p.bv;
                }
                hull_centroids.push((hull_idx, su / (count as f64), sv / (count as f64)));
            }
        }

        Self {
            prims,
            hull_centroids,
            w_axis: basis.w,
            u_axis: basis.u,
            v_axis: basis.v,
        }
    }

    /// Intersects the sun-parallel line at `(qu, qv)` with one primitive, returning `(entry_w, exit_w)`.
    #[inline]
    fn prim_interval(&self, origin: Vec3, qu: f64, qv: f64, p: &PreparedPrim) -> Option<(f64, f64)> {
        if (qu - p.bu).abs() > p.eu + 1e-9 || (qv - p.bv).abs() > p.ev + 1e-9 {
            return None;
        }
        match &p.geom {
            PreparedGeom::Sphere { radius, .. } => {
                let du = qu - p.bu;
                let dv = qv - p.bv;
                let rem = radius * radius - du * du - dv * dv;
                if rem >= 0.0 {
                    let h = rem.sqrt();
                    Some((p.bw - h, p.bw + h))
                } else {
                    None
                }
            }
            PreparedGeom::Box { center, inv_axes, unit_axes } => {
                ray_obb_interval(origin, self.w_axis, *center, *inv_axes, unit_axes)
            }
            PreparedGeom::Face { outline, corners } => {
                let start = triangle_around(qu, qv, outline)?;
                let exit = surface_w(qu, qv, start, corners, 1.0).unwrap_or(p.bw + p.ew);
                let entry = surface_w(qu, qv, start, corners, -1.0).unwrap_or(p.bw - p.ew);
                Some((entry, exit))
            }
        }
    }

    #[inline]
    fn ray_origin(&self, qu: f64, qv: f64) -> Vec3 {
        [
            qu * self.u_axis[0] + qv * self.v_axis[0],
            qu * self.u_axis[1] + qv * self.v_axis[1],
            qu * self.u_axis[2] + qv * self.v_axis[2],
        ]
    }

    /// Returns `Some((exit_w, hull_idx))` if any primitive lies strictly sunward of `max_w`
    /// (`entry_w < max_w` and `exit_w <= max_w`), ignoring both rear rocks and any primitive
    /// that encloses the query point (matching Destiny's `CheckObstruction` rule).
    fn has_sunward_occluder(&self, qu: f64, qv: f64, max_w: f64) -> Option<(f64, usize)> {
        let origin = self.ray_origin(qu, qv);
        let mut best: Option<(f64, usize)> = None;
        for p in &self.prims {
            if let Some((entry_w, exit_w)) = self.prim_interval(origin, qu, qv, p)
                && entry_w < max_w - 1e-6
                && exit_w <= max_w + 1e-6
                && best.is_none_or(|(bw, _)| exit_w > bw)
            {
                best = Some((exit_w, p.hull_idx));
            }
        }
        best
    }

    /// Returns the furthest exit `w` along `(qu, qv)` among primitives belonging to `target_hull`.
    fn hull_exit_w(&self, qu: f64, qv: f64, target_hull: usize) -> Option<f64> {
        let origin = self.ray_origin(qu, qv);
        let mut best: Option<f64> = None;
        for p in &self.prims {
            if p.hull_idx != target_hull {
                continue;
            }
            if let Some((_, exit_w)) = self.prim_interval(origin, qu, qv, p)
                && best.is_none_or(|bw| exit_w > bw)
            {
                best = Some(exit_w);
            }
        }
        best
    }

    /// Verifies that `(qu, qv, qw)` and all four lateral pad offsets `(qu +/- pad, qv)` and
    /// `(qu, qv +/- pad)` are occluded by solid matter strictly sunward of `qw`.
    fn in_padded_umbra(&self, qu: f64, qv: f64, qw: f64, pad: f64) -> bool {
        if self.has_sunward_occluder(qu, qv, qw).is_none() {
            return false;
        }
        if pad <= 0.0 {
            return true;
        }
        for (du, dv) in [(pad, 0.0), (-pad, 0.0), (0.0, pad), (0.0, -pad)] {
            if self.has_sunward_occluder(qu + du, qv + dv, qw).is_none() {
                return false;
            }
        }
        true
    }

    fn min_dist_and_push(&self, qu: f64, qv: f64, qw: f64, clearance: f64) -> (f64, f64) {
        let pt = [
            qu * self.u_axis[0] + qv * self.v_axis[0] + qw * self.w_axis[0],
            qu * self.u_axis[1] + qv * self.v_axis[1] + qw * self.w_axis[1],
            qu * self.u_axis[2] + qv * self.v_axis[2] + qw * self.w_axis[2],
        ];
        let mut min_d = f64::INFINITY;
        let mut push_w = qw;

        for p in &self.prims {
            let max_u = p.eu + clearance;
            let max_v = p.ev + clearance;
            let max_w = p.ew + clearance;
            let du = (qu - p.bu).abs();
            let dv = (qv - p.bv).abs();
            let dw = (qw - p.bw).abs();
            let lb = (du - p.eu).max(0.0).max((dv - p.ev).max(0.0)).max((dw - p.ew).max(0.0));
            if lb >= min_d && (du > max_u || dv > max_v || dw > max_w) {
                continue;
            }
            let d = match &p.geom {
                PreparedGeom::Sphere { center, radius } => (norm(sub(pt, *center)) - radius).max(0.0),
                PreparedGeom::Box { center, unit_axes, .. } => point_dist_to_obb(pt, *center, unit_axes),
                PreparedGeom::Face { .. } => ((du - p.eu).max(0.0).powi(2)
                    + (dv - p.ev).max(0.0).powi(2)
                    + (dw - p.ew).max(0.0).powi(2))
                .sqrt(),
            };
            if d < min_d {
                min_d = d;
            }
            if d < clearance {
                let need = p.bw + p.ew + clearance;
                if need > push_w {
                    push_w = need;
                }
            }
        }
        (min_d, push_w)
    }

    fn push_clear_w(&self, qu: f64, qv: f64, mut qw: f64, clearance: f64) -> f64 {
        for _ in 0..8 {
            let (md, push_w) = self.min_dist_and_push(qu, qv, qw, clearance);
            if md >= clearance - 1e-5 || push_w <= qw + 1e-5 {
                break;
            }
            qw = push_w;
        }
        qw
    }
}

fn solve_per_hull(
    ship: Vec3,
    hulls: &[Hull],
    basis: &SunBasis,
    scene: &PreparedScene,
    clearance: f64,
    pad: f64,
    deep_umbra: bool,
) -> Vec<ShadowCandidate> {
    let mut cands: Vec<(usize, f64, f64, f64)> =
        Vec::with_capacity(scene.prims.len() + scene.hull_centroids.len());
    for &(hull_idx, cu, cv) in &scene.hull_centroids {
        cands.push((hull_idx, cu, cv, cu.hypot(cv)));
    }
    for p in &scene.prims {
        cands.push((p.hull_idx, p.bu, p.bv, p.bu.hypot(p.bv)));
    }
    cands.sort_by(|a, b| a.3.total_cmp(&b.3));

    let mut per_hull: Vec<Option<ShadowCandidate>> = vec![None; hulls.len()];

    for (hull_idx, qu, qv, uv_dist) in cands {
        if let Some(existing) = &per_hull[hull_idx]
            && uv_dist >= existing.distance_m
        {
            continue;
        }
        let Some(exit_w) = scene.hull_exit_w(qu, qv, hull_idx) else {
            continue;
        };
        let initial_w = (exit_w + clearance).max(0.0);
        let qw = scene.push_clear_w(qu, qv, initial_w, clearance);
        if !scene.in_padded_umbra(qu, qv, qw, pad) {
            continue;
        }
        let dist = (qu * qu + qv * qv + qw * qw).sqrt();
        if let Some(existing) = &per_hull[hull_idx]
            && dist >= existing.distance_m
        {
            continue;
        }
        let (final_md, _) = scene.min_dist_and_push(qu, qv, qw, clearance);
        if final_md < clearance - 1e-3 {
            continue;
        }
        let pt = basis.to_world(ship, qu, qv, qw);
        let h = &hulls[hull_idx];
        per_hull[hull_idx] = Some(ShadowCandidate {
            ball_id: h.ball_id.clone(),
            type_name: h.type_name.clone(),
            point: pt,
            distance_m: dist,
            clearance_m: final_md,
            deep_umbra,
        });
    }

    per_hull.into_iter().flatten().collect()
}

fn ray_obb_interval(
    origin: Vec3,
    dir: Vec3,
    center: Vec3,
    inv_axes: Option<[[f64; 3]; 3]>,
    unit_axes: &[(Vec3, f64); 3],
) -> Option<(f64, f64)> {
    if let Some(inv) = inv_axes {
        let p = sub(origin, center);
        let o_loc = mat3_mul_vec(inv, p);
        let d_loc = mat3_mul_vec(inv, dir);
        let mut tmin = f64::NEG_INFINITY;
        let mut tmax = f64::INFINITY;
        for i in 0..3 {
            if d_loc[i].abs() > 1e-12 {
                let mut t1 = (-1.0 - o_loc[i]) / d_loc[i];
                let mut t2 = (1.0 - o_loc[i]) / d_loc[i];
                if t1 > t2 {
                    std::mem::swap(&mut t1, &mut t2);
                }
                tmin = tmin.max(t1);
                tmax = tmax.min(t2);
                if tmin > tmax {
                    return None;
                }
            } else if o_loc[i].abs() > 1.0 {
                return None;
            }
        }
        return Some((tmin, tmax));
    }

    let p = sub(center, origin);
    let mut tmin = f64::NEG_INFINITY;
    let mut tmax = f64::INFINITY;
    for &(u, hlen) in unit_axes {
        if hlen <= 1e-12 {
            continue;
        }
        let e = dot(u, p);
        let f = dot(u, dir);
        if f.abs() > 1e-9 {
            let mut t1 = (e - hlen) / f;
            let mut t2 = (e + hlen) / f;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            tmin = tmin.max(t1);
            tmax = tmax.min(t2);
            if tmin > tmax {
                return None;
            }
        } else if e.abs() > hlen {
            return None;
        }
    }
    Some((tmin, tmax))
}

#[inline]
fn point_dist_to_obb(pt: Vec3, center: Vec3, unit_axes: &[(Vec3, f64); 3]) -> f64 {
    let d = sub(pt, center);
    let mut dist_sq = 0.0;
    for &(u, hlen) in unit_axes {
        if hlen <= 1e-12 {
            continue;
        }
        let proj = dot(d, u).abs();
        if proj > hlen {
            let ex = proj - hlen;
            dist_sq += ex * ex;
        }
    }
    dist_sq.sqrt()
}

fn invert_3x3_cols(cols: [Vec3; 3]) -> Option<[[f64; 3]; 3]> {
    let [c0, c1, c2] = cols;
    let det = dot(c0, cross(c1, c2));
    if det.abs() < 1e-9 {
        return None;
    }
    let inv_det = 1.0 / det;
    Some([
        scale(cross(c1, c2), inv_det),
        scale(cross(c2, c0), inv_det),
        scale(cross(c0, c1), inv_det),
    ])
}

#[inline]
fn mat3_mul_vec(rows: [[f64; 3]; 3], v: Vec3) -> Vec3 {
    [dot(rows[0], v), dot(rows[1], v), dot(rows[2], v)]
}

/// The outline of points as seen along their third coordinate, counterclockwise.
fn convex_outline(mut pts: Vec<Vec3>) -> Vec<Vec3> {
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));
    pts.dedup_by(|a, b| (a[0] - b[0]).abs() < 1e-9 && (a[1] - b[1]).abs() < 1e-9);
    if pts.len() < 3 {
        return pts;
    }
    let mut lower: Vec<Vec3> = Vec::with_capacity(pts.len());
    for p in &pts {
        while lower.len() >= 2 && cross2(lower[lower.len() - 2], lower[lower.len() - 1], *p) <= 0.0 {
            lower.pop();
        }
        lower.push(*p);
    }
    let mut upper: Vec<Vec3> = Vec::with_capacity(pts.len());
    for p in pts.iter().rev() {
        while upper.len() >= 2 && cross2(upper[upper.len() - 2], upper[upper.len() - 1], *p) <= 0.0 {
            upper.pop();
        }
        upper.push(*p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// Twice the area of the triangle `o`, `a`, `b` as seen along the third coordinate.
#[inline]
fn cross2(o: Vec3, a: Vec3, b: Vec3) -> f64 {
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
}

/// The triangle of a convex outline, fanned out from its first corner, that holds `(u, v)`.
fn triangle_around(u: f64, v: f64, outline: &[Vec3]) -> Option<[Vec3; 3]> {
    let q = [u, v, 0.0];
    let n = outline.len();
    if n < 3 || (0..n).any(|i| cross2(outline[i], outline[(i + 1) % n], q) < -1e-7) {
        return None;
    }
    let last = (1..n - 1).find(|&i| cross2(outline[0], outline[i + 1], q) <= 0.0).unwrap_or(n - 2);
    Some([outline[0], outline[last], outline[last + 1]])
}

/// Where the line along the third coordinate through `(u, v)` leaves a convex piece: at its far side for
/// `side` 1, at its near side for -1. Climbs from triangle to triangle of the piece's corners until none
/// lies beyond the plane of the last one. `None` when it does not get there.
fn surface_w(u: f64, v: f64, mut tri: [Vec3; 3], corners: &[Vec3], side: f64) -> Option<f64> {
    // The shares of the three corners that add up to a point.
    let shares = |tri: &[Vec3; 3], p: Vec3| {
        let area = cross2(tri[0], tri[1], tri[2]);
        (area.abs() > 1e-9).then(|| {
            [cross2(tri[1], tri[2], p) / area, cross2(tri[2], tri[0], p) / area, cross2(tri[0], tri[1], p) / area]
        })
    };
    let height = |tri: &[Vec3; 3], s: [f64; 3]| s[0] * tri[0][2] + s[1] * tri[1][2] + s[2] * tri[2][2];
    for _ in 0..64 {
        let here = shares(&tri, [u, v, 0.0])?;
        let mut beyond: Option<(f64, Vec3, [f64; 3])> = None;
        for &corner in corners {
            let of = shares(&tri, corner)?;
            let by = side * (corner[2] - height(&tri, of));
            if by > 1e-6 && beyond.is_none_or(|(most, ..)| by > most) {
                beyond = Some((by, corner, of));
            }
        }
        let Some((_, corner, of)) = beyond else {
            return Some(height(&tri, here));
        };
        // The corner that gives way is the one whose share runs out first, so that the triangle keeps `(u, v)`.
        let gone = (0..3)
            .filter(|&i| of[i] > 1e-12)
            .min_by(|&a, &b| (here[a].max(0.0) / of[a]).total_cmp(&(here[b].max(0.0) / of[b])))?;
        tri[gone] = corner;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shapes::{ConvexFace, OrientedBox, Sphere};

    #[test]
    fn synthetic_box_cluster_rock_shadow_from_sunlit_spawn() {
        let sun = [0.0, 0.0, 0.0];
        let rock_center = [100_000.0, 0.0, 0.0];
        let rock = Hull {
            ball_id: "rock-1".into(),
            type_name: "Asteroid".into(),
            spheres: vec![],
            boxes: vec![OrientedBox {
                center: rock_center,
                axes: [[300.0, 0.0, 0.0], [0.0, 300.0, 0.0], [0.0, 0.0, 300.0]],
            }],
            faces: vec![],
        };
        let hulls = [rock];
        let spawn = [99_000.0, 600.0, 0.0];
        let deep_shade = [101_000.0, 0.0, 0.0];

        assert!(!is_in_shadow(sun, spawn, &hulls));
        assert!(is_in_shadow(sun, deep_shade, &hulls));

        let cands = shadow_candidates(sun, spawn, &hulls, 100.0);
        assert_eq!(cands.len(), 1);
        assert_eq!(cands[0].ball_id, "rock-1");
        assert!(cands[0].deep_umbra);
        assert!(cands[0].clearance_m >= 100.0);
        assert!(is_in_shadow(sun, cands[0].point, &hulls));
        assert_eq!(shadow_point(sun, deep_shade, &hulls, 100.0), Some(deep_shade));
    }

    #[test]
    fn two_rocks_in_line_sunward_and_rear() {
        let sun = [0.0, 0.0, 0.0];
        // Rock A is at x = 1000 (radius 80), ship is in the gap at x = 1400, Rock B is behind at x = 2000 (radius 80).
        let rock_a = Hull {
            ball_id: "A".into(),
            type_name: "Asteroid".into(),
            spheres: vec![Sphere { center: [1000.0, 0.0, 0.0], radius: 80.0 }],
            boxes: vec![],
            faces: vec![],
        };
        let rock_b = Hull {
            ball_id: "B".into(),
            type_name: "Asteroid".into(),
            spheres: vec![Sphere { center: [2000.0, 0.0, 0.0], radius: 80.0 }],
            boxes: vec![],
            faces: vec![],
        };
        let hulls = [rock_a, rock_b];

        // Ship between Rock A and Rock B MUST be reported in shadow (Rock B behind it must not mask Rock A!).
        let ship_in_gap = [1400.0, 0.0, 0.0];
        assert!(is_in_shadow(sun, ship_in_gap, &hulls));

        // From a sunlit spot beside the gap (1400, 200, 0), solver should pick the nearer gap behind Rock A (x ~ 1400),
        // not fly past Rock B (x > 2080).
        let ship_beside = [1400.0, 200.0, 0.0];
        let cands = shadow_candidates(sun, ship_beside, &hulls, 60.0);
        assert_eq!(cands.len(), 2);
        assert_eq!(cands[0].ball_id, "A");
        assert!(cands[0].point[0] < 1600.0, "expected gap behind Rock A, got {:?}", cands[0].point);
        assert!(is_in_shadow(sun, cands[0].point, &hulls));
    }

    #[test]
    fn rear_only_padded_ray_does_not_fake_deep_umbra() {
        let sun = [0.0, 0.0, 0.0];
        // Tiny 5 m rock sunward at x = 1000, huge 200 m rock strictly behind at x = 2000.
        let small_front = Hull {
            ball_id: "small".into(),
            type_name: "Asteroid".into(),
            spheres: vec![Sphere { center: [1000.0, 0.0, 0.0], radius: 5.0 }],
            boxes: vec![],
            faces: vec![],
        };
        let big_rear = Hull {
            ball_id: "big".into(),
            type_name: "Asteroid".into(),
            spheres: vec![Sphere { center: [2000.0, 0.0, 0.0], radius: 200.0 }],
            boxes: vec![],
            faces: vec![],
        };
        let hulls = [small_front, big_rear];
        // At x = 1300 behind the 5 m rock, ship is occluded on centre ray, but NOT in 24.5 m deep umbra
        // because big_rear is strictly behind x = 1300.
        let opts = ShadowOptions::new(60.0);
        let cands = shadow_candidates_with_options(sun, [1300.0, 0.0, 0.0], &hulls, &opts);
        assert_eq!(cands[0].ball_id, "small");
        assert!(!cands[0].deep_umbra, "rear rock must not satisfy sunward padded umbra");
        // And big_rear must also be returned as a fallback candidate!
        assert!(cands.iter().any(|c| c.ball_id == "big" && c.deep_umbra));
    }

    #[test]
    fn measured_sunlit_skips_stay_put_and_ignores_moving_drones() {
        let sun = [0.0, 0.0, 0.0];
        let ship = [1200.0, 0.0, 0.0];
        let drone = Hull {
            ball_id: "drone1".into(),
            type_name: "Quarrier Conservator Drone".into(),
            spheres: vec![Sphere { center: [1050.0, 0.0, 0.0], radius: 40.0 }],
            boxes: vec![],
            faces: vec![],
        };
        let rock = Hull {
            ball_id: "rock1".into(),
            type_name: "Asteroid".into(),
            spheres: vec![Sphere { center: [1000.0, 300.0, 0.0], radius: 80.0 }],
            boxes: vec![],
            faces: vec![],
        };

        // Drone alone yields no shade.
        assert_eq!(shadow_point(sun, ship, std::slice::from_ref(&drone), 50.0), None);

        // Excluded ball_id is also ignored even if type_name is empty.
        let mut opts = ShadowOptions::new(50.0);
        opts.exclude_ball_ids.push("rock1".into());
        assert!(shadow_candidates_with_options(sun, ship, std::slice::from_ref(&rock), &opts).is_empty());

        // When measured_sunlit=true, even if geometry says ship is behind rock1, stay-put (0 m) is skipped.
        let ship_behind_rock = [1300.0, 300.0, 0.0];
        let mut sunlit_opts = ShadowOptions::new(50.0);
        sunlit_opts.measured_sunlit = true;
        let cands = shadow_candidates_with_options(
            sun,
            ship_behind_rock,
            std::slice::from_ref(&rock),
            &sunlit_opts,
        );
        assert!(!cands.is_empty());
        assert!(cands[0].ball_id == "rock1");
        assert!(cands.iter().all(|c| c.distance_m > 0.0 || c.point == ship_behind_rock));
        // Specifically: the stay-put branch did not short-circuit; a second rock is also available.
        let rock2 = Hull {
            ball_id: "rock2".into(),
            type_name: "Asteroid".into(),
            spheres: vec![Sphere { center: [1000.0, 600.0, 0.0], radius: 80.0 }],
            boxes: vec![],
            faces: vec![],
        };
        let cands2 = shadow_candidates_with_options(
            sun,
            ship_behind_rock,
            &[rock, rock2],
            &sunlit_opts,
        );
        assert_eq!(cands2.len(), 2);
    }

    #[test]
    fn sphere_and_convex_face_shadow_points() {
        let sun = [0.0, 0.0, 0.0];
        let ship = [1000.0, 200.0, 0.0];
        let sphere_hull = Hull {
            ball_id: "1".into(),
            type_name: "Asteroid".into(),
            spheres: vec![Sphere { center: [1000.0, 0.0, 0.0], radius: 50.0 }],
            boxes: vec![],
            faces: vec![],
        };
        let pt = shadow_point(sun, ship, std::slice::from_ref(&sphere_hull), 40.0)
            .expect("sphere shade");
        assert!(is_in_shadow(sun, pt, std::slice::from_ref(&sphere_hull)));
        assert!(norm(sub(pt, [1000.0, 0.0, 0.0])) >= 50.0 + 40.0 - 1e-3);

        let mut corners = Vec::new();
        for &dx in &[-40.0, 40.0] {
            for &dy in &[-40.0, 40.0] {
                for &dz in &[-40.0, 40.0] {
                    corners.push([1000.0 + dx, -100.0 + dy, dz]);
                }
            }
        }
        let face_hull = Hull {
            ball_id: "2".into(),
            type_name: "Structure".into(),
            spheres: vec![],
            boxes: vec![],
            faces: vec![ConvexFace { corners }],
        };
        let pt2 =
            shadow_point(sun, ship, std::slice::from_ref(&face_hull), 30.0).expect("face shade");
        assert!(is_in_shadow(sun, pt2, &[face_hull]));
    }

    #[test]
    fn empty_hulls_or_trigger_only_returns_none() {
        let sun = [0.0, 0.0, 0.0];
        let ship = [1000.0, 0.0, 0.0];
        assert_eq!(shadow_point(sun, ship, &[], 50.0), None);
        let fog = Hull {
            ball_id: "99".into(),
            type_name: "Fog Override Boonies".into(),
            spheres: vec![Sphere { center: [900.0, 0.0, 0.0], radius: 1.0 }],
            boxes: vec![],
            faces: vec![],
        };
        assert_eq!(shadow_point(sun, ship, &[fog], 50.0), None);
    }

    #[test]
    fn dungeon_decor_and_enclosing_hulls_never_fake_shade() {
        use crate::shapes::OrientedBox;
        let sun = [-1_000_000.0, 0.0, 0.0];
        let ship = [0.0, 0.0, 0.0];
        let hulls = vec![
            // Giant Dungeon Decor enclosing the ship.
            Hull {
                ball_id: "decor".to_owned(),
                type_name: "Dungeon Decor".to_owned(),
                spheres: Vec::new(),
                boxes: vec![OrientedBox {
                    center: [0.0, 0.0, 0.0],
                    axes: [[5000.0, 0.0, 0.0], [0.0, 5000.0, 0.0], [0.0, 0.0, 5000.0]],
                }],
                faces: Vec::new(),
            },
            // Unnamed hollow enclosing structure while measured sunlit.
            Hull {
                ball_id: "enclosing".to_owned(),
                type_name: "Hollow Frame".to_owned(),
                spheres: Vec::new(),
                boxes: vec![OrientedBox {
                    center: [0.0, 0.0, 0.0],
                    axes: [[1000.0, 0.0, 0.0], [0.0, 1000.0, 0.0], [0.0, 0.0, 1000.0]],
                }],
                faces: Vec::new(),
            },
        ];

        assert!(!is_in_shadow(sun, ship, &hulls));
        let opts = ShadowOptions {
            clearance_m: 68.0,
            ship_radius_m: 28.0,
            measured_sunlit: true,
            exclude_ball_ids: Vec::new(),
        };
        let cands = shadow_candidates_with_options(sun, ship, &hulls, &opts);
        assert!(cands.is_empty(), "expected no shade candidates, got {cands:?}");
    }

    #[test]
    fn the_nearest_shade_inside_a_hollow_structure_is_behind_its_near_wall() {
        let wall = |x: f64, y: f64| OrientedBox {
            center: [x, y, 0.0],
            axes: [[100.0, 0.0, 0.0], [0.0, 3_000.0, 0.0], [0.0, 0.0, 3_000.0]],
        };
        // The ship looks past the edge of the first wall. Another stands 40 km on.
        let hull = Hull { boxes: vec![wall(-5_000.0, 0.0), wall(40_000.0, 0.0)], ..Hull::default() };
        let (sun, ship) = ([-1.0e11, 0.0, 0.0], [0.0, 3_600.0, 0.0]);
        let scene = ShadowScene::build(ship, &[(sun, 1.0e11)], std::slice::from_ref(&hull));
        assert!(!scene.is_point_shaded(ship));
        let shade = scene.nearest_shade(ship, 10.0, 100.0, 30_000.0).unwrap();
        assert!(scene.is_point_shaded(shade) && norm(sub(shade, ship)) < 1_500.0, "{shade:?}");
        assert!(scene.nearest_shade(ship, 10.0, 100.0, 500.0).is_none(), "none so near");
    }

    #[test]
    fn binary_star_shadow_requires_occlusion_from_every_star() {
        use crate::shapes::Sphere;
        // Synthetic binary-star system with ship near S2 and a 238 m asteroid 40 km away.
        let s1 = [200_000_000_000.0, 0.0, 0.0];
        let s2 = [-300_000_000_000.0, 0.0, 0.0];
        let ship = [-303_200_000_000.0, -210_000_000.0, -1_200_000_000.0];
        let bone_pos = add(ship, [37_439.3, 2_563.7, 13_849.8]);
        let bone = Hull {
            ball_id: "rock-bin-1".to_owned(),
            type_name: "Bone".to_owned(),
            spheres: vec![Sphere { center: bone_pos, radius: 238.4 }],
            boxes: Vec::new(),
            faces: Vec::new(),
        };

        // A 30 km deep shadow along S1's axis is dark from S1 but sunlit by S2.
        let away_s1 = normalize(sub(bone_pos, s1)).unwrap();
        let deep_s1 = add(bone_pos, scale(away_s1, 30_400.0));
        assert!(is_in_shadow(s1, deep_s1, std::slice::from_ref(&bone)));
        assert!(!is_in_shadow(s2, deep_s1, std::slice::from_ref(&bone)));
        assert!(!is_in_shadow_all_suns(&[s1, s2], deep_s1, std::slice::from_ref(&bone)));

        // Multi-sun solver finds close shade occluded from BOTH S1 and S2.
        let cands = shadow_candidates_multi_sun(
            &[s1, s2],
            ship,
            std::slice::from_ref(&bone),
            &ShadowOptions::new(60.0),
        );
        assert!(!cands.is_empty());
        assert!(is_in_shadow_all_suns(&[s1, s2], cands[0].point, std::slice::from_ref(&bone)));

        // When two stars sit on opposite sides of a rock, no point can occlude both.
        let opp_s1 = [-1.0e11, 0.0, 0.0];
        let opp_s2 = [1.0e11, 0.0, 0.0];
        let mid_rock = Hull {
            ball_id: "mid".to_owned(),
            type_name: "Bone".to_owned(),
            spheres: vec![Sphere { center: [10_000.0, 0.0, 0.0], radius: 200.0 }],
            boxes: Vec::new(),
            faces: Vec::new(),
        };
        let opp_cands = shadow_candidates_multi_sun(
            &[opp_s1, opp_s2],
            [0.0, 0.0, 0.0],
            &[mid_rock],
            &ShadowOptions::new(60.0),
        );
        assert!(opp_cands.is_empty(), "opposite stars must leave no single-rock shade: {opp_cands:?}");
    }

    /// A wall that leans over a ship: the part of it over the ship is sunward, its foot is not.
    fn leaning_wall() -> Hull {
        let corners = [-500.0, 500.0]
            .into_iter()
            .flat_map(|y| [[1_000.0, y, 0.0], [1_000.0, y, 20.0], [3_000.0, y, 1_000.0], [3_000.0, y, 1_020.0]])
            .collect();
        Hull {
            ball_id: "wall".into(),
            type_name: "Creche 01".into(),
            spheres: vec![],
            boxes: vec![],
            faces: vec![ConvexFace { corners }],
        }
    }

    #[test]
    fn a_leaning_wall_shades_by_its_surface_and_not_by_its_extent() {
        let wall = [leaning_wall()];
        let scene = ShadowScene::build([2_000.0, 0.0, 500.0], &[([-1.0e10, 0.0, 500.0], 1.0e10)], &wall);
        // Along x at height 500 the wall lies between 1,960 m and 2,000 m.
        assert!(scene.is_point_shaded([2_100.0, 0.0, 500.0]), "behind the wall, though not behind its far edge");
        assert!(!scene.is_point_shaded([1_900.0, 0.0, 500.0]), "in front of the wall, though behind its near edge");
        assert!(!scene.is_point_shaded([1_980.0, 0.0, 500.0]), "a piece around the point is no shade");
        assert!(!scene.is_point_shaded([2_100.0, 600.0, 500.0]), "beside the wall");
        assert!(is_in_shadow([-1.0e10, 0.0, 500.0], [2_100.0, 0.0, 500.0], &wall));
    }

    #[test]
    fn a_way_is_open_up_to_a_wall_and_past_its_edge_but_not_through_it() {
        // Along x at height 500 the wall lies between 1,960 m and 2,000 m, and from -500 to 500 m along y.
        let scene = ShadowScene::build([0.0; 3], &[], &[leaning_wall()]);
        let is_open = |from: f64, to: f64, y: f64| scene.is_way_open([from, y, 500.0], [to, y, 500.0], 25.0);
        assert!(is_open(0.0, 1_850.0, 0.0), "it ends before the wall");
        assert!(is_open(2_100.0, 4_000.0, 0.0), "it begins behind the wall");
        assert!(!is_open(0.0, 4_000.0, 0.0) && !is_open(4_000.0, 0.0, 0.0));
        assert!(!is_open(0.0, 4_000.0, 515.0), "the ship's side meets the edge");
        assert!(is_open(0.0, 4_000.0, 530.0));
    }

    #[test]
    fn a_scene_is_as_warm_as_the_stars_that_reach_a_point() {
        let wall = [leaning_wall()];
        let (west, north) = (([-1.0e10, 0.0, 500.0], 4.0e10), ([2_000.0, 1.0e10, 500.0], 1.0e10));
        let behind = [2_100.0, 0.0, 500.0];
        let one = ShadowScene::build(behind, &[west], &wall);
        assert_eq!(one.external_temp_k(behind), crate::thermal::SHADOW_TEMP_K);
        assert!((one.external_temp_k([1_900.0, 0.0, 500.0]) - 300.0).abs() < 0.1);
        let two = ShadowScene::build(behind, &[west, north], &wall);
        assert!(!two.is_point_shaded(behind));
        assert!((two.external_temp_k(behind) - 150.0).abs() < 0.1, "only the northern star reaches it");
        assert!(!ShadowScene::build(behind, &[], &wall).is_point_shaded(behind));
    }

    #[test]
    fn the_surface_of_a_many_cornered_piece_is_found_from_every_side() {
        // Corners of a ball of 100 m around the origin, so that every line through it has a known length.
        let corners: Vec<Vec3> = (0..2_000)
            .map(|i| {
                let (z, turn) = (1.0 - (2 * i + 1) as f64 / 2_000.0, i as f64 * 2.399_963);
                let r = (1.0 - z * z).sqrt();
                [100.0 * r * turn.cos(), 100.0 * r * turn.sin(), 100.0 * z]
            })
            .collect();
        let outline = convex_outline(corners.clone());
        for (u, v) in [(0.0, 0.0), (30.0, -40.0), (-70.0, 10.0), (5.0, 90.0)] {
            let start = triangle_around(u, v, &outline).unwrap();
            let half = f64::sqrt(10_000.0 - u * u - v * v);
            for side in [1.0, -1.0] {
                let w = surface_w(u, v, start, &corners, side).unwrap();
                assert!((w - side * half).abs() < 1.5, "at {u}, {v}: {w} for {half}");
            }
        }
        assert!(triangle_around(80.0, 80.0, &outline).is_none());
    }

    #[test]
    fn way_clearance_measures_detour_around_wide_tilted_multi_box_and_mesh_walls() {
        // 1. Axis-aligned 20 km wall: 1 km behind, 3 km before (4 km straight line -> ~20.6 km round edge).
        let wide_wall = Hull {
            ball_id: "wall20".into(),
            type_name: "Creche 01".into(),
            spheres: vec![],
            boxes: vec![OrientedBox {
                center: [-1_000.0, 0.0, 0.0],
                axes: [[50.0, 0.0, 0.0], [0.0, 10_000.0, 0.0], [0.0, 0.0, 10_000.0]],
            }],
            faces: vec![],
        };
        let scene = ShadowScene::build([0.0; 3], &[], &[wide_wall]);
        assert_eq!(scene.way_clearance([0.0, 0.0, 0.0], [0.0, 5_000.0, 0.0], SHIP_REACH_M), WayClearance::Open);
        match scene.way_clearance([0.0, 0.0, 0.0], [-4_000.0, 0.0, 0.0], SHIP_REACH_M) {
            WayClearance::Around(len_m) => {
                assert!(
                    (20_400.0..=21_200.0).contains(&len_m),
                    "20 km wall detour should be ~20.6 km, got {len_m:.1} m"
                );
            }
            other => panic!("expected WayClearance::Around, got {other:?}"),
        }

        // 2. 60-degree tilted 20 km wall crossing the 4 km segment: must NOT be fooled by the tilt.
        let cos60 = 0.5_f64;
        let sin60 = 0.75_f64.sqrt();
        let tilted_wall = Hull {
            ball_id: "tilted20".into(),
            type_name: "Creche 01".into(),
            spheres: vec![],
            boxes: vec![OrientedBox {
                center: [-1_000.0, 0.0, 0.0],
                axes: [
                    [50.0 * cos60, -50.0 * sin60, 0.0],
                    [10_000.0 * sin60, 10_000.0 * cos60, 0.0],
                    [0.0, 0.0, 10_000.0],
                ],
            }],
            faces: vec![],
        };
        let tilted_scene = ShadowScene::build([0.0; 3], &[], &[tilted_wall]);
        match tilted_scene.way_clearance([0.0, 0.0, 0.0], [-4_000.0, 0.0, 0.0], SHIP_REACH_M) {
            WayClearance::Around(len_m) => {
                assert!(
                    (18_000.0..=21_200.0).contains(&len_m),
                    "60-deg tilted 20 km wall detour should be ~18.5-20.6 km, got {len_m:.1} m"
                );
            }
            other => panic!("expected WayClearance::Around for tilted wall, got {other:?}"),
        }

        // 3. Three adjacent boxes forming a 20 km wall (ship hits middle box whose edges meet the side boxes).
        let three_box_wall = Hull {
            ball_id: "wall3".into(),
            type_name: "Creche 01".into(),
            spheres: vec![],
            boxes: vec![
                OrientedBox {
                    center: [-1_000.0, -6_500.0, 0.0],
                    axes: [[50.0, 0.0, 0.0], [0.0, 3_500.0, 0.0], [0.0, 0.0, 10_000.0]],
                },
                OrientedBox {
                    center: [-1_000.0, 0.0, 0.0],
                    axes: [[50.0, 0.0, 0.0], [0.0, 3_100.0, 0.0], [0.0, 0.0, 10_000.0]],
                },
                OrientedBox {
                    center: [-1_000.0, 6_500.0, 0.0],
                    axes: [[50.0, 0.0, 0.0], [0.0, 3_500.0, 0.0], [0.0, 0.0, 10_000.0]],
                },
            ],
            faces: vec![],
        };
        let multi_scene = ShadowScene::build([0.0; 3], &[], &[three_box_wall]);
        match multi_scene.way_clearance([0.0, 0.0, 0.0], [-4_000.0, 0.0, 0.0], SHIP_REACH_M) {
            WayClearance::Around(len_m) => {
                assert!(
                    (20_400.0..=22_000.0).contains(&len_m),
                    "3-box 20 km wall detour must go past outer edges, got {len_m:.1} m"
                );
            }
            other => panic!("expected WayClearance::Around for 3-box wall, got {other:?}"),
        }

        // 4. Small 200 m rock in a 2 km straight flight: detour stays short (~2.1 km).
        let small_rock = Hull {
            ball_id: "rock".into(),
            type_name: "Asteroid".into(),
            spheres: vec![Sphere { center: [-1_000.0, 0.0, 0.0], radius: 200.0 }],
            boxes: vec![],
            faces: vec![],
        };
        let rock_scene = ShadowScene::build([0.0; 3], &[], &[small_rock]);
        match rock_scene.way_clearance([0.0, 0.0, 0.0], [-2_000.0, 0.0, 0.0], SHIP_REACH_M) {
            WayClearance::Around(len_m) => {
                assert!(
                    (2_050.0..=2_350.0).contains(&len_m),
                    "200 m rock detour should stay short (~2.1 km), got {len_m:.1} m"
                );
            }
            other => panic!("expected WayClearance::Around for small rock, got {other:?}"),
        }

        // 5. ConvexFace mesh wall (leaning_wall: y in [-500, 500], z in [0, 1020]).
        let mesh_scene = ShadowScene::build([0.0; 3], &[], &[leaning_wall()]);
        match mesh_scene.way_clearance([0.0, 0.0, 500.0], [4_000.0, 0.0, 500.0], SHIP_REACH_M) {
            WayClearance::Around(len_m) => {
                assert!(
                    (4_100.0..=4_600.0).contains(&len_m),
                    "1 km wide leaning mesh wall detour should be ~4.15 km, got {len_m:.1} m"
                );
            }
            other => panic!("expected WayClearance::Around for mesh wall, got {other:?}"),
        }

        // 6. Completely enclosed ship inside a sealed 6-wall box returns Shut.
        let sealed = Hull {
            ball_id: "box".into(),
            type_name: "Creche 01".into(),
            spheres: vec![],
            boxes: vec![
                OrientedBox { center: [500.0, 0.0, 0.0], axes: [[20.0, 0.0, 0.0], [0.0, 600.0, 0.0], [0.0, 0.0, 600.0]] },
                OrientedBox { center: [-500.0, 0.0, 0.0], axes: [[20.0, 0.0, 0.0], [0.0, 600.0, 0.0], [0.0, 0.0, 600.0]] },
                OrientedBox { center: [0.0, 500.0, 0.0], axes: [[600.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 600.0]] },
                OrientedBox { center: [0.0, -500.0, 0.0], axes: [[600.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 600.0]] },
                OrientedBox { center: [0.0, 0.0, 500.0], axes: [[600.0, 0.0, 0.0], [0.0, 600.0, 0.0], [0.0, 0.0, 20.0]] },
                OrientedBox { center: [0.0, 0.0, -500.0], axes: [[600.0, 0.0, 0.0], [0.0, 600.0, 0.0], [0.0, 0.0, 20.0]] },
            ],
            faces: vec![],
        };
        let sealed_scene = ShadowScene::build([0.0; 3], &[], &[sealed]);
        assert_eq!(
            sealed_scene.way_clearance([0.0, 0.0, 0.0], [2_000.0, 0.0, 0.0], SHIP_REACH_M),
            WayClearance::Shut
        );
        // Even 10 m off an inner wall of the sealed box, every exit stays Shut.
        assert_eq!(
            sealed_scene.way_clearance([470.0, 0.0, 0.0], [2_000.0, 0.0, 0.0], SHIP_REACH_M),
            WayClearance::Shut
        );
    }

    #[test]
    fn way_clearance_does_not_mark_flights_near_wall_rock_or_corner_as_shut() {
        let mut seed = 17_u64;
        let mut next_f64 = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as f64) / ((1_u64 << 31) as f64)
        };

        let wall = Hull {
            ball_id: "wall".into(),
            type_name: "Creche 01".into(),
            spheres: vec![],
            boxes: vec![OrientedBox {
                center: [-50.0, 0.0, 0.0],
                axes: [[50.0, 0.0, 0.0], [0.0, 5_000.0, 0.0], [0.0, 0.0, 5_000.0]],
            }],
            faces: vec![],
        };
        let rock = Hull {
            ball_id: "rock".into(),
            type_name: "Asteroid".into(),
            spheres: vec![Sphere { center: [-300.0, 0.0, 0.0], radius: 300.0 }],
            boxes: vec![],
            faces: vec![],
        };
        let corner = Hull {
            ball_id: "corner".into(),
            type_name: "Creche 01".into(),
            spheres: vec![],
            boxes: vec![
                OrientedBox {
                    center: [-50.0, 0.0, 0.0],
                    axes: [[50.0, 0.0, 0.0], [0.0, 5_000.0, 0.0], [0.0, 0.0, 5_000.0]],
                },
                OrientedBox {
                    center: [2_000.0, -50.0, 0.0],
                    axes: [[2_100.0, 0.0, 0.0], [0.0, 50.0, 0.0], [0.0, 0.0, 5_000.0]],
                },
            ],
            faces: vec![],
        };

        let wall_scene = ShadowScene::build([0.0; 3], &[], &[wall]);
        let rock_scene = ShadowScene::build([0.0; 3], &[], &[rock]);
        let corner_scene = ShadowScene::build([0.0; 3], &[], &[corner]);

        for off in [2.0, 8.0, 10.0] {
            let from = [off, 0.0, 0.0];
            // Explicit oblique direction out of wall-axis planes from reviewer probe.
            let oblique = [off + 146.0, -86.0, -92.0];
            assert_eq!(
                wall_scene.way_clearance(from, oblique, SHIP_REACH_M),
                WayClearance::Open,
                "oblique departure {off} m off wall must be Open"
            );
            assert_eq!(
                rock_scene.way_clearance(from, oblique, SHIP_REACH_M),
                WayClearance::Open,
                "oblique departure {off} m off rock must be Open"
            );
            // Approaching to `off` m off the wall or rock without crossing it must also be Open.
            assert_eq!(
                wall_scene.way_clearance(oblique, from, SHIP_REACH_M),
                WayClearance::Open,
                "oblique approach to {off} m off wall must be Open"
            );
            assert_eq!(
                rock_scene.way_clearance(oblique, from, SHIP_REACH_M),
                WayClearance::Open,
                "oblique approach to {off} m off rock must be Open"
            );
            // 100 random 3D flights leading away from wall or rock must all be Open.
            for _ in 0..100 {
                let up = 0.1 + 0.9 * next_f64();
                let turn = std::f64::consts::TAU * next_f64();
                let far = 100.0 + 900.0 * next_f64();
                let flat = (1.0 - up * up).sqrt();
                let to = [off + up * far, flat * turn.cos() * far, flat * turn.sin() * far];
                assert_eq!(
                    wall_scene.way_clearance(from, to, SHIP_REACH_M),
                    WayClearance::Open,
                    "wall departure at {off} m to {to:?} must be Open"
                );
                assert_eq!(
                    rock_scene.way_clearance(from, to, SHIP_REACH_M),
                    WayClearance::Open,
                    "rock departure at {off} m to {to:?} must be Open"
                );
            }
            // Corner departure away from both +x and +y faces must be Open.
            let c_from = [off, off, 0.0];
            let c_to = [off + 146.0, off + 95.0, -92.0];
            assert_eq!(
                corner_scene.way_clearance(c_from, c_to, SHIP_REACH_M),
                WayClearance::Open,
                "oblique departure {off} m off corner must be Open"
            );
            // Going straight THROUGH the wall from `off` m off its face must wrap Around (not Shut or Open).
            match wall_scene.way_clearance(from, [-500.0, 0.0, 0.0], SHIP_REACH_M) {
                WayClearance::Around(len_m) => {
                    assert!(
                        len_m >= 10_000.0,
                        "detour through 10 km wall from {off} m must wrap edge, got {len_m:.1} m"
                    );
                }
                other => panic!("expected Around through wall from {off} m, got {other:?}"),
            }
        }
    }
}

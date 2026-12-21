//! Solar shadow solver and umbra geometry for EVE Frontier.
//!
//! Computes safe shade points behind nearby static collision hulls (`spheres`, `boxes`, and convex
//! `faces`), checks whether any world point is occluded from the sun, and generates extruded
//! shadow-volume edges for Ghost Glass visualization.

use crate::shapes::{Hull, Vec3, add, cross, dot, norm, normalize, scale, sub};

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

/// Returns ranked safe shadow candidates that are dark for EVERY star in `suns` (for binary and
/// multi-star systems such as G.14G.591 where stars S1 and S2 sit on different bearings).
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

/// Computes extruded wireframe edges representing a hull's solar shadow prism in world coordinates.
pub fn hull_shadow_prism_edges(sun: [f64; 3], hull: &Hull, length_m: f64) -> Vec<(Vec3, Vec3)> {
    if !hull.is_static_occluder() || length_m <= 0.0 {
        return Vec::new();
    }
    let mut pts = Vec::new();
    for s in &hull.spheres {
        let r = s.radius;
        for d in [
            [r, 0.0, 0.0],
            [-r, 0.0, 0.0],
            [0.0, r, 0.0],
            [0.0, -r, 0.0],
            [0.0, 0.0, r],
            [0.0, 0.0, -r],
        ] {
            pts.push(add(s.center, d));
        }
    }
    for b in &hull.boxes {
        pts.extend_from_slice(&b.corners());
    }
    for f in &hull.faces {
        pts.extend_from_slice(&f.corners);
    }
    if pts.len() < 3 {
        return Vec::new();
    }

    let inv_n = 1.0 / (pts.len() as f64);
    let mut centroid = [0.0; 3];
    for p in &pts {
        centroid[0] += p[0] * inv_n;
        centroid[1] += p[1] * inv_n;
        centroid[2] += p[2] * inv_n;
    }
    let Some(basis) = SunBasis::from_sun_and_origin(sun, centroid) else {
        return Vec::new();
    };

    let mut proj_2d = Vec::with_capacity(pts.len());
    let mut max_w = f64::NEG_INFINITY;
    for &p in &pts {
        let rel = sub(p, centroid);
        let u = dot(rel, basis.u);
        let v = dot(rel, basis.v);
        let w = dot(rel, basis.w);
        if w > max_w {
            max_w = w;
        }
        proj_2d.push((u, v));
    }
    let poly = convex_hull_2d(proj_2d);
    if poly.len() < 3 {
        return Vec::new();
    }

    let near_ring: Vec<Vec3> = poly
        .iter()
        .map(|&(u, v)| basis.to_world(centroid, u, v, max_w))
        .collect();
    let far_ring: Vec<Vec3> = poly
        .iter()
        .map(|&(u, v)| basis.to_world(centroid, u, v, max_w + length_m))
        .collect();

    let n = poly.len();
    let mut edges = Vec::with_capacity(n * 3);
    for i in 0..n {
        let j = (i + 1) % n;
        edges.push((near_ring[i], near_ring[j]));
        edges.push((far_ring[i], far_ring[j]));
        edges.push((near_ring[i], far_ring[i]));
    }
    edges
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
    Face {
        poly_2d: Vec<(f64, f64)>,
        min_w: f64,
        max_w: f64,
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
                let corners: Vec<Vec3> = f.corners.iter().map(|&p| sub(p, origin)).collect();
                let mut umin = f64::INFINITY;
                let mut umax = f64::NEG_INFINITY;
                let mut vmin = f64::INFINITY;
                let mut vmax = f64::NEG_INFINITY;
                let mut wmin = f64::INFINITY;
                let mut wmax = f64::NEG_INFINITY;
                let mut pts2d = Vec::with_capacity(corners.len());
                for &c in &corners {
                    let u = dot(c, basis.u);
                    let v = dot(c, basis.v);
                    let w = dot(c, basis.w);
                    umin = umin.min(u);
                    umax = umax.max(u);
                    vmin = vmin.min(v);
                    vmax = vmax.max(v);
                    wmin = wmin.min(w);
                    wmax = wmax.max(w);
                    pts2d.push((u, v));
                }
                let poly_2d = convex_hull_2d(pts2d);
                if poly_2d.len() < 3 {
                    continue;
                }
                prims.push(PreparedPrim {
                    hull_idx,
                    bu: 0.5 * (umin + umax),
                    bv: 0.5 * (vmin + vmax),
                    bw: 0.5 * (wmin + wmax),
                    eu: 0.5 * (umax - umin),
                    ev: 0.5 * (vmax - vmin),
                    ew: 0.5 * (wmax - wmin),
                    geom: PreparedGeom::Face { poly_2d, min_w: wmin, max_w: wmax },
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
            PreparedGeom::Face { poly_2d, min_w, max_w } => {
                if point_in_convex_poly_2d(qu, qv, poly_2d) {
                    Some((*min_w, *max_w))
                } else {
                    None
                }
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

fn convex_hull_2d(mut pts: Vec<(f64, f64)>) -> Vec<(f64, f64)> {
    pts.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    pts.dedup_by(|a, b| (a.0 - b.0).abs() < 1e-9 && (a.1 - b.1).abs() < 1e-9);
    if pts.len() < 3 {
        return pts;
    }
    let cross2 = |o: (f64, f64), a: (f64, f64), b: (f64, f64)| -> f64 {
        (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
    };
    let mut lower = Vec::with_capacity(pts.len());
    for p in &pts {
        while lower.len() >= 2 && cross2(lower[lower.len() - 2], lower[lower.len() - 1], *p) <= 0.0
        {
            lower.pop();
        }
        lower.push(*p);
    }
    let mut upper = Vec::with_capacity(pts.len());
    for p in pts.iter().rev() {
        while upper.len() >= 2 && cross2(upper[upper.len() - 2], upper[upper.len() - 1], *p) <= 0.0
        {
            upper.pop();
        }
        upper.push(*p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

fn point_in_convex_poly_2d(x: f64, y: f64, poly: &[(f64, f64)]) -> bool {
    let n = poly.len();
    if n < 3 {
        return false;
    }
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let c = (b.0 - a.0) * (y - a.1) - (b.1 - a.1) * (x - a.0);
        if c < -1e-7 {
            return false;
        }
    }
    true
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
}

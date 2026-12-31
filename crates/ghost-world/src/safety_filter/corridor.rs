use super::*;

/// True when spherical occluder `(occluder_pos, occluder_radius_m)` casts shadow over `point`
/// against a star at `sun`, keeping `margin_m` of radial clearance inside the umbra cone.
pub fn sphere_occludes_star(
    occluder_pos: Vec3,
    occluder_radius_m: f64,
    point: Vec3,
    sun: Vec3,
    margin_m: f64,
) -> bool {
    let Some(to_sun) = normalize(sub(sun, point)) else {
        return false;
    };
    let to_occ = sub(occluder_pos, point);
    let proj = dot(to_occ, to_sun);
    if proj <= 0.0 {
        return false;
    }
    let star_dist = norm(sub(sun, point));
    if proj >= star_dist {
        return false;
    }
    let perp = sub(to_occ, scale(to_sun, proj));
    let eff_r = (occluder_radius_m - margin_m.max(0.0)).max(0.0);
    norm(perp) <= eff_r
}

impl LiveOccluder {
    /// Returns the target shade point behind this occluder relative to `sun_pos`.
    pub fn shade_point(&self, sun_pos: Vec3, ship_radius_m: f64, standoff_m: f64) -> Vec3 {
        if let Some(pt) = self.exact_shade_point {
            return pt;
        }
        let dir = normalize(sub(self.pos, sun_pos)).unwrap_or([1.0, 0.0, 0.0]);
        add(self.pos, scale(dir, self.radius_m + ship_radius_m + standoff_m))
    }

    /// Returns a shade point behind this occluder that is occluded from EVERY star in `suns`
    /// (for binary/multi-star systems such as BinarySystem). Returns `None` if no point at
    /// `radius_m + ship_radius_m + standoff_m` blocks all stars simultaneously.
    pub fn shade_point_for_suns(
        &self,
        suns: &[Vec3],
        ship_radius_m: f64,
        standoff_m: f64,
    ) -> Option<Vec3> {
        if suns.is_empty() {
            return Some(self.shade_point([0.0; 3], ship_radius_m, standoff_m));
        }
        if suns.len() == 1 {
            return Some(self.shade_point(suns[0], ship_radius_m, standoff_m));
        }
        let margin = ship_radius_m * 0.5;
        let all_dark = |pt: Vec3| {
            suns.iter()
                .all(|&sun| sphere_occludes_star(self.pos, self.radius_m, pt, sun, margin))
        };
        if let Some(pt) = self.exact_shade_point
            && all_dark(pt)
        {
            return Some(pt);
        }
        let mut sum_away = [0.0; 3];
        for &sun in suns {
            if let Some(u) = normalize(sub(self.pos, sun)) {
                sum_away = add(sum_away, u);
            }
        }
        let nearest_sun = suns
            .iter()
            .copied()
            .min_by(|a, b| dist(self.pos, *a).total_cmp(&dist(self.pos, *b)))
            .unwrap_or(suns[0]);
        let r = self.radius_m + ship_radius_m + standoff_m;
        // Prefer the anti-sun bisector (maximizes angular margin to every star), then nearest star.
        for dir in [normalize(sum_away), normalize(sub(self.pos, nearest_sun))]
            .into_iter()
            .flatten()
        {
            let pt = add(self.pos, scale(dir, r));
            if all_dark(pt) {
                return Some(pt);
            }
        }
        None
    }
}

/// Result of a deterministic geometric Cutting Laser / beam corridor check against nearby players.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BeamCorridorVerdict {
    pub clear: bool,
    pub blocking_player: Option<String>,
    pub clearance_m: f64,
    pub required_clearance_m: f64,
    pub reason: String,
}

/// Minimum Euclidean distance from point `p` to finite segment `[a, b]`.
pub fn point_to_segment_distance(p: Vec3, a: Vec3, b: Vec3) -> f64 {
    let ab = sub(b, a);
    let len_sq = dot(ab, ab);
    if len_sq <= 1e-12 {
        return dist(p, a);
    }
    let t = (dot(sub(p, a), ab) / len_sq).clamp(0.0, 1.0);
    dist(p, add(a, scale(ab, t)))
}

/// Exact 3D minimum Euclidean distance from point `p` to triangle `(a, b, c)` (Ericson Voronoi regions),
/// used to test the swept wedge `(ship_pos, prev_aim, new_aim)` when slewing a live beam.
pub fn point_to_triangle_distance(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> f64 {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return dist(p, a);
    }

    let bp = sub(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return dist(p, b);
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return dist(p, add(a, scale(ab, v)));
    }

    let cp = sub(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return dist(p, c);
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return dist(p, add(a, scale(ac, w)));
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return dist(p, add(b, scale(sub(c, b), w)));
    }

    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    let closest = add(a, add(scale(ab, v), scale(ac, w)));
    dist(p, closest)
}

/// Deterministic geometric check for whether firing (or slewing) a beam from `ship_pos` to `aim_pos`
/// (with `BEAM_PAST_POINT_M = 50 m` overshoot matching beam geometry) can clip any player ship in
/// `players`.
///
/// - When `prev_aim_pos` is `None` (static fire): tests distance to finite segment `[ship_pos, aim_ext]`.
/// - When `prev_aim_pos` is `Some(prev)` (slewing a live beam): tests distance to the swept triangle
///   `(ship_pos, prev_ext, aim_ext)`.
/// - Required clearance per player:
///   `max(radius_m, 25) + max(speed_mps, 0) * 3 s + clamp(0.35 * beam_len, 120, 250) m`,
///   where `beam_len` is `dist(ship_pos, aim_pos)` (or `max` with `dist(ship_pos, prev_aim)` when
///   slewing). At 300 m range the static term is 120 m; from ~715 m upward (including 2.7 km
///   shots) it stays at the full 250 m ceiling.
pub fn check_beam_corridor(
    ship_pos: Vec3,
    aim_pos: Vec3,
    prev_aim_pos: Option<Vec3>,
    players: &[NearbyPlayer],
) -> BeamCorridorVerdict {
    let extend = |target: Vec3| -> Vec3 {
        let dir = normalize(sub(target, ship_pos)).unwrap_or([1.0, 0.0, 0.0]);
        add(target, scale(dir, BEAM_PAST_POINT_M))
    };
    let aim_ext = extend(aim_pos);
    let prev_ext = prev_aim_pos.map(extend);
    let beam_len = match prev_aim_pos {
        Some(prev) => dist(ship_pos, aim_pos).max(dist(ship_pos, prev)),
        None => dist(ship_pos, aim_pos),
    };
    let static_margin_m = (beam_len * BEAM_STATIC_CLEARANCE_FRAC)
        .clamp(BEAM_STATIC_CLEARANCE_MIN_M, BEAM_STATIC_CLEARANCE_M);

    let mut worst_margin = f64::INFINITY;
    let mut best_clear_dist = f64::INFINITY;
    let mut best_req = 0.0;
    let mut blocker: Option<(&NearbyPlayer, f64, f64)> = None;

    for pl in players {
        let clearance = match prev_ext {
            Some(pe) => point_to_triangle_distance(pl.pos, ship_pos, pe, aim_ext),
            None => point_to_segment_distance(pl.pos, ship_pos, aim_ext),
        };
        let req = pl.radius_m.max(25.0)
            + pl.speed_mps.max(0.0) * BEAM_STOP_REACTION_S
            + static_margin_m;
        let margin = clearance - req;
        if margin < worst_margin {
            worst_margin = margin;
            best_clear_dist = clearance;
            best_req = req;
            if margin < 0.0 {
                blocker = Some((pl, clearance, req));
            }
        }
    }

    if let Some((pl, clr, req)) = blocker {
        let mode = if prev_ext.is_some() {
            "swept beam wedge"
        } else {
            "beam corridor"
        };
        BeamCorridorVerdict {
            clear: false,
            blocking_player: Some(pl.name.clone()),
            clearance_m: clr,
            required_clearance_m: req,
            reason: format!(
                "{mode} blocked by player {} ({:.0} m clearance < {:.0} m required at {:.0} m/s)",
                pl.name, clr, req, pl.speed_mps
            ),
        }
    } else {
        BeamCorridorVerdict {
            clear: true,
            blocking_player: None,
            clearance_m: best_clear_dist,
            required_clearance_m: best_req,
            reason: "beam corridor clear of nearby players".to_owned(),
        }
    }
}

/// True if `point` lies inside any recorded Atlas player-kill zone `(center, radius_m)`.
/// Non-positive or non-finite radii fall back to `PLAYER_KILL_ZONE_RADIUS_M` (25 km).
pub fn point_in_kill_zone(point: Vec3, kill_zones: &[(Vec3, f64)]) -> bool {
    kill_zones.iter().any(|&(kz, r)| {
        let radius = if r.is_finite() && r > 0.0 {
            r
        } else {
            PLAYER_KILL_ZONE_RADIUS_M
        };
        dist(point, kz) <= radius
    })
}

/// True if `point` lies inside any static area-denial hazard zone (e.g. Watcher 250 km).
pub fn point_in_hazard_zone(point: Vec3, hazard_zones: &[(Vec3, f64)]) -> bool {
    hazard_zones.iter().any(|&(hz, r)| dist(point, hz) <= r)
}

/// True if `point` lies within 20 km of a recorded sunlit-empty destination.
pub fn point_in_sunlit_empty_zone(point: Vec3, sunlit_empty_zones: &[Vec3]) -> bool {
    sunlit_empty_zones
        .iter()
        .any(|&se| dist(point, se) <= DEFAULT_COVER_RADIUS_M)
}

/// True when an occluder's name identifies a Rift deposit/fault or Rift centre that must never
/// serve as shade (for example `Rough Young Fault`, `TestRift`, `Rough Young Fissure`).
/// Uses case-sensitive matching so `Damaged Drifting Cache` is not matched.
pub fn is_rift_occluder_name(name: &str) -> bool {
    name.contains("Fault") || name.contains("Fissure") || name.contains("Rift")
}

/// True when `point` clears every known Rift / Crude Rift hazard by at least `RIFT_STRAIN_CLEAR_M`
/// (100 km), or sits at least `RIFT_STRAIN_CLEAR_M` from `state.pos` when no Rift coordinates
/// were resolved yet.
pub fn point_clears_rift_strain(point: Vec3, state: &WorldState) -> bool {
    if state.rift_hazards.is_empty() {
        dist(point, state.pos) >= RIFT_STRAIN_CLEAR_M
    } else {
        state
            .rift_hazards
            .iter()
            .all(|&rh| dist(point, rh) >= RIFT_STRAIN_CLEAR_M)
    }
}

/// Computes an escape destination that clears every known `Rift` / `Crude Rift` object by at least
/// `RIFT_STRAIN_CLEAR_M + 5 km` (105 km), minimizing travel distance while avoiding kill/hazard zones.
pub(super) fn strain_escape_point(state: &WorldState, cal: &SafetyCalibration) -> Vec3 {
    let target_clear = RIFT_STRAIN_CLEAR_M + 5_000.0;
    if state.rift_hazards.is_empty() {
        let dir = state
            .threats
            .hazard_source_pos
            .and_then(|tp| normalize(sub(state.pos, tp)))
            .or_else(|| state.forward.and_then(normalize))
            .unwrap_or([1.0, 0.0, 0.0]);
        return add(state.pos, scale(dir, cal.away_escape_distance_m.max(target_clear)));
    }
    let inv = 1.0 / (state.rift_hazards.len() as f64);
    let mut centroid = [0.0; 3];
    for &rh in &state.rift_hazards {
        centroid[0] += rh[0] * inv;
        centroid[1] += rh[1] * inv;
        centroid[2] += rh[2] * inv;
    }
    let nearest = state
        .rift_hazards
        .iter()
        .copied()
        .min_by(|a, b| dist(state.pos, *a).total_cmp(&dist(state.pos, *b)))
        .unwrap_or(centroid);
    let mut dirs: Vec<Vec3> = Vec::new();
    for cand in [
        normalize(sub(state.pos, centroid)),
        normalize(sub(state.pos, nearest)),
        state.forward.and_then(normalize),
    ]
    .into_iter()
    .flatten()
    {
        dirs.push(cand);
    }
    dirs.extend([
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ]);

    let mut best: Option<(f64, Vec3)> = None;
    for dir in dirs {
        // Exact farthest ray-sphere exit distance `t` needed to clear every Rift sphere of radius `target_clear`.
        let mut req_t = cal.away_escape_distance_m.min(target_clear);
        for &rh in &state.rift_hazards {
            let rel = sub(state.pos, rh);
            let b = dot(rel, dir);
            let c = dot(rel, rel) - target_clear * target_clear;
            let disc = b * b - c;
            if disc > 0.0 {
                let exit_t = -b + disc.sqrt();
                if exit_t > req_t {
                    req_t = exit_t;
                }
            }
        }
        let pt = add(state.pos, scale(dir, req_t));
        if point_in_kill_zone(pt, &state.kill_zones) || point_in_hazard_zone(pt, &state.hazard_zones)
        {
            continue;
        }
        if best.is_none_or(|(bt, _)| req_t < bt) {
            best = Some((req_t, pt));
        }
    }
    best.map(|(_, pt)| pt).unwrap_or_else(|| {
        let dir = normalize(sub(state.pos, centroid)).unwrap_or([1.0, 0.0, 0.0]);
        add(state.pos, scale(dir, target_clear))
    })
}

/// Returns live static occluders that pass physical eligibility (`!is_decor`, not a Rift/Fault,
/// and `radius_m >= ship_radius_m + min_occluder_clearance_m`).
///
/// Notice: does NOT filter out `Debris` or `Salvage` by name so `Salvageable Wreckage` stays
/// eligible as cover while 12 m debris / 14 m tanks are rejected by radius.
/// Returned sorted with clean cover before kill-zone cover, then nearest first.
pub fn eligible_occluders<'a>(
    state: &'a WorldState,
    cal: &SafetyCalibration,
) -> Vec<(&'a LiveOccluder, Vec3, bool, f64)> {
    let min_r = state.ship_radius_m + cal.min_occluder_clearance_m;
    let suns = state.effective_suns();
    let mut out: Vec<(&LiveOccluder, Vec3, bool, f64)> = state
        .occluders
        .iter()
        .filter(|o| !o.is_decor && !is_rift_occluder_name(&o.name) && o.radius_m >= min_r)
        .filter_map(|o| {
            let pt = o.shade_point_for_suns(&suns, state.ship_radius_m, cal.anti_sun_standoff_m)?;
            if state.gives_no_shade(pt) || (state.strain_active() && !point_clears_rift_strain(pt, state)) {
                return None;
            }
            let in_kz = point_in_kill_zone(pt, &state.kill_zones)
                || point_in_kill_zone(o.pos, &state.kill_zones)
                || point_in_hazard_zone(pt, &state.hazard_zones)
                || point_in_hazard_zone(o.pos, &state.hazard_zones);
            let d = dist(state.rests(), state.way_into_shade(pt, Some(o)));
            Some((o, pt, in_kz, d))
        })
        .collect();
    // Clean cover first, then nearest; kill-zone cover remains in the list as ranked fallback.
    out.sort_by(|a, b| {
        a.2.cmp(&b.2)
            .then_with(|| a.3.partial_cmp(&b.3).unwrap_or(Ordering::Equal))
    });
    out
}

/// Single Terminal Safe Predicate (`S_safe`):
/// - At rest (`speed < rest_speed_mps`),
/// - Every grace non-increasing (`external_k + idle_offset < overheat_at_k` in shade or cold space,
///   no active Strain or Corruption accumulation),
/// - Outside active combat fire and outside `detect_player_threats` known-hostile evade envelope.
///
/// Note: intentionally has NO `Docked` special case (verified at Access Dock 568 K that sunlit
/// docks heat ships) and NO separate cold-region clause (both fall out directly from non-heating
/// `external_k`).
pub fn is_in_safe_set(state: &WorldState, cal: &SafetyCalibration) -> bool {
    let thermally_non_heating =
        state.external_k + cal.idle_heat_offset_k + state.thermal_residual_k < state.overheat_at_k;
    let at_rest = state.speed_mps < cal.rest_speed_mps;
    let no_strain = !state.strain_active();
    let no_corruption = !state.corruption_active();
    let no_combat = !state.threats.under_active_fire && !state.threats.known_hostile_evade;
    let not_critical_temp = state.internal_k < cal.critical_temp_ceiling_k;
    at_rest && thermally_non_heating && no_strain && no_corruption && no_combat && not_critical_temp
}

/// Guard for `restart` and `stop` RPCs (R10): ignores `known_hostile_evade` so an idle hostile
/// in the system does not block deploys, while still refusing whenever a goal is running, the
/// ship is under active fire, or the ship is heating in sunlight.
pub fn can_restart_or_stop(
    state: &WorldState,
    cal: &SafetyCalibration,
    has_active_goal: bool,
    dead: bool,
    game_connected: bool,
) -> bool {
    if dead || !game_connected {
        return true;
    }
    if has_active_goal {
        return false;
    }
    let thermally_non_heating =
        state.external_k + cal.idle_heat_offset_k + state.thermal_residual_k < state.overheat_at_k;
    let at_rest = state.speed_mps < cal.rest_speed_mps;
    let no_hazard = !state.strain_active()
        && !state.corruption_active()
        && !state.threats.under_active_fire;
    at_rest && thermally_non_heating && no_hazard
}

/// Rested ship state used by the veto-not-plan re-test (E7): resets ship vitals (`cap_mj`,
/// `heat_grace`, `internal_k`, `thermal_residual_k`) while preserving ship params, cargo salves,
/// destination cover, occluders, and kill zones.
pub fn rested_world_state(state: &WorldState) -> WorldState {
    let mut r = state.clone();
    r.cap_mj = r.cap_max_mj;
    r.ship_params.cap_mj = r.cap_max_mj;
    r.heat_grace = 0.0;
    r.heat_triggered = false;
    r.internal_k = 50.0;
    r.thermal_residual_k = 0.0;
    r.leaping = false;
    r.speed_mps = 0.0;
    r.vel = [0.0, 0.0, 0.0];
    r
}

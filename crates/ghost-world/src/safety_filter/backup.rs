use super::*;

/// Shade farther than this is no escape: a full capacitor lasts a Leap of a few hundred km.
pub(super) const SHADE_SEARCH_M: f64 = 1.0e7;

/// Prefix used by `ProposedAction::CastCommit` when blind-arrival shade Leap capacitor exceeds
/// available capacitor charge.
pub const BLIND_ARRIVAL_CAP_SHORTFALL_PREFIX: &str = "blind-arrival cast cap shortfall";

/// Computes `(leap_cap_mj, min_cap_mj)` required by the blind-arrival cast capacitor certifier
/// for a worst-case post-cast shade Leap of `cover_dist_m`.
pub fn blind_arrival_cast_cap_needed_mj(
    ship_params: &LeapShipParams,
    cover_dist_m: f64,
) -> (f64, f64) {
    let leg = simulate_leap_leg(ship_params, cover_dist_m, 1_500.0, 0.8, false);
    let escape_reserve = escape_leap_cap_reserve_mj(ship_params);
    (leg.cap_used_mj, leg.cap_used_mj + escape_reserve * 0.5)
}

/// Appends actionable remediation to a blind-arrival cast capacitor shortfall refusal.
pub fn format_blind_arrival_cap_remediation(reason: &str, can_shrink_by_split: bool) -> String {
    if can_shrink_by_split {
        format!(
            "{reason}; remediation: split the cast into shorter hops to shrink landing spread, record a closer shade in atlas, or fit a faster Leap booster / larger capacitor"
        )
    } else {
        format!(
            "{reason}; remediation: even minimal spread exceeds capacitor budget for the Leap to shade after a blind arrival; record a closer shade in atlas, fit a faster Leap booster or larger capacitor, or cast to a cooler destination"
        )
    }
}

/// Blind-arrival thermal rollout outcome for a proposed Cast commit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CastCommitThermal {
    pub internal_k: f64,
    pub peak_internal_k: f64,
    pub heat_grace: f64,
    pub peak_heat_grace: f64,
    pub heat_triggered: bool,
    pub shell_points: f64,
    pub new_shell_injuries: f64,
    pub survives: bool,
}

/// Simulates blind-arrival thermal exposure across the worst-case post-landing escape Leap +
/// final crawl into shade using onboard Thermal Salves.
pub fn forecast_cast_commit(
    state: &WorldState,
    projected_dest_k: f64,
    cover_dist_m: f64,
    cal: &SafetyCalibration,
) -> CastCommitThermal {
    let leg = simulate_leap_leg(&state.ship_params, cover_dist_m, 1_500.0, 0.8, false);
    let mut arrival_sim = SimState::from_world(state, cal, false);
    let mut salves_left = state.thermal_salves;
    let leap_off = state.effective_leap_offset_k(cal);
    let cool_landing = projected_dest_k + leap_off < state.overheat_at_k
        && state.internal_k < state.overheat_at_k
        && !state.heat_triggered
        && state.heat_grace <= 0.0;
    let crawl_s = 1_500.0 / state.ship_params.cruise_speed_mps.max(20.0);
    // Cap the thermal rollout horizon to 1 hour (3,600 s) so galactic-scale inter-system
    // laid_cast landing spreads never spin billions of simulation chunks.
    let total_s = if cool_landing {
        (leg.total_flight_s + crawl_s).min(60.0)
    } else {
        (leg.total_flight_s + crawl_s).min(3_600.0)
    };
    let chunks = (total_s / 2.0).ceil().max(1.0) as usize;
    let dt = total_s / (chunks as f64);
    for _ in 0..chunks {
        if !arrival_sim.alive || arrival_sim.peak_internal_k >= cal.critical_temp_ceiling_k {
            break;
        }
        if arrival_sim.heat_grace >= 0.55 && arrival_sim.salve_immune_s <= dt && salves_left > 0 {
            salves_left -= 1;
            arrival_sim.salve_immune_s = cal.salve_immune_s;
        }
        arrival_sim.step_segment(
            dt,
            projected_dest_k,
            leap_off,
            -state.ship_params.leap_cap_drain_mw,
            0.0,
            state.ship_params.leap_fuel_rate_per_s,
            cal,
        );
    }
    let new_shell_injuries =
        (arrival_sim.shell_points - arrival_sim.initial_shell_points).max(0.0);
    let survives = arrival_sim.alive
        && arrival_sim.shell_points < arrival_sim.shell_points_cap - 1.0
        && arrival_sim.peak_internal_k < cal.critical_temp_ceiling_k;
    CastCommitThermal {
        internal_k: arrival_sim.internal_k,
        peak_internal_k: arrival_sim.peak_internal_k,
        heat_grace: arrival_sim.heat_grace,
        peak_heat_grace: arrival_sim.peak_heat_grace,
        heat_triggered: arrival_sim.heat_triggered,
        shell_points: arrival_sim.shell_points,
        new_shell_injuries,
        survives,
    }
}

/// Destination position of a backup plan (`current_pos` for `Hold`).
pub fn backup_end_point(plan: &BackupPlan, current_pos: Vec3) -> Vec3 {
    match &plan.primitive {
        BackupPrimitive::Hold => current_pos,
        BackupPrimitive::Shade { point, .. } => *point,
        BackupPrimitive::AwayThenShade { shade_point, .. } => *shade_point,
    }
}

/// Enumerates all candidate backups from `state` (fresh each tick, zero stale backup cache)
/// and returns them sorted best-first by `RolloutOutcome::cmp_better`.
pub fn enumerate_backups(state: &WorldState, cal: &SafetyCalibration) -> Vec<BackupPlan> {
    let mut primitives = Vec::new();
    primitives.push(BackupPrimitive::Hold);

    let undock_first = state.docked;
    let occluders = eligible_occluders(state, cal);
    let threat_origin = state
        .threats
        .attacker_pos
        .or(state.threats.known_hostile_pos)
        .or(state.threats.hazard_source_pos);
    let player_hazard =
        (state.threats.under_active_fire || state.threats.known_hostile_evade)
            && !state.threats.npc_fire_only;
    let any_hostile_evade = state.threats.under_active_fire || state.threats.known_hostile_evade;
    let mission_goal = if !any_hostile_evade {
        state.mission_goal
    } else {
        None
    };
    let cold_open_space =
        state.sunlit_external_k + cal.idle_heat_offset_k < state.overheat_at_k;
    let hunter_clear_m = if player_hazard {
        PLAYER_HUNTER_CLEAR_M
    } else {
        PLAYER_KILL_ZONE_RADIUS_M
    };
    let near_active_player = |pt: Vec3, radius_m: f64| -> bool {
        if let Some(tp) = threat_origin
            && dist(pt, tp) < radius_m
        {
            return true;
        }
        if player_hazard
            && state
                .nearby_players
                .iter()
                .any(|p| dist(pt, p.pos) < radius_m)
        {
            return true;
        }
        // (the ship may be near one itself, and any way leads past it then)
        let leads_past = |contact: Vec3| {
            let clear_m = radius_m.min(dist(state.pos, contact));
            state.leaves_contacts && point_to_segment_distance(contact, state.pos, pt) < clear_m
        };
        (player_hazard || state.leaves_contacts)
            && state.recent_contacts.iter().any(|&(cpos, age_s)| {
                age_s <= RECENT_ESCAPE_MEMORY_S && (dist(pt, cpos) < radius_m || leads_past(cpos))
            })
    };
    let used_recent_rock = |ball_id: &str| -> bool {
        if !player_hazard {
            return false;
        }
        let base = ball_id.split(':').next().unwrap_or(ball_id);
        state.recent_escape_occluders.iter().any(|(rid, age_s)| {
            let rbase = rid.split(':').next().unwrap_or(rid.as_str());
            *age_s <= RECENT_ESCAPE_MEMORY_S && rbase == base
        })
    };
    let near_raider = |pt: Vec3, range_m: f64| -> bool {
        state
            .nearby_raiders
            .iter()
            .any(|r| r.pos.is_some_and(|p| dist(pt, p) <= range_m))
    };

    // Under player danger, inspect far more occluders so distant reachable shades (100-350 km)
    // are not truncated away by the 6-nearest heat-escape cap.
    let occluder_limit = if player_hazard {
        cal.max_shade_candidates.max(24)
    } else {
        cal.max_shade_candidates
    };
    let suns = state.effective_suns();

    // In cold open space under a player threat, public rock surfaces are exposed landmarks that a
    // hunter can follow on overview, whereas empty cold space 150-250 km off-axis needs no rock shade.
    // After a failed rock shadow in this system, reject far (> 150 km) unverified live rocks so
    // the ship does not burn minutes Leaping 550 km to another broken shadow.
    let eligible_filtered: Vec<&(&LiveOccluder, Vec3, bool, f64)> = occluders
        .iter()
        .filter(|(_, pt, _, _)| {
            state.failed_shades_in_system == 0 || player_hazard || dist(state.pos, *pt) <= 150_000.0
        })
        .collect();
    let mut selected_occs: Vec<&(&LiveOccluder, Vec3, bool, f64)> = eligible_filtered
        .iter()
        .copied()
        .take(occluder_limit)
        .collect();
    // When escaping non-threat hazards during a mission, also consider up to 10 occluders ranked
    // by total path length (pos -> shade -> mission_goal) so on-the-way shades are never hidden
    // behind 6 nearer rocks behind the ship.
    if let Some(goal) = mission_goal {
        let mut by_mission: Vec<&(&LiveOccluder, Vec3, bool, f64)> = eligible_filtered
            .iter()
            .copied()
            .filter(|(occ, _, _, _)| {
                !selected_occs
                    .iter()
                    .any(|(s, _, _, _)| s.ball_id == occ.ball_id)
            })
            .collect();
        by_mission.sort_by(|a, b| {
            let ca = dist(state.pos, a.1) + dist(a.1, goal);
            let cb = dist(state.pos, b.1) + dist(b.1, goal);
            ca.total_cmp(&cb)
        });
        selected_occs.extend(by_mission.into_iter().take(10));
    }
    let mut shade_targets: Vec<(String, Vec3, bool, bool, bool)> = selected_occs
        .into_iter()
        .map(|(occ, pt, in_kz, _)| {
            let is_active_harvest = state
                .active_harvest_ball_id
                .as_deref()
                .is_some_and(|id| id == occ.ball_id);
            let place = state.way_into_shade(*pt, Some(occ));
            let polluted = *in_kz
                || (player_hazard && cold_open_space)
                || used_recent_rock(&occ.ball_id)
                || near_active_player(place, hunter_clear_m)
                || near_raider(place, RAIDER_COMPANY_RANGE_M);
            (
                occ.ball_id.clone(),
                place,
                false,
                polluted,
                occ.despawnable || is_active_harvest,
            )
        })
        .collect();

    // In cold open space (e.g. 10-86 K cold space) under ANY hostile
    // threat (player OR NPC raider Company), add fixed off-axis empty-space getaway points
    // anchored to `threat_origin` (or `state.pos` if unknown) so the ship always has a certified
    // Leap 100-250 km clear instead of falling back to `Hold` beside the raider (2026-12-20
    // round479/round480 regression).
    let mut cold_space_added = false;
    if any_hostile_evade && cold_open_space {
        let tp = threat_origin.unwrap_or(state.pos);
        let sun_axis = normalize(sub(tp, state.sun_pos)).unwrap_or([1.0, 0.0, 0.0]);
        let ref_up = if sun_axis[1].abs() < 0.9 {
            [0.0, 1.0, 0.0]
        } else {
            [1.0, 0.0, 0.0]
        };
        let cross = |a: Vec3, b: Vec3| -> Vec3 {
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]
        };
        let u = normalize(cross(sun_axis, ref_up)).unwrap_or([0.0, 1.0, 0.0]);
        let v = normalize(cross(sun_axis, u)).unwrap_or([0.0, 0.0, 1.0]);
        let away = normalize(sub(state.pos, tp));
        let mut dirs: Vec<Vec3> = Vec::with_capacity(5);
        if let Some(a) = away {
            dirs.push(a);
        }
        dirs.extend([u, scale(u, -1.0), v, scale(v, -1.0)]);
        let distances: &[f64] = if state.threats.npc_fire_only {
            &[100_000.0, COLD_SPACE_ESCAPE_DISTANCE_M, COLD_SPACE_ESCAPE_FAR_M]
        } else {
            &[COLD_SPACE_ESCAPE_DISTANCE_M, COLD_SPACE_ESCAPE_FAR_M]
        };
        for &dist_m in distances {
            for (idx, &d) in dirs.iter().enumerate() {
                let pt = add(tp, scale(d, dist_m));
                let blocked = point_in_kill_zone(pt, &state.kill_zones)
                    || point_in_hazard_zone(pt, &state.hazard_zones)
                    || near_active_player(pt, hunter_clear_m)
                    || near_raider(pt, RAIDER_COMPANY_RANGE_M);
                if !blocked {
                    shade_targets.push((
                        format!("cold-space:{:.0}km-{idx}", dist_m * 0.001),
                        pt,
                        false,
                        false,
                        false,
                    ));
                    cold_space_added = true;
                }
            }
        }
    }

    // Add deep-shadow standoff points 30-50 km down each permanent large occluder's own anti-sun
    // ray (verified live at 40 km behind DistantRock = 2.7 K on 2026-12-18 20:24) so the ship
    // always has cover clear of players camping right behind a rock. Skipped for rocks already
    // used for a recent escape, skipped when an off-axis cold-space getaway is available, skipped
    // after a failed shade in this system, and strictly verified against EVERY star in `suns` so
    // binary-star systems (e.g. BinarySystem) never emit sunlit `:deep30km` points.
    if !cold_space_added && state.failed_shades_in_system == 0 {
        let standoffs: [f64; 3] = if player_hazard {
            [50_000.0, 40_000.0, 30_000.0]
        } else {
            [30_000.0, 40_000.0, 50_000.0]
        };
        let deep_margin = state.ship_radius_m * 0.5;
        for (occ, pt, _, _) in occluders.iter().take(occluder_limit) {
            if occ.despawnable || occ.radius_m < 100.0 || used_recent_rock(&occ.ball_id) {
                continue;
            }
            let near_sun = state.nearest_sun(occ.pos);
            let Some(anti_sun) = normalize(sub(occ.pos, near_sun)) else {
                continue;
            };
            for standoff_m in standoffs {
                let deep_pt = add(*pt, scale(anti_sun, standoff_m));
                let dark_all_suns = suns
                    .iter()
                    .all(|&s| sphere_occludes_star(occ.pos, occ.radius_m, deep_pt, s, deep_margin));
                if !dark_all_suns {
                    continue;
                }
                let deep_polluted = point_in_kill_zone(deep_pt, &state.kill_zones)
                    || point_in_hazard_zone(deep_pt, &state.hazard_zones)
                    || near_active_player(deep_pt, hunter_clear_m)
                    || near_raider(deep_pt, RAIDER_COMPANY_RANGE_M);
                let clears_active_fire = !state.threats.under_active_fire
                    || state
                        .threats
                        .attacker_pos
                        .is_none_or(|ap| dist(deep_pt, ap) >= hunter_clear_m);
                if !deep_polluted && clears_active_fire {
                    shade_targets.push((
                        format!("{}:deep{:.0}km", occ.ball_id, standoff_m * 0.001),
                        deep_pt,
                        false,
                        false,
                        false,
                    ));
                    break;
                }
            }
        }
    }

    // Always include verified Atlas shades (including long/deep shadows far from players).
    // Previously gating on `clean_permanent_live_count < 2 || mission_goal.is_some()` hid a
    // reachable 129 km Atlas shade when a mission dropped at HotSite with distant 188-205 km live
    // rocks cached, stranding TestShipB in 672.8 K sunlight (2026-12-20 23:01 UTC).
    let clean_permanent_live_count = shade_targets.iter().filter(|t| !t.3 && !t.4).count();
    {
        let mut atlas_sorted: Vec<(Vec3, bool, f64)> = state
            .atlas_shades
            .iter()
            .map(|&pt| {
                // Keep verified Atlas shade points unshifted: their occluder geometry is not in
                // live view, so shifting 2-50 km anti-sun can push the ship out of the recorded
                // shade or inflate a short sublight hop into a diagonal Leap.
                let polluted = point_in_kill_zone(pt, &state.kill_zones)
                    || point_in_hazard_zone(pt, &state.hazard_zones)
                    || near_active_player(pt, hunter_clear_m)
                    || near_raider(pt, RAIDER_COMPANY_RANGE_M);
                (pt, polluted, dist(state.rests(), pt))
            })
            .collect();
        if player_hazard {
            // Under player danger, keep up to 12 reachable shades (clean first, farthest first
            // within rough capacitor reach, plus nearest clean fallback if cap is low).
            let cap_reach_m = (state.cap_mj / state.ship_params.leap_cap_drain_mw.max(0.5))
                * state.ship_params.leap_speed_mps.max(200.0)
                * 1.25;
            atlas_sorted.sort_by(|a, b| {
                let a_in = a.2 <= cap_reach_m;
                let b_in = b.2 <= cap_reach_m;
                a.1.cmp(&b.1)
                    .then_with(|| b_in.cmp(&a_in))
                    .then_with(|| b.2.partial_cmp(&a.2).unwrap_or(Ordering::Equal))
            });
            for (i, (pt, polluted, _)) in atlas_sorted.into_iter().take(12).enumerate() {
                shade_targets.push((format!("atlas:{i}"), pt, true, polluted, false));
            }
        } else if let Some(goal) = mission_goal {
            atlas_sorted.sort_by(|a, b| {
                let ca = a.2 + dist(a.0, goal);
                let cb = b.2 + dist(b.0, goal);
                a.1.cmp(&b.1)
                    .then_with(|| ca.partial_cmp(&cb).unwrap_or(Ordering::Equal))
            });
            for (i, (pt, polluted, _)) in atlas_sorted.into_iter().take(4).enumerate() {
                if !polluted || clean_permanent_live_count < 2 {
                    shade_targets.push((format!("atlas:{i}"), pt, true, polluted, false));
                }
            }
        } else {
            atlas_sorted.sort_by(|a, b| {
                a.1.cmp(&b.1)
                    .then_with(|| a.2.partial_cmp(&b.2).unwrap_or(Ordering::Equal))
            });
            for (i, (pt, polluted, _)) in atlas_sorted.into_iter().take(4).enumerate() {
                if !polluted || clean_permanent_live_count < 2 {
                    shade_targets.push((format!("atlas:{i}"), pt, true, polluted, false));
                }
            }
        }
    }

    // (after a cast the known shades can be 10^12 m off: the rollout steps through the flight second by
    // second, and on 2026-12-19 that froze the controller at the Stargate until it was killed)
    shade_targets.retain(|target| {
        dist(state.pos, target.1) <= SHADE_SEARCH_M
            && !state.gives_no_shade(target.1)
            && (!state.strain_active() || point_clears_rift_strain(target.1, state))
    });
    let is_pure_shade = !state.threats.under_active_fire
        && !state.threats.known_hostile_evade
        && !state.strain_active()
        && !state.corruption_active();
    for (id, pt, from_atlas, in_kz, despawnable) in &shade_targets {
        let d = dist(state.rests(), *pt);
        primitives.push(BackupPrimitive::Shade {
            occluder_ball_id: id.clone(),
            point: *pt,
            use_leap: super::escape_shade_uses_leap(
                state,
                d,
                is_pure_shade,
                state.indoors,
                None,
            ),
            from_atlas_fallback: *from_atlas,
            in_kill_zone: *in_kz,
            despawnable: *despawnable,
            undock_first,
        });
    }

    // Away(threat) -> Shade(k) whenever active fire, known hostile, Strain, or Corruption exists.
    let need_away = state.threats.under_active_fire
        || state.threats.known_hostile_evade
        || state.strain_active()
        || state.corruption_active();
    // The way out into the open, for when none of those that lead on into shade does.
    let mut open_way = None;
    if need_away {
        // When escaping Strain, push >= 105 km clear of EVERY known Rift / Crude Rift object
        // (deposit and Rift centre). Otherwise escape straight along the away vector or nose.
        let escape_point = if state.strain_active() {
            strain_escape_point(state, cal)
        } else {
            let away_dir = threat_origin
                .and_then(|tp| normalize(sub(state.pos, tp)))
                .or_else(|| state.forward.and_then(normalize))
                .unwrap_or([1.0, 0.0, 0.0]);
            add(state.pos, scale(away_dir, cal.away_escape_distance_m))
        };
        // Pair with up to 3 nearest clean shades far from threat (checking ALL shade targets,
        // including deep-shadow standoffs and Atlas long shadows, not just the 3 nearest rocks).
        let mut paired = 0usize;
        for (id, pt, _, in_kz, _) in &shade_targets {
            if *in_kz {
                continue;
            }
            let far_from_threat = threat_origin
                .map(|tp| dist(*pt, tp) >= 35_000.0)
                .unwrap_or(true);
            let clears_strain = !state.strain_active() || point_clears_rift_strain(*pt, state);
            if far_from_threat && clears_strain {
                primitives.push(BackupPrimitive::AwayThenShade {
                    escape_point,
                    shade_occluder_id: Some(id.clone()),
                    shade_point: *pt,
                    in_kill_zone: false,
                    undock_first,
                });
                paired += 1;
                if paired >= 3 {
                    break;
                }
            }
        }
        let into_the_open = BackupPrimitive::AwayThenShade {
            escape_point,
            shade_occluder_id: None,
            shade_point: escape_point,
            in_kill_zone: point_in_kill_zone(escape_point, &state.kill_zones),
            undock_first,
        };
        if paired == 0 {
            primitives.push(into_the_open);
        } else {
            open_way = Some(into_the_open);
        }
    }

    let can_salve = state.thermal_salves > 0 && state.salve_immune_s < 5.0;

    let ways = |prim: BackupPrimitive| {
        let mut plans = Vec::with_capacity(2);
        let unwrapped = simulate_backup(state, prim.clone(), false, cal);
        if !need_away && !unwrapped.outcome.certified && state.external_k >= state.overheat_at_k {
            plans.extend(on_salves(state, &prim, cal));
        }
        let needs_salve_wrap = can_salve && !unwrapped.outcome.certified;
        plans.push(unwrapped);
        if needs_salve_wrap {
            plans.push(simulate_backup(state, prim, true, cal));
        }
        plans
    };
    let mut plans: Vec<BackupPlan> = primitives.into_iter().flat_map(ways).collect();
    // (a ship that has to leap out of reach first flies none that does not)
    let is_flown = |plan: &BackupPlan| {
        !state.threats.leap_first || matches!(plan.primitive, BackupPrimitive::AwayThenShade { .. })
    };
    if let Some(open_way) = open_way.filter(|_| !plans.iter().any(|p| is_flown(p) && p.outcome.certified)) {
        plans.extend(ways(open_way));
    }

    if player_hazard {
        // Under player danger (Company or Hit by a player), prefer survival, zero injuries, low
        // hull loss, clean separation (>= 60 km from all recent contacts and never reusing a rock
        // from the last 15 min), fewer salves, farthest reachable distance band (25 km bands),
        // and pure departure align time (`depart_s`, NOT arrival `time_to_safe_s`) so we launch
        // along the ship's nose instead of wasting a 10+ s U-turn for a few extra km.
        let origin = threat_origin.unwrap_or(state.pos);
        let escape_dist = |p: &BackupPlan| -> f64 {
            match &p.primitive {
                BackupPrimitive::Hold => 0.0,
                BackupPrimitive::Shade { point, .. } => dist(*point, origin),
                BackupPrimitive::AwayThenShade { shade_point, .. } => dist(*shade_point, origin),
            }
        };
        let dist_band = |p: &BackupPlan| -> i64 { (escape_dist(p) / 25_000.0).floor() as i64 };
        let depart_s = |p: &BackupPlan| -> f64 {
            match &p.primitive {
                BackupPrimitive::Hold => 0.0,
                BackupPrimitive::Shade { point, .. } => estimate_align_seconds(state, *point),
                BackupPrimitive::AwayThenShade { escape_point, .. } => {
                    estimate_align_seconds(state, *escape_point)
                }
            }
        };
        plans.sort_by(|a, b| {
            let oa = &a.outcome;
            let ob = &b.outcome;
            ob.survived_to_safe
                .cmp(&oa.survived_to_safe)
                .then_with(|| ob.cmp_unsafe(oa))
                .then_with(|| f64_cmp_desc(ob.new_shell_injuries, oa.new_shell_injuries))
                .then_with(|| f64_cmp_desc(ob.hull_lost_frac, oa.hull_lost_frac))
                .then_with(|| (!ob.in_kill_zone).cmp(&(!oa.in_kill_zone)))
                .then_with(|| oa.salves_used.cmp(&ob.salves_used))
                .then_with(|| dist_band(b).cmp(&dist_band(a)))
                .then_with(|| f64_cmp_desc(depart_s(b), depart_s(a)))
                .then_with(|| f64_cmp_asc(escape_dist(b), escape_dist(a)))
        });
    } else if let Some(goal) = mission_goal {
        // Non-threat escape with an active mission goal: keep every hard safety tier first
        // (survival, zero injuries, hull loss, certification, clean cover outside kill zones,
        // fewer salves), then rank equal-safety targets by time to safety plus remaining travel
        // time to `goal` (taking the on-the-way shade over flying backwards).
        let v_progress = (state
            .ship_params
            .leap_speed_mps
            .max(state.ship_params.cruise_speed_mps)
            * 0.8)
            .max(100.0);
        let mission_cost_s = |p: &BackupPlan| -> f64 {
            let end = backup_end_point(p, state.pos);
            let atlas_bias_s = if p.outcome.from_atlas_fallback {
                10.0
            } else {
                0.0
            };
            p.outcome.time_to_safe_s + dist(end, goal) / v_progress + atlas_bias_s
        };
        plans.sort_by(|a, b| {
            let oa = &a.outcome;
            let ob = &b.outcome;
            ob.survived_to_safe
                .cmp(&oa.survived_to_safe)
                .then_with(|| ob.cmp_unsafe(oa))
                .then_with(|| f64_cmp_desc(ob.new_shell_injuries, oa.new_shell_injuries))
                .then_with(|| f64_cmp_desc(ob.hull_lost_frac, oa.hull_lost_frac))
                .then_with(|| ob.certified.cmp(&oa.certified))
                .then_with(|| (!ob.in_kill_zone).cmp(&(!oa.in_kill_zone)))
                .then_with(|| oa.salves_used.cmp(&ob.salves_used))
                .then_with(|| f64_cmp_desc(mission_cost_s(b), mission_cost_s(a)))
                .then_with(|| (!ob.from_atlas_fallback).cmp(&(!oa.from_atlas_fallback)))
                .then_with(|| f64_cmp_desc(ob.time_to_safe_s, oa.time_to_safe_s))
        });
    } else {
        // In pure non-combat heat escape, prefer a clean certified close rock shade over a
        // synthetic `:deep30km` standoff Leap target so a ship right in front of a rock flies
        // sublight into its close shade instead of Leaping 30 km through the rock (while
        // keeping `:deep30km` in `plans` for N-1 cover certification). On fast-Leap ships
        // (`>= 6 km/s`, where an unmeasured or slow-release short Leap risks multi-km overshoot),
        // also prefer a clean direct sublight shade under mild heat (`<= overheat + 80 K`) over
        // a short Leap (`<= 6.2 km`) unless the Leap is dramatically cooler (`> 35 K` cooler), or
        // whenever sublight is within 5 K of the best clean Leap on the same tier.
        let is_deep = |p: &BackupPlan| {
            matches!(
                &p.primitive,
                BackupPrimitive::Shade { occluder_ball_id, .. } if occluder_ball_id.contains(":deep")
            )
        };
        let clean_direct_shade = |p: &BackupPlan| {
            !is_deep(p)
                && !p.outcome.is_hold
                && p.outcome.survived_to_safe
                && p.outcome.certified
                && p.outcome.new_shell_injuries <= 0.01
                && !p.outcome.in_kill_zone
                && p.outcome.salves_used == 0
        };
        let clean_hold = |p: &BackupPlan| {
            p.outcome.is_hold
                && p.outcome.survived_to_safe
                && p.outcome.certified
                && p.outcome.new_shell_injuries <= 0.01
                && !p.outcome.in_kill_zone
                && p.outcome.salves_used == 0
        };
        let best_clean_leap = |from_atlas: bool| -> Option<(f64, f64)> {
            plans
                .iter()
                .filter(|p| {
                    clean_direct_shade(p)
                        && p.outcome.from_atlas_fallback == from_atlas
                        && matches!(p.primitive, BackupPrimitive::Shade { use_leap: true, .. })
                })
                .max_by(|a, b| a.outcome.cmp_better(&b.outcome))
                .and_then(|p| match p.primitive {
                    BackupPrimitive::Shade { point, .. } => {
                        Some((dist(state.rests(), point), p.outcome.peak_internal_k))
                    }
                    _ => None,
                })
        };
        let best_live_leap = best_clean_leap(false);
        let best_atlas_leap = best_clean_leap(true);
        const SHORT_LEAP_PREFER_SUBLIGHT_M: f64 = 6_200.0;
        const CALM_SUBLIGHT_MAX_WARMER_THAN_LEAP_K: f64 = 35.0;
        const CALM_SUBLIGHT_NEAR_TIE_K: f64 = 5.0;
        let fast_leap_ship =
            state.ship_params.has_online_leap && state.ship_params.leap_speed_mps >= 6_000.0;
        let shade_tier = |p: &BackupPlan| -> u8 {
            if clean_hold(p) {
                0
            } else if clean_direct_shade(p) {
                let best_leap = if p.outcome.from_atlas_fallback {
                    best_atlas_leap
                } else {
                    best_live_leap
                };
                let prefer_over_leap = match best_leap {
                    None => true,
                    Some((leap_dist_m, leap_peak_k)) => {
                        let warmer_k = p.outcome.peak_internal_k - leap_peak_k;
                        warmer_k <= CALM_SUBLIGHT_NEAR_TIE_K
                            || (leap_dist_m <= SHORT_LEAP_PREFER_SUBLIGHT_M
                                && warmer_k <= CALM_SUBLIGHT_MAX_WARMER_THAN_LEAP_K)
                    }
                };
                let calm_sublight = fast_leap_ship
                    && matches!(p.primitive, BackupPrimitive::Shade { use_leap: false, .. })
                    && p.outcome.peak_internal_k <= state.overheat_at_k + 80.0
                    && prefer_over_leap;
                match (p.outcome.from_atlas_fallback, calm_sublight) {
                    (false, true) => 1,
                    (false, false) => 2,
                    (true, true) => 3,
                    (true, false) => 4,
                }
            } else {
                5
            }
        };
        plans.sort_by(|a, b| {
            shade_tier(a)
                .cmp(&shade_tier(b))
                .then_with(|| b.outcome.cmp_better(&a.outcome))
        });
    }
    plans
}

/// Checks the N-1 despawnable occluder rule (N-1 rule):
/// Scoped STRICTLY to proposer certification (never blocking emergency rescue).
/// If `best` relies on a despawnable occluder (wreck, container, or active `harvest` target),
/// requires a second distinct certified backup plan not using that same occluder.
pub(super) fn passes_n_minus_1_rule(plans: &[BackupPlan]) -> bool {
    let Some(best) = plans.first() else {
        return false;
    };
    if !best.outcome.certified {
        return false;
    }
    let despawn_id = match &best.primitive {
        BackupPrimitive::Shade {
            occluder_ball_id,
            despawnable: true,
            ..
        } => Some(occluder_ball_id.as_str()),
        _ => None,
    };
    let Some(dep_id) = despawn_id else {
        return true;
    };
    plans.iter().skip(1).any(|p| {
        if !p.outcome.certified {
            return false;
        }
        match &p.primitive {
            BackupPrimitive::Shade {
                occluder_ball_id, ..
            } => occluder_ball_id != dep_id,
            BackupPrimitive::AwayThenShade {
                shade_occluder_id, ..
            } => shade_occluder_id.as_deref() != Some(dep_id),
            BackupPrimitive::Hold => false,
        }
    })
}

/// Projects `WorldState` forward across the commit window of `action` so we can verify
/// whether a certified backup still exists afterward.
pub(super) fn project_after_commit(
    state: &WorldState,
    action: &ProposedAction,
    cal: &SafetyCalibration,
) -> Result<(WorldState, bool), String> {
    let mut next = state.clone();
    let mut sim = SimState::from_world(state, cal, false);
    let dps = active_combat_dps(state, cal);

    match action {
        ProposedAction::PreemptibleStep { target_pos } => {
            if let Some(tp) = target_pos {
                if point_in_kill_zone(*tp, &state.kill_zones) {
                    return Err("goal target sits inside a player-kill zone".to_owned());
                }
                if point_in_hazard_zone(*tp, &state.hazard_zones) {
                    return Err("goal target sits inside a static hazard zone".to_owned());
                }
                if point_in_sunlit_empty_zone(*tp, &state.sunlit_empty_zones) {
                    return Err("goal target is recorded sunlit-empty with no cover within 20 km".to_owned());
                }
            }
            let (heat_off, cap_net_mw, fuel_rate) = if state.leaping {
                (
                    state.effective_leap_offset_k(cal),
                    -state.ship_params.leap_cap_drain_mw,
                    state.ship_params.leap_fuel_rate_per_s,
                )
            } else if state.speed_mps > cal.rest_speed_mps {
                (state.effective_sublight_offset_k(cal), 0.0, 0.0)
            } else {
                (state.effective_idle_offset_k(cal), 0.0, 0.0)
            };
            sim.step_segment(
                cal.commit_jitter_s,
                state.external_k,
                heat_off,
                cap_net_mw,
                dps,
                fuel_rate,
                cal,
            );
            // It slows down meanwhile, and comes to rest where it would have before.
            let slowed = (-cal.commit_jitter_s / state.ship_params.tau_s()).exp();
            next.vel = scale(state.vel, slowed);
            next.pos = sub(state.rests(), scale(next.vel, state.ship_params.tau_s()));
            if sim.peak_internal_k >= MAX_SAFE_LEAP_INTERNAL_K {
                next.internal_k = sim.internal_k;
                next.heat_grace = sim.heat_grace;
                next.heat_triggered = sim.heat_triggered;
                next.salve_immune_s = sim.salve_immune_s;
                next.shell_points = sim.shell_points;
                next.hull_hp = sim.hull_hp;
                next.cap_mj = sim.cap_mj.max(0.0);
                next.fuel_kg = sim.fuel_kg;
                return Ok((next, false));
            }
        }
        ProposedAction::StartMining {
            target_ball_id,
            target_pos,
        } => {
            if let Some(tp) = target_pos {
                if !state.nearby_players.is_empty() {
                    let v = check_beam_corridor(state.pos, *tp, None, &state.nearby_players);
                    if !v.clear {
                        return Err(v.reason);
                    }
                } else if let Some(d) = state.threats.nearest_player_m
                    && d < BEAM_FIRE_PLAYER_MASK_M
                {
                    return Err(format!(
                        "beam fire blocked: unresolved player ship at {:.0} m (< 5,000 m fallback mask)",
                        d
                    ));
                }
                if point_in_kill_zone(*tp, &state.kill_zones) {
                    return Err("mining target sits inside a player-kill zone".to_owned());
                }
                if point_in_hazard_zone(*tp, &state.hazard_zones) {
                    return Err("mining target sits inside a static hazard zone".to_owned());
                }
            } else if let Some(d) = state.threats.nearest_player_m
                && d < BEAM_FIRE_PLAYER_MASK_M
            {
                return Err(format!(
                    "beam fire blocked: player ship at {:.0} m (< 5,000 m fallback mask, no aim point)",
                    d
                ));
            }
            next.active_harvest_ball_id = Some(target_ball_id.clone());
            // Beam adds heat over the commit jitter window.
            sim.step_segment(
                cal.commit_jitter_s,
                state.external_k,
                cal.sublight_heat_offset_k + 30.0,
                0.0,
                dps,
                0.0,
                cal,
            );
        }
        ProposedAction::AimMining {
            target_ball_id,
            prev_aim_pos,
            new_aim_pos,
        } => {
            if !state.nearby_players.is_empty() {
                let v = check_beam_corridor(
                    state.pos,
                    *new_aim_pos,
                    Some(*prev_aim_pos),
                    &state.nearby_players,
                );
                if !v.clear {
                    return Err(v.reason);
                }
            } else if let Some(d) = state.threats.nearest_player_m
                && d < BEAM_FIRE_PLAYER_MASK_M
            {
                return Err(format!(
                    "beam slew blocked: unresolved player ship at {:.0} m (< 5,000 m fallback mask)",
                    d
                ));
            }
            next.active_harvest_ball_id = Some(target_ball_id.clone());
            sim.step_segment(
                cal.commit_jitter_s,
                state.external_k,
                cal.sublight_heat_offset_k + 30.0,
                0.0,
                dps,
                0.0,
                cal,
            );
        }
        ProposedAction::EngageLeap {
            target_pos,
            target_in_shade,
            ..
        } => {
            if point_in_kill_zone(*target_pos, &state.kill_zones) {
                return Err("Leap destination sits inside a player-kill zone".to_owned());
            }
            if point_in_hazard_zone(*target_pos, &state.hazard_zones) {
                return Err("Leap destination sits inside a static hazard zone".to_owned());
            }
            if !*target_in_shade && point_in_sunlit_empty_zone(*target_pos, &state.sunlit_empty_zones)
            {
                return Err(
                    "Leap destination is recorded sunlit-empty with no cover within 20 km"
                        .to_owned(),
                );
            }
            let d = dist(state.pos, *target_pos);
            let leg = simulate_leap_leg(&state.ship_params, d, 1_500.0, 0.8, false);
            // Proposer-only escape capacitor reserve (E4: NEVER applied to emergency backups).
            let escape_reserve = escape_leap_cap_reserve_mj(&state.ship_params);
            let cap_after_leap = state.cap_mj - leg.cap_used_mj;
            if cap_after_leap < escape_reserve {
                return Err(format!(
                    "Leap capacitor shortfall: {:.1} MJ left after {:.0} km leg (< {:.1} MJ escape reserve)",
                    cap_after_leap,
                    d / 1_000.0,
                    escape_reserve
                ));
            }
            if state.fuel_kg < leg.fuel_used_units {
                return Err(format!(
                    "Leap fuel shortfall: {:.1} kg < {:.1} kg required",
                    state.fuel_kg, leg.fuel_used_units
                ));
            }
            // Simulate entire committed Leap + coast + landing crawl, consuming onboard Thermal
            // Salves if needed so zero-salve sunlit legs fail while salved legs (e.g. Observed flight's
            // 268 km Slingshot -> Ingot with 5 salves) pass without double-counting spent salves.
            let crawl_s = 1_500.0 / state.ship_params.cruise_speed_mps.max(20.0);
            let mut salves_left = state.thermal_salves;
            let step_salved = |sim: &mut SimState,
                               salves_left: &mut u32,
                               dur_s: f64,
                               heat_off: f64,
                               cap_net: f64,
                               seg_dps: f64,
                               fuel_rate: f64| {
                if dur_s <= 0.0 || !dur_s.is_finite() {
                    return;
                }
                let capped_s = dur_s.min(3_600.0);
                let chunks = (capped_s / 2.0).ceil().max(1.0) as usize;
                let dt = capped_s / (chunks as f64);
                for _ in 0..chunks {
                    if !sim.alive {
                        break;
                    }
                    if sim.heat_grace >= 0.55 && sim.salve_immune_s <= dt && *salves_left > 0 {
                        *salves_left -= 1;
                        sim.salve_immune_s = cal.salve_immune_s;
                    }
                    sim.step_segment(
                        dt,
                        state.sunlit_external_k,
                        heat_off,
                        cap_net,
                        seg_dps,
                        fuel_rate,
                        cal,
                    );
                }
            };
            step_salved(
                &mut sim,
                &mut salves_left,
                leg.hold_s,
                state.effective_leap_offset_k(cal),
                -state.ship_params.leap_cap_drain_mw,
                dps,
                state.ship_params.leap_fuel_rate_per_s,
            );
            step_salved(
                &mut sim,
                &mut salves_left,
                leg.decel_s + crawl_s,
                state.effective_sublight_offset_k(cal),
                0.0,
                0.0,
                0.0,
            );
            next.pos = *target_pos;
            next.speed_mps = 0.0;
            next.vel = [0.0, 0.0, 0.0];
            next.leaping = false;
            next.thermal_salves = salves_left;
            next.external_k = if *target_in_shade {
                SHADOW_TEMP_K
            } else {
                state.sunlit_external_k
            };
        }
        ProposedAction::CastCommit {
            target_pos,
            landing_spread_m,
            nearest_atlas_cover_m,
            second_atlas_cover_m,
            dest_external_k,
            dest_external_k_known,
        } => {
            if *dest_external_k_known
                && dest_external_k.is_finite()
                && *dest_external_k > EXTREME_HEAT_EXTERNAL_K
            {
                return Err(format!(
                    "cast destination is in extreme star heat ({dest_external_k:.0} K > {EXTREME_HEAT_EXTERNAL_K:.0} K)"
                ));
            }
            let projected_dest_k = if !*dest_external_k_known && *dest_external_k > EXTREME_HEAT_EXTERNAL_K {
                state.sunlit_external_k.min(EXTREME_HEAT_EXTERNAL_K)
            } else {
                *dest_external_k
            };
            if let Some(tp) = target_pos {
                if point_in_kill_zone(*tp, &state.kill_zones) {
                    return Err("cast destination sits inside a player-kill zone".to_owned());
                }
                if point_in_hazard_zone(*tp, &state.hazard_zones) {
                    return Err("cast destination sits inside a static hazard zone".to_owned());
                }
                // (with salves a caster may go there: the way out is the next cast, ready some 20 s later)
                if point_in_sunlit_empty_zone(*tp, &state.sunlit_empty_zones) && !salves_carry(state, cal) {
                    return Err(
                        "cast destination is recorded sunlit-empty with no cover within 20 km"
                            .to_owned(),
                    );
                }
            }
            // Blind-arrival budget: assume nearest remembered occluder is gone (use second cover
            // plus landing_spread_m; if unknown, require a conservative 300 km escape Leap budget).
            let cover_dist_m = second_atlas_cover_m
                .or(*nearest_atlas_cover_m)
                .unwrap_or(200_000.0)
                + landing_spread_m.max(0.0);
            let (leap_cap_mj, min_cap_mj) =
                blind_arrival_cast_cap_needed_mj(&state.ship_params, cover_dist_m);
            let cap_after_escape = state.cap_mj - leap_cap_mj;
            if projected_dest_k >= state.overheat_at_k && state.cap_mj < min_cap_mj {
                return Err(format!(
                    "{BLIND_ARRIVAL_CAP_SHORTFALL_PREFIX}: {:.0} km worst-case shade Leap (spread {:.0} km) leaves {:.1} MJ",
                    cover_dist_m / 1_000.0,
                    landing_spread_m / 1_000.0,
                    cap_after_escape
                ));
            }
            // Also verify thermal exposure across that blind-arrival escape leg using onboard salves.
            let thermal = forecast_cast_commit(
                state,
                projected_dest_k,
                cover_dist_m,
                cal,
            );
            // (a ship in the sun with no shade to reach only gets hotter by staying: on 2026-12-19 this
            // check held one at an empty place, at a salve a minute)
            let stranded = || {
                state.external_k >= state.overheat_at_k
                    && state.thermal_salves > 0
                    && !enumerate_backups(state, cal).iter().any(|plan| plan.outcome.survived_to_safe)
            };
            // If already overheating in sunlight before casting into another sunlit zone, cool in
            // nearby shade first when one is reachable (rather than arriving hot on salves).
            if state.internal_k >= state.overheat_at_k
                && state.heat_grace >= 0.50
                && projected_dest_k >= state.overheat_at_k
                && !stranded()
            {
                return Err(format!(
                    "already overheating (grace {:.2}) before hot cast; cool in reachable shade first",
                    state.heat_grace
                ));
            }
            let can_recover_after_injuries =
                projected_dest_k + cal.idle_heat_offset_k < state.overheat_at_k
                    || nearest_atlas_cover_m.is_some()
                    || (state.cast_can_escape_by_cast
                        && projected_dest_k < crate::thermal::CAST_SAFE_START_K);
            let within_injury_budget = if state.max_shell_injuries > 0.0 && can_recover_after_injuries {
                thermal.survives && thermal.new_shell_injuries <= state.max_shell_injuries + 1e-4
            } else {
                thermal.survives
                    && (state.heat_triggered
                        || thermal.peak_heat_grace < 1.0 - cal.grace_margin)
            };
            if !within_injury_budget && !stranded() {
                if state.max_shell_injuries > 0.0 && !can_recover_after_injuries {
                    return Err(format!(
                        "blind-arrival cast refused: overheating landing ({projected_dest_k:.0} K) has no known shade near landing and insufficient fuel to cast out (projected {:.1} shell injuries)",
                        thermal.new_shell_injuries
                    ));
                }
                return Err(format!(
                    "blind-arrival cast thermal budget exceeded (peak grace {:.2}, projected {:.1} shell injuries, salves {})",
                    thermal.peak_heat_grace, thermal.new_shell_injuries, state.thermal_salves
                ));
            }
            // Cast arrival is verified; reflect post-cast state cleanly.
            next.external_k = SHADOW_TEMP_K;
            next.internal_k = thermal.internal_k;
            next.heat_grace = thermal.heat_grace;
            next.heat_triggered = thermal.heat_triggered;
            next.shell_points = thermal.shell_points;
            next.cap_mj = cap_after_escape.max(0.0);
            return Ok((next, true));
        }
        ProposedAction::Jump => {
            sim.step_segment(15.0, state.external_k, cal.idle_heat_offset_k, 0.0, dps, 0.0, cal);
        }
    }

    next.internal_k = sim.internal_k;
    next.heat_grace = sim.heat_grace;
    next.heat_triggered = sim.heat_triggered;
    next.salve_immune_s = sim.salve_immune_s;
    next.shell_points = sim.shell_points;
    next.hull_hp = sim.hull_hp;
    next.cap_mj = sim.cap_mj.max(0.0);
    next.fuel_kg = sim.fuel_kg;
    let commit_ok = sim.alive
        && sim.min_cap_mj >= 0.0
        && sim.peak_internal_k < cal.critical_temp_ceiling_k
        && (state.heat_triggered || sim.peak_heat_grace < 1.0 - cal.grace_margin);
    Ok((next, commit_ok))
}

/// Salves with which the ship may be in sunlight without a certified way to shade: some 11 minutes.
const SALVES_TO_EXPLORE: u32 = 8;
/// Default shell injuries up to which it may (AGENTS.md: heal first above 30).
const SHELL_TO_EXPLORE: f64 = super::DEFAULT_MAX_SHELL_INJURIES;
/// Fresh-shell ceiling under which an explicit step `min_salves: 0` is honored (e.g. a cold-start
/// HotSite sortie to fetch the first C-Salt and corpse before any salves exist).
const ZERO_SALVE_MAX_SHELL: f64 = 10.0;
/// Hard cap for step-requested `max_shell` under `salves_carry` when carrying >= 8 salves.
const SALVES_MAX_EXPLORE_SHELL: f64 = 85.0;

/// Whether salves alone keep the ship safe while it looks for shade. After a server restart no shade is
/// known anywhere: on 2026-12-19 every Leap was refused with 25 salves aboard.
pub(super) fn salves_carry(state: &WorldState, cal: &SafetyCalibration) -> bool {
    let shell_cap = state
        .max_salve_shell
        .map_or(SHELL_TO_EXPLORE, |cap| cap.clamp(SHELL_TO_EXPLORE, SALVES_MAX_EXPLORE_SHELL));
    let min_salves = if state.shell_points < ZERO_SALVE_MAX_SHELL
        && state.min_salves_explore == Some(0)
    {
        0
    } else if state.shell_points <= SHELL_TO_EXPLORE {
        state
            .min_salves_explore
            .map_or(SALVES_TO_EXPLORE, |n| n.clamp(1, SALVES_TO_EXPLORE))
    } else {
        SALVES_TO_EXPLORE
    };
    let effective_salves = state.thermal_salves + u32::from(state.heat_immune || state.salve_immune_s > 0.0);
    effective_salves >= min_salves
        && state.shell_points <= shell_cap
        && !state.heat_triggered
        && state.heat_grace < 1.0 - cal.grace_margin
        && !state.threats.under_active_fire
        && !state.threats.known_hostile_evade
        && !state.strain_active()
        && !state.corruption_active()
}

/// Picks the best non-`Hold` escape plan from `backups` when the ship is already exposed outside
/// shade: prefers certified/survivable clean cover first, then any clean non-`Hold` shade so the
/// guard never stands still in sunlight even when low capacitor requires recharging toward shade.
pub(super) fn best_non_hold_escape(backups: &[BackupPlan]) -> Option<BackupPlan> {
    backups
        .iter()
        .find(|b| {
            !matches!(b.primitive, BackupPrimitive::Hold)
                && (b.outcome.certified || b.outcome.survived_to_safe)
                && !b.outcome.in_kill_zone
        })
        .or_else(|| {
            backups
                .iter()
                .find(|b| !matches!(b.primitive, BackupPrimitive::Hold) && !b.outcome.in_kill_zone)
        })
        .or_else(|| {
            backups
                .iter()
                .find(|b| !matches!(b.primitive, BackupPrimitive::Hold))
        })
        .cloned()
}

/// Core Predictive Safety Filter entrypoint called on every telemetry tick and `Gate` check.
pub fn evaluate_safety_filter(
    state: &WorldState,
    action: &ProposedAction,
    cal: &SafetyCalibration,
) -> SafetyDecision {
    let current_backups = enumerate_backups(state, cal);
    let best_current = current_backups.first().cloned();

    // Immediate reactive preemption on active fire, Strain, or Corruption.
    let strain_or_corruption = state.strain_active() || state.corruption_active();
    let hard_immediate_threat = state.threats.under_active_fire || strain_or_corruption;
    if hard_immediate_threat
        && let Some(backup) = best_current
    {
        let reason = if strain_or_corruption && !state.threats.under_active_fire {
            "active Strain/Corruption hazard detected: executing best escape backup".to_owned()
        } else {
            "active threat/hazard detected: executing best escape backup".to_owned()
        };
        return SafetyDecision::PreemptForBackup {
            backup,
            can_resume_when_rested: true,
            reason,
        };
    }

    // Someone the ship has to leave does nothing yet. It leaves by a way that does it no harm, when there is
    // one. Players who could kill it before it got away from their first hit it leaves also when the sunlight
    // on the way injures it, since heat kills only when the injuries fill the shell. Otherwise it holds in
    // shade until it is cool or under fire.
    if state.threats.known_hostile_evade {
        let in_shade_now =
            state.external_k + cal.idle_heat_offset_k + state.thermal_residual_k < state.overheat_at_k;
        let could_be_killed = state.threats.leap_first;
        // Over an estimate alone while resting in shade (nobody targeting, attacking, or closing
        // in), never pick an open way that injures the Shell; stay or move within shade instead.
        let estimate_in_shade = in_shade_now
            && state.threats.estimate_only
            && !state.threats.under_active_fire
            && !state.threats.attacking_me
            && !state.threats.targeting_me;
        // Every way begins with the Leap out of their reach.
        let leaps_out = could_be_killed && close_armed_attacker_needs_leap_first(state, false);
        let mut ways_out = current_backups.iter().filter(|b| match b.primitive {
            BackupPrimitive::Hold => false,
            BackupPrimitive::Shade { .. } => !leaps_out,
            BackupPrimitive::AwayThenShade { .. } => true,
        });
        let clean_escape = ways_out.clone().find(|b| {
            b.outcome.certified && b.outcome.new_shell_injuries <= 0.01 && !state.heat_triggered
        });
        let survivable = |b: &&BackupPlan| {
            could_be_killed && b.outcome.survived_to_safe && !estimate_in_shade
        };
        if let Some(escape) = clean_escape.or_else(|| ways_out.find(survivable)).cloned() {
            return SafetyDecision::PreemptForBackup {
                backup: escape,
                can_resume_when_rested: true,
                reason: "someone to leave is near: escaping by the way that harms the ship least".to_owned(),
            };
        }
        if in_shade_now
            && let Some(hold) = current_backups
                .iter()
                .find(|b| matches!(b.primitive, BackupPrimitive::Hold))
                .cloned()
        {
            return SafetyDecision::PreemptForBackup {
                backup: hold,
                can_resume_when_rested: true,
                reason: "someone to leave is near: holding in shade, because every way out would harm the ship more"
                    .to_owned(),
            };
        }
        if let Some(backup) = best_current {
            return SafetyDecision::PreemptForBackup {
                backup,
                can_resume_when_rested: true,
                reason: "known hostile nearby in sunlight: executing best shade/escape backup"
                    .to_owned(),
            };
        }
    }

    // When a non-combat flight is already following a known path (either a planned flight or an
    // active script `fly_to`), compare continuing on that path against turning back to shade:
    // - If continuing stays within the 0-injury grace budget (`SAFE_PEAK_GRACE = 0.80`), allow it
    //   without breaking off.
    // - Even above grace budget, only preempt when a backup to shade is strictly safer (saves the
    //   ship from dying, causes fewer Shell injuries, or reaches shade sooner with lower grace).
    if matches!(action, ProposedAction::PreemptibleStep { .. })
        && let Some(ref plan) = state.planned_flight
        && !state.threats.under_active_fire
        && !state.threats.known_hostile_evade
        && !strain_or_corruption
        && state.external_k <= EXTREME_HEAT_EXTERNAL_K
    {
        let live = plan.live_remaining(state, cal);
        if plan.within_budget(state, &live) {
            let backup = best_current
                .unwrap_or_else(|| simulate_backup(state, BackupPrimitive::Hold, false, cal));
            return SafetyDecision::Allow {
                best_backup: backup,
                reason: format!(
                    "continuing on planned flight ({:.0} s left, peak {:.0} K, grace {:.2}, {:.1} injuries)",
                    live.remaining_s, live.peak_internal_k, live.peak_grace, live.new_shell_injuries
                ),
            };
        }
        let best_escape = best_non_hold_escape(&current_backups);
        let backup_strictly_safer = best_escape.as_ref().is_some_and(|b| {
            if !b.outcome.survived_to_safe {
                return false;
            }
            if !live.survives {
                return true;
            }
            // When the flight allows no injuries and continuing would injure while retreating to
            // shade is still injury-free, break off to abort safely with zero injuries.
            if plan.max_shell_injuries <= 0.0
                && b.outcome.new_shell_injuries <= 0.01
                && live.new_shell_injuries > 0.05
            {
                return true;
            }
            // Turning back leaves the ship in shade where it must start the flight again, so
            // weigh retreating plus restarting from that shade against finishing the leg.
            let mut from_backup = rested_world_state(state);
            from_backup.pos = backup_end_point(b, state.pos);
            let restart = plan.live_remaining(&from_backup, cal);
            restart.survives
                && b.outcome.new_shell_injuries + restart.new_shell_injuries + 0.05
                    < live.new_shell_injuries
        });
        let active_or_hot = state.leaping
            || state.speed_mps > 1.0
            || state.heat_grace > 0.0
            || state.heat_triggered
            || (state.overheat_at_k > 0.0 && state.internal_k >= state.overheat_at_k);
        if backup_strictly_safer
            && active_or_hot
            && crate::thermal::is_sunlight(state.external_k)
            && let Some(escape) = best_escape
        {
            return SafetyDecision::PreemptForBackup {
                backup: escape,
                can_resume_when_rested: true,
                reason: format!(
                    "retreating to shade is safer than continuing to planned goal ({:.0} s left, {:.1} injuries, grace {:.2})",
                    live.remaining_s, live.new_shell_injuries, live.peak_grace
                ),
            };
        }
        if live.survives && plan.goal_in_shade {
            let backup = best_current
                .unwrap_or_else(|| simulate_backup(state, BackupPrimitive::Hold, false, cal));
            return SafetyDecision::Allow {
                best_backup: backup,
                reason: format!(
                    "continuing on planned flight to shade ({:.0} s left, {:.1} injuries) is no worse than turning back",
                    live.remaining_s, live.new_shell_injuries
                ),
            };
        }
    }

    // Project state across the proposed action's commit window.
    let (post_state, commit_ok) = match project_after_commit(state, action, cal) {
        Ok(res) => res,
        Err(reason) => {
            // Re-test from rested state to distinguish temporary low-cap/heat vs infeasible plan.
            let rested = rested_world_state(state);
            let rested_ok = matches!(project_after_commit(&rested, action, cal), Ok((_, true)));
            if rested_ok
                && let Some(backup) = if is_in_safe_set(state, cal) {
                    best_current.clone()
                } else {
                    best_non_hold_escape(&current_backups).or_else(|| best_current.clone())
                }
            {
                return SafetyDecision::PreemptForBackup {
                    backup,
                    can_resume_when_rested: true,
                    reason: format!("{reason}; resting in backup first"),
                };
            }
            return SafetyDecision::RejectInfeasible {
                best_backup: if is_in_safe_set(state, cal) {
                    None
                } else {
                    best_non_hold_escape(&current_backups).or(best_current)
                },
                reason,
            };
        }
    };

    // For CastCommit, blind-arrival certification already verified escape cover; check post-state.
    if matches!(action, ProposedAction::CastCommit { .. })
        && commit_ok
        && let Some(backup) = best_current
    {
        return SafetyDecision::Allow {
            best_backup: backup,
            reason: "cast blind-arrival budget certified".to_owned(),
        };
    }

    let post_backups = enumerate_backups(&post_state, cal);
    let post_certified = commit_ok
        && post_backups.first().is_some_and(|b| b.outcome.certified)
        && passes_n_minus_1_rule(&post_backups);

    if post_certified {
        return SafetyDecision::Allow {
            best_backup: post_backups[0].clone(),
            reason: "certified: feasible backup exists after commit window".to_owned(),
        };
    }

    // No shade known, but salves to look for some (AGENTS.md: unknown light only with 5 or more).
    // When a step explicitly sets `min_salves` (only honored at shell <= 30), `commit_ok` already
    // proved the ship finishes the committed leg without heat injury using its onboard salves, so
    // check `salves_carry(state, cal)` against the pre-leg salve stock plus clean post-leg state.
    let salves_ok = salves_carry(&post_state, cal)
        || (state.min_salves_explore.is_some()
            && salves_carry(state, cal)
            && !post_state.heat_triggered
            && post_state.heat_grace < 1.0 - cal.grace_margin
            && post_state.shell_points <= SHELL_TO_EXPLORE);
    if commit_ok && salves_ok {
        return SafetyDecision::Allow {
            // (a resting ship flies this one: with Hold here it drifted in the sun on 2026-12-19, spending
            // salves, 27 km from a Pitch)
            best_backup: post_backups
                .iter()
                .find(|b| !matches!(b.primitive, BackupPrimitive::Hold) && b.outcome.survived_to_safe)
                .cloned()
                .unwrap_or_else(|| simulate_backup(&post_state, BackupPrimitive::Hold, false, cal)),
            reason: "no shade certified: carried by salves".to_owned(),
        };
    }

    // Veto-not-plan: re-test the proposed action from a rested state (full cap, zero grace).
    let rested = rested_world_state(state);
    let mut rested_fail_detail: Option<String> = None;
    let rested_certified = match project_after_commit(&rested, action, cal) {
        Ok((r_post, true)) => {
            let r_backups = enumerate_backups(&r_post, cal);
            let best_ok = r_backups.first().is_some_and(|b| b.outcome.certified);
            let n1_ok = passes_n_minus_1_rule(&r_backups);
            if !(best_ok && n1_ok) {
                rested_fail_detail = Some(describe_uncertified_state(
                    &r_post,
                    true,
                    &r_backups,
                    n1_ok,
                    cal,
                ));
            }
            best_ok && n1_ok
        }
        Ok((r_post, false)) => {
            let r_backups = enumerate_backups(&r_post, cal);
            rested_fail_detail = Some(describe_uncertified_state(
                &r_post,
                false,
                &r_backups,
                passes_n_minus_1_rule(&r_backups),
                cal,
            ));
            false
        }
        Err(err) => {
            rested_fail_detail = Some(err);
            false
        }
    };

    if rested_certified
        && let Some(backup) = if is_in_safe_set(state, cal) {
            best_current.clone()
        } else {
            best_non_hold_escape(&current_backups).or_else(|| best_current.clone())
        }
    {
        return SafetyDecision::PreemptForBackup {
            backup,
            can_resume_when_rested: true,
            reason: "post-commit backup uncertified from current vitals; resting in backup"
                .to_owned(),
        };
    }

    let detail = rested_fail_detail.unwrap_or_else(|| {
        describe_uncertified_state(
            &post_state,
            commit_ok,
            &post_backups,
            passes_n_minus_1_rule(&post_backups),
            cal,
        )
    });

    SafetyDecision::RejectInfeasible {
        best_backup: if is_in_safe_set(state, cal) {
            None
        } else {
            best_non_hold_escape(&current_backups).or(best_current)
        },
        reason: format!(
            "proposed action uncertified even from rested state: {detail} (replan required)"
        ),
    }
}

pub(super) fn describe_uncertified_state(
    post_state: &WorldState,
    commit_ok: bool,
    backups: &[BackupPlan],
    n_minus_1_ok: bool,
    cal: &SafetyCalibration,
) -> String {
    let mut parts = Vec::new();
    if !commit_ok {
        parts.push(format!(
            "commit_ok=false (temp={:.0} K, heat_grace={:.2}, heat_triggered={}, shell={:.1}/{:.1}, hull={:.0})",
            post_state.internal_k,
            post_state.heat_grace,
            post_state.heat_triggered,
            post_state.shell_points,
            post_state.shell_points_cap,
            post_state.hull_hp
        ));
    }
    let min_salves = post_state
        .min_salves_explore
        .unwrap_or(SALVES_TO_EXPLORE);
    parts.push(format!(
        "external={:.0} K, occluders={}, thermal_salves={} (need {} to carry sunlit space), shell={:.1}",
        post_state.external_k,
        post_state.occluders.len(),
        post_state.thermal_salves,
        min_salves,
        post_state.shell_points
    ));
    if let Some(best) = backups.first() {
        let o = &best.outcome;
        parts.push(format!(
            "best_backup={:?}(certified={}, survived={}, in_kill_zone={}, peak_temp={:.0} K, peak_grace={:.2}, new_injuries={:.1}, end_cap={:.0} MJ)",
            best.primitive,
            o.certified,
            o.survived_to_safe,
            o.in_kill_zone,
            o.peak_internal_k,
            o.peak_heat_grace,
            o.new_shell_injuries,
            o.end_cap_mj
        ));
    } else {
        parts.push("no backup candidates".to_owned());
    }
    if !n_minus_1_ok {
        parts.push(format!(
            "n-1 cover rule failed (grace_margin={:.2})",
            cal.grace_margin
        ));
    }
    parts.join("; ")
}

/// Resume predicate (R6): a preempted step resumes as soon as the pending action certifies
/// from the current state (no arbitrary 0.15 heat grace threshold).
pub fn should_resume_pending(
    state: &WorldState,
    pending_action: &ProposedAction,
    cal: &SafetyCalibration,
) -> bool {
    matches!(
        evaluate_safety_filter(state, pending_action, cal),
        SafetyDecision::Allow { .. }
    )
}

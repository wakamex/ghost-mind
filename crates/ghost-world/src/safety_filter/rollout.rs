use super::*;

/// 1D segment simulator advancing thermal, grace, shell injury, hull HP, and capacitor over
/// `(duration_s, external_k, heat_offset_k, cap_delta_mw, dps, fuel_rate_per_s)`.
#[derive(Debug, Clone)]
pub(super) struct SimState {
    pub(super) internal_k: f64,
    pub(super) heat_grace: f64,
    pub(super) heat_triggered: bool,
    pub(super) salve_immune_s: f64,
    pub(super) shell_points: f64,
    pub(super) shell_points_cap: f64,
    pub(super) hull_hp: f64,
    pub(super) hull_max: f64,
    pub(super) cap_mj: f64,
    pub(super) cap_max_mj: f64,
    pub(super) fuel_kg: f64,
    pub(super) tau_heat_s: f64,
    pub(super) tau_cool_s: f64,
    pub(super) overheat_at_k: f64,
    pub(super) thermal_residual_k: f64,
    pub(super) peak_heat_grace: f64,
    pub(super) peak_internal_k: f64,
    pub(super) min_cap_mj: f64,
    pub(super) elapsed_s: f64,
    pub(super) alive: bool,
    pub(super) death_time_s: f64,
    pub(super) initial_shell_points: f64,
    pub(super) initial_hull_hp: f64,
}

impl SimState {
    pub(super) fn from_world(w: &WorldState, cal: &SafetyCalibration, use_thermal_salve: bool) -> Self {
        let mut imm = w.salve_immune_s.max(0.0);
        if w.heat_immune && imm < 5.0 {
            imm = 5.0;
        }
        if use_thermal_salve {
            imm = imm.max(cal.salve_immune_s);
        }
        Self {
            internal_k: w.internal_k,
            heat_grace: w.heat_grace.clamp(0.0, 1.0),
            heat_triggered: w.heat_triggered,
            salve_immune_s: imm,
            shell_points: w.shell_points,
            shell_points_cap: w.shell_points_cap.max(1.0),
            hull_hp: w.hull_hp.max(0.0),
            hull_max: w.hull_max.max(1.0),
            cap_mj: w.cap_mj.clamp(0.0, w.cap_max_mj.max(1.0)),
            cap_max_mj: w.cap_max_mj.max(1.0),
            fuel_kg: w.fuel_kg.max(0.0),
            tau_heat_s: if w.tau_heat_s > 1.0 {
                w.tau_heat_s
            } else {
                cal.tau_heat_default_s
            },
            tau_cool_s: if w.tau_cool_s > 1.0 {
                w.tau_cool_s
            } else {
                cal.tau_cool_default_s
            },
            overheat_at_k: w.overheat_at_k.max(100.0),
            thermal_residual_k: w.thermal_residual_k.max(0.0),
            peak_heat_grace: w.heat_grace.clamp(0.0, 1.0),
            peak_internal_k: w.internal_k,
            min_cap_mj: w.cap_mj,
            elapsed_s: 0.0,
            alive: w.hull_hp > 0.0 && w.shell_points < w.shell_points_cap.max(1.0),
            death_time_s: f64::INFINITY,
            initial_shell_points: w.shell_points,
            initial_hull_hp: w.hull_hp.max(0.0),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_segment(
        &mut self,
        duration_s: f64,
        external_k: f64,
        heat_offset_k: f64,
        cap_net_mw: f64,
        dps: f64,
        fuel_rate_per_s: f64,
        cal: &SafetyCalibration,
    ) {
        if duration_s <= 0.0 || !duration_s.is_finite() || !self.alive {
            return;
        }
        // Cap any single rollout segment to 2 hours of simulated time so galactic-scale quotes
        // (such as inter-system laid_cast spreads of 1e15+ m) can never spin billions of steps.
        let clamped_s = duration_s.min(7_200.0);
        let step_target = cal.dt_s.max(1.0);
        let n = (clamped_s / step_target).ceil().max(1.0) as usize;
        let dt = clamped_s / (n as f64);
        let eq_k = external_k + heat_offset_k + self.thermal_residual_k;
        // Hoist exponentials out of the inner integration loop (~20x speedup on long rollouts).
        let decay_heat = (-dt / self.tau_heat_s).exp();
        let decay_cool = (-dt / self.tau_cool_s).exp();
        let inv_drain = dt / cal.grace_drain_s;
        let base_dps = dps.max(0.0);
        for _ in 0..n {
            if !self.alive {
                break;
            }
            let prev_elapsed = self.elapsed_s;
            let prev_hull = self.hull_hp;
            let prev_shell = self.shell_points;
            let decay = if eq_k >= self.internal_k {
                decay_heat
            } else {
                decay_cool
            };
            self.internal_k = eq_k + (self.internal_k - eq_k) * decay;
            self.peak_internal_k = self.peak_internal_k.max(self.internal_k);

            // Capacitor and fuel.
            self.cap_mj = (self.cap_mj + cap_net_mw * dt).clamp(-1_000.0, self.cap_max_mj);
            self.min_cap_mj = self.min_cap_mj.min(self.cap_mj);
            self.fuel_kg = (self.fuel_kg - fuel_rate_per_s * dt).max(0.0);

            // Combat + critical thermal hull damage.
            let total_dps = if self.internal_k >= SHIP_CRITICAL_TEMP_K {
                base_dps + 150.0
            } else {
                base_dps
            };
            if total_dps > 0.0 {
                self.hull_hp = (self.hull_hp - total_dps * dt).max(0.0);
            }

            // Heat grace + latched injury accumulation.
            let immune_now = self.salve_immune_s > 0.0;
            if immune_now {
                self.salve_immune_s = (self.salve_immune_s - dt).max(0.0);
            }

            if self.internal_k >= self.overheat_at_k {
                if !immune_now {
                    let fill_step = cal.grace_fill_rate_per_s(self.internal_k, self.overheat_at_k) * dt;
                    self.heat_grace = (self.heat_grace + fill_step).min(1.0);
                    if self.heat_grace >= 1.0 {
                        self.heat_triggered = true;
                    }
                }
            } else {
                self.heat_grace = (self.heat_grace - inv_drain).max(0.0);
                if self.heat_grace <= 0.0 {
                    self.heat_triggered = false;
                }
            }
            self.peak_heat_grace = self.peak_heat_grace.max(self.heat_grace);

            let mut shell_rate = 0.0;
            if self.heat_triggered && !immune_now {
                shell_rate = cal.injury_rate_pts_per_s(self.internal_k, self.overheat_at_k);
                self.shell_points += shell_rate * dt;
            }

            self.elapsed_s += dt;
            if self.hull_hp <= 0.0 || self.shell_points >= self.shell_points_cap {
                self.alive = false;
                let t_hull = if self.hull_hp <= 0.0 && total_dps > 0.0 {
                    prev_elapsed + (prev_hull / total_dps).clamp(0.0, dt)
                } else {
                    f64::INFINITY
                };
                let t_shell = if self.shell_points >= self.shell_points_cap && shell_rate > 0.0 {
                    prev_elapsed
                        + ((self.shell_points_cap - prev_shell).max(0.0) / shell_rate)
                            .clamp(0.0, dt)
                } else {
                    f64::INFINITY
                };
                self.death_time_s = t_hull.min(t_shell).min(self.elapsed_s);
                break;
            }
        }
    }

    /// Simulates cooling down in shade (`SHADOW_TEMP_K`) until `internal_k < overheat_at_k`
    /// and `heat_triggered == false` (capturing cooling-tail injuries!), up to 180 s.
    pub(super) fn finish_cooling_in_shade(&mut self, shade_ext_k: f64, dps: f64, cal: &SafetyCalibration) {
        let mut cooled_s = 0.0;
        while self.alive
            && cooled_s < 180.0
            && (self.internal_k >= self.overheat_at_k || self.heat_triggered)
        {
            self.step_segment(
                cal.dt_s,
                shade_ext_k,
                cal.idle_heat_offset_k,
                0.0,
                dps,
                0.0,
                cal,
            );
            cooled_s += cal.dt_s;
        }
    }
}

/// Active combat DPS used for rollout evaluation.
pub(super) fn active_combat_dps(state: &WorldState, cal: &SafetyCalibration) -> f64 {
    if !state.threats.under_active_fire {
        return 0.0;
    }
    if state.threats.observed_dps > 1.0 {
        state.threats.observed_dps
    } else {
        cal.fallback_observed_dps
    }
}

/// Exact Assembly (type 95968) rotational dogma constants from client static data and
/// angular turn dynamics:
/// - `torque` (attr 6251) = `900,000`
/// - `angularAgility` (attr 5203) = `0.5` (multiplies `agility`, which already carries
///   `section_response_time(N)` past 3 sections via `get_ship_stats` "Inertia Modifier")
/// - top turn rate = `torque * 1.3e-5 / radius`, where the radius is how far the farthest corner of the root Section's
///   collision shape lies from that Section's origin ([`crate::wire::parse_root_turn_radius`]). The root is the Section
///   that the ship is steered from, and no other Section counts.
/// - `skills::face` stops once `dot >= 0.996` (`acos(0.996) ~= 0.08945 rad`).
pub const ASSEMBLY_BASE_TORQUE: f64 = 900_000.0;
pub const ASSEMBLY_ANGULAR_AGILITY: f64 = 0.5;
/// That of an Exclave General Root 04, which gives 1.46 rad/s. Such a ship has turned 9% faster still.
pub const DEFAULT_ROOT_TURN_RADIUS_M: f64 = 8.03;
const FACE_ALIGN_TOLERANCE_RAD: f64 = 0.089_45;
const ALIGN_COMMAND_OVERHEAD_S: f64 = 0.5;

/// Solves `omega_max * (t - tau * (1 - exp(-t / tau))) = theta` for first-order angular ramp-and-cap
/// slew time `t` (s). Exact to `< 1e-6 s`.
pub(super) fn solve_angular_slew_seconds(theta_rad: f64, omega_max: f64, tau_ang: f64) -> f64 {
    if theta_rad <= 0.0 || omega_max <= 0.0 {
        return 0.0;
    }
    let mut lo = 0.0_f64;
    let mut hi = (theta_rad / omega_max) + tau_ang + 1.0;
    for _ in 0..28 {
        let mid = 0.5 * (lo + hi);
        let swept = omega_max * (mid - tau_ang * (1.0 - (-mid / tau_ang).exp()));
        if swept < theta_rad {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Estimates departure align time (seconds) to turn the ship's nose from its current heading
/// (`state.forward`, falling back to velocity direction when moving or a conservative 90 deg turn
/// when unknown) onto `target`, using `max_angular_speed(torque, radius)`
/// cap and `tau_ang = mass * agility * angularAgility * 1e-6` ramp.
///
/// On a Root 04 that is 2.7 s for 90 degrees and 4.0 s for 180 at 1,496 t, and 3.5 s and 5.1 s at 3,294 t.
pub fn estimate_align_seconds(state: &WorldState, target: Vec3) -> f64 {
    let Some(want_dir) = normalize(sub(target, state.pos)) else {
        return ALIGN_COMMAND_OVERHEAD_S;
    };
    let cur_dir = state
        .forward
        .and_then(normalize)
        .or_else(|| (state.speed_mps > 10.0).then(|| normalize(state.vel)).flatten());
    let angle_rad = match cur_dir {
        Some(fwd) => dot(fwd, want_dir).clamp(-1.0, 1.0).acos(),
        None => std::f64::consts::FRAC_PI_2,
    };
    let theta_eff = (angle_rad - FACE_ALIGN_TOLERANCE_RAD).max(0.0);
    if theta_eff <= 0.0 {
        return ALIGN_COMMAND_OVERHEAD_S;
    }
    let omega_max = max_angular_speed(
        ASSEMBLY_BASE_TORQUE,
        state.turn_radius_m,
    )
    .max(0.05);
    let tau_ang = (state.ship_params.mass_kg.max(200_000.0)
        * state.ship_params.agility.max(0.5)
        * ASSEMBLY_ANGULAR_AGILITY
        * 1e-6)
        .max(0.2);
    ALIGN_COMMAND_OVERHEAD_S + solve_angular_slew_seconds(theta_eff, omega_max, tau_ang)
}

/// How long a ship with this time constant of its flight ([`LeapShipParams::tau_s`]) takes to turn right round on a
/// Root 04, from the order on.
pub fn half_turn_seconds(tau_s: f64) -> f64 {
    let omega_max = max_angular_speed(ASSEMBLY_BASE_TORQUE, DEFAULT_ROOT_TURN_RADIUS_M);
    let tau_ang = (tau_s * ASSEMBLY_ANGULAR_AGILITY).max(0.2);
    ALIGN_COMMAND_OVERHEAD_S + solve_angular_slew_seconds(std::f64::consts::PI, omega_max, tau_ang)
}

/// Whether the ship is out of the sun and cool sooner by a cast from where it is now than by the plan.
pub fn cast_is_sooner(state: &WorldState, plan: &BackupPlan) -> bool {
    let cal = SafetyCalibration::default();
    let mut sim = SimState::from_world(state, &cal, false);
    sim.step_segment(CAST_IN_THE_SUN_S, state.external_k, cal.idle_heat_offset_k, 0.0, 0.0, 0.0, &cal);
    sim.finish_cooling_in_shade(SHADOW_TEMP_K, 0.0, &cal);
    sim.alive && sim.elapsed_s < plan.outcome.time_to_safe_s
}

/// Evaluates one concrete backup primitive with optional `SalveWrap` from `state`.
pub(super) fn simulate_backup(
    state: &WorldState,
    primitive: BackupPrimitive,
    use_thermal_salve: bool,
    cal: &SafetyCalibration,
) -> BackupPlan {
    let mut sim = SimState::from_world(state, cal, use_thermal_salve);
    let dps = active_combat_dps(state, cal);
    let started_triggered = state.heat_triggered;
    let salves_used = u8::from(use_thermal_salve);

    let in_kill_zone;
    let reached_safe;
    let mut fuel_ok = true;
    let mut cap_ok = true;
    // Whether the way into shade is one that the ship gets to the end of, whatever it takes on the way.
    let mut arrives = false;
    let mut crawls_there = true;

    match &primitive {
        BackupPrimitive::Hold => {
            in_kill_zone = point_in_kill_zone(state.pos, &state.kill_zones);
            // Holding under active fire, active Strain/Corruption, or in sunlight is evaluated
            // over a 60 s horizon so its true survival time and injury cost are directly exposed.
            let hold_ext = state.external_k;
            let hold_is_thermally_safe =
                hold_ext + cal.idle_heat_offset_k + state.thermal_residual_k < state.overheat_at_k;
            let hold_has_threat = state.threats.under_active_fire
                || state.threats.known_hostile_evade
                || state.strain_active()
                || state.corruption_active();
            if hold_is_thermally_safe && !hold_has_threat {
                // (a ship that still coasts cools down all the same)
                sim.finish_cooling_in_shade(hold_ext, 0.0, cal);
                reached_safe = sim.alive;
            } else {
                // Simulate staying put up to 900 s (until death) so Hold in open sunlight never
                // wins on survival_time_s against a Shade crawl via a shorter simulation horizon.
                sim.step_segment(900.0, hold_ext, cal.idle_heat_offset_k, 0.0, dps, 0.0, cal);
                reached_safe = false;
            }
        }
        BackupPrimitive::Shade {
            point,
            use_leap,
            in_kill_zone: kz,
            undock_first,
            ..
        } => {
            in_kill_zone = *kz;
            if *undock_first {
                sim.step_segment(
                    cal.undock_clear_s,
                    state.external_k,
                    cal.idle_heat_offset_k,
                    0.0,
                    dps,
                    0.0,
                    cal,
                );
            }
            let d = dist(state.rests(), *point);
            let is_pure_shade = !state.threats.under_active_fire
                && !state.threats.known_hostile_evade
                && !state.strain_active()
                && !state.corruption_active();
            // Never model a Leap while indoors inside an enclosing structure or when the shade
            // Leap line at this place was found blocked on a pure shade escape; match `arbiter.rs`.
            let can_leap = *use_leap
                && !(is_pure_shade && state.shade_leap_blocked)
                && super::escape_shade_uses_leap(
                    state,
                    d,
                    is_pure_shade,
                    state.indoors,
                    None,
                )
                && state.ship_params.leap_speed_mps > state.ship_params.cruise_speed_mps * 2.0;

            let sub_off = state.effective_sublight_offset_k(cal);
            let idle_off = state.effective_idle_offset_k(cal);
            let leap_off = state.effective_leap_offset_k(cal);
            if can_leap && d >= BACKUP_LEAP_MIN_DISTANCE_M {
                let leg = simulate_leap_leg(&state.ship_params, d, 1_500.0, 0.8, false);
                let align_s = estimate_align_seconds(state, *point);
                sim.step_segment(
                    align_s,
                    state.sunlit_external_k,
                    sub_off,
                    0.0,
                    dps,
                    0.0,
                    cal,
                );
                // Active fire breaks quickly once Leap clears weapon range (~3 s).
                let leap_dps_s = (3.0_f64).min(leg.hold_s);
                let rest_leap_s = (leg.hold_s - leap_dps_s).max(0.0);
                let cap_net = -state.ship_params.leap_cap_drain_mw;
                let fuel_rate = state.ship_params.leap_fuel_rate_per_s;
                sim.step_segment(
                    leap_dps_s,
                    state.sunlit_external_k,
                    leap_off,
                    cap_net,
                    dps,
                    fuel_rate,
                    cal,
                );
                sim.step_segment(
                    rest_leap_s,
                    state.sunlit_external_k,
                    leap_off,
                    cap_net,
                    0.0,
                    fuel_rate,
                    cal,
                );
                // If cap ran out mid-Leap, ship drops to sublight crawl for the remaining distance!
                if sim.min_cap_mj < 0.0 {
                    cap_ok = false;
                    // Estimate remaining distance crawled at cruise speed.
                    let max_leap_s = (state.cap_mj / state.ship_params.leap_cap_drain_mw.max(0.1))
                        .min(leg.hold_s);
                    let frac_done = (max_leap_s / leg.hold_s.max(1.0)).clamp(0.0, 1.0);
                    let rem_m = d * (1.0 - frac_done);
                    let whole_crawl_s = rem_m / state.ship_params.cruise_speed_mps.max(20.0);
                    let crawl_s = whole_crawl_s.min(600.0);
                    crawls_there = crawl_s == whole_crawl_s;
                    sim.step_segment(
                        crawl_s,
                        state.sunlit_external_k,
                        sub_off,
                        0.0,
                        0.0,
                        0.0,
                        cal,
                    );
                } else {
                    // It coasts, and flies back by sublight as far as its miss has taken it out of the shade.
                    let across = (state.off_axis_m(*point, state.rests()) / d).min(1.0);
                    let crawl_s = LEAP_MISSES_M * across / state.ship_params.cruise_speed_mps.max(20.0);
                    sim.step_segment(
                        leg.decel_s + crawl_s,
                        state.sunlit_external_k,
                        sub_off,
                        0.0,
                        0.0,
                        0.0,
                        cal,
                    );
                }
                if sim.fuel_kg <= 0.0 && leg.fuel_used_units > 0.0 {
                    fuel_ok = false;
                }
            } else {
                // It turns, and falls behind by `tau_s` while it gets up to speed.
                let gets_going_s = estimate_align_seconds(state, *point) + state.ship_params.tau_s();
                let transit_s = (gets_going_s + d / state.ship_params.cruise_speed_mps.max(20.0)).min(600.0);
                // Charge crawl DPS only when the sublight path passes within weapon range (35 km)
                // of `attacker_pos` (or fail closed when `attacker_pos` is unknown).
                let crawl_under_fire = state.threats.under_active_fire
                    && state
                        .threats
                        .attacker_pos
                        .map(|ap| point_to_segment_distance(ap, state.pos, *point) < 35_000.0)
                        .unwrap_or(true);
                let crawl_dps = if crawl_under_fire { dps } else { 0.0 };
                sim.step_segment(
                    transit_s,
                    state.sunlit_external_k,
                    sub_off,
                    0.0,
                    crawl_dps,
                    0.0,
                    cal,
                );
            }
            // Arrive in shade (2.7 K). If still under fire at close range (< 25 km from attacker),
            // shade alone does NOT break fire!
            let still_under_fire = state
                .nearby_raiders
                .iter()
                .any(|r| r.pos.is_some_and(|p| dist(*point, p) <= RAIDER_COMPANY_RANGE_M))
                || (state.threats.under_active_fire
                    && state
                        .threats
                        .attacker_pos
                        .map(|ap| dist(*point, ap) < 35_000.0)
                        .unwrap_or(d < 25_000.0));
            let shade_dps = if still_under_fire { dps } else { 0.0 };
            sim.finish_cooling_in_shade(SHADOW_TEMP_K, shade_dps, cal);
            if still_under_fire && sim.alive {
                // Sitting in shade while still being shot: simulate continued damage.
                sim.step_segment(60.0, SHADOW_TEMP_K, idle_off, 0.0, dps, 0.0, cal);
            }
            let clears_strain = !state.strain_active() || point_clears_rift_strain(*point, state);
            arrives = crawls_there
                && !still_under_fire
                && fuel_ok
                && clears_strain
                && !state.corruption_active();
            reached_safe = arrives && sim.alive && cap_ok;
        }
        BackupPrimitive::AwayThenShade {
            escape_point,
            shade_occluder_id,
            shade_point,
            in_kill_zone: kz,
            undock_first,
        } => {
            in_kill_zone = *kz;
            let sub_off = state.effective_sublight_offset_k(cal);
            let idle_off = state.effective_idle_offset_k(cal);
            let leap_off = state.effective_leap_offset_k(cal);
            if *undock_first {
                sim.step_segment(
                    cal.undock_clear_s,
                    state.external_k,
                    idle_off,
                    0.0,
                    dps,
                    0.0,
                    cal,
                );
            }
            let d1 = dist(state.pos, *escape_point).max(10_000.0);
            let d2 = dist(*escape_point, *shade_point);
            let total_d = d1 + d2;
            if state.ship_params.has_online_leap {
                let leg = simulate_leap_leg(&state.ship_params, total_d, 1_500.0, 0.8, false);
                // Turn onto escape heading (scaled by nose angle & ship inertia) + first 3 s of
                // Leap take incoming fire before Leap clears weapon range.
                let align_s = estimate_align_seconds(state, *escape_point);
                sim.step_segment(
                    align_s,
                    state.sunlit_external_k,
                    sub_off,
                    0.0,
                    dps,
                    0.0,
                    cal,
                );
                let cap_net = -state.ship_params.leap_cap_drain_mw;
                let fuel_rate = state.ship_params.leap_fuel_rate_per_s;
                let fire_s = (3.0_f64).min(leg.hold_s);
                sim.step_segment(
                    fire_s,
                    state.sunlit_external_k,
                    leap_off,
                    cap_net,
                    dps,
                    fuel_rate,
                    cal,
                );
                sim.step_segment(
                    (leg.hold_s - fire_s).max(0.0),
                    state.sunlit_external_k,
                    leap_off,
                    cap_net,
                    0.0,
                    fuel_rate,
                    cal,
                );
                if sim.min_cap_mj < 0.0 {
                    cap_ok = false;
                }
                if sim.fuel_kg <= 0.0 && leg.fuel_used_units > 0.0 {
                    fuel_ok = false;
                }
                let crawl_s = 500.0 / state.ship_params.cruise_speed_mps.max(20.0);
                sim.step_segment(
                    leg.decel_s + crawl_s,
                    state.sunlit_external_k,
                    sub_off,
                    0.0,
                    0.0,
                    0.0,
                    cal,
                );
                // In the open the sun shines on the ship until a cast takes it away, or a way back, which lasts
                // about as long.
                let settle_ext_k = if shade_occluder_id.is_some() {
                    SHADOW_TEMP_K
                } else if state.sunlit_external_k + idle_off < state.overheat_at_k {
                    state.sunlit_external_k
                } else {
                    let (sun_k, at_rest_k) = (state.sunlit_external_k, idle_off);
                    sim.step_segment(CAST_IN_THE_SUN_S, sun_k, at_rest_k, 0.0, 0.0, 0.0, cal);
                    SHADOW_TEMP_K
                };
                sim.finish_cooling_in_shade(settle_ext_k, 0.0, cal);
                let raider_at_shade = state
                    .nearby_raiders
                    .iter()
                    .any(|r| r.pos.is_some_and(|p| dist(*shade_point, p) <= RAIDER_COMPANY_RANGE_M));
                let clears_strain = !state.strain_active()
                    || (point_clears_rift_strain(*escape_point, state)
                        && point_clears_rift_strain(*shade_point, state));
                reached_safe = sim.alive && cap_ok && fuel_ok && !raider_at_shade && clears_strain;
            } else {
                // No Leap online: sublight run away.
                let t = (d1 / state.ship_params.cruise_speed_mps.max(20.0)).min(180.0);
                sim.step_segment(
                    t,
                    state.sunlit_external_k,
                    cal.sublight_heat_offset_k,
                    0.0,
                    dps,
                    0.0,
                    cal,
                );
                reached_safe = false;
            }
        }
    }

    let new_injuries = (sim.shell_points - sim.initial_shell_points).max(0.0);
    let hull_lost_frac =
        ((sim.initial_hull_hp - sim.hull_hp).max(0.0) / sim.hull_max).clamp(0.0, 1.0);
    let grace_ok = started_triggered || sim.peak_heat_grace < 1.0 - cal.grace_margin;
    let temp_ok = sim.peak_internal_k < cal.critical_temp_ceiling_k;
    let certified = reached_safe
        && sim.alive
        && cap_ok
        && fuel_ok
        && grace_ok
        && temp_ok
        && sim.shell_points < sim.shell_points_cap;

    let from_atlas_fallback = matches!(
        primitive,
        BackupPrimitive::Shade {
            from_atlas_fallback: true,
            ..
        }
    );
    let outcome = RolloutOutcome {
        survived_to_safe: reached_safe && sim.alive && cap_ok && fuel_ok && temp_ok,
        arrives_alive: (arrives || reached_safe) && sim.alive && temp_ok,
        survival_time_s: if reached_safe && sim.alive {
            sim.elapsed_s + 1_000.0
        } else if sim.alive {
            sim.elapsed_s
        } else {
            sim.death_time_s
        },
        new_shell_injuries: new_injuries,
        hull_lost_frac,
        in_kill_zone,
        from_atlas_fallback,
        is_hold: matches!(primitive, BackupPrimitive::Hold),
        salves_used,
        time_to_safe_s: sim.elapsed_s,
        peak_heat_grace: sim.peak_heat_grace,
        peak_internal_k: sim.peak_internal_k,
        end_cap_mj: sim.cap_mj.max(0.0),
        certified,
    };

    BackupPlan {
        primitive,
        use_thermal_salve,
        recharge_to_mj: None,
        outcome,
    }
}

/// Sunlit seconds one Thermal Salve is counted on to cover (about 85 s measured on 2026-12-19).
const SALVE_COVERS_S: f64 = 60.0;
/// Salves that must remain after a sunlit recharge.
const SALVES_SPARE: u8 = 2;
/// How fast the StarterStation ship's capacitor fills at rest (MJ/s), measured on 2026-12-19.
const RECHARGE_MW: f64 = crate::leap::STARTER_CAP_RECHARGE_MW;
/// Charge (MJ) kept beyond what the Leap home uses.
const RECHARGE_MARGIN_MJ: f64 = 10.0;

/// The way home through more sunlight than one salve covers: salve after salve, waiting first for the
/// charge when the shade is farther than it reaches. None when the salves do not last.
pub(super) fn on_salves(state: &WorldState, primitive: &BackupPrimitive, cal: &SafetyCalibration) -> Option<BackupPlan> {
    let BackupPrimitive::Shade { point, use_leap: true, .. } = primitive else { return None };
    let ship = &state.ship_params;
    let leg = simulate_leap_leg(ship, dist(state.pos, *point), 1_500.0, 0.8, false);
    let needed = leg.cap_used_mj + RECHARGE_MARGIN_MJ;
    if !ship.has_online_leap || (needed > state.cap_mj && needed > ship.cap_max_mj) {
        return None;
    }
    let wait_s = (needed - state.cap_mj).max(0.0) / RECHARGE_MW;
    let salves = ((wait_s + leg.total_flight_s) / SALVE_COVERS_S).ceil() as u8;
    if state.thermal_salves < (salves + SALVES_SPARE).into() {
        return None;
    }
    // (from after the wait: the controller uses a salve whenever heat grace calls for one)
    let mut charged = state.clone();
    charged.cap_mj = state.cap_mj.max(needed);
    charged.salve_immune_s = leg.total_flight_s + 120.0;
    let mut plan = simulate_backup(&charged, primitive.clone(), false, cal);
    plan.recharge_to_mj = (wait_s > 0.0).then_some(needed);
    plan.outcome.salves_used = salves;
    plan.outcome.time_to_safe_s += wait_s;
    Some(plan)
}

impl PlannedFlightPath {
    /// Returns true when the live forecast from `state` to `self.goal` stays within this planned
    /// flight's accepted Shell injury budget and survival envelope.
    pub fn within_budget(&self, state: &WorldState, live: &LiveRemainingForecast) -> bool {
        if !live.survives {
            return false;
        }
        if self.max_shell_injuries <= 0.0 {
            return live.within_grace_budget
                || (self.goal_in_shade && live.new_shell_injuries <= 0.01);
        }
        let accrued = (state.shell_points - self.initial_shell_points).max(0.0);
        accrued + live.new_shell_injuries <= self.max_shell_injuries + 2.0
    }

    /// Projects the remaining flight from the ship's live position, speed, temperature, and grace
    /// to `self.goal` using the exact same `SimState` integrator as `simulate_backup`.
    /// Never relies on a stale departure `peak_grace` or `remaining_s`.
    pub fn live_remaining(
        &self,
        state: &WorldState,
        cal: &SafetyCalibration,
    ) -> LiveRemainingForecast {
        let mut sim = SimState::from_world(state, cal, false);
        let recharge_mw = if self.cap_recharge_mw.is_finite() && self.cap_recharge_mw > 0.0 {
            self.cap_recharge_mw
        } else {
            RECHARGE_MW
        };
        let d = dist(state.pos, self.goal);
        let mut ship_params = state.ship_params.clone();
        if self.leap_speed_mps > 0.0 {
            ship_params.has_online_leap = true;
            ship_params.leap_speed_mps = self.leap_speed_mps;
        } else {
            ship_params.has_online_leap = false;
        }
        let sunlit_k = if crate::thermal::is_sunlight(state.external_k) {
            state.external_k
        } else {
            state.sunlit_external_k
        };
        let mut remaining_s = 0.0;
        let nominal_cruise = ship_params.cruise_speed_mps.max(25.0);
        let dir = normalize(sub(self.goal, state.pos)).unwrap_or([0.0; 3]);
        let vel_norm = norm(state.vel);
        let closing_mps = if vel_norm >= 0.5 {
            dot(state.vel, dir)
        } else {
            state.speed_mps
        };
        let fast_speed_mps = closing_mps;
        let stalled_with_cap = (state.heat_grace >= 0.55 || state.heat_triggered)
            && closing_mps < 5.0
            && state.cap_mj >= ESCAPE_LEAP_MIN_CAP_MJ;
        let can_plan_leap = !state.indoors
            && !stalled_with_cap
            && ship_params.has_online_leap
            && d >= BACKUP_LEAP_MIN_DISTANCE_M;
        let sublight_speed = if state.heat_grace >= 0.55 || state.heat_triggered {
            closing_mps.max(2.0)
        } else {
            nominal_cruise.max(closing_mps)
        };
        if d > 10.0 {
            // Already mid-Leap or coasting fast toward the goal: account for acceleration up to
            // `leap_speed_mps` while the Leap is still held (`d_total = v0 * tau + v_leap * t_hold`)
            // and exponential coast-down once released, down to the residual sublight tail.
            // (a Leap that has just begun is not `leaping` yet: it is judged as the planned Leap below)
            if fast_speed_mps > nominal_cruise * 1.5 && (state.leaping || !can_plan_leap) {
                let tail_m = d.min(crate::thermal::LEAP_INTO_RESIDUAL_TAIL_M);
                let fast_m = (d - tail_m).max(0.0);
                if fast_m > 0.0 {
                    let tau = ship_params.tau_s();
                    if state.leaping && ship_params.has_online_leap {
                        let v_leap = ship_params.leap_speed_mps.max(fast_speed_mps);
                        let hold_s = ((fast_m - fast_speed_mps * tau).max(0.0)) / v_leap;
                        let drain_mw = ship_params.leap_cap_drain_mw.max(0.1);
                        let cap_hold_s = (sim.cap_mj / drain_mw).max(0.0).min(hold_s);
                        if cap_hold_s > 0.0 {
                            let leap_off = state.effective_leap_offset_k(cal);
                            sim.step_segment(
                                cap_hold_s,
                                sunlit_k,
                                leap_off,
                                -drain_mw,
                                0.0,
                                ship_params.leap_fuel_rate_per_s,
                                cal,
                            );
                            remaining_s += cap_hold_s;
                        }
                        let v_rel = v_leap - (v_leap - fast_speed_mps) * (-cap_hold_s / tau).exp();
                        let coast_s = ship_params.stop_time_s(v_rel, nominal_cruise, false);
                        if coast_s > 0.0 {
                            let idle_off = state.effective_idle_offset_k(cal);
                            sim.step_segment(coast_s, sunlit_k, idle_off, 0.0, 0.0, 0.0, cal);
                            remaining_s += coast_s;
                        }
                        let unpowered_s = (hold_s - cap_hold_s).max(0.0);
                        if unpowered_s > 0.0 {
                            let rem_m = unpowered_s * v_leap;
                            remaining_s += step_remaining_after_cap_empty(
                                &mut sim,
                                rem_m,
                                state,
                                &ship_params,
                                sunlit_k,
                                nominal_cruise,
                                recharge_mw,
                                cal,
                            );
                        }
                    } else {
                        let coast_m = (fast_speed_mps * tau).min(fast_m);
                        let coast_s = if coast_m > 0.0 {
                            let v_end = (fast_speed_mps - coast_m / tau).max(nominal_cruise);
                            ship_params.stop_time_s(fast_speed_mps, v_end, false)
                        } else {
                            0.0
                        };
                        if coast_s > 0.0 {
                            let idle_off = state.effective_idle_offset_k(cal);
                            sim.step_segment(coast_s, sunlit_k, idle_off, 0.0, 0.0, 0.0, cal);
                            remaining_s += coast_s;
                        }
                        let left_m = (fast_m - coast_m).max(0.0);
                        if left_m > 0.0 {
                            let sub_s = left_m / nominal_cruise;
                            let sub_off = state.effective_sublight_offset_k(cal);
                            sim.step_segment(sub_s, sunlit_k, sub_off, 0.0, 0.0, 0.0, cal);
                            remaining_s += sub_s;
                        }
                    }
                }
                if tail_m > 0.0 {
                    let tail_s = tail_m / nominal_cruise;
                    let sub_off = state.effective_sublight_offset_k(cal);
                    sim.step_segment(tail_s, sunlit_k, sub_off, 0.0, 0.0, 0.0, cal);
                    remaining_s += tail_s;
                }
            } else if can_plan_leap {
                let legs = crate::thermal::point_flight_heat_legs(
                    &ship_params,
                    d,
                    0.0,
                    Some(sunlit_k),
                    true,
                    crate::thermal::LEAP_INTO_RESIDUAL_TAIL_M,
                    None,
                );
                let leap_hold_s: f64 = legs
                    .iter()
                    .filter(|l| matches!(l.offset, crate::thermal::HeatOffsetMode::Leap))
                    .map(|l| l.seconds)
                    .sum();
                let cap_needed_mj = (leap_hold_s * ship_params.leap_cap_drain_mw
                    + RECHARGE_MARGIN_MJ)
                    .max(ESCAPE_LEAP_MIN_CAP_MJ);
                let cap_max_mj = ship_params.cap_max_mj.max(state.cap_max_mj);
                if state.cap_mj >= ESCAPE_LEAP_MIN_CAP_MJ || cap_needed_mj <= cap_max_mj {
                    if state.cap_mj < cap_needed_mj && cap_needed_mj <= cap_max_mj {
                        let wait_s = (cap_needed_mj - state.cap_mj) / recharge_mw;
                        let idle_off = state.effective_idle_offset_k(cal);
                        sim.step_segment(wait_s, sunlit_k, idle_off, recharge_mw, 0.0, 0.0, cal);
                        remaining_s += wait_s;
                    }
                    remaining_s += step_planned_legs(
                        &mut sim,
                        &legs,
                        state,
                        &ship_params,
                        sunlit_k,
                        sublight_speed,
                        recharge_mw,
                        cal,
                    );
                } else if cap_max_mj >= ESCAPE_LEAP_MIN_CAP_MJ {
                    remaining_s += step_remaining_after_cap_empty(
                        &mut sim,
                        d,
                        state,
                        &ship_params,
                        sunlit_k,
                        sublight_speed,
                        recharge_mw,
                        cal,
                    );
                } else {
                    let sub_s = d / sublight_speed;
                    let heat_off = state.effective_sublight_offset_k(cal);
                    sim.step_segment(sub_s, sunlit_k, heat_off, 0.0, 0.0, 0.0, cal);
                    remaining_s += sub_s;
                }
            } else {
                let sub_s = d / sublight_speed;
                let heat_off = state.effective_sublight_offset_k(cal);
                sim.step_segment(sub_s, sunlit_k, heat_off, 0.0, 0.0, 0.0, cal);
                remaining_s += sub_s;
            }
        }
        // Include post-arrival exposure:
        // - For a shaded goal: cooling tail in shade until internal_k drops below overheat_at_k.
        // - For a sunlit non-shade goal in overheating sunlight: if any known shade exists, count
        //   the return leg from `self.goal` to the nearest known shade (including capacitor
        //   recharge if a Leap return needs it) plus the cooling tail in that shade. `remaining_s`
        //   stays the ETA to `self.goal`, while peak grace/temp/injuries reflect the round-trip.
        let mut reaches_shade = self.goal_in_shade;
        if !self.goal_in_shade
            && sim.alive
            && crate::thermal::is_sunlight(sunlit_k)
            && sim.overheat_at_k > 0.0
            && sunlit_k + state.effective_idle_offset_k(cal) >= sim.overheat_at_k
        {
            let mut nearest_d: Option<f64> = None;
            for &sh in &state.atlas_shades {
                let sd = dist(self.goal, sh);
                if nearest_d.is_none_or(|bd| sd < bd) {
                    nearest_d = Some(sd);
                }
            }
            for occ in &state.occluders {
                let sh = state.way_into_shade(occ.pos, Some(occ));
                let sd = dist(self.goal, sh);
                if nearest_d.is_none_or(|bd| sd < bd) {
                    nearest_d = Some(sd);
                }
            }
            if let Some(d_back) = nearest_d {
                reaches_shade = true;
                if d_back > 10.0 {
                    let can_leap_back = !state.indoors
                        && ship_params.has_online_leap
                        && d_back >= BACKUP_LEAP_MIN_DISTANCE_M;
                    let mut flew_leap_back = false;
                    if can_leap_back {
                        let back_legs = crate::thermal::point_flight_heat_legs(
                            &ship_params,
                            d_back,
                            0.0,
                            Some(sunlit_k),
                            true,
                            crate::thermal::LEAP_INTO_RESIDUAL_TAIL_M,
                            None,
                        );
                        let leap_hold_s: f64 = back_legs
                            .iter()
                            .filter(|l| matches!(l.offset, crate::thermal::HeatOffsetMode::Leap))
                            .map(|l| l.seconds)
                            .sum();
                        let cap_needed_mj = (leap_hold_s * ship_params.leap_cap_drain_mw
                            + RECHARGE_MARGIN_MJ)
                            .max(ESCAPE_LEAP_MIN_CAP_MJ);
                        let cap_max_mj = ship_params.cap_max_mj.max(state.cap_max_mj);
                        if cap_needed_mj <= cap_max_mj {
                            if sim.cap_mj < cap_needed_mj {
                                let wait_s = (cap_needed_mj - sim.cap_mj) / recharge_mw;
                                let idle_off = state.effective_idle_offset_k(cal);
                                sim.step_segment(wait_s, sunlit_k, idle_off, recharge_mw, 0.0, 0.0, cal);
                            }
                            step_planned_legs(
                                &mut sim,
                                &back_legs,
                                state,
                                &ship_params,
                                sunlit_k,
                                nominal_cruise,
                                recharge_mw,
                                cal,
                            );
                            flew_leap_back = true;
                        } else if cap_max_mj >= ESCAPE_LEAP_MIN_CAP_MJ {
                            step_remaining_after_cap_empty(
                                &mut sim,
                                d_back,
                                state,
                                &ship_params,
                                sunlit_k,
                                nominal_cruise,
                                recharge_mw,
                                cal,
                            );
                            flew_leap_back = true;
                        }
                    }
                    if !flew_leap_back {
                        let back_s = d_back / nominal_cruise;
                        let heat_off = state.effective_sublight_offset_k(cal);
                        sim.step_segment(back_s, sunlit_k, heat_off, 0.0, 0.0, 0.0, cal);
                    }
                }
            }
        }
        if reaches_shade
            && sim.alive
            && sim.internal_k >= sim.overheat_at_k
            && sim.overheat_at_k > 0.0
        {
            let idle_off = state.effective_idle_offset_k(cal);
            let cool_eq = SHADOW_TEMP_K + idle_off;
            let cool_s = crate::thermal::seconds_to_temp(
                sim.internal_k,
                cool_eq,
                sim.overheat_at_k - 1.0,
                sim.tau_cool_s,
            )
            .clamp(0.0, 120.0);
            if cool_s > 0.0 {
                sim.step_segment(cool_s, SHADOW_TEMP_K, idle_off, 0.0, 0.0, 0.0, cal);
            }
        }
        let new_shell_injuries = (sim.shell_points - sim.initial_shell_points).max(0.0);
        let survives = sim.alive
            && sim.shell_points < sim.shell_points_cap - 1.0
            && sim.peak_internal_k < cal.critical_temp_ceiling_k;
        let within_grace_budget = survives
            && !state.heat_triggered
            && !sim.heat_triggered
            && new_shell_injuries <= 0.01
            && sim.peak_heat_grace <= crate::thermal::SAFE_PEAK_GRACE + 1e-4;
        LiveRemainingForecast {
            remaining_s,
            peak_internal_k: sim.peak_internal_k,
            peak_grace: sim.peak_heat_grace,
            new_shell_injuries,
            survives,
            within_grace_budget,
        }
    }
}

/// Steps planned thermal legs through `sim`, cutting any Leap leg short when `sim.cap_mj` runs
/// dry at `ship_params.leap_cap_drain_mw` and crawling the un-Leapt distance at `sublight_speed`.
#[allow(clippy::too_many_arguments)]
fn step_planned_legs(
    sim: &mut SimState,
    legs: &[crate::thermal::TripHeatLeg],
    state: &WorldState,
    ship_params: &crate::leap::LeapShipParams,
    sunlit_k: f64,
    sublight_speed: f64,
    recharge_mw: f64,
    cal: &SafetyCalibration,
) -> f64 {
    let mut elapsed_s = 0.0;
    let drain_mw = ship_params.leap_cap_drain_mw.max(0.1);
    let sub_off = state.effective_sublight_offset_k(cal);
    for leg in legs {
        if matches!(leg.offset, crate::thermal::HeatOffsetMode::Leap) {
            let leap_off = state.effective_leap_offset_k(cal);
            let avail_s = (sim.cap_mj / drain_mw).max(0.0);
            let powered_s = leg.seconds.min(avail_s);
            if powered_s > 0.0 {
                sim.step_segment(
                    powered_s,
                    sunlit_k,
                    leap_off,
                    -drain_mw,
                    0.0,
                    ship_params.leap_fuel_rate_per_s,
                    cal,
                );
                elapsed_s += powered_s;
            }
            let unpowered_s = (leg.seconds - powered_s).max(0.0);
            if unpowered_s > 0.0 {
                let rem_m = unpowered_s * ship_params.leap_speed_mps.max(sublight_speed);
                elapsed_s += step_remaining_after_cap_empty(
                    sim,
                    rem_m,
                    state,
                    ship_params,
                    sunlit_k,
                    sublight_speed,
                    recharge_mw,
                    cal,
                );
            }
        } else {
            let heat_off = match leg.offset {
                crate::thermal::HeatOffsetMode::Sublight => sub_off,
                crate::thermal::HeatOffsetMode::Idle => state.effective_idle_offset_k(cal),
                crate::thermal::HeatOffsetMode::Cast => {
                    state.cast_offset_k.max(cal.leap_heat_offset_k)
                }
                crate::thermal::HeatOffsetMode::Custom(v) => v,
                crate::thermal::HeatOffsetMode::Leap => unreachable!(),
            };
            sim.step_segment(leg.seconds, sunlit_k, heat_off, 0.0, 0.0, 0.0, cal);
            elapsed_s += leg.seconds;
        }
    }
    elapsed_s
}

/// Models what multi-hop travel actually does after a Leap drains `sim.cap_mj` dry:
/// recharges at `recharge_mw` up to the hop target (65% of cap in sunlight, 90% in shade,
/// capped to what `rem_m` needs) and Leaps again until the remaining distance is shorter than
/// `BACKUP_LEAP_MIN_DISTANCE_M`, falling back to sublight crawl if the ship cannot Leap.
#[allow(clippy::too_many_arguments)]
fn step_remaining_after_cap_empty(
    sim: &mut SimState,
    mut rem_m: f64,
    state: &WorldState,
    ship_params: &crate::leap::LeapShipParams,
    sunlit_k: f64,
    sublight_speed: f64,
    recharge_mw: f64,
    cal: &SafetyCalibration,
) -> f64 {
    let mut elapsed_s = 0.0;
    let drain_mw = ship_params.leap_cap_drain_mw.max(0.1);
    let v_leap = ship_params.leap_speed_mps.max(sublight_speed);
    let cap_max_mj = ship_params.cap_max_mj.max(state.cap_max_mj);
    let cap_ceiling = (cap_max_mj * 0.90).max(1.0);
    let sunlit = crate::thermal::is_sunlight(sunlit_k);
    let idle_off = state.effective_idle_offset_k(cal);
    let leap_off = state.effective_leap_offset_k(cal);
    let sub_off = state.effective_sublight_offset_k(cal);
    let mut hops = 0usize;

    while rem_m > 10.0 && sim.alive {
        if hops < 20
            && ship_params.has_online_leap
            && rem_m >= BACKUP_LEAP_MIN_DISTANCE_M
            && cap_ceiling >= ESCAPE_LEAP_MIN_CAP_MJ
        {
            let leg_need = (rem_m / v_leap) * drain_mw + RECHARGE_MARGIN_MJ;
            let target_cap = if leg_need <= cap_ceiling {
                leg_need.clamp(ESCAPE_LEAP_MIN_CAP_MJ.min(cap_ceiling), cap_ceiling)
            } else if sunlit {
                (cap_max_mj * 0.65)
                    .min(cap_ceiling)
                    .max(ESCAPE_LEAP_MIN_CAP_MJ.min(cap_ceiling))
            } else {
                cap_ceiling
            };
            let wait_s = ((target_cap - sim.cap_mj).max(0.0)) / recharge_mw;
            if wait_s > 0.0 {
                sim.step_segment(wait_s, sunlit_k, idle_off, recharge_mw, 0.0, 0.0, cal);
                elapsed_s += wait_s;
            }
            let avail_s = (sim.cap_mj / drain_mw).max(0.0);
            let hop_s = (rem_m / v_leap).min(avail_s);
            if hop_s <= 1e-3 {
                let crawl_s = rem_m / sublight_speed.max(2.0);
                sim.step_segment(crawl_s, sunlit_k, sub_off, 0.0, 0.0, 0.0, cal);
                elapsed_s += crawl_s;
                break;
            }
            sim.step_segment(
                hop_s,
                sunlit_k,
                leap_off,
                -drain_mw,
                0.0,
                ship_params.leap_fuel_rate_per_s,
                cal,
            );
            elapsed_s += hop_s;
            rem_m = (rem_m - hop_s * v_leap).max(0.0);
            hops += 1;
        } else {
            let crawl_s = rem_m / sublight_speed.max(2.0);
            sim.step_segment(crawl_s, sunlit_k, sub_off, 0.0, 0.0, 0.0, cal);
            elapsed_s += crawl_s;
            break;
        }
    }
    elapsed_s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_remaining_accounts_for_multi_leap_cap_depletion_and_recharge() {
        let cal = SafetyCalibration::default();
        let goal = [120_000.0, 0.0, 0.0];
        let plan = PlannedFlightPath {
            goal,
            goal_in_shade: true,
            remaining_s: 30.0,
            peak_internal_k: 400.0,
            peak_grace: 0.0,
            expected_shell_injuries: 0.0,
            survives: true,
            leap_speed_mps: 6_500.0,
            max_shell_injuries: 0.0,
            initial_shell_points: 0.0,
            cap_recharge_mw: 0.0,
        };

        // 1) Planned Leap where 9 online Leaps (18 MW) require > cap_max_mj (250 MJ):
        //    live_remaining must NOT fly all Leap legs as if cap held; it must recharge and
        //    multi-hop at RECHARGE_MW, exposing the extra sun time.
        let mut ws_single = WorldState {
            pos: [0.0, 0.0, 0.0],
            external_k: 666.0,
            sunlit_external_k: 666.0,
            internal_k: 300.0,
            overheat_at_k: 500.0,
            cap_mj: 120.0,
            cap_max_mj: 250.0,
            ..WorldState::default()
        };
        ws_single.ship_params.has_online_leap = true;
        ws_single.ship_params.leap_speed_mps = 6_500.0;
        ws_single.ship_params.cruise_speed_mps = 75.0;
        ws_single.ship_params.cap_max_mj = 250.0;
        ws_single.ship_params.leap_cap_drain_mw = crate::leap::leaps_drain_mw(1);

        let mut ws_nine = ws_single.clone();
        ws_nine.ship_params.leap_cap_drain_mw = crate::leap::leaps_drain_mw(9);

        let one = plan.live_remaining(&ws_single, &cal);
        let nine = plan.live_remaining(&ws_nine, &cal);
        assert!(
            nine.remaining_s > one.remaining_s + 80.0,
            "9 online Leaps exceeding cap_max must count recharge hops: one={:.1}s nine={:.1}s",
            one.remaining_s,
            nine.remaining_s
        );
        assert!(
            !nine.within_grace_budget,
            "9 online Leaps recharging in 666 K sun must not claim safe grace budget: {nine:?}"
        );

        // 2) 250 km with 9 Leaps and 120/257 MJ models recharge+Leap hops at RECHARGE_MW (0.36 MW)
        //    rather than a ~2,750 s pure sublight crawl after the initial 120 MJ empties.
        let far_plan = PlannedFlightPath {
            goal: [250_000.0, 0.0, 0.0],
            ..plan.clone()
        };
        let mut ws_far_cool = ws_nine.clone();
        ws_far_cool.external_k = 100.0;
        ws_far_cool.sunlit_external_k = 100.0;
        ws_far_cool.cap_max_mj = 257.0;
        ws_far_cool.ship_params.cap_max_mj = 257.0;
        let far_cool = far_plan.live_remaining(&ws_far_cool, &cal);
        assert!(
            far_cool.survives && far_cool.remaining_s > 1_000.0 && far_cool.remaining_s < 2_000.0,
            "250 km multi-hop recharge forecast should be ~1,600 s at 0.36 MW, not a 2,750 s crawl: {far_cool:?}"
        );

        // 3) Already mid-Leap with 9 online Leaps and only 40 MJ left: capacitor runs empty
        //    after ~2.2 s (~14 km) and the remaining distance needs recharge hops.
        let mut ws_mid_one = ws_single.clone();
        ws_mid_one.leaping = true;
        ws_mid_one.speed_mps = 4_000.0;
        ws_mid_one.vel = [4_000.0, 0.0, 0.0];
        ws_mid_one.cap_mj = 40.0;

        let mut ws_mid_nine = ws_mid_one.clone();
        ws_mid_nine.ship_params.leap_cap_drain_mw = crate::leap::leaps_drain_mw(9);

        let mid_one = plan.live_remaining(&ws_mid_one, &cal);
        let mid_nine = plan.live_remaining(&ws_mid_nine, &cal);
        assert!(
            mid_nine.remaining_s > mid_one.remaining_s + 80.0,
            "mid-Leap cap depletion with 9 Leaps must account for recharge hops: one={:.1}s nine={:.1}s",
            mid_one.remaining_s,
            mid_nine.remaining_s
        );
    }
}

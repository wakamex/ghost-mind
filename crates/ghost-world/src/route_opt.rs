//! Continuous partial-dwell shade-chain flight planner over coupled `(T, g, C, salves, shell)` states.
//!
//! Single unified flight planner for `ghost-world` and `gmind`:
//! - Plans both Leap and sublight legs at any distance, with optional per-point external
//!   temperature sampling (e.g. `ShadowScene::external_temp_k` for large structure shadows).
//! - Uses A*-ordered Pareto label setting with exact `O(1)` componentwise + wait-dominance
//!   pruning across coupled exponential temperature `T`, piecewise-linear latched heat grace `g`
//!   (with high-temperature star-heat grace acceleration via `grace_fill_rate_per_s`), and
//!   constant-rate capacitor recharge `C`, followed by continuous coordinate/pairwise dwell
//!   refinement on the winning stop sequence.
//! - Uses `point_flight_heat_legs` (`align` + `leap hold` at `leap_offset_k` + `leap coast` at
//!   `idle_offset_k` + residual sublight engine tail `<= 400 m`) so planned thermal exposure
//!   matches live execution.
//! - Deliberately spends the Shell heat grace budget (up to `SAFE_PEAK_GRACE = 0.80`, ~72 s above
//!   500 K with 0 Shell injuries, refilled only in shade) and reports expected Shell injuries and
//!   survival before departing.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use serde::{Deserialize, Serialize};

use crate::atlas::SystemAtlas;
use crate::cast::ESCAPE_LEAP_MIN_CAP_MJ;
use crate::leap::{
    DEFAULT_CAP_RECHARGE_MW, LeapLegKinematics, LeapShipParams, MIN_LEAP_DISTANCE_M,
    THERMAL_SALVE_DURATION_S, escape_leap_cap_reserve_mj, simulate_leap_leg,
};
use crate::safety_filter::{
    BACKUP_LEAP_MIN_DISTANCE_M, DEFAULT_COVER_RADIUS_M, SafetyCalibration,
};
use crate::shadow::{SHIP_REACH_M, ShadowScene, WayClearance};
use crate::shapes::{Vec3, add, norm, scale, sub};
use crate::thermal::{
    HEAT_GRACE_DRAIN_S, HEAT_GRACE_FILL_S, HeatOffsetMode, LEAP_INTO_RESIDUAL_TAIL_M,
    SAFE_PEAK_GRACE, SHADOW_TEMP_K, SHIP_CRITICAL_TEMP_K, ThermalModel, TripHeatLeg,
    grace_fill_rate_per_s, point_flight_heat_legs, predict_temp_after, seconds_to_temp,
};

/// Temperature (K) above which `grace_fill_rate_per_s` accelerates above the constant
/// `1 / HEAT_GRACE_FILL_S` plateau, switching edge/dwell integration from closed-form to 1 s steps.
const HIGH_TEMP_GRACE_STEP_K: f64 = 660.0;
/// Longer flights on engines count as sunlit all along: solid things are known this far around the ship.
const SHADE_WITHIN_M: f64 = 20_000.0;
/// Conservative sunlit length (m) when a blocked straight leg has no clear passage within reach.
const SHUT_WAY_SUNLIT_M: f64 = 100_000.0;
/// How closely a flight is searched for shade.
const SHADE_STEP_M: f64 = 50.0;

#[inline]
fn vec_dist(a: Vec3, b: Vec3) -> f64 {
    norm(sub(a, b))
}

/// Coupled continuous thermal + grace + capacitor + shell-injury state at a route node.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RouteState {
    pub time_s: f64,
    pub temp_k: f64,
    pub grace: f64,
    pub cap_mj: f64,
    pub heat_triggered: bool,
    pub shell_injuries: f64,
}

impl RouteState {
    pub fn new(time_s: f64, temp_k: f64, grace: f64, cap_mj: f64) -> Self {
        Self {
            time_s,
            temp_k,
            grace,
            cap_mj,
            heat_triggered: false,
            shell_injuries: 0.0,
        }
    }
}

/// Immutable physics parameters shared across all transitions in one planning query.
#[derive(Debug, Clone, Copy)]
pub struct RoutePhysics {
    pub sunlit_external_k: f64,
    pub flight_offset_k: f64,
    pub leap_offset_k: f64,
    pub idle_offset_k: f64,
    pub sunlit_eq_k: f64,
    pub shade_eq_k: f64,
    pub tau_heat_s: f64,
    pub tau_cool_s: f64,
    pub overheat_at_k: f64,
    pub critical_temp_ceiling_k: f64,
    pub grace_cap: f64,
    pub max_shell_injuries: f64,
    pub initial_shell_points: f64,
    pub shell_points_cap: f64,
    pub cap_max_mj: f64,
    pub cap_recharge_mw: f64,
}

impl RoutePhysics {
    pub fn from_models(
        thermal: &ThermalModel,
        ship: &LeapShipParams,
        overheat_at_k: f64,
        grace_cap: f64,
        cap_recharge_mw: f64,
    ) -> Self {
        Self {
            sunlit_external_k: thermal.sunlit_external_k,
            flight_offset_k: thermal.flight_offset_k,
            leap_offset_k: thermal.leap_offset_k,
            idle_offset_k: thermal.idle_offset_k,
            sunlit_eq_k: thermal.sunlit_external_k + thermal.flight_offset_k,
            shade_eq_k: SHADOW_TEMP_K + thermal.idle_offset_k,
            tau_heat_s: thermal.tau_heat_s.max(1.0),
            tau_cool_s: thermal.tau_cool_s.max(1.0),
            overheat_at_k: overheat_at_k.max(100.0),
            critical_temp_ceiling_k: SHIP_CRITICAL_TEMP_K - 100.0,
            grace_cap: grace_cap.clamp(0.0, SAFE_PEAK_GRACE),
            max_shell_injuries: 0.0,
            initial_shell_points: 0.0,
            shell_points_cap: 100.0,
            cap_max_mj: ship.cap_max_mj.max(1.0),
            cap_recharge_mw: if cap_recharge_mw > 0.0 {
                cap_recharge_mw.max(0.25)
            } else {
                DEFAULT_CAP_RECHARGE_MW
            },
        }
    }

    pub fn with_shell_budget(
        mut self,
        initial_shell_points: f64,
        shell_points_cap: f64,
        max_shell_injuries: f64,
    ) -> Self {
        self.initial_shell_points = initial_shell_points.max(0.0);
        self.shell_points_cap = shell_points_cap.max(1.0);
        self.max_shell_injuries = max_shell_injuries.max(0.0);
        self
    }

    #[inline]
    fn offset_for_mode(&self, mode: HeatOffsetMode) -> f64 {
        match mode {
            HeatOffsetMode::Idle => self.idle_offset_k,
            HeatOffsetMode::Sublight => self.flight_offset_k,
            HeatOffsetMode::Leap | HeatOffsetMode::Cast => self.leap_offset_k,
            HeatOffsetMode::Custom(v) => v.max(0.0),
        }
    }

    #[inline]
    fn grace_allowed(&self, peak_grace: f64, st_grace: f64) -> bool {
        if self.max_shell_injuries > 0.0 {
            return true;
        }
        let allowed = if st_grace > self.grace_cap {
            (1.0_f64 - 1e-4).max(st_grace)
        } else {
            self.grace_cap
        };
        peak_grace <= allowed + 1e-6
    }

    #[inline]
    fn injuries_allowed(&self, shell_injuries: f64) -> bool {
        let cap_margin = 1.0_f64.min(self.shell_points_cap * 0.1);
        shell_injuries <= self.max_shell_injuries + 1e-6
            && self.initial_shell_points + shell_injuries < self.shell_points_cap - cap_margin
    }

    /// Integrates `(temp_k, grace, heat_triggered, shell_injuries, peak_temp_k, peak_grace)` over
    /// one constant-equilibrium thermal segment of `duration_s`, consuming `salve_rem_s` first
    /// whenever `temp_k >= overheat_at_k`. Uses O(1) closed-form integration whenever temperature
    /// stays in the constant-grace plateau (`<= 660 K`) and untriggered, and exact 1 s stepping
    /// above `660 K` or when injuries can accrue, until nothing but the injuries changes any more.
    #[allow(clippy::too_many_arguments)]
    fn advance_segment(
        &self,
        mut temp_k: f64,
        mut grace: f64,
        mut triggered: bool,
        mut injuries: f64,
        mut peak_temp_k: f64,
        mut peak_grace: f64,
        eq_k: f64,
        duration_s: f64,
        salve_rem_s: &mut f64,
        cal: &SafetyCalibration,
    ) -> Option<(f64, f64, bool, f64, f64, f64)> {
        let dt_total = duration_s.max(0.0);
        if dt_total <= 0.0 {
            return Some((temp_k, grace, triggered, injuries, peak_temp_k, peak_grace));
        }
        let tau = if eq_k >= temp_k {
            self.tau_heat_s
        } else {
            self.tau_cool_s
        };
        let end_temp = predict_temp_after(temp_k, eq_k, dt_total, tau);
        let seg_peak_temp = temp_k.max(end_temp);
        if seg_peak_temp >= self.critical_temp_ceiling_k {
            return None;
        }

        // Fast exact closed-form path when temperature stays <= 660 K and untriggered.
        if !triggered && seg_peak_temp <= HIGH_TEMP_GRACE_STEP_K {
            let (cool_s, hot_s) = if temp_k >= self.overheat_at_k && end_temp >= self.overheat_at_k
            {
                (0.0, dt_total)
            } else if temp_k < self.overheat_at_k && end_temp <= self.overheat_at_k {
                (dt_total, 0.0)
            } else if temp_k < self.overheat_at_k {
                let tc = seconds_to_temp(temp_k, eq_k, self.overheat_at_k, tau);
                let tc = if tc.is_finite() { tc.clamp(0.0, dt_total) } else { dt_total };
                (tc, (dt_total - tc).max(0.0))
            } else {
                // Cooling down across overheat_at_k.
                let th = seconds_to_temp(temp_k, eq_k, self.overheat_at_k, tau);
                let th = if th.is_finite() { th.clamp(0.0, dt_total) } else { 0.0 };
                let used_imm = (*salve_rem_s).min(th);
                *salve_rem_s = (*salve_rem_s - used_imm).max(0.0);
                let unshielded_hot = (th - used_imm).max(0.0);
                let g_peak = grace + unshielded_hot / HEAT_GRACE_FILL_S;
                if g_peak < 1.0 {
                    peak_grace = peak_grace.max(g_peak);
                    let cool_after = (dt_total - th).max(0.0);
                    let g_end = (g_peak - cool_after / HEAT_GRACE_DRAIN_S).max(0.0);
                    return Some((
                        end_temp,
                        g_end,
                        false,
                        injuries,
                        peak_temp_k.max(seg_peak_temp),
                        peak_grace,
                    ));
                }
                // Would cross grace >= 1.0 -> fall through to exact 1 s integrator below.
                (f64::NAN, f64::NAN)
            };
            if cool_s.is_finite() {
                let g_mid = (grace - cool_s / HEAT_GRACE_DRAIN_S).max(0.0);
                let used_imm = (*salve_rem_s).min(hot_s);
                *salve_rem_s = (*salve_rem_s - used_imm).max(0.0);
                let unshielded_hot = (hot_s - used_imm).max(0.0);
                let g_after = g_mid + unshielded_hot / HEAT_GRACE_FILL_S;
                if g_after < 1.0 {
                    peak_grace = peak_grace.max(g_after);
                    return Some((
                        end_temp,
                        g_after,
                        false,
                        injuries,
                        peak_temp_k.max(seg_peak_temp),
                        peak_grace,
                    ));
                }
            }
        }

        // Exact 1 s numerical stepping for > 660 K star-heat acceleration or active injuries.
        let steps = dt_total.ceil().max(1.0) as usize;
        let dt = dt_total / (steps as f64);
        let decay_heat = (-dt / self.tau_heat_s).exp();
        let decay_cool = (-dt / self.tau_cool_s).exp();
        let inv_drain = dt / HEAT_GRACE_DRAIN_S;
        for step in 0..steps {
            let before = (temp_k, grace, triggered, *salve_rem_s);
            let injuries_before = injuries;
            let decay = if eq_k >= temp_k { decay_heat } else { decay_cool };
            temp_k = eq_k + (temp_k - eq_k) * decay;
            peak_temp_k = peak_temp_k.max(temp_k);
            if temp_k >= self.critical_temp_ceiling_k {
                return None;
            }
            if temp_k >= self.overheat_at_k {
                if *salve_rem_s > 0.0 {
                    *salve_rem_s = (*salve_rem_s - dt).max(0.0);
                } else {
                    let rate = grace_fill_rate_per_s(temp_k, self.overheat_at_k, HEAT_GRACE_FILL_S);
                    grace = (grace + rate * dt).min(1.0);
                    if grace >= 1.0 {
                        triggered = true;
                    }
                    if triggered {
                        injuries += cal.injury_rate_pts_per_s(temp_k, self.overheat_at_k) * dt;
                    }
                }
            } else {
                grace = (grace - inv_drain).max(0.0);
                if grace <= 0.0 {
                    triggered = false;
                }
                if triggered {
                    if *salve_rem_s > 0.0 {
                        *salve_rem_s = (*salve_rem_s - dt).max(0.0);
                    } else {
                        injuries += cal.injury_rate_pts_per_s(temp_k, self.overheat_at_k) * dt;
                    }
                }
            }
            peak_grace = peak_grace.max(grace);
            // In the steady state every step left adds the same injuries as this one, however many there are.
            if before == (temp_k, grace, triggered, *salve_rem_s) {
                injuries += (injuries - injuries_before) * (steps - 1 - step) as f64;
                break;
            }
        }
        Some((temp_k, grace, triggered, injuries, peak_temp_k, peak_grace))
    }

    /// Exact shade dwell transition for `dwell_s >= 0`.
    /// Returns `None` if cooling down from `> overheat_at_k` violates the grace or injury budget.
    pub fn dwell_in_shade(&self, st: RouteState, dwell_s: f64) -> Option<RouteState> {
        let w = dwell_s.max(0.0);
        let cap_mj = (st.cap_mj + self.cap_recharge_mw * w).min(self.cap_max_mj);
        let mut salve_rem = 0.0;
        let cal = SafetyCalibration::default();
        let (temp_k, grace, heat_triggered, shell_injuries, _peak_k, peak_grace) = self
            .advance_segment(
                st.temp_k,
                st.grace,
                st.heat_triggered,
                st.shell_injuries,
                st.temp_k,
                st.grace,
                self.shade_eq_k,
                w,
                &mut salve_rem,
                &cal,
            )?;
        if !self.grace_allowed(peak_grace, st.grace) || !self.injuries_allowed(shell_injuries) {
            return None;
        }
        Some(RouteState {
            time_s: st.time_s + w,
            temp_k,
            grace,
            cap_mj,
            heat_triggered,
            shell_injuries,
        })
    }

    /// Exact sunlit flight edge transition across a single constant-sunlight flight duration.
    ///
    /// Returns `(arrival_state, peak_grace_including_goal_cool_tail)` or `None` if capacitor,
    /// temperature ceiling, grace cap, or Shell injury budget is violated.
    #[allow(clippy::too_many_arguments)]
    pub fn fly_sunlit_edge(
        &self,
        st: RouteState,
        flight_s: f64,
        cap_used_mj: f64,
        req_cap_after_mj: f64,
        salves_on_edge: u32,
        arrives_in_shade: bool,
        check_terminal_cool_tail: bool,
    ) -> Option<(RouteState, f64)> {
        let seg = [TripHeatLeg {
            external_k: Some(self.sunlit_external_k),
            seconds: flight_s.max(0.0),
            offset: HeatOffsetMode::Sublight,
            starts_cast: false,
            is_landing: false,
            label: None,
        }];
        let (arr, _peak_k, peak_g) = self.fly_heat_legs(
            st,
            &seg,
            cap_used_mj,
            req_cap_after_mj,
            salves_on_edge,
            arrives_in_shade,
            check_terminal_cool_tail,
        )?;
        Some((arr, peak_g))
    }

    /// Multi-segment flight edge transition over ordered `TripHeatLeg`s (for example
    /// `point_flight_heat_legs` splitting align, Leap hold at `leap_offset_k`, coast at
    /// `idle_offset_k`, and engine tail at `flight_offset_k`, or sampled ShadowScene sub-legs).
    ///
    /// Returns `(arrival_state, peak_internal_k, peak_grace)` or `None` if infeasible.
    #[allow(clippy::too_many_arguments)]
    pub fn fly_heat_legs(
        &self,
        st: RouteState,
        legs: &[TripHeatLeg],
        cap_used_mj: f64,
        req_cap_after_mj: f64,
        salves_on_edge: u32,
        arrives_in_shade: bool,
        check_terminal_cool_tail: bool,
    ) -> Option<(RouteState, f64, f64)> {
        let cap_after = st.cap_mj - cap_used_mj;
        if cap_after + 1e-6 < req_cap_after_mj {
            return None;
        }
        let cal = SafetyCalibration::default();
        let mut temp_k = st.temp_k;
        let mut grace = st.grace;
        let mut triggered = st.heat_triggered;
        let mut injuries = st.shell_injuries;
        let mut peak_temp_k = st.temp_k;
        let mut peak_grace = st.grace;
        let mut total_dt = 0.0;
        let mut salve_rem_s = (salves_on_edge as f64) * THERMAL_SALVE_DURATION_S;

        for leg in legs {
            let dt = leg.seconds.max(0.0);
            if dt <= 0.0 {
                continue;
            }
            let ext_k = leg.external_k.unwrap_or(self.sunlit_external_k);
            let eq_k = ext_k + self.offset_for_mode(leg.offset);
            let res = self.advance_segment(
                temp_k,
                grace,
                triggered,
                injuries,
                peak_temp_k,
                peak_grace,
                eq_k,
                dt,
                &mut salve_rem_s,
                &cal,
            )?;
            (temp_k, grace, triggered, injuries, peak_temp_k, peak_grace) = res;
            total_dt += dt;
            if !self.grace_allowed(peak_grace, st.grace) || !self.injuries_allowed(injuries) {
                return None;
            }
        }

        if check_terminal_cool_tail && arrives_in_shade && (temp_k > self.overheat_at_k || triggered)
        {
            let t_tail = if temp_k > self.overheat_at_k {
                let t = seconds_to_temp(temp_k, self.shade_eq_k, self.overheat_at_k, self.tau_cool_s);
                if t.is_finite() { t.max(0.0) } else { 0.0 }
            } else {
                0.0
            };
            let drain_tail = if triggered {
                t_tail + HEAT_GRACE_DRAIN_S * grace.clamp(0.0, 1.0)
            } else {
                t_tail
            };
            if drain_tail > 0.0 {
                let (_, _, _, tail_inj, _, tail_peak_g) = self.advance_segment(
                    temp_k,
                    grace,
                    triggered,
                    injuries,
                    peak_temp_k,
                    peak_grace,
                    self.shade_eq_k,
                    drain_tail,
                    &mut salve_rem_s,
                    &cal,
                )?;
                if !self.grace_allowed(tail_peak_g, st.grace) || !self.injuries_allowed(tail_inj) {
                    return None;
                }
                peak_grace = peak_grace.max(tail_peak_g);
                injuries = tail_inj;
            }
        }

        Some((
            RouteState {
                time_s: st.time_s + total_dt,
                temp_k,
                grace,
                cap_mj: cap_after.max(0.0),
                heat_triggered: triggered,
                shell_injuries: injuries,
            },
            peak_temp_k,
            peak_grace,
        ))
    }

    /// Exact `O(1)` componentwise + wait-dominance check at a shade node.
    ///
    /// Returns `true` iff `l1` dominates `l2` (either directly or after dwelling some valid
    /// `w in [0, l2.time_s - l1.time_s]` in shade).
    pub fn wait_dominates(&self, l1: RouteState, l2: RouteState, allow_wait: bool) -> bool {
        if l1.time_s > l2.time_s + 1e-6 {
            return false;
        }
        if l1.shell_injuries > l2.shell_injuries + 1e-5 {
            return false;
        }
        if l1.heat_triggered && !l2.heat_triggered {
            return false;
        }
        // Fast path: direct componentwise dominance.
        if l1.temp_k <= l2.temp_k + 1e-5
            && l1.grace <= l2.grace + 1e-5
            && l1.cap_mj >= l2.cap_mj - 1e-5
        {
            return true;
        }
        if !allow_wait {
            return false;
        }
        let dt_slack = (l2.time_s - l1.time_s).max(0.0);
        if dt_slack <= 1e-6 {
            return false;
        }
        if l2.cap_mj > self.cap_max_mj + 1e-5 {
            return false;
        }
        let w_c = if l1.cap_mj >= l2.cap_mj - 1e-5 {
            0.0
        } else {
            (l2.cap_mj - l1.cap_mj) / self.cap_recharge_mw
        };
        let w_t = if l1.temp_k <= l2.temp_k + 1e-5 {
            0.0
        } else if l2.temp_k <= self.shade_eq_k + 1e-5 {
            return false;
        } else {
            let t = seconds_to_temp(l1.temp_k, self.shade_eq_k, l2.temp_k, self.tau_cool_s);
            if t.is_finite() { t.max(0.0) } else { return false }
        };
        let w0 = w_c.max(w_t);
        if w0 > dt_slack + 1e-6 {
            return false;
        }
        for w in [w0, dt_slack] {
            if let Some(s) = self.dwell_in_shade(l1, w)
                && s.temp_k <= l2.temp_k + 1e-4
                && s.cap_mj >= l2.cap_mj - 1e-4
                && s.grace <= l2.grace + 1e-5
                && s.shell_injuries <= l2.shell_injuries + 1e-5
                && (!s.heat_triggered || l2.heat_triggered)
            {
                return true;
            }
        }
        false
    }

    /// Exact minimum continuous dwell `w >= 0` at a shade node so that taking the specified
    /// outgoing `TripHeatLeg` sequence is feasible.
    #[allow(clippy::too_many_arguments)]
    pub fn min_feasible_dwell_for_legs(
        &self,
        st: RouteState,
        legs: &[TripHeatLeg],
        cap_used_mj: f64,
        req_cap_after_mj: f64,
        salves_on_edge: u32,
        arrives_in_shade: bool,
        check_terminal_cool_tail: bool,
    ) -> Option<f64> {
        let req_cap_before = cap_used_mj + req_cap_after_mj;
        if req_cap_before > self.cap_max_mj + 1e-5 {
            return None;
        }
        let w_cap = if st.cap_mj >= req_cap_before - 1e-6 {
            0.0
        } else {
            (req_cap_before - st.cap_mj) / self.cap_recharge_mw
        };

        if let Some(d_st) = self.dwell_in_shade(st, w_cap)
            && self
                .fly_heat_legs(
                    d_st,
                    legs,
                    cap_used_mj,
                    req_cap_after_mj,
                    salves_on_edge,
                    arrives_in_shade,
                    check_terminal_cool_tail,
                )
                .is_some()
        {
            return Some(w_cap);
        }

        let t_cool_near = if st.temp_k > self.shade_eq_k + 5.0 {
            let t = seconds_to_temp(st.temp_k, self.shade_eq_k, self.shade_eq_k + 2.0, self.tau_cool_s);
            if t.is_finite() { t.max(0.0) } else { 300.0 }
        } else {
            0.0
        };
        let hi_bound = w_cap.max(t_cool_near + HEAT_GRACE_DRAIN_S + 20.0).min(900.0);
        let d_hi = self.dwell_in_shade(st, hi_bound)?;
        self.fly_heat_legs(
            d_hi,
            legs,
            cap_used_mj,
            req_cap_after_mj,
            salves_on_edge,
            arrives_in_shade,
            check_terminal_cool_tail,
        )?;

        let mut lo = w_cap;
        let mut hi = hi_bound;
        for _ in 0..16 {
            let mid = 0.5 * (lo + hi);
            let ok = self.dwell_in_shade(st, mid).is_some_and(|d_mid| {
                self.fly_heat_legs(
                    d_mid,
                    legs,
                    cap_used_mj,
                    req_cap_after_mj,
                    salves_on_edge,
                    arrives_in_shade,
                    check_terminal_cool_tail,
                )
                .is_some()
            });
            if ok {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        Some(hi)
    }
}

/// Request for the unified flight planner [`plan_flight`].
pub struct FlightPlanRequest<'a> {
    pub start: Vec3,
    pub goal: Vec3,
    pub goal_label: &'a str,
    pub goal_in_shade: bool,
    pub start_in_shade: bool,
    /// Candidate intermediate shade points (live visible occluders + Atlas remembered shades).
    pub candidate_shades: &'a [Vec3],
    /// The shadows of the solid things around. Without them every leg counts as sunlit.
    pub shadows: Option<&'a ShadowScene>,
    pub ship: &'a LeapShipParams,
    pub thermal: &'a ThermalModel,
    pub initial_internal_k: f64,
    pub initial_grace: f64,
    pub initial_heat_triggered: bool,
    pub initial_shell_points: f64,
    pub shell_points_cap: f64,
    pub overheat_at_k: f64,
    pub max_total_salves: u32,
    pub max_peak_grace: f64,
    /// Maximum new Shell injuries tolerated on this flight (`0.0` by default = zero injuries).
    pub max_shell_injuries: f64,
    pub desired_gap_m: f64,
    pub allow_leap: bool,
    pub min_leap_m: f64,
    /// Optional capacitor reserve (MJ) kept after each Leap hop (`None` = `escape_leap_cap_reserve_mj`).
    pub escape_cap_reserve_mj: Option<f64>,
}

/// One hop inside a unified [`FlightPlan`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlightHop {
    pub from: Vec3,
    pub to: Vec3,
    pub destination_label: String,
    pub is_cooling_stop: bool,
    pub uses_leap: bool,
    pub distance_m: f64,
    pub flight_s: f64,
    pub start_internal_k: f64,
    pub peak_internal_k: f64,
    pub peak_grace: f64,
    pub expected_shell_injuries: f64,
    pub cap_used_mj: f64,
    pub salves_needed: u32,
    /// Optimal partial dwell (s) at `to` before departing on the next hop (`0.0` on final hop).
    pub cooldown_s: f64,
    /// Target internal temperature (K) at the end of the dwell at `to` (`None` on final hop).
    pub dwell_target_temp_k: Option<f64>,
    /// Target heat grace at the end of the dwell at `to` (`None` on final hop).
    pub dwell_target_grace: Option<f64>,
    /// Minimum capacitor (MJ) needed before leaving `to` (`0.0` on final hop).
    pub dwell_target_cap_mj: f64,
    pub kinematics: Option<LeapLegKinematics>,
}

/// Result of [`plan_flight`]: exact path, timing, thermal peak, expected Shell injuries, and survival.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlightPlan {
    pub reachable: bool,
    pub direct_safe: bool,
    /// Initial dwell (s) required at `start` (when starting in shade hot or low on capacitor).
    pub start_dwell_s: f64,
    pub start_dwell_target_temp_k: Option<f64>,
    pub start_dwell_target_grace: Option<f64>,
    pub start_dwell_target_cap_mj: f64,
    pub hops: Vec<FlightHop>,
    pub total_distance_m: f64,
    pub total_flight_s: f64,
    pub total_cooldown_s: f64,
    pub total_salves_needed: u32,
    pub peak_internal_k: f64,
    pub peak_grace: f64,
    pub expected_shell_injuries: f64,
    pub survives: bool,
    pub direct_peak_k: f64,
    pub direct_peak_grace: f64,
    pub direct_expected_injuries: f64,
    pub max_single_leg_m: f64,
    pub reason: String,
}

#[derive(Debug, Clone)]
struct EdgeInfo {
    to: usize,
    uses_leap: bool,
    distance_m: f64,
    flight_s: f64,
    cap_used_mj: f64,
    req_cap_after_mj: f64,
    dest_in_shade: bool,
    legs: Vec<TripHeatLeg>,
    kin: Option<LeapLegKinematics>,
}

#[derive(Debug, Clone)]
struct LabelRecord {
    node: usize,
    state: RouteState,
    salves_used: u32,
    parent_label: Option<usize>,
    edge_idx: usize,
    dwell_before_edge_s: f64,
    salves_on_edge: u32,
}

/// Weight (injuries per second) trading extra travel/cooling time against fractional Shell
/// injuries in Phase 2 (1 injury point = 200 s): prevents adding multi-minute shade detours to
/// save < 1 fractional model injury while still strongly preferring any detour that saves real
/// injuries. Phase 1 always finds 0-injury routes first regardless of time.
const INJURY_PHASE_TIME_WEIGHT: f64 = 0.005;

#[derive(Debug, Clone, Copy)]
struct OpenEntry {
    f_score: f64,
    label_idx: usize,
}

impl PartialEq for OpenEntry {
    fn eq(&self, other: &Self) -> bool {
        self.f_score.to_bits() == other.f_score.to_bits() && self.label_idx == other.label_idx
    }
}
impl Eq for OpenEntry {}
impl Ord for OpenEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .f_score
            .total_cmp(&self.f_score)
            .then_with(|| other.label_idx.cmp(&self.label_idx))
    }
}
impl PartialOrd for OpenEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// A flight on engines along an already-verified open straight segment `from -> stop_at` cut into
/// steps, each sunlit when either end of it is.
fn shaded_legs_open(
    scene: &ShadowScene,
    from: Vec3,
    stop_at: Vec3,
    run_m: f64,
    cruise_mps: f64,
    sunlit_k: f64,
) -> Option<Vec<TripHeatLeg>> {
    if run_m <= 0.0 {
        return None;
    }
    let steps = (run_m / SHADE_STEP_M).ceil() as usize;
    let along = scale(sub(stop_at, from), 1.0 / steps as f64);
    let is_dark: Vec<bool> = (0..=steps).map(|i| scene.is_point_shaded(add(from, scale(along, i as f64)))).collect();
    let leg = |ends: &[bool]| TripHeatLeg {
        external_k: Some(if ends[0] && ends[1] { SHADOW_TEMP_K } else { sunlit_k }),
        seconds: (run_m / cruise_mps + 2.0) / steps as f64,
        offset: HeatOffsetMode::Sublight,
        starts_cast: false,
        is_landing: false,
        label: None,
    };
    Some(is_dark.windows(2).map(leg).collect())
}

/// Builds multi-pulse Leap legs matching `nav.rs::leap_resume_cap_mj_with_drain` when a single
/// Leap leg exceeds one capacitor tank (`cap_used_mj + esc_reserve > max_cap_from_u`): Leap pulse
/// until capacitor empties, coast down, fly sublight while recharging capacitor to resume target
/// (`65%` in sunlight when more than one tank remains, or remaining leg need capped to `90%`), and
/// repeat until the residual sublight tail remains.
#[allow(clippy::too_many_arguments)]
fn build_multipulse_leap_legs(
    d: f64,
    gap_m: f64,
    first_pulse_cap_mj: f64,
    req: &FlightPlanRequest<'_>,
    phys: &RoutePhysics,
) -> (Vec<TripHeatLeg>, f64) {
    let cruise = req.ship.cruise_speed_mps.max(25.0);
    let v_leap = req.ship.leap_speed_mps.max(cruise);
    let drain_mw = req.ship.leap_cap_drain_mw.max(0.1);
    let cap_max = phys.cap_max_mj.max(1.0);
    let cap_ceiling = (cap_max * 0.90).max(1.0);
    let tau = req.ship.tau_s();

    let total_run = (d - gap_m.max(0.0)).max(0.0);
    let tail_m = LEAP_INTO_RESIDUAL_TAIL_M.min(total_run * 0.25);
    let mut rem_m = (total_run - tail_m).max(0.0);

    let mut legs = Vec::new();
    legs.push(TripHeatLeg {
        external_k: Some(phys.sunlit_external_k),
        seconds: 2.0,
        offset: HeatOffsetMode::Sublight,
        starts_cast: false,
        is_landing: false,
        label: Some("align".to_owned()),
    });

    let mut cur_cap = first_pulse_cap_mj.clamp(0.0, cap_max);
    let min_hop_m = BACKUP_LEAP_MIN_DISTANCE_M;
    for pulse in 0..20usize {
        if rem_m <= min_hop_m {
            break;
        }
        if pulse > 0 || cur_cap < ESCAPE_LEAP_MIN_CAP_MJ.min(cap_ceiling) {
            let leg_need = (rem_m / v_leap) * drain_mw + 30.0;
            let target_cap = if leg_need <= cap_ceiling {
                leg_need.clamp(ESCAPE_LEAP_MIN_CAP_MJ.min(cap_ceiling), cap_ceiling)
            } else {
                (cap_max * 0.65)
                    .min(cap_ceiling)
                    .max(ESCAPE_LEAP_MIN_CAP_MJ.min(cap_ceiling))
            };
            let wait_s = (target_cap - cur_cap).max(0.0) / phys.cap_recharge_mw;
            if wait_s > 0.0 {
                legs.push(TripHeatLeg {
                    external_k: Some(phys.sunlit_external_k),
                    seconds: wait_s,
                    offset: HeatOffsetMode::Sublight,
                    starts_cast: false,
                    is_landing: false,
                    label: Some("recharge_cruise".to_owned()),
                });
                rem_m = (rem_m - cruise * wait_s).max(0.0);
                cur_cap = target_cap;
            }
            if rem_m <= min_hop_m {
                break;
            }
        }
        let max_hold_s = (cur_cap / drain_mw).max(0.0);
        let hold_s = (rem_m / v_leap).min(max_hold_s);
        if hold_s <= 1e-3 {
            break;
        }
        legs.push(TripHeatLeg {
            external_k: Some(phys.sunlit_external_k),
            seconds: hold_s,
            offset: HeatOffsetMode::Leap,
            starts_cast: false,
            is_landing: false,
            label: Some("leap_pulse".to_owned()),
        });
        let v_rel = v_leap - (v_leap - cruise) * (-hold_s / tau).exp();
        let hold_dist = hold_s * v_leap;
        rem_m = (rem_m - hold_dist).max(0.0);
        cur_cap = (cur_cap - hold_s * drain_mw).max(0.0);

        let coast_s = req.ship.stop_time_s(v_rel, cruise, false);
        if coast_s > 0.0 {
            legs.push(TripHeatLeg {
                external_k: Some(phys.sunlit_external_k),
                seconds: coast_s,
                offset: HeatOffsetMode::Idle,
                starts_cast: false,
                is_landing: false,
                label: Some("leap_coast".to_owned()),
            });
            rem_m = (rem_m - v_rel * tau).max(0.0);
        }
    }

    let final_sub_m = rem_m + tail_m;
    if final_sub_m > 1.0 {
        legs.push(TripHeatLeg {
            external_k: Some(phys.sunlit_external_k),
            seconds: final_sub_m / cruise,
            offset: HeatOffsetMode::Sublight,
            starts_cast: false,
            is_landing: false,
            label: Some("sublight_tail".to_owned()),
        });
    }
    (legs, first_pulse_cap_mj.clamp(0.0, cap_max))
}

/// Builds the exact `TripHeatLeg` sequence, kinematics, and capacitor burn for one candidate edge
/// `(from -> to)` in [`plan_flight`].
#[allow(clippy::too_many_arguments)]
fn build_edge(
    from: Vec3,
    to: Vec3,
    to_idx: usize,
    dest_in_shade: bool,
    gap_m: f64,
    force_sublight: bool,
    max_cap_from_u: f64,
    start_node_cap_mj: Option<f64>,
    req: &FlightPlanRequest<'_>,
    phys: &RoutePhysics,
    esc_reserve: f64,
) -> EdgeInfo {
    let d = vec_dist(from, to);
    let can_leap = !force_sublight
        && req.allow_leap
        && req.ship.has_online_leap
        && req.ship.online_boosters > 0
        && req.ship.leap_speed_mps > 200.0;
    let cruise = req.ship.cruise_speed_mps.max(25.0);
    let hot_short_leap = d >= req.min_leap_m.max(BACKUP_LEAP_MIN_DISTANCE_M)
        && phys.sunlit_eq_k >= phys.overheat_at_k
        && predict_temp_after(
            phys.shade_eq_k.max(50.0),
            phys.sunlit_eq_k,
            d / cruise,
            phys.tau_heat_s,
        ) >= phys.overheat_at_k;
    let uses_leap = can_leap && (d >= MIN_LEAP_DISTANCE_M || hot_short_leap);

    let (legs, kin, cap_used_mj, req_cap_after_mj, edge_d) = if uses_leap {
        let legs = point_flight_heat_legs(
            req.ship,
            d,
            gap_m,
            Some(phys.sunlit_external_k),
            true,
            LEAP_INTO_RESIDUAL_TAIL_M,
            None,
        );
        let tail_m = LEAP_INTO_RESIDUAL_TAIL_M.min(d * 0.25);
        let leap_d = (d - tail_m).max(0.0);
        let kin = simulate_leap_leg(req.ship, leap_d, 0.0, 0.2, false);
        let cap_used = kin.cap_used_mj;
        if cap_used + esc_reserve > max_cap_from_u + 1e-5
            && phys.cap_max_mj >= ESCAPE_LEAP_MIN_CAP_MJ
        {
            let cap_ceiling = (phys.cap_max_mj * 0.90).max(1.0);
            let first_cap = match start_node_cap_mj {
                Some(cap0) if !req.start_in_shade => {
                    if cap0 >= ESCAPE_LEAP_MIN_CAP_MJ.min(cap_ceiling) {
                        cap0.min(phys.cap_max_mj)
                    } else {
                        0.0
                    }
                }
                Some(cap0) => cap0.max(cap_ceiling).min(phys.cap_max_mj),
                None => cap_ceiling,
            };
            let (mp_legs, mp_cap) = build_multipulse_leap_legs(d, gap_m, first_cap, req, phys);
            (mp_legs, Some(kin), mp_cap, 0.0, d)
        } else {
            (legs, Some(kin), cap_used, esc_reserve, d)
        }
    } else {
        let mut edge_d = d;
        let legs = if let Some(scene) = req.shadows.filter(|_| d <= SHADE_WITHIN_M) {
            let run_m = (d - gap_m.max(0.0)).max(0.0);
            let stop_at = if gap_m > 0.0 && d > 1e-6 {
                add(from, scale(sub(to, from), run_m / d))
            } else {
                to
            };
            match scene.way_clearance(from, stop_at, SHIP_REACH_M) {
                WayClearance::Open => {
                    let sunlit_legs = point_flight_heat_legs(
                        req.ship,
                        d,
                        gap_m,
                        Some(phys.sunlit_external_k),
                        false,
                        0.0,
                        None,
                    );
                    // Looking for shade takes time, so an open leg that a cold ship can fly in the
                    // sun with zero Shell injuries does without.
                    let cold = RouteState::new(0.0, phys.shade_eq_k, 0.0, phys.cap_max_mj);
                    let is_fine_in_the_sun = from != req.start
                        && phys
                            .fly_heat_legs(cold, &sunlit_legs, 0.0, 0.0, 0, dest_in_shade, false)
                            .is_some_and(|(st, _, _)| st.shell_injuries <= 0.01);
                    if is_fine_in_the_sun {
                        sunlit_legs
                    } else {
                        shaded_legs_open(scene, from, stop_at, run_m, cruise, phys.sunlit_external_k)
                            .unwrap_or(sunlit_legs)
                    }
                }
                WayClearance::Around(around_m) => {
                    edge_d = (around_m + gap_m.max(0.0)).max(d);
                    point_flight_heat_legs(
                        req.ship,
                        edge_d,
                        gap_m,
                        Some(phys.sunlit_external_k),
                        false,
                        0.0,
                        None,
                    )
                }
                WayClearance::Shut => {
                    edge_d = d.max(SHUT_WAY_SUNLIT_M);
                    point_flight_heat_legs(
                        req.ship,
                        edge_d,
                        gap_m,
                        Some(phys.sunlit_external_k),
                        false,
                        0.0,
                        None,
                    )
                }
            }
        } else {
            point_flight_heat_legs(
                req.ship,
                d,
                gap_m,
                Some(phys.sunlit_external_k),
                false,
                0.0,
                None,
            )
        };
        (legs, None, 0.0, 0.0, edge_d)
    };

    let flight_s: f64 = legs.iter().map(|l| l.seconds.max(0.0)).sum();

    EdgeInfo {
        to: to_idx,
        uses_leap,
        distance_m: edge_d,
        flight_s,
        cap_used_mj,
        req_cap_after_mj,
        dest_in_shade,
        legs,
        kin,
    }
}

/// Refines continuous dwell times `w_1, ..., w_{k-1}` along a fixed winning stop sequence
/// using coordinate minimization and pairwise redistribution without increasing Shell injuries.
fn refine_continuous_dwells(
    phys: &RoutePhysics,
    initial: RouteState,
    path_edges: &[(&EdgeInfo, u32)],
    dwells: &mut [f64],
) {
    let eval_chain = |dw: &[f64]| -> Option<(f64, f64)> {
        let mut st = initial;
        for (i, (edge, salves)) in path_edges.iter().enumerate() {
            if i > 0 {
                st = phys.dwell_in_shade(st, dw[i - 1])?;
            }
            let is_last = i + 1 == path_edges.len();
            let (nxt, _, _) = phys.fly_heat_legs(
                st,
                &edge.legs,
                edge.cap_used_mj,
                edge.req_cap_after_mj,
                *salves,
                edge.dest_in_shade,
                is_last,
            )?;
            st = nxt;
        }
        Some((st.shell_injuries, st.time_s))
    };

    let Some((base_inj, _)) = eval_chain(dwells) else {
        return;
    };
    if dwells.is_empty() {
        return;
    }
    let better_or_same_inj = |cand: (f64, f64)| cand.0 <= base_inj + 1e-3;

    for _pass in 0..3 {
        let mut improved = false;
        for i in 0..dwells.len() {
            let cur = dwells[i];
            if cur <= 0.05 {
                continue;
            }
            let mut trial = dwells.to_vec();
            trial[i] = 0.0;
            if eval_chain(&trial).is_some_and(better_or_same_inj) {
                dwells[i] = 0.0;
                improved = true;
                continue;
            }
            let mut lo = 0.0;
            let mut hi = cur;
            for _ in 0..14 {
                let mid = 0.5 * (lo + hi);
                trial[i] = mid;
                if eval_chain(&trial).is_some_and(better_or_same_inj) {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            if hi + 0.02 < cur {
                dwells[i] = hi;
                improved = true;
            }
        }
        for i in 0..dwells.len().saturating_sub(1) {
            let Some((mut best_inj, mut best_t)) = eval_chain(dwells) else { continue };
            for delta in [-15.0_f64, -5.0, -2.0, 2.0, 5.0, 15.0] {
                let ni = (dwells[i] + delta).max(0.0);
                let mut trial = dwells.to_vec();
                trial[i] = ni;
                let hi_j = (dwells[i + 1] + 60.0).min(500.0);
                trial[i + 1] = hi_j;
                if !eval_chain(&trial).is_some_and(|c| c.0 <= best_inj + 1e-3) {
                    continue;
                }
                let mut lo = 0.0;
                let mut hi = hi_j;
                for _ in 0..14 {
                    let mid = 0.5 * (lo + hi);
                    trial[i + 1] = mid;
                    if eval_chain(&trial).is_some_and(|c| c.0 <= best_inj + 1e-3) {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                trial[i + 1] = hi;
                if let Some((inj, t)) = eval_chain(&trial)
                    && (inj + 1e-3 < best_inj || (inj <= best_inj + 1e-3 && t + 0.05 < best_t))
                {
                    best_inj = inj;
                    best_t = t;
                    dwells[i] = ni;
                    dwells[i + 1] = hi;
                    improved = true;
                }
            }
        }
        if !improved {
            break;
        }
    }
}

/// Simulates a single direct edge without aborting on grace/injury ceilings so callers always get
/// accurate `direct_peak_k`, `direct_peak_grace`, and `direct_expected_injuries` diagnostics.
fn simulate_direct_unbounded(
    phys: &RoutePhysics,
    initial: RouteState,
    edge: &EdgeInfo,
    arrives_in_shade: bool,
) -> (f64, f64, f64, bool) {
    let mut unbounded = *phys;
    unbounded.max_shell_injuries = f64::INFINITY;
    unbounded.shell_points_cap = f64::INFINITY;
    unbounded.critical_temp_ceiling_k = 100_000.0;
    if let Some((arr, peak_k, peak_g)) = unbounded.fly_heat_legs(
        initial,
        &edge.legs,
        0.0,
        0.0,
        0,
        arrives_in_shade,
        true,
    ) {
        let new_inj = (arr.shell_injuries - initial.shell_injuries).max(0.0);
        let survives = peak_k < phys.critical_temp_ceiling_k
            && phys.initial_shell_points + new_inj < phys.shell_points_cap;
        (peak_k, peak_g, new_inj, survives)
    } else {
        (phys.critical_temp_ceiling_k, 1.0, phys.shell_points_cap, false)
    }
}

/// Unified flight planner entry point for `ghost-world` and `gmind`.
///
/// Plans direct or multi-hop partial-dwell routes over coupled `(T, g, C, salves, shell)` states
/// across both Leap and sublight distances. Minimizes `(total_salves_needed, total_time_s)`
/// within `req.max_total_salves`, `req.max_peak_grace`, and `req.max_shell_injuries`.
pub fn plan_flight(req: &FlightPlanRequest<'_>) -> FlightPlan {
    let direct_d = vec_dist(req.start, req.goal);
    let phys = RoutePhysics::from_models(
        req.thermal,
        req.ship,
        req.overheat_at_k,
        req.max_peak_grace,
        DEFAULT_CAP_RECHARGE_MW,
    )
    .with_shell_budget(
        req.initial_shell_points,
        req.shell_points_cap,
        req.max_shell_injuries,
    );
    let mut full_cap_ship = req.ship.clone();
    full_cap_ship.cap_mj = req.ship.cap_max_mj.max(req.ship.cap_mj);
    let can_leap = req.allow_leap
        && req.ship.has_online_leap
        && req.ship.online_boosters > 0
        && req.ship.leap_speed_mps > 200.0;
    let max_single_leg_m = if can_leap {
        full_cap_ship.max_endurance_distance_m(0.10)
    } else {
        f64::INFINITY
    };
    let esc_reserve = req
        .escape_cap_reserve_mj
        .unwrap_or_else(|| escape_leap_cap_reserve_mj(req.ship));

    let initial_state = RouteState {
        time_s: 0.0,
        temp_k: req.initial_internal_k,
        grace: req.initial_grace.clamp(0.0, 1.0),
        cap_mj: req.ship.cap_mj.clamp(0.0, req.ship.cap_max_mj.max(req.ship.cap_mj)),
        heat_triggered: req.initial_heat_triggered,
        shell_injuries: 0.0,
    };
    let zero_phys = phys.with_shell_budget(req.initial_shell_points, req.shell_points_cap, 0.0);

    // Direct leg baseline diagnostics (always computed even if direct is infeasible).
    let start_max_cap = if req.start_in_shade {
        phys.cap_max_mj
    } else {
        initial_state.cap_mj
    };
    let mut direct_edge = build_edge(
        req.start,
        req.goal,
        1,
        req.goal_in_shade,
        req.desired_gap_m,
        false,
        start_max_cap,
        Some(initial_state.cap_mj),
        req,
        &phys,
        esc_reserve,
    );
    // If the ship is in open sunlight without enough capacitor to Leap the direct leg, fall back
    // to evaluating direct sublight engines when they still fit the 0-injury grace budget.
    if direct_edge.uses_leap
        && !req.start_in_shade
        && initial_state.cap_mj < direct_edge.cap_used_mj + direct_edge.req_cap_after_mj
    {
        let sublight_edge = build_edge(
            req.start,
            req.goal,
            1,
            req.goal_in_shade,
            req.desired_gap_m,
            true,
            start_max_cap,
            Some(initial_state.cap_mj),
            req,
            &phys,
            esc_reserve,
        );
        if zero_phys
            .fly_heat_legs(
                initial_state,
                &sublight_edge.legs,
                0.0,
                0.0,
                0,
                req.goal_in_shade,
                true,
            )
            .is_some()
        {
            direct_edge = sublight_edge;
        }
    }
    let (direct_peak_k, direct_peak_grace, direct_expected_injuries, _direct_survives) =
        simulate_direct_unbounded(&phys, initial_state, &direct_edge, req.goal_in_shade);

    // O(1) direct 0-injury 0-salve 0-dwell fast path: by 3D triangle inequality plus per-hop
    // overhead, if an unblocked direct edge is feasible immediately with 0 injuries, 0 salves, and
    // 0 dwell, no multi-hop path is cheaper or faster.
    if (direct_edge.distance_m <= direct_d + 1.0 || req.candidate_shades.is_empty())
        && let Some((arr_st, peak_k, peak_g)) = zero_phys.fly_heat_legs(
            initial_state,
            &direct_edge.legs,
            direct_edge.cap_used_mj,
            direct_edge.req_cap_after_mj,
            0,
            req.goal_in_shade,
            true,
        )
    {
        let new_inj = (arr_st.shell_injuries - initial_state.shell_injuries).max(0.0);
        let survives = peak_k < zero_phys.critical_temp_ceiling_k
            && zero_phys.initial_shell_points + new_inj < zero_phys.shell_points_cap;
        let mode = if direct_edge.uses_leap { "Leap" } else { "sublight" };
        let reason = format!(
            "direct {mode} to {} ({:.1} km, {:.0} s, peak {:.0} K, grace {:.2}, {:.1} injuries, 0 salves)",
            req.goal_label,
            direct_edge.distance_m * 0.001,
            direct_edge.flight_s,
            peak_k,
            peak_g,
            new_inj,
        );
        return FlightPlan {
            reachable: true,
            direct_safe: true,
            start_dwell_s: 0.0,
            start_dwell_target_temp_k: None,
            start_dwell_target_grace: None,
            start_dwell_target_cap_mj: 0.0,
            hops: vec![FlightHop {
                from: req.start,
                to: req.goal,
                destination_label: req.goal_label.to_owned(),
                is_cooling_stop: false,
                uses_leap: direct_edge.uses_leap,
                distance_m: direct_edge.distance_m,
                flight_s: direct_edge.flight_s,
                start_internal_k: initial_state.temp_k,
                peak_internal_k: peak_k,
                peak_grace: peak_g,
                expected_shell_injuries: new_inj,
                cap_used_mj: direct_edge.cap_used_mj,
                salves_needed: 0,
                cooldown_s: 0.0,
                dwell_target_temp_k: None,
                dwell_target_grace: None,
                dwell_target_cap_mj: 0.0,
                kinematics: direct_edge.kin,
            }],
            total_distance_m: direct_edge.distance_m,
            total_flight_s: direct_edge.flight_s,
            total_cooldown_s: 0.0,
            total_salves_needed: 0,
            peak_internal_k: peak_k,
            peak_grace: peak_g,
            expected_shell_injuries: new_inj,
            survives,
            direct_peak_k,
            direct_peak_grace,
            direct_expected_injuries,
            max_single_leg_m,
            reason,
        };
    }

    // Build deduplicated node list: 0 = start, 1..k = intermediate shades, goal_idx = goal.
    let mut nodes: Vec<(Vec3, String, bool)> = Vec::with_capacity(req.candidate_shades.len() + 2);
    nodes.push((req.start, "start".to_owned(), req.start_in_shade));
    for (idx, &sh) in req.candidate_shades.iter().enumerate() {
        if !sh.iter().all(|c| c.is_finite()) {
            continue;
        }
        if vec_dist(sh, req.start) < 250.0 || vec_dist(sh, req.goal) < 250.0 {
            continue;
        }
        if nodes.iter().skip(1).any(|(prev, _, _)| vec_dist(*prev, sh) < 250.0) {
            continue;
        }
        nodes.push((sh, format!("shade_{idx}"), true));
    }
    let goal_idx = nodes.len();
    nodes.push((req.goal, req.goal_label.to_owned(), req.goal_in_shade));
    let n = nodes.len();

    // Precompute directed edges (single-tank Leap, multi-pulse Leap when distance exceeds one tank,
    // or sublight) + reverse adjacency for admissible A* heuristic h(v).
    let mut adj: Vec<Vec<EdgeInfo>> = vec![Vec::new(); n];
    let mut rev_adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for u in 0..n {
        if u == goal_idx {
            continue;
        }
        let max_cap_from_u = if u == 0 && !req.start_in_shade {
            initial_state.cap_mj
        } else {
            phys.cap_max_mj
        };
        let start_cap_opt = (u == 0).then_some(initial_state.cap_mj);
        for v in 1..n {
            if u == v {
                continue;
            }
            let d = vec_dist(nodes[u].0, nodes[v].0);
            if d < 1.0 {
                continue;
            }
            let gap_v = if v == goal_idx { req.desired_gap_m } else { 150.0 };
            let mut edge = build_edge(
                nodes[u].0,
                nodes[v].0,
                v,
                nodes[v].2,
                gap_v,
                false,
                max_cap_from_u,
                start_cap_opt,
                req,
                &phys,
                esc_reserve,
            );
            if edge.cap_used_mj + edge.req_cap_after_mj > max_cap_from_u + 1e-5 {
                if edge.uses_leap {
                    edge = build_edge(
                        nodes[u].0,
                        nodes[v].0,
                        v,
                        nodes[v].2,
                        gap_v,
                        true,
                        max_cap_from_u,
                        start_cap_opt,
                        req,
                        &phys,
                        esc_reserve,
                    );
                } else {
                    continue;
                }
            }
            let fl = edge.flight_s;
            adj[u].push(edge);
            rev_adj[v].push((u, fl));
        }
    }

    // Backward Dijkstra on pure flight time for exact admissible A* heuristic h(v).
    let mut h_time = vec![f64::INFINITY; n];
    {
        let mut bheap = BinaryHeap::new();
        h_time[goal_idx] = 0.0;
        bheap.push(OpenEntry {
            f_score: 0.0,
            label_idx: goal_idx,
        });
        while let Some(OpenEntry {
            f_score: d,
            label_idx: v,
        }) = bheap.pop()
        {
            if d > h_time[v] {
                continue;
            }
            for &(u, w) in &rev_adj[v] {
                let nd = d + w;
                if nd < h_time[u] {
                    h_time[u] = nd;
                    bheap.push(OpenEntry {
                        f_score: nd,
                        label_idx: u,
                    });
                }
            }
        }
    }

    if !h_time[0].is_finite() {
        return FlightPlan {
            reachable: false,
            direct_safe: false,
            start_dwell_s: 0.0,
            start_dwell_target_temp_k: None,
            start_dwell_target_grace: None,
            start_dwell_target_cap_mj: 0.0,
            hops: Vec::new(),
            total_distance_m: direct_d,
            total_flight_s: 0.0,
            total_cooldown_s: 0.0,
            total_salves_needed: 0,
            peak_internal_k: direct_peak_k,
            peak_grace: direct_peak_grace,
            expected_shell_injuries: direct_expected_injuries,
            survives: false,
            direct_peak_k,
            direct_peak_grace,
            direct_expected_injuries,
            max_single_leg_m,
            reason: format!(
                "no capacitor-feasible shade chain to {} ({:.1} km direct across {} candidate shades)",
                req.goal_label,
                direct_d * 0.001,
                n.saturating_sub(2),
            ),
        };
    }

    // Phase 1: always search for a zero-injury route first (preferring 0 injuries and fewer salves).
    let (phase1, phase1_hit_cap) = search_flight_graph(
        &zero_phys,
        false,
        initial_state,
        req,
        &nodes,
        goal_idx,
        &adj,
        &h_time,
        direct_peak_k,
        direct_peak_grace,
        direct_expected_injuries,
        max_single_leg_m,
    );
    if let Some(plan) = phase1 {
        return plan;
    }

    // Phase 2: if no zero-injury route exists and the mission accepts Shell injuries (> 0.0 or
    // unbounded), search for the lowest-injury survivable route (breaking ties by shortest time).
    // When the destination itself is in overheating sunlight and no shade exists anywhere in the
    // system (`n == 2`), arriving while taking Shell injuries leaves nowhere to cool down and
    // would kill the Shell.
    let mut phase2_hit_cap = false;
    let can_recover_after_injuries =
        req.goal_in_shade || phys.sunlit_eq_k < phys.overheat_at_k || n > 2;
    if req.max_shell_injuries > 0.0 && can_recover_after_injuries {
        let (phase2, hit_cap) = search_flight_graph(
            &phys,
            true,
            initial_state,
            req,
            &nodes,
            goal_idx,
            &adj,
            &h_time,
            direct_peak_k,
            direct_peak_grace,
            direct_expected_injuries,
            max_single_leg_m,
        );
        phase2_hit_cap = hit_cap;
        if let Some(plan) = phase2 {
            return plan;
        }
    }

    // Compute the lowest achievable expected Shell injuries (even above cap/limit) for diagnostics
    // so callers always see an accurate refusal report before leaving.
    let mut reported_injuries = direct_expected_injuries;
    if n > 2 {
        let mut diag_phys = phys;
        diag_phys.max_shell_injuries = f64::INFINITY;
        diag_phys.shell_points_cap = f64::INFINITY;
        if let (Some(best_any), _) = search_flight_graph(
            &diag_phys,
            true,
            initial_state,
            req,
            &nodes,
            goal_idx,
            &adj,
            &h_time,
            direct_peak_k,
            direct_peak_grace,
            direct_expected_injuries,
            max_single_leg_m,
        ) {
            reported_injuries = best_any.expected_shell_injuries.min(direct_expected_injuries);
        }
    }

    let cap_margin = 1.0_f64.min(phys.shell_points_cap * 0.1);
    let fatal_shell = phys.initial_shell_points + reported_injuries >= phys.shell_points_cap - cap_margin;
    let reason = if phase1_hit_cap || phase2_hit_cap {
        format!(
            "partial-dwell search hit label cap for {} (expected {:.1} Shell injuries)",
            req.goal_label, reported_injuries
        )
    } else if !can_recover_after_injuries {
        format!(
            "no safe shade chain to {} (sunlit destination with no reachable shade; expected {:.1} Shell injuries, {:.1} km direct, peak {:.0} K)",
            req.goal_label,
            reported_injuries,
            direct_d * 0.001,
            direct_peak_k,
        )
    } else if fatal_shell || direct_peak_k >= phys.critical_temp_ceiling_k {
        format!(
            "Shell would not survive flight to {} (expected {:.1} Shell injuries on top of {:.1} existing reaches cap {:.1}; {:.1} km direct across {} candidate shades)",
            req.goal_label,
            reported_injuries,
            phys.initial_shell_points,
            phys.shell_points_cap,
            direct_d * 0.001,
            n.saturating_sub(2),
        )
    } else if req.max_shell_injuries.is_finite() {
        format!(
            "no safe shade chain to {} within mission limit {:.1} Shell injuries (expected {:.1} Shell injuries, {} salves, grace {:.2}, {:.1} km direct across {} candidate shades)",
            req.goal_label,
            req.max_shell_injuries,
            reported_injuries,
            req.max_total_salves,
            phys.grace_cap,
            direct_d * 0.001,
            n.saturating_sub(2),
        )
    } else {
        format!(
            "no safe shade chain to {} within {} salves and grace {:.2} (expected {:.1} Shell injuries, {:.1} km direct, direct peak {:.0} K, grace {:.2} across {} candidate shades)",
            req.goal_label,
            req.max_total_salves,
            phys.grace_cap,
            reported_injuries,
            direct_d * 0.001,
            direct_peak_k,
            direct_peak_grace,
            n.saturating_sub(2),
        )
    };

    FlightPlan {
        reachable: false,
        direct_safe: false,
        start_dwell_s: 0.0,
        start_dwell_target_temp_k: None,
        start_dwell_target_grace: None,
        start_dwell_target_cap_mj: 0.0,
        hops: Vec::new(),
        total_distance_m: direct_d,
        total_flight_s: 0.0,
        total_cooldown_s: 0.0,
        total_salves_needed: 0,
        peak_internal_k: direct_peak_k,
        peak_grace: direct_peak_grace,
        expected_shell_injuries: reported_injuries,
        survives: false,
        direct_peak_k,
        direct_peak_grace,
        direct_expected_injuries,
        max_single_leg_m,
        reason,
    }
}

/// Runs one phase of the A* Pareto label-setting flight search:
/// - `minimize_injuries == false`: zero-injury phase minimizing `(salves_used, total_time_s)`.
/// - `minimize_injuries == true`: injury-minimizing phase minimizing `(expected_shell_injuries, total_time_s)`
///   using up to `req.max_total_salves` within `phys.max_shell_injuries` and `phys.shell_points_cap`.
#[allow(clippy::too_many_arguments)]
fn search_flight_graph(
    phys: &RoutePhysics,
    minimize_injuries: bool,
    initial_state: RouteState,
    req: &FlightPlanRequest<'_>,
    nodes: &[(Vec3, String, bool)],
    goal_idx: usize,
    adj: &[Vec<EdgeInfo>],
    h_time: &[f64],
    direct_peak_k: f64,
    direct_peak_grace: f64,
    direct_expected_injuries: f64,
    max_single_leg_m: f64,
) -> (Option<FlightPlan>, bool) {
    const MAX_LABELS_PER_BUDGET: usize = 20_000;
    let n = nodes.len();
    let salve_budgets: std::ops::RangeInclusive<u32> = if minimize_injuries {
        req.max_total_salves..=req.max_total_salves
    } else {
        0..=req.max_total_salves
    };

    for salve_budget in salve_budgets {
        let mut labels: Vec<LabelRecord> = Vec::with_capacity(256);
        let s_stride = (salve_budget as usize) + 1;
        let mut fronts: Vec<Vec<usize>> = vec![Vec::new(); n * s_stride];
        let mut open = BinaryHeap::new();

        let score_of = |inj: f64, t_est: f64| -> f64 {
            if minimize_injuries {
                inj + INJURY_PHASE_TIME_WEIGHT * t_est
            } else {
                t_est
            }
        };

        labels.push(LabelRecord {
            node: 0,
            state: initial_state,
            salves_used: 0,
            parent_label: None,
            edge_idx: 0,
            dwell_before_edge_s: 0.0,
            salves_on_edge: 0,
        });
        fronts[0].push(0);
        open.push(OpenEntry {
            f_score: score_of(0.0, h_time[0]),
            label_idx: 0,
        });

        let mut winning_label: Option<usize> = None;
        let mut best_goal_score = f64::INFINITY;
        let mut hit_label_cap = false;

        while let Some(OpenEntry { f_score, label_idx }) = open.pop() {
            if labels.len() >= MAX_LABELS_PER_BUDGET {
                hit_label_cap = true;
                break;
            }
            if f_score > best_goal_score + 1e-6 {
                break;
            }
            let cur = labels[label_idx].clone();
            if cur.node == goal_idx {
                winning_label = Some(label_idx);
                break;
            }
            if !f_score.is_finite() {
                continue;
            }
            let allow_wait_here = nodes[cur.node].2;
            let f_slot = cur.node * s_stride + (cur.salves_used as usize);
            let dominated = fronts[f_slot].iter().any(|&other_idx| {
                other_idx != label_idx
                    && phys.wait_dominates(labels[other_idx].state, cur.state, allow_wait_here)
            });
            if dominated {
                continue;
            }

            let rem_salves = salve_budget - cur.salves_used;
            for (edge_idx, edge) in adj[cur.node].iter().enumerate() {
                let h_next = h_time[edge.to];
                if !h_next.is_finite() {
                    continue;
                }
                if score_of(cur.state.shell_injuries, cur.state.time_s + edge.flight_s + h_next)
                    >= best_goal_score - 1e-6
                {
                    continue;
                }
                let is_goal = edge.to == goal_idx;

                for salves_on_edge in 0..=rem_salves {
                    let mut cand_dwells: [f64; 4] = [0.0; 4];
                    let mut n_cands: usize;
                    if !allow_wait_here {
                        cand_dwells[0] = 0.0;
                        n_cands = 1;
                    } else {
                        let Some(w_min) = phys.min_feasible_dwell_for_legs(
                            cur.state,
                            &edge.legs,
                            edge.cap_used_mj,
                            edge.req_cap_after_mj,
                            salves_on_edge,
                            edge.dest_in_shade,
                            is_goal,
                        ) else {
                            continue;
                        };
                        if score_of(
                            cur.state.shell_injuries,
                            cur.state.time_s + w_min + edge.flight_s + h_next,
                        ) >= best_goal_score - 1e-6
                        {
                            continue;
                        }
                        cand_dwells[0] = w_min;
                        n_cands = 1;

                        if let Some(dep_min) = phys.dwell_in_shade(cur.state, w_min)
                            && let Some((arr_min, _, _)) = phys.fly_heat_legs(
                                dep_min,
                                &edge.legs,
                                edge.cap_used_mj,
                                edge.req_cap_after_mj,
                                salves_on_edge,
                                edge.dest_in_shade,
                                is_goal,
                            )
                        {
                            let wants_cooler = if minimize_injuries {
                                arr_min.shell_injuries > cur.state.shell_injuries + 1e-3
                            } else {
                                !is_goal && arr_min.grace > 0.05
                            };
                            if wants_cooler {
                                let targets: [f64; 3] = if minimize_injuries {
                                    [260.0, 100.0, phys.shade_eq_k + 10.0]
                                } else {
                                    [500.0, 260.0, f64::NAN]
                                };
                                for tg in targets {
                                    if !tg.is_finite() || n_cands >= cand_dwells.len() {
                                        continue;
                                    }
                                    if dep_min.temp_k > tg + 5.0 && tg > phys.shade_eq_k + 2.0 {
                                        let mut wt = seconds_to_temp(
                                            cur.state.temp_k,
                                            phys.shade_eq_k,
                                            tg,
                                            phys.tau_cool_s,
                                        );
                                        if minimize_injuries && cur.state.grace > 0.01 {
                                            wt = wt.max(cur.state.grace * HEAT_GRACE_DRAIN_S);
                                        }
                                        if wt.is_finite()
                                            && wt > w_min + 2.0
                                            && score_of(
                                                cur.state.shell_injuries,
                                                cur.state.time_s + wt + edge.flight_s + h_next,
                                            ) < best_goal_score - 1e-6
                                        {
                                            cand_dwells[n_cands] = wt;
                                            n_cands += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    for &w in &cand_dwells[..n_cands] {
                        let Some(dep_state) = (if w <= 0.0 {
                            Some(cur.state)
                        } else {
                            phys.dwell_in_shade(cur.state, w)
                        }) else {
                            continue;
                        };
                        let Some((arr_state, _, _)) = phys.fly_heat_legs(
                            dep_state,
                            &edge.legs,
                            edge.cap_used_mj,
                            edge.req_cap_after_mj,
                            salves_on_edge,
                            edge.dest_in_shade,
                            is_goal,
                        ) else {
                            continue;
                        };

                        let f_next = score_of(arr_state.shell_injuries, arr_state.time_s + h_next);
                        if f_next >= best_goal_score - 1e-6 {
                            continue;
                        }
                        if is_goal && f_next < best_goal_score {
                            best_goal_score = f_next;
                        }

                        let next_salves = cur.salves_used + salves_on_edge;
                        let next_slot = edge.to * s_stride + (next_salves as usize);
                        let allow_wait_next = !is_goal;
                        if fronts[next_slot].iter().any(|&ex_idx| {
                            phys.wait_dominates(labels[ex_idx].state, arr_state, allow_wait_next)
                        }) {
                            continue;
                        }
                        fronts[next_slot].retain(|&ex_idx| {
                            !phys.wait_dominates(arr_state, labels[ex_idx].state, allow_wait_next)
                        });

                        let new_idx = labels.len();
                        labels.push(LabelRecord {
                            node: edge.to,
                            state: arr_state,
                            salves_used: next_salves,
                            parent_label: Some(label_idx),
                            edge_idx,
                            dwell_before_edge_s: w,
                            salves_on_edge,
                        });
                        fronts[next_slot].push(new_idx);
                        open.push(OpenEntry {
                            f_score: f_next,
                            label_idx: new_idx,
                        });
                    }
                }
            }
        }

        if let Some(win_idx) = winning_label {
            let mut chain_labels = Vec::new();
            let mut cur_i = win_idx;
            while let Some(p) = labels[cur_i].parent_label {
                chain_labels.push(cur_i);
                cur_i = p;
            }
            chain_labels.reverse();

            let start_dwell_s = chain_labels
                .first()
                .map_or(0.0, |&li| labels[li].dwell_before_edge_s.max(0.0));
            let launch_state = if start_dwell_s > 0.0 {
                phys.dwell_in_shade(initial_state, start_dwell_s)
                    .unwrap_or(initial_state)
            } else {
                initial_state
            };

            let mut path_nodes = Vec::with_capacity(chain_labels.len() + 1);
            path_nodes.push(0usize);
            let mut path_edges: Vec<(&EdgeInfo, u32)> = Vec::with_capacity(chain_labels.len());
            let mut dwells = Vec::with_capacity(chain_labels.len().saturating_sub(1));
            for (idx, &li) in chain_labels.iter().enumerate() {
                let rec = &labels[li];
                let prev_node = path_nodes[idx];
                path_nodes.push(rec.node);
                if idx > 0 {
                    dwells.push(rec.dwell_before_edge_s);
                }
                path_edges.push((&adj[prev_node][rec.edge_idx], rec.salves_on_edge));
            }

            refine_continuous_dwells(phys, launch_state, &path_edges, &mut dwells);

            let mut hops = Vec::with_capacity(path_edges.len());
            let mut st = launch_state;
            let mut total_distance_m = 0.0;
            let mut total_flight_s = 0.0;
            let mut total_cooldown_s = start_dwell_s;
            let mut total_salves_needed = 0u32;
            let mut overall_peak_k = initial_state.temp_k;
            let mut overall_peak_grace = initial_state.grace;

            for (i, (edge, salves)) in path_edges.iter().enumerate() {
                let u = path_nodes[i];
                let v = path_nodes[i + 1];
                let is_last = i + 1 == path_edges.len();
                let dep_st = st;
                let (arr_st, hop_peak_k, hop_peak_g) = phys
                    .fly_heat_legs(
                        dep_st,
                        &edge.legs,
                        edge.cap_used_mj,
                        edge.req_cap_after_mj,
                        *salves,
                        edge.dest_in_shade,
                        is_last,
                    )
                    .expect("refined optimal flight path must remain feasible");

                let dwell_after = if !is_last { dwells[i] } else { 0.0 };
                let (dwell_target_temp_k, dwell_target_grace, dwell_target_cap_mj) = if !is_last {
                    let next_edge = path_edges[i + 1].0;
                    let after_dwell = phys
                        .dwell_in_shade(arr_st, dwell_after)
                        .expect("refined shade dwell must remain feasible");
                    st = after_dwell;
                    let req_next_cap = next_edge.cap_used_mj + next_edge.req_cap_after_mj;
                    (
                        Some(after_dwell.temp_k),
                        Some(after_dwell.grace),
                        after_dwell.cap_mj.max(req_next_cap),
                    )
                } else {
                    (None, None, 0.0)
                };

                let hop_injuries = (arr_st.shell_injuries - dep_st.shell_injuries).max(0.0);
                total_distance_m += edge.distance_m;
                total_flight_s += edge.flight_s;
                total_cooldown_s += dwell_after;
                total_salves_needed += *salves;
                overall_peak_k = overall_peak_k.max(hop_peak_k);
                overall_peak_grace = overall_peak_grace.max(hop_peak_g);

                hops.push(FlightHop {
                    from: nodes[u].0,
                    to: nodes[v].0,
                    destination_label: nodes[v].1.clone(),
                    is_cooling_stop: !is_last,
                    uses_leap: edge.uses_leap,
                    distance_m: edge.distance_m,
                    flight_s: edge.flight_s,
                    start_internal_k: dep_st.temp_k,
                    peak_internal_k: hop_peak_k,
                    peak_grace: hop_peak_g,
                    expected_shell_injuries: hop_injuries,
                    cap_used_mj: edge.cap_used_mj,
                    salves_needed: *salves,
                    cooldown_s: dwell_after,
                    dwell_target_temp_k,
                    dwell_target_grace,
                    dwell_target_cap_mj,
                    kinematics: edge.kin.clone(),
                });
            }

            let expected_shell_injuries: f64 =
                hops.iter().map(|h| h.expected_shell_injuries).sum();
            let cap_margin = 1.0_f64.min(phys.shell_points_cap * 0.1);
            let survives = overall_peak_k < phys.critical_temp_ceiling_k
                && phys.initial_shell_points + expected_shell_injuries
                    < phys.shell_points_cap - cap_margin;
            let direct_safe = hops.len() == 1
                && start_dwell_s <= 0.0
                && total_salves_needed == 0
                && expected_shell_injuries <= 0.01;
            let reason = if hops.len() == 1 {
                format!(
                    "optimal 1-hop route to {} ({:.1} km, {:.0} s flight + {:.0} s start dwell, peak {:.0} K, grace {:.2}, {:.1} injuries, {} salves)",
                    req.goal_label,
                    total_distance_m * 0.001,
                    total_flight_s,
                    total_cooldown_s,
                    overall_peak_k,
                    overall_peak_grace,
                    expected_shell_injuries,
                    total_salves_needed,
                )
            } else {
                format!(
                    "optimal {}-hop partial-dwell route to {} ({:.1} km, {:.0} s flight + {:.0} s shade dwell = {:.0} s total, peak {:.0} K, grace {:.2}, {:.1} injuries, {} salves)",
                    hops.len(),
                    req.goal_label,
                    total_distance_m * 0.001,
                    total_flight_s,
                    total_cooldown_s,
                    total_flight_s + total_cooldown_s,
                    overall_peak_k,
                    overall_peak_grace,
                    expected_shell_injuries,
                    total_salves_needed,
                )
            };

            let first_req_cap = path_edges
                .first()
                .map_or(0.0, |(e, _)| e.cap_used_mj + e.req_cap_after_mj);
            return (
                Some(FlightPlan {
                    reachable: true,
                    direct_safe,
                    start_dwell_s,
                    start_dwell_target_temp_k: (start_dwell_s > 0.0).then_some(launch_state.temp_k),
                    start_dwell_target_grace: (start_dwell_s > 0.0).then_some(launch_state.grace),
                    start_dwell_target_cap_mj: if start_dwell_s > 0.0 {
                        launch_state.cap_mj.max(first_req_cap)
                    } else {
                        0.0
                    },
                    hops,
                    total_distance_m,
                    total_flight_s,
                    total_cooldown_s,
                    total_salves_needed,
                    peak_internal_k: overall_peak_k,
                    peak_grace: overall_peak_grace,
                    expected_shell_injuries,
                    survives,
                    direct_peak_k,
                    direct_peak_grace,
                    direct_expected_injuries,
                    max_single_leg_m,
                    reason,
                }),
                false,
            );
        }

        if hit_label_cap {
            return (None, true);
        }
    }

    (None, false)
}

/// Convenience wrapper over [`plan_flight`] taking a [`SystemAtlas`] directly (matching the
/// December 18 `plan_optimal_partial_dwell_chain` entry point).
#[allow(clippy::too_many_arguments)]
pub fn plan_optimal_partial_dwell_chain(
    start: Vec3,
    goal: Vec3,
    goal_label: &str,
    goal_in_shade: bool,
    system_atlas: &SystemAtlas,
    ship: &LeapShipParams,
    thermal: &ThermalModel,
    initial_internal_k: f64,
    initial_grace: f64,
    overheat_at_k: f64,
    max_total_salves: u32,
    max_peak_grace: f64,
    desired_gap_m: f64,
) -> FlightPlan {
    let shades: Vec<Vec3> = system_atlas.safe_shades();
    let has_cover = goal_in_shade
        || shades
            .iter()
            .any(|&s| vec_dist(goal, s) <= DEFAULT_COVER_RADIUS_M);
    if !has_cover {
        let direct_d = vec_dist(start, goal);
        return FlightPlan {
            reachable: false,
            direct_safe: false,
            start_dwell_s: 0.0,
            start_dwell_target_temp_k: None,
            start_dwell_target_grace: None,
            start_dwell_target_cap_mj: 0.0,
            hops: Vec::new(),
            total_distance_m: direct_d,
            total_flight_s: 0.0,
            total_cooldown_s: 0.0,
            total_salves_needed: 0,
            peak_internal_k: initial_internal_k,
            peak_grace: initial_grace,
            expected_shell_injuries: 0.0,
            survives: false,
            direct_peak_k: initial_internal_k,
            direct_peak_grace: initial_grace,
            direct_expected_injuries: 0.0,
            max_single_leg_m: ship.max_endurance_distance_m(0.10),
            reason: format!(
                "refused flight to {} ({:.1} km): no shade cover within 20 km of destination",
                goal_label,
                direct_d * 0.001,
            ),
        };
    }

    let start_in_shade = shades.iter().any(|&s| vec_dist(start, s) <= 2_000.0);
    let goal_shaded = goal_in_shade || shades.iter().any(|&s| vec_dist(goal, s) <= 500.0);
    let req = FlightPlanRequest {
        start,
        goal,
        goal_label,
        goal_in_shade: goal_shaded,
        start_in_shade,
        candidate_shades: &shades,
        shadows: None,
        ship,
        thermal,
        initial_internal_k,
        initial_grace,
        initial_heat_triggered: false,
        initial_shell_points: 0.0,
        shell_points_cap: 100.0,
        overheat_at_k,
        max_total_salves,
        max_peak_grace,
        max_shell_injuries: 0.0,
        desired_gap_m,
        allow_leap: true,
        min_leap_m: BACKUP_LEAP_MIN_DISTANCE_M,
        escape_cap_reserve_mj: None,
    };
    plan_flight(&req)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atlas::AtlasShade;

    fn starter_ship() -> LeapShipParams {
        LeapShipParams {
            mass_kg: 1_750_000.0,
            agility: 2.1,
            cruise_speed_mps: 77.7,
            leap_speed_mps: 2_078.0,
            cap_mj: 257.2,
            cap_max_mj: 257.2,
            leap_cap_drain_mw: 2.0,
            fuel_units: 750.0,
            leap_fuel_rate_per_s: 0.029,
            brake_decel_mps2: 0.0,
            has_online_leap: true,
            online_boosters: 2,
        }
    }

    #[test]
    fn wait_dominance_matches_brute_force_sweep_on_500_random_label_pairs() {
        let thermal = ThermalModel {
            sunlit_external_k: 672.8,
            ..ThermalModel::default()
        };
        let ship = starter_ship();
        let phys = RoutePhysics::from_models(&thermal, &ship, 500.0, SAFE_PEAK_GRACE, 0.75);

        let mut seed: u64 = 0x5EED_CAFE_1234_5678;
        let mut next_f = || -> f64 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed & 0xFFFF_FFFF) as f64) / (u32::MAX as f64)
        };

        let mut agree = 0usize;
        let mut tested = 0usize;
        for _ in 0..500 {
            let t1 = next_f() * 200.0;
            let t2 = t1 + next_f() * 180.0;
            let l1 = RouteState::new(
                t1,
                30.0 + next_f() * 620.0,
                next_f() * 0.78,
                20.0 + next_f() * 235.0,
            );
            let l2 = RouteState::new(
                t2,
                30.0 + next_f() * 620.0,
                next_f() * 0.78,
                20.0 + next_f() * 235.0,
            );

            let closed_form = phys.wait_dominates(l1, l2, true);
            let dt = t2 - t1;
            let mut brute = false;
            for k in 0..=400 {
                let w = dt * (k as f64) / 400.0;
                if let Some(s) = phys.dwell_in_shade(l1, w)
                    && s.temp_k <= l2.temp_k + 1e-4
                    && s.cap_mj >= l2.cap_mj - 1e-4
                    && s.grace <= l2.grace + 1e-5
                {
                    brute = true;
                    break;
                }
            }
            assert!(
                !closed_form || brute,
                "wait_dominates false positive: l1={l1:?} l2={l2:?}"
            );
            if closed_form == brute {
                agree += 1;
            }
            tested += 1;
        }
        assert!(
            agree >= tested - 3,
            "closed-form wait_dominates agreed on only {agree}/{tested} random pairs"
        );
    }

    #[test]
    fn partial_dwell_spends_grace_above_500k_with_zero_injuries_and_plans_multi_hop() {
        let thermal = ThermalModel {
            sunlit_external_k: 672.8,
            ..ThermalModel::default()
        };
        let ship = starter_ship();
        let mut sys = SystemAtlas::default();
        sys.solar_system_id = 100;
        sys.system_name = "SYS-A".to_owned();
        let pts = [
            [120_000.0, 15_000.0, 0.0],
            [180_000.0, 0.0, 0.0],
            [200_000.0, 10_000.0, 0.0],
            [240_000.0, -10_000.0, 0.0],
        ];
        for (i, p) in pts.iter().enumerate() {
            sys.shades.push(AtlasShade {
                point: *p,
                occluder_ball_id: format!("s{i}"),
                occluder_type_name: "Ingot".to_owned(),
                external_k: 2.7,
                verified_ms: 1_000_000,
                notes: String::new(),
            });
        }
        let plan = plan_optimal_partial_dwell_chain(
            [0.0, 0.0, 0.0],
            [360_000.0, 0.0, 0.0],
            "Goal",
            true,
            &sys,
            &ship,
            &thermal,
            60.0,
            0.0,
            500.0,
            0,
            SAFE_PEAK_GRACE,
            500.0,
        );
        assert!(plan.reachable, "{}", plan.reason);
        assert_eq!(plan.total_salves_needed, 0);
        assert_eq!(plan.expected_shell_injuries, 0.0);
        assert!(plan.survives);
        assert!(
            plan.peak_internal_k > 500.0,
            "optimal 360 km starter route should deliberately spend grace above 500 K, got {:.1} K",
            plan.peak_internal_k
        );
        assert!(plan.peak_grace <= SAFE_PEAK_GRACE + 1e-4);
    }

    #[test]
    fn hot_ship_in_shade_at_grace_095_dwells_before_launching() {
        let thermal = ThermalModel {
            sunlit_external_k: 672.8,
            ..ThermalModel::default()
        };
        let mut ship = starter_ship();
        ship.cap_mj = 90.0;
        let mut sys = SystemAtlas::default();
        sys.solar_system_id = 100;
        sys.system_name = "SYS-A".to_owned();
        let start = [0.0, 0.0, 0.0];
        let goal = [120_000.0, 0.0, 0.0];
        sys.shades.push(AtlasShade {
            point: [500.0, 0.0, 0.0],
            occluder_ball_id: "start-shade".to_owned(),
            occluder_type_name: "Ingot".to_owned(),
            external_k: 2.7,
            verified_ms: 1_000_000,
            notes: String::new(),
        });
        sys.shades.push(AtlasShade {
            point: goal,
            occluder_ball_id: "goal-shade".to_owned(),
            occluder_type_name: "Ingot".to_owned(),
            external_k: 2.7,
            verified_ms: 1_000_000,
            notes: String::new(),
        });

        let plan = plan_optimal_partial_dwell_chain(
            start,
            goal,
            "Goal",
            true,
            &sys,
            &ship,
            &thermal,
            420.0,
            0.95,
            500.0,
            0,
            SAFE_PEAK_GRACE,
            500.0,
        );
        assert!(plan.reachable, "expected start-shade dwell plan: {}", plan.reason);
        assert!(plan.start_dwell_s > 20.0, "got {:.1} s", plan.start_dwell_s);
        assert!(plan.hops[0].peak_grace <= SAFE_PEAK_GRACE + 1e-4);

        let mut no_start_shade = sys.clone();
        no_start_shade.shades.retain(|s| s.occluder_ball_id != "start-shade");
        let plan_sunlit = plan_optimal_partial_dwell_chain(
            start,
            goal,
            "Goal",
            true,
            &no_start_shade,
            &ship,
            &thermal,
            420.0,
            0.95,
            500.0,
            0,
            SAFE_PEAK_GRACE,
            500.0,
        );
        assert!(!plan_sunlit.reachable);
    }

    #[test]
    fn high_temp_star_heat_uses_accelerated_grace_fill_rate() {
        let thermal = ThermalModel {
            sunlit_external_k: 900.0,
            ..ThermalModel::default()
        };
        let ship = starter_ship();
        let phys = RoutePhysics::from_models(&thermal, &ship, 500.0, SAFE_PEAK_GRACE, 0.75);
        // At 800-870 K internal, grace fills faster than the 500-660 K constant 90 s plateau,
        // so 55 s starting at 800 K must exceed SAFE_PEAK_GRACE (0.80) even though 55 / 90 = 0.61.
        let st = RouteState::new(0.0, 800.0, 0.0, ship.cap_mj);
        assert!(
            phys.fly_sunlit_edge(st, 55.0, 0.0, 0.0, 0, true, true).is_none(),
            "accelerated grace fill above 660 K must reject 55 s starting at 800 K"
        );
    }

    /// A wall 200 m thick, 8 km long along y and 2 km high, 1 km sunward of the origin, with the star along x.
    fn beside_a_wall() -> ShadowScene {
        let wall = crate::shapes::OrientedBox {
            center: [-1_000.0, 4_000.0, 0.0],
            axes: [[100.0, 0.0, 0.0], [0.0, 4_000.0, 0.0], [0.0, 0.0, 1_000.0]],
        };
        let hull = crate::shapes::Hull { type_name: "Creche 01".into(), boxes: vec![wall], ..Default::default() };
        ShadowScene::build([0.0; 3], &[([-1.0e11, 0.0, 0.0], 1.0e11)], &[hull])
    }

    fn plan_by_the_wall(start: Vec3, goal: Vec3) -> FlightPlan {
        let scene = beside_a_wall();
        let thermal = ThermalModel { sunlit_external_k: 666.0, ..ThermalModel::default() };
        let ship = LeapShipParams { has_online_leap: false, online_boosters: 0, ..starter_ship() };
        let req = FlightPlanRequest {
            start,
            goal,
            goal_label: "beside the wall",
            goal_in_shade: true,
            start_in_shade: true,
            candidate_shades: &[],
            shadows: Some(&scene),
            ship: &ship,
            thermal: &thermal,
            initial_internal_k: 10.0,
            initial_grace: 0.0,
            initial_heat_triggered: false,
            initial_shell_points: 0.0,
            shell_points_cap: 100.0,
            overheat_at_k: 500.0,
            max_total_salves: 0,
            max_peak_grace: SAFE_PEAK_GRACE,
            max_shell_injuries: 0.0,
            desired_gap_m: 100.0,
            allow_leap: false,
            min_leap_m: BACKUP_LEAP_MIN_DISTANCE_M,
            escape_cap_reserve_mj: Some(0.0),
        };
        plan_flight(&req)
    }

    #[test]
    fn a_flight_in_the_shadow_of_a_wall_heats_the_ship_only_past_its_end() {
        // 12 km on engines, of which the wall shades the first 8.
        let plan = plan_by_the_wall([0.0, 100.0, 0.0], [0.0, 12_100.0, 0.0]);
        assert!(plan.reachable && plan.direct_safe, "{plan:?}");
        assert!(plan.peak_grace < 0.2, "{plan:?}");
        assert_eq!(plan.expected_shell_injuries, 0.0);
        // As far on the sunny side of the wall is too much.
        assert!(!plan_by_the_wall([-3_000.0, 100.0, 0.0], [-3_000.0, 12_100.0, 0.0]).reachable);
    }

    #[test]
    fn a_flight_through_a_wall_gets_no_shade_from_it() {
        // By the line the first 8 km are dark, but they lead through the wall.
        assert!(!plan_by_the_wall([0.0, 100.0, 0.0], [-1_500.0, 12_100.0, 0.0]).reachable);
    }

    #[test]
    fn a_short_flight_through_a_wide_wall_counts_the_way_round_its_edge() {
        // 20 km wide wall, ship 1 km behind it at 400 K, goal 3 km before it (4 km straight).
        let wall = crate::shapes::OrientedBox {
            center: [-1_000.0, 0.0, 0.0],
            axes: [[50.0, 0.0, 0.0], [0.0, 10_000.0, 0.0], [0.0, 0.0, 10_000.0]],
        };
        let hull = crate::shapes::Hull {
            type_name: "Creche 01".into(),
            boxes: vec![wall],
            ..Default::default()
        };
        let scene = ShadowScene::build([0.0; 3], &[([-1.0e11, 0.0, 0.0], 1.0e11)], &[hull]);
        let thermal = ThermalModel { sunlit_external_k: 666.0, ..ThermalModel::default() };
        let ship = LeapShipParams {
            cruise_speed_mps: 61.0,
            has_online_leap: false,
            online_boosters: 0,
            ..starter_ship()
        };
        let req = FlightPlanRequest {
            start: [0.0, 0.0, 0.0],
            goal: [-4_000.0, 0.0, 0.0],
            goal_label: "across wide wall",
            goal_in_shade: false,
            start_in_shade: true,
            candidate_shades: &[],
            shadows: Some(&scene),
            ship: &ship,
            thermal: &thermal,
            initial_internal_k: 400.0,
            initial_grace: 0.0,
            initial_heat_triggered: false,
            initial_shell_points: 0.0,
            shell_points_cap: 100.0,
            overheat_at_k: 500.0,
            max_total_salves: 0,
            max_peak_grace: SAFE_PEAK_GRACE,
            max_shell_injuries: 0.0,
            desired_gap_m: 0.0,
            allow_leap: false,
            min_leap_m: BACKUP_LEAP_MIN_DISTANCE_M,
            escape_cap_reserve_mj: Some(0.0),
        };
        let plan = plan_flight(&req);
        assert!(
            !plan.reachable,
            "4 km straight flight across a 20 km wall must be refused when the way round is ~20.6 km: {plan:?}"
        );

        // By contrast, a small 200 m rock in a 2 km flight adds ~100 m and stays reachable.
        let rock_hull = crate::shapes::Hull {
            type_name: "Asteroid".into(),
            spheres: vec![crate::shapes::Sphere { center: [-1_000.0, 0.0, 0.0], radius: 200.0 }],
            ..Default::default()
        };
        let rock_scene = ShadowScene::build([0.0; 3], &[([-1.0e11, 0.0, 0.0], 1.0e11)], &[rock_hull]);
        let rock_plan = plan_flight(&FlightPlanRequest {
            goal: [-2_000.0, 0.0, 0.0],
            shadows: Some(&rock_scene),
            ..req
        });
        assert!(
            rock_plan.reachable && rock_plan.direct_safe,
            "2 km flight past a 200 m rock must remain reachable: {rock_plan:?}"
        );
    }

    #[test]
    fn dec30_replays_plan_cleanly_within_grace_budget() {
        // Replays of Dec 30 real flight distances/speeds/temperatures (5:15, 6:12, 7:06, 7:24,
        // and 9:37 PM EST): all plan directly within the 72 s Shell grace budget with 0 injuries.
        let sublight = LeapShipParams {
            cruise_speed_mps: 78.0,
            has_online_leap: false,
            online_boosters: 0,
            ..starter_ship()
        };
        let cases: [(&str, f64, f64, f64, bool, &LeapShipParams); 5] = [
            ("5:15 PM 3.2 km shaded departure", 3_200.0, 100.0, 666.0, false, &sublight),
            ("6:12 PM 2.2 km at 451.9 K", 2_208.0, 451.9, 681.0, false, &sublight),
            ("7:06 PM 3.2 km Leap in 666 K", 3_230.0, 460.0, 666.2, true, &starter_ship()),
            ("7:24 PM 5.7 km sublight from shade", 5_700.0, 100.0, 666.0, false, &sublight),
            ("9:37 PM 3.0 km remaining at 450 K", 3_000.0, 450.0, 681.0, false, &sublight),
        ];
        for (label, dist_m, start_k, sun_k, allow_leap, ship) in cases {
            let thermal = ThermalModel {
                sunlit_external_k: sun_k,
                ..ThermalModel::default()
            };
            let req = FlightPlanRequest {
                start: [0.0, 0.0, 0.0],
                goal: [dist_m, 0.0, 0.0],
                goal_label: label,
                goal_in_shade: true,
                start_in_shade: start_k < 200.0,
                candidate_shades: &[],
                shadows: None,
                ship,
                thermal: &thermal,
                initial_internal_k: start_k,
                initial_grace: 0.0,
                initial_heat_triggered: false,
                initial_shell_points: 0.0,
                shell_points_cap: 100.0,
                overheat_at_k: 500.0,
                max_total_salves: 0,
                max_peak_grace: SAFE_PEAK_GRACE,
                max_shell_injuries: 0.0,
                desired_gap_m: 100.0,
                allow_leap,
                min_leap_m: BACKUP_LEAP_MIN_DISTANCE_M,
                escape_cap_reserve_mj: Some(0.0),
            };
            let plan = plan_flight(&req);
            assert!(
                plan.reachable
                    && plan.direct_safe
                    && plan.expected_shell_injuries <= 0.01
                    && plan.peak_grace <= SAFE_PEAK_GRACE + 1e-4,
                "{label}: expected direct 0-injury plan, got {plan:?}"
            );
        }
    }

    #[test]
    fn a_flight_across_a_whole_system_is_planned_within_a_second() {
        const WAY_M: f64 = 1.4e12;
        for has_leap in [true, false] {
            // In a thread of its own, so that a plan that does not end fails the test instead of holding it up.
            let (done, plans) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                let thermal = ThermalModel { sunlit_external_k: 666.0, ..ThermalModel::default() };
                let ship = LeapShipParams { has_online_leap: has_leap, ..starter_ship() };
                let plan = plan_flight(&FlightPlanRequest {
                    start: [0.0; 3],
                    goal: [WAY_M, 0.0, 0.0],
                    goal_label: "far away",
                    goal_in_shade: false,
                    start_in_shade: false,
                    candidate_shades: &[],
                    shadows: None,
                    ship: &ship,
                    thermal: &thermal,
                    initial_internal_k: 300.0,
                    initial_grace: 0.0,
                    initial_heat_triggered: false,
                    initial_shell_points: 0.0,
                    shell_points_cap: 100.0,
                    overheat_at_k: 500.0,
                    max_total_salves: 2,
                    max_peak_grace: SAFE_PEAK_GRACE,
                    max_shell_injuries: f64::INFINITY,
                    desired_gap_m: 100.0,
                    allow_leap: true,
                    min_leap_m: BACKUP_LEAP_MIN_DISTANCE_M,
                    escape_cap_reserve_mj: None,
                });
                let _ = done.send(plan);
            });
            let plan = plans
                .recv_timeout(std::time::Duration::from_secs(1))
                .unwrap_or_else(|_| panic!("no plan within a second, with a Leap: {has_leap}"));
            assert!(!plan.reachable, "{plan:?}");
            // Nearly all of the way goes on the engines, at the heat that the ship settles at.
            let hot_k = 666.0 + ThermalModel::default().flight_offset_k;
            let rate = SafetyCalibration::default().injury_rate_pts_per_s(hot_k, 500.0);
            let expected = WAY_M / starter_ship().cruise_speed_mps * rate;
            assert!((plan.direct_expected_injuries / expected - 1.0).abs() < 1e-3, "{expected}: {plan:?}");
        }
    }

    #[test]
    fn injury_budget_accepts_10_refuses_0_prefers_cheaper_shade_and_checks_survival() {
        let thermal = ThermalModel {
            sunlit_external_k: 673.0,
            ..ThermalModel::default()
        };
        let ship = LeapShipParams {
            leap_speed_mps: 2_110.0,
            cap_mj: 250.0,
            cap_max_mj: 250.0,
            ..starter_ship()
        };
        // 180 km single-tank Leap from warm start (490 K, 0 grace) to shade in 673 K sun:
        // ~90 s flight + cool tail crosses grace 1.0 and forecasts ~8.9 Shell injuries.
        let start = [0.0, 0.0, 0.0];
        let goal = [180_000.0, 0.0, 0.0];
        let make_req = |shades: &'static [Vec3], init_shell: f64, max_inj: f64| FlightPlanRequest {
            start,
            goal,
            goal_label: "destination",
            goal_in_shade: true,
            start_in_shade: true,
            candidate_shades: shades,
            shadows: None,
            ship: &ship,
            thermal: &thermal,
            initial_internal_k: 450.0,
            initial_grace: 0.0,
            initial_heat_triggered: false,
            initial_shell_points: init_shell,
            shell_points_cap: 100.0,
            overheat_at_k: 500.0,
            max_total_salves: 0,
            max_peak_grace: SAFE_PEAK_GRACE,
            max_shell_injuries: max_inj,
            desired_gap_m: 100.0,
            allow_leap: true,
            min_leap_m: BACKUP_LEAP_MIN_DISTANCE_M,
            escape_cap_reserve_mj: Some(20.0),
        };

        // 1) A 230 km Leap starting hot with no shade: direct flight from cold still needs ~150 s
        //    only if >1 tank. Test a true 255 km sunlit gap where even cold start causes ~8-10 inj:
        //    use start_in_shade = false so no pre-cooling can avoid the ~9.5 injuries.
        let mut no_cool_req = make_req(&[], 0.0, 0.0);
        no_cool_req.start_in_shade = false;
        no_cool_req.initial_internal_k = 490.0;
        let refused_0 = plan_flight(&no_cool_req);
        assert!(
            !refused_0.reachable && refused_0.expected_shell_injuries >= 5.0 && refused_0.expected_shell_injuries <= 10.0,
            "0-injury limit must refuse ~8-10 injury route while reporting forecast: {refused_0:?}"
        );

        let mut accept_10_req = no_cool_req;
        accept_10_req.max_shell_injuries = 10.0;
        let ok_10 = plan_flight(&accept_10_req);
        assert!(
            ok_10.reachable && ok_10.survives && ok_10.expected_shell_injuries <= 10.0 && ok_10.expected_shell_injuries >= 5.0,
            "10-injury limit must accept ~8-10 injury route: {ok_10:?}"
        );

        // 2) Unbounded limit (no mission injury cap) still prefers a cheaper 0-injury shade detour.
        const MID_SHADE: [Vec3; 1] = [[90_000.0, 10_000.0, 0.0]];
        let mut detour_req = make_req(&MID_SHADE, 0.0, f64::INFINITY);
        detour_req.start_in_shade = false;
        detour_req.initial_internal_k = 490.0;
        let cheaper = plan_flight(&detour_req);
        assert!(
            cheaper.reachable && cheaper.hops.len() == 2 && cheaper.expected_shell_injuries <= 0.01,
            "unbounded limit must still prefer a 0-injury shade detour over a direct injury leg: {cheaper:?}"
        );

        // 3) Counts expected injuries on top of existing shell_points and refuses when Shell dies.
        let mut fatal_req = make_req(&[], 94.0, f64::INFINITY);
        fatal_req.start_in_shade = false;
        fatal_req.initial_internal_k = 490.0;
        let fatal = plan_flight(&fatal_req);
        assert!(
            !fatal.reachable && fatal.reason.contains("would not survive"),
            "existing 94 + ~8-10 forecast injuries >= 100 cap must refuse as non-survivable: {fatal:?}"
        );

        // 4) Multi-pulse Leap exceeding one 250 MJ tank (459.5 km, like route #13) plans cleanly
        //    with unbounded injury limit and reports expected Shell injuries.
        let mut long_req = make_req(&[], 0.0, f64::INFINITY);
        long_req.goal = [459_500.0, 0.0, 0.0];
        long_req.initial_internal_k = 9.0;
        let long_plan = plan_flight(&long_req);
        assert!(
            long_plan.reachable
                && long_plan.survives
                && long_plan.expected_shell_injuries > 10.0
                && long_plan.expected_shell_injuries < 95.0,
            "459.5 km multi-pulse Leap must plan and survive with unbounded limit: {long_plan:?}"
        );
    }
}

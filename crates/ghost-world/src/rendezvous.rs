//! Closed-loop real-time relative positioning, intercept, and station-keeping against a stationary
//! or moving ship (friend or enemy).
//!
//! [`Rendezvous::order`] takes one projected look at both ships (at the moment the order takes
//! effect, typically 0.2 s after the look) and computes the desired nose heading, heading angular
//! rate, proportional sublight throttle (`0.0..=1.0`), and braking-enveloped Leap state. It keeps
//! no internal state and makes no RPC calls so live missions and closed-loop physics tests run the
//! exact same control law.

use crate::flight::Flyer;
use crate::shapes::{Vec3, add, cross, dot, norm, normalize, scale, sub};

/// Braking safety multiplier on `tau_s` for desired closing speed (`v_close = err / (tau * BRAKE_MARGIN)`).
/// Because exponential drag coasts `v * tau`, a factor > 1.0 guarantees critically damped arrival
/// with zero overshoot.
const BRAKE_MARGIN: f64 = 1.25;
/// Velocity-error correction horizon (s), matching `Circle::order`.
const CORRECT_S: f64 = 1.25;
/// Distance inside `gap_m` (m) before gently pushing back out instead of simply matching velocity.
const BACK_OFF_M: f64 = 8.0;
/// Nose alignment tolerances (rad) to start (~12 deg) and continue (~22 deg) a Leap burst.
const LEAP_START_RAD: f64 = 0.21;
const LEAP_HOLD_RAD: f64 = 0.38;
/// Capacitor lookahead horizons (s) required to start and continue a Leap burst.
const LEAP_START_CAP_S: f64 = 1.0;
const LEAP_HOLD_CAP_S: f64 = 0.5;
/// Minimum cosine alignment (~60 deg) between nose and desired drive before applying forward
/// sublight throttle; below this the ship turns in place at throttle 0 without drifting off line.
const THROTTLE_ALIGN_COS: f64 = 0.5;
/// Clamp on line-of-sight angular rate feed-forward (rad/s) so close-range jitter never spins keys.
const MAX_LOS_TURNS_RAD_S: f64 = 0.5;
/// Extra distance buffer (m) beyond Leap coast distance so Leap releases cleanly into sublight.
const LEAP_COAST_BUFFER_M: f64 = 350.0;

/// Configuration for closing to and matching velocity with a target ship.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rendezvous {
    pub ship: Flyer,
    /// Target surface-to-surface separation (m), e.g. 35 m for a hug cast.
    pub gap_m: f64,
    /// Surface-to-surface separation (m) within which arrival is accepted once relative speed settles.
    pub ready_m: f64,
    /// Relative speed ceiling (m/s) required for arrival / station-keeping completion.
    pub settle_mps: f64,
    /// Capacitor draw of the Leap module (MW).
    pub leap_mw: f64,
    /// Capacitor reserve (MJ) kept untouched by rendezvous Leaps.
    pub keeps_mj: f64,
    /// Control loop period (s), e.g. 0.25 s at 4 Hz.
    pub step_s: f64,
}

/// One projected snapshot of our ship and the target ship at the moment the command takes effect.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RendezvousLook {
    /// Centre-to-centre vector from our ship to the target ship (m).
    pub to_target: Vec3,
    /// Surface-to-surface gap between hulls (m, >= 0).
    pub surface_gap_m: f64,
    /// Our ship's world velocity (m/s).
    pub velocity: Vec3,
    /// Target ship's estimated world velocity (m/s).
    pub target_velocity: Vec3,
    /// Our ship's unit nose direction.
    pub nose: Vec3,
    /// Available capacitor energy (MJ).
    pub charge_mj: f64,
    /// Whether our Leap module is currently active.
    pub leaping: bool,
}

/// Real-time manual flight command until the next look.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RendezvousOrder {
    /// Desired unit heading for `Flyer::keys`, or `None` once arrived / holding at rest.
    pub heading: Option<Vec3>,
    /// Angular velocity vector of the heading (rad/s) for `Flyer::keys` lead compensation.
    pub turns: Vec3,
    /// Proportional sublight throttle in `0.0..=1.0`, quantized in `0.05` steps (`1.0` while Leaping).
    pub throttle: f64,
    /// Whether Leap should be active until the next look.
    pub leap: bool,
    /// True once within `ready_m` with relative velocity within `settle_mps` and Leap off.
    pub arrived: bool,
}

impl Rendezvous {
    /// Computes the next real-time manual flight order from `look`.
    pub fn order(&self, look: &RendezvousLook) -> RendezvousOrder {
        let Flyer { leap_mps, engine_mps, tau_s, drag_aside, .. } = self.ship;
        let tau = tau_s.max(0.5);
        let rel_vel = sub(look.velocity, look.target_velocity);
        let rel_speed = norm(rel_vel);
        let surface_gap = look.surface_gap_m.max(0.0);

        let arrived = !look.leaping && surface_gap <= self.ready_m && rel_speed <= self.settle_mps;
        let target_speed = norm(look.target_velocity);
        if arrived && target_speed < 1.0 && norm(look.velocity) < 1.0 {
            return RendezvousOrder {
                heading: None,
                turns: [0.0; 3],
                throttle: 0.0,
                leap: false,
                arrived: true,
            };
        }

        let centre_m = norm(look.to_target).max(1.0);
        let line = normalize(look.to_target).unwrap_or(look.nose);
        let err_m = surface_gap - self.gap_m;

        // Line-of-sight rotation rate for Flyer::keys feed-forward.
        let raw_omega = scale(cross(line, sub(look.target_velocity, look.velocity)), 1.0 / centre_m);
        let omega_mag = norm(raw_omega);
        let turns = if omega_mag > MAX_LOS_TURNS_RAD_S {
            scale(raw_omega, MAX_LOS_TURNS_RAD_S / omega_mag)
        } else {
            raw_omega
        };

        // Braking-enveloped desired radial closing speed.
        let max_speed = leap_mps.max(engine_mps).max(1.0);
        let v_close = if err_m > 0.0 {
            (err_m / (tau * BRAKE_MARGIN)).min(max_speed)
        } else if err_m < -BACK_OFF_M {
            (err_m / (tau * 1.5)).max(-0.5 * engine_mps.max(1.0))
        } else {
            0.0
        };

        // Passive coast guard: when moving toward a nearly stationary target faster than `v_close`
        // (for instance right after cutting Leap), coast nose-on without whipping 180 deg around
        // whenever passive drag alone will stop the ship short of `gap_m`.
        let rel_closing = dot(rel_vel, line);
        let rel_lateral = norm(sub(rel_vel, scale(line, rel_closing)));
        if !look.leaping
            && err_m > 0.0
            && rel_closing > v_close
            && target_speed < 5.0
            && rel_lateral <= engine_mps.max(15.0) * 0.5
            && rel_closing * tau <= err_m + 20.0
        {
            return RendezvousOrder {
                heading: Some(line),
                turns,
                throttle: 0.0,
                leap: false,
                arrived: false,
            };
        }

        // Drag-compensated PD velocity matching (same inverse-drag law as Circle::order).
        let v_want = add(look.target_velocity, scale(line, v_close));
        let accel = scale(sub(v_want, look.velocity), 1.0 / CORRECT_S);
        let drive = add(scale(look.velocity, drag_aside), scale(accel, tau));
        let ahead = normalize(drive).unwrap_or(line);
        let push_mps = norm(drive) - (drag_aside - 1.0) * dot(look.velocity, ahead);

        // Far-range braking-enveloped Leap gating.
        let cap_s = if look.leaping { LEAP_HOLD_CAP_S } else { LEAP_START_CAP_S };
        let may_leap = leap_mps > engine_mps * 1.5
            && look.charge_mj - self.keeps_mj >= self.leap_mw * cap_s;
        let leap_min_m = (engine_mps * tau * 2.5).max(1_500.0);
        let step_s = self.step_s.max(0.05);
        let k = (-step_s / tau).exp();
        let v_along_after = leap_mps + (dot(look.velocity, look.nose) - leap_mps) * k;
        let closing_after = (v_along_after * dot(look.nose, line) - dot(look.target_velocity, line)).max(0.0);
        let coast_after_leap_m = closing_after * (tau * 1.15 + step_s);
        let within_rad = if look.leaping { LEAP_HOLD_RAD } else { LEAP_START_RAD };
        let leap = may_leap
            && err_m > leap_min_m
            && err_m > coast_after_leap_m + LEAP_COAST_BUFFER_M
            && push_mps > engine_mps * 1.5
            && dot(ahead, look.nose) > within_rad.cos();

        let throttle = if leap {
            1.0
        } else if engine_mps > 0.0 && push_mps > 1.0 {
            let align = dot(ahead, look.nose);
            if align > THROTTLE_ALIGN_COS {
                let raw = (push_mps * align / engine_mps).clamp(0.0, 1.0);
                (raw * 20.0).round() / 20.0
            } else {
                0.0
            }
        } else {
            0.0
        };

        let heading = if push_mps > 1.0 {
            Some(ahead)
        } else if err_m > 0.0 {
            Some(line)
        } else {
            None
        };

        RendezvousOrder { heading, turns, throttle, leap, arrived }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flight::{Held, Keys, Moving};

    const SHIP: Flyer = Flyer {
        leap_mps: 3_500.0,
        engine_mps: 45.0,
        tau_s: 4.6,
        drag_aside: 1.5,
        turns_rad_s: 1.59,
        turn_lag_s: 2.3,
    };

    const RADIUS_SUM_M: f64 = 50.0;

    fn simulate(
        start_at: Vec3,
        start_nose: Vec3,
        target_start: Vec3,
        target_vel: impl Fn(f64) -> Vec3,
        max_s: f64,
        stop_on_arrive: bool,
    ) -> (bool, f64, f64, f64, usize) {
        let ctrl = Rendezvous {
            ship: SHIP,
            gap_m: 35.0,
            ready_m: 50.0,
            settle_mps: 10.0,
            leap_mw: 2.0,
            keeps_mj: 10.0,
            step_s: 0.25,
        };
        let mut ship = Moving { at: start_at, velocity: [0.0; 3], nose: start_nose, up: crate::flight::UP, turns: [0.0; 2] };
        let mut held = Held::default();
        let mut throttle = 0.0;
        let mut charge_mj = 250.0;
        let mut target_pos = target_start;
        let mut min_surface_m = f64::INFINITY;
        let mut leap_ticks = 0usize;
        let mut arrived = false;
        let mut t = 0.0_f64;
        let dt = 0.25;
        let lag = 0.2;

        while t < max_s {
            let tv = target_vel(t);
            let then = SHIP.flies_at(&ship, &held, throttle, lag);
            let target_then = add(target_pos, scale(tv, lag));
            let to_target = sub(target_then, then.at);
            let surface_gap_m = (norm(to_target) - RADIUS_SUM_M).max(0.0);
            let order = ctrl.order(&RendezvousLook {
                to_target,
                surface_gap_m,
                velocity: then.velocity,
                target_velocity: tv,
                nose: then.nose,
                charge_mj,
                leaping: held.leap,
            });
            if order.arrived {
                arrived = true;
                if stop_on_arrive {
                    break;
                }
            }
            let keys = order
                .heading
                .map_or(Keys::default(), |h| SHIP.keys(&then, h, order.turns, order.leap, dt));
            // Advance lag under previous controls, then remaining (dt - lag) under new controls.
            ship = then;
            target_pos = target_then;
            held = Held { keys, leap: order.leap, engines: order.throttle > 0.0, strafe: [0.0; 3] };
            throttle = order.throttle;
            if held.leap {
                leap_ticks += 1;
                charge_mj = (charge_mj - 2.0 * dt).max(0.0);
            } else {
                charge_mj = (charge_mj + 2.0 * dt).min(250.0);
            }
            let rem = dt - lag;
            ship = SHIP.flies_at(&ship, &held, throttle, rem);
            target_pos = add(target_pos, scale(tv, rem));
            let surf = (norm(sub(target_pos, ship.at)) - RADIUS_SUM_M).max(0.0);
            min_surface_m = min_surface_m.min(surf);
            t += dt;
        }
        let final_surf = (norm(sub(target_pos, ship.at)) - RADIUS_SUM_M).max(0.0);
        let final_rel = norm(sub(ship.velocity, target_vel(t)));
        (arrived, final_surf, final_rel, min_surface_m, leap_ticks)
    }

    #[test]
    fn closes_from_40km_with_leap_and_settles_at_hug_gap_without_overshoot() {
        let (arrived, final_surf, final_rel, min_surf, leaps) = simulate(
            [0.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0], // starts facing opposite the partner
            [40_000.0, 1_500.0, -800.0],
            |_| [0.0; 3],
            120.0,
            true,
        );
        assert!(arrived, "must arrive within 120s: final_surf={final_surf:.1} m, rel={final_rel:.1} m/s");
        assert!(leaps >= 2, "must use Leap from 40 km (leaps={leaps})");
        assert!(final_surf <= 55.0 && min_surf >= 10.0, "final={final_surf:.1}, min={min_surf:.1}");
        assert!(final_rel <= 12.0, "final_rel={final_rel:.1}");
    }

    #[test]
    fn closes_from_800m_sublight_with_zero_overshoot() {
        let (arrived, final_surf, final_rel, min_surf, leaps) = simulate(
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [800.0, 0.0, 0.0],
            |_| [0.0; 3],
            60.0,
            true,
        );
        assert!(arrived, "final_surf={final_surf:.1}, rel={final_rel:.1}");
        assert_eq!(leaps, 0, "800 m must stay sublight");
        assert!(final_surf <= 55.0 && min_surf >= 15.0, "final={final_surf:.1}, min={min_surf:.1}");
    }

    #[test]
    fn intercepts_and_station_keeps_beside_moving_ship() {
        let (arrived, final_surf, final_rel, min_surf, _) = simulate(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1_200.0, 300.0, 0.0],
            |_| [0.0, 28.0, 12.0],
            120.0,
            false,
        );
        assert!(arrived, "must intercept moving ship");
        assert!(final_surf <= 60.0, "must hold close station: final_surf={final_surf:.1} m");
        assert!(final_rel <= 8.0, "must match target velocity: final_rel={final_rel:.1} m/s");
        assert!(min_surf >= 5.0, "must not collide: min_surf={min_surf:.1} m");
    }

    #[test]
    fn tracks_unpredictable_turning_target() {
        // Target ship is even more agile (tau = 3.5 s) and changes heading unpredictably every 12 s.
        let mut target_vel = [0.0, 25.0, 0.0];
        let mut last_t = 0.0_f64;
        let ctrl = Rendezvous {
            ship: SHIP,
            gap_m: 35.0,
            ready_m: 50.0,
            settle_mps: 10.0,
            leap_mw: 2.0,
            keeps_mj: 10.0,
            step_s: 0.25,
        };
        let mut ship = Moving { at: [0.0; 3], velocity: [0.0; 3], nose: [1.0, 0.0, 0.0], up: crate::flight::UP, turns: [0.0; 2] };
        let mut held = Held::default();
        let mut throttle = 0.0;
        let mut target_pos = [900.0, 0.0, 0.0];
        let mut min_surf = f64::INFINITY;
        let mut arrived = false;
        let mut max_surf_after_catch = 0.0_f64;
        let mut t = 0.0_f64;
        let dt = 0.25;
        let lag = 0.2;
        while t < 120.0 {
            let phase = (t / 12.0).floor() as i64 % 3;
            let want = match phase {
                0 => [0.0, 25.0, 0.0],
                1 => [0.0, 0.0, 25.0],
                _ => [0.0, -18.0, 18.0],
            };
            let k = (-(t - last_t).max(0.0) / 3.5).exp();
            target_vel = add(want, scale(sub(target_vel, want), k));
            last_t = t;

            let then = SHIP.flies_at(&ship, &held, throttle, lag);
            let target_then = add(target_pos, scale(target_vel, lag));
            let to_target = sub(target_then, then.at);
            let surface_gap_m = (norm(to_target) - RADIUS_SUM_M).max(0.0);
            let order = ctrl.order(&RendezvousLook {
                to_target,
                surface_gap_m,
                velocity: then.velocity,
                target_velocity: target_vel,
                nose: then.nose,
                charge_mj: 250.0,
                leaping: held.leap,
            });
            if order.arrived {
                arrived = true;
            }
            held.keys = order
                .heading
                .map(|h| SHIP.keys(&then, h, order.turns, held.leap, dt))
                .unwrap_or_default();
            held.leap = order.leap;
            held.engines = order.throttle > 0.0;
            throttle = order.throttle;

            ship = SHIP.flies_at(&ship, &held, throttle, dt);
            target_pos = add(target_pos, scale(target_vel, dt));
            t += dt;
            let surf = (norm(sub(target_pos, ship.at)) - RADIUS_SUM_M).max(0.0);
            min_surf = min_surf.min(surf);
            if arrived {
                max_surf_after_catch = max_surf_after_catch.max(surf);
            }
        }
        let final_surf = (norm(sub(target_pos, ship.at)) - RADIUS_SUM_M).max(0.0);
        let final_rel = norm(sub(ship.velocity, target_vel));
        assert!(arrived, "must catch weaving ship");
        assert!(final_surf <= 65.0, "must stay near turning target: final_surf={final_surf:.1} m");
        assert!(max_surf_after_catch <= 120.0, "must not lose turning target: max={max_surf_after_catch:.1} m");
        assert!(final_rel <= 12.0, "final_rel={final_rel:.1} m/s");
        assert!(min_surf >= 5.0, "must not collide: min_surf={min_surf:.1} m");
    }
}

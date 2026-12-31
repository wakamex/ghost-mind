//! Always-on ballistic projectile dodging overlay (`P0:dodge`).
//!
//! Runs across all daemon states (at rest, mining, travelling, in a mission, and during escapes;
//! active duels already run the shared `evade_incoming_slugs` helper at 4 Hz inside `helm.rs`):
//! 1. Reactive slug evasion: whenever observer sightings report one or more incoming non-feral
//!    projectiles threatening our coasting path, jinks perpendicular (using Leap if aligned and
//!    needed, else sublight engine) and hands control right back once the slugs pass.
//! 2. Random drunk-walk weave: while moving within reach of a player armed with ballistic
//!    projectiles (such as Railguns) and beyond our hull's +/-45 deg dodge cutoff, weaves along
//!    randomized +/-45 deg headings at irregular 2.0 to 4.5 s intervals without waiting for a shot
//!    report, keeping ~71% forward progress.
//!
//! Safety limits: never lowers a raised Displacement Shield, skips dodging when a cast will land
//! before the slug arrives, avoids steering into nearby occluders, stays conservative when shaded
//! in a hot system, and skips un-dodgeable too-close slugs without disrupting running work.

use crate::safety::{NearbyShipSummary, SafetyLimits, SafetySnapshot};
use crate::sightings::ActiveSlugMeta;
use ghost_world::flight::{DodgeProfile, Flyer, dodge_displacement_m};
use ghost_world::safety_filter::{LiveOccluder, WorldState, is_inside_hollow};
use ghost_world::shapes::{Vec3, add, cross, dot, norm, normalize, scale, sub};
use ghost_world::steer::{IncomingSlug, SLUG_EVADE_MARGIN_M, evade_incoming_slugs};
use serde_json::{Value, json};
use std::f64::consts::{FRAC_PI_4, PI};

/// Grace period (ms) past projected slug arrival before recording dodge miss/hit outcome.
const OUTCOME_GRACE_MS: u64 = 500;
/// Minimum randomized weave leg duration (ms).
const WEAVE_MIN_MS: u64 = 2_000;
/// Maximum randomized weave leg duration (ms).
const WEAVE_MAX_MS: u64 = 4_500;
/// Lookahead distance (m) for verifying an evade/weave heading clears nearby occluders.
const ROCK_CHECK_LOOKAHEAD_M: f64 = 1_500.0;
/// Extra safety clearance (m) around occluder radius when checking dodge headings.
const ROCK_CLEARANCE_M: f64 = 350.0;
/// Minimum capacitor (MJ) required before the overlay requests a reactive Leap pulse.
const DODGE_LEAP_MIN_CAP_MJ: f64 = ghost_world::cast::ESCAPE_LEAP_MIN_CAP_MJ;
/// Distance (m) ahead of the ship to place the `fly_to` evade/weave target point.
const DODGE_WAYPOINT_M: f64 = 4_000.0;
/// Minimum ship speed (m/s) for the passive beyond-cutoff drunk-walk weave to engage.
const WEAVE_MIN_SPEED_MPS: f64 = ghost_world::ship_log::MOVING_MPS;

/// Flight order produced by [`DodgeOverlay::evaluate`].
#[derive(Debug, Clone, PartialEq)]
pub struct DodgeOrder {
    pub point: Vec3,
    pub activate_leap: bool,
    pub go_around: bool,
    pub mode: &'static str,
    pub reason: String,
}

#[derive(Debug, Clone)]
struct PendingDodge {
    shooter: String,
    shooter_label: String,
    fired_ms: u64,
    arrives_pc_ms: u64,
    distance_m: f64,
    hull_damage_before: f64,
    start_pos: Vec3,
    used_leap: bool,
    mode: &'static str,
}

/// Persistent per-session state for the always-on projectile dodging overlay.
#[derive(Debug, Default)]
pub struct DodgeOverlay {
    pending: Vec<PendingDodge>,
    rng: u64,
    weave_dir: Option<Vec3>,
    weave_until_ms: u64,
    weave_active: bool,
}

impl DodgeOverlay {
    pub fn new(seed: u64) -> Self {
        Self {
            rng: if seed == 0 { 0x9e37_79b9_7f4a_7c15 } else { seed },
            ..Self::default()
        }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = if self.rng == 0 { 0x9e37_79b9_7f4a_7c15 } else { self.rng };
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng = x;
        x
    }

    fn next_unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
    }

    /// Clears any active preventive weave state (used when higher-priority work such as heat
    /// escape, shade seeking, or raising the Displacement Shield takes precedence).
    pub fn clear_weave(&mut self) {
        self.weave_active = false;
        self.weave_dir = None;
    }

    /// Whether the overlay currently tracks any in-flight dodged slugs or an active weave
    /// (used by the daemon loop to tighten tick cadence to 250 ms while projectiles are in flight).
    pub fn wants_fast_tick(&self, snap: &SafetySnapshot, limits: &SafetyLimits) -> bool {
        if !self.pending.is_empty() || self.weave_active {
            return true;
        }
        snap.all_players.iter().any(|p| {
            !p.friend
                && !p.empty_hull
                && !p.is_shielded_non_aggressor()
                && limits
                    .arms
                    .projectile_weapon(p)
                    .is_some_and(|(range_m, _)| p.distance_m <= range_m)
        })
    }

    /// Emits completed `slug_dodge` telemetry records once tracked slugs pass their arrival time.
    pub fn drain_outcomes(&mut self, snap: &SafetySnapshot, now_ms: u64) -> Vec<Value> {
        let mut out = Vec::new();
        let mut keep = Vec::with_capacity(self.pending.len());
        for item in self.pending.drain(..) {
            if now_ms < item.arrives_pc_ms.saturating_add(OUTCOME_GRACE_MS) {
                keep.push(item);
                continue;
            }
            let missed = snap.hull_damage <= item.hull_damage_before + 0.5;
            let displacement_m = snap
                .position
                .map_or(0.0, |pos| norm(sub(pos, item.start_pos)));
            out.push(json!({
                "shooter": item.shooter_label,
                "shooter_ball_id": item.shooter,
                "distance_m": (item.distance_m * 10.0).round() / 10.0,
                "mode": item.mode,
                "used_leap": item.used_leap,
                "missed": missed,
                "displacement_m": (displacement_m * 10.0).round() / 10.0,
                "fired_ms": item.fired_ms,
            }));
        }
        self.pending = keep;
        out
    }

    /// Evaluates both reactive slug evasion and beyond-cutoff random drunk-walk weaving for this tick.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate(
        &mut self,
        snap: &SafetySnapshot,
        ws: &WorldState,
        limits: &SafetyLimits,
        now_ms: u64,
        shielded: bool,
        cloaked: bool,
        fight_helm_active: bool,
    ) -> Option<DodgeOrder> {
        if !snap.in_space
            || ws.docked
            || cloaked
            || shielded
            || snap.cannot_move()
            || fight_helm_active
        {
            self.weave_active = false;
            return None;
        }
        let pos = snap.position?;
        let profile = snap.dodge_profile().unwrap_or(DodgeProfile {
            max_speed_mps: snap
                .max_speed
                .filter(|&v| v.is_finite() && v > 5.0 && v < 500.0)
                .unwrap_or(80.0),
            tau_s: 4.5,
            radius_m: snap.ship_radius_m.unwrap_or(28.0),
            speed_mps: snap.speed,
            held_still: false,
        });

        // 1. Reactive slug evasion from observer sightings (non-feral projectiles only).
        if let Some(sightings) = &limits.sightings {
            let active: Vec<ActiveSlugMeta> = sightings
                .active_slug_meta(pos, now_ms as f64, snap.ship_ball_id.as_deref())
                .into_iter()
                .filter(|m| !m.raider && !snap.npcs.iter().any(|n| n.ball_id == m.shooter))
                .collect();
            if let Some(order) = self.evaluate_reactive(snap, ws, limits, pos, profile, now_ms, &active) {
                self.weave_active = false;
                return Some(order);
            }
        }

        // 2. Random drunk-walk +/-45 deg weave beyond hull cutoff when moving inside a Railgun's reach.
        // Getting out of hot sunlight or cooling down from overheat grace always beats a preventive weave
        // (reactive dodging of an actual reported shot above still runs normally).
        let hot_or_sunlit = snap.is_at_sunlit_overheat_margin(limits)
            || snap.heat_grace > 0.0
            || snap.heat_triggered
            || (!snap.is_shaded(limits.sunlit_k)
                && (snap.external_k >= 350.0
                    || snap.internal_k
                        >= (snap.overheat_at_k - limits.overheat_margin_k - 50.0).max(350.0)));
        if !ws.leaping
            && !ws.cast_plotted
            && !hot_or_sunlit
            && snap.speed >= WEAVE_MIN_SPEED_MPS
            && let Some(order) = self.evaluate_weave(snap, ws, limits, pos, profile, now_ms)
        {
            self.weave_active = true;
            return Some(order);
        }

        self.weave_active = false;
        self.weave_dir = None;
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_reactive(
        &mut self,
        snap: &SafetySnapshot,
        ws: &WorldState,
        limits: &SafetyLimits,
        pos: Vec3,
        profile: DodgeProfile,
        now_ms: u64,
        active: &[ActiveSlugMeta],
    ) -> Option<DodgeOrder> {
        if active.is_empty() {
            return None;
        }
        // Let an active cast complete rather than interrupting it (cast execution runs its own
        // break-off check when an attacker can kill the ship before departure).
        if ws.cast_plotted {
            return None;
        }

        let leap_mps = snap.leap_out_mps.map(|v| v * (6_500.0 / 4_000.0)).unwrap_or(0.0);
        let flyer = Flyer {
            leap_mps,
            engine_mps: profile.max_speed_mps,
            tau_s: profile.tau_s,
            drag_aside: ghost_world::flight::DRAG_ASIDE,
            turns_rad_s: 1.5,
            turn_lag_s: 2.0,
        };
        let nose = normalize(snap.velocity).unwrap_or([1.0, 0.0, 0.0]);
        let side = normalize(cross(nose, [0.0, 1.0, 0.0])).unwrap_or([0.0, 0.0, 1.0]);
        let slugs: Vec<IncomingSlug> = active.iter().map(|m| m.slug).collect();
        let may_leap = ws.ship_params.has_online_leap
            && ws.cap_mj >= DODGE_LEAP_MIN_CAP_MJ
            && !ws.cast_plotted;

        let evade = evade_incoming_slugs(&flyer, snap.velocity, nose, side, &slugs, may_leap)?;
        let raw_dir = evade.heading?;

        // Check whether the earliest threatening slug is physically dodgeable in the time left.
        let earliest = active
            .iter()
            .min_by(|a, b| a.slug.left_s.total_cmp(&b.slug.left_s))?;
        let along = normalize(earliest.slug.velocity)?;
        let current_miss_m = coasting_miss_m(snap.velocity, profile.tau_s, &earliest.slug);
        if !evade.leap {
            let dv = if profile.is_moving() {
                std::f64::consts::SQRT_2 * profile.max_speed_mps
            } else {
                profile.max_speed_mps
            };
            let max_shift = dodge_displacement_m(dv, profile.tau_s, earliest.slug.left_s);
            let tol = earliest.slug.tolerance_m.max(profile.radius_m + 25.0);
            if current_miss_m < tol && current_miss_m + max_shift < tol * 0.85 {
                // Too close to clear without Leap: do not disrupt running work for a lost shot.
                return None;
            }
        }

        // Choose the safest perpendicular variant that clears nearby rocks and respects shade.
        let dir = pick_safe_perpendicular(
            pos,
            raw_dir,
            along,
            &ws.occluders,
            snap.is_shaded(limits.sunlit_k) && ws.sunlit_external_k >= 350.0,
            ws.sun_pos,
        )?;

        // Track outcome for each active threatening shooter.
        for item in active {
            let fired_u64 = item.fired_ms.round().max(0.0) as u64;
            let already = self
                .pending
                .iter()
                .any(|p| p.shooter == item.shooter && p.fired_ms == fired_u64);
            if !already {
                let shooter_label = snap
                    .all_players
                    .iter()
                    .find(|p| p.ball_id == item.shooter)
                    .map(|p| p.label().to_owned())
                    .unwrap_or_else(|| item.shooter.clone());
                let distance_m = snap
                    .all_players
                    .iter()
                    .find(|p| p.ball_id == item.shooter)
                    .map(|p| p.distance_m)
                    .unwrap_or_else(|| norm(sub(item.origin, pos)));
                self.pending.push(PendingDodge {
                    shooter: item.shooter.clone(),
                    shooter_label,
                    fired_ms: fired_u64,
                    arrives_pc_ms: item.arrives_pc_ms.round().max(now_ms as f64) as u64,
                    distance_m,
                    hull_damage_before: snap.hull_damage,
                    start_pos: pos,
                    used_leap: evade.leap,
                    mode: "reactive",
                });
            }
        }

        let shooter_name = snap
            .all_players
            .iter()
            .find(|p| p.ball_id == earliest.shooter)
            .map(|p| p.label().to_owned())
            .unwrap_or_else(|| earliest.shooter.clone());
        let dist_km = norm(sub(earliest.origin, pos)) / 1_000.0;
        let reason = format!(
            "reactive dodge from {} ({:.1} km, {:.1} s left, {} slug(s))",
            shooter_name,
            dist_km,
            earliest.slug.left_s,
            active.len()
        );
        Some(DodgeOrder {
            point: add(pos, scale(dir, DODGE_WAYPOINT_M)),
            activate_leap: evade.leap,
            go_around: !evade.leap,
            mode: "reactive",
            reason,
        })
    }

    fn evaluate_weave(
        &mut self,
        snap: &SafetySnapshot,
        ws: &WorldState,
        limits: &SafetyLimits,
        pos: Vec3,
        profile: DodgeProfile,
        now_ms: u64,
    ) -> Option<DodgeOrder> {
        let threat: Option<(&NearbyShipSummary, f64)> = snap
            .all_players
            .iter()
            .filter(|p| !p.friend && !p.empty_hull && !p.is_shielded_non_aggressor())
            .filter_map(|p| {
                let (range_m, slug_mps) = limits.arms.projectile_weapon(p)?;
                let cutoff_m = profile.cutoff_m(slug_mps)?;
                (p.distance_m <= range_m && p.distance_m >= cutoff_m).then_some((p, cutoff_m))
            })
            .min_by(|a, b| a.0.distance_m.total_cmp(&b.0.distance_m));
        let (shooter, cutoff_m) = threat?;
        let fwd = normalize(snap.velocity)?;

        if now_ms >= self.weave_until_ms || self.weave_dir.is_none() {
            let basis_a = normalize(cross(fwd, [0.0, 1.0, 0.0]))
                .or_else(|| normalize(cross(fwd, [1.0, 0.0, 0.0])))?;
            let basis_b = normalize(cross(fwd, basis_a))?;
            let azimuth = self.next_unit() * 2.0 * PI;
            let (s, c) = azimuth.sin_cos();
            let lateral = add(scale(basis_a, c), scale(basis_b, s));
            let (sin45, cos45) = FRAC_PI_4.sin_cos();
            let cand_pos = normalize(add(scale(fwd, cos45), scale(lateral, sin45)))?;
            let cand_neg = normalize(add(scale(fwd, cos45), scale(lateral, -sin45)))?;
            let chosen = if heading_clears_rocks(pos, cand_pos, &ws.occluders) {
                cand_pos
            } else if heading_clears_rocks(pos, cand_neg, &ws.occluders) {
                cand_neg
            } else {
                return None;
            };
            let span_ms = WEAVE_MAX_MS - WEAVE_MIN_MS;
            let dur_ms = WEAVE_MIN_MS + (self.next_unit() * span_ms as f64).round() as u64;
            self.weave_dir = Some(chosen);
            self.weave_until_ms = now_ms.saturating_add(dur_ms);
        }

        let dir = self.weave_dir?;
        if !heading_clears_rocks(pos, dir, &ws.occluders) {
            self.weave_dir = None;
            return None;
        }
        Some(DodgeOrder {
            point: add(pos, scale(dir, DODGE_WAYPOINT_M)),
            activate_leap: false,
            go_around: true,
            mode: "weave",
            reason: format!(
                "random +/-45 deg weave beyond {:.1} km cutoff against {} ({:.1} km)",
                cutoff_m / 1_000.0,
                shooter.label(),
                shooter.distance_m / 1_000.0
            ),
        })
    }
}

fn coasting_miss_m(velocity: Vec3, tau_s: f64, slug: &IncomingSlug) -> f64 {
    let t = slug.left_s.max(0.0);
    let coast_s = if tau_s > 1e-6 {
        tau_s * (1.0 - (-t / tau_s).exp())
    } else {
        t
    };
    let my_pos = scale(velocity, coast_s);
    let slug_pos = add(slug.to_slug, scale(slug.velocity, t));
    norm(sub(my_pos, slug_pos))
}

fn heading_clears_rocks(pos: Vec3, dir: Vec3, occluders: &[LiveOccluder]) -> bool {
    for rock in occluders {
        let to_rock = sub(rock.pos, pos);
        if is_inside_hollow(pos, rock.pos, rock.radius_m) {
            continue;
        }
        let proj = dot(to_rock, dir);
        if proj <= 0.0 || proj > ROCK_CHECK_LOOKAHEAD_M + rock.radius_m {
            continue;
        }
        let closest = add(pos, scale(dir, proj));
        let clearance = norm(sub(rock.pos, closest));
        if clearance < rock.radius_m + ROCK_CLEARANCE_M {
            return false;
        }
    }
    true
}

fn pick_safe_perpendicular(
    pos: Vec3,
    preferred: Vec3,
    along: Vec3,
    occluders: &[LiveOccluder],
    stay_shaded: bool,
    sun_pos: Vec3,
) -> Option<Vec3> {
    let p1 = normalize(sub(preferred, scale(along, dot(preferred, along))))?;
    let p2 = normalize(cross(along, p1))?;
    let candidates = [p1, scale(p1, -1.0), p2, scale(p2, -1.0)];
    let sun_dir = normalize(sub(sun_pos, pos)).unwrap_or([0.0, 0.0, 0.0]);
    candidates
        .into_iter()
        .filter(|&dir| heading_clears_rocks(pos, dir, occluders))
        .max_by(|&a, &b| {
            let score = |dir: Vec3| {
                let mut s = dot(dir, p1);
                if stay_shaded {
                    // Prefer staying away from the sunlit direction when currently in shade.
                    s -= 0.5 * dot(dir, sun_dir);
                }
                s
            };
            score(a).total_cmp(&score(b))
        })
}

/// Checks if a non-feral sighting trajectory passes close to `ship_pos` (within hit tolerance + evade margin).
#[allow(dead_code)]
pub fn slug_threatens_point(ship_pos: Vec3, start: Vec3, vel: Vec3, flight_s: f64, tol_m: f64) -> Option<f64> {
    let v2 = dot(vel, vel);
    if !v2.is_finite() || v2 <= 1.0 || flight_s <= 0.0 {
        return None;
    }
    let t = (dot(sub(ship_pos, start), vel) / v2).clamp(0.0, flight_s);
    let closest = add(start, scale(vel, t));
    let miss_m = norm(sub(ship_pos, closest));
    (miss_m <= tol_m + SLUG_EVADE_MARGIN_M).then_some(miss_m)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::leap_game::LeapGame;
    use crate::safety::read_safety_snapshot;
    use crate::sightings::Sightings;
    use ghost_world::flight::{Held, Moving};
    use std::io::Write;
    use std::path::PathBuf;

    fn temp_sightings(tag: &str, lines: &[String]) -> (PathBuf, std::sync::Arc<Sightings>) {
        let path = std::env::temp_dir().join(format!("gmind_dodge_{tag}_{}.ndjson", std::process::id()));
        let mut f = std::fs::File::create(&path).unwrap();
        for line in lines {
            writeln!(f, "{line}").unwrap();
        }
        let s = Sightings::of(std::slice::from_ref(&path)).unwrap();
        (path, s)
    }

    fn railgun_arms() -> std::sync::Arc<crate::group_fire::Arms> {
        let json = r#"{
            "pilots": {"Sniper": {"Railgun": 4}},
            "weapons": {
                "Railgun": {"range_m": 45000, "speed_mps": 8000, "damage_by_s": [600,600,600,600,1200,1200,1200,1200,1800,1800,1800,1800,2400]}
            }
        }"#;
        std::sync::Arc::new(serde_json::from_str(json).unwrap())
    }

    #[tokio::test(start_paused = true)]
    async fn reactive_overlay_dodges_incoming_slug_respects_shield_cast_rock_and_logs_outcome() {
        let now = crate::daemon::now_ms();
        let line = format!(
            r#"{{"at_ms": {now}, "ship": "Sniper", "shot": {{"fired_ms": {now}, "arrives_ms": {}, "from": [0.0, 0.0, 0.0], "to": [36000.0, 0.0, 0.0], "tolerance_m": 53.0}}, "shot_at_us": {{"fired_ms": {now}, "arrives_ms": {}}}}}"#,
            now + 4_500,
            now + 4_500
        );
        let (path, sightings) = temp_sightings("reactive", &[line]);
        let mut game = LeapGame::new([36_000.0, 0.0, 0.0], [500_000.0, 0.0, 0.0], 0.0);
        game.players = vec![("Sniper", [0.0, 0.0, 0.0], [0.0; 3])];
        let limits = SafetyLimits {
            sightings: Some(sightings),
            arms: railgun_arms(),
            ..SafetyLimits::default()
        };
        let mut snap = read_safety_snapshot(&mut game, &limits).await.unwrap();
        snap.sublight_max_mps = Some(100.0);
        snap.tau_s = Some(4.0);
        snap.ship_radius_m = Some(28.0);
        let ws = WorldState {
            pos: [36_000.0, 0.0, 0.0],
            cap_mj: 200.0,
            ..WorldState::default()
        };

        let mut overlay = DodgeOverlay::new(42);
        // Raised shield stays up (never dodges).
        assert!(overlay.evaluate(&snap, &ws, &limits, now + 100, true, false, false).is_none());
        // Active cast is not interrupted.
        let cast_ws = WorldState { cast_plotted: true, ..ws.clone() };
        assert!(overlay.evaluate(&snap, &cast_ws, &limits, now + 100, false, false, false).is_none());

        // Normal flight / rest: triggers reactive perpendicular dodge.
        let order = overlay
            .evaluate(&snap, &ws, &limits, now + 100, false, false, false)
            .expect("must dodge incoming 36 km Railgun slug");
        assert_eq!(order.mode, "reactive");
        let delta = sub(order.point, [36_000.0, 0.0, 0.0]);
        assert!(delta[0].abs() < 50.0, "must dodge perpendicular to +X slug line: {delta:?}");

        // After arrival with unchanged hull damage, logs slug_dodge missed: true.
        snap.position = Some([36_000.0, 0.0, 180.0]);
        let outcomes = overlay.drain_outcomes(&snap, now + 5_100);
        assert_eq!(outcomes.len(), 1);
        assert_eq!(outcomes[0]["missed"], json!(true));
        assert_eq!(outcomes[0]["shooter"], json!("Sniper"));
        assert_eq!(outcomes[0]["mode"], json!("reactive"));
        let _ = std::fs::remove_file(&path);
    }

    #[tokio::test(start_paused = true)]
    async fn beyond_cutoff_moving_ship_weaves_randomly_without_shot_report_and_skips_inside_cutoff() {
        let mut game = LeapGame::new([36_000.0, 0.0, 0.0], [500_000.0, 0.0, 0.0], 0.0);
        game.players = vec![("Sniper", [0.0, 0.0, 0.0], [0.0; 3])];
        let limits = SafetyLimits { arms: railgun_arms(), ..SafetyLimits::default() };
        let mut snap = read_safety_snapshot(&mut game, &limits).await.unwrap();
        snap.sublight_max_mps = Some(100.0);
        snap.tau_s = Some(4.0);
        snap.ship_radius_m = Some(28.0);
        snap.velocity = [0.0, 0.0, 95.0];
        snap.speed = 95.0;
        let ws = WorldState { pos: [36_000.0, 0.0, 0.0], ..WorldState::default() };
        let mut overlay = DodgeOverlay::new(1337);

        // Moving beyond 14.9 km cutoff -> weaves randomly along +/-45 deg off travel vector.
        let o1 = overlay
            .evaluate(&snap, &ws, &limits, 10_000, false, false, false)
            .expect("moving ship at 36 km must weave");
        assert_eq!(o1.mode, "weave");
        let dir1 = normalize(sub(o1.point, [36_000.0, 0.0, 0.0])).unwrap();
        assert!((dir1[2] - FRAC_PI_4.cos()).abs() < 0.05, "must keep ~71% forward progress: {dir1:?}");

        // Next random leg after expiry picks a different heading.
        let o2 = overlay
            .evaluate(&snap, &ws, &limits, 20_000, false, false, false)
            .expect("weave continues on next random leg");
        let dir2 = normalize(sub(o2.point, [36_000.0, 0.0, 0.0])).unwrap();
        assert!(norm(sub(dir1, dir2)) > 0.05, "random weave must change direction: {dir1:?} vs {dir2:?}");

        // Inside 14.9 km cutoff -> passive weave does not fire (only reactive shot dodge).
        snap.all_players[0].distance_m = 10_000.0;
        assert!(overlay.evaluate(&snap, &ws, &limits, 25_000, false, false, false).is_none());

        // At rest beyond cutoff -> passive weave does not fire.
        snap.all_players[0].distance_m = 36_000.0;
        snap.speed = 0.0;
        snap.velocity = [0.0; 3];
        assert!(overlay.evaluate(&snap, &ws, &limits, 25_000, false, false, false).is_none());

        // Shielded Railgun ship at 35.6 km cannot fire -> no weave and no 4 Hz fast tick.
        snap.speed = 95.0;
        snap.velocity = [0.0, 0.0, 95.0];
        snap.all_players[0].distance_m = 35_600.0;
        snap.all_players[0].target_shield = Some(crate::shields::TargetShieldReading {
            state: crate::shields::ShieldState::Raised,
            age_s: Some(3.0),
            read_ms: Some(20_000),
            power_until_ms: Some(20_000 + 100_000_000),
            power_left_s: Some(100_000.0),
        });
        assert!(
            overlay.evaluate(&snap, &ws, &limits, 30_000, false, false, false).is_none(),
            "raised Displacement Shield cannot fire, so preventive weave must not run"
        );
        assert!(
            !overlay.wants_fast_tick(&snap, &limits),
            "shielded ship must not force 4 Hz fast tick"
        );

        // Unshielded Railgun ship at 35.6 km while our ship is in 465 K sunlight or overheating
        // (540 K with heat_grace > 0) -> getting out of the sun beats preventive weave.
        snap.all_players[0].target_shield = None;
        snap.external_k = 465.0;
        snap.internal_k = 300.0;
        assert!(
            overlay.evaluate(&snap, &ws, &limits, 35_000, false, false, false).is_none(),
            "hot 465 K sunlight must suppress preventive weave so ship can reach shade"
        );
        snap.external_k = 550.0;
        snap.internal_k = 540.0;
        snap.heat_grace = 0.25;
        assert!(
            overlay.evaluate(&snap, &ws, &limits, 40_000, false, false, false).is_none(),
            "540 K with heat_grace running must suppress preventive weave"
        );
    }

    #[test]
    fn kinematic_railgun_dodge_simulator_at_10_20_and_36_km() {
        // 2-section Runner (100 m/s, tau 4.0 s, radius 28 m -> hit tol 53 m, cutoff 14.9 km).
        let flyer = Flyer {
            leap_mps: 6_500.0,
            engine_mps: 100.0,
            tau_s: 4.0,
            drag_aside: 1.5,
            turns_rad_s: 1.6,
            turn_lag_s: 2.0,
        };
        let hit_tol = 28.0 + 25.0;
        let slug_mps = 8_000.0;
        let dt: f64 = 0.1;

        let sim = |range_km: f64, from_rest: bool, dodge_on: bool, allow_leap: bool| -> (usize, usize) {
            let range_m = range_km * 1_000.0;
            let flight_s = range_m / slug_mps;
            let shots = 20;
            let mut hits = 0usize;
            for s in 0..shots {
                let start_vel = if from_rest { [0.0; 3] } else { [0.0, 0.0, 100.0] };
                let mut ship = Moving {
                    at: [range_m, 0.0, 0.0],
                    velocity: start_vel,
                    nose: [0.0, 0.0, 1.0],
                    up: ghost_world::flight::UP,
                    turns: [0.0; 2],
                };
                // Shooter aims quadratic lead at launch time t=0.
                let aim_at = add(ship.at, scale(ship.velocity, flight_s));
                let slug_vel = scale(sub(aim_at, [0.0; 3]), 1.0 / flight_s);
                let mut t = 0.0;
                while t < flight_s - 1e-6 {
                    let step = dt.min(flight_s - t);
                    let slug_pos = scale(slug_vel, t);
                    let held = if !dodge_on {
                        Held { engines: !from_rest, ..Held::default() }
                    } else if t >= 0.2 {
                        // Sighting arrives ~40 ms after shot; reaction + order at 0.2 s.
                        let inc = IncomingSlug {
                            to_slug: sub(slug_pos, ship.at),
                            velocity: slug_vel,
                            left_s: (flight_s - t).max(0.01),
                            tolerance_m: hit_tol,
                        };
                        let side = if s % 2 == 0 { [0.0, 1.0, 0.0] } else { [0.0, -1.0, 0.0] };
                        if let Some(ev) = evade_incoming_slugs(&flyer, ship.velocity, ship.nose, side, &[inc], allow_leap) {
                            let h = ev.heading.unwrap_or(ship.nose);
                            let keys = flyer.keys(&ship, h, [0.0; 3], ev.leap, step);
                            Held { keys, leap: ev.leap, engines: ev.engines, ..Held::default() }
                        } else {
                            Held { engines: !from_rest, ..Held::default() }
                        }
                    } else {
                        Held { engines: !from_rest, ..Held::default() }
                    };
                    ship = flyer.flies(&ship, &held, step);
                    t += step;
                }
                if norm(sub(ship.at, aim_at)) <= hit_tol {
                    hits += 1;
                }
            }
            (hits, shots)
        };

        // Without dodge: 100% hits at 10, 20, and 36 km (both rest and steady flight).
        for km in [10.0, 20.0, 36.0] {
            assert_eq!(sim(km, true, false, true).0, 20, "rest no-dodge at {km} km");
            assert_eq!(sim(km, false, false, true).0, 20, "flight no-dodge at {km} km");
        }
        // With reactive dodge (with Leap available):
        let (r10, _) = sim(10.0, true, true, true);
        let (f10, _) = sim(10.0, false, true, true);
        let (r20, _) = sim(20.0, true, true, true);
        let (f20, _) = sim(20.0, false, true, true);
        let (r36, _) = sim(36.0, true, true, true);
        let (f36, _) = sim(36.0, false, true, true);
        // Sublight-only reactive dodge (no Leap):
        let (rs10, _) = sim(10.0, true, true, false);
        let (fs10, _) = sim(10.0, false, true, false);
        let (rs20, _) = sim(20.0, true, true, false);
        let (fs20, _) = sim(20.0, false, true, false);
        let (rs36, _) = sim(36.0, true, true, false);
        let (fs36, _) = sim(36.0, false, true, false);
        // Beyond 14.9 km cutoff: 0% hits at 20 km and 36 km (with Leap, and sublight-only at 36 km and flight 20 km).
        assert_eq!((r20, f20, r36, f36), (0, 0, 0, 0), "with Leap: 20/36 km");
        assert_eq!((fs20, rs36, fs36), (0, 0, 0), "sublight-only: f20={fs20} r36={rs36} f36={fs36}");
        // Inside 14.9 km cutoff (10 km): sublight alone cannot dodge (20/20), while perpendicular Leap clears!
        assert_eq!((rs10, fs10), (20, 20), "sublight inside cutoff at 10 km");
        assert!(r10 <= 2 && f10 <= 2, "10 km with Leap: rest={r10}/20 flight={f10}/20");
        assert!(rs20 <= 20);
    }

    #[test]
    fn a_heading_is_free_inside_the_ball_of_a_hollow_structure() {
        let of = |radius_m: f64| LiveOccluder {
            ball_id: "7".into(),
            name: "Creche 01".into(),
            pos: [900.0, 0.0, 0.0],
            radius_m,
            despawnable: false,
            is_decor: false,
            exact_shade_point: None,
        };
        assert!(heading_clears_rocks([0.0; 3], [1.0, 0.0, 0.0], &[of(47_000.0)]));
        assert!(!heading_clears_rocks([0.0; 3], [1.0, 0.0, 0.0], &[of(300.0)]));
        assert!(!heading_clears_rocks([0.0; 3], [1.0, 0.0, 0.0], &[of(1_000.0)]), "a rock is solid also at its edge");
    }
}

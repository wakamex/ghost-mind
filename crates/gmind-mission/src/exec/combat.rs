//! Guarded `KiteDrill` combat math and executor.
//!
//! Pure ballistics (`lead_point`), strict NPC ROE gating (`is_allowed_drill_target`), Leap-pulse
//! range planning (`plan_leap_pulse`), coasting launch projection (`predict_coasting_launch`),
//! and outgoing combat hit parsing (`parse_outgoing_combat_hit`), paired with a guarded drill
//! loop that checks hull floor and player-free firing corridors on every shot.

use crate::exec::ExecContext;
use crate::exec::leap::LeapLeg;
use crate::exec::pace::{Patience, SOON};
use crate::resolve::{parse_vec3, resolve_ability, resolve_module};
use crate::runner::handle_inflight_abort;
use crate::safety::{SafetyVerdict, evaluate_inflight, read_safety_snapshot};
use crate::step::ModuleTarget;
use anyhow::{Context, Result, bail};
use ghost_world::safety_filter::{NearbyPlayer, check_beam_corridor};
use ghost_world::shapes::{Vec3, add, dot, norm, normalize, scale, sub};
use gmind_client::GhostClient;
use serde_json::{Value, json};

const BALLISTICS_EPSILON: f64 = 1e-9;
/// Launch delay (s) between issuing a skillshot command and projectile release.
const SKILL_SHOT_FIRE_DELAY_S: f64 = 0.5;
/// Minimum radial coast distance (m) of a minimum-duration Leap pulse.
const MIN_PULSE_COAST_M: f64 = 3_000.0;
/// Approximate radial gain (m) per second of Leap pulse.
const LEAP_PULSE_GAIN_PER_S_M: f64 = 9_500.0;
/// Polls to give a weapon that is still on cooldown.
const RELOAD_POLLS: usize = 5;
/// Default Railgun slug speed (m/s).
pub const DEFAULT_SLUG_SPEED_MPS: f64 = 8_000.0;

/// Exact constant-relative-velocity intercept solver: returns `(aim_point, flight_time_s)`
/// where `aim_point = target + (target_velocity - firer_velocity) * t`.
pub fn lead_point(
    muzzle: Vec3,
    firer_velocity: Vec3,
    target: Vec3,
    target_velocity: Vec3,
    speed: f64,
) -> Option<(Vec3, f64)> {
    if speed <= 0.0 {
        return None;
    }
    let d = sub(target, muzzle);
    let w = sub(target_velocity, firer_velocity);
    let a = dot(w, w) - speed * speed;
    let b = 2.0 * dot(d, w);
    let c = dot(d, d);
    if c < BALLISTICS_EPSILON {
        return Some((target, 0.0));
    }
    let t = if a.abs() < BALLISTICS_EPSILON {
        if b >= 0.0 {
            return None;
        }
        -c / b
    } else {
        let discriminant = b * b - 4.0 * a * c;
        if discriminant < 0.0 {
            return None;
        }
        let root = discriminant.sqrt();
        let r1 = (-b - root) / (2.0 * a);
        let r2 = (-b + root) / (2.0 * a);
        match (r1 > 0.0, r2 > 0.0) {
            (true, true) => r1.min(r2),
            (true, false) => r1,
            (false, true) => r2,
            (false, false) => return None,
        }
    };
    Some((add(target, scale(w, t)), t))
}

fn is_blank_field(obj: &Value, key: &str) -> bool {
    obj.get(key)
        .and_then(Value::as_str)
        .is_none_or(|s| s.trim().is_empty())
}

fn ship_type_label(ship: &Value) -> Option<&str> {
    ship["type_name"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| ship["name"].as_str().filter(|s| !s.trim().is_empty()))
}

/// Strict ROE gate: only NPC ships whose `type_name` (or non-empty `name`) matches `allowed_types`
/// and that have no `pilot_name` or `owner_name` may be targeted by `KiteDrill`.
pub fn is_allowed_drill_target(ship: &Value, allowed_types: &[String]) -> bool {
    if ship["npc"] != true || !is_blank_field(ship, "pilot_name") || !is_blank_field(ship, "owner_name")
    {
        return false;
    }
    let Some(ty) = ship_type_label(ship) else {
        return false;
    };
    allowed_types.iter().any(|a| a.eq_ignore_ascii_case(ty))
}

/// Recommended minimum kite standoff distance (m) for known NPC raider classes.
pub fn raider_kite_min_range_m(target_type: &str) -> f64 {
    let low = target_type.to_ascii_lowercase();
    if low.contains("mycena") {
        38_500.0
    } else if low.contains("watcher") {
        42_000.0
    } else {
        34_000.0
    }
}

/// Planned short Leap pulse to hold the ship inside `[min_range_m, max_range_m]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LeapPulsePlan {
    pub heading: Vec3,
    pub pulse_s: f64,
    pub angle_deg: f64,
    pub predicted_gain_m: f64,
}

/// Projects `(ship_pos, ship_vel, target_pos)` forward across the 0.5 s launch delay, modeling
/// exponential coasting deceleration when moving above sublight max speed (`> 90 m/s`).
pub fn predict_coasting_launch(
    ship_pos: Vec3,
    ship_vel: Vec3,
    target_pos: Vec3,
    target_vel: Vec3,
    tau_s: f64,
) -> (Vec3, Vec3, Vec3) {
    let tau = tau_s.clamp(2.0, 15.0);
    let speed = norm(ship_vel);
    let (p_launch, v_launch) = if speed > 90.0 {
        let decay = (-SKILL_SHOT_FIRE_DELAY_S / tau).exp();
        let disp = tau * (1.0 - decay);
        (add(ship_pos, scale(ship_vel, disp)), scale(ship_vel, decay))
    } else {
        (add(ship_pos, scale(ship_vel, SKILL_SHOT_FIRE_DELAY_S)), ship_vel)
    };
    let t_launch = add(target_pos, scale(target_vel, SKILL_SHOT_FIRE_DELAY_S));
    (p_launch, v_launch, t_launch)
}

/// Plans a short Leap pulse (`0.32..=1.00 s`) when the target closes near `min_range_m`, choosing
/// an oblique outward heading when a straight-away minimum pulse would overshoot `max_range_m`.
pub fn plan_leap_pulse(
    ship_pos: Vec3,
    ship_vel: Vec3,
    target_pos: Vec3,
    target_vel: Vec3,
    min_range_m: f64,
    max_range_m: f64,
    tau_s: f64,
) -> Option<LeapPulsePlan> {
    let diff = sub(ship_pos, target_pos);
    let r = norm(diff);
    if r >= max_range_m {
        return None;
    }
    let away = normalize(diff).unwrap_or([1.0, 0.0, 0.0]);
    let tau = tau_s.clamp(2.0, 15.0);
    let v_rad_away = dot(ship_vel, away);
    let v_close = dot(target_vel, away);
    let r_pred = r + v_rad_away * tau - v_close.max(0.0) * (tau + 4.0);
    let r_mid = 0.5 * (min_range_m + max_range_m);

    let need_pulse =
        r < min_range_m + 1_500.0 || (r_pred < min_range_m + 1_000.0 && r < r_mid + 500.0);
    if !need_pulse {
        return None;
    }

    let max_safe_gain = (max_range_m - r - 800.0).max(1_000.0);
    let desired_gain = (r_mid - r_pred).clamp(1_000.0, max_safe_gain);

    let (heading, pulse_s, angle_deg, predicted_gain_m) =
        if desired_gain < MIN_PULSE_COAST_M {
            let cos_t = (desired_gain / MIN_PULSE_COAST_M).clamp(0.30, 1.0);
            let sin_t = (1.0 - cos_t * cos_t).sqrt();
            let ref_axis = if away[2].abs() < 0.9 {
                [0.0, 0.0, 1.0]
            } else {
                [1.0, 0.0, 0.0]
            };
            let perp = normalize([
                away[1] * ref_axis[2] - away[2] * ref_axis[1],
                away[2] * ref_axis[0] - away[0] * ref_axis[2],
                away[0] * ref_axis[1] - away[1] * ref_axis[0],
            ])
            .unwrap_or([0.0, 1.0, 0.0]);
            let h = normalize(add(scale(away, cos_t), scale(perp, sin_t))).unwrap_or(away);
            (h, 0.32, cos_t.acos().to_degrees(), MIN_PULSE_COAST_M * cos_t)
        } else {
            let p_s = (desired_gain / LEAP_PULSE_GAIN_PER_S_M).clamp(0.32, 1.00);
            (away, p_s, 0.0, p_s * LEAP_PULSE_GAIN_PER_S_M)
        };

    Some(LeapPulsePlan {
        heading,
        pulse_s,
        angle_deg,
        predicted_gain_m,
    })
}

/// Computes a kiting reposition destination when outside `[min_range_m, max_range_m]`.
pub fn compute_kite_hop(
    ship_pos: Vec3,
    target_pos: Vec3,
    min_range_m: f64,
    max_range_m: f64,
) -> Option<Vec3> {
    let d = norm(sub(ship_pos, target_pos));
    if d >= min_range_m && d <= max_range_m {
        return None;
    }
    let desired = (0.5 * (min_range_m + max_range_m)).clamp(min_range_m + 1_000.0, max_range_m - 1_000.0);
    let away = normalize(sub(ship_pos, target_pos)).unwrap_or([1.0, 0.0, 0.0]);
    Some(add(target_pos, scale(away, desired)))
}

/// Computes `(unit_aim_direction, flight_time_s)` using `lead_point`.
pub fn compute_railgun_lead(
    ship_pos: Vec3,
    ship_vel: Vec3,
    target_pos: Vec3,
    target_vel: Vec3,
    slug_speed_mps: f64,
) -> Option<(Vec3, f64)> {
    let (aim_point, t) = lead_point(ship_pos, ship_vel, target_pos, target_vel, slug_speed_mps)?;
    let dir = normalize(sub(aim_point, ship_pos))?;
    Some((dir, t))
}

/// Parses an outgoing combat `game_message` (excluding incoming `" from "` hits), returning
/// `Some((hit, damage, text))`.
pub fn parse_outgoing_combat_hit(event: &Value) -> Option<(bool, f64, String)> {
    let body = if event.get("params").is_some_and(Value::is_object) {
        &event["params"]
    } else {
        event
    };
    if body["event"].as_str() != Some("game_message") {
        return None;
    }
    let payload = &body["payload"];
    if payload["kind"].as_str() != Some("combat") {
        return None;
    }
    let text = payload["text"].as_str()?.trim();
    if text.is_empty() || text.contains(" from ") {
        return None;
    }
    let lower = text.to_ascii_lowercase();
    let miss = lower.contains("miss");
    let damage = text
        .split_whitespace()
        .next()
        .and_then(|n| n.parse::<f64>().ok())
        .unwrap_or(0.0);
    let hit = !miss
        && (damage > 0.0
            || lower.contains("hit")
            || lower.contains("smash")
            || lower.contains("wreck")
            || lower.contains("penetr")
            || lower.contains("graze")
            || lower.contains("glanc"));
    Some((hit, damage, text.to_owned()))
}

/// Parameters for `execute_kite_drill`.
pub struct KiteDrillParams<'a> {
    pub weapon: &'a str,
    pub max_shots: usize,
    pub min_range_m: Option<f64>,
    pub max_range_m: Option<f64>,
    pub offline_after: bool,
    pub allowed_types: &'a [String],
    pub hull_floor: Option<f64>,
}

/// Executes `Step::KiteDrill`: brings `weapon` online if needed, selects an ROE-approved NPC
/// target, checks hull floor and player-free firing line on every shot, pulses Leap if closing
/// below `min_range_m`, fires lead skillshots up to `max_shots`, and optionally offlines the
/// weapon when done.
pub async fn execute_kite_drill(
    client: &mut impl GhostClient,
    params: &KiteDrillParams<'_>,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let default_allowed = vec!["Frail Mycena".to_owned()];
    let allowed = if params.allowed_types.is_empty() {
        &default_allowed
    } else {
        params.allowed_types
    };

    let weapon = resolve_module(client, &ModuleTarget::ByName(params.weapon.to_owned()))
        .await
        .with_context(|| format!("kite_drill weapon \"{}\" not fitted", params.weapon))?;
    let mut brought_online = false;
    if !weapon.online {
        client
            .call(
                "set_module_online",
                json!({"module_id": weapon.module_id, "online": true}),
            )
            .await
            .context("bringing kite_drill weapon online")?;
        brought_online = true;
    }

    let mut shots_fired = 0usize;
    let mut hits = 0usize;
    let mut misses = 0usize;
    let mut leap_pulses = 0usize;
    let mut abort_reason: Option<String> = None;
    let poll = ctx.options.poll_interval;
    let mut reloading = Patience::new(RELOAD_POLLS, poll);

    while shots_fired < params.max_shots.max(1) {
        let snap = read_safety_snapshot(client, &ctx.options.limits).await?;
        let remaining_hull = (snap.hull_hp - snap.hull_damage).max(0.0);
        if let Some(floor) = params.hull_floor
            && remaining_hull < floor
        {
            abort_reason = Some(format!(
                "hull {remaining_hull:.0} below hull_floor {floor:.0}"
            ));
            break;
        }
        if !snap.nearby_players.is_empty() {
            if params.offline_after && brought_online {
                let _ = client
                    .call(
                        "set_module_online",
                        json!({"module_id": weapon.module_id, "online": false}),
                    )
                    .await;
            }
            return Err(handle_inflight_abort(
                client,
                &snap,
                "aborted kite_drill on player proximity",
                &["player ship entered clearance during kite_drill".into()],
                ctx.options,
            )
            .await);
        }
        if let SafetyVerdict::Refuse(reasons) =
            evaluate_inflight(&snap, ctx.baseline_hull_damage, &ctx.options.limits)
            && snap.aggressors.is_empty()
        {
            return Err(handle_inflight_abort(
                client,
                &snap,
                "aborted kite_drill on thermal/shell safety",
                &reasons,
                ctx.options,
            )
            .await);
        }

        let ships = client.call("list_ships", json!({})).await?;
        let Some(target) = ships["ships"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|s| is_allowed_drill_target(s, allowed))
            .min_by(|a, b| {
                a["distance"]
                    .as_f64()
                    .unwrap_or(f64::MAX)
                    .total_cmp(&b["distance"].as_f64().unwrap_or(f64::MAX))
            })
            .cloned()
        else {
            abort_reason = Some("no ROE-allowed NPC drill target in range".into());
            break;
        };

        let target_id = target["ball_id"]
            .as_str()
            .map(str::to_owned)
            .or_else(|| target["ball_id"].as_u64().map(|n| n.to_string()))
            .context("drill target missing ball_id")?;
        let target_ty = ship_type_label(&target).unwrap_or("NPC");
        let target_size_m = target["radius"]
            .as_f64()
            .or_else(|| target["radius_m"].as_f64())
            .or_else(|| target["size"].as_f64());
        let min_r = params
            .min_range_m
            .unwrap_or_else(|| raider_kite_min_range_m(target_ty));
        let max_r = params.max_range_m.unwrap_or(43_000.0).max(min_r + 2_000.0);

        let ship_pos = snap.position.unwrap_or([0.0, 0.0, 0.0]);
        let d0 = client
            .call("get_direction", json!({"ball_id": target_id}))
            .await?;
        let dir0 = parse_vec3(&d0["direction"]).unwrap_or([1.0, 0.0, 0.0]);
        let dist0 = d0["centre_distance"]
            .as_f64()
            .or_else(|| d0["distance"].as_f64())
            .unwrap_or_else(|| target["distance"].as_f64().unwrap_or(40_000.0));
        let target_pos = add(ship_pos, scale(dir0, dist0));
        let ship_vel = [0.0, 0.0, 0.0];
        let target_vel = [0.0, 0.0, 0.0];

        // Pulse Leap outward if closing below min_r.
        if let Some(pulse) =
            plan_leap_pulse(ship_pos, ship_vel, target_pos, target_vel, min_r, max_r, 4.0)
            && let Ok(leap) = resolve_ability(client, "Leap").await
            && let Some(mid) = leap.module_id
        {
            let away_pt = add(ship_pos, scale(pulse.heading, pulse.predicted_gain_m + 2_000.0));
            let _ = client
                .call(
                    "fly_to",
                    json!({"ball_id": 0, "x": away_pt[0], "y": away_pt[1], "z": away_pt[2], "distance": 500.0, "go_around": false}),
                )
                .await;
            let mut leg = LeapLeg::toward(client, mid, away_pt, 500.0).await;
            if leg.fly(client, &mut ctx.lease, true).await {
                leap_pulses += 1;
            }
        }

        // Verify player-free firing corridor via ghost_world::safety_filter.
        let nearby_players: Vec<NearbyPlayer> = snap
            .nearby_players
            .iter()
            .map(|p| NearbyPlayer {
                ball_id: p.ball_id.clone(),
                name: p.name.clone(),
                pos: ship_pos,
                radius_m: 30.0,
                speed_mps: p.speed_mps,
            })
            .collect();
        if !check_beam_corridor(ship_pos, target_pos, None, &nearby_players).clear {
            abort_reason = Some("player in firing corridor".into());
            break;
        }

        let (p_launch, v_launch, t_launch) =
            predict_coasting_launch(ship_pos, ship_vel, target_pos, target_vel, 4.0);
        let (aim_dir, _tof) = compute_railgun_lead(
            p_launch,
            v_launch,
            t_launch,
            target_vel,
            DEFAULT_SLUG_SPEED_MPS,
        )
        .unwrap_or((dir0, dist0 / DEFAULT_SLUG_SPEED_MPS));

        let shot = client
            .call(
                "fire_weapon",
                json!({
                    "module_id": weapon.module_id,
                    "x": aim_dir[0],
                    "y": aim_dir[1],
                    "z": aim_dir[2],
                }),
            )
            .await;
        match shot {
            Ok(_) => shots_fired += 1,
            // The game says that the weapon is not ready, but not for how long.
            Err(err)
                if err.to_string().contains("cooldown")
                    && reloading.wait(client, &[], SOON.min(poll)).await =>
            {
                ctx.lease.tick(client).await;
                continue;
            }
            Err(err) => return Err(err).context("fire_weapon failed during kite_drill"),
        }
        reloading = Patience::new(RELOAD_POLLS, poll);

        if let Ok(Some(ev)) = client
            .wait_event(&["game_message"], ctx.options.poll_interval)
            .await
            && let Some((hit, dmg, txt)) = parse_outgoing_combat_hit(&ev)
        {
            if hit {
                hits += 1;
            } else {
                misses += 1;
            }
            let lower = txt.to_ascii_lowercase();
            let kill =
                lower.contains("destroyed") || lower.contains("killed") || lower.contains("wrecked");
            if let Some(ref sink) = ctx.options.log {
                sink.write(
                    "decision",
                    "combat_event",
                    json!({
                        "source": "kite_drill",
                        "direction": "dealt",
                        "weapon": weapon.type_name,
                        "target_type": target_ty,
                        "target_size_m": target_size_m,
                        "range_m": dist0,
                        "damage": dmg,
                        "hit": hit,
                        "kill": kill,
                        "shots_fired": shots_fired,
                        "hits": hits,
                        "text": txt,
                    }),
                );
            }
        }
        ctx.lease.tick(client).await;
    }

    if params.offline_after {
        let _ = client
            .call(
                "set_module_online",
                json!({"module_id": weapon.module_id, "online": false}),
            )
            .await;
    }

    if shots_fired == 0
        && let Some(ref reason) = abort_reason
    {
        bail!("kite_drill fired 0 shots: {reason}");
    }

    Ok(json!({
        "weapon": weapon.type_name,
        "shots_fired": shots_fired,
        "hits": hits,
        "misses": misses,
        "leap_pulses": leap_pulses,
        "offline_after": params.offline_after,
        "abort_reason": abort_reason,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runner::RunOptions;
    use gmind_client::MockClient;
    use std::time::Duration;

    #[test]
    fn lead_point_intercepts_moving_target() {
        let muzzle = [0.0, 0.0, 0.0];
        let target = [40_000.0, 0.0, 0.0];
        let target_vel = [0.0, 100.0, 0.0];
        let (aim, t) = lead_point(muzzle, [0.0; 3], target, target_vel, 8_000.0).unwrap();
        let expected_target = add(target, scale(target_vel, t));
        assert!(norm(sub(aim, expected_target)) < 1e-3);
        assert!((t - 5.0).abs() < 0.02, "t={t}");
    }

    #[test]
    fn is_allowed_drill_target_enforces_strict_npc_roe() {
        let allowed = vec!["Frail Mycena".to_owned()];
        assert!(is_allowed_drill_target(
            &json!({"npc": true, "type_name": "Frail Mycena", "name": ""}),
            &allowed
        ));
        assert!(!is_allowed_drill_target(
            &json!({"npc": false, "type_name": "Frail Mycena", "pilot_name": "Pilot"}),
            &allowed
        ));
        assert!(!is_allowed_drill_target(
            &json!({"npc": true, "type_name": "Heavy Watcher", "name": ""}),
            &allowed
        ));
    }

    #[test]
    fn plan_leap_pulse_uses_oblique_heading_to_avoid_overshoot() {
        let plan = plan_leap_pulse(
            [39_000.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [80.0, 0.0, 0.0],
            38_500.0,
            43_000.0,
            4.0,
        )
        .expect("should plan pulse near min range");
        assert!(plan.angle_deg > 0.0, "expected oblique angle: {plan:?}");
    }

    #[test]
    fn parse_outgoing_combat_hit_distinguishes_hits_misses_and_incoming() {
        let hit = json!({"event": "game_message", "payload": {"kind": "combat", "text": "142 hits Frail Mycena"}});
        assert!(parse_outgoing_combat_hit(&hit).unwrap().0);
        let miss = json!({"event": "game_message", "payload": {"kind": "combat", "text": "Your shot misses Frail Mycena"}});
        assert!(!parse_outgoing_combat_hit(&miss).unwrap().0);
        let incoming = json!({"event": "game_message", "payload": {"kind": "combat", "text": "80 hits from Raider"}});
        assert!(parse_outgoing_combat_hit(&incoming).is_none());
    }

    #[tokio::test]
    async fn kite_drill_fires_lead_shots_and_offlines_weapon_after() {
        let mut client = MockClient::new();
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 1, "position": [0.0, 0.0, 0.0]}),
        );
        client.set_default(
            "get_temperature",
            json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
        );
        client.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
        client.set_default(
            "get_vitals",
            json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
        );
        client.set_default(
            "list_modules",
            json!({"modules": [{"module_id": "rail-1", "type_name": "Railgun", "online": false}]}),
        );
        client.set_default("set_module_online", json!({"ok": true}));
        client.set_default(
            "list_ships",
            json!({
                "ships": [
                    {"ball_id": "npc-1", "npc": true, "type_name": "Frail Mycena", "distance": 40_000.0}
                ]
            }),
        );
        client.set_default(
            "get_direction",
            json!({"direction": [1.0, 0.0, 0.0], "centre_distance": 40_000.0, "distance": 40_000.0}),
        );
        client.set_default("fire_weapon", json!({"ok": true}));

        let opts = RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        };
        let mut ctx = ExecContext::new(0.0, &opts);
        let out = execute_kite_drill(
            &mut client,
            &KiteDrillParams {
                weapon: "Railgun",
                max_shots: 2,
                min_range_m: Some(34_000.0),
                max_range_m: Some(43_000.0),
                offline_after: true,
                allowed_types: &["Frail Mycena".into()],
                hull_floor: Some(1_500.0),
            },
            &mut ctx,
        )
        .await
        .unwrap();
        assert_eq!(out["shots_fired"], json!(2));
        let online_calls: Vec<_> = client
            .history()
            .iter()
            .filter(|c| c.command == "set_module_online")
            .collect();
        assert_eq!(online_calls.len(), 2);
        assert_eq!(online_calls[0].arguments["online"], json!(true));
        assert_eq!(online_calls[1].arguments["online"], json!(false));
    }
}

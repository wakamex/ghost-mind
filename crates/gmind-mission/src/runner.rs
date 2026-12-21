//! Safe mission runner with `--dry-run`, anti-sun shade parking, and continuous threat checks.

use crate::resolve::{
    DEFAULT_SHADE_CLEARANCE_M, compute_anti_sun_shade_point, find_nearest_occluder, resolve_module,
    resolve_target,
};
use crate::safety::{
    SafetyLimits, SafetySnapshot, SafetyVerdict, evaluate_inflight, evaluate_preflight,
    read_safety_snapshot,
};
use crate::step::{MissionStep, Step};
use anyhow::{Context, Result, bail};
use gmind_client::GhostClient;
use serde::Serialize;
use serde_json::{Value, json};
use std::time::Duration;

/// Default gap (m) when flying to a coordinate or shade point.
const POINT_GAP_M: f64 = 50.0;
/// Default gap (m) when flying to a target object.
const OBJECT_GAP_M: f64 = 200.0;
/// Default search radius (m) for the `shade` step.
const DEFAULT_SHADE_SEARCH_M: f64 = 30_000.0;

/// Options controlling mission execution.
#[derive(Debug, Clone)]
pub struct RunOptions {
    /// When true, resolves targets and runs preflight checks without claiming a lease or moving.
    pub dry_run: bool,
    /// When true, allows `{"do": "call", ...}` steps to run.
    pub allow_raw_call: bool,
    /// Safety thresholds checked before and during execution.
    pub limits: SafetyLimits,
    /// Poll interval while waiting for guided flight or wait steps.
    pub poll_interval: Duration,
    /// Maximum poll iterations for one guided flight leg before timing out.
    pub max_flight_polls: usize,
}

impl Default for RunOptions {
    fn default() -> Self {
        Self {
            dry_run: false,
            allow_raw_call: false,
            limits: SafetyLimits::default(),
            poll_interval: Duration::from_secs(2),
            max_flight_polls: 180,
        }
    }
}

/// Outcome recorded for one executed (or dry-run planned) mission step.
#[derive(Debug, Clone, Serialize)]
pub struct StepOutcome {
    pub index: usize,
    pub step: String,
    pub status: String,
    pub detail: Value,
}

/// Full report returned by `run_mission`.
#[derive(Debug, Clone, Serialize)]
pub struct RunReport {
    pub dry_run: bool,
    pub preflight: SafetySnapshot,
    pub steps: Vec<StepOutcome>,
}

/// Executes (or dry-runs) a mission against `client`.
///
/// The caller is responsible for claiming and releasing the writer lease when `dry_run` is false.
pub async fn run_mission(
    client: &mut impl GhostClient,
    steps: &[MissionStep],
    options: &RunOptions,
) -> Result<RunReport> {
    if steps.is_empty() {
        bail!("cannot run an empty mission");
    }

    for (idx, ms) in steps.iter().enumerate() {
        if ms.risk.has_any() {
            bail!(
                "step {idx} ({}) carries risk-override fields; gmind refuses to widen safety limits",
                ms.step.kind()
            );
        }
        if matches!(ms.step, Step::Call { .. }) && !options.allow_raw_call {
            bail!(
                "step {idx} uses raw `call`; pass --allow-raw-call to run untyped catalog calls"
            );
        }
    }

    let preflight = read_safety_snapshot(client, &options.limits).await?;
    if let SafetyVerdict::Refuse(reasons) = evaluate_preflight(&preflight, &options.limits) {
        bail!(
            "flight refused by safety preflight: {}",
            reasons.join("; ")
        );
    }

    let baseline_hull_damage = preflight.hull_damage;
    let mut outcomes = Vec::with_capacity(steps.len());

    for (idx, ms) in steps.iter().enumerate() {
        let outcome = if options.dry_run {
            plan_step_dry_run(client, idx, &ms.step, options).await?
        } else {
            execute_step(client, idx, &ms.step, baseline_hull_damage, options).await?
        };
        outcomes.push(outcome);
    }

    Ok(RunReport {
        dry_run: options.dry_run,
        preflight,
        steps: outcomes,
    })
}

async fn plan_step_dry_run(
    client: &mut impl GhostClient,
    idx: usize,
    step: &Step,
    options: &RunOptions,
) -> Result<StepOutcome> {
    let detail = match step {
        Step::Travel {
            target: Some(target),
            gap,
            shade,
            ..
        } => {
            let resolved = resolve_target(client, target).await?;
            if *shade == Some(true) {
                let geom = compute_anti_sun_shade_point(
                    client,
                    &resolved.ball_id,
                    gap.unwrap_or(DEFAULT_SHADE_CLEARANCE_M),
                )
                .await?;
                json!({
                    "action": "fly_to_shade",
                    "target_ball_id": resolved.ball_id,
                    "target_type": resolved.type_name,
                    "target_category": resolved.category_name,
                    "target_distance_m": resolved.distance_m.round(),
                    "shade_point": geom.shade_point,
                    "flight_distance_m": geom.distance_from_ship_m.round(),
                })
            } else {
                json!({
                    "action": "fly_to_object",
                    "target_ball_id": resolved.ball_id,
                    "target_type": resolved.type_name,
                    "distance_m": resolved.distance_m.round(),
                    "gap_m": gap.unwrap_or(OBJECT_GAP_M),
                })
            }
        }
        Step::Travel {
            point: Some(point),
            gap,
            ..
        }
        | Step::Route { point, gap } => json!({
            "action": "fly_to_point",
            "point": point,
            "gap_m": gap.unwrap_or(POINT_GAP_M),
        }),
        Step::Recharge { to } => {
            let vitals = client.call("get_vitals", json!({})).await?;
            let current = vitals["capacitor"].as_f64().unwrap_or(0.0);
            json!({"action": "recharge", "current_mj": current, "target_mj": to})
        }
        Step::TakeNearby {
            object_type,
            count,
            radius,
        } => {
            let r = radius.unwrap_or(30_000.0);
            let limit = count.unwrap_or(1);
            let nearby = client
                .call("list_nearby", json!({"distance": r, "skip_category_ids": [2]}))
                .await?;
            let found: Vec<String> = nearby["objects"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|o| {
                    o["type_name"]
                        .as_str()
                        .is_some_and(|n| n.eq_ignore_ascii_case(object_type))
                })
                .filter_map(|o| {
                    o["ball_id"]
                        .as_str()
                        .map(str::to_owned)
                        .or_else(|| o["ball_id"].as_u64().map(|n| n.to_string()))
                })
                .take(limit)
                .collect();
            json!({"action": "take_nearby", "type": object_type, "matched": found.len(), "targets": found})
        }
        Step::LootNearby {
            object_type,
            radius,
            ..
        } => {
            let r = radius.unwrap_or(30_000.0);
            let nearby = client
                .call("list_nearby", json!({"distance": r, "skip_category_ids": [2]}))
                .await?;
            let found = matching_loot_targets(&nearby, object_type.as_deref());
            json!({"action": "loot_nearby", "type": object_type, "matched": found.len(), "targets": found})
        }
        Step::Shade { radius, clearance } => {
            let temp = client.call("get_temperature", json!({})).await?;
            let ext = temp["external"].as_f64().unwrap_or(0.0);
            if ext < options.limits.sunlit_k {
                json!({"action": "already_shaded", "external_k": ext})
            } else {
                let occluder =
                    find_nearest_occluder(client, radius.unwrap_or(DEFAULT_SHADE_SEARCH_M)).await?;
                let geom = compute_anti_sun_shade_point(
                    client,
                    &occluder.ball_id,
                    clearance.unwrap_or(DEFAULT_SHADE_CLEARANCE_M),
                )
                .await?;
                json!({
                    "action": "fly_to_shade",
                    "occluder_ball_id": occluder.ball_id,
                    "occluder_type": occluder.type_name,
                    "shade_point": geom.shade_point,
                    "flight_distance_m": geom.distance_from_ship_m.round(),
                })
            }
        }
        Step::Wait { seconds } => json!({"action": "wait", "seconds": seconds}),
        Step::Use { item_type } => json!({"action": "use_item", "type": item_type}),
        Step::Refuel { amount, fuel_type, .. } => {
            json!({"action": "refuel", "amount": amount, "fuel_type": fuel_type})
        }
        Step::SetModuleOnline { module, online } => {
            let resolved = resolve_module(client, module).await?;
            json!({
                "action": "set_module_online",
                "module_id": resolved.module_id,
                "type_name": resolved.type_name,
                "online": online,
            })
        }
        Step::Dock { target, take, stay } => {
            let resolved = resolve_target(client, target).await?;
            json!({
                "action": "dock",
                "target_ball_id": resolved.ball_id,
                "target_type": resolved.type_name,
                "take": take,
                "stay": stay,
            })
        }
        Step::Undock {} => json!({"action": "undock"}),
        Step::Install { module_type } => json!({"action": "install_module", "type": module_type}),
        Step::InstallExterior {
            module_type,
            facing,
        } => json!({"action": "install_exterior_module", "type": module_type, "facing": facing}),
        Step::Uninstall { module_type } => {
            json!({"action": "uninstall_module", "type": module_type})
        }
        Step::Call {
            command, arguments, ..
        } => {
            json!({"action": "call", "command": command, "arguments": arguments})
        }
        other => bail!(
            "step {idx} ({}) is parsed and linted by gmind-mission, but is not yet executed by gmind run",
            other.kind()
        ),
    };

    Ok(StepOutcome {
        index: idx,
        step: step.kind().into(),
        status: "dry_run".into(),
        detail,
    })
}

async fn execute_step(
    client: &mut impl GhostClient,
    idx: usize,
    step: &Step,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<StepOutcome> {
    let detail = match step {
        Step::Travel {
            target: Some(target),
            gap,
            shade,
            ..
        } => {
            let resolved = resolve_target(client, target).await?;
            if *shade == Some(true) {
                let geom = compute_anti_sun_shade_point(
                    client,
                    &resolved.ball_id,
                    gap.unwrap_or(DEFAULT_SHADE_CLEARANCE_M),
                )
                .await?;
                let arrival = fly_point_guarded(
                    client,
                    geom.shade_point,
                    POINT_GAP_M,
                    true,
                    baseline_hull_damage,
                    options,
                )
                .await?;
                json!({
                    "target_ball_id": resolved.ball_id,
                    "target_type": resolved.type_name,
                    "shade_point": geom.shade_point,
                    "external_k": arrival.external_k,
                    "shaded": arrival.is_shaded(options.limits.sunlit_k),
                })
            } else {
                let arrival = fly_object_guarded(
                    client,
                    &resolved.ball_id,
                    gap.unwrap_or(OBJECT_GAP_M),
                    baseline_hull_damage,
                    options,
                )
                .await?;
                json!({
                    "target_ball_id": resolved.ball_id,
                    "target_type": resolved.type_name,
                    "external_k": arrival.external_k,
                })
            }
        }
        Step::Travel {
            point: Some(point),
            gap,
            ..
        }
        | Step::Route { point, gap } => {
            let arrival = fly_point_guarded(
                client,
                *point,
                gap.unwrap_or(POINT_GAP_M),
                false,
                baseline_hull_damage,
                options,
            )
            .await?;
            json!({"point": point, "external_k": arrival.external_k})
        }
        Step::Recharge { to } => {
            let mut last_cap = 0.0;
            for _ in 0..options.max_flight_polls {
                let snap = read_safety_snapshot(client, &options.limits).await?;
                if let SafetyVerdict::Refuse(reasons) =
                    evaluate_inflight(&snap, baseline_hull_damage, &options.limits)
                {
                    let _ = client.call("stop", json!({})).await;
                    bail!("aborted during recharge: {}", reasons.join("; "));
                }
                last_cap = snap.capacitor;
                if snap.capacitor >= *to {
                    return Ok(StepOutcome {
                        index: idx,
                        step: step.kind().into(),
                        status: "ok".into(),
                        detail: json!({"capacitor_mj": snap.capacitor, "target_mj": to}),
                    });
                }
                client.wait_event(&[], options.poll_interval).await?;
            }
            bail!(
                "capacitor did not reach {to:.1} MJ before timeout (last reading {last_cap:.1} MJ)"
            );
        }
        Step::TakeNearby {
            object_type,
            count,
            radius,
        } => {
            let r = radius.unwrap_or(30_000.0);
            let limit = count.unwrap_or(1);
            let nearby = client
                .call("list_nearby", json!({"distance": r, "skip_category_ids": [2]}))
                .await?;
            let targets: Vec<String> = nearby["objects"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|o| {
                    o["type_name"]
                        .as_str()
                        .is_some_and(|n| n.eq_ignore_ascii_case(object_type))
                })
                .filter_map(|o| {
                    o["ball_id"]
                        .as_str()
                        .map(str::to_owned)
                        .or_else(|| o["ball_id"].as_u64().map(|n| n.to_string()))
                })
                .take(limit)
                .collect();
            if targets.is_empty() {
                bail!(
                    "no \"{object_type}\" found within {:.0} km",
                    r / 1000.0
                );
            }
            let mut taken = 0usize;
            for ball_id in &targets {
                let dist = client
                    .call("get_direction", json!({"ball_id": ball_id}))
                    .await
                    .ok()
                    .and_then(|d| d["distance"].as_f64())
                    .unwrap_or(0.0);
                if dist > 1_500.0 {
                    fly_object_guarded(client, ball_id, 1_000.0, baseline_hull_damage, options)
                        .await?;
                }
                client.call("take", json!({"ball_id": ball_id})).await?;
                taken += 1;
            }
            json!({"type": object_type, "taken": taken})
        }
        Step::LootNearby {
            object_type,
            radius,
            ..
        } => {
            let r = radius.unwrap_or(30_000.0);
            let nearby = client
                .call("list_nearby", json!({"distance": r, "skip_category_ids": [2]}))
                .await?;
            let targets = matching_loot_targets(&nearby, object_type.as_deref());
            let mut looted = 0usize;
            for ball_id in &targets {
                let dist = client
                    .call("get_direction", json!({"ball_id": ball_id}))
                    .await
                    .ok()
                    .and_then(|d| d["distance"].as_f64())
                    .unwrap_or(0.0);
                if dist > 2_000.0 {
                    fly_object_guarded(client, ball_id, 1_500.0, baseline_hull_damage, options)
                        .await?;
                }
                client.call("loot", json!({"ball_id": ball_id})).await?;
                looted += 1;
            }
            json!({"type": object_type, "looted": looted})
        }
        Step::Travel {
            target: None,
            point: None,
            ..
        } => bail!("travel step {idx} has neither target nor point"),
        Step::Shade { radius, clearance } => {
            let snap = read_safety_snapshot(client, &options.limits).await?;
            if snap.is_shaded(options.limits.sunlit_k) {
                json!({"already_shaded": true, "external_k": snap.external_k})
            } else {
                let occluder =
                    find_nearest_occluder(client, radius.unwrap_or(DEFAULT_SHADE_SEARCH_M)).await?;
                let geom = compute_anti_sun_shade_point(
                    client,
                    &occluder.ball_id,
                    clearance.unwrap_or(DEFAULT_SHADE_CLEARANCE_M),
                )
                .await?;
                let arrival = fly_point_guarded(
                    client,
                    geom.shade_point,
                    POINT_GAP_M,
                    true,
                    baseline_hull_damage,
                    options,
                )
                .await?;
                json!({
                    "occluder_ball_id": occluder.ball_id,
                    "occluder_type": occluder.type_name,
                    "shade_point": geom.shade_point,
                    "external_k": arrival.external_k,
                    "shaded": arrival.is_shaded(options.limits.sunlit_k),
                })
            }
        }
        Step::Wait { seconds } => {
            let total = Duration::from_secs_f64(seconds.max(0.0));
            let mut waited = Duration::ZERO;
            let step_chunk = options.poll_interval.max(Duration::from_millis(1));
            while waited < total {
                let slice = (total - waited).min(step_chunk);
                client.wait_event(&[], slice).await?;
                waited += slice;
                let snap = read_safety_snapshot(client, &options.limits).await?;
                if let SafetyVerdict::Refuse(reasons) =
                    evaluate_inflight(&snap, baseline_hull_damage, &options.limits)
                {
                    let _ = client.call("stop", json!({})).await;
                    bail!("aborted during wait: {}", reasons.join("; "));
                }
            }
            json!({"waited_s": seconds})
        }
        Step::Use { item_type } => {
            let item_id = find_cargo_item(client, item_type)
                .await?
                .with_context(|| format!("no \"{item_type}\" found in cargo"))?;
            let result = client.call("use_item", json!({"item_id": item_id})).await?;
            json!({"type": item_type, "result": result})
        }
        Step::Refuel { amount, .. } => {
            let result = client
                .call("refuel", json!({"amount": amount.unwrap_or(0)}))
                .await?;
            json!({"result": result})
        }
        Step::SetModuleOnline { module, online } => {
            let resolved = resolve_module(client, module).await?;
            let result = client
                .call(
                    "set_module_online",
                    json!({"module_id": resolved.module_id, "online": online}),
                )
                .await?;
            json!({"module": resolved.type_name, "online": online, "result": result})
        }
        Step::Dock { target, take, stay } => {
            let resolved = resolve_target(client, target).await?;
            let ports = client
                .call("list_dock_ports", json!({"ball_id": resolved.ball_id}))
                .await
                .unwrap_or_default();
            let mut dock_args = json!({"ball_id": resolved.ball_id});
            if let Some(pair) = ports["pairs"].as_array().and_then(|a| a.first())
                && pair.get("ship_port").is_some()
                && pair.get("target_port").is_some()
            {
                dock_args["ship_port"] = pair["ship_port"].clone();
                dock_args["target_port"] = pair["target_port"].clone();
            }
            let result = client.call("dock", dock_args).await?;
            if *take {
                let _ = client.call("take_from_dock", json!({"item_id": 0})).await?;
            }
            if !*stay {
                let _ = client.call("undock", json!({})).await?;
            }
            json!({"target_ball_id": resolved.ball_id, "stay": stay, "result": result})
        }
        Step::Undock {} => {
            let result = client.call("undock", json!({})).await?;
            json!({"result": result})
        }
        Step::Install { module_type } => {
            let item_id = find_cargo_item(client, module_type)
                .await?
                .with_context(|| format!("no \"{module_type}\" found in cargo"))?;
            let spots = client
                .call("list_fit_spots", json!({"item_id": item_id}))
                .await?;
            let spot = spots["spots"]
                .as_array()
                .and_then(|s| s.first())
                .with_context(|| format!("no interior fit spot available for \"{module_type}\""))?;
            let result = client
                .call(
                    "install_module",
                    json!({
                        "item_id": item_id,
                        "section_id": spot["section_id"],
                        "level": spot["level"],
                        "rotation": spot["rotation"],
                        "x": spot["x"],
                        "y": spot["y"],
                    }),
                )
                .await?;
            json!({"type": module_type, "result": result})
        }
        Step::InstallExterior {
            module_type,
            facing,
        } => {
            let item_id = find_cargo_item(client, module_type)
                .await?
                .with_context(|| format!("no \"{module_type}\" found in cargo"))?;
            let spots = client
                .call("list_exterior_spots", json!({"item_id": item_id, "offset": 0}))
                .await?;
            let spot = spots["spots"]
                .as_array()
                .into_iter()
                .flatten()
                .find(|s| facing.as_deref().is_none_or(|f| s["facing"].as_str() == Some(f)))
                .with_context(|| format!("no exterior fit spot available for \"{module_type}\""))?;
            let result = client
                .call(
                    "install_exterior_module",
                    json!({
                        "item_id": item_id,
                        "section_id": spot["section_id"],
                        "facing": spot["facing"],
                        "level": spot["level"],
                        "quarter_turns": spot["quarter_turns"],
                        "x": spot["x"],
                        "y": spot["y"],
                    }),
                )
                .await?;
            json!({"type": module_type, "result": result})
        }
        Step::Uninstall { module_type } => {
            let resolved = resolve_module(
                client,
                &crate::step::ModuleTarget::ByName(module_type.clone()),
            )
            .await?;
            let result = client
                .call("uninstall_module", json!({"module_id": resolved.module_id}))
                .await?;
            json!({"type": module_type, "result": result})
        }
        Step::Call {
            command, arguments, ..
        } => {
            let result = client.call(command, arguments.clone()).await?;
            json!({"command": command, "result": result})
        }
        other => bail!(
            "step {idx} ({}) is parsed and linted by gmind-mission, but is not yet executed by gmind run",
            other.kind()
        ),
    };

    Ok(StepOutcome {
        index: idx,
        step: step.kind().into(),
        status: "ok".into(),
        detail,
    })
}

async fn fly_point_guarded(
    client: &mut impl GhostClient,
    point: [f64; 3],
    gap_m: f64,
    stop_when_shaded: bool,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<SafetySnapshot> {
    client
        .call(
            "fly_to",
            json!({
                "ball_id": 0,
                "x": point[0],
                "y": point[1],
                "z": point[2],
                "distance": gap_m,
                "go_around": true,
            }),
        )
        .await
        .context("fly_to point failed")?;
    monitor_guided_flight(client, stop_when_shaded, baseline_hull_damage, options).await
}

async fn fly_object_guarded(
    client: &mut impl GhostClient,
    ball_id: &str,
    gap_m: f64,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<SafetySnapshot> {
    client
        .call(
            "fly_to",
            json!({
                "ball_id": ball_id,
                "distance": gap_m,
                "go_around": true,
            }),
        )
        .await
        .context("fly_to target failed")?;
    monitor_guided_flight(client, false, baseline_hull_damage, options).await
}

async fn monitor_guided_flight(
    client: &mut impl GhostClient,
    stop_when_shaded: bool,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<SafetySnapshot> {
    for _ in 0..options.max_flight_polls {
        client.wait_event(&[], options.poll_interval).await?;
        let snap = read_safety_snapshot(client, &options.limits).await?;
        if let SafetyVerdict::Refuse(reasons) =
            evaluate_inflight(&snap, baseline_hull_damage, &options.limits)
        {
            let _ = client.call("stop", json!({})).await;
            bail!("aborted flight for safety: {}", reasons.join("; "));
        }
        if stop_when_shaded && snap.is_shaded(options.limits.sunlit_k) {
            let _ = client.call("stop", json!({})).await;
            return Ok(snap);
        }
        let flight = client.call("get_flight_input", json!({})).await?;
        if flight["guided"]["flight"].is_null() {
            return Ok(snap);
        }
    }
    let _ = client.call("stop", json!({})).await;
    bail!("guided flight did not finish before safety poll timeout")
}

fn matching_loot_targets(nearby: &Value, object_type: Option<&str>) -> Vec<String> {
    nearby["objects"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|o| {
            object_type.is_none_or(|want| {
                o["type_name"]
                    .as_str()
                    .is_some_and(|n| n.eq_ignore_ascii_case(want))
            })
        })
        .filter(|o| {
            o["group_name"].as_str() == Some("Spawn Container")
                || o["type_name"].as_str().is_some_and(|n| {
                    n.contains("Container")
                        || n.contains("Cache")
                        || n.contains("Locker")
                        || n.contains("Tank")
                })
        })
        .filter_map(|o| {
            o["ball_id"]
                .as_str()
                .map(str::to_owned)
                .or_else(|| o["ball_id"].as_u64().map(|n| n.to_string()))
        })
        .collect()
}

async fn find_cargo_item(client: &mut impl GhostClient, type_name: &str) -> Result<Option<Value>> {
    let cargo = client.call("list_cargo", json!({})).await?;
    Ok(cargo["items"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|i| {
            i["type_name"]
                .as_str()
                .is_some_and(|n| n.eq_ignore_ascii_case(type_name))
        })
        .and_then(|i| i.get("item_id").cloned()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::step::parse_mission_str;
    use gmind_client::MockClient;

    fn seed_safe_space(client: &mut MockClient) {
        client.set_default(
            "get_ship_state",
            json!({
                "in_space": true,
                "ball_id": "self-1",
                "ship_name": "Starter",
                "type_name": "Reflex",
                "solar_system_id": 1,
                "position": [10_000.0, 0.0, 0.0],
                "speed": 0.0
            }),
        );
        client.set_default(
            "get_temperature",
            json!({"external": 520.0, "internal": 180.0, "overheat_at": 500.0}),
        );
        client.set_default(
            "get_shell_status",
            json!({"shell_points": 2.0, "shell_points_cap": 100.0}),
        );
        client.set_default(
            "get_vitals",
            json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 200.0, "capacitor_capacity": 200.0, "fuel": 400.0}),
        );
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default(
            "list_nearby",
            json!({
                "objects": [
                    {"ball_id": "ast-1", "category_name": "Asteroid", "type_name": "Silicate", "distance": 1_500.0}
                ]
            }),
        );
        client.set_default(
            "get_direction",
            json!({"direction": [1.0, 0.0, 0.0], "centre_distance": 1_700.0, "distance": 1_500.0}),
        );
        client.set_default(
            "list_landmarks",
            json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}),
        );
        client.set_default("fly_to", json!({"ok": true}));
        client.set_default("stop", json!({"ok": true}));
        client.set_default("get_flight_input", json!({"guided": {"flight": null}}));
    }

    #[tokio::test]
    async fn dry_run_plans_asteroid_shade_without_mutating() {
        let mut client = MockClient::new();
        client.set_holds_lease(false);
        client.set_strict_lease_check(true);
        seed_safe_space(&mut client);

        let steps = parse_mission_str(
            r#"[
                {"do": "travel", "target": {"category": "Asteroid"}, "shade": true},
                {"do": "wait", "seconds": 10}
            ]"#,
        )
        .unwrap();

        let report = run_mission(
            &mut client,
            &steps,
            &RunOptions {
                dry_run: true,
                poll_interval: Duration::ZERO,
                ..RunOptions::default()
            },
        )
        .await
        .unwrap();

        assert!(report.dry_run);
        assert_eq!(report.steps.len(), 2);
        assert_eq!(report.steps[0].detail["action"], "fly_to_shade");
        assert_eq!(report.steps[0].detail["target_ball_id"], "ast-1");
        assert!(!client.history().iter().any(|c| c.command == "fly_to"));
    }

    #[tokio::test]
    async fn live_run_flies_into_shade_and_waits() {
        let mut client = MockClient::new();
        client.set_holds_lease(true);
        client.set_strict_lease_check(true);
        seed_safe_space(&mut client);

        // Preflight reads sunlit (520 K); once the flight polls, external drops to 80 K (shaded).
        client.push_reply(
            "get_temperature",
            json!({"external": 520.0, "internal": 180.0, "overheat_at": 500.0}),
        );
        client.set_default(
            "get_temperature",
            json!({"external": 80.0, "internal": 140.0, "overheat_at": 500.0}),
        );

        let steps = parse_mission_str(
            r#"[
                {"do": "travel", "target": {"category": "Asteroid"}, "shade": true},
                {"do": "wait", "seconds": 1}
            ]"#,
        )
        .unwrap();

        let report = run_mission(
            &mut client,
            &steps,
            &RunOptions {
                dry_run: false,
                poll_interval: Duration::from_millis(500),
                ..RunOptions::default()
            },
        )
        .await
        .unwrap();

        assert_eq!(report.steps.len(), 2);
        assert_eq!(report.steps[0].detail["shaded"], true);
        let fly = client
            .history()
            .iter()
            .find(|c| c.command == "fly_to")
            .expect("should call fly_to");
        // Asteroid centre at [11700, 0, 0], radius 200, clearance 300 -> x = 12200.
        assert_eq!(fly.arguments["x"], json!(12_200.0));
        assert_eq!(fly.arguments["go_around"], json!(true));
    }

    #[tokio::test]
    async fn refuses_flight_when_player_is_within_25km() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        client.set_default(
            "list_ships",
            json!({"ships": [{"ball_id": "other-1", "npc": false, "pilot_name": "NearbyPilot", "distance": 12_000.0}]}),
        );

        let steps = parse_mission_str(r#"[{"do": "shade"}]"#).unwrap();
        let err = run_mission(&mut client, &steps, &RunOptions::default())
            .await
            .unwrap_err();
        assert!(format!("{err:#}").contains("NearbyPilot"));
        assert!(!client.history().iter().any(|c| c.command == "fly_to"));
    }

    #[tokio::test]
    async fn aborts_and_stops_when_ship_is_targeted_mid_flight() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        // Preflight is clear; first inflight poll reports an attacker.
        client.push_reply("list_ships", json!({"ships": []}));
        client.set_default(
            "list_ships",
            json!({"ships": [{"ball_id": "att-1", "npc": true, "type_name": "Raider", "distance": 18_000.0, "targeting_me": true}]}),
        );

        let steps = parse_mission_str(r#"[{"do": "shade"}]"#).unwrap();
        let err = run_mission(
            &mut client,
            &steps,
            &RunOptions {
                poll_interval: Duration::ZERO,
                ..RunOptions::default()
            },
        )
        .await
        .unwrap_err();
        assert!(format!("{err:#}").contains("aborted flight for safety"));
        assert!(client.history().iter().any(|c| c.command == "stop"));
    }

    #[tokio::test]
    async fn recharge_waits_until_target_mj_and_route_flies_to_point() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        client.set_default(
            "get_temperature",
            json!({"external": 90.0, "internal": 120.0, "overheat_at": 500.0}),
        );
        // Preflight reads 120 MJ, first recharge poll 150 MJ, second poll 210 MJ.
        client.push_reply(
            "get_vitals",
            json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 120.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
        );
        client.push_reply(
            "get_vitals",
            json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 150.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
        );
        client.set_default(
            "get_vitals",
            json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 210.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
        );

        let steps = parse_mission_str(
            r#"[
                {"do": "route", "point": [10500.0, 200.0, 0.0], "gap": 40},
                {"do": "recharge", "to": 200}
            ]"#,
        )
        .unwrap();

        let report = run_mission(
            &mut client,
            &steps,
            &RunOptions {
                poll_interval: Duration::ZERO,
                ..RunOptions::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(report.steps.len(), 2);
        assert_eq!(report.steps[1].detail["capacitor_mj"], json!(210.0));
    }

    #[tokio::test]
    async fn take_and_loot_nearby_resolve_objects_and_call_commands() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        client.set_default(
            "get_temperature",
            json!({"external": 85.0, "internal": 110.0, "overheat_at": 500.0}),
        );
        client.set_default(
            "list_nearby",
            json!({
                "objects": [
                    {"ball_id": "loose-1", "type_name": "Salvage Crate", "distance": 900.0},
                    {"ball_id": "box-1", "group_name": "Spawn Container", "type_name": "C-Container", "distance": 1200.0}
                ]
            }),
        );
        client.set_default("get_direction", json!({"distance": 900.0}));
        client.set_default("take", json!({"ok": true}));
        client.set_default("loot", json!({"ok": true}));

        let steps = parse_mission_str(
            r#"[
                {"do": "take_nearby", "type": "Salvage Crate", "count": 1},
                {"do": "loot_nearby", "type": "C-Container"}
            ]"#,
        )
        .unwrap();

        let report = run_mission(
            &mut client,
            &steps,
            &RunOptions {
                poll_interval: Duration::ZERO,
                ..RunOptions::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(report.steps[0].detail["taken"], json!(1));
        assert_eq!(report.steps[1].detail["looted"], json!(1));
        assert!(client.history().iter().any(|c| c.command == "take"));
        assert!(client.history().iter().any(|c| c.command == "loot"));
    }
}

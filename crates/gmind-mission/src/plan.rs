//! Two-phase mission execution (`plan` then `apply`, modelled on Terraform saved plans).
//!
//! `build_plan` resolves targets, checks ship requirements, applies the pilot's private local
//! overlay, runs safety preflight, and freezes a SHA-256 hashed `ExecutionPlan`. `apply_plan`
//! verifies the plan hash, re-checks overlay and ship state drift, and runs the exact previewed
//! steps under continuous safety monitoring.

use crate::lint::Severity;
use crate::mission::{
    Mission, check_mission_permissions, derive_mission_permissions, mission_sha256,
};
use crate::overlay::LocalOverlay;
use crate::resolve::{
    DEFAULT_SHADE_CLEARANCE_M, compute_anti_sun_shade_point, find_nearest_occluder, norm,
    resolve_mining_module, resolve_module, resolve_stargate, resolve_target, sub,
};
use crate::runner::{RunOptions, RunReport, StepOutcome, run_mission};
use crate::safety::{
    SafetyVerdict, ensure_certified, evaluate_preflight, read_safety_snapshot,
};
use crate::step::{MissionStep, Step, Target};
use anyhow::{Context, Result, bail};
use gmind_client::GhostClient;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::time::{SystemTime, UNIX_EPOCH};

/// Maximum distance (m) the ship may drift between `plan` and `apply` before requiring re-plan.
pub const MAX_APPLY_DRIFT_M: f64 = 5_000.0;

/// One resolved concrete step saved inside an `ExecutionPlan`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlannedStep {
    pub index: usize,
    pub original_kind: String,
    pub step: Step,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub destination: Option<[f64; 3]>,
    pub detail: Value,
}

/// Concrete, hashed execution plan written by `gmind plan` and consumed by `gmind apply`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionPlan {
    pub format: u32,
    pub plan_sha256: String,
    pub mission_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mission_name: Option<String>,
    pub allowed_scopes: Vec<String>,
    pub allowed_actions: Vec<String>,
    pub planned_at_epoch_s: u64,
    pub solar_system_id: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ship_ball_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ship_position: Option<[f64; 3]>,
    pub baseline_hull_damage: f64,
    pub overlay_sha256: String,
    #[serde(default)]
    pub required_salves: u64,
    pub steps: Vec<PlannedStep>,
}

impl ExecutionPlan {
    /// Computes the expected SHA-256 of the plan body (excluding the `plan_sha256` field itself).
    pub fn compute_hash(&self) -> Result<String> {
        let mut copy = self.clone();
        copy.plan_sha256.clear();
        let bytes = serde_json::to_vec(&copy)?;
        let mut hasher = Sha256::new();
        hasher.update(bytes);
        Ok(format!("{:x}", hasher.finalize()))
    }

    pub fn verify_hash(&self) -> Result<()> {
        let expected = self.compute_hash()?;
        if self.plan_sha256 != expected {
            bail!(
                "plan integrity check failed (expected {expected}, file has {}); re-run `gmind plan`",
                self.plan_sha256
            );
        }
        Ok(())
    }
}

/// Resolves `mission` read-only against live ship telemetry and `overlay`, returning a hashed
/// `ExecutionPlan` without claiming a writer lease or moving the ship.
pub async fn build_plan(
    client: &mut impl GhostClient,
    mission: &Mission,
    overlay: &LocalOverlay,
    options: &RunOptions,
) -> Result<ExecutionPlan> {
    if mission.steps.is_empty() {
        bail!("cannot plan an empty mission");
    }

    // Enforce top-of-file allow permission block if present.
    let perm_errors: Vec<String> = check_mission_permissions(mission)
        .into_iter()
        .filter(|d| d.severity == Severity::Error)
        .map(|d| d.message)
        .collect();
    if !perm_errors.is_empty() {
        bail!("mission permission check failed: {}", perm_errors.join("; "));
    }

    // Enforce stripped-verb shared-mission boundary.
    for (idx, ms) in mission.steps.iter().enumerate() {
        if ms.risk.has_any() {
            bail!(
                "step {idx} ({}) carries risk-override fields; refused in planned missions",
                ms.step.kind()
            );
        }
        if let Step::Call { command, .. } = &ms.step {
            if crate::lint::is_forbidden_raw_command(command) {
                bail!("step {idx} uses forbidden command `{command}`; unconditionally refused");
            }
            if !options.allow_raw_call {
                bail!("step {idx} uses raw `call`; forbidden in shared missions");
            }
        }
    }

    let limits = overlay.tighten_limits(options.limits.clone());
    let snap = read_safety_snapshot(client, &limits).await?;

    let mut refusals = match evaluate_preflight(&snap, &limits) {
        SafetyVerdict::Safe => Vec::new(),
        SafetyVerdict::Refuse(r) => r,
    };
    refusals.extend(overlay.check_snapshot(&snap));
    if !refusals.is_empty() {
        bail!("plan refused by safety preflight: {}", refusals.join("; "));
    }

    // Check ship/cargo requirements declared by the mission.
    check_requirements(client, mission, &snap).await?;

    let mut planned_steps = Vec::with_capacity(mission.steps.len());
    for (idx, ms) in mission.steps.iter().enumerate() {
        let planned = resolve_step_for_plan(client, idx, &ms.step, &snap, overlay, &limits).await?;
        planned_steps.push(planned);
    }

    // Pre-apply safety and resource checks: reject missions ending sunlit with no cover,
    // exceeding free hold capacity, or requiring more Thermal Salves than currently aboard.
    let required_salves = check_pre_apply_safety(
        client,
        &planned_steps,
        &snap,
        &limits,
        mission.requires.min_salves.unwrap_or(0),
    )
    .await?;

    let (used_scopes, used_actions) = derive_mission_permissions(&mission.steps);
    let allowed_scopes = match &mission.allow {
        Some(a) if !a.scopes.is_empty() => a.scopes.clone(),
        _ => used_scopes.into_iter().collect(),
    };
    let allowed_actions = match &mission.allow {
        Some(a) if !a.actions.is_empty() => a.actions.clone(),
        _ => used_actions.into_iter().collect(),
    };

    let now_s = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let mut plan = ExecutionPlan {
        format: 1,
        plan_sha256: String::new(),
        mission_sha256: mission_sha256(mission)?,
        mission_name: mission.name.clone(),
        allowed_scopes,
        allowed_actions,
        planned_at_epoch_s: now_s,
        solar_system_id: snap.solar_system_id,
        ship_ball_id: snap.ship_ball_id,
        ship_position: snap.position,
        baseline_hull_damage: snap.hull_damage,
        overlay_sha256: overlay.sha256()?,
        required_salves,
        steps: planned_steps,
    };
    plan.plan_sha256 = plan.compute_hash()?;
    Ok(plan)
}

async fn count_salves_in_cargo(client: &mut impl GhostClient) -> Result<u32> {
    let cargo = client.call("list_cargo", json!({})).await?;
    Ok(u32::try_from(count_salves_from_value(&cargo)).unwrap_or(u32::MAX))
}

fn count_salves_from_value(cargo: &Value) -> u64 {
    cargo["items"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|i| {
            i["type_name"]
                .as_str()
                .is_some_and(|n| n.eq_ignore_ascii_case("Thermal Salve"))
        })
        .map(|i| i["quantity"].as_f64().unwrap_or(0.0).max(0.0) as u64)
        .sum()
}

fn cargo_qty_and_unit_vol(cargo: &Value, item_name: &str) -> (f64, f64) {
    let mut qty = 0.0f64;
    let mut unit_vol: Option<f64> = None;
    for item in cargo["items"].as_array().into_iter().flatten() {
        if item["type_name"]
            .as_str()
            .is_some_and(|n| n.eq_ignore_ascii_case(item_name))
        {
            qty += item["quantity"].as_f64().unwrap_or(0.0).max(0.0);
            if unit_vol.is_none() {
                unit_vol = item["volume"]
                    .as_f64()
                    .or_else(|| item["unit_volume"].as_f64())
                    .filter(|&v| v > 0.0);
            }
        }
    }
    (qty, unit_vol.unwrap_or(0.1))
}

/// Enforces pre-apply safety and resource checks on a planned mission:
/// 1. Rejects missions that end sunlit with no certified shade or dock cover.
/// 2. Rejects cargo-collecting/crafting missions that exceed available hold capacity.
/// 3. Rejects missions requiring more Thermal Salves than currently aboard.
pub(crate) async fn check_pre_apply_safety(
    client: &mut impl GhostClient,
    steps: &[PlannedStep],
    snap: &crate::safety::SafetySnapshot,
    limits: &crate::safety::SafetyLimits,
    declared_min_salves: u64,
) -> Result<u64> {
    let mut covered = snap.is_shaded(limits.sunlit_k);
    let mut cursor_pos = snap.position;
    let mut estimated_salves = 0u64;
    let mut touches_cargo = false;

    for ps in steps {
        let action = ps.detail["action"].as_str().unwrap_or("");
        match &ps.step {
            Step::Shade { .. } | Step::WreckRound { .. } => {
                if matches!(ps.step, Step::WreckRound { .. }) {
                    estimated_salves = estimated_salves.saturating_add(1);
                    touches_cargo = true;
                }
                covered = true;
            }
            Step::Dock { stay, .. } => {
                covered = *stay;
            }
            Step::Travel { shade, .. } => {
                let dest_shaded = *shade == Some(true) || action == "fly_to_shade";
                if let (Some(from), Some(to)) = (cursor_pos, ps.destination) {
                    let dist_m = norm(sub(to, from));
                    // Long sunlit legs (> 45 s at Leap cruise, ~67 km) require Thermal Salves.
                    if (!covered || !dest_shaded) && dist_m > 60_000.0 {
                        let leg_s = dist_m / 1_500.0;
                        let need = ((leg_s / 55.0).ceil() as u64).max(1);
                        estimated_salves = estimated_salves.saturating_add(need);
                    }
                    cursor_pos = Some(to);
                }
                covered = dest_shaded;
            }
            Step::Route { point, .. } => {
                let dest_shaded = action == "fly_to_shade";
                if let Some(from) = cursor_pos {
                    let dist_m = norm(sub(*point, from));
                    if (!covered || !dest_shaded) && dist_m > 60_000.0 {
                        let leg_s = dist_m / 1_500.0;
                        let need = ((leg_s / 55.0).ceil() as u64).max(1);
                        estimated_salves = estimated_salves.saturating_add(need);
                    }
                }
                cursor_pos = Some(*point);
                covered = dest_shaded;
            }
            Step::Cast { .. } => {
                let dest_k = ps.detail["external_k"].as_f64();
                let dest_shaded = dest_k.is_some_and(|k| k < limits.sunlit_k);
                if dest_k.is_some_and(|k| k >= limits.sunlit_k) {
                    estimated_salves = estimated_salves.saturating_add(1);
                }
                if let Some(to) = ps.destination {
                    cursor_pos = Some(to);
                }
                covered = dest_shaded;
            }
            Step::Harvest { .. } => {
                touches_cargo = true;
                if !covered {
                    estimated_salves = estimated_salves.saturating_add(1);
                }
                covered = false;
            }
            Step::Extract { cast_away, .. } => {
                touches_cargo = true;
                estimated_salves = estimated_salves.saturating_add(1);
                covered = *cast_away != Some(false);
            }
            Step::Craft { .. } | Step::TakeNearby { .. } | Step::LootNearby { .. } => {
                touches_cargo = true;
            }
            Step::Use { item_type } if item_type.eq_ignore_ascii_case("Thermal Salve") => {
                estimated_salves = estimated_salves.saturating_add(1);
            }
            Step::LaidCast { .. } | Step::Jump { .. } | Step::ScoutSystem { .. } | Step::KiteDrill { .. } => {
                covered = false;
            }
            _ => {
                if ps.original_kind == "shade" || action == "already_shaded" {
                    covered = true;
                }
            }
        }
    }

    if !covered {
        bail!(
            "plan refused: mission ends sunlit with no certified shade or dock cover; add a shade step or travel with shade=true"
        );
    }

    let required_salves = declared_min_salves.max(estimated_salves);
    if required_salves > 0 || touches_cargo {
        if let Ok(cargo) = client.call("list_cargo", json!({})).await {
            let salves_aboard = count_salves_from_value(&cargo);
            if required_salves > 0 && salves_aboard < required_salves {
                bail!(
                    "plan refused: mission requires at least {required_salves} Thermal Salve(s), only {salves_aboard} aboard"
                );
            }

            if touches_cargo
                && let Some(containers) = cargo["containers"].as_array()
                && !containers.is_empty()
            {
                let max_free_m3 = containers
                    .iter()
                    .filter_map(|c| c["free"].as_f64())
                    .fold(0.0f64, f64::max);
                let mut needed_m3 = 0.0f64;
                for ps in steps {
                    match &ps.step {
                        Step::Harvest { kind, stock, .. } => {
                            let (have, uvol) = cargo_qty_and_unit_vol(&cargo, kind);
                            needed_m3 += (*stock - have).max(0.0) * uvol;
                        }
                        Step::Extract { want, .. } => {
                            if let Some(target_qty) = want {
                                let (have, uvol) = cargo_qty_and_unit_vol(&cargo, "Crude Matter");
                                needed_m3 += (*target_qty - have).max(0.0) * uvol;
                            } else {
                                needed_m3 += 1.0;
                            }
                        }
                        Step::TakeNearby { .. } | Step::LootNearby { .. } => {
                            needed_m3 += 1.0;
                        }
                        Step::Craft { runs, .. } => {
                            needed_m3 += runs.unwrap_or(1) as f64 * 0.1;
                        }
                        _ => {}
                    }
                }
                if max_free_m3 <= 0.01 || needed_m3 > max_free_m3 {
                    bail!(
                        "plan refused: mission cargo demand ({needed_m3:.1} m3) exceeds available hold capacity ({max_free_m3:.1} m3 free)"
                    );
                }
            }
        } else if required_salves > 0 {
            bail!(
                "plan refused: cannot verify {required_salves} required Thermal Salve(s) (list_cargo unavailable)"
            );
        }
    }

    Ok(required_salves)
}

pub(crate) async fn check_requirements(
    client: &mut impl GhostClient,
    mission: &Mission,
    snap: &crate::safety::SafetySnapshot,
) -> Result<()> {
    if !mission.requires.modules.is_empty() {
        for req_mod in &mission.requires.modules {
            resolve_module(client, &crate::step::ModuleTarget::ByName(req_mod.clone()))
                .await
                .with_context(|| format!("mission requirement not met: missing module \"{req_mod}\""))?;
        }
    }
    let fuel = snap.fuel.unwrap_or(0.0);
    if let Some(min_fuel) = mission.requires.min_fuel
        && fuel < min_fuel
    {
        bail!("mission requirement not met: fuel {fuel:.1} is below required {min_fuel:.1}");
    }
    if let Some(min_salves) = mission.requires.min_salves {
        let cargo = client.call("list_cargo", json!({})).await?;
        let count: u64 = cargo["items"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|i| {
                i["type_name"]
                    .as_str()
                    .is_some_and(|n| n.eq_ignore_ascii_case("Thermal Salve"))
            })
            .map(|i| i["quantity"].as_f64().unwrap_or(0.0).max(0.0) as u64)
            .sum();
        if count < min_salves {
            bail!(
                "mission requirement not met: {count} Thermal Salve(s) in cargo, mission requires >= {min_salves}"
            );
        }
    }
    Ok(())
}

pub(crate) async fn resolve_step_for_plan(
    client: &mut impl GhostClient,
    idx: usize,
    step: &Step,
    snap: &crate::safety::SafetySnapshot,
    overlay: &LocalOverlay,
    limits: &crate::safety::SafetyLimits,
) -> Result<PlannedStep> {
    let (concrete, dest, detail) = match step {
        Step::Travel {
            target: Some(target),
            gap,
            shade,
            ..
        } => {
            let resolved = resolve_target(client, target).await?;
            let concrete = Step::Travel {
                target: Some(Target::ByBallId(resolved.ball_id.clone())),
                point: None,
                gap: *gap,
                shade: *shade,
                expect: None,
                fallback: None,
            };
            if *shade == Some(true) {
                let geom = compute_anti_sun_shade_point(
                    client,
                    &resolved.ball_id,
                    gap.unwrap_or(DEFAULT_SHADE_CLEARANCE_M),
                )
                .await?;
                if let Some(reason) = overlay.check_destination(snap.solar_system_id, geom.shade_point)
                {
                    bail!("step {idx} destination blocked by local overlay: {reason}");
                }
                let detail = json!({
                    "action": "fly_to_shade",
                    "target_ball_id": resolved.ball_id,
                    "target_type": resolved.type_name,
                    "shade_point": geom.shade_point,
                    "flight_distance_m": geom.distance_from_ship_m.round(),
                });
                (concrete, Some(geom.shade_point), detail)
            } else {
                let detail = json!({
                    "action": "fly_to_object",
                    "target_ball_id": resolved.ball_id,
                    "target_type": resolved.type_name,
                    "distance_m": resolved.distance_m.round(),
                });
                (concrete, None, detail)
            }
        }
        Step::Travel {
            point: Some(p),
            gap,
            ..
        }
        | Step::Route { point: p, gap } => {
            if let Some(reason) = overlay.check_destination(snap.solar_system_id, *p) {
                bail!("step {idx} destination blocked by local overlay: {reason}");
            }
            (
                step.clone(),
                Some(*p),
                json!({"action": "fly_to_point", "point": p, "gap_m": gap.unwrap_or(50.0)}),
            )
        }
        Step::Shade { radius, clearance } => {
            if snap.is_shaded(limits.sunlit_k) {
                (
                    Step::Wait { seconds: 0.0 },
                    None,
                    json!({"action": "already_shaded", "external_k": snap.external_k}),
                )
            } else {
                let occluder =
                    find_nearest_occluder(client, radius.unwrap_or(30_000.0)).await?;
                let geom = compute_anti_sun_shade_point(
                    client,
                    &occluder.ball_id,
                    clearance.unwrap_or(DEFAULT_SHADE_CLEARANCE_M),
                )
                .await?;
                if let Some(reason) = overlay.check_destination(snap.solar_system_id, geom.shade_point)
                {
                    bail!("step {idx} shade point blocked by local overlay: {reason}");
                }
                let concrete = Step::Travel {
                    target: Some(Target::ByBallId(occluder.ball_id.clone())),
                    point: None,
                    gap: *clearance,
                    shade: Some(true),
                    expect: None,
                    fallback: None,
                };
                let detail = json!({
                    "action": "fly_to_shade",
                    "occluder_ball_id": occluder.ball_id,
                    "occluder_type": occluder.type_name,
                    "shade_point": geom.shade_point,
                    "flight_distance_m": geom.distance_from_ship_m.round(),
                });
                (concrete, Some(geom.shade_point), detail)
            }
        }
        Step::Cast {
            gate_to,
            point,
            target_id,
            refuel,
            ..
        } => {
            let (quote_args, dest_pos, label) = if let Some(g) = gate_to {
                let gate = resolve_stargate(client, g).await?;
                let tid = gate
                    .target_id
                    .with_context(|| format!("Stargate to \"{g}\" has no cast target_id"))?;
                (json!({"target_id": tid}), None, format!("gate_to:{g}"))
            } else if let Some(p) = point {
                if let Some(reason) = overlay.check_destination(snap.solar_system_id, *p) {
                    bail!("step {idx} cast destination blocked by local overlay: {reason}");
                }
                let here = snap.position.unwrap_or([0.0; 3]);
                let dist = norm(sub(*p, here));
                (
                    json!({"target_id": 0, "x": p[0], "y": p[1], "z": p[2], "distance": dist}),
                    Some(*p),
                    "point".to_owned(),
                )
            } else if let Some(tid) = target_id {
                (json!({"target_id": tid}), None, format!("target_id:{tid}"))
            } else {
                bail!("cast step {idx} requires gate_to, point, or target_id");
            };
            let quote = client.call("get_cast_quote", quote_args).await?;
            let spread = quote["landing_spread"].as_f64().unwrap_or(0.0);
            let arrival = quote["arrival"].as_f64().unwrap_or(0.0);
            let dest_k = quote["external_k"]
                .as_f64()
                .unwrap_or(snap.external_k);
            if quote["castable"] == false || arrival < 0.95 {
                bail!(
                    "cast quote not acceptable for {label}: castable={}, arrival={arrival:.2}",
                    quote["castable"]
                );
            }
            let salves = count_salves_in_cargo(client).await.unwrap_or(0);
            ensure_certified(
                "cast",
                snap.certify_cast(dest_pos, spread, dest_k, salves, &overlay.avoid_zones),
            )?;
            (
                step.clone(),
                dest_pos,
                json!({
                    "action": "cast",
                    "destination": label,
                    "arrival": arrival,
                    "landing_spread_m": spread,
                    "external_k": dest_k,
                    "refuel": refuel,
                }),
            )
        }
        Step::Jump { gate_to, target } => {
            ensure_certified(
                "jump",
                crate::safety::certify_jump_live(client, snap, &overlay.avoid_zones).await,
            )?;
            let (ball_id, label) = if let Some(g) = gate_to {
                let gate = resolve_stargate(client, g).await?;
                let bid = gate
                    .ball_id
                    .with_context(|| format!("Stargate to \"{g}\" not on local overview"))?;
                (bid, format!("gate_to:{g}"))
            } else if let Some(t) = target {
                let resolved = resolve_target(client, t).await?;
                (resolved.ball_id, t.describe())
            } else {
                bail!("jump step {idx} requires gate_to or target");
            };
            (
                step.clone(),
                None,
                json!({"action": "jump", "gate_ball_id": ball_id, "label": label}),
            )
        }
        Step::Harvest {
            kind,
            target,
            stock,
            ..
        } => {
            let miner = resolve_mining_module(client).await?;
            let rock = match target {
                Some(t) => resolve_target(client, t).await?,
                None => {
                    resolve_target(
                        client,
                        &crate::step::Target::ByType(crate::step::TypeTarget {
                            type_name: kind.clone(),
                            max_distance: None,
                        }),
                    )
                    .await?
                }
            };
            ensure_certified(
                "harvest",
                crate::safety::certify_start_mining_live(
                    client,
                    snap,
                    &rock.ball_id,
                    None,
                    &overlay.avoid_zones,
                )
                .await,
            )?;
            (
                step.clone(),
                None,
                json!({
                    "action": "harvest",
                    "module": miner.type_name,
                    "rock_ball_id": rock.ball_id,
                    "rock_type": rock.type_name,
                    "stock": stock,
                }),
            )
        }
        Step::Craft {
            module,
            module_id,
            recipe_id,
            runs,
            fit,
            ..
        } => {
            let mtarget = match (module, module_id) {
                (Some(m), _) => m.clone(),
                (None, Some(id)) => crate::step::ModuleTarget::ById(*id),
                (None, None) => bail!("craft step {idx} requires module or module_id"),
            };
            let resolved = resolve_module(client, &mtarget).await?;
            (
                step.clone(),
                None,
                json!({
                    "action": "craft",
                    "module": resolved.type_name,
                    "module_id": resolved.module_id,
                    "recipe_id": recipe_id,
                    "runs": runs,
                    "fit": fit,
                }),
            )
        }
        other => (other.clone(), None, json!({"action": other.kind()})),
    };

    Ok(PlannedStep {
        index: idx,
        original_kind: step.kind().to_owned(),
        step: concrete,
        destination: dest,
        detail,
    })
}

/// Executes a previously generated `ExecutionPlan` after verifying its SHA-256 hash, confirming
/// local overlay and ship state have not materially drifted, and enforcing safety limits.
pub async fn apply_plan(
    client: &mut impl GhostClient,
    plan: &ExecutionPlan,
    overlay: &LocalOverlay,
    options: &RunOptions,
) -> Result<RunReport> {
    plan.verify_hash()?;

    let current_overlay_hash = overlay.sha256()?;
    if current_overlay_hash != plan.overlay_sha256 {
        bail!("local overlay changed since plan was created; re-run `gmind plan` before applying");
    }

    let limits = overlay.tighten_limits(options.limits.clone());
    let snap = read_safety_snapshot(client, &limits).await?;

    if snap.solar_system_id != plan.solar_system_id {
        bail!(
            "ship changed solar system ({} -> {}) since plan was created; re-run `gmind plan`",
            plan.solar_system_id,
            snap.solar_system_id
        );
    }
    if snap.ship_ball_id != plan.ship_ball_id {
        bail!("active ship changed since plan was created; re-run `gmind plan`");
    }
    if let (Some(was), Some(now)) = (plan.ship_position, snap.position) {
        let drift = norm(sub(now, was));
        if drift > MAX_APPLY_DRIFT_M {
            bail!(
                "ship moved {:.0} m since plan was created (limit {:.0} m); re-run `gmind plan`",
                drift,
                MAX_APPLY_DRIFT_M
            );
        }
    }
    if snap.hull_damage > plan.baseline_hull_damage + 0.5 {
        bail!("hull damage increased since plan was created; re-run `gmind plan`");
    }

    let overlay_refusals = overlay.check_snapshot(&snap);
    if !overlay_refusals.is_empty() {
        bail!(
            "apply refused by local overlay: {}",
            overlay_refusals.join("; ")
        );
    }

    // Re-check every planned destination against the local overlay before moving.
    for ps in &plan.steps {
        if let Some(dest) = ps.destination
            && let Some(reason) = overlay.check_destination(snap.solar_system_id, dest)
        {
            bail!("apply refused at step {}: {reason}", ps.index);
        }
    }

    // Re-run pre-apply sunlit-end, hold-capacity, and Thermal Salve checks against live cargo/space.
    let _ = check_pre_apply_safety(client, &plan.steps, &snap, &limits, plan.required_salves).await?;

    let mission_steps: Vec<MissionStep> = plan
        .steps
        .iter()
        .map(|ps| MissionStep::new(ps.step.clone()))
        .collect();
    let mut exec_opts = options.clone();
    exec_opts.dry_run = false;
    exec_opts.limits = limits;
    exec_opts.avoid_zones = overlay.avoid_zones.clone();

    let report = run_mission(client, &mission_steps, &exec_opts).await?;
    Ok(RunReport {
        dry_run: false,
        preflight: report.preflight,
        steps: report
            .steps
            .into_iter()
            .zip(plan.steps.iter())
            .map(|(mut out, ps)| {
                out.step = ps.original_kind.clone();
                StepOutcome { ..out }
            })
            .collect(),
    })
}

/// Per-step difference between two concrete `ExecutionPlan`s.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct StepPlanDiff {
    pub index: usize,
    pub change: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub destination_delta_m: Option<f64>,
}

/// Structured diff between an old and a new `ExecutionPlan` (`gmind plan --diff OLD.plan.json`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PlanDiff {
    pub identical_plan: bool,
    pub mission_changed: bool,
    pub overlay_changed: bool,
    pub scopes_added: Vec<String>,
    pub scopes_removed: Vec<String>,
    pub actions_added: Vec<String>,
    pub actions_removed: Vec<String>,
    pub step_diffs: Vec<StepPlanDiff>,
}

/// Compares two resolved `ExecutionPlan`s, surfacing scope changes, overlay changes, and concrete
/// resolved destination or target deltas before applying.
pub fn diff_plans(old: &ExecutionPlan, new: &ExecutionPlan) -> PlanDiff {
    use std::collections::BTreeSet;
    let old_scopes: BTreeSet<&str> = old.allowed_scopes.iter().map(String::as_str).collect();
    let new_scopes: BTreeSet<&str> = new.allowed_scopes.iter().map(String::as_str).collect();
    let old_actions: BTreeSet<&str> = old.allowed_actions.iter().map(String::as_str).collect();
    let new_actions: BTreeSet<&str> = new.allowed_actions.iter().map(String::as_str).collect();

    let scopes_added: Vec<String> = new_scopes
        .difference(&old_scopes)
        .map(|s| (*s).to_owned())
        .collect();
    let scopes_removed: Vec<String> = old_scopes
        .difference(&new_scopes)
        .map(|s| (*s).to_owned())
        .collect();
    let actions_added: Vec<String> = new_actions
        .difference(&old_actions)
        .map(|s| (*s).to_owned())
        .collect();
    let actions_removed: Vec<String> = old_actions
        .difference(&new_actions)
        .map(|s| (*s).to_owned())
        .collect();

    let mut step_diffs = Vec::new();
    let max_len = old.steps.len().max(new.steps.len());
    for i in 0..max_len {
        match (old.steps.get(i), new.steps.get(i)) {
            (Some(a), Some(b)) => {
                let delta_m = match (a.destination, b.destination) {
                    (Some(pa), Some(pb)) => {
                        let d = norm(sub(pb, pa));
                        (d > 1.0).then_some(d)
                    }
                    _ => None,
                };
                if a.original_kind != b.original_kind || a.step != b.step || delta_m.is_some() {
                    let mut msg = format!(
                        "~ step {}: {} ({}) -> {} ({})",
                        i + 1,
                        a.original_kind,
                        a.detail,
                        b.original_kind,
                        b.detail
                    );
                    if let Some(d) = delta_m {
                        msg.push_str(&format!(" [destination shifted {:.0} m]", d));
                    }
                    step_diffs.push(StepPlanDiff {
                        index: i,
                        change: msg,
                        destination_delta_m: delta_m,
                    });
                }
            }
            (None, Some(b)) => step_diffs.push(StepPlanDiff {
                index: i,
                change: format!("+ step {}: {} ({})", i + 1, b.original_kind, b.detail),
                destination_delta_m: None,
            }),
            (Some(a), None) => step_diffs.push(StepPlanDiff {
                index: i,
                change: format!("- step {}: {} ({})", i + 1, a.original_kind, a.detail),
                destination_delta_m: None,
            }),
            (None, None) => {}
        }
    }

    PlanDiff {
        identical_plan: old.plan_sha256 == new.plan_sha256,
        mission_changed: old.mission_sha256 != new.mission_sha256,
        overlay_changed: old.overlay_sha256 != new.overlay_sha256,
        scopes_added,
        scopes_removed,
        actions_added,
        actions_removed,
        step_diffs,
    }
}

/// Renders a `PlanDiff` into concise plain text for `gmind plan --diff`.
pub fn format_plan_diff(diff: &PlanDiff) -> String {
    let mut out = String::new();
    if diff.identical_plan {
        out.push_str("Plan diff: identical (no changes).\n");
        return out;
    }
    out.push_str(&format!(
        "Plan diff (mission_changed={}, overlay_changed={}):\n",
        diff.mission_changed, diff.overlay_changed
    ));
    if !diff.scopes_added.is_empty() {
        out.push_str(&format!(
            "  ATTENTION - scopes added: {}\n",
            diff.scopes_added.join(", ")
        ));
    }
    if !diff.scopes_removed.is_empty() {
        out.push_str(&format!(
            "  Scopes removed: {}\n",
            diff.scopes_removed.join(", ")
        ));
    }
    if !diff.actions_added.is_empty() {
        out.push_str(&format!(
            "  ATTENTION - actions added: {}\n",
            diff.actions_added.join(", ")
        ));
    }
    if !diff.actions_removed.is_empty() {
        out.push_str(&format!(
            "  Actions removed: {}\n",
            diff.actions_removed.join(", ")
        ));
    }
    if diff.step_diffs.is_empty() {
        out.push_str("  Steps: unchanged (metadata or ship timestamp changed).\n");
    } else {
        for sd in &diff.step_diffs {
            out.push_str(&format!("  {}\n", sd.change));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mission::parse_mission_doc_str;
    use crate::overlay::AvoidZone;
    use gmind_client::MockClient;
    use std::time::Duration;

    fn seed_space(client: &mut MockClient) {
        client.set_default(
            "get_ship_state",
            json!({
                "in_space": true,
                "ball_id": "self-1",
                "ship_name": "Tribe Scout",
                "type_name": "Reflex",
                "solar_system_id": 30000001,
                "position": [10_000.0, 0.0, 0.0],
                "speed": 0.0
            }),
        );
        client.set_default(
            "get_temperature",
            json!({"external": 520.0, "internal": 150.0, "overheat_at": 500.0}),
        );
        client.set_default(
            "get_shell_status",
            json!({"shell_points": 2.0, "shell_points_cap": 100.0}),
        );
        client.set_default(
            "get_vitals",
            json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 500.0}),
        );
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default(
            "list_nearby",
            json!({"objects": [{"ball_id": "ast-1", "category_name": "Asteroid", "type_name": "Silicate", "distance": 1_500.0}]}),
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
    async fn plan_blocks_destination_in_local_avoid_zone() {
        let mut client = MockClient::new();
        seed_space(&mut client);
        let mission = parse_mission_doc_str(
            "mission \"Safe Shade\"\nallow scopes observe, nav, ship\n---\ntravel category:Asteroid shade\n",
        )
        .unwrap();
        let overlay = LocalOverlay {
            avoid_zones: vec![AvoidZone {
                name: "Spy Trap".into(),
                solar_system_id: Some(30000001),
                position: [12_200.0, 0.0, 0.0],
                radius_m: 1_000.0,
            }],
            ..LocalOverlay::default()
        };
        let err = build_plan(&mut client, &mission, &overlay, &RunOptions::default())
            .await
            .unwrap_err();
        assert!(format!("{err:#}").contains("Spy Trap"));
    }

    #[tokio::test]
    async fn plan_then_apply_executes_exact_resolved_point_and_detects_tampering_or_drift() {
        let mut client = MockClient::new();
        seed_space(&mut client);
        let mission = parse_mission_doc_str(
            "mission \"Safe Shade\"\nallow scopes observe, nav, ship\n---\ntravel category:Asteroid shade\n",
        )
        .unwrap();
        let overlay = LocalOverlay::default();
        let opts = RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        };

        let plan = build_plan(&mut client, &mission, &overlay, &opts)
            .await
            .unwrap();
        assert_eq!(plan.steps[0].destination, Some([12_200.0, 0.0, 0.0]));

        // Tampering with the saved plan fails hash verification.
        let mut tampered = plan.clone();
        tampered.steps[0].destination = Some([99_999.0, 0.0, 0.0]);
        assert!(apply_plan(&mut client, &tampered, &overlay, &opts).await.is_err());

        // Applying cleanly flies to the exact frozen coordinates.
        let report = apply_plan(&mut client, &plan, &overlay, &opts)
            .await
            .unwrap();
        assert_eq!(report.steps.len(), 1);
        let fly = client
            .history()
            .iter()
            .find(|c| c.command == "fly_to")
            .unwrap();
        assert_eq!(fly.arguments["x"], json!(12_200.0));
    }

    #[tokio::test]
    async fn a_plan_keeps_the_object_whose_shade_a_step_flies_to_and_a_travel_a_travel() {
        let mut client = MockClient::new();
        seed_space(&mut client);
        let steps = "travel point 20000 0 0\nroute 20000 0 0\nshade clearance=400\ntravel category:Asteroid shade";
        let mission = format!("mission \"Ways\"\nallow scopes observe, nav, ship\n---\n{steps}\n");
        let mission = parse_mission_doc_str(&mission).unwrap();
        let opts = RunOptions::default();
        let plan = build_plan(&mut client, &mission, &LocalOverlay::default(), &opts).await.unwrap();
        let ways: Vec<_> = plan.steps.iter().map(|planned| match &planned.step {
            Step::Travel { target: Some(Target::ByBallId(id)), gap, shade: Some(true), .. } => {
                format!("shade of {id} at {gap:?}")
            }
            Step::Travel { point: Some(_), .. } => "travel".into(),
            other => other.kind().into(),
        }).collect();
        assert_eq!(ways, ["travel", "route", "shade of ast-1 at Some(400.0)", "shade of ast-1 at None"]);
    }

    #[tokio::test]
    async fn pre_apply_rejects_sunlit_end_hold_overflow_and_insufficient_salves() {
        // 1. Sunlit end with no cover is rejected by build_plan.
        let mut client = MockClient::new();
        seed_space(&mut client);
        let sunlit_mission = parse_mission_doc_str(
            "mission \"Unsafe Sunlit\"\nallow scopes observe, nav, ship\n---\nroute 20000 0 0\n",
        )
        .unwrap();
        let err = build_plan(&mut client, &sunlit_mission, &LocalOverlay::default(), &RunOptions::default())
            .await
            .unwrap_err();
        assert!(format!("{err:#}").contains("ends sunlit"), "{err:#}");

        // 2. Mission exceeding hold capacity is rejected by build_plan.
        let mut client2 = MockClient::new();
        seed_space(&mut client2);
        client2.set_default(
            "get_temperature",
            json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
        );
        client2.set_default(
            "list_modules",
            json!({"modules": [{"module_id": 11, "type_name": "Cutting Laser"}]}),
        );
        client2.set_default(
            "list_cargo",
            json!({
                "items": [{"type_name": "Thermal Salve", "quantity": 5.0}],
                "containers": [{"free": 2.0}]
            }),
        );
        let harvest_mission = parse_mission_doc_str(
            "mission \"Overfull\"\nallow scopes observe, nav, cargo, ship, industry\n---\nharvest Silicate stock=500\nshade\n",
        )
        .unwrap();
        let err2 = build_plan(&mut client2, &harvest_mission, &LocalOverlay::default(), &RunOptions::default())
            .await
            .unwrap_err();
        assert!(format!("{err2:#}").contains("hold capacity"), "{err2:#}");

        // 3. Mission requiring more Thermal Salves than aboard is rejected by both build_plan and apply_plan.
        let mut client3 = MockClient::new();
        seed_space(&mut client3);
        client3.set_default(
            "list_cargo",
            json!({
                "items": [{"type_name": "Thermal Salve", "quantity": 1.0}],
                "containers": [{"free": 500.0}]
            }),
        );
        let long_sun_mission = parse_mission_doc_str(
            "mission \"Long Sunlit Leg\"\nrequire salves >= 3\nallow scopes observe, nav, ship\n---\ntravel category:Asteroid shade\n",
        )
        .unwrap();
        let err3 = build_plan(&mut client3, &long_sun_mission, &LocalOverlay::default(), &RunOptions::default())
            .await
            .unwrap_err();
        assert!(format!("{err3:#}").contains("Thermal Salve"), "{err3:#}");

        // Plan succeeds with 3 salves aboard, then apply_plan rejects if cargo drops to 1 salve before apply.
        client3.set_default(
            "list_cargo",
            json!({
                "items": [{"type_name": "Thermal Salve", "quantity": 3.0}],
                "containers": [{"free": 500.0}]
            }),
        );
        let plan = build_plan(&mut client3, &long_sun_mission, &LocalOverlay::default(), &RunOptions::default())
            .await
            .unwrap();
        assert_eq!(plan.required_salves, 3);
        client3.set_default(
            "list_cargo",
            json!({
                "items": [{"type_name": "Thermal Salve", "quantity": 1.0}],
                "containers": [{"free": 500.0}]
            }),
        );
        let err4 = apply_plan(&mut client3, &plan, &LocalOverlay::default(), &RunOptions::default())
            .await
            .unwrap_err();
        assert!(format!("{err4:#}").contains("Thermal Salve"), "{err4:#}");
    }
}

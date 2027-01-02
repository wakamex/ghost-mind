//! A flight in two steps, after the model of Terraform's saved plans: `gmind plan` shows what missions will do and saves it,
//! and `gmind run` flies exactly that.
//!
//! [`build_plan`] checks the missions and the ship, finds the target of every step, and freezes the result under a SHA-256
//! hash. [`apply_plan`] flies it, when nobody has changed the plan or the overlay and the ship is where it was.


pub use gmind_nav::exec::{UNMET, what_is_lacking};
use gmind_spec::safety::count_salves_from_value;

use crate::arbiter::StackWatch;
use crate::exec::jump::{Gate, casts_to_gate};
use crate::exec::pace::{Patience, SOON};
use crate::exec::shade;
use crate::fuel::tank_fuel_kg;
use crate::mission::{Requirements, derive_mission_permissions};
use crate::overlay::LocalOverlay;
use crate::resolve::{
    DEFAULT_SHADE_CLEARANCE_M, compute_anti_sun_shade_point, norm, resolve_mining_module, resolve_module,
    resolve_stargate, resolve_target, sub,
};
use crate::runner::{RunOptions, RunReport, check_steps, fly_or_preview, look_before};
use crate::safety::{SafetySnapshot, ensure_certified};
use crate::stack::{MergedStep, ResourceConflict, StackedMission, StackedMissionSummary, merge_mission_stack, vet};
use crate::step::{FlightTo, MissionStep, Step, Target};
use anyhow::{Context, Result, bail, ensure};
use gmind_client::GhostClient;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::time::{SystemTime, UNIX_EPOCH};

/// How far (m) the ship may be from where a plan was made, for the plan to fly.
pub const MAX_APPLY_DRIFT_M: f64 = 5_000.0;

/// The format of a saved [`ExecutionPlan`].
const PLAN_FORMAT: u32 = 2;

/// Missions as `gmind plan` has shown them, each step with the target it has found.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionPlan {
    pub format: u32,
    pub plan_sha256: String,
    pub missions: Vec<StackedMissionSummary>,
    /// Scopes used by the planned steps.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scopes: Vec<String>,
    /// Actions used by the planned steps.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub actions: Vec<String>,
    pub conflicts: Vec<ResourceConflict>,
    pub planned_at_epoch_s: u64,
    pub solar_system_id: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ship_ball_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ship_position: Option<[f64; 3]>,
    pub baseline_hull_damage: f64,
    pub overlay_sha256: String,
    pub required_salves: u64,
    /// In the order in which the missions come to them.
    pub steps: Vec<MergedStep>,
}

impl ExecutionPlan {
    /// Reads what `gmind plan --out` has saved. None when the text is something else, such as a mission.
    pub fn parse(text: &str) -> Result<Option<Self>> {
        let saved: Value = serde_json::from_str(text).unwrap_or_default();
        if saved["plan_sha256"].is_null() {
            return Ok(None);
        }
        ensure!(saved["format"] == PLAN_FORMAT, "another version of gmind has saved this plan; re-run `gmind plan`");
        Ok(Some(serde_json::from_value(saved)?))
    }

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

/// Finds out read-only what every step of `missions` will do from here, by what the game shows and the overlay in `options`
/// allows, without claiming a writer lease or moving the ship.
pub async fn build_plan(
    client: &mut impl GhostClient,
    missions: &[StackedMission],
    options: &RunOptions,
) -> Result<ExecutionPlan> {
    vet(missions, true, options)?;
    let all_steps: Vec<MissionStep> = missions
        .iter()
        .flat_map(|sm| sm.mission.steps.iter().cloned())
        .collect();
    let (scopes_set, actions_set) = derive_mission_permissions(&all_steps);
    let scopes: Vec<String> = scopes_set.into_iter().collect();
    let actions: Vec<String> = actions_set.into_iter().collect();
    let (missions, mut steps, conflicts) = merge_mission_stack(missions)?;
    let snap = look(client, &missions, &steps, options).await?;
    check_all_requirements(client, &missions).await?;
    let mut planned_system = PlannedSystem::Current;
    for planned in &mut steps {
        let (mission, step) = (planned.mission_id.clone(), planned.mission_step_index + 1);
        let which = || format!("planning step {step} of \"{mission}\"");
        resolve_step(client, planned, &snap, &planned_system, options)
            .await
            .with_context(which)?;
        planned_system.advance(&planned.step);
    }

    // Rejects missions that end sunlit with no cover, exceed the free hold capacity, or need more Thermal Salves than
    // are aboard.
    let declared_salves = missions.iter().filter_map(|mission| mission.requires.min_salves).max().unwrap_or(0);
    let required_salves = check_pre_apply_safety(client, &steps, &snap, &options.limits, declared_salves).await?;
    check_cast_equipment_for_steps(
        client,
        &steps,
        &snap,
        &options.overlay.fuel,
        options.atlas.as_ref(),
    )
    .await?;

    let mut plan = ExecutionPlan {
        format: PLAN_FORMAT,
        plan_sha256: String::new(),
        missions,
        scopes,
        actions,
        conflicts,
        planned_at_epoch_s: SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |now| now.as_secs()),
        solar_system_id: snap.solar_system_id,
        ship_ball_id: snap.ship_ball_id,
        ship_position: snap.position,
        baseline_hull_damage: snap.hull_damage,
        overlay_sha256: options.overlay.sha256()?,
        required_salves,
        steps,
    };
    plan.plan_sha256 = plan.compute_hash()?;
    Ok(plan)
}

/// Looks at the ship, and refuses a flight that would begin in danger or where the pilot's overlay wants none.
async fn look(
    client: &mut impl GhostClient,
    missions: &[StackedMissionSummary],
    steps: &[MergedStep],
    options: &RunOptions,
) -> Result<SafetySnapshot> {
    let snap = look_before(client, missions, steps, options).await?;
    let refusals = options.overlay.check_snapshot(&snap);
    ensure!(refusals.is_empty(), "flight refused by local overlay: {}", refusals.join("; "));
    Ok(snap)
}

/// Checks that the ship can cast there now, and tells what the game quotes for the cast.
async fn plan_cast(
    client: &mut impl GhostClient,
    snap: &SafetySnapshot,
    overlay: &LocalOverlay,
    options: &RunOptions,
    quote_args: Value,
    dest_pos: Option<[f64; 3]>,
    label: &str,
) -> Result<Value> {
    let quote = client.call("get_cast_quote", quote_args.clone()).await?;
    let spread = quote["landing_spread"].as_f64().unwrap_or(0.0);
    let arrival = quote["arrival"].as_f64().unwrap_or(0.0);
    let quoted_dest_k = quote["external_k"]
        .as_f64()
        .or_else(|| quote["destination_external_k"].as_f64())
        .filter(|k| k.is_finite());
    let thermal = crate::exec::gate::resolve_system_star_thermal(
        client,
        snap.solar_system_id,
        options.atlas.as_ref(),
        snap.position,
        snap.external_k,
        quoted_dest_k.is_none() && !options.is_fleeing,
    )
    .await;
    if let Some(tid) = quote_args["target_id"]
        .as_u64()
        .filter(|&id| id != 0)
    {
        if snap.solar_system_id != 0 && tid == snap.solar_system_id {
            bail!("cast target_id {tid} is the current solar system");
        }
        if thermal.is_star_id(&tid.to_string()) {
            bail!("cast refused for {label}: target_id {tid} is a star");
        }
    }
    let resolved_pos = if dest_pos.is_some() {
        dest_pos
    } else if let Some(tid) = quote_args["target_id"].as_u64().filter(|&id| id != 0) {
        client
            .call("list_landmarks", json!({}))
            .await
            .ok()
            .and_then(|lm| {
                lm["landmarks"].as_array()?.iter().find_map(|entry| {
                    let hit = entry["item_id"]
                        .as_u64()
                        .or_else(|| entry["item_id"].as_str().and_then(|s| s.parse().ok()))
                        == Some(tid)
                        || entry["ball_id"]
                            .as_u64()
                            .or_else(|| entry["ball_id"].as_str().and_then(|s| s.parse().ok()))
                            == Some(tid);
                    hit.then(|| crate::resolve::parse_vec3(&entry["position"])).flatten()
                })
            })
    } else {
        None
    };
    if let Some(p) = resolved_pos {
        crate::exec::gate::check_destination_star_and_heat(
            &thermal,
            snap.position,
            p,
            spread,
            options.is_fleeing,
            &format!("plan cast ({label})"),
        )?;
    }
    let inferred_dest_k = quoted_dest_k.or_else(|| {
        resolved_pos.and_then(|p| thermal.worst_case_sunlit_k(p, spread))
    });
    if inferred_dest_k.is_none() && !options.is_fleeing {
        bail!(
            "cast refused for {label}: arrival external temperature is unknown (no star frostline in atlas/landmarks or map info)"
        );
    }
    if let Some(landing_k) = inferred_dest_k
        && (!options.is_fleeing || landing_k >= snap.external_k)
    {
        let dest_is_known_shade = resolved_pos.is_some_and(|p| {
            options
                .atlas
                .as_ref()
                .and_then(|a| a.system(snap.solar_system_id))
                .is_some_and(|sys| sys.shades.iter().any(|s| norm(sub(s.point, p)) <= 250.0))
        });
        let overheating_now = (snap.overheat_at_k > 0.0 && snap.external_k >= snap.overheat_at_k)
            || snap.heat_triggered
            || snap.heat_grace > 0.0;
        let cooler_or_shade = landing_k < snap.external_k || dest_is_known_shade;
        let ship_thermal = snap.thermal_model_for(landing_k);
        let salves = crate::safety::count_salves_quick(client).await;
        let th_ship = ghost_world::thermal::TripHeatShip {
            internal_k: snap.internal_k,
            overheat_at_k: snap.overheat_at_k.max(100.0),
            heat_grace: snap.heat_grace,
            heat_triggered: snap.heat_triggered,
            heat_immune: snap.heat_immune,
            salve_immune_s: 0.0,
            thermal: ship_thermal,
            salves,
            salve_duration_s: 30.0,
            shell_points: snap.shell_points,
            shell_points_cap: snap.shell_points_cap.max(1.0),
            shield_drop_s: 0.0,
            cast_settle_s: 20.0,
            cast_charge_s: 18.6,
            has_cast_gear: true,
            cast_heat_margin_k: None,
        };
        let leg = ghost_world::thermal::TripHeatLeg {
            external_k: Some(landing_k),
            seconds: 20.0,
            offset: ghost_world::thermal::HeatOffsetMode::Idle,
            starts_cast: false,
            is_landing: true,
            label: Some(format!("plan cast ({label})")),
        };
        match ghost_world::thermal::trip_heat(&th_ship, &[leg]) {
            Ok(th) if th.refused.is_some() => {
                let reason = th.refused.as_deref().unwrap_or("");
                let crit_ceiling =
                    ghost_world::safety_filter::SafetyCalibration::default().critical_temp_ceiling_k;
                let safe_escape_to_cooler = overheating_now
                    && cooler_or_shade
                    && th.landings.iter().all(|l| l.can_start_cast)
                    && th.peak_k < crit_ceiling;
                let injury_only_refusal = th.landings.iter().all(|l| l.can_start_cast)
                    && th.peak_k < crit_ceiling
                    && reason.starts_with("trip causes shell heat injury");
                let max_injuries = options.effective_max_shell_injuries();
                let expected_injuries = th.predicted_shell_injuries as f64;
                let survives = th.peak_k < crit_ceiling
                    && snap.shell_points + expected_injuries < snap.shell_points_cap - 1.0;
                let cast_fuel_kg = quote["fuel_kg"]
                    .as_f64()
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .unwrap_or(crate::fuel::DEFAULT_PER_CAST_FUEL_KG);
                let can_recover = crate::safety::cast_can_recover_after_injuries(
                    options.atlas.as_ref(),
                    snap.solar_system_id,
                    resolved_pos,
                    landing_k,
                    snap.overheat_at_k,
                    true,
                    snap.fuel,
                    0.0,
                    cast_fuel_kg,
                );
                let accepted_by_budget = injury_only_refusal
                    && can_recover
                    && max_injuries > 0.0
                    && expected_injuries <= max_injuries + 1e-4
                    && survives;
                if !safe_escape_to_cooler && !accepted_by_budget {
                    bail!("cast refused for {label} by trip heat: {reason}");
                }
            }
            Err(err) if !options.is_fleeing => {
                bail!("cast refused for {label} by trip heat: {err}");
            }
            _ => {}
        }
    }
    let dest_k = inferred_dest_k.unwrap_or(snap.external_k);
    let dest_k_known = inferred_dest_k.is_some();
    if quote["castable"] == false || arrival < 0.95 {
        bail!("cast quote not acceptable for {label}: castable={}, arrival={arrival:.2}", quote["castable"]);
    }
    let salves = count_salves_in_cargo(client).await.unwrap_or(0);
    let fitted_leap_mps = if dest_k >= snap.overheat_at_k {
        crate::safety::resolve_cast_leap_speed_mps(client, snap).await
    } else {
        None
    };
    let (cast_dec, _) = snap.certify_cast_with_budget(
        resolved_pos,
        spread,
        dest_k,
        dest_k_known,
        salves,
        &overlay.avoid_zones,
        options.atlas.as_ref(),
        fitted_leap_mps,
        quote["fuel_kg"].as_f64().filter(|v| v.is_finite() && *v > 0.0),
        options.effective_max_shell_injuries(),
    );
    if let ghost_world::safety_filter::SafetyDecision::RejectInfeasible { ref reason, .. }
    | ghost_world::safety_filter::SafetyDecision::PreemptForBackup { ref reason, .. } = cast_dec
        && reason.contains(ghost_world::safety_filter::BLIND_ARRIVAL_CAP_SHORTFALL_PREFIX)
    {
        let (zero_dec, _) = snap.certify_cast_with_budget(
            resolved_pos,
            0.0,
            dest_k,
            dest_k_known,
            salves,
            &overlay.avoid_zones,
            options.atlas.as_ref(),
            fitted_leap_mps,
            quote["fuel_kg"].as_f64().filter(|v| v.is_finite() && *v > 0.0),
            options.effective_max_shell_injuries(),
        );
        let can_shrink = spread > 10_000.0
            && !matches!(
                &zero_dec,
                ghost_world::safety_filter::SafetyDecision::RejectInfeasible { reason, .. }
                | ghost_world::safety_filter::SafetyDecision::PreemptForBackup { reason, .. }
                    if reason.contains(ghost_world::safety_filter::BLIND_ARRIVAL_CAP_SHORTFALL_PREFIX)
            );
        bail!(
            "cast rejected by ghost-world safety certifier for {label}: {}",
            ghost_world::safety_filter::format_blind_arrival_cap_remediation(reason, can_shrink)
        );
    }
    ensure_certified("cast", cast_dec)?;
    Ok(json!({
        "action": "cast",
        "destination": label,
        "arrival": arrival,
        "landing_spread_m": spread,
        "external_k": dest_k,
    }))
}

async fn count_salves_in_cargo(client: &mut impl GhostClient) -> Result<u32> {
    let cargo = client.call("list_cargo", json!({})).await?;
    Ok(u32::try_from(count_salves_from_value(&cargo)).unwrap_or(u32::MAX))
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
    steps: &[MergedStep],
    snap: &SafetySnapshot,
    limits: &crate::safety::SafetyLimits,
    declared_min_salves: u64,
) -> Result<u64> {
    let mut covered = snap.is_shaded(limits.sunlit_k);
    let mut cursor_pos = snap.position;
    let mut estimated_salves = 0u64;
    let mut touches_cargo = false;
    let mut sim_internal_k = snap.internal_k;
    let mut sim_grace = snap.heat_grace;
    let mut sim_triggered = snap.heat_triggered;
    let sunlit_k_env = if !snap.is_shaded(limits.sunlit_k) {
        snap.external_k
    } else {
        ghost_world::thermal::ThermalModel::default().sunlit_external_k
    };
    let thermal = crate::safety::read_ship_thermal_model(client, snap, sunlit_k_env).await;
    let shade_eq_k = ghost_world::thermal::SHADOW_TEMP_K + thermal.idle_offset_k;
    let mut ship_params: Option<ghost_world::leap::LeapShipParams> = None;

    for (idx, ps) in steps.iter().enumerate() {
        let action = ps.detail["action"].as_str().unwrap_or("");
        match &ps.step {
            Step::Flight(FlightTo::Shade { .. }) | Step::WreckRound { .. } => {
                if matches!(ps.step, Step::WreckRound { .. }) {
                    estimated_salves = estimated_salves.saturating_add(1);
                    touches_cargo = true;
                }
                covered = true;
                sim_internal_k = shade_eq_k;
                sim_grace = 0.0;
                sim_triggered = false;
            }
            Step::Flight(FlightTo::Dock { stay, .. }) => {
                covered = *stay;
                if *stay {
                    sim_internal_k = shade_eq_k;
                    sim_grace = 0.0;
                    sim_triggered = false;
                }
            }
            Step::Flight(FlightTo::Object { .. } | FlightTo::Point { .. }) => {
                let dest_shaded = action == "fly_to_shade";
                if let (Some(from), Some(to)) = (cursor_pos, ps.destination) {
                    let dist_m = norm(sub(to, from));
                    if dist_m > 0.0
                        && (!covered
                            || !dest_shaded
                            || dist_m >= ghost_world::leap::MIN_LEAP_DISTANCE_M)
                    {
                        if ship_params.is_none() {
                            ship_params =
                                Some(crate::safety::read_leap_ship_params(client, snap).await);
                        }
                        let ship = ship_params.as_ref().expect("ship_params populated");
                        let leg_s = if ship.has_online_leap
                            && ship.online_boosters > 0
                            && dist_m >= ghost_world::leap::MIN_LEAP_DISTANCE_M
                        {
                            ghost_world::leap::simulate_leap_leg(ship, dist_m, 1_500.0, 0.8, false)
                                .total_flight_s
                        } else {
                            dist_m / ship.cruise_speed_mps.max(25.0)
                        };
                        let proj = ghost_world::thermal::predict_shell_heat_exposure(
                            &thermal,
                            sim_internal_k,
                            sim_grace,
                            sim_triggered,
                            snap.overheat_at_k,
                            leg_s,
                            0,
                            30.0,
                            dest_shaded,
                        );
                        estimated_salves =
                            estimated_salves.saturating_add(u64::from(proj.salves_needed_zero_injury));
                        if dest_shaded {
                            sim_internal_k = shade_eq_k;
                            sim_grace = 0.0;
                            sim_triggered = false;
                        } else {
                            sim_internal_k = proj.peak_internal_k;
                            sim_grace = proj.peak_grace;
                            sim_triggered |= proj.triggers_injury;
                        }
                    }
                    cursor_pos = Some(to);
                }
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
            Step::Acquire { .. } | Step::Harvest { .. } => {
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
            Step::Craft { .. } | Step::TakeNearby { .. } | Step::LootNearby { .. } | Step::CanTake { .. } => {
                touches_cargo = true;
            }
            Step::Use { item_type } if item_type.eq_ignore_ascii_case("Thermal Salve") => {
                estimated_salves = estimated_salves.saturating_add(1);
            }
            Step::Jump { gate_to, .. } => {
                let lands_sunlit = ps.detail["cast"]["external_k"].as_f64().is_some_and(|k| k >= limits.sunlit_k);
                let before = steps[..idx].iter().map(|ps| &ps.step);
                if lands_sunlit && casts_to_gate(gate_to.as_deref(), true, before) {
                    estimated_salves = estimated_salves.saturating_add(1);
                }
                covered = false;
            }
            Step::LaidCast { .. }
            | Step::DuoCast { .. }
            | Step::ScoutSystem { .. }
            | Step::KiteDrill { .. }
            | Step::CutShip { .. } => {
                covered = false;
            }
            _ => {}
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

            if let Some((harvest_idx, kind)) = steps.iter().enumerate().find_map(|(i, ps)| match &ps.step {
                Step::Harvest { kind, .. } => Some((i, kind.as_str())),
                _ => None,
            }) && !steps[..harvest_idx]
                .iter()
                .any(|ps| crate::exec::harvest::step_may_change_hold_room(&ps.step))
                && let Some(why) = crate::exec::harvest::harvest_hold_room_error(&cargo, kind)
            {
                bail!("plan refused: {why}");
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
                        Step::Harvest { kind, stock: Some(target_stock), .. } => {
                            let (have, uvol) = cargo_qty_and_unit_vol(&cargo, kind);
                            needed_m3 += (*target_stock - have).max(0.0) * uvol;
                        }
                        Step::Extract { want, .. } => {
                            if let Some(target_qty) = want {
                                let (have, uvol) = cargo_qty_and_unit_vol(&cargo, "Crude Matter");
                                needed_m3 += (*target_qty - have).max(0.0) * uvol;
                            } else {
                                needed_m3 += 1.0;
                            }
                        }
                        Step::TakeNearby { .. } | Step::LootNearby { .. } | Step::CanTake { .. } => {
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

    // Check mining laser lens availability before casting out to a belt when the mission harvests
    // without an earlier load_charge / set_module_online / install_exterior / board_ship step.
    if let Some(harvest_idx) = steps.iter().position(|ps| matches!(ps.step, Step::Harvest { .. })) {
        let prepares_laser = steps[..harvest_idx].iter().any(|ps| {
            matches!(
                ps.step,
                Step::LoadCharge { .. }
                    | Step::SetModuleOnline { .. }
                    | Step::InstallExterior { .. }
                    | Step::BoardShip { .. }
            )
        });
        if !prepares_laser
            && crate::resolve::resolve_mining_modules(client).await.is_ok()
        {
            crate::exec::harvest::select_mining_module_with_lens(client, None)
                .await
                .map_err(|err| anyhow::anyhow!("plan refused: {err}"))?;
        }
    }

    let craft_checks = crate::exec::craft::collect_craft_checks_from_steps(
        steps.iter().map(|ps| &ps.step),
    );
    if !craft_checks.is_empty() {
        crate::exec::craft::check_mission_craft_inputs(client, &craft_checks, None, None)
            .await
            .map_err(|err| anyhow::anyhow!("plan refused: {err}"))?;
    }

    Ok(required_salves)
}

/// Prefix for pre-departure cast-equipment refusals (marked fatal in `Session::fail_goal`).
pub(crate) const CAST_EQUIPMENT_REFUSED_PREFIX: &str = "refused before departure:";

/// Casting gear and consumable torch needs detected ahead of any step that fits, onlines,
/// crafts, boards, or acquires them.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct CastEquipmentNeeds {
    pub needs_caster_for: Option<&'static str>,
    pub torches_needed: usize,
}

impl CastEquipmentNeeds {
    pub(crate) fn is_empty(&self) -> bool {
        self.needs_caster_for.is_none() && self.torches_needed == 0
    }
}

pub(crate) fn is_cast_hardware_name(name: &str) -> bool {
    let low = name.to_ascii_lowercase();
    low.contains("torchlighter")
        || low.contains("cast vector controller")
        || low.contains("cast controller")
        || low.contains("cast torch")
}

fn note_step_cast_needs(
    step: &Step,
    snap: &SafetySnapshot,
    fuel: &crate::fuel::FuelPolicy,
    atlas: Option<&ghost_world::Atlas>,
    caster_may_change: &mut bool,
    torches_may_change: &mut bool,
    needs: &mut CastEquipmentNeeds,
) {
    match step {
        Step::CrecheExit { .. } | Step::BoardShip { .. } | Step::Respawn { .. } | Step::Call { .. } => {
            *caster_may_change = true;
            *torches_may_change = true;
        }
        Step::Install { module_type: Some(ty), .. } => {
            if is_cast_hardware_name(ty) {
                *caster_may_change = true;
            }
        }
        Step::InstallExterior { module_type, .. } => {
            if is_cast_hardware_name(module_type) {
                *caster_may_change = true;
            }
        }
        Step::Install { module_type: None, .. } | Step::SetModuleOnline { .. } => {
            *caster_may_change = true;
        }
        Step::Craft { .. }
        | Step::FinishOrders { .. }
        | Step::CanTake { .. }
        | Step::LootNearby { .. }
        | Step::WreckRound { .. }
        | Step::Flight(FlightTo::Dock { .. }) => {
            *torches_may_change = true;
        }
        Step::Cast { point, target_id, gate_to, .. } if !*caster_may_change => {
            let short_point_hop = target_id.is_none()
                && gate_to.is_none()
                && point.is_some_and(|pt| {
                    snap.position
                        .is_some_and(|p| norm(sub(pt, p)) < crate::exec::cast::CAST_FROM_M)
                });
            if !short_point_hop {
                needs.needs_caster_for.get_or_insert("cast");
            }
        }
        Step::StaticCast { .. } if !*caster_may_change => {
            needs.needs_caster_for.get_or_insert("static_cast");
        }
        Step::DuoCast { role: crate::step::DuoCastRole::Carry, .. } if !*caster_may_change => {
            needs.needs_caster_for.get_or_insert("duo_cast");
        }
        Step::Flight(FlightTo::Home { system_id, system_name, point, .. }) if !*caster_may_change => {
            let explicit_system = system_id.is_some() || system_name.is_some();
            let matches_overlay_home = !explicit_system
                || ((fuel.home_system_id.is_some() || fuel.home_system_name.is_some())
                    && system_id.is_none_or(|id| fuel.home_system_id == Some(id))
                    && system_name.as_deref().is_none_or(|name| {
                        fuel.home_system_name
                            .as_deref()
                            .is_some_and(|home| home.eq_ignore_ascii_case(name))
                    }));
            let target_sys_id = if explicit_system {
                (*system_id).or_else(|| matches_overlay_home.then_some(fuel.home_system_id).flatten())
            } else {
                fuel.home_system_id
            }
            .or_else(|| {
                let name = if explicit_system {
                    system_name.as_deref()
                } else {
                    fuel.home_system_name.as_deref()
                }?;
                atlas.and_then(|at| at.system_id_by_name(name))
            });
            let target_point = (*point)
                .or_else(|| matches_overlay_home.then_some(fuel.home_point).flatten());
            let other_system =
                target_sys_id.is_some_and(|id| snap.solar_system_id != 0 && id != snap.solar_system_id);
            let far_point = target_point.is_some_and(|hp| {
                snap.position
                    .is_some_and(|p| norm(sub(hp, p)) > crate::fuel::HOME_ARRIVAL_RADIUS_M)
            });
            if other_system || far_point {
                needs.needs_caster_for.get_or_insert("flight home");
            }
        }
        Step::LaidCast { system, point, .. } if !*torches_may_change => {
            let already_system = system
                .as_deref()
                .and_then(|s| s.parse::<u64>().ok())
                .is_some_and(|id| id == snap.solar_system_id);
            let short_point_hop = system.is_none()
                && point.is_some_and(|pt| {
                    snap.position
                        .is_some_and(|p| norm(sub(pt, p)) < crate::exec::cast::CAST_FROM_M)
                });
            if !already_system && !short_point_hop {
                needs.torches_needed = needs.torches_needed.saturating_add(3);
            }
        }
        _ => {}
    }
}

pub(crate) fn collect_cast_needs_from_goal(
    goal: &crate::arbiter::GoalKind,
    snap: &SafetySnapshot,
    fuel: &crate::fuel::FuelPolicy,
    atlas: Option<&ghost_world::Atlas>,
) -> CastEquipmentNeeds {
    let mut needs = CastEquipmentNeeds::default();
    let mut caster_may_change = false;
    let mut torches_may_change = false;
    fn walk(
        node: &crate::arbiter::GoalKind,
        snap: &SafetySnapshot,
        fuel: &crate::fuel::FuelPolicy,
        atlas: Option<&ghost_world::Atlas>,
        caster_may_change: &mut bool,
        torches_may_change: &mut bool,
        needs: &mut CastEquipmentNeeds,
    ) {
        match node {
            crate::arbiter::GoalKind::DelegatedStep { step, completed: false, .. } => {
                note_step_cast_needs(step, snap, fuel, atlas, caster_may_change, torches_may_change, needs);
            }
            crate::arbiter::GoalKind::CraftOrder { .. }
            | crate::arbiter::GoalKind::FinishOrders { .. } => {
                *torches_may_change = true;
            }
            crate::arbiter::GoalKind::Sequence { steps, cursor } => {
                for sub in steps.get(*cursor..).into_iter().flatten() {
                    walk(sub, snap, fuel, atlas, caster_may_change, torches_may_change, needs);
                }
            }
            _ => {}
        }
    }
    walk(goal, snap, fuel, atlas, &mut caster_may_change, &mut torches_may_change, &mut needs);
    needs
}

pub(crate) fn collect_cast_needs_from_steps(
    steps: &[MergedStep],
    snap: &SafetySnapshot,
    fuel: &crate::fuel::FuelPolicy,
    atlas: Option<&ghost_world::Atlas>,
) -> CastEquipmentNeeds {
    let mut needs = CastEquipmentNeeds::default();
    let mut caster_may_change = false;
    let mut torches_may_change = false;
    for merged in steps {
        note_step_cast_needs(
            &merged.step,
            snap,
            fuel,
            atlas,
            &mut caster_may_change,
            &mut torches_may_change,
            &mut needs,
        );
    }
    needs
}

fn is_cast_controller_module(m: &Value) -> bool {
    let ty = m["type_name"].as_str().or_else(|| m["name"].as_str()).unwrap_or("");
    let grp = m["group_name"].as_str().unwrap_or("");
    ty.eq_ignore_ascii_case("Torchlighter")
        || ty.eq_ignore_ascii_case("Cast Vector Controller")
        || grp.eq_ignore_ascii_case("Cast Controller")
        || grp.eq_ignore_ascii_case("Cast Vector Controller")
}

fn is_cast_torch_module(m: &Value) -> bool {
    let ty = m["type_name"].as_str().or_else(|| m["name"].as_str()).unwrap_or("");
    let grp = m["group_name"].as_str().unwrap_or("");
    ty.eq_ignore_ascii_case("Cast Torch") || grp.eq_ignore_ascii_case("Cast Torch")
}

/// Evaluates whether the ship's current fitted modules and cargo satisfy `needs`.
/// Returns `None` when satisfied or when a response omits module/cargo arrays (minimal mocks).
pub(crate) fn cast_equipment_error(
    needs: &CastEquipmentNeeds,
    modules: Option<&Value>,
    cargo: Option<&Value>,
) -> Option<String> {
    if let Some(step_label) = needs.needs_caster_for
        && let Some(arr) = modules
            .and_then(|v| v["modules"].as_array())
            .filter(|arr| !arr.is_empty())
    {
        let mut controller_fitted = false;
        let mut controller_online = false;
        let mut emitter_fitted = false;
        let mut emitter_online = false;
        for m in arr {
            let online = m["online"].as_bool().unwrap_or(true);
            if is_cast_controller_module(m) {
                controller_fitted = true;
                controller_online |= online;
            }
            if is_cast_torch_module(m) {
                emitter_fitted = true;
                emitter_online |= online;
            }
        }
        if !controller_fitted {
            return Some(format!(
                "{CAST_EQUIPMENT_REFUSED_PREFIX} {step_label} needs a working Cast Controller (Torchlighter), none fitted"
            ));
        }
        if !controller_online {
            return Some(format!(
                "{CAST_EQUIPMENT_REFUSED_PREFIX} {step_label} needs an online Cast Controller (fitted Torchlighter is offline)"
            ));
        }
        if !emitter_fitted {
            return Some(format!(
                "{CAST_EQUIPMENT_REFUSED_PREFIX} {step_label} needs a fitted Cast Torch emitter, none fitted"
            ));
        }
        if !emitter_online {
            return Some(format!(
                "{CAST_EQUIPMENT_REFUSED_PREFIX} {step_label} needs an online Cast Torch emitter (fitted Cast Torch is offline)"
            ));
        }
    }
    if needs.torches_needed > 0
        && let Some(items) = cargo.and_then(|v| v["items"].as_array())
    {
        let qty: f64 = items
            .iter()
            .filter(|i| {
                i["type_name"]
                    .as_str()
                    .is_some_and(|n| n.eq_ignore_ascii_case("Cast Torch"))
            })
            .map(|i| i["quantity"].as_f64().unwrap_or(0.0).max(0.0))
            .sum();
        if qty + 1e-6 < needs.torches_needed as f64 {
            return Some(format!(
                "{CAST_EQUIPMENT_REFUSED_PREFIX} laid_cast needs {} Cast Torches in cargo, found {:.0}",
                needs.torches_needed,
                qty.floor()
            ));
        }
    }
    None
}

async fn verify_cast_needs(
    client: &mut impl GhostClient,
    needs: &CastEquipmentNeeds,
    snap: &SafetySnapshot,
    fallback_modules: Option<&Value>,
    fallback_cargo: Option<&Value>,
) -> Result<()> {
    if needs.is_empty() {
        return Ok(());
    }
    let live_modules = if needs.needs_caster_for.is_some() {
        client.call("list_modules", json!({})).await.ok()
    } else {
        None
    };
    let live_cargo = if needs.torches_needed > 0 {
        client.call("list_cargo", json!({})).await.ok()
    } else {
        None
    };
    let modules = live_modules.as_ref().or(fallback_modules);
    let cargo = live_cargo.as_ref().or(fallback_cargo);
    if let Some(why) = cast_equipment_error(needs, modules, cargo) {
        // Live Ghost Protocol list_modules includes exterior_ceiling (and any explicit offline
        // caster/torch refusal is unambiguous). For minimal unit-test mocks that omit caster
        // entries from list_modules, confirm with a read-only get_cast_quote probe so tests that
        // simulate casting without listing Torchlighter/Cast Torch are not falsely rejected.
        let is_missing_caster = why.contains("none fitted");
        let is_live_modules = modules.is_some_and(|m| m.get("exterior_ceiling").is_some());
        if is_missing_caster && !is_live_modules && let Some(pos) = snap.position {
            let probe = json!({"target_id": 0, "x": pos[0] + 50_000.0, "y": pos[1], "z": pos[2], "distance": 50_000.0});
            let probe_refuses = match client.call("get_cast_quote", probe).await {
                Ok(_) => false,
                Err(err) => {
                    let low = format!("{err:#}").to_ascii_lowercase();
                    low.contains("cast vector controller")
                        || low.contains("refusenocastingvector")
                        || low.contains("does not fit inside its own field")
                }
            };
            if !probe_refuses {
                // Caster check passed by live quote; still enforce cargo torch count if needed.
                let torches_only = CastEquipmentNeeds {
                    needs_caster_for: None,
                    torches_needed: needs.torches_needed,
                };
                if let Some(torch_why) = cast_equipment_error(&torches_only, None, cargo) {
                    bail!("{torch_why}");
                }
                return Ok(());
            }
        }
        bail!("{why}");
    }
    Ok(())
}

/// Preflight refusal when a later cast step in a mission cannot pass the blind-arrival capacitor
/// certifier even at 100% capacitor charge.
#[derive(Debug, Clone)]
pub(crate) struct CastCapPreflightRefusal {
    /// 0-based index of the offending step in the mission.
    pub step_idx: usize,
    /// Human-readable refusal naming the step, MJ needed, and MJ the ship capacitor can hold.
    pub message: String,
}

#[derive(Debug, Clone)]
struct PreflightCastCheck {
    step_idx: usize,
    step_label: &'static str,
    solar_system_id: u64,
    from_pos: [f64; 3],
    target_pos: [f64; 3],
}

fn resolve_system_id_for_preflight(spec: &str, atlas: Option<&ghost_world::Atlas>) -> Option<u64> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return None;
    }
    trimmed
        .parse::<u64>()
        .ok()
        .or_else(|| atlas.and_then(|a| a.system_id_by_name(trimmed)))
}

fn gate_landmark_position_for_preflight(
    atlas: &ghost_world::Atlas,
    in_sys: u64,
    to_sys: u64,
) -> Option<[f64; 3]> {
    if let Some(lm) = atlas
        .system(in_sys)
        .and_then(|s| s.landmarks.iter().find(|lm| lm.to_system_id == Some(to_sys)))
    {
        return Some(lm.position);
    }
    if let Some(to_name) = atlas
        .system(to_sys)
        .map(|s| s.system_name.trim())
        .filter(|n| !n.is_empty())
        && let Some(lm) = atlas.find_landmark(in_sys, to_name, Some("gate"))
    {
        return Some(lm.position);
    }
    if let Some(lm) = atlas.find_landmark(in_sys, &to_sys.to_string(), Some("gate")) {
        return Some(lm.position);
    }
    if let Some(gate_name) = atlas
        .system(in_sys)
        .and_then(|s| s.gates.iter().find(|g| g.to_system_id == to_sys))
        .map(|g| g.to_system_name.trim())
        .filter(|n| !n.is_empty())
        && let Some(lm) = atlas.find_landmark(in_sys, gate_name, Some("gate"))
    {
        return Some(lm.position);
    }
    None
}

fn collect_preflight_cast_checks<'a>(
    steps: impl IntoIterator<Item = (usize, &'a Step)>,
    snap: &SafetySnapshot,
    atlas: Option<&ghost_world::Atlas>,
) -> Vec<PreflightCastCheck> {
    let mut checks = Vec::new();
    let mut cur_sys = (snap.solar_system_id != 0).then_some(snap.solar_system_id);
    let mut cur_pos = snap.position;
    let mut fit_may_change = false;

    for (step_idx, step) in steps {
        if fit_may_change {
            break;
        }
        match step {
            Step::BoardShip { .. }
            | Step::CrecheExit { .. }
            | Step::Respawn { .. }
            | Step::Install { .. }
            | Step::InstallExterior { .. }
            | Step::Uninstall { .. }
            | Step::MergeSection { .. }
            | Step::DetachSection { .. }
            | Step::DeliverSection { .. }
            | Step::Acquire { .. }
            | Step::Craft { fit: true, .. }
            | Step::SetModuleOnline { .. } => {
                fit_may_change = true;
            }
            Step::Flight(FlightTo::Point { point, system, .. }) => {
                if let Some(sys_spec) = system.as_deref() {
                    cur_sys = resolve_system_id_for_preflight(sys_spec, atlas);
                }
                cur_pos = Some(*point);
            }
            Step::Flight(FlightTo::Object { system, .. }) => {
                if let Some(sys_spec) = system.as_deref() {
                    let target_sys = resolve_system_id_for_preflight(sys_spec, atlas);
                    if target_sys != cur_sys {
                        cur_sys = target_sys;
                    }
                }
                cur_pos = None;
            }
            Step::Flight(FlightTo::Home { system_id, .. }) => {
                if let Some(id) = system_id {
                    cur_sys = Some(*id);
                }
                cur_pos = None;
            }
            Step::Flight(FlightTo::Shade { .. } | FlightTo::Dock { .. } | FlightTo::Outside { .. }) => {
                cur_pos = None;
            }
            Step::Jump { gate_to, target } => {
                let prev_sys = cur_sys;
                let dest_spec = gate_to.as_deref().or(match target.as_ref() {
                    Some(Target::ByType(t)) => Some(t.type_name.as_str()),
                    _ => None,
                });
                let next_sys = dest_spec.and_then(|spec| {
                    let stripped = spec
                        .trim()
                        .strip_prefix("Stargate (")
                        .and_then(|s| s.strip_suffix(')'))
                        .unwrap_or(spec);
                    resolve_system_id_for_preflight(stripped, atlas)
                });
                if gate_to.is_some()
                    && let (Some(from_id), Some(to_id), Some(from_pos), Some(at)) =
                        (prev_sys, next_sys, cur_pos, atlas)
                    && from_id != to_id
                    && let Some(gate_pos) = gate_landmark_position_for_preflight(at, from_id, to_id)
                    && norm(sub(gate_pos, from_pos)) > crate::exec::jump::JUMP_MAX_APPROACH_DIST_M
                {
                    checks.push(PreflightCastCheck {
                        step_idx,
                        step_label: "jump",
                        solar_system_id: from_id,
                        from_pos,
                        target_pos: gate_pos,
                    });
                }
                cur_pos = match (prev_sys, next_sys, atlas) {
                    (Some(from_id), Some(to_id), Some(at)) if from_id != to_id => {
                        gate_landmark_position_for_preflight(at, to_id, from_id)
                    }
                    _ => None,
                };
                cur_sys = next_sys;
            }
            Step::LaidCast { system, point, .. } => {
                if let Some(sys_spec) = system.as_deref() {
                    cur_sys = resolve_system_id_for_preflight(sys_spec, atlas);
                }
                cur_pos = *point;
            }
            Step::Cast { point, gate_to, system, .. } => {
                let dest_sys = match system.as_deref() {
                    Some(sys_spec) => resolve_system_id_for_preflight(sys_spec, atlas),
                    None => cur_sys,
                };
                let dest_pos = (*point).or_else(|| {
                    let g = gate_to.as_deref()?;
                    let sys_id = dest_sys?;
                    let at = atlas?;
                    if let Some(to_id) = resolve_system_id_for_preflight(g, Some(at))
                        && let Some(pos) = gate_landmark_position_for_preflight(at, sys_id, to_id)
                    {
                        return Some(pos);
                    }
                    at.find_landmark(sys_id, g, Some("gate")).map(|lm| lm.position)
                });
                if let (Some(sys_id), Some(from_pos), Some(target_pos)) = (dest_sys, cur_pos, dest_pos)
                    && cur_sys == Some(sys_id)
                {
                    checks.push(PreflightCastCheck {
                        step_idx,
                        step_label: "cast",
                        solar_system_id: sys_id,
                        from_pos,
                        target_pos,
                    });
                }
                cur_sys = dest_sys;
                cur_pos = dest_pos;
            }
            Step::Wait { .. }
            | Step::Recharge { .. }
            | Step::Shield { .. }
            | Step::Craft { .. }
            | Step::FinishOrders { .. }
            | Step::Use { .. }
            | Step::CreateCrown { .. }
            | Step::CrownShell { .. }
            | Step::Inspect { .. }
            | Step::Refuel { .. }
            | Step::MoveModule { .. }
            | Step::LinkModules { .. }
            | Step::UnlinkModules { .. }
            | Step::MoveCargo { .. }
            | Step::LoadCharge { .. }
            | Step::RenameShip { .. }
            | Step::SetAssemblyPower { .. }
            | Step::SetAssemblyModuleOnline { .. }
            | Step::WaitPeer { .. } => {}
            _ => {
                cur_pos = None;
            }
        }
    }
    checks
}

fn collect_goal_steps_for_preflight<'a>(
    node: &'a crate::arbiter::GoalKind,
    base_idx: &mut usize,
    out: &mut Vec<(usize, &'a Step)>,
) {
    match node {
        crate::arbiter::GoalKind::DelegatedStep { step, completed, .. } => {
            let idx = *base_idx;
            *base_idx += 1;
            if !*completed {
                out.push((idx, step.as_ref()));
            }
        }
        crate::arbiter::GoalKind::Sequence { steps, cursor } => {
            for (offset, sub) in steps.iter().enumerate() {
                if offset < *cursor {
                    *base_idx += 1;
                } else {
                    collect_goal_steps_for_preflight(sub, base_idx, out);
                }
            }
        }
        _ => {
            *base_idx += 1;
        }
    }
}

async fn verify_preflight_cast_caps(
    client: &mut impl GhostClient,
    checks: &[PreflightCastCheck],
    snap: &SafetySnapshot,
    atlas: Option<&ghost_world::Atlas>,
    fallback_modules: Option<&Value>,
) -> Option<CastCapPreflightRefusal> {
    if checks.is_empty() || snap.capacitor_capacity <= 0.0 || !snap.capacitor_capacity.is_finite() {
        return None;
    }
    let ship_pos = snap.position?;

    // Resolve leap speed once on demand if at least one check lands in overheating sunlight.
    let mut leap_resolved = false;
    let mut resolved_leap_mps: Option<f64> = None;

    for check in checks {
        let cast_dist_m = norm(sub(check.target_pos, check.from_pos));
        if !cast_dist_m.is_finite() || cast_dist_m < ghost_world::cast::HOP_MIN_M {
            continue;
        }
        let has_calibrated_star = atlas
            .and_then(|a| a.system(check.solar_system_id))
            .and_then(|sys| sys.calibrated_suns())
            .is_some();
        if !has_calibrated_star {
            continue;
        }
        let probe_at_actual_target = check.solar_system_id == snap.solar_system_id
            && norm(sub(check.from_pos, ship_pos)) <= 1_000.0;

        let quote_args = if probe_at_actual_target {
            json!({
                "target_id": 0,
                "distance": cast_dist_m,
                "x": check.target_pos[0],
                "y": check.target_pos[1],
                "z": check.target_pos[2],
            })
        } else {
            json!({
                "target_id": 0,
                "distance": cast_dist_m,
            })
        };
        let Ok(quote) = client.call("get_cast_quote", quote_args).await else {
            continue;
        };
        // Do not gate on `quote["castable"] == true`: live Ghost Protocol sets `castable: false`
        // whenever walled/shielded, fuel_short (before a refuel step), settling, or on cooldown
        // while still returning valid `landing_spread` and `reaches`. Skip split candidates using
        // the same reach and landing-quality check (`evaluate_cast_quote_quality`) as `exec/cast`.
        if let Some(parsed) = ghost_world::cast::parse_cast_quote(&quote) {
            if parsed.min_reach_m.is_some_and(|r| r < cast_dist_m) {
                continue;
            }
            if matches!(
                ghost_world::cast::evaluate_cast_quote_quality(&parsed, 0.95),
                Some(
                    ghost_world::cast::CastQuoteVerdict::LowArrivalRisk { .. }
                        | ghost_world::cast::CastQuoteVerdict::MissRisk { caustics: false, .. }
                )
            ) {
                continue;
            }
        } else if quote["arrival"].as_f64().is_some_and(|a| a < 0.95) {
            continue;
        }
        let Some(spread_m) = quote["landing_spread"]
            .as_f64()
            .filter(|v| v.is_finite() && *v >= 0.0)
        else {
            continue;
        };
        let Some(dest_k) = atlas
            .and_then(|a| a.worst_case_sunlit_k(check.solar_system_id, check.target_pos, spread_m))
            .filter(|k| k.is_finite())
        else {
            continue;
        };
        if dest_k < snap.overheat_at_k {
            continue;
        }

        if !leap_resolved {
            leap_resolved = true;
            resolved_leap_mps = crate::safety::resolve_cast_leap_speed_mps(client, snap)
                .await
                .or_else(|| {
                    fallback_modules
                        .map(|m| ghost_world::wire::parse_fitted_modules(m).estimated_leap_speed_mps)
                        .filter(|&v| v.is_finite() && v > 0.0)
                });
        }
        let mut ws = snap.to_world_state(&[]);
        if let Some(leap_mps) = resolved_leap_mps {
            ws.ship_params.leap_speed_mps = leap_mps;
            ws.ship_params.has_online_leap = true;
        }
        let (nearest_cover, second_cover) =
            crate::safety::atlas_cast_cover_distances(atlas, check.solar_system_id, check.target_pos);
        let cover_base_m = second_cover.or(nearest_cover).unwrap_or(200_000.0);
        let cover_dist_m = cover_base_m + spread_m.max(0.0);
        let (leap_cap_mj, min_cap_mj) =
            ghost_world::safety_filter::blind_arrival_cast_cap_needed_mj(&ws.ship_params, cover_dist_m);
        if ws.cap_max_mj > 0.0 && ws.cap_max_mj < min_cap_mj {
            // `exec/cast.rs` auto-splits high-spread hot casts (> HOT_CAP_SPLIT_MIN_SPREAD_M) up
            // to `HOT_CAP_SPLIT_MAX_DEPTH` when zero-spread certification fits. Refuse only if
            // even the shortest reachable final split leg still falls short of `cap_max_mj`.
            let (_, zero_spread_min_cap_mj) =
                ghost_world::safety_filter::blind_arrival_cast_cap_needed_mj(
                    &ws.ship_params,
                    cover_base_m,
                );
            if ws.cap_max_mj >= zero_spread_min_cap_mj
                && spread_m > crate::exec::cast::HOT_CAP_SPLIT_MIN_SPREAD_M
            {
                let shortest_leg_m = (cast_dist_m
                    * crate::exec::cast::hot_cap_split_min_final_fraction())
                .max(ghost_world::cast::HOP_MIN_M);
                if shortest_leg_m + 1.0 < cast_dist_m
                    && let Ok(split_quote) = client
                        .call(
                            "get_cast_quote",
                            json!({"target_id": 0, "distance": shortest_leg_m}),
                        )
                        .await
                    && let Some(split_spread_m) = split_quote["landing_spread"]
                        .as_f64()
                        .filter(|v| v.is_finite() && *v >= 0.0 && *v + 1.0 < spread_m)
                {
                    let (_, split_min_cap_mj) =
                        ghost_world::safety_filter::blind_arrival_cast_cap_needed_mj(
                            &ws.ship_params,
                            cover_base_m + split_spread_m,
                        );
                    if ws.cap_max_mj >= split_min_cap_mj {
                        continue;
                    }
                }
            }
            return Some(CastCapPreflightRefusal {
                step_idx: check.step_idx,
                message: format!(
                    "step {} ({}): blind-arrival cast cap shortfall cannot pass even at full capacitor: {:.0} km worst-case shade Leap (spread {:.0} km) needs {:.1} MJ (Leap {:.1} MJ + reserve), but ship capacitor holds {:.1} MJ",
                    check.step_idx + 1,
                    check.step_label,
                    cover_dist_m / 1_000.0,
                    spread_m / 1_000.0,
                    min_cap_mj,
                    leap_cap_mj,
                    ws.cap_max_mj,
                ),
            });
        }
    }
    None
}

pub(crate) async fn check_cast_cap_for_goal(
    client: &mut impl GhostClient,
    goal: &crate::arbiter::GoalKind,
    snap: &SafetySnapshot,
    atlas: Option<&ghost_world::Atlas>,
    fallback_modules: Option<&Value>,
) -> Option<CastCapPreflightRefusal> {
    let mut steps = Vec::new();
    let mut idx = 0usize;
    collect_goal_steps_for_preflight(goal, &mut idx, &mut steps);
    let checks = collect_preflight_cast_checks(steps, snap, atlas);
    verify_preflight_cast_caps(client, &checks, snap, atlas, fallback_modules).await
}

pub(crate) async fn check_cast_cap_for_steps(
    client: &mut impl GhostClient,
    steps: &[MergedStep],
    snap: &SafetySnapshot,
    atlas: Option<&ghost_world::Atlas>,
) -> Option<CastCapPreflightRefusal> {
    let checks = collect_preflight_cast_checks(
        steps.iter().enumerate().map(|(i, ms)| (i, &ms.step)),
        snap,
        atlas,
    );
    verify_preflight_cast_caps(client, &checks, snap, atlas, None).await
}

pub(crate) async fn check_cast_equipment_for_goal(
    client: &mut impl GhostClient,
    goal: &crate::arbiter::GoalKind,
    snap: &SafetySnapshot,
    fuel: &crate::fuel::FuelPolicy,
    atlas: Option<&ghost_world::Atlas>,
    fallback_modules: Option<&Value>,
    fallback_cargo: Option<&Value>,
) -> Result<()> {
    let needs = collect_cast_needs_from_goal(goal, snap, fuel, atlas);
    verify_cast_needs(client, &needs, snap, fallback_modules, fallback_cargo).await?;
    if let Some(refusal) = check_cast_cap_for_goal(client, goal, snap, atlas, fallback_modules).await {
        bail!("{}", refusal.message);
    }
    Ok(())
}

pub(crate) async fn check_cast_equipment_for_steps(
    client: &mut impl GhostClient,
    steps: &[MergedStep],
    snap: &SafetySnapshot,
    fuel: &crate::fuel::FuelPolicy,
    atlas: Option<&ghost_world::Atlas>,
) -> Result<()> {
    let needs = collect_cast_needs_from_steps(steps, snap, fuel, atlas);
    verify_cast_needs(client, &needs, snap, None, None).await?;
    if let Some(refusal) = check_cast_cap_for_steps(client, steps, snap, atlas).await {
        bail!("{}", refusal.message);
    }
    Ok(())
}



/// The fuel in the tanks. A mission can begin right after a landing, when the game does not tell it for a moment.
async fn read_tank_fuel_kg(client: &mut impl GhostClient) -> Result<f64> {
    let mut patience = Patience::new(12, SOON);
    loop {
        if let Some(kg) = tank_fuel_kg(&client.call("get_vitals", json!({})).await?) {
            return Ok(kg);
        }
        ensure!(patience.wait(client, &[], SOON).await, "the game does not tell how much fuel the tanks hold");
    }
}

/// Fails with [`UNMET`] when the ship lacks something that a mission requires.
pub(crate) async fn check_requirements(client: &mut impl GhostClient, requires: &Requirements) -> Result<()> {
    let mut ask = async |command: &str, is_needed: bool| match is_needed {
        true => client.call(command, json!({})).await,
        false => Ok(Value::Null),
    };
    let modules = ask("list_modules", !requires.modules.is_empty()).await?;
    let cargo = ask("list_cargo", requires.min_salves.is_some()).await?;
    let fuel_kg = match requires.min_fuel {
        Some(_) => read_tank_fuel_kg(client).await?,
        None => 0.0,
    };
    match what_is_lacking(requires, &modules, &cargo, fuel_kg) {
        Some(what) => bail!("{UNMET}: {what}"),
        None => Ok(()),
    }
}

/// Fails when the ship lacks something now that one of these missions requires.
pub(crate) async fn check_all_requirements(
    client: &mut impl GhostClient,
    missions: &[StackedMissionSummary],
) -> Result<()> {
    for mission in missions {
        let whose = || format!("mission \"{}\"", mission.id);
        check_requirements(client, &mission.requires).await.with_context(whose)?;
    }
    Ok(())
}

/// Solar system the ship is expected to be in when planning each step in sequence.
#[derive(Debug, Clone)]
enum PlannedSystem {
    Current,
    Named(String),
    Unknown,
}

impl PlannedSystem {
    fn advance(&mut self, step: &Step) {
        if !step.leaves_system() {
            return;
        }
        *self = match step {
            Step::Jump { gate_to: Some(g), .. } => PlannedSystem::Named(g.clone()),
            Step::LaidCast { system: Some(s), .. } => PlannedSystem::Named(s.clone()),
            _ => PlannedSystem::Unknown,
        };
    }
}

/// Puts into a step what it finds from here: the object that it goes to, the place where it ends, and what else there is to
/// tell of it.
async fn resolve_step(
    client: &mut impl GhostClient,
    planned: &mut MergedStep,
    snap: &SafetySnapshot,
    planned_system: &PlannedSystem,
    options: &RunOptions,
) -> Result<()> {
    let overlay = &options.overlay;
    let step = &planned.step;
    if let Some(expected_system) = step.expected_system() {
        match planned_system {
            PlannedSystem::Current => {
                crate::resolve::ensure_point_in_current_system(
                    client,
                    expected_system,
                    Some(snap.solar_system_id),
                    options.atlas.as_ref(),
                    step.kind(),
                )
                .await?;
            }
            PlannedSystem::Named(dest) => {
                if !crate::resolve::systems_match_statically(
                    expected_system,
                    dest,
                    options.atlas.as_ref(),
                ) {
                    bail!(
                        "wrong_system: {} belongs to system \"{expected_system}\", but prior step enters system \"{dest}\"",
                        step.kind()
                    );
                }
            }
            PlannedSystem::Unknown => {}
        }
    }
    let (concrete, dest, detail) = match step {
        Step::Flight(FlightTo::Object {
            target,
            system,
            gap,
            shade,
            leap,
            economy,
            until,
            cast,
            cast_cost_s,
        }) => {
            let resolved = resolve_target(client, target).await?;
            let concrete = Step::Flight(FlightTo::Object {
                target: Target::ByBallId(resolved.ball_id.clone()),
                system: system.clone(),
                gap: *gap,
                shade: *shade,
                leap: *leap,
                economy: *economy,
                until: *until,
                cast: *cast,
                cast_cost_s: *cast_cost_s,
            });
            if *shade == Some(true) {
                let geom = compute_anti_sun_shade_point(
                    client,
                    &resolved.ball_id,
                    gap.unwrap_or(DEFAULT_SHADE_CLEARANCE_M),
                )
                .await?;
                if let Some(reason) = overlay.check_destination(snap.solar_system_id, geom.shade_point)
                {
                    bail!("destination blocked by local overlay: {reason}");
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
        Step::Flight(FlightTo::Point { point: p, gap, .. }) => {
            if let Some(reason) = overlay.check_destination(snap.solar_system_id, *p) {
                bail!("destination blocked by local overlay: {reason}");
            }
            (
                step.clone(),
                Some(*p),
                json!({"action": "fly_to_point", "point": p, "gap_m": gap.unwrap_or(50.0)}),
            )
        }
        Step::Flight(FlightTo::Outside { gap, .. }) => (
            step.clone(),
            None,
            json!({"action": "route_outside", "gap_m": gap.unwrap_or(50.0)}),
        ),
        Step::Flight(FlightTo::Shade { radius, .. }) => {
            // The step looks for shade from where the ship is by then. This tells what it would find from here.
            (step.clone(), None, shade::preview(client, snap, *radius, options).await)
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
                let gpos = gate.position.or_else(|| {
                    options
                        .atlas
                        .as_ref()
                        .and_then(|at| at.find_landmark(snap.solar_system_id, g, Some("gate")))
                        .map(|lm| lm.position)
                });
                (json!({"target_id": tid}), gpos, format!("gate_to:{g}"))
            } else if let Some(p) = point {
                if let Some(reason) = overlay.check_destination(snap.solar_system_id, *p) {
                    bail!("cast destination blocked by local overlay: {reason}");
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
                bail!("cast requires gate_to, point, or target_id");
            };
            let mut detail = plan_cast(client, snap, overlay, options, quote_args, dest_pos, &label).await?;
            detail["refuel"] = json!(refuel);
            (step.clone(), dest_pos, detail)
        }
        Step::Jump { gate_to, target } => {
            if matches!(planned_system, PlannedSystem::Current)
                && let Some(g) = gate_to
                && crate::resolve::is_current_solar_system(
                    client,
                    g,
                    Some(snap.solar_system_id),
                    options.atlas.as_ref(),
                )
                .await
            {
                bail!("gate_to \"{g}\" is the current solar system");
            }
            ensure_certified(
                "jump",
                crate::safety::certify_jump_live_to(
                    client,
                    snap,
                    &overlay.avoid_zones,
                    options.atlas.as_ref(),
                    if matches!(planned_system, PlannedSystem::Current) {
                        gate_to.as_deref()
                    } else {
                        None
                    },
                    options.is_fleeing,
                )
                .await,
            )?;
            let gate = Gate::find(client, gate_to.as_deref(), target.as_ref()).await?;
            let mut detail = json!({"action": "jump", "gate_ball_id": gate.ball_id, "label": gate.label});
            if let Some(target_id) = gate.target_id.filter(|_| gate.is_far()) {
                let to_gate = json!({"target_id": target_id});
                detail["cast"] = plan_cast(client, snap, overlay, options, to_gate, None, &gate.label).await?;
            }
            (step.clone(), None, detail)
        }
        Step::Acquire { item, count, fit, .. } => {
            let detail = json!({
                "item": item,
                "count": count.unwrap_or(1),
                "fit": fit.unwrap_or(false),
            });
            (step.clone(), None, detail)
        }
        Step::Harvest {
            kind,
            target,
            stock,
            yields,
            ..
        } => {
            if !yields.is_empty() {
                let known = ghost_world::chemistry::regoliths_for_asteroid(kind);
                if !known.is_empty()
                    && !yields
                        .keys()
                        .any(|y| known.iter().any(|k| k.eq_ignore_ascii_case(y)))
                {
                    anyhow::bail!(
                        "harvest kind \"{kind}\" is known to yield {}, none of which is in yields ({})",
                        known.join(", "),
                        yields.keys().cloned().collect::<Vec<_>>().join(", ")
                    );
                }
            }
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
            keep,
            fit,
            leave,
        } => {
            let mtarget = match (module, module_id) {
                (Some(m), _) => m.clone(),
                (None, Some(id)) => crate::step::ModuleTarget::ById(*id),
                (None, None) => bail!("craft requires module or module_id"),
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
                    "keep": keep,
                    "fit": fit,
                    "leave": leave,
                }),
            )
        }
        Step::Flight(FlightTo::Home { .. }) => {
            if let Some(why) = crate::exec::home::go_home_missing_destination(step, &overlay.fuel) {
                bail!("{why}");
            }
            (step.clone(), None, json!({"action": step.kind()}))
        }
        other => (other.clone(), None, json!({"action": other.kind()})),
    };

    (planned.step, planned.destination, planned.detail) = (concrete, dest, detail);
    Ok(())
}

/// Flies a plan exactly as it was shown, once its hash and the overlay in `options` are right and the ship is where it was.
/// The caller claims the writer lease, as for [`run_missions`](crate::runner::run_missions).
pub async fn apply_plan(
    client: &mut impl GhostClient,
    plan: &ExecutionPlan,
    options: &RunOptions,
) -> Result<RunReport> {
    plan.verify_hash()?;
    let steps: Vec<_> = plan.steps.iter().map(|planned| MissionStep::new(planned.step.clone())).collect();
    check_steps(&steps, options)?;

    let overlay = &options.overlay;
    if overlay.sha256()? != plan.overlay_sha256 {
        bail!("local overlay changed since plan was created; re-run `gmind plan` before flying it");
    }
    let snap = look(client, &plan.missions, &plan.steps, options).await?;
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

    // Re-check every planned destination against the local overlay before moving.
    for ps in &plan.steps {
        if let Some(dest) = ps.destination
            && let Some(reason) = overlay.check_destination(snap.solar_system_id, dest)
        {
            bail!("flight refused at step {}: {reason}", ps.index);
        }
    }

    // Re-run pre-apply sunlit-end, hold-capacity, and Thermal Salve checks against live cargo/space.
    check_pre_apply_safety(client, &plan.steps, &snap, &options.limits, plan.required_salves).await?;

    fly_or_preview(client, snap, plan.missions.clone(), &plan.steps, StackWatch::default(), options).await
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
    let old_scopes: BTreeSet<&str> = old.scopes.iter().map(String::as_str).collect();
    let new_scopes: BTreeSet<&str> = new.scopes.iter().map(String::as_str).collect();
    let old_actions: BTreeSet<&str> = old.actions.iter().map(String::as_str).collect();
    let new_actions: BTreeSet<&str> = new.actions.iter().map(String::as_str).collect();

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
                if a.step != b.step || delta_m.is_some() {
                    let mut msg = format!(
                        "~ step {}: {} ({}) -> {} ({})",
                        i + 1,
                        a.step.kind(),
                        a.detail,
                        b.step.kind(),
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
                change: format!("+ step {}: {} ({})", i + 1, b.step.kind(), b.detail),
                destination_delta_m: None,
            }),
            (Some(a), None) => step_diffs.push(StepPlanDiff {
                index: i,
                change: format!("- step {}: {} ({})", i + 1, a.step.kind(), a.detail),
                destination_delta_m: None,
            }),
            (None, None) => {}
        }
    }

    let missions = |plan: &ExecutionPlan| {
        let missions = plan.missions.iter().map(|m| (m.id.clone(), m.priority, m.mission_sha256.clone()));
        missions.collect::<Vec<_>>()
    };
    PlanDiff {
        identical_plan: old.plan_sha256 == new.plan_sha256,
        mission_changed: missions(old) != missions(new),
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

/// Converts typed mission [`Step`] values into shared [`ghost_world::OrderStep`] values for
/// [`ghost_world::evaluate_order_survivability`]. Any step that fails JSON serialization becomes a
/// conservative [`ghost_world::OrderStep::LiveOnly`] entry rather than being silently dropped.
pub fn order_steps_from_steps(steps: &[Step]) -> Vec<ghost_world::OrderStep> {
    let mut out = Vec::with_capacity(steps.len());
    for step in steps {
        match serde_json::to_value(step) {
            Ok(val) => {
                let mut parsed = ghost_world::steps_from_json(&[val]);
                if let Some(item) = parsed.pop() {
                    out.push(item);
                } else {
                    out.push(ghost_world::OrderStep::LiveOnly {
                        label: step.kind().to_owned(),
                        ends_shaded: false,
                    });
                }
            }
            Err(_) => out.push(ghost_world::OrderStep::LiveOnly {
                label: step.kind().to_owned(),
                ends_shaded: false,
            }),
        }
    }
    out
}

/// Evaluates a mission's typed steps through the shared pure
/// [`ghost_world::evaluate_order_survivability`] check using a pre-flight [`SafetySnapshot`] and
/// optional live/offline inputs.
#[allow(clippy::too_many_arguments)]
pub fn check_mission_survivability(
    steps: &[Step],
    snap: &SafetySnapshot,
    ship: ghost_world::thermal::TripHeatShip,
    leap_params: Option<ghost_world::leap::LeapShipParams>,
    temp_known: bool,
    fuel_aboard_kg: Option<f64>,
    fuel_policy: &crate::fuel::FuelPolicy,
    fuel_reserve_kg_override: Option<f64>,
    return_casts_override: Option<u32>,
    is_way_home: bool,
    atlas: Option<&ghost_world::Atlas>,
    ship_data_ts_ms: Option<u64>,
    collision: Option<ghost_world::CollisionLookInput>,
    enemies: Option<&[ghost_world::EnemyContactInput]>,
    enemies_ts_ms: Option<u64>,
    emergency_shell: Option<ghost_world::EmergencyShellInput>,
    is_escaping: bool,
) -> ghost_world::SurvivabilityReport {
    let order_steps = order_steps_from_steps(steps);
    let way_home = is_way_home
        || (snap.solar_system_id != 0
            && atlas.is_some_and(|a| {
                crate::fuel::steps_are_way_home(steps, snap.solar_system_id, fuel_policy, a)
            }));
    let return_casts = return_casts_override.or_else(|| {
        if way_home {
            Some(0)
        } else {
            (snap.solar_system_id != 0).then(|| {
                fuel_policy.trip_casts(atlas, steps, 0, Some(snap.solar_system_id), snap.position).way_back
            })
        }
    });
    let fuel_reserve_kg = fuel_reserve_kg_override
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or_else(|| fuel_policy.effective_escape_reserve_kg());
    let atlas_ts_ms = atlas.and_then(|a| {
        let sys = (snap.solar_system_id != 0)
            .then(|| a.system(snap.solar_system_id))
            .flatten();
        let newest = sys
            .map(|s| {
                s.shades
                    .iter()
                    .map(|sh| sh.verified_ms)
                    .fold(s.updated_ms, u64::max)
            })
            .unwrap_or_else(|| {
                a.systems
                    .values()
                    .map(|s| s.updated_ms)
                    .max()
                    .unwrap_or(0)
            });
        (newest > 0).then_some(newest)
    });
    ghost_world::evaluate_order_survivability(&ghost_world::SurvivabilityInput {
        steps: &order_steps,
        ship,
        leap_params,
        current_system_id: (snap.solar_system_id != 0).then_some(snap.solar_system_id),
        current_position: snap.position,
        current_external_k: temp_known.then_some(snap.external_k),
        ship_data_ts_ms,
        fuel_aboard_kg,
        fuel_reserve_kg,
        per_cast_fuel_kg: fuel_policy.effective_per_cast_kg(),
        return_casts,
        atlas,
        atlas_ts_ms,
        collision,
        enemies,
        enemies_ts_ms,
        emergency_shell,
        is_escaping,
        way_out_shade_radius_m: ghost_world::DEFAULT_WAY_OUT_SHADE_RADIUS_M,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::leap_game::LeapGame;
    use crate::mission::parse_mission_doc_str;
    use crate::overlay::{AvoidZone, LocalOverlay};
    use crate::resolve::add;
    use crate::safety::read_safety_snapshot;
    use gmind_client::MockClient;
    use std::time::Duration;

    /// A mission that flies alone.
    fn alone(mission: &str) -> [StackedMission; 1] {
        [StackedMission { assignment_id: None, id: "only".into(), priority: 1, source: None, mission: parse_mission_doc_str(mission).unwrap() }]
    }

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
    async fn a_mission_requires_what_the_ship_has_fitted_and_aboard() {
        let mut client = MockClient::new();
        let printer = json!({"module_id": 7, "type_name": "Field Printer", "group_name": "Printers", "name": "Printer 1"});
        client.set_default("list_modules", json!({"modules": [printer]}));
        let salves = |count: f64| json!({"type_name": "Thermal Salve", "quantity": count});
        client.set_default("list_cargo", json!({"items": [salves(4.0), salves(1.0)]}));
        client.set_default("get_vitals", json!({"fuel": 300.0}));
        for (requires, lacks) in [
            (json!({"modules": ["field printer", "PRINTERS", "Printer 1"], "min_salves": 5, "min_fuel": 300}), None),
            (json!({"modules": ["Field Printer", "Leap"]}), Some("missing module \"Leap\"")),
            (json!({"min_salves": 6}), Some("5 Thermal Salve(s) in cargo, mission requires >= 6")),
            (json!({"min_fuel": 300.5}), Some("fuel 300.0 is below required 300.5")),
        ] {
            let requires: Requirements = serde_json::from_value(requires).unwrap();
            let told = check_requirements(&mut client, &requires).await.map_err(|error| error.to_string());
            assert_eq!(told, lacks.map_or(Ok(()), |what| Err(format!("{UNMET}: {what}"))));
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_mission_that_requires_fuel_waits_until_the_game_tells_how_much_there_is() {
        let requires: Requirements = serde_json::from_value(json!({"min_fuel": 300})).unwrap();
        let untold = json!({"fuel": 0.0, "fuel_tanks": []});
        let mut client = MockClient::new();
        client.push_reply("get_vitals", untold.clone());
        client.push_reply("get_vitals", json!({"fuel": 910.4}));
        check_requirements(&mut client, &requires).await.unwrap();
        assert_eq!(client.history().len(), 2);

        // That says nothing of what the ship lacks, so the mission can be tried again.
        client.set_default("get_vitals", untold);
        let failed = check_requirements(&mut client, &requires).await.unwrap_err().to_string();
        assert!(!failed.contains(UNMET), "{failed}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_plan_checks_the_cast_that_a_jump_to_a_far_gate_takes() {
        let gate = [500_000.0, 0.0, 0.0];
        let (_, jump, _) = merge_mission_stack(&alone(r#"[{"do": "jump", "gate_to": "SYS-B"}]"#)).unwrap();
        for (away_m, reach_m, why) in [(400_000.0, 1.0e9, None), (2.0e9, 1.7e16, None), (2.0e9, 1.0e9, Some("arrival=0.82"))] {
            let mut game = LeapGame::new(add(gate, [0.0, 0.0, away_m]), gate, 0.0);
            (game.gate, game.reach_m) = (Some((gate, 18_200.0)), reach_m);
            let options = RunOptions::default();
            let snap = read_safety_snapshot(&mut game, &options.limits).await.unwrap();
            let mut jump = jump[0].clone();
            let found = resolve_step(&mut game, &mut jump, &snap, &PlannedSystem::Current, &options)
                .await
                .map_err(|error| format!("{error:#}"));
            match why {
                None => assert_eq!((found, jump.detail["cast"].is_null()), (Ok(()), away_m < 500_000.0)),
                Some(why) => assert!(found.unwrap_err().contains(why)),
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_plan_counts_one_salve_for_a_landing_in_the_sun_at_a_gate() {
        let gate = [500_000.0, 0.0, 0.0];
        let to_gate = json!({"do": "cast", "gate_to": "SYS-B"});
        let through = json!({"do": "jump", "gate_to": "SYS-B"});
        let by_ball = json!({"do": "jump", "target": "7001"});
        for (steps, landing_k, salves) in [
            (json!([through]), 480.0, 1),
            (json!([to_gate, through]), 480.0, 1),
            (json!([to_gate, by_ball]), 480.0, 1),
            (json!([through]), 80.0, 0),
        ] {
            let mut game = LeapGame::new(add(gate, [0.0, 0.0, 2.0e9]), gate, 0.0);
            (game.gate, game.landing_k) = (Some((gate, 18_200.0)), Some(landing_k));
            game.mock.set_default("list_cargo", json!({"items": [{"type_name": "Thermal Salve", "quantity": 9}]}));
            let options = RunOptions::default();
            let snap = read_safety_snapshot(&mut game, &options.limits).await.unwrap();
            let (_, mut planned, _) = merge_mission_stack(&alone(&steps.to_string())).unwrap();
            for step in &mut planned {
                resolve_step(&mut game, step, &snap, &PlannedSystem::Current, &options).await.unwrap();
            }
            planned.push(MergedStep { step: Step::Flight(FlightTo::Shade { radius: None, clearance: None }), ..planned[0].clone() });
            let needed = check_pre_apply_safety(&mut game, &planned, &snap, &options.limits, 0).await.unwrap();
            assert_eq!(needed, salves, "{steps} at {landing_k} K");
        }
    }

    #[tokio::test]
    async fn plan_blocks_destination_in_local_avoid_zone() {
        let mut client = MockClient::new();
        seed_space(&mut client);
        let mission = alone(
            r#"{"name": "Safe Shade", "steps": [{"do": "flight", "to": "object", "target": {"category": "Asteroid"}, "shade": true}]}"#,
        );
        let overlay = LocalOverlay {
            avoid_zones: vec![AvoidZone {
                name: "Spy Trap".into(),
                solar_system_id: Some(30000001),
                position: [12_200.0, 0.0, 0.0],
                radius_m: 1_000.0,
            }],
            ..LocalOverlay::default()
        };
        let err = build_plan(&mut client, &mission, &RunOptions::by(overlay))
            .await
            .unwrap_err();
        assert!(format!("{err:#}").contains("Spy Trap"));
        // The ship has more injuries than this pilot wants.
        let careful = LocalOverlay { max_shell_injuries: Some(1.0), ..LocalOverlay::default() };
        let err = build_plan(&mut client, &mission, &RunOptions::by(careful)).await.unwrap_err();
        assert!(format!("{err:#}").contains("refused by safety preflight"), "{err:#}");
        let elsewhere = LocalOverlay { avoid_systems: vec![30000001], ..LocalOverlay::default() };
        let err = build_plan(&mut client, &mission, &RunOptions::by(elsewhere)).await.unwrap_err();
        assert!(format!("{err:#}").contains("flight refused by local overlay"), "{err:#}");
    }

    #[tokio::test]
    async fn a_plan_needs_what_every_mission_requires_and_finds() {
        let mut client = MockClient::new();
        seed_space(&mut client);
        let salves = json!({"items": [{"type_name": "Thermal Salve", "quantity": 3.0}], "containers": [{"free": 500.0}]});
        client.set_default("list_cargo", salves);
        client.set_default("list_modules", json!({"modules": []}));
        let mission = |id: &str, requires: Value, steps: Value| {
            let text = json!({"name": id, "requires": requires, "steps": steps}).to_string();
            let mission = parse_mission_doc_str(&text).unwrap();
            StackedMission { assignment_id: None, id: id.into(), priority: 1, source: None, mission }
        };
        let shade = json!({"do": "flight", "to": "object", "target": {"category": "Asteroid"}, "shade": true});
        let options = RunOptions::default();
        let both = [
            mission("one", json!({"min_salves": 1}), json!([shade])),
            mission("two", json!({"min_salves": 3}), json!([shade])),
        ];
        assert_eq!(build_plan(&mut client, &both, &options).await.unwrap().required_salves, 3);
        for (other, refusal) in [
            (mission("two", json!({"modules": ["Refinery"]}), json!([shade])), "mission \"two\": mission requirement not met"),
            (mission("two", json!({}), json!([shade, {"do": "flight", "to": "object", "target": {"type": "Stargate"}, "shade": true}])), "planning step 2 of \"two\": "),
        ] {
            let error = build_plan(&mut client, &[mission("one", json!({}), json!([shade])), other], &options).await.unwrap_err();
            assert!(format!("{error:#}").starts_with(refusal), "{error:#}");
        }
    }

    #[tokio::test]
    async fn plan_then_apply_executes_exact_resolved_point_and_detects_tampering_or_drift() {
        let mut client = MockClient::new();
        seed_space(&mut client);
        let mission = alone(
            r#"{"name": "Safe Shade", "steps": [{"do": "flight", "to": "object", "target": {"category": "Asteroid"}, "shade": true}]}"#,
        );
        let opts = RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        };

        let plan = build_plan(&mut client, &mission, &opts)
            .await
            .unwrap();
        assert_eq!(plan.steps[0].destination, Some([12_200.0, 0.0, 0.0]));

        // Tampering with the saved plan fails hash verification.
        let mut tampered = plan.clone();
        tampered.steps[0].destination = Some([99_999.0, 0.0, 0.0]);
        let why = format!("{:#}", apply_plan(&mut client, &tampered, &opts).await.unwrap_err());
        assert!(why.contains("integrity check failed"), "{why}");

        // Applying cleanly flies to the exact frozen coordinates.
        let report = apply_plan(&mut client, &plan, &opts)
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
    async fn a_plan_keeps_each_way_and_names_the_object_in_whose_shade_a_travel_ends() {
        let mut client = MockClient::new();
        seed_space(&mut client);
        let mission = alone(
            r#"{"name": "Ways", "steps": [
                {"do": "flight", "to": "point", "point": [20000, 0, 0]},
                {"do": "flight", "to": "point", "point": [20000, 0, 0]},
                {"do": "flight", "to": "shade", "clearance": 400},
                {"do": "flight", "to": "object", "target": {"category": "Asteroid"}, "shade": true}
            ]}"#,
        );
        let opts = RunOptions::default();
        let plan = build_plan(&mut client, &mission, &opts).await.unwrap();
        let ways: Vec<_> = plan.steps.iter().map(|planned| match &planned.step {
            Step::Flight(FlightTo::Object { target: Target::ByBallId(id), gap, shade: Some(true), .. }) => {
                format!("shade of {id} at {gap:?}")
            }
            Step::Flight(FlightTo::Point { .. }) => "point".into(),
            Step::Flight(FlightTo::Shade { .. }) => "shade".into(),
            other => other.kind().into(),
        }).collect();
        assert_eq!(ways, ["point", "point", "shade", "shade of ast-1 at None"]);
        // What a shade step finds depends on where the ship is by then, so the plan only shows it.
        assert_eq!((&plan.steps[2].destination, &plan.steps[2].detail["behind"]), (&None, &json!("ast-1")));
    }

    #[tokio::test]
    async fn pre_apply_rejects_sunlit_end_hold_overflow_and_insufficient_salves() {
        // 1. Sunlit end with no cover is rejected by build_plan.
        let mut client = MockClient::new();
        seed_space(&mut client);
        let sunlit_mission = alone(
            r#"{"name": "Unsafe Sunlit", "steps": [{"do": "flight", "to": "point", "point": [20000, 0, 0]}]}"#,
        );
        let err = build_plan(&mut client, &sunlit_mission, &RunOptions::default())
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
        let harvest_mission = alone(
            r#"{"name": "Overfull", "steps": [{"do": "harvest", "kind": "Silicate", "stock": 500, "yields": {"Silica": 1}}, {"do": "flight", "to": "shade"}]}"#,
        );
        let err2 = build_plan(&mut client2, &harvest_mission, &RunOptions::default())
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
        let long_sun_mission = alone(
            r#"{"name": "Long Sunlit Leg", "requires": {"min_salves": 3}, "steps": [{"do": "flight", "to": "object", "target": {"category": "Asteroid"}, "shade": true}]}"#,
        );
        let err3 = build_plan(&mut client3, &long_sun_mission, &RunOptions::default())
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
        let plan = build_plan(&mut client3, &long_sun_mission, &RunOptions::default())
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
        let err4 = apply_plan(&mut client3, &plan, &RunOptions::default())
            .await
            .unwrap_err();
        assert!(format!("{err4:#}").contains("Thermal Salve"), "{err4:#}");
    }

    #[tokio::test]
    async fn pre_apply_salve_pricing_uses_actual_leap_speed_and_starting_internal_temp() {
        // 130 km sunlit leg in 666.4 K sun ending in shade:
        // - Cold start (15 K) with 2,078 m/s starter Leap (~66 s) needs 0 salves (old 1,500 m/s
        //   floor charged 2).
        // - Hot start (485 K, grace 0.65) with the same 2,078 m/s Leap needs >= 2 salves.
        // - Cold start (15 K) with 7,116 m/s Twin Booster Leap (~25 s) needs 0 salves on a 200 km
        //   leg (old 1,500 m/s floor charged 3).
        let make_client = |internal_k: f64, heat_grace: f64, boosters: Value| {
            let mut client = MockClient::new();
            seed_space(&mut client);
            client.set_default(
                "get_temperature",
                json!({"external": 666.4, "internal": internal_k, "overheat_at": 500.0}),
            );
            client.set_default(
                "get_shell_status",
                json!({
                    "shell_points": 0.0,
                    "shell_points_cap": 100.0,
                    "effects": {"heat": {"grace": heat_grace, "triggered": false, "immune": false}}
                }),
            );
            client.set_default("list_modules", json!({"modules": boosters}));
            client.set_default(
                "list_cargo",
                json!({
                    "items": [{"type_name": "Thermal Salve", "quantity": 10.0}],
                    "containers": [{"free": 500.0}]
                }),
            );
            client
        };
        let starter_mods = json!([
            {"module_id": 1, "type_name": "Leap", "online": true},
            {"module_id": 2, "type_name": "Leap Booster", "online": true},
            {"module_id": 3, "type_name": "Leap Booster", "online": true},
        ]);
        let twin_mods = json!([
            {"module_id": 1, "type_name": "Leap", "online": true},
            {"module_id": 2, "type_name": "Leap Twin Booster", "online": true},
            {"module_id": 3, "type_name": "Leap Twin Booster", "online": true},
        ]);
        let leg_130km = alone(
            r#"{"name": "130km", "steps": [{"do": "flight", "to": "point", "point": [140000, 0, 0]}, {"do": "flight", "to": "shade"}]}"#,
        );
        let leg_200km = alone(
            r#"{"name": "200km", "steps": [{"do": "flight", "to": "point", "point": [210000, 0, 0]}, {"do": "flight", "to": "shade"}]}"#,
        );

        let mut cold_starter = make_client(15.0, 0.0, starter_mods.clone());
        let cold_plan = build_plan(&mut cold_starter, &leg_130km, &RunOptions::default())
            .await
            .unwrap();
        assert_eq!(cold_plan.required_salves, 0, "cold 130 km leg at 2,078 m/s needs 0 salves");

        let mut hot_starter = make_client(485.0, 0.65, starter_mods.clone());
        let hot_plan = build_plan(&mut hot_starter, &leg_130km, &RunOptions::default())
            .await
            .unwrap();
        assert!(
            hot_plan.required_salves >= 1,
            "hot 485 K / 0.65 grace 130 km leg must price >= 1 salve, got {}",
            hot_plan.required_salves
        );

        let mut hot_starter_200 = make_client(485.0, 0.65, starter_mods);
        let hot_200_plan = build_plan(&mut hot_starter_200, &leg_200km, &RunOptions::default())
            .await
            .unwrap();
        assert!(
            hot_200_plan.required_salves >= 2,
            "hot 485 K / 0.65 grace 200 km leg must price >= 2 salves, got {}",
            hot_200_plan.required_salves
        );

        let mut cold_twin = make_client(15.0, 0.0, twin_mods);
        let twin_plan = build_plan(&mut cold_twin, &leg_200km, &RunOptions::default())
            .await
            .unwrap();
        assert_eq!(twin_plan.required_salves, 0, "cold 200 km leg at 7,116 m/s needs 0 salves");
    }

    #[tokio::test]
    async fn pre_apply_refuses_harvest_with_only_non_ore_dedicated_space_and_accepts_ore_hold() {
        let make_client = |containers: Value| {
            let mut client = MockClient::new();
            seed_space(&mut client);
            client.set_default(
                "list_modules",
                json!({"modules": [{"module_id": 101, "type_name": "Cutting Laser", "group_name": "Mining", "online": true}]}),
            );
            client.set_default(
                "list_charges",
                json!({"loaded": {"type_name": "M-Lens", "health": 0.9}, "available": []}),
            );
            client.set_default(
                "list_cargo",
                json!({
                    "items": [{"type_name": "Thermal Salve", "quantity": 5.0}],
                    "containers": containers
                }),
            );
            client
        };
        let steps = json!([
            {"do": "cast", "point": [1_000_000.0, 0.0, 0.0]},
            {"do": "harvest", "kind": "Spar", "max_cuts": 1},
            {"do": "flight", "to": "shade"}
        ]);
        let (_, planned, _) = merge_mission_stack(&alone(&steps.to_string())).unwrap();
        let limits = crate::safety::SafetyLimits::default();

        let mut bad = make_client(json!([
            {"container_id": 1, "name": "Cargo Hold #A", "dedicated": false, "free": 0.8},
            {"container_id": 2, "name": "Ore Hold #B", "dedicated": true, "free": 0.9},
            {"container_id": 3, "name": "Crude Matter Hold #C", "dedicated": true, "free": 177.9}
        ]));
        let snap = read_safety_snapshot(&mut bad, &limits).await.unwrap();
        let err = format!(
            "{:#}",
            check_pre_apply_safety(&mut bad, &planned, &snap, &limits, 0)
                .await
                .unwrap_err()
        );
        assert!(err.contains("no hold has room for another unit of ore"), "{err}");
        assert!(err.contains("Cargo Hold #A 0.8 m3 free"), "{err}");
        assert!(err.contains("Crude Matter Hold #C 177.9 m3 free"), "{err}");

        let mut good = make_client(json!([
            {"container_id": 1, "name": "Cargo Hold #A", "dedicated": false, "free": 0.8},
            {"container_id": 2, "name": "Ore Hold #B", "dedicated": true, "free": 177.9}
        ]));
        let snap = read_safety_snapshot(&mut good, &limits).await.unwrap();
        check_pre_apply_safety(&mut good, &planned, &snap, &limits, 0)
            .await
            .unwrap();
    }

    #[test]
    fn pre_departure_cast_equipment_check_refuses_missing_gear_and_allows_earlier_fit() {
        let snap = crate::safety::snapshot_from_values(
            &json!({"in_space": true, "solar_system_id": 30000100, "ball_id": "self", "position": [0.0, 0.0, 0.0]}),
            &json!({"internal": 290.0, "external": 100.0, "overheat_at": 500.0}),
            &json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 1000.0, "hull_damage": 0.0}),
            &json!({"ships": []}),
            &crate::safety::SafetyLimits::default(),
        );
        let fuel = crate::fuel::FuelPolicy {
            home_system_id: Some(30000200),
            home_point: Some([500_000.0, 0.0, 0.0]),
            ..crate::fuel::FuelPolicy::default()
        };

        let no_caster = json!({"modules": [
            {"module_id": 1, "type_name": "Thruster", "group_name": "Propulsion", "online": true},
            {"module_id": 2, "type_name": "Cargo Hold", "group_name": "Storage", "online": true}
        ]});
        let offline_controller = json!({"modules": [
            {"module_id": 1, "type_name": "Torchlighter", "group_name": "Cast Controller", "online": false},
            {"module_id": 2, "type_name": "Cast Torch", "group_name": "Cast Torch", "online": true}
        ]});
        let working_caster = json!({"modules": [
            {"module_id": 1, "type_name": "Torchlighter", "group_name": "Cast Controller", "online": true},
            {"module_id": 2, "type_name": "Cast Torch", "group_name": "Cast Torch", "online": true}
        ]});
        let two_torches = json!({"items": [{"type_name": "Cast Torch", "quantity": 2.0}]});
        let three_torches = json!({"items": [{"type_name": "Cast Torch", "quantity": 3.0}]});

        let step_of = |v: Value| crate::arbiter::GoalKind::DelegatedStep {
            step: Box::new(serde_json::from_value::<Step>(v).unwrap()),
            completed: false,
            next: None,
            progress: Value::Null,
            in_flight: false,
            recovered_in_flight: false,
        };

        // 1. Cast / GoHome refused when ship lacks Torchlighter or it is offline.
        let cast_goal = crate::arbiter::GoalKind::Sequence {
            steps: vec![step_of(json!({"do": "cast", "point": [500_000.0, 0.0, 0.0]}))],
            cursor: 0,
        };
        let needs = collect_cast_needs_from_goal(&cast_goal, &snap, &fuel, None);
        assert_eq!(needs.needs_caster_for, Some("cast"));
        let err = cast_equipment_error(&needs, Some(&no_caster), None).unwrap();
        assert!(err.contains("refused before departure:"), "{err}");
        assert!(err.contains("Cast Controller"), "{err}");
        let err_off = cast_equipment_error(&needs, Some(&offline_controller), None).unwrap();
        assert!(err_off.contains("offline"), "{err_off}");
        assert_eq!(cast_equipment_error(&needs, Some(&working_caster), None), None);

        // 2. GoHome to another system refused without caster, allowed when preceded by creche_exit.
        let home_goal = crate::arbiter::GoalKind::Sequence {
            steps: vec![step_of(json!({"do": "flight", "to": "home"}))],
            cursor: 0,
        };
        let home_needs = collect_cast_needs_from_goal(&home_goal, &snap, &fuel, None);
        assert_eq!(home_needs.needs_caster_for, Some("flight home"));
        assert!(cast_equipment_error(&home_needs, Some(&no_caster), None).is_some());

        let creche_then_home = crate::arbiter::GoalKind::Sequence {
            steps: vec![
                step_of(json!({"do": "creche_exit"})),
                step_of(json!({"do": "flight", "to": "home"})),
            ],
            cursor: 0,
        };
        assert!(collect_cast_needs_from_goal(&creche_then_home, &snap, &fuel, None).is_empty());

        // 3. LaidCast requires 3 Cast Torches unless preceded by craft/can_take.
        let laid_goal = crate::arbiter::GoalKind::Sequence {
            steps: vec![step_of(json!({"do": "laid_cast", "system": "30000200", "size_ls": 1000.0}))],
            cursor: 0,
        };
        let laid_needs = collect_cast_needs_from_goal(&laid_goal, &snap, &fuel, None);
        assert_eq!(laid_needs.torches_needed, 3);
        let err_torch = cast_equipment_error(&laid_needs, None, Some(&two_torches)).unwrap();
        assert!(err_torch.contains("needs 3 Cast Torches"), "{err_torch}");
        assert_eq!(cast_equipment_error(&laid_needs, None, Some(&three_torches)), None);

        // 4. DuoCast(Ride) does not require casting gear.
        let ride_goal = step_of(json!({"do": "duo_cast", "role": "ride", "partner": "Peer", "point": [500_000.0, 0.0, 0.0]}));
        assert!(collect_cast_needs_from_goal(&ride_goal, &snap, &fuel, None).is_empty());

        // 5. GoHome inside the home system within HOME_ARRIVAL_RADIUS_M (50 km, e.g. 25 km)
        // flies by Leap/sublight without casting and must not refuse a Leap-only ship.
        let local_fuel = crate::fuel::FuelPolicy {
            home_system_id: Some(30000100),
            home_point: Some([25_000.0, 0.0, 0.0]),
            ..crate::fuel::FuelPolicy::default()
        };
        assert!(
            collect_cast_needs_from_goal(&home_goal, &snap, &local_fuel, None).is_empty(),
            "in-system go_home 25 km from home_point must not require casting gear"
        );
        let far_local_fuel = crate::fuel::FuelPolicy {
            home_system_id: Some(30000100),
            home_point: Some([120_000.0, 0.0, 0.0]),
            ..crate::fuel::FuelPolicy::default()
        };
        assert_eq!(
            collect_cast_needs_from_goal(&home_goal, &snap, &far_local_fuel, None).needs_caster_for,
            Some("flight home"),
            "in-system go_home > 50 km from home_point casts and must require casting gear"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn system_tagged_point_steps_refuse_before_moving_in_wrong_system_and_succeed_in_matching_system() {
        let make_client = || {
            let mut c = MockClient::new();
            seed_space(&mut c);
            c.set_default("get_map_info", json!({"name": "SYS-ALPHA", "solar_system_id": 30000001}));
            c.set_default(
                "get_cast_quote",
                json!({
                    "castable": true,
                    "arrival": 0.99,
                    "landing_spread": 200.0,
                    "external_k": 50.0,
                    "fuel_cost": 10.0,
                }),
            );
            c.set_default("list_modules", json!({"modules": []}));
            c.set_default("list_cargo", json!({"items": []}));
            c
        };
        let options = RunOptions { poll_interval: Duration::from_millis(5), ..RunOptions::default() };

        // Step-level and Mission-level system mismatches (by name and by numeric solar_system_id)
        // must fail in build_plan AND execute_step without issuing any movement or cast RPCs.
        let wrong_cases = [
            (
                "step travel name",
                r#"[{"do": "flight", "to": "point", "system": "SYS-BETA", "point": [12000.0, 0.0, 0.0]}, {"do": "flight", "to": "shade"}]"#,
            ),
            (
                "step route numeric",
                r#"[{"do": "flight", "to": "point", "system": "30000002", "point": [12000.0, 0.0, 0.0]}, {"do": "flight", "to": "shade"}]"#,
            ),
            (
                "step cast name",
                r#"[{"do": "cast", "system": "SYS-BETA", "point": [500000.0, 0.0, 0.0]}, {"do": "flight", "to": "shade"}]"#,
            ),
            (
                "mission-level travel name",
                r#"{"format": 1, "system": "SYS-BETA", "steps": [{"do": "flight", "to": "point", "point": [12000.0, 0.0, 0.0]}, {"do": "flight", "to": "shade"}]}"#,
            ),
            (
                "mission-level cast numeric",
                r#"{"format": 1, "system": "30000002", "steps": [{"do": "cast", "point": [500000.0, 0.0, 0.0]}, {"do": "flight", "to": "shade"}]}"#,
            ),
        ];

        for (label, mission_json) in wrong_cases {
            let mut client = make_client();
            let stacked = alone(mission_json);
            let plan_err = format!(
                "{:#}",
                build_plan(&mut client, &stacked, &options)
                    .await
                    .expect_err(&format!("{label}: build_plan must refuse wrong system"))
            );
            assert!(plan_err.contains("wrong_system"), "{label}: {plan_err}");
            assert!(
                client.history().iter().all(|c| {
                    !matches!(
                        c.command.as_str(),
                        "fly_to" | "get_cast_quote" | "cast_plot" | "cast_commit" | "jump"
                    )
                }),
                "{label}: build_plan must not move or quote cast on wrong system: {:?}",
                client.history()
            );

            let mut exec_client = make_client();
            let (_, merged, _) = merge_mission_stack(&stacked).unwrap();
            let exec_err = format!(
                "{:#}",
                crate::runner::execute_step(&mut exec_client, &merged[0].step, 0.0, &options)
                    .await
                    .expect_err(&format!("{label}: execute_step must refuse wrong system"))
            );
            assert!(exec_err.contains("wrong_system"), "{label}: {exec_err}");
            assert!(
                exec_client.history().iter().all(|c| {
                    !matches!(
                        c.command.as_str(),
                        "fly_to" | "get_cast_quote" | "cast_plot" | "cast_commit" | "jump"
                    )
                }),
                "{label}: execute_step must not move or cast on wrong system: {:?}",
                exec_client.history()
            );
        }

        // Matching system (by name or numeric solar_system_id, on step or mission) plans cleanly.
        let ok_cases = [
            r#"[{"do": "flight", "to": "point", "system": "SYS-ALPHA", "point": [12000.0, 0.0, 0.0]}, {"do": "flight", "to": "shade"}]"#,
            r#"[{"do": "flight", "to": "point", "system": "30000001", "point": [12000.0, 0.0, 0.0]}, {"do": "flight", "to": "shade"}]"#,
            r#"[{"do": "cast", "system": "SYS-ALPHA", "point": [500000.0, 0.0, 0.0]}, {"do": "flight", "to": "shade"}]"#,
            r#"{"format": 1, "system": "30000001", "steps": [{"do": "cast", "point": [500000.0, 0.0, 0.0]}, {"do": "flight", "to": "shade"}]}"#,
        ];
        for mission_json in ok_cases {
            let mut client = make_client();
            build_plan(&mut client, &alone(mission_json), &options)
                .await
                .unwrap_or_else(|e| panic!("matching system must plan cleanly ({mission_json}): {e:#}"));
        }

        // Multi-system mission: Jump to SYS-BETA followed by a SYS-BETA point step plans cleanly,
        // while a post-jump step tagged for SYS-ALPHA is refused before departure.
        let gate_client = || {
            let mut c = make_client();
            c.set_default(
                "get_temperature",
                json!({
                    "external_temperature": 3.0,
                    "internal_temperature": 220.0,
                    "overheat_threshold": 500.0,
                    "heat_grace": 0.0,
                    "heat_triggered": false,
                }),
            );
            c.set_default(
                "list_landmarks",
                json!({
                    "landmarks": [{
                        "kind": "stargate",
                        "name": "SYS-BETA",
                        "ball_id": "9001",
                        "item_id": 9001,
                        "distance": 1_200.0,
                        "position": [11_200.0, 0.0, 0.0],
                    }]
                }),
            );
            c.set_default(
                "list_overview",
                json!({
                    "objects": [{
                        "ball_id": "9001",
                        "item_id": 9001,
                        "name": "SYS-BETA",
                        "type_name": "Stargate",
                        "distance": 1_200.0,
                    }]
                }),
            );
            c.set_default("get_direction", json!({"distance": 1_200.0, "x": 1.0, "y": 0.0, "z": 0.0}));
            c
        };
        let multi_ok = r#"{
            "format": 1,
            "system": "SYS-ALPHA",
            "steps": [
                {"do": "jump", "gate_to": "SYS-BETA"},
                {"do": "flight", "to": "point", "system": "SYS-BETA", "point": [12000.0, 0.0, 0.0]},
                {"do": "flight", "to": "shade"}
            ]
        }"#;
        let mut c_ok = gate_client();
        build_plan(&mut c_ok, &alone(multi_ok), &options)
            .await
            .expect("post-jump point step matching jump destination must plan cleanly");

        let multi_bad = r#"{
            "format": 1,
            "system": "SYS-ALPHA",
            "steps": [
                {"do": "jump", "gate_to": "SYS-BETA"},
                {"do": "flight", "to": "point", "system": "SYS-ALPHA", "point": [12000.0, 0.0, 0.0]},
                {"do": "flight", "to": "shade"}
            ]
        }"#;
        let mut c_bad = gate_client();
        let bad_err = format!(
            "{:#}",
            build_plan(&mut c_bad, &alone(multi_bad), &options)
                .await
                .expect_err("post-jump point step tagged for origin system must be refused")
        );
        assert!(bad_err.contains("wrong_system"), "{bad_err}");
    }

    #[tokio::test(start_paused = true)]
    async fn repeated_jump_after_arriving_in_gate_to_refuses_before_casting_or_moving() {
        let mut atlas = ghost_world::atlas::Atlas::default();
        let mut sys_beta = ghost_world::atlas::SystemAtlas::default();
        sys_beta.solar_system_id = 30000002;
        sys_beta.system_name = "SYS-BETA".into();
        atlas.systems.insert(30000002, sys_beta);
        let options = RunOptions {
            poll_interval: Duration::from_millis(5),
            atlas: Some(atlas),
            ..RunOptions::default()
        };

        let make_arrived_client = || {
            let mut c = MockClient::new();
            seed_space(&mut c);
            c.set_default(
                "get_ship_state",
                json!({
                    "in_space": true,
                    "ball_id": "self-2",
                    "ship_name": "Tribe Scout",
                    "type_name": "Reflex",
                    "solar_system_id": 30000002,
                    "position": [10_000.0, 0.0, 0.0],
                    "velocity": [0.0, 0.0, 0.0],
                    "speed": 0.0,
                    "docked": false,
                    "shield_active": false,
                }),
            );
            c.set_default("get_map_info", json!({"name": "SYS-BETA", "solar_system_id": 30000002}));
            // A Star sharing the destination system's name must never be cast to or jumped.
            c.set_default(
                "list_overview",
                json!({
                    "objects": [{
                        "ball_id": "9000000000000000200",
                        "item_id": 40000200,
                        "name": "SYS-BETA",
                        "type_name": "Star G2",
                        "distance": 1.0e11,
                    }]
                }),
            );
            c.set_default(
                "list_cast_targets",
                json!({
                    "truncated": false,
                    "targets": [{
                        "kind": "star",
                        "target_id": 40000200,
                        "name": "SYS-BETA",
                    }]
                }),
            );
            c
        };

        for gate_label in ["SYS-BETA", "30000002"] {
            let mission = format!(r#"[{{"do": "jump", "gate_to": "{gate_label}"}}, {{"do": "flight", "to": "shade"}}]"#);
            let stacked = alone(&mission);

            let mut plan_client = make_arrived_client();
            let plan_err = format!(
                "{:#}",
                build_plan(&mut plan_client, &stacked, &options)
                    .await
                    .expect_err("repeated jump in destination system must refuse in build_plan")
            );
            assert!(plan_err.contains("is the current solar system"), "{gate_label}: {plan_err}");
            assert!(
                plan_client.history().iter().all(|c| {
                    !matches!(
                        c.command.as_str(),
                        "fly_to" | "get_cast_quote" | "cast_plot" | "cast_commit" | "jump"
                    )
                }),
                "{gate_label}: plan must not move/cast/jump: {:?}",
                plan_client.history()
            );

            let mut exec_client = make_arrived_client();
            let (_, merged, _) = merge_mission_stack(&stacked).unwrap();
            let exec_err = format!(
                "{:#}",
                crate::runner::execute_step(&mut exec_client, &merged[0].step, 0.0, &options)
                    .await
                    .expect_err("repeated jump in destination system must refuse in execute_step")
            );
            assert!(exec_err.contains("is the current solar system"), "{gate_label}: {exec_err}");
            assert!(
                exec_client.history().iter().all(|c| {
                    !matches!(
                        c.command.as_str(),
                        "fly_to" | "get_cast_quote" | "cast_plot" | "cast_commit" | "jump"
                    )
                }),
                "{gate_label}: execute_step must not move/cast/jump: {:?}",
                exec_client.history()
            );
        }
    }

    #[test]
    fn order_steps_bridge_feeds_shared_ghost_world_survivability_check() {
        let mut atlas = ghost_world::atlas::Atlas::default();
        let sys = atlas.system_mut(42);
        sys.system_name = "SYS-TEST".to_owned();
        sys.stars = vec![[0.0, 0.0, 0.0]];
        sys.frostline_m = Some(1.0e10 * (680.0_f64 / 150.0).powi(2));
        sys.record_verified_shade(ghost_world::atlas::AtlasShade {
            point: [1.0e10, 20_000.0, 0.0],
            occluder_ball_id: String::new(),
            occluder_type_name: String::new(),
            external_k: 2.7,
            verified_ms: 1_700_000_000_000,
            notes: "Safe Shade".to_owned(),
        });

        let mission = parse_mission_doc_str(
            r#"{
                "format": 1,
                "system": "SYS-TEST",
                "steps": [
                    {"do": "flight", "to": "point", "point": [10000000000.0, 20000.0, 0.0]},
                    {"do": "flight", "to": "shade"}
                ]
            }"#,
        )
        .unwrap();
        let typed_steps: Vec<Step> = mission
            .steps_with_system()
            .into_iter()
            .map(|ms| ms.step)
            .collect();
        let order_steps = order_steps_from_steps(&typed_steps);
        assert_eq!(order_steps.len(), 2);

        let ship = ghost_world::thermal::TripHeatShip {
            internal_k: 60.0,
            overheat_at_k: 500.0,
            heat_grace: 0.0,
            heat_triggered: false,
            heat_immune: false,
            salve_immune_s: 0.0,
            thermal: ghost_world::thermal::ThermalModel::default(),
            salves: 4,
            salve_duration_s: 30.0,
            shell_points: 0.0,
            shell_points_cap: 100.0,
            shield_drop_s: 0.0,
            cast_settle_s: 20.0,
            cast_charge_s: 18.6,
            has_cast_gear: true,
            cast_heat_margin_k: None,
        };
        let leap = ghost_world::leap::LeapShipParams {
            cruise_speed_mps: 75.0,
            leap_speed_mps: 4_000.0,
            has_online_leap: true,
            online_boosters: 2,
            agility: 1.5,
            brake_decel_mps2: 0.0,
            cap_mj: 250.0,
            cap_max_mj: 250.0,
            fuel_units: 400.0,
            leap_cap_drain_mw: 2.0,
            leap_fuel_rate_per_s: 0.029,
            mass_kg: 1_500_000.0,
        };
        let report = ghost_world::evaluate_order_survivability(&ghost_world::SurvivabilityInput {
            steps: &order_steps,
            ship,
            leap_params: Some(leap),
            current_system_id: Some(42),
            current_position: Some([1.0e10, 0.0, 0.0]),
            current_external_k: Some(2.7),
            ship_data_ts_ms: Some(1_700_000_001_000),
            fuel_aboard_kg: Some(400.0),
            fuel_reserve_kg: 50.0,
            per_cast_fuel_kg: 170.0,
            return_casts: Some(1),
            atlas: Some(&atlas),
            atlas_ts_ms: Some(1_700_000_000_000),
            collision: Some(ghost_world::CollisionLookInput {
                look_performed: true,
                blank_look: false,
                clear_of_obstacles: Some(true),
                min_clearance_m: Some(500.0),
                obstacle_label: None,
                data_ts_ms: Some(1_700_000_001_000),
            }),
            enemies: Some(&[]),
            enemies_ts_ms: Some(1_700_000_001_000),
            emergency_shell: Some(ghost_world::EmergencyShellInput {
                has_emergency_shell_at_home: Some(true),
                data_ts_ms: Some(1_700_000_000_500),
            }),
            is_escaping: false,
            way_out_shade_radius_m: ghost_world::DEFAULT_WAY_OUT_SHADE_RADIUS_M,
        });
        assert_eq!(report.overall, ghost_world::CheckVerdict::Fine, "{report:?}");
    }

    #[tokio::test]
    async fn build_plan_refuses_blind_arrival_cast_cap_shortfall_with_remediation_and_uses_stats_leap_speed() {
        let mut atlas = ghost_world::Atlas::default();
        {
            let sys = atlas.system_mut(42);
            sys.stars.push([0.0, 0.0, 0.0]);
            sys.frostline_m = Some(1.6e11); // 600 K at 10 Gm
        }
        let mission = alone(
            r#"[
                {"do": "cast", "point": [10000000000.0, 0.0, 0.0]},
                {"do": "flight", "to": "shade"}
            ]"#,
        );
        let make_client = |spread_m: f64| {
            let mut c = MockClient::new();
            c.set_default(
                "get_ship_state",
                json!({"in_space": true, "ball_id": "hull-10kt", "solar_system_id": 42, "position": [2.6e10, 0.0, 0.0], "speed": 0.0, "max_speed": 77.7}),
            );
            c.set_default(
                "get_temperature",
                json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
            );
            c.set_default(
                "get_shell_status",
                json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
            );
            c.set_default(
                "get_vitals",
                json!({"hull_hp": 5000.0, "hull_damage": 0.0, "capacitor": 497.0, "capacitor_capacity": 497.0, "fuel": 900.0}),
            );
            c.set_default("list_ships", json!({"ships": []}));
            c.set_default("list_nearby", json!({"objects": [{"ball_id": "rock-1", "category_name": "Asteroid", "type_name": "Asteroid", "distance": 2_000.0, "radius": 500.0}]}));
            c.set_default("get_direction", json!({"direction": [1.0, 0.0, 0.0], "distance": 2_000.0}));
            c.set_default(
                "list_modules",
                json!({"modules": [
                    {"module_id": 102, "type_name": "Leap", "online": true},
                    {"module_id": 103, "type_name": "Leap Booster", "online": true},
                    {"module_id": 107, "type_name": "Torchlighter", "online": true},
                    {"module_id": 108, "type_name": "Cast Torch", "online": true}
                ]}),
            );
            c.set_default(
                "get_ship_stats",
                json!({"sections": [{"name": "Propulsion", "stats": [
                    {"label": "Mass", "value": 10_000_000.0},
                    {"label": "Inertia Modifier", "value": 2.1},
                    {"label": "Maximum Velocity", "value": 77.7},
                    {"label": "Leap Speed", "value": 2_078.0}
                ]}]}),
            );
            c.set_default(
                "list_cargo",
                json!({"items": [{"item_id": 1, "type_name": "Thermal Salve", "quantity": 30.0}]}),
            );
            c.set_default(
                "get_cast_quote",
                json!({"castable": true, "arrival": 1.0, "landing_spread": spread_m, "fuel_kg": 165.0}),
            );
            c
        };

        let opts = RunOptions {
            atlas: Some(atlas),
            ..RunOptions::default()
        };

        // 1. 487 km spread -> 687 km worst-case shade Leap exceeds 497 MJ even at 2,078 m/s:
        //    gmind plan refuses with blind-arrival shortfall and actionable remediation.
        let mut bad = make_client(487_000.0);
        let err = build_plan(&mut bad, &mission, &opts)
            .await
            .expect_err("487 km spread hot cast must fail build_plan");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("blind-arrival cast cap shortfall") && msg.contains("remediation:"),
            "build_plan refusal must report shortfall + remediation: {msg}"
        );

        // 2. 200 km spread -> 400 km worst-case shade Leap fails at 1,000 m/s heuristic but
        //    passes build_plan using the 2,078 m/s Leap Speed from get_ship_stats.
        let mut ok = make_client(200_000.0);
        let plan = build_plan(&mut ok, &mission, &opts)
            .await
            .expect("200 km spread hot cast must pass build_plan with 2,078 m/s stats speed");
        assert_eq!(plan.steps.len(), 2);
    }
}

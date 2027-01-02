//! Offline mission dry-run planner (`gmind plan --from-log <ship>.ndjson MISSION.json`).
//!
//! Hydrates a read-only [`LogSnapshotClient`] from the latest live poll snapshots of the active
//! hull in a ship's `.ndjson` telemetry/comms log plus local [`ghost_world::Atlas`] data, and
//! evaluates every step of a mission stack without needing a live game connection or failing
//! silently on missing live RPCs or unevaluated steps.

use crate::fuel::{DEFAULT_PER_CAST_FUEL_KG, tank_fuel_kg};
use crate::plan::{
    cast_equipment_error, collect_cast_needs_from_steps, what_is_lacking,
};
use crate::resolve::{norm, sub};
use crate::runner::RunOptions;
use crate::safety::{
    SafetySnapshot, read_leap_ship_params, read_safety_snapshot, read_ship_thermal_model,
};
use crate::stack::{StackedMission, merge_mission_stack, vet};
use crate::step::{FlightTo, Step, Target};
use anyhow::{Context, Result, anyhow, bail};
use ghost_world::Atlas;
use ghost_world::leap::{DEFAULT_CAP_RECHARGE_MW, LeapShipParams, Stretch, choose_way, simulate_leap_leg};
use ghost_world::thermal::{
    HeatOffsetMode, LEAP_STOP_SHORT_TAIL_M, SHADOW_TEMP_K, TripHeat, TripHeatLeg, TripHeatShip,
    point_flight_heat_legs, trip_heat,
};
use gmind_client::{GameError, GhostClient};
use gmind_spec::safety::count_salves_from_value;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::time::Duration;

#[derive(Debug, Clone)]
struct RecordedEntry {
    value: Value,
    seq: Option<u64>,
    ts_ms: Option<u64>,
}

#[derive(Debug, Default)]
struct HullSnapshot {
    polls: HashMap<String, RecordedEntry>,
    latest_trip_heat_ship: Option<RecordedEntry>,
    observed_leap_mps: Option<f64>,
    snapshot_seq: Option<u64>,
    snapshot_ts_ms: Option<u64>,
}

fn value_id_str(v: &Value) -> Option<String> {
    v.as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| v.as_u64().filter(|&n| n != 0).map(|n| n.to_string()))
}

fn record_hull_key(rec: &Value) -> Option<String> {
    if let Some(id) = value_id_str(&rec["asset_id"]) {
        return Some(id);
    }
    let kind = rec["kind"].as_str().unwrap_or("");
    let name = rec["name"].as_str().unwrap_or("");
    if kind == "poll" && name == "get_ship_state" {
        return value_id_str(&rec["result"]["ship_item_id"])
            .or_else(|| value_id_str(&rec["result"]["ball_id"]));
    }
    if kind == "decision" && name == "trip_heat_ship" {
        return value_id_str(&rec["payload"]["ship_item_id"])
            .or_else(|| value_id_str(&rec["payload"]["ship_ball_id"]));
    }
    None
}

fn is_not_older_than(candidate: &RecordedEntry, reference: &RecordedEntry) -> bool {
    match (candidate.ts_ms, reference.ts_ms) {
        (Some(c), Some(r)) => c >= r,
        _ => match (candidate.seq, reference.seq) {
            (Some(c), Some(r)) => c >= r,
            _ => false,
        },
    }
}

/// Read-only offline [`GhostClient`] hydrated from the latest `"kind": "poll"` snapshots of the
/// active hull (matching the newest `get_ship_state`) in a ship's `.ndjson` log plus optional
/// local [`Atlas`] landmarks.
#[derive(Debug, Clone)]
pub struct LogSnapshotClient {
    polls: HashMap<String, RecordedEntry>,
    latest_trip_heat_ship: Option<RecordedEntry>,
    observed_leap_mps: Option<f64>,
    missing_rpcs: BTreeSet<String>,
    pub active_hull_id: Option<String>,
    pub snapshot_seq: Option<u64>,
    pub snapshot_ts_ms: Option<u64>,
    pub lines_scanned: usize,
}

impl LogSnapshotClient {
    /// Streams `path` line by line and retains the newest poll snapshot for each RPC name of the
    /// active hull (from the newest `get_ship_state`) plus its newest `trip_heat_ship` decision.
    pub fn from_log_file(path: &Path, atlas: Option<&Atlas>) -> Result<Self> {
        let file = File::open(path)
            .with_context(|| format!("opening ship log {}", path.display()))?;
        Self::from_reader(BufReader::new(file), atlas)
            .with_context(|| format!("reading ship log {}", path.display()))
    }

    /// Hydrates a [`LogSnapshotClient`] from any buffered NDJSON reader.
    pub fn from_reader<R: BufRead>(reader: R, atlas: Option<&Atlas>) -> Result<Self> {
        let mut hulls: HashMap<Option<String>, HullSnapshot> = HashMap::new();
        let mut active_hull_key: Option<Option<String>> = None;
        let mut lines_scanned = 0usize;

        for line in reader.lines() {
            let line = line?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            lines_scanned += 1;
            let Ok(rec) = serde_json::from_str::<Value>(trimmed) else {
                continue;
            };
            let kind = rec["kind"].as_str().unwrap_or("");
            let name = rec["name"].as_str().unwrap_or("");
            let seq = rec["seq"].as_u64();
            let ts_ms = rec["ts_ms"].as_u64().or_else(|| rec["at_ms"].as_u64());
            let hull_key = record_hull_key(&rec);

            if kind == "poll" && !name.is_empty() && rec["result"].is_object() {
                if name == "get_ship_state" {
                    active_hull_key = Some(hull_key.clone());
                }
                let bucket = hulls.entry(hull_key).or_default();
                if name == "get_ship_state"
                    && let Some(ms) = rec["result"]["max_speed"]
                        .as_f64()
                        .filter(|v| v.is_finite() && *v > 500.0)
                {
                    bucket.observed_leap_mps = Some(ms);
                }
                bucket.polls.insert(
                    name.to_owned(),
                    RecordedEntry { value: rec["result"].clone(), seq, ts_ms },
                );
                if seq.is_some() {
                    bucket.snapshot_seq = seq;
                }
                if ts_ms.is_some() {
                    bucket.snapshot_ts_ms = ts_ms;
                }
            } else if kind == "decision"
                && name == "trip_heat_ship"
                && rec["payload"].is_object()
            {
                let bucket = hulls.entry(hull_key).or_default();
                bucket.latest_trip_heat_ship =
                    Some(RecordedEntry { value: rec["payload"].clone(), seq, ts_ms });
            }
        }

        let Some(chosen_hull) = active_hull_key else {
            bail!(
                "ship log contains no get_ship_state poll snapshot (scanned {lines_scanned} line(s))"
            );
        };
        let mut active = hulls.remove(&chosen_hull).unwrap_or_default();
        if !active.polls.contains_key("get_ship_state") {
            bail!(
                "ship log contains no get_ship_state poll snapshot (scanned {lines_scanned} line(s))"
            );
        }

        // Synthesize `list_abilities` from `list_modules` when absent so module/Leap helpers match live.
        if !active.polls.contains_key("list_abilities")
            && let Some(mods_entry) = active.polls.get("list_modules").cloned()
        {
            let mods = &mods_entry.value;
            let ship_powered = mods["ship_powered"].as_bool().unwrap_or(true);
            let abilities_mods: Vec<Value> = mods["modules"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|m| {
                    let name = m["name"]
                        .as_str()
                        .or_else(|| m["type_name"].as_str())
                        .unwrap_or("");
                    json!({
                        "module_id": m["module_id"],
                        "name": name,
                        "type_name": m["type_name"],
                        "online": m["online"].as_bool().unwrap_or(true),
                        "abilities": [],
                    })
                })
                .collect();
            active.polls.insert(
                "list_abilities".to_owned(),
                RecordedEntry {
                    value: json!({"ship_powered": ship_powered, "modules": abilities_mods}),
                    seq: mods_entry.seq,
                    ts_ms: mods_entry.ts_ms,
                },
            );
        }

        // Synthesize `list_landmarks` from local Atlas stars/gates when the log omitted it.
        if !active.polls.contains_key("list_landmarks")
            && let Some(at) = atlas
            && let Some(sys_id) = active.polls["get_ship_state"].value["solar_system_id"].as_u64()
            && let Some(sys) = at.system(sys_id)
        {
            let mut landmarks: Vec<Value> = Vec::new();
            for (idx, star) in sys.stars.iter().enumerate() {
                landmarks.push(json!({
                    "kind": "Sun",
                    "name": format!("Sun {}", idx + 1),
                    "position": star,
                }));
            }
            for lm in &sys.landmarks {
                landmarks.push(json!({
                    "kind": lm.kind,
                    "name": lm.name,
                    "position": lm.position,
                }));
            }
            if !landmarks.is_empty() {
                active.polls.insert(
                    "list_landmarks".to_owned(),
                    RecordedEntry {
                        value: json!({"landmarks": landmarks}),
                        seq: active.snapshot_seq,
                        ts_ms: active.snapshot_ts_ms,
                    },
                );
            }
        }

        Ok(Self {
            polls: active.polls,
            latest_trip_heat_ship: active.latest_trip_heat_ship,
            observed_leap_mps: active.observed_leap_mps,
            missing_rpcs: BTreeSet::new(),
            active_hull_id: chosen_hull,
            snapshot_seq: active.snapshot_seq,
            snapshot_ts_ms: active.snapshot_ts_ms,
            lines_scanned,
        })
    }

    pub fn poll(&self, name: &str) -> Option<&Value> {
        self.polls.get(name).map(|entry| &entry.value)
    }

    fn poll_entry(&self, name: &str) -> Option<&RecordedEntry> {
        self.polls.get(name)
    }

    pub fn recorded_polls(&self) -> Vec<String> {
        let mut names: Vec<String> = self.polls.keys().cloned().collect();
        names.sort();
        names
    }

    pub fn missing_rpcs(&self) -> Vec<String> {
        self.missing_rpcs.iter().cloned().collect()
    }
}

impl GhostClient for LogSnapshotClient {
    type Beside = Self;

    async fn call(&mut self, command: &str, _arguments: Value) -> Result<Value> {
        if let Some(entry) = self.polls.get(command) {
            return Ok(entry.value.clone());
        }
        // Provide empty fallbacks for optional telemetry polls inside `read_safety_snapshot` while
        // recording every missing RPC in `self.missing_rpcs` so callers report missing data openly.
        match command {
            "list_ships" => {
                self.missing_rpcs.insert(command.to_owned());
                Ok(json!({"ships": []}))
            }
            "get_shell_status" => {
                self.missing_rpcs.insert(command.to_owned());
                Ok(json!({"condition": "Nominal", "effects": []}))
            }
            "get_flight_input" => {
                self.missing_rpcs.insert(command.to_owned());
                Ok(json!({"guided": {"flight": null, "last_end": null}}))
            }
            "get_vitals" | "get_temperature" => {
                self.missing_rpcs.insert(command.to_owned());
                Ok(json!({}))
            }
            "list_modules" | "list_abilities" | "list_cargo" | "list_sections"
            | "list_module_links" | "list_landmarks" => {
                self.missing_rpcs.insert(command.to_owned());
                Err(anyhow!(GameError::new(
                    -32000,
                    "offline_unavailable",
                    format!("poll `{command}` not present in ship log snapshot"),
                )))
            }
            _ => {
                self.missing_rpcs.insert(command.to_owned());
                Err(anyhow!(GameError::new(
                    -32000,
                    "offline_unavailable",
                    format!("command `{command}` requires a live game connection"),
                )))
            }
        }
    }

    async fn beside(&self) -> Result<Self::Beside> {
        Ok(self.clone())
    }

    fn holds_lease(&self) -> bool {
        false
    }

    async fn try_claim(&mut self, _controller_id: &str, _ttl_seconds: u32) -> Result<Value> {
        bail!("offline log planner is read-only and cannot claim a writer lease")
    }

    async fn release(&mut self) -> Result<()> {
        Ok(())
    }

    async fn wait_event(&mut self, _names: &[&str], _timeout: Duration) -> Result<Option<Value>> {
        Ok(None)
    }

    fn kept(&mut self) -> Option<gmind_client::KeptGuard<'_>> {
        None
    }

    fn since_landing(&self) -> Option<Duration> {
        None
    }

    fn recent_events(&self, _name: &str, _within: Duration) -> Option<Vec<Value>> {
        None
    }

    fn set_harmless(&self, _harmless: std::collections::HashSet<String>) {}

    fn is_in_front(&self) -> Option<bool> {
        None
    }
}

/// Ship state summary hydrated from the log snapshot.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OfflineShipSummary {
    pub ship_name: Option<String>,
    pub solar_system_id: u64,
    pub position: Option<[f64; 3]>,
    pub temp_known: bool,
    pub modules_known: bool,
    pub internal_k: f64,
    pub external_k: f64,
    pub overheat_at_k: f64,
    pub shaded: bool,
    pub capacitor_mj: f64,
    pub capacitor_capacity_mj: f64,
    pub fuel_kg: Option<f64>,
    pub salves_aboard: u64,
    pub cruise_speed_mps: f64,
    pub leap_speed_mps: f64,
    pub has_online_leap: bool,
    pub online_boosters: usize,
    pub snapshot_seq: Option<u64>,
    pub snapshot_ts_ms: Option<u64>,
    pub recorded_polls: Vec<String>,
}

/// Per-step evaluation returned by [`plan_from_log`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OfflineLegSummary {
    pub index: usize,
    pub mission_id: String,
    pub step_kind: String,
    pub label: String,
    pub mode: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub distance_m: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub estimated_s: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dest_external_k: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_k: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_grace: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub heat_margin_k: Option<f64>,
    pub projected_injuries: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trip_heat_refusal: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fuel_burn_kg: Option<f64>,
    pub salves_needed: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
}

/// Complete offline dry-run report returned by [`plan_from_log`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OfflinePlanReport {
    pub feasible: bool,
    pub log_path: String,
    pub missions: Vec<String>,
    pub ship: OfflineShipSummary,
    pub legs: Vec<OfflineLegSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub whole_trip_heat: Option<TripHeat>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub survivability: Option<ghost_world::SurvivabilityReport>,
    pub total_distance_m: f64,
    pub total_estimated_s: f64,
    pub total_fuel_burn_kg: f64,
    pub salves_aboard: u64,
    pub salves_required: u64,
    pub salves_shortfall: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub missing_hardware: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub missing_telemetry: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unresolved_steps: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub issues: Vec<String>,
}

fn format_target_label(target: &Target) -> String {
    match target {
        Target::ByType(t) => t.type_name.clone(),
        Target::ByCategory(c) => format!("category:{}", c.category),
        Target::ByBallId(id) => format!("ball:{id}"),
        Target::ByAssembly(a) => a.assembly.clone(),
        Target::ByShipItemId(s) => format!("ship_item:{}", s.ship_item_id),
    }
}

fn is_known_atlas_shade(atlas: Option<&Atlas>, sys_id: u64, pt: [f64; 3]) -> bool {
    atlas
        .and_then(|a| a.system(sys_id))
        .is_some_and(|sys| sys.shades.iter().any(|s| norm(sub(s.point, pt)) <= 250.0))
}

fn cargo_has_item(cargo: &Value, name: &str) -> bool {
    cargo["items"]
        .as_array()
        .into_iter()
        .flatten()
        .any(|it| {
            it["type_name"]
                .as_str()
                .is_some_and(|n| n.eq_ignore_ascii_case(name))
                && it["quantity"].as_f64().unwrap_or(1.0) > 0.0
        })
}

fn step_may_supply_cargo(step: &Step) -> bool {
    matches!(
        step,
        Step::Flight(FlightTo::Dock { take: true, .. })
            | Step::LootNearby { .. }
            | Step::TakeNearby { .. }
            | Step::CanTake { .. }
            | Step::Craft { .. }
            | Step::FinishOrders { .. }
            | Step::WreckRound { .. }
            | Step::CrecheExit { .. }
    )
}

fn hydrate_ship_params_and_thermal(
    client: &LogSnapshotClient,
    live_params: LeapShipParams,
    live_thermal: ghost_world::thermal::ThermalModel,
) -> (LeapShipParams, ghost_world::thermal::ThermalModel) {
    let Some(th_entry) = client.latest_trip_heat_ship.as_ref() else {
        return (live_params, live_thermal);
    };
    // Only accept a cached `trip_heat_ship` decision when it belongs to the same hull (already
    // guaranteed by hull-scoped bucketing) AND is no older than the newest `list_modules` poll.
    let Some(mods_entry) = client.poll_entry("list_modules") else {
        return (live_params, live_thermal);
    };
    if !is_not_older_than(th_entry, mods_entry) {
        return (live_params, live_thermal);
    }
    let payload = &th_entry.value;
    let params = payload
        .get("leap_ship_params")
        .and_then(|v| serde_json::from_value::<LeapShipParams>(v.clone()).ok())
        .unwrap_or(live_params);
    let thermal = payload
        .pointer("/ship/thermal")
        .or_else(|| payload.get("thermal"))
        .and_then(|v| serde_json::from_value::<ghost_world::thermal::ThermalModel>(v.clone()).ok())
        .unwrap_or(live_thermal);
    (params, thermal)
}

fn unresolved_leg(
    ps: &crate::stack::MergedStep,
    label: String,
    fuel_burn_kg: Option<f64>,
    estimated_s: Option<f64>,
    salves_needed: u64,
    notes: Vec<String>,
) -> OfflineLegSummary {
    OfflineLegSummary {
        index: ps.index,
        mission_id: ps.mission_id.clone(),
        step_kind: ps.step.kind().to_owned(),
        label,
        mode: "unresolved_live_target".to_owned(),
        distance_m: None,
        estimated_s,
        dest_external_k: None,
        peak_k: None,
        peak_grace: None,
        heat_margin_k: None,
        projected_injuries: 0,
        trip_heat_refusal: None,
        fuel_burn_kg,
        salves_needed,
        notes,
    }
}

fn non_flight_leg(
    ps: &crate::stack::MergedStep,
    label: String,
    dest_external_k: Option<f64>,
    salves_needed: u64,
    notes: Vec<String>,
) -> OfflineLegSummary {
    OfflineLegSummary {
        index: ps.index,
        mission_id: ps.mission_id.clone(),
        step_kind: ps.step.kind().to_owned(),
        label,
        mode: "non_flight".to_owned(),
        distance_m: None,
        estimated_s: None,
        dest_external_k,
        peak_k: None,
        peak_grace: None,
        heat_margin_k: None,
        projected_injuries: 0,
        trip_heat_refusal: None,
        fuel_burn_kg: None,
        salves_needed,
        notes,
    }
}

/// Evaluates `missions` offline against the latest active-hull ship snapshots in `log_path` plus
/// local `options.atlas` and `options.overlay`.
pub async fn plan_from_log(
    log_path: &Path,
    missions: &[StackedMission],
    options: &RunOptions,
) -> Result<OfflinePlanReport> {
    vet(missions, true, options)?;
    let (mission_summaries, steps, _conflicts) = merge_mission_stack(missions)?;
    let mut client = LogSnapshotClient::from_log_file(log_path, options.atlas.as_ref())?;
    let snap: SafetySnapshot = read_safety_snapshot(&mut client, &options.limits).await?;

    let ship_state = client.poll("get_ship_state").cloned().unwrap_or_default();
    let ship_name = ship_state["ship_name"]
        .as_str()
        .or_else(|| ship_state["name"].as_str())
        .map(str::to_owned);
    let vitals_val = client.poll("get_vitals").cloned();
    let temp_val = client.poll("get_temperature").cloned();
    let modules_val = client.poll("list_modules").cloned();
    let cargo_val = client.poll("list_cargo").cloned();

    let temp_known = temp_val.is_some();
    let modules_known = modules_val.is_some();
    let cargo_known = cargo_val.is_some();
    let fuel_aboard_kg = vitals_val.as_ref().and_then(tank_fuel_kg);
    let salves_aboard = cargo_val
        .as_ref()
        .map(count_salves_from_value)
        .unwrap_or(0);

    let mut missing_hardware: Vec<String> = Vec::new();
    let mut missing_telemetry: Vec<String> = Vec::new();
    let mut unresolved_steps: Vec<String> = Vec::new();
    let mut issues: Vec<String> = Vec::new();

    if !temp_known {
        let msg = "get_temperature missing for active hull in log snapshot; cannot evaluate thermal state or trip_heat".to_owned();
        missing_telemetry.push(msg.clone());
        issues.push(msg);
    }
    if !modules_known {
        let msg = "list_modules missing for active hull in log snapshot; cannot verify Leap/boosters or cast hardware".to_owned();
        missing_telemetry.push(msg.clone());
        issues.push(msg);
    }
    if !cargo_known {
        missing_telemetry.push(
            "list_cargo missing for active hull in log snapshot; cannot verify Thermal Salves or cargo items"
                .to_owned(),
        );
    }
    if fuel_aboard_kg.is_none() {
        missing_telemetry.push(
            "fuel level unknown (get_vitals missing or has no fuel/fuel_tanks reading for active hull)"
                .to_owned(),
        );
    }

    let mut live_params = read_leap_ship_params(&mut client, &snap).await;
    if let Some(obs_leap) = client.observed_leap_mps.filter(|&v| v > 500.0) {
        live_params.leap_speed_mps = obs_leap;
    }
    if !modules_known {
        // Never fabricate online Leap/boosters when list_modules is missing for the active hull.
        live_params.has_online_leap = false;
        live_params.online_boosters = 0;
    }
    let star_thermal = crate::exec::gate::resolve_system_star_thermal(
        &mut client,
        snap.solar_system_id,
        options.atlas.as_ref(),
        snap.position,
        snap.external_k,
        false,
    )
    .await;
    let sunlit_k_env_known: Option<f64> = if temp_known && !snap.is_shaded(options.limits.sunlit_k) {
        Some(snap.external_k)
    } else if let Some(pos) = snap.position {
        star_thermal.worst_case_sunlit_k(pos, 0.0)
    } else {
        None
    };
    let sunlit_k_env = sunlit_k_env_known
        .unwrap_or_else(|| ghost_world::thermal::ThermalModel::default().sunlit_external_k);
    let live_thermal = read_ship_thermal_model(&mut client, &snap, sunlit_k_env).await;
    let (ship_params, thermal) =
        hydrate_ship_params_and_thermal(&client, live_params, live_thermal);
    let shade_eq_k = SHADOW_TEMP_K + thermal.idle_offset_k;

    // 1. Check cast hardware (Torchlighter / Cast Vector Controller + Cast Torch emitter + cargo
    //    Cast Torches) reusing plan.rs's exact checks, and refuse openly when list_modules/list_cargo
    //    are missing instead of skipping the check silently.
    let cast_needs = collect_cast_needs_from_steps(
        &steps,
        &snap,
        &options.overlay.fuel,
        options.atlas.as_ref(),
    );
    if !cast_needs.is_empty() {
        if cast_needs.needs_caster_for.is_some() && !modules_known {
            let msg = format!(
                "cannot verify cast hardware (Torchlighter / Cast Torch) for {}: list_modules missing for active hull",
                cast_needs.needs_caster_for.unwrap_or("cast")
            );
            missing_hardware.push(msg.clone());
            issues.push(msg);
        }
        if cast_needs.torches_needed > 0 && !cargo_known {
            let msg = format!(
                "cannot verify {} spare Cast Torch(es) in cargo: list_cargo missing for active hull",
                cast_needs.torches_needed
            );
            missing_hardware.push(msg.clone());
            issues.push(msg);
        }
        if let Some(why) =
            cast_equipment_error(&cast_needs, modules_val.as_ref(), cargo_val.as_ref())
        {
            missing_hardware.push(why.clone());
            issues.push(why);
        }
    }
    let has_cast_gear = modules_known && {
        let probe_needs = crate::plan::CastEquipmentNeeds {
            needs_caster_for: Some("cast"),
            torches_needed: 0,
        };
        cast_equipment_error(&probe_needs, modules_val.as_ref(), cargo_val.as_ref()).is_none()
    };

    // 2. Check explicit mission `requires` against recorded modules, cargo, and fuel.
    let mut declared_min_salves = 0u64;
    for summary in &mission_summaries {
        if let Some(min_s) = summary.requires.min_salves {
            declared_min_salves = declared_min_salves.max(min_s);
        }
        let mods_ref = modules_val.as_ref().unwrap_or(&Value::Null);
        let cargo_ref = cargo_val.as_ref().unwrap_or(&Value::Null);
        if let Some(lacking) = what_is_lacking(
            &summary.requires,
            mods_ref,
            cargo_ref,
            fuel_aboard_kg.unwrap_or(0.0),
        ) {
            let msg = format!("mission \"{}\": {lacking}", summary.id);
            missing_hardware.push(msg.clone());
            issues.push(msg);
        }
    }

    // 3. Overlay snapshot checks.
    for refusal in options.overlay.check_snapshot(&snap) {
        issues.push(format!("local overlay: {refusal}"));
    }

    // 4. Evaluate every step in sequence without aborting early on missing live RPCs.
    let mut legs: Vec<OfflineLegSummary> = Vec::with_capacity(steps.len());
    let mut trip_legs: Vec<TripHeatLeg> = Vec::new();
    let mut cursor_pos = snap.position;
    let mut cursor_sys = snap.solar_system_id;
    let mut covered = temp_known && snap.is_shaded(options.limits.sunlit_k);
    let mut sim_internal_k = snap.internal_k;
    let mut sim_grace = snap.heat_grace;
    let mut sim_triggered = snap.heat_triggered;
    let mut cargo_may_change = false;
    let mut total_distance_m = 0.0f64;
    let mut total_estimated_s = 0.0f64;
    let mut total_fuel_burn_kg = 0.0f64;
    let mut sum_salves_needed = 0u64;

    let make_trip_ship = |int_k: f64, grace: f64, trig: bool| TripHeatShip {
        internal_k: int_k,
        overheat_at_k: snap.overheat_at_k.max(100.0),
        heat_grace: grace,
        heat_triggered: trig,
        heat_immune: snap.heat_immune,
        salve_immune_s: 0.0,
        thermal,
        salves: u32::try_from(salves_aboard).unwrap_or(u32::MAX),
        salve_duration_s: 30.0,
        shell_points: snap.shell_points,
        shell_points_cap: snap.shell_points_cap.max(1.0),
        shield_drop_s: 0.0,
        cast_settle_s: 20.0,
        cast_charge_s: 18.6,
        has_cast_gear,
        cast_heat_margin_k: None,
    };

    for ps in &steps {
        if step_may_supply_cargo(&ps.step) {
            cargo_may_change = true;
        }
        let step_kind = ps.step.kind().to_owned();
        let mut notes: Vec<String> = Vec::new();

        match &ps.step {
            Step::Flight(FlightTo::Point { point: pt, gap, leap, economy, cast, .. }) => {
                let req_leap = *leap == Some(true);
                let label = format!(
                    "{step_kind} [{:.0}, {:.0}, {:.0}]",
                    pt[0], pt[1], pt[2]
                );
                let dist_m = cursor_pos.map(|from| norm(sub(*pt, from)));
                let dest_shaded = is_known_atlas_shade(options.atlas.as_ref(), cursor_sys, *pt);
                let dest_ext_k = if dest_shaded {
                    notes.push("destination is shaded".to_owned());
                    Some(SHADOW_TEMP_K)
                } else if let Some(at) = options.atlas.as_ref()
                    && let Ok(k) = at.landing_external_k(cursor_sys, *pt, 0.0)
                {
                    Some(k)
                } else if cursor_sys == snap.solar_system_id {
                    star_thermal
                        .worst_case_sunlit_k(*pt, 0.0)
                        .or_else(|| {
                            (temp_known && !snap.is_shaded(options.limits.sunlit_k))
                                .then_some(snap.external_k)
                        })
                } else {
                    None
                };

                if cursor_sys == snap.solar_system_id
                    && let Err(star_err) = crate::exec::gate::check_destination_star_and_heat(
                        &star_thermal,
                        cursor_pos,
                        *pt,
                        0.0,
                        options.is_fleeing,
                        &label,
                    )
                {
                    let msg = format!("step {}: {star_err:#}", ps.index);
                    notes.push(msg.clone());
                    issues.push(msg);
                }
                if let Some(reason) = options.overlay.check_destination(cursor_sys, *pt) {
                    let msg = format!("step {}: blocked by local overlay ({reason})", ps.index);
                    notes.push(msg.clone());
                    issues.push(msg);
                }

                let auto_cast_far = *cast != Some(false)
                    && dist_m.is_some_and(|d| d > crate::exec::nav::TRAVEL_MAX_M);
                if let Some(d) = dist_m
                    && let Err(range_err) = crate::exec::nav::ensure_within_travel(d)
                {
                    if *cast == Some(false) {
                        let msg = format!("step {}: {range_err:#}", ps.index);
                        notes.push(msg.clone());
                        issues.push(msg);
                    } else {
                        notes.push(format!(
                            "step {}: {:.0} km exceeds engine travel limit; live flight will cast if gear and fuel allow",
                            ps.index,
                            d / 1_000.0
                        ));
                    }
                }

                let leg_sunlit_k = [
                    sunlit_k_env_known,
                    cursor_pos.and_then(|from| {
                        options
                            .atlas
                            .as_ref()?
                            .landing_external_k(cursor_sys, from, 0.0)
                            .ok()
                    }),
                    options
                        .atlas
                        .as_ref()
                        .and_then(|at| at.landing_external_k(cursor_sys, *pt, 0.0).ok()),
                    dest_ext_k.filter(|&k| k > SHADOW_TEMP_K + 0.5),
                ]
                .into_iter()
                .flatten()
                .reduce(f64::max);
                let has_leap = ship_params.has_online_leap && ship_params.online_boosters > 0;
                let hot_sun = snap.overheat_at_k > 0.0
                    && leg_sunlit_k.is_some_and(|k| k >= snap.overheat_at_k);
                let use_leap = has_leap
                    && dist_m.is_some_and(|d| {
                        let way = Stretch::to_point(d, gap.unwrap_or(0.0));
                        let economy = economy.unwrap_or(options.flight_economy);
                        let choice = choose_way(&ship_params, &way, None, DEFAULT_CAP_RECHARGE_MW, economy);
                        choice.leaps || (choice.can_leap() && (req_leap || hot_sun))
                    });
                if req_leap {
                    if !has_leap {
                        let msg = format!(
                            "step {}: leap=true requires an online Leap and online Leap Booster",
                            ps.index
                        );
                        notes.push(msg.clone());
                        missing_hardware.push(msg.clone());
                        issues.push(msg);
                    } else if let Some(d) = dist_m
                        && d < ship_params.shortest_leap_m()
                    {
                        let msg = format!(
                            "step {}: leap=true target is {:.0} m away (minimum Leap distance is {:.0} m)",
                            ps.index, d, ship_params.shortest_leap_m()
                        );
                        notes.push(msg.clone());
                        issues.push(msg);
                    }
                }

                let (mode, est_s, fuel_kg, offset_mode) = if let Some(d) = dist_m {
                    total_distance_m += d;
                    if auto_cast_far {
                        (
                            "cast".to_owned(),
                            Some(38.6),
                            Some(DEFAULT_PER_CAST_FUEL_KG),
                            HeatOffsetMode::Idle,
                        )
                    } else if use_leap {
                        let sim = simulate_leap_leg(&ship_params, d, 1_500.0, 0.8, false);
                        (
                            "leap".to_owned(),
                            Some(sim.total_flight_s),
                            Some(sim.fuel_used_units),
                            HeatOffsetMode::Leap,
                        )
                    } else {
                        let cruise = ship_params.cruise_speed_mps.max(25.0);
                        (
                            "sublight".to_owned(),
                            Some(d / cruise),
                            Some(0.0),
                            HeatOffsetMode::Sublight,
                        )
                    }
                } else {
                    notes.push("starting position unknown after cross-system jump".to_owned());
                    unresolved_steps.push(format!("step {}: {label} (origin unknown)", ps.index));
                    ("unresolved_live_target".to_owned(), None, None, HeatOffsetMode::Sublight)
                };

                if let Some(s) = est_s {
                    total_estimated_s += s;
                }
                if let Some(f) = fuel_kg {
                    total_fuel_burn_kg += f;
                }

                let (mut peak_k, mut peak_grace, mut injuries, mut margin_k, mut refusal, mut leg_salves) =
                    (None, None, 0u32, None, None, 0u64);
                if !temp_known {
                    notes.push("thermal check skipped: get_temperature missing in log".to_owned());
                } else if let Some(s) = est_s
                    && s > 0.0
                {
                    let leg_ext_k = leg_sunlit_k.or(dest_ext_k);
                    if dest_ext_k.is_none() && !dest_shaded && leg_ext_k.is_none() {
                        let msg = format!(
                            "step {}: {label} sunlit external temperature unknown (pass --atlas FILE with calibrated frostline)",
                            ps.index
                        );
                        notes.push(msg.clone());
                        unresolved_steps.push(msg);
                    }
                    let step_gap_m = gap.unwrap_or(50.0).max(0.0);
                    let th_legs = if auto_cast_far {
                        vec![TripHeatLeg {
                            external_k: dest_ext_k.or(leg_ext_k),
                            seconds: 20.0,
                            offset: HeatOffsetMode::Idle,
                            starts_cast: false,
                            is_landing: true,
                            label: Some(format!("{label} (cast landing)")),
                        }]
                    } else if let Some(d) = dist_m {
                        point_flight_heat_legs(
                            &ship_params,
                            d,
                            step_gap_m,
                            leg_ext_k,
                            use_leap,
                            if use_leap { LEAP_STOP_SHORT_TAIL_M } else { 0.0 },
                            Some(label.clone()),
                        )
                    } else {
                        vec![TripHeatLeg {
                            external_k: leg_ext_k,
                            seconds: s,
                            offset: offset_mode,
                            starts_cast: false,
                            is_landing: false,
                            label: Some(label.clone()),
                        }]
                    };
                    if cursor_sys == snap.solar_system_id && leg_ext_k.is_some() {
                        trip_legs.extend(th_legs.iter().cloned());
                    }
                    let cur_ship = make_trip_ship(sim_internal_k, sim_grace, sim_triggered);
                    match trip_heat(&cur_ship, &th_legs) {
                        Ok(th) => {
                            peak_k = Some(th.peak_k);
                            peak_grace = Some(th.peak_grace);
                            injuries = th.predicted_shell_injuries;
                            margin_k = Some(snap.overheat_at_k - th.peak_k);
                            leg_salves = u64::from(th.salves_needed_zero_injury);
                            if let Some(why) = th.refused {
                                let msg = format!("step {} ({label}): {why}", ps.index);
                                refusal = Some(why);
                                issues.push(msg);
                            }
                            if dest_shaded {
                                sim_internal_k = shade_eq_k;
                                sim_grace = 0.0;
                                sim_triggered = false;
                            } else {
                                sim_internal_k = th.end_internal_k;
                                sim_grace = th.end_grace;
                                sim_triggered |= th.triggers_injury;
                            }
                        }
                        Err(err) => {
                            notes.push(format!("trip_heat: {err}"));
                        }
                    }
                }
                sum_salves_needed = sum_salves_needed.saturating_add(leg_salves);
                cursor_pos = Some(*pt);
                covered = dest_shaded;

                legs.push(OfflineLegSummary {
                    index: ps.index,
                    mission_id: ps.mission_id.clone(),
                    step_kind,
                    label,
                    mode,
                    distance_m: dist_m,
                    estimated_s: est_s,
                    dest_external_k: dest_ext_k,
                    peak_k,
                    peak_grace,
                    heat_margin_k: margin_k,
                    projected_injuries: injuries,
                    trip_heat_refusal: refusal,
                    fuel_burn_kg: fuel_kg,
                    salves_needed: leg_salves,
                    notes,
                });
            }
            Step::Flight(FlightTo::Object { target, shade, .. }) => {
                let target_label = format_target_label(target);
                let label = format!("{step_kind} {target_label}");
                notes.push(format!(
                    "target \"{target_label}\" requires live RPC (list_nearby/list_overview); leg distance and heat skipped"
                ));
                unresolved_steps.push(format!("step {}: {label} (live target)", ps.index));
                covered = *shade == Some(true);
                legs.push(unresolved_leg(ps, label, None, None, 0, notes));
            }
            Step::Flight(FlightTo::Outside { .. }) => {
                let label = "flight outside".to_owned();
                notes.push("structure exit path requires live collision/detour geometry".to_owned());
                unresolved_steps.push(format!("step {}: {label} (live structure exit)", ps.index));
                covered = false;
                legs.push(unresolved_leg(ps, label, None, None, 0, notes));
            }
            Step::Cast { point, gate_to, target_id, .. } => {
                let label = if let Some(g) = gate_to {
                    format!("cast gate_to {g}")
                } else if let Some(pt) = point {
                    format!("cast [{:.0}, {:.0}, {:.0}]", pt[0], pt[1], pt[2])
                } else if let Some(tid) = target_id {
                    format!("cast target_id {tid}")
                } else {
                    "cast".to_owned()
                };

                let resolved_pt = (*point).or_else(|| {
                    gate_to.as_deref().and_then(|g| {
                        options
                            .atlas
                            .as_ref()?
                            .find_landmark(cursor_sys, g, Some("gate"))
                            .map(|lm| lm.position)
                    })
                });
                let dist_m = cursor_pos.zip(resolved_pt).map(|(a, b)| norm(sub(b, a)));
                if let Some(d) = dist_m {
                    total_distance_m += d;
                }
                let est_s = Some(38.6); // cast charge (18.6 s) + settle (20.0 s)
                total_estimated_s += 38.6;
                let fuel_kg = Some(DEFAULT_PER_CAST_FUEL_KG);
                total_fuel_burn_kg += DEFAULT_PER_CAST_FUEL_KG;

                let dest_shaded = resolved_pt
                    .is_some_and(|p| is_known_atlas_shade(options.atlas.as_ref(), cursor_sys, p));
                let dest_ext_k = if dest_shaded {
                    notes.push("cast destination is known atlas shade".to_owned());
                    Some(SHADOW_TEMP_K)
                } else if cursor_sys == 0 {
                    let msg = format!(
                        "step {}: {label} (origin system unknown after prior jump; pass --atlas FILE with gate links)",
                        ps.index
                    );
                    notes.push(msg.clone());
                    unresolved_steps.push(msg);
                    None
                } else if let Some(g) = gate_to.as_deref()
                    && let Some(at) = options.atlas.as_ref()
                {
                    match at.gate_landing_external_k(cursor_sys, g, 0.0) {
                        Ok(k) => Some(k),
                        Err(e) => {
                            let msg = format!("step {}: {label} ({e})", ps.index);
                            notes.push(e);
                            unresolved_steps.push(msg.clone());
                            issues.push(format!(
                                "cannot certify cast landing temperature offline: {msg}"
                            ));
                            None
                        }
                    }
                } else if let Some(p) = resolved_pt
                    && let Some(at) = options.atlas.as_ref()
                {
                    match at.landing_external_k(cursor_sys, p, 0.0) {
                        Ok(k) => Some(k),
                        Err(e) => {
                            let msg = format!("step {}: {label} ({e})", ps.index);
                            notes.push(e);
                            unresolved_steps.push(msg.clone());
                            issues.push(format!(
                                "cannot certify cast landing temperature offline: {msg}"
                            ));
                            None
                        }
                    }
                } else {
                    let msg = format!(
                        "step {}: {label} (cast destination coordinates/temperature not in local atlas; get_cast_quote requires live RPC)",
                        ps.index
                    );
                    notes.push(msg.clone());
                    unresolved_steps.push(msg.clone());
                    issues.push(format!(
                        "cannot certify cast landing temperature offline: {msg}"
                    ));
                    None
                };

                let (mut peak_k, mut peak_grace, mut injuries, mut margin_k, mut refusal, mut leg_salves) =
                    (None, None, 0u32, None, None, 0u64);
                if !temp_known {
                    notes.push("thermal check skipped: get_temperature missing in log".to_owned());
                } else if let Some(ext_k) = dest_ext_k {
                    let th_leg = TripHeatLeg {
                        external_k: Some(ext_k),
                        seconds: 20.0,
                        offset: HeatOffsetMode::Idle,
                        starts_cast: false,
                        is_landing: true,
                        label: Some(label.clone()),
                    };
                    if cursor_sys == snap.solar_system_id {
                        trip_legs.push(th_leg.clone());
                    }
                    let cur_ship = make_trip_ship(sim_internal_k, sim_grace, sim_triggered);
                    match trip_heat(&cur_ship, &[th_leg]) {
                        Ok(th) => {
                            peak_k = Some(th.peak_k);
                            peak_grace = Some(th.peak_grace);
                            injuries = th.predicted_shell_injuries;
                            margin_k = Some(snap.overheat_at_k - th.peak_k);
                            leg_salves = u64::from(th.salves_needed_zero_injury);
                            if ext_k >= options.limits.sunlit_k {
                                leg_salves = leg_salves.max(1);
                            }
                            if let Some(why) = th.refused {
                                let msg = format!("step {} ({label}): {why}", ps.index);
                                refusal = Some(why);
                                issues.push(msg);
                            }
                            if dest_shaded {
                                sim_internal_k = shade_eq_k;
                                sim_grace = 0.0;
                                sim_triggered = false;
                            } else {
                                sim_internal_k = th.end_internal_k;
                                sim_grace = th.end_grace;
                                sim_triggered |= th.triggers_injury;
                            }
                        }
                        Err(err) => {
                            notes.push(format!("trip_heat: {err}"));
                        }
                    }
                    let spread_m = client
                        .poll("get_cast_quote")
                        .and_then(|q| {
                            let s = q["landing_spread"]
                                .as_f64()
                                .filter(|v| v.is_finite() && *v >= 0.0)?;
                            let q_dist = q["distance"].as_f64().filter(|v| v.is_finite() && *v > 0.0);
                            let dist_ok = match (q_dist, dist_m) {
                                (Some(qd), Some(dm)) if dm > 0.0 => (qd - dm).abs() / dm <= 0.25,
                                _ => true,
                            };
                            dist_ok.then_some(s)
                        })
                        .unwrap_or(0.0);
                    let mut cert_snap = snap.clone();
                    cert_snap.solar_system_id = cursor_sys;
                    if ps.index > 1 && cert_snap.capacitor_capacity > cert_snap.capacitor {
                        cert_snap.capacitor = cert_snap.capacitor_capacity;
                    }
                    let (cast_dec, _) = cert_snap.certify_cast_with_budget(
                        resolved_pt,
                        spread_m,
                        ext_k,
                        true,
                        u32::try_from(salves_aboard).unwrap_or(u32::MAX),
                        &options.overlay.avoid_zones,
                        options.atlas.as_ref(),
                        ship_params.has_online_leap.then_some(ship_params.leap_speed_mps),
                        Some(DEFAULT_PER_CAST_FUEL_KG),
                        options.effective_max_shell_injuries(),
                    );
                    if let ghost_world::safety_filter::SafetyDecision::RejectInfeasible {
                        ref reason,
                        ..
                    }
                    | ghost_world::safety_filter::SafetyDecision::PreemptForBackup {
                        ref reason,
                        ..
                    } = cast_dec
                        && reason.contains(
                            ghost_world::safety_filter::BLIND_ARRIVAL_CAP_SHORTFALL_PREFIX,
                        )
                    {
                        let (zero_dec, _) = cert_snap.certify_cast_with_budget(
                            resolved_pt,
                            0.0,
                            ext_k,
                            true,
                            u32::try_from(salves_aboard).unwrap_or(u32::MAX),
                            &options.overlay.avoid_zones,
                            options.atlas.as_ref(),
                            ship_params.has_online_leap.then_some(ship_params.leap_speed_mps),
                            Some(DEFAULT_PER_CAST_FUEL_KG),
                            options.effective_max_shell_injuries(),
                        );
                        let can_shrink = spread_m > 10_000.0
                            && !matches!(
                                &zero_dec,
                                ghost_world::safety_filter::SafetyDecision::RejectInfeasible {
                                    reason,
                                    ..
                                }
                                | ghost_world::safety_filter::SafetyDecision::PreemptForBackup {
                                    reason,
                                    ..
                                } if reason.contains(
                                    ghost_world::safety_filter::BLIND_ARRIVAL_CAP_SHORTFALL_PREFIX,
                                )
                            );
                        let full = ghost_world::safety_filter::format_blind_arrival_cap_remediation(
                            reason,
                            can_shrink,
                        );
                        let msg = format!("step {} ({label}): {full}", ps.index);
                        if refusal.is_none() {
                            refusal = Some(full);
                        }
                        issues.push(msg);
                    }
                }
                sum_salves_needed = sum_salves_needed.saturating_add(leg_salves);
                if let Some(p) = resolved_pt {
                    cursor_pos = Some(p);
                }
                covered = dest_shaded
                    || dest_ext_k.is_some_and(|k| k < options.limits.sunlit_k);

                legs.push(OfflineLegSummary {
                    index: ps.index,
                    mission_id: ps.mission_id.clone(),
                    step_kind,
                    label,
                    mode: "cast".to_owned(),
                    distance_m: dist_m,
                    estimated_s: est_s,
                    dest_external_k: dest_ext_k,
                    peak_k,
                    peak_grace,
                    heat_margin_k: margin_k,
                    projected_injuries: injuries,
                    trip_heat_refusal: refusal,
                    fuel_burn_kg: fuel_kg,
                    salves_needed: leg_salves,
                    notes,
                });
            }
            Step::Jump { gate_to, .. } => {
                let label = match gate_to {
                    Some(g) => format!("jump gate_to {g}"),
                    None => "jump".to_owned(),
                };
                if let Some(g) = gate_to.as_deref()
                    && let Some(next_sys) = options
                        .atlas
                        .as_ref()
                        .and_then(|at| at.system_id_by_name(g))
                {
                    if cursor_sys != 0 && next_sys == cursor_sys {
                        let msg = format!(
                            "step {}: gate_to \"{g}\" is the current solar system ({cursor_sys})",
                            ps.index
                        );
                        notes.push(msg.clone());
                        issues.push(msg);
                    } else {
                        cursor_sys = next_sys;
                        cursor_pos = None;
                        notes.push(format!("enters system {g} ({next_sys})"));
                    }
                } else {
                    cursor_sys = 0;
                    cursor_pos = None;
                    let note = match gate_to.as_deref() {
                        Some(g) => format!("enters system {g} (not in local atlas)"),
                        None => "jump target requires live gate lookup".to_owned(),
                    };
                    notes.push(note);
                    unresolved_steps.push(format!("step {}: {label} (gate not in local atlas)", ps.index));
                }
                covered = false;
                legs.push(non_flight_leg(ps, label, None, 0, notes));
            }
            Step::Flight(FlightTo::Shade { radius, .. }) => {
                if temp_known && covered {
                    legs.push(non_flight_leg(
                        ps,
                        "shade".to_owned(),
                        Some(SHADOW_TEMP_K),
                        0,
                        vec!["already shaded".to_owned()],
                    ));
                } else {
                    let max_r = radius.unwrap_or(2_000_000.0);
                    let nearest_shade = cursor_pos
                        .filter(|_| cursor_sys != 0)
                        .and_then(|from| {
                            let sys = options.atlas.as_ref()?.system(cursor_sys)?;
                            sys.safe_shades()
                                .into_iter()
                                .filter(|&pt| {
                                    options
                                        .overlay
                                        .check_destination(cursor_sys, pt)
                                        .is_none()
                                })
                                .map(|pt| (pt, norm(sub(pt, from))))
                                .filter(|&(_, d)| d <= max_r)
                                .min_by(|a, b| a.1.total_cmp(&b.1))
                        });
                    if let Some((shade_pt, dist_m)) = nearest_shade {
                        let label = format!(
                            "shade [{:.0}, {:.0}, {:.0}]",
                            shade_pt[0], shade_pt[1], shade_pt[2]
                        );
                        notes.push("flies to nearest known atlas shade".to_owned());
                        total_distance_m += dist_m;
                        let leg_sunlit_k = if cursor_sys == snap.solar_system_id {
                            sunlit_k_env_known
                                .or_else(|| cursor_pos.and_then(|p| star_thermal.worst_case_sunlit_k(p, 0.0)))
                        } else {
                            options
                                .atlas
                                .as_ref()
                                .and_then(|at| at.landing_external_k(cursor_sys, shade_pt, 0.0).ok())
                        };
                        let hot_sun = snap.overheat_at_k > 0.0
                            && leg_sunlit_k.is_some_and(|k| k >= snap.overheat_at_k);
                        let use_leap =
                            ghost_world::should_use_leap_for_leg(&ship_params, dist_m, true, false, hot_sun);
                        let (mode, est_s, fuel_kg) = if use_leap {
                            let sim = simulate_leap_leg(&ship_params, dist_m, 1_500.0, 0.8, false);
                            ("leap".to_owned(), sim.total_flight_s, sim.fuel_used_units)
                        } else {
                            let cruise = ship_params.cruise_speed_mps.max(25.0);
                            ("sublight".to_owned(), dist_m / cruise, 0.0)
                        };
                        total_estimated_s += est_s;
                        total_fuel_burn_kg += fuel_kg;

                        let (
                            mut peak_k,
                            mut peak_grace,
                            mut injuries,
                            mut margin_k,
                            mut refusal,
                            mut leg_salves,
                        ) = (None, None, 0u32, None, None, 0u64);
                        if !temp_known {
                            notes.push("thermal check skipped: get_temperature missing in log".to_owned());
                        } else if est_s > 0.0 {
                            let th_legs = point_flight_heat_legs(
                                &ship_params,
                                dist_m,
                                50.0,
                                leg_sunlit_k,
                                use_leap,
                                if use_leap { LEAP_STOP_SHORT_TAIL_M } else { 0.0 },
                                Some(label.clone()),
                            );
                            if cursor_sys == snap.solar_system_id && leg_sunlit_k.is_some() {
                                trip_legs.extend(th_legs.iter().cloned());
                            }
                            let cur_ship = make_trip_ship(sim_internal_k, sim_grace, sim_triggered);
                            match trip_heat(&cur_ship, &th_legs) {
                                Ok(th) => {
                                    peak_k = Some(th.peak_k);
                                    peak_grace = Some(th.peak_grace);
                                    injuries = th.predicted_shell_injuries;
                                    margin_k = Some(snap.overheat_at_k - th.peak_k);
                                    leg_salves = u64::from(th.salves_needed_zero_injury);
                                    if let Some(why) = th.refused {
                                        let msg = format!("step {} ({label}): {why}", ps.index);
                                        refusal = Some(why);
                                        issues.push(msg);
                                    }
                                }
                                Err(err) => {
                                    notes.push(format!("trip_heat: {err}"));
                                }
                            }
                        }
                        sum_salves_needed = sum_salves_needed.saturating_add(leg_salves);
                        cursor_pos = Some(shade_pt);
                        covered = true;
                        sim_internal_k = shade_eq_k;
                        sim_grace = 0.0;
                        sim_triggered = false;

                        legs.push(OfflineLegSummary {
                            index: ps.index,
                            mission_id: ps.mission_id.clone(),
                            step_kind,
                            label,
                            mode,
                            distance_m: Some(dist_m),
                            estimated_s: Some(est_s),
                            dest_external_k: Some(SHADOW_TEMP_K),
                            peak_k,
                            peak_grace,
                            heat_margin_k: margin_k,
                            projected_injuries: injuries,
                            trip_heat_refusal: refusal,
                            fuel_burn_kg: Some(fuel_kg),
                            salves_needed: leg_salves,
                            notes,
                        });
                    } else {
                        let reason = if cursor_sys == 0 || cursor_pos.is_none() {
                            format!(
                                "step {}: shade (origin unknown after jump; live shade search required)",
                                ps.index
                            )
                        } else {
                            format!(
                                "step {}: shade (no known shade in atlas for system {cursor_sys} within {:.0} km; live shade search required)",
                                ps.index,
                                max_r / 1_000.0
                            )
                        };
                        notes.push(reason.clone());
                        unresolved_steps.push(reason);
                        legs.push(unresolved_leg(ps, "shade".to_owned(), None, None, 0, notes));
                    }
                }
            }
            Step::Flight(FlightTo::Dock { target, stay, .. }) => {
                let target_label = format_target_label(target);
                let label = format!("dock {target_label}");
                covered = *stay;
                if *stay {
                    sim_internal_k = shade_eq_k;
                    sim_grace = 0.0;
                    sim_triggered = false;
                }
                unresolved_steps.push(format!("step {}: {label} (live dock target)", ps.index));
                notes.push("docking port availability requires live RPC".to_owned());
                legs.push(unresolved_leg(ps, label, None, None, 0, notes));
            }
            Step::Harvest { kind, .. } => {
                let label = format!("harvest {kind}");
                let leg_salves = u64::from(!covered);
                sum_salves_needed = sum_salves_needed.saturating_add(leg_salves);
                covered = false;
                if !cargo_may_change
                    && let Some(cargo) = cargo_val.as_ref()
                    && let Some(why) = crate::exec::harvest::harvest_hold_room_error(cargo, kind)
                {
                    let msg = format!("step {}: {why}", ps.index);
                    notes.push(msg.clone());
                    issues.push(msg);
                }
                let reason = "harvest approaches live asteroids; distances and rock heat require live RPC".to_owned();
                notes.push(reason);
                unresolved_steps.push(format!("step {}: {label} (live mining target)", ps.index));
                legs.push(unresolved_leg(ps, label, None, None, leg_salves, notes));
            }
            Step::Acquire { item, count, .. } => {
                let label = format!("acquire {item} x{}", count.unwrap_or(1));
                let leg_salves = u64::from(!covered);
                sum_salves_needed = sum_salves_needed.saturating_add(leg_salves);
                covered = false;
                notes.push("acquire mines/refines/prints dynamically using live targets".to_owned());
                unresolved_steps.push(format!("step {}: {label} (live dynamic targets)", ps.index));
                legs.push(unresolved_leg(ps, label, None, None, leg_salves, notes));
            }
            Step::Extract { cast_away, .. } => {
                let label = "extract".to_owned();
                let leg_salves = 1u64;
                sum_salves_needed = sum_salves_needed.saturating_add(leg_salves);
                covered = *cast_away != Some(false);
                notes.push("extract flies to live crude-matter site and exposes ship in space".to_owned());
                unresolved_steps.push(format!("step {}: {label} (live extraction site)", ps.index));
                legs.push(unresolved_leg(ps, label, None, None, leg_salves, notes));
            }
            Step::WreckRound { .. } => {
                let label = "wreck_round".to_owned();
                let leg_salves = 1u64;
                sum_salves_needed = sum_salves_needed.saturating_add(leg_salves);
                covered = true;
                sim_internal_k = shade_eq_k;
                sim_grace = 0.0;
                sim_triggered = false;
                notes.push("wreck_round scans and loots live wreck fields".to_owned());
                unresolved_steps.push(format!("step {}: {label} (live wreck fields)", ps.index));
                legs.push(unresolved_leg(ps, label, None, None, leg_salves, notes));
            }
            Step::Flight(FlightTo::Home { system_id, point, shade, .. }) => {
                let target_sys = (*system_id).or(options.overlay.fuel.home_system_id);
                let label = match target_sys {
                    Some(id) => format!("go_home system {id}"),
                    None => "go_home".to_owned(),
                };
                if let Some(why) =
                    crate::exec::home::go_home_missing_destination(&ps.step, &options.overlay.fuel)
                {
                    notes.push(why.to_owned());
                    issues.push(format!("step {}: {why}", ps.index));
                }
                let cross_system = target_sys.is_some_and(|id| cursor_sys != 0 && id != cursor_sys);
                let fuel_kg = if cross_system {
                    total_fuel_burn_kg += DEFAULT_PER_CAST_FUEL_KG;
                    Some(DEFAULT_PER_CAST_FUEL_KG)
                } else {
                    None
                };
                if let Some(id) = target_sys {
                    cursor_sys = id;
                }
                cursor_pos = *point;
                covered = *shade;
                if *shade {
                    sim_internal_k = shade_eq_k;
                    sim_grace = 0.0;
                    sim_triggered = false;
                }
                notes.push("go_home plans multi-hop gate route and landing shade live".to_owned());
                unresolved_steps.push(format!("step {}: {label} (live dynamic route)", ps.index));
                legs.push(unresolved_leg(ps, label, fuel_kg, None, 0, notes));
            }
            Step::LaidCast { system, point, .. } => {
                let label = match (system, point) {
                    (Some(s), _) => format!("laid_cast {s}"),
                    (None, Some(pt)) => {
                        format!("laid_cast [{:.0}, {:.0}, {:.0}]", pt[0], pt[1], pt[2])
                    }
                    (None, None) => "laid_cast".to_owned(),
                };
                total_estimated_s += 38.6;
                total_fuel_burn_kg += DEFAULT_PER_CAST_FUEL_KG;
                covered = false;
                if system.is_some() {
                    cursor_sys = system
                        .as_deref()
                        .and_then(|s| {
                            s.trim()
                                .parse::<u64>()
                                .ok()
                                .or_else(|| options.atlas.as_ref().and_then(|a| a.system_id_by_name(s)))
                        })
                        .unwrap_or(0);
                    cursor_pos = None;
                } else if let Some(pt) = point {
                    cursor_pos = Some(*pt);
                }
                notes.push("laid_cast lays 3 Cast Torches and quotes arrival live".to_owned());
                unresolved_steps.push(format!("step {}: {label} (live torch cast)", ps.index));
                legs.push(unresolved_leg(
                    ps,
                    label,
                    Some(DEFAULT_PER_CAST_FUEL_KG),
                    Some(38.6),
                    0,
                    notes,
                ));
            }
            Step::DuoCast { partner, .. } => {
                let label = format!("duo_cast {partner}");
                covered = false;
                notes.push("duo_cast coordinates carry cast live with partner".to_owned());
                unresolved_steps.push(format!("step {}: {label} (live partner cast)", ps.index));
                legs.push(unresolved_leg(ps, label, None, None, 0, notes));
            }
            Step::StaticCast { target } => {
                let label = format!("static_cast {}", format_target_label(target));
                covered = false;
                notes.push("static_cast approaches and activates live Static Caster".to_owned());
                unresolved_steps.push(format!("step {}: {label} (live static caster)", ps.index));
                legs.push(unresolved_leg(ps, label, None, None, 0, notes));
            }
            Step::ScoutSystem { .. }
            | Step::KiteDrill { .. }
            | Step::CutShip { .. }
            | Step::Weave { .. }
            | Step::LeapBursts { .. }
            | Step::Backtrack { .. }
            | Step::CrecheExit { .. }
            | Step::CrecheBay {}
            | Step::TakeNearby { .. }
            | Step::LootNearby { .. }
            | Step::BoardShip { .. }
            | Step::Call { .. } => {
                let label = step_kind.clone();
                if matches!(
                    ps.step,
                    Step::ScoutSystem { .. }
                        | Step::KiteDrill { .. }
                        | Step::CutShip { .. }
                        | Step::Weave { .. }
                        | Step::LeapBursts { .. }
                        | Step::Backtrack { .. }
                        | Step::CrecheExit { .. }
                        | Step::TakeNearby { .. }
                        | Step::LootNearby { .. }
                        | Step::Call { .. }
                ) {
                    covered = false;
                }
                notes.push(format!("{step_kind} flies or interacts with live targets; requires live RPC"));
                unresolved_steps.push(format!("step {}: {label} (requires live RPC)", ps.index));
                legs.push(unresolved_leg(ps, label, None, None, 0, notes));
            }
            Step::Use { item_type } => {
                let label = format!("use {item_type}");
                let leg_salves = u64::from(item_type.eq_ignore_ascii_case("Thermal Salve"));
                sum_salves_needed = sum_salves_needed.saturating_add(leg_salves);
                legs.push(non_flight_leg(ps, label, None, leg_salves, notes));
            }
            Step::Install { module_type, .. } => {
                let label = match module_type {
                    Some(ty) => format!("{step_kind} {ty}"),
                    None => step_kind.clone(),
                };
                if let Some(ty) = module_type.as_deref()
                    && !cargo_may_change
                    && let Some(cargo) = cargo_val.as_ref()
                    && !cargo_has_item(cargo, ty)
                {
                    let msg = format!(
                        "step {}: {step_kind} \"{ty}\" not found in recorded cargo",
                        ps.index
                    );
                    notes.push(msg.clone());
                    missing_hardware.push(msg.clone());
                    issues.push(msg);
                }
                legs.push(non_flight_leg(ps, label, None, 0, notes));
            }
            Step::InstallExterior { module_type, .. } => {
                let label = format!("{step_kind} {module_type}");
                if !cargo_may_change
                    && let Some(cargo) = cargo_val.as_ref()
                    && !cargo_has_item(cargo, module_type)
                {
                    let msg = format!(
                        "step {}: {step_kind} \"{module_type}\" not found in recorded cargo",
                        ps.index
                    );
                    notes.push(msg.clone());
                    missing_hardware.push(msg.clone());
                    issues.push(msg);
                }
                legs.push(non_flight_leg(ps, label, None, 0, notes));
            }
            _ => {
                legs.push(non_flight_leg(ps, step_kind, None, 0, notes));
            }
        }
    }

    // 5. Enforce live sunlit-end safety rule (matching plan::check_pre_apply_safety).
    if temp_known && !covered {
        issues.push(
            "mission ends sunlit with no certified shade or dock cover; add a shade step or travel with shade=true"
                .to_owned(),
        );
    }

    // 6. Whole-trip cumulative `trip_heat` evaluation across all evaluated origin-system legs.
    let whole_trip_heat = if temp_known && !trip_legs.is_empty() {
        let start_ship = make_trip_ship(snap.internal_k, snap.heat_grace, snap.heat_triggered);
        match trip_heat(&start_ship, &trip_legs) {
            Ok(th) => {
                if let Some(ref why) = th.refused {
                    let msg = format!("whole-trip heat refused: {why}");
                    if !issues.iter().any(|i| i.contains(why)) {
                        issues.push(msg);
                    }
                }
                Some(th)
            }
            Err(_) => None,
        }
    } else {
        None
    };

    let whole_salves = whole_trip_heat
        .as_ref()
        .map_or(0, |th| u64::from(th.salves_needed_zero_injury));
    let salves_required = declared_min_salves.max(sum_salves_needed).max(whole_salves);
    let salves_shortfall = if cargo_known {
        salves_required.saturating_sub(salves_aboard)
    } else {
        salves_required
    };
    if salves_required > 0 && !cargo_known {
        issues.push(format!(
            "cannot verify Thermal Salves (mission requires at least {salves_required}): list_cargo missing for active hull"
        ));
    } else if salves_shortfall > 0 {
        issues.push(format!(
            "Thermal Salve shortfall: mission requires at least {salves_required} Thermal Salve(s), only {salves_aboard} aboard"
        ));
    }
    if let Some(fuel_kg) = fuel_aboard_kg {
        if total_fuel_burn_kg > fuel_kg + 1e-6 {
            issues.push(format!(
                "fuel shortfall: estimated burn {total_fuel_burn_kg:.1} kg exceeds {fuel_kg:.1} kg aboard"
            ));
        }
    } else if total_fuel_burn_kg > 0.0 {
        issues.push(format!(
            "cannot verify fuel budget (estimated burn {total_fuel_burn_kg:.1} kg): fuel level unknown in get_vitals"
        ));
    }

    let ship = OfflineShipSummary {
        ship_name,
        solar_system_id: snap.solar_system_id,
        position: snap.position,
        temp_known,
        modules_known,
        internal_k: snap.internal_k,
        external_k: snap.external_k,
        overheat_at_k: snap.overheat_at_k,
        shaded: temp_known && snap.is_shaded(options.limits.sunlit_k),
        capacitor_mj: snap.capacitor,
        capacitor_capacity_mj: snap.capacitor_capacity,
        fuel_kg: fuel_aboard_kg,
        salves_aboard,
        cruise_speed_mps: ship_params.cruise_speed_mps,
        leap_speed_mps: ship_params.leap_speed_mps,
        has_online_leap: ship_params.has_online_leap,
        online_boosters: ship_params.online_boosters,
        snapshot_seq: client.snapshot_seq,
        snapshot_ts_ms: client.snapshot_ts_ms,
        recorded_polls: client.recorded_polls(),
    };

    let typed_steps: Vec<Step> = steps.iter().map(|ps| ps.step.clone()).collect();
    let mission_reserve_override = missions
        .iter()
        .find_map(|sm| sm.mission.fuel_reserve_kg)
        .or(options.fuel_reserve_kg);
    let mission_return_casts_override = missions
        .iter()
        .find_map(|sm| sm.mission.return_casts)
        .or(options.return_casts);
    let surv = crate::plan::check_mission_survivability(
        &typed_steps,
        &snap,
        make_trip_ship(snap.internal_k, snap.heat_grace, snap.heat_triggered),
        modules_known.then_some(ship_params.clone()),
        temp_known,
        fuel_aboard_kg,
        &options.overlay.fuel,
        mission_reserve_override,
        mission_return_casts_override,
        options.is_way_home,
        options.atlas.as_ref(),
        client.snapshot_ts_ms,
        None,
        None,
        None,
        None,
        options.is_fleeing,
    );
    for finding in &surv.findings {
        if finding.verdict == ghost_world::CheckVerdict::Refuse {
            let msg = format!(
                "survivability {} refused: {}",
                finding.part.as_str(),
                finding.reason
            );
            if !issues.iter().any(|existing| existing == &msg) {
                issues.push(msg);
            }
        }
    }
    let survivability = Some(surv);

    let feasible =
        issues.is_empty() && missing_telemetry.is_empty() && unresolved_steps.is_empty();

    Ok(OfflinePlanReport {
        feasible,
        log_path: log_path.display().to_string(),
        missions: mission_summaries.into_iter().map(|m| m.id).collect(),
        ship,
        legs,
        whole_trip_heat,
        survivability,
        total_distance_m,
        total_estimated_s,
        total_fuel_burn_kg,
        salves_aboard,
        salves_required,
        salves_shortfall,
        missing_hardware,
        missing_telemetry,
        unresolved_steps,
        issues,
    })
}

/// Formats an [`OfflinePlanReport`] as a readable plain-text summary for CLI stdout.
pub fn format_offline_plan_report(report: &OfflinePlanReport) -> String {
    let mut out = String::new();
    let status = if !report.issues.is_empty() {
        "OFFLINE PLAN REFUSED"
    } else if !report.missing_telemetry.is_empty() || !report.unresolved_steps.is_empty() {
        "OFFLINE PLAN INCOMPLETE"
    } else {
        "OFFLINE PLAN OK"
    };
    out.push_str(&format!(
        "{status}: {} (from {})\n",
        report.missions.join(", "),
        report.log_path
    ));
    let s = &report.ship;
    let temp_str = if s.temp_known {
        format!(
            "internal {:.1} K / external {:.1} K / overheat {:.0} K, {}",
            s.internal_k,
            s.external_k,
            s.overheat_at_k,
            if s.shaded { "shaded" } else { "sunlit" },
        )
    } else {
        "temperature unknown (get_temperature missing)".to_owned()
    };
    let leap_str = if s.modules_known {
        format!(
            "leap {:.0} m/s [online={}, boosters={}]",
            s.leap_speed_mps, s.has_online_leap, s.online_boosters
        )
    } else {
        "leap unknown (list_modules missing)".to_owned()
    };
    out.push_str(&format!(
        "  Ship: {} (sys {}, {}, fuel {} kg, cap {:.0}/{:.0} MJ, cruise {:.1} m/s, {})\n",
        s.ship_name.as_deref().unwrap_or("<unknown>"),
        s.solar_system_id,
        temp_str,
        s.fuel_kg.map_or_else(|| "?".to_owned(), |f| format!("{f:.1}")),
        s.capacitor_mj,
        s.capacitor_capacity_mj,
        s.cruise_speed_mps,
        leap_str,
    ));
    out.push_str(&format!(
        "  Totals: distance {:.1} km, time {:.0} s, fuel burn {:.1} kg, Thermal Salves {}/{} aboard\n",
        report.total_distance_m / 1_000.0,
        report.total_estimated_s,
        report.total_fuel_burn_kg,
        report.salves_aboard,
        report.salves_required,
    ));
    if let Some(ref th) = report.whole_trip_heat {
        out.push_str(&format!(
            "  Whole-trip heat: peak {:.1} K (grace {:.2}, injuries {}, salves needed {}, {})\n",
            th.peak_k,
            th.peak_grace,
            th.predicted_shell_injuries,
            th.salves_needed_zero_injury,
            th.refused.as_deref().unwrap_or("within budget"),
        ));
    }
    if let Some(ref surv) = report.survivability {
        let parts: Vec<String> = surv
            .findings
            .iter()
            .map(|f| format!("{}={:?}", f.part.as_str(), f.verdict))
            .collect();
        out.push_str(&format!(
            "  Survivability ({:?}, {} us): {}\n",
            surv.overall,
            surv.elapsed_us,
            parts.join(", "),
        ));
        for f in &surv.findings {
            if matches!(
                f.verdict,
                ghost_world::CheckVerdict::Refuse | ghost_world::CheckVerdict::Warn
            ) {
                out.push_str(&format!(
                    "    - {} ({:?}): {}\n",
                    f.part.as_str(),
                    f.verdict,
                    f.reason
                ));
            }
        }
    }
    out.push_str("  Steps:\n");
    for leg in &report.legs {
        let dist = leg
            .distance_m
            .map_or_else(|| "-".to_owned(), |d| format!("{:.1} km", d / 1_000.0));
        let time = leg
            .estimated_s
            .map_or_else(|| "-".to_owned(), |t| format!("{t:.0} s"));
        let peak = leg
            .peak_k
            .map_or_else(|| "-".to_owned(), |k| format!("{k:.0} K"));
        let heat = match (&leg.trip_heat_refusal, leg.heat_margin_k) {
            (Some(why), _) => format!("REFUSED: {why}"),
            (None, Some(m)) => format!("margin {:+.0} K", m),
            (None, None) => "-".to_owned(),
        };
        let fuel = leg
            .fuel_burn_kg
            .map_or_else(|| "-".to_owned(), |f| format!("{f:.1} kg"));
        out.push_str(&format!(
            "    [{}] {} [{}] dist={} time={} peak={} heat=({}) fuel={} salves={}\n",
            leg.index, leg.label, leg.mode, dist, time, peak, heat, fuel, leg.salves_needed
        ));
        for note in &leg.notes {
            out.push_str(&format!("        note: {note}\n"));
        }
    }
    if !report.missing_hardware.is_empty() {
        out.push_str("  Missing hardware:\n");
        for hw in &report.missing_hardware {
            out.push_str(&format!("    - {hw}\n"));
        }
    }
    if !report.missing_telemetry.is_empty() {
        out.push_str("  Missing telemetry:\n");
        for t in &report.missing_telemetry {
            out.push_str(&format!("    - {t}\n"));
        }
    }
    if !report.unresolved_steps.is_empty() {
        out.push_str("  Unresolved live-only steps:\n");
        for u in &report.unresolved_steps {
            out.push_str(&format!("    - {u}\n"));
        }
    }
    if !report.issues.is_empty() {
        out.push_str("  Issues:\n");
        for issue in &report.issues {
            out.push_str(&format!("    - {issue}\n"));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stack::StackedMission;
    use ghost_world::atlas::{AtlasLandmark, AtlasShade};

    fn sample_log_lines(
        pos: [f64; 3],
        internal_k: f64,
        external_k: f64,
        has_caster: bool,
        salves: u32,
        fuel_kg: f64,
    ) -> String {
        let mut modules = vec![
            json!({"module_id": 10, "type_name": "Leap", "online": true}),
            json!({"module_id": 11, "type_name": "Leap Twin Booster", "online": true}),
            json!({"module_id": 12, "type_name": "Thruster", "online": true}),
        ];
        if has_caster {
            modules.push(json!({"module_id": 13, "type_name": "Torchlighter", "online": true}));
            modules.push(json!({"module_id": 14, "type_name": "Cast Torch", "online": true}));
        }
        let mut cargo_items = Vec::new();
        if salves > 0 {
            cargo_items.push(json!({"type_name": "Thermal Salve", "quantity": salves}));
        }
        let rows = [
            json!({
                "seq": 100,
                "ts_ms": 1_700_000_000_000u64,
                "asset_id": "9001",
                "kind": "poll",
                "name": "get_ship_state",
                "result": {
                    "ball_id": "9001",
                    "ship_item_id": 9001,
                    "ship_name": "Test Hull",
                    "solar_system_id": 42,
                    "in_space": true,
                    "position": pos,
                    "speed": 0.0,
                    "max_speed": 75.0,
                    "radius": 28.0
                }
            }),
            json!({
                "seq": 101,
                "ts_ms": 1_700_000_000_100u64,
                "asset_id": "9001",
                "kind": "poll",
                "name": "get_vitals",
                "result": {
                    "hull_damage": 0.0,
                    "capacitor": 250.0,
                    "capacitor_capacity": 250.0,
                    "fuel": fuel_kg,
                    "fuel_tanks": [{"fuel": fuel_kg, "capacity": 600.0, "online": true}]
                }
            }),
            json!({
                "seq": 102,
                "ts_ms": 1_700_000_000_200u64,
                "asset_id": "9001",
                "kind": "poll",
                "name": "get_temperature",
                "result": {
                    "internal": internal_k,
                    "external": external_k,
                    "overheat_at": 500.0
                }
            }),
            json!({
                "seq": 103,
                "ts_ms": 1_700_000_000_300u64,
                "asset_id": "9001",
                "kind": "poll",
                "name": "get_shell_status",
                "result": {"condition": "Nominal", "shell_points": 0.0, "shell_points_cap": 100.0, "effects": []}
            }),
            json!({
                "seq": 104,
                "ts_ms": 1_700_000_000_400u64,
                "asset_id": "9001",
                "kind": "poll",
                "name": "list_modules",
                "result": {"exterior_ceiling": 12, "modules": modules}
            }),
            json!({
                "seq": 105,
                "ts_ms": 1_700_000_000_500u64,
                "asset_id": "9001",
                "kind": "poll",
                "name": "list_cargo",
                "result": {"items": cargo_items, "containers": [{"free": 200.0, "capacity": 200.0}]}
            }),
        ];
        rows.iter().map(|v| v.to_string()).collect::<Vec<_>>().join("\n")
    }

    fn mission_from_steps(id: &str, steps: Value) -> Vec<StackedMission> {
        let doc = json!({
            "name": id,
            "steps": steps,
        });
        let m = crate::mission::parse_mission_doc_str(&doc.to_string()).unwrap();
        vec![StackedMission {
            assignment_id: None,
            id: id.to_owned(),
            priority: 1,
            source: None,
            mission: m,
        }]
    }

    fn sample_atlas(shade_pt: [f64; 3], gate_pt: [f64; 3]) -> Atlas {
        let mut atlas = Atlas::default();
        let sys = atlas.system_mut(42);
        sys.system_name = "SYS-TEST".to_owned();
        sys.stars = vec![[0.0, 0.0, 0.0]];
        // At 1.0e10 m from star -> ~680 K sunlit external temperature.
        sys.frostline_m = Some(1.0e10 * (680.0_f64 / 150.0).powi(2));
        sys.record_verified_shade(AtlasShade {
            point: shade_pt,
            occluder_ball_id: String::new(),
            occluder_type_name: String::new(),
            external_k: 2.7,
            verified_ms: 1_700_000_000_000,
            notes: "Safe Shade".to_owned(),
        });
        sys.record_landmark(AtlasLandmark {
            name: "SYS-NEXT".to_owned(),
            kind: "gate".to_owned(),
            position: gate_pt,
            to_system_id: Some(43),
            to_system_name: Some("SYS-NEXT".to_owned()),
            radius_m: None,
            frostline_m: None,
            sun_frostline_m: None,
        });
        atlas
    }

    #[tokio::test]
    async fn offline_plan_evaluates_shaded_hot_sunlit_and_missing_cast_gear_missions() {
        let dir = tempfile::tempdir().unwrap();
        let start = [1.0e10, 0.0, 0.0];
        let shade_dest = [1.0e10, 20_000.0, 0.0];
        let hot_dest = [1.0e10, 15_000.0, 0.0];
        let gate_pt = [1.0e10, 500_000.0, 0.0];
        let atlas = sample_atlas(shade_dest, gate_pt);

        // 1. Feasible shaded 20 km Leap mission with caster + salves + fuel aboard.
        let ok_log = dir.path().join("ship_ok.ndjson");
        std::fs::write(&ok_log, sample_log_lines(start, 60.0, 2.7, true, 5, 600.0)).unwrap();
        let ok_mission = mission_from_steps(
            "shaded_leap",
            json!([{"do": "flight", "to": "point", "point": shade_dest}]),
        );
        let opts = RunOptions { atlas: Some(atlas.clone()), ..RunOptions::default() };
        let ok_report = plan_from_log(&ok_log, &ok_mission, &opts).await.unwrap();
        assert!(ok_report.feasible, "expected feasible shaded Leap: {ok_report:?}");
        assert_eq!(ok_report.ship.fuel_kg, Some(600.0));
        assert_eq!(ok_report.legs.len(), 1);
        assert_eq!(ok_report.legs[0].mode, "leap");
        assert!((ok_report.legs[0].distance_m.unwrap() - 20_000.0).abs() < 1.0);
        assert!(ok_report.missing_hardware.is_empty());
        assert!(ok_report.missing_telemetry.is_empty());

        // 2. Hot sunlit 15 km flight of a ship without a Leap and with 0 salves -> refused by trip_heat with
        //    consistent Salve count (no double-counting the same leg).
        let hot_log = dir.path().join("ship_hot.ndjson");
        let no_leap = sample_log_lines(start, 350.0, 680.0, true, 0, 400.0)
            .replace("Leap Twin Booster", "Thruster")
            .replace("\"Leap\"", "\"Thruster\"");
        std::fs::write(&hot_log, no_leap).unwrap();
        let hot_mission = mission_from_steps(
            "hot_crawl",
            json!([{"do": "flight", "to": "point", "point": hot_dest}]),
        );
        let hot_report = plan_from_log(&hot_log, &hot_mission, &opts).await.unwrap();
        assert!(!hot_report.feasible, "hot 15 km sublight crawl with 0 salves must be refused");
        assert_eq!(hot_report.legs[0].mode, "sublight");
        assert!(hot_report.legs[0].peak_k.unwrap_or(0.0) > 500.0);
        assert!(hot_report.legs[0].trip_heat_refusal.is_some());
        assert_eq!(
            hot_report.salves_required,
            hot_report.legs[0].salves_needed,
            "single-leg salve count must match leg trip_heat without double-counting: {hot_report:?}"
        );
        assert!(hot_report.salves_required > 0 && hot_report.salves_shortfall > 0);

        // 3. Cast mission on a ship missing Torchlighter/Cast Torch (even with a non-cast install
        //    step and live-only dock step ahead of the cast): reports missing Cast Controller and
        //    live-only dock without stopping early.
        let no_cast_log = dir.path().join("ship_nocast.ndjson");
        std::fs::write(&no_cast_log, sample_log_lines(start, 60.0, 2.7, false, 2, 400.0)).unwrap();
        let cast_mission = mission_from_steps(
            "home_cast",
            json!([
                {"do": "flight", "to": "point", "point": [1.0e10, 800.0, 0.0]},
                {"do": "flight", "to": "dock", "target": {"type": "Access Dock"}, "take": true},
                {"do": "install", "type": "Gravity Sensor"},
                {"do": "cast", "gate_to": "SYS-NEXT"},
                {"do": "jump", "gate_to": "SYS-NEXT"}
            ]),
        );
        let cast_report = plan_from_log(&no_cast_log, &cast_mission, &opts).await.unwrap();
        assert!(!cast_report.feasible, "missing Torchlighter must refuse offline plan");
        assert_eq!(cast_report.legs.len(), 5, "must evaluate every step without stopping at dock");
        assert!(
            cast_report
                .missing_hardware
                .iter()
                .any(|m| m.contains("Torchlighter")),
            "expected Torchlighter missing hardware report: {:?}",
            cast_report.missing_hardware
        );
        assert!(
            cast_report.unresolved_steps.iter().any(|u| u.contains("dock")),
            "expected live-only dock step flagged in unresolved_steps: {:?}",
            cast_report.unresolved_steps
        );
        let text = format_offline_plan_report(&cast_report);
        assert!(text.contains("OFFLINE PLAN REFUSED") && text.contains("Torchlighter"), "{text}");
    }

    #[tokio::test]
    async fn offline_plan_handles_missing_polls_hull_switch_stale_heat_live_steps_and_fuel() {
        let dir = tempfile::tempdir().unwrap();
        let start = [1.0e10, 0.0, 0.0];
        let shade_dest = [1.0e10, 300_000.0, 0.0];
        let gate_pt = [1.0e10, 500_000.0, 0.0];
        let atlas = sample_atlas(shade_dest, gate_pt);
        let opts = RunOptions { atlas: Some(atlas), ..RunOptions::default() };

        // 1. Live-only steps (harvest, go_home) on sunlit ship with 0 salves must never say OK.
        let hot_log = dir.path().join("hot.ndjson");
        std::fs::write(&hot_log, sample_log_lines(start, 350.0, 680.0, true, 0, 400.0)).unwrap();
        let harvest_only = mission_from_steps(
            "harvest_only",
            json!([{"do": "harvest", "kind": "Nickel-iron", "max_cuts": 3}]),
        );
        let h_rep = plan_from_log(&hot_log, &harvest_only, &opts).await.unwrap();
        assert!(!h_rep.feasible, "sunlit harvest with 0 salves must be refused: {h_rep:?}");
        assert!(h_rep.salves_required >= 1, "{h_rep:?}");
        assert!(h_rep.unresolved_steps.iter().any(|u| u.contains("harvest")), "{h_rep:?}");
        assert!(h_rep.issues.iter().any(|i| i.contains("ends sunlit")), "{h_rep:?}");

        let harvest_home = mission_from_steps(
            "harvest_home",
            json!([
                {"do": "harvest", "kind": "Nickel-iron", "max_cuts": 3},
                {"do": "flight", "to": "home", "system_id": 43}
            ]),
        );
        let hh_rep = plan_from_log(&hot_log, &harvest_home, &opts).await.unwrap();
        assert!(!hh_rep.feasible, "harvest + go_home must not report OK: {hh_rep:?}");
        assert!(hh_rep.unresolved_steps.iter().any(|u| u.contains("go_home")), "{hh_rep:?}");
        assert!(hh_rep.total_fuel_burn_kg >= DEFAULT_PER_CAST_FUEL_KG, "{hh_rep:?}");

        // 2. Missing get_temperature -> refused, never reports 0 K shaded or OK.
        let no_temp = dir.path().join("no_temp.ndjson");
        let no_temp_lines: Vec<String> = sample_log_lines(start, 60.0, 2.7, true, 5, 400.0)
            .lines()
            .filter(|l| !l.contains("\"get_temperature\""))
            .map(str::to_owned)
            .collect();
        std::fs::write(&no_temp, no_temp_lines.join("\n")).unwrap();
        let to_shade = mission_from_steps("to_shade", json!([{"do": "flight", "to": "point", "point": shade_dest}]));
        let nt_rep = plan_from_log(&no_temp, &to_shade, &opts).await.unwrap();
        assert!(!nt_rep.feasible && !nt_rep.ship.temp_known && !nt_rep.ship.shaded, "{nt_rep:?}");
        assert!(nt_rep.missing_telemetry.iter().any(|m| m.contains("get_temperature")), "{nt_rep:?}");
        assert!(nt_rep.legs[0].heat_margin_k.is_none(), "{nt_rep:?}");

        // 3. Missing list_modules -> refused, never fabricates Leap online or skips cast hardware.
        let no_mods = dir.path().join("no_mods.ndjson");
        let no_mods_lines: Vec<String> = sample_log_lines(start, 60.0, 2.7, true, 5, 400.0)
            .lines()
            .filter(|l| !l.contains("\"list_modules\""))
            .map(str::to_owned)
            .collect();
        std::fs::write(&no_mods, no_mods_lines.join("\n")).unwrap();
        let cast_gate = mission_from_steps(
            "cast_gate",
            json!([{"do": "cast", "gate_to": "SYS-NEXT"}, {"do": "flight", "to": "shade"}]),
        );
        let nm_rep = plan_from_log(&no_mods, &cast_gate, &opts).await.unwrap();
        assert!(!nm_rep.feasible && !nm_rep.ship.modules_known && !nm_rep.ship.has_online_leap, "{nm_rep:?}");
        assert!(nm_rep.missing_hardware.iter().any(|m| m.contains("Torchlighter")), "{nm_rep:?}");

        // 4. Hull switch: active hull 9002 has no list_modules -> must NOT inherit 9001's Torchlighter.
        let switched = dir.path().join("switched.ndjson");
        let mut sw_lines = sample_log_lines(start, 60.0, 2.7, true, 5, 400.0);
        sw_lines.push('\n');
        sw_lines.push_str(&json!({
            "seq": 200, "ts_ms": 1_700_000_009_000u64, "asset_id": "9002",
            "kind": "poll", "name": "get_ship_state",
            "result": {"ball_id": "9002", "ship_item_id": 9002, "ship_name": "Other Hull",
                       "solar_system_id": 42, "in_space": true, "position": start, "speed": 0.0, "max_speed": 75.0, "radius": 28.0}
        }).to_string());
        sw_lines.push('\n');
        sw_lines.push_str(&json!({
            "seq": 201, "ts_ms": 1_700_000_010_000u64, "asset_id": "9002",
            "kind": "poll", "name": "get_temperature",
            "result": {"internal": 60.0, "external": 2.7, "overheat_at": 500.0}
        }).to_string());
        std::fs::write(&switched, sw_lines).unwrap();
        let sw_rep = plan_from_log(&switched, &cast_gate, &opts).await.unwrap();
        assert!(!sw_rep.feasible && !sw_rep.ship.modules_known, "{sw_rep:?}");
        assert_eq!(sw_rep.ship.ship_name.as_deref(), Some("Other Hull"));
        assert!(sw_rep.missing_hardware.iter().any(|m| m.contains("list_modules missing")), "{sw_rep:?}");

        // 5. Stale / other-hull trip_heat_ship must NOT override a newer no-Leap list_modules.
        let stale_th = dir.path().join("noleap_oldheat.ndjson");
        let stale_rows = [
            json!({
                "seq": 1, "ts_ms": 1_699_992_800_000u64, "asset_id": "9002",
                "kind": "decision", "name": "trip_heat_ship",
                "payload": {
                    "ship_ball_id": "9002",
                    "leap_ship_params": {
                        "has_online_leap": true, "online_boosters": 2,
                        "cruise_speed_mps": 77.7, "leap_speed_mps": 6500.0,
                        "agility": 1.0, "brake_decel_mps2": 0.0,
                        "cap_max_mj": 250.0, "cap_mj": 250.0, "fuel_units": 400.0,
                        "leap_cap_drain_mw": 2.0, "leap_fuel_rate_per_s": 0.029, "mass_kg": 1_500_000.0
                    }
                }
            }),
            json!({
                "seq": 20, "ts_ms": 1_700_000_020_000u64, "asset_id": "9002",
                "kind": "poll", "name": "get_ship_state",
                "result": {"ball_id": "9002", "ship_item_id": 9002, "ship_name": "No Leap",
                           "solar_system_id": 42, "in_space": true, "position": start, "speed": 0.0, "max_speed": 75.0, "radius": 28.0}
            }),
            json!({
                "seq": 21, "ts_ms": 1_700_000_021_000u64, "asset_id": "9002",
                "kind": "poll", "name": "get_vitals",
                "result": {"hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0,
                           "fuel": 400.0, "fuel_tanks": [{"fuel": 400.0, "capacity": 600.0, "online": true}]}
            }),
            json!({
                "seq": 22, "ts_ms": 1_700_000_022_000u64, "asset_id": "9002",
                "kind": "poll", "name": "get_temperature",
                "result": {"internal": 60.0, "external": 2.7, "overheat_at": 500.0}
            }),
            json!({
                "seq": 23, "ts_ms": 1_700_000_023_000u64, "asset_id": "9002",
                "kind": "poll", "name": "list_modules",
                "result": {"exterior_ceiling": 12, "modules": [
                    {"module_id": 12, "type_name": "Thruster", "online": true}
                ]}
            }),
            json!({
                "seq": 24, "ts_ms": 1_700_000_024_000u64, "asset_id": "9002",
                "kind": "poll", "name": "list_cargo",
                "result": {"items": [], "containers": [{"free": 200.0, "capacity": 200.0}]}
            }),
        ];
        std::fs::write(
            &stale_th,
            stale_rows.iter().map(|v| v.to_string()).collect::<Vec<_>>().join("\n"),
        )
        .unwrap();
        let st_rep = plan_from_log(&stale_th, &to_shade, &opts).await.unwrap();
        assert!(!st_rep.ship.has_online_leap && st_rep.ship.online_boosters == 0, "{st_rep:?}");
        assert_eq!(st_rep.legs[0].mode, "sublight", "stale trip_heat_ship must not turn on Leap: {st_rep:?}");

        // 6. Cast to a gate missing from atlas -> unresolved + refused (never OK).
        let ok_log = dir.path().join("ok_cast.ndjson");
        std::fs::write(&ok_log, sample_log_lines(start, 60.0, 2.7, true, 5, 400.0)).unwrap();
        let unknown_gate = mission_from_steps(
            "unknown_gate",
            json!([{"do": "cast", "gate_to": "SYS-MISSING"}, {"do": "flight", "to": "shade"}]),
        );
        let ug_rep = plan_from_log(&ok_log, &unknown_gate, &opts).await.unwrap();
        assert!(!ug_rep.feasible, "cast with unknown landing temp must not report OK: {ug_rep:?}");
        assert!(ug_rep.unresolved_steps.iter().any(|u| u.contains("SYS-MISSING")), "{ug_rep:?}");

        // 7. Fuel shortfall check on real fuel field AND unknown fuel reporting when omitted.
        let low_fuel_log = dir.path().join("low_fuel.ndjson");
        std::fs::write(&low_fuel_log, sample_log_lines(start, 60.0, 2.7, true, 5, 5.0)).unwrap();
        let lf_rep = plan_from_log(&low_fuel_log, &cast_gate, &opts).await.unwrap();
        assert!(!lf_rep.feasible, "5 kg fuel must fail cast fuel check: {lf_rep:?}");
        assert!(lf_rep.issues.iter().any(|i| i.contains("fuel shortfall")), "{lf_rep:?}");

        let no_fuel_log = dir.path().join("no_fuel.ndjson");
        let no_fuel_lines = sample_log_lines(start, 60.0, 2.7, true, 5, 400.0)
            .replace("\"fuel\":400.0,\"fuel_tanks\":[{\"capacity\":600.0,\"fuel\":400.0,\"online\":true}]", "");
        let no_fuel_lines = no_fuel_lines.replace(",\"fuel\":400.0", "").replace("\"fuel\":400.0,", "");
        std::fs::write(&no_fuel_log, no_fuel_lines).unwrap();
        let nf_rep = plan_from_log(&no_fuel_log, &to_shade, &opts).await.unwrap();
        assert!(nf_rep.ship.fuel_kg.is_none(), "{nf_rep:?}");
        assert!(nf_rep.missing_telemetry.iter().any(|m| m.contains("fuel level unknown")), "{nf_rep:?}");
        assert!(!nf_rep.feasible, "unknown fuel with nonzero Leap burn must not report OK: {nf_rep:?}");

        // 8. A flight to shade offline behavior:
        //    (a) Sunlit ship with no shade in atlas -> unresolved + refused (never "verified shade" / OK).
        let mut noshade_atlas = Atlas::default();
        let ns_sys = noshade_atlas.system_mut(42);
        ns_sys.system_name = "SYS-TEST".to_owned();
        ns_sys.stars = vec![[0.0, 0.0, 0.0]];
        ns_sys.frostline_m = Some(1.0e10 * (680.0_f64 / 150.0).powi(2));
        let noshade_opts = RunOptions { atlas: Some(noshade_atlas), ..RunOptions::default() };
        let just_shade = mission_from_steps("just_shade", json!([{"do": "flight", "to": "shade"}]));
        let sh_none = plan_from_log(&hot_log, &just_shade, &noshade_opts).await.unwrap();
        assert!(!sh_none.feasible, "sunlit shade with empty atlas must not report OK: {sh_none:?}");
        assert!(sh_none.unresolved_steps.iter().any(|u| u.contains("shade")), "{sh_none:?}");
        assert!(!format_offline_plan_report(&sh_none).contains("verified shade"));

        //    (b) Sunlit ship with known shade 300 km away in atlas -> evaluates actual Leap leg & heat.
        let sh_atlas = plan_from_log(&hot_log, &just_shade, &opts).await.unwrap();
        assert_eq!(sh_atlas.legs[0].mode, "leap", "{sh_atlas:?}");
        assert!((sh_atlas.legs[0].distance_m.unwrap_or(0.0) - 300_000.0).abs() < 1.0, "{sh_atlas:?}");
        assert!(sh_atlas.legs[0].peak_k.is_some(), "{sh_atlas:?}");

        //    (c) Already shaded ship + shade -> no-op, OK.
        let sh_ok = plan_from_log(&ok_log, &just_shade, &noshade_opts).await.unwrap();
        assert!(sh_ok.feasible, "already shaded ship needs no shade flight: {sh_ok:?}");
        assert_eq!(sh_ok.total_distance_m, 0.0);

        // 9. Cast landing below sunlit_k (200 K) counts as covered (matching check_pre_apply_safety).
        let mut cool_atlas = Atlas::default();
        let c_sys = cool_atlas.system_mut(42);
        c_sys.system_name = "SYS-TEST".to_owned();
        c_sys.stars = vec![[0.0, 0.0, 0.0]];
        c_sys.frostline_m = Some(1.0e10 * (200.0_f64 / 150.0).powi(2));
        c_sys.record_landmark(AtlasLandmark {
            name: "SYS-NEXT".to_owned(),
            kind: "gate".to_owned(),
            position: gate_pt,
            to_system_id: Some(43),
            to_system_name: Some("SYS-NEXT".to_owned()),
            radius_m: None,
            frostline_m: None,
            sun_frostline_m: None,
        });
        let cool_opts = RunOptions { atlas: Some(cool_atlas), ..RunOptions::default() };
        let cool_log = dir.path().join("cool.ndjson");
        std::fs::write(&cool_log, sample_log_lines(start, 60.0, 200.0, true, 0, 800.0)).unwrap();
        let bare_cast = mission_from_steps("cast", json!([{"do": "cast", "gate_to": "SYS-NEXT"}]));
        let cool_rep = plan_from_log(&cool_log, &bare_cast, &cool_opts).await.unwrap();
        assert!(cool_rep.feasible, "cast landing at 200 K (< sunlit_k) with adequate fuel must not refuse: {cool_rep:?}");
        assert_eq!(cool_rep.salves_required, 0, "{cool_rep:?}");

        // Review round 2 C: Survivability Refuse (e.g. fuel shortfall on 400 kg vs 710 kg
        // needed for outbound+return+reserve, or hot shade Leap) must keep the headline from
        // saying OFFLINE PLAN OK, record the reason in issues, and print it in the report.
        let low_return_cool_log = dir.path().join("cool_400kg.ndjson");
        std::fs::write(
            &low_return_cool_log,
            sample_log_lines(start, 60.0, 200.0, true, 0, 400.0),
        )
        .unwrap();
        let low_ret_rep = plan_from_log(&low_return_cool_log, &bare_cast, &cool_opts)
            .await
            .unwrap();
        assert!(!low_ret_rep.feasible, "survivability fuel Refuse must prevent feasible=true: {low_ret_rep:?}");
        assert!(
            low_ret_rep
                .issues
                .iter()
                .any(|i| i.contains("survivability fuel refused") && i.contains("fuel shortfall")),
            "{low_ret_rep:?}"
        );
        let low_ret_text = format_offline_plan_report(&low_ret_rep);
        assert!(low_ret_text.contains("OFFLINE PLAN REFUSED"), "{low_ret_text}");
        assert!(!low_ret_text.contains("OFFLINE PLAN OK"), "{low_ret_text}");
        assert!(low_ret_text.contains("fuel (Refuse):"), "{low_ret_text}");

        // And whole-trip heat vs survivability heat agree on 300 km shade Leap (point_flight_heat_legs).
        let sh_text = format_offline_plan_report(&sh_atlas);
        assert!(
            !sh_text.contains("OFFLINE PLAN OK") || sh_atlas.survivability.as_ref().unwrap().overall != ghost_world::CheckVerdict::Refuse,
            "headline must never say OFFLINE PLAN OK beside Survivability (Refuse): {sh_text}"
        );
        if let (Some(wt), Some(surv_th)) = (
            sh_atlas.whole_trip_heat.as_ref(),
            sh_atlas.survivability.as_ref().and_then(|s| s.trip_heat.as_ref()),
        ) {
            assert!(
                (wt.peak_grace - surv_th.peak_grace).abs() < 0.05,
                "whole_trip_heat ({:.2}) and survivability ({:.2}) must agree on 300 km Leap",
                wt.peak_grace,
                surv_th.peak_grace
            );
        }

        // 10. A flight to shade excludes atlas shades inside recorded kill zones (falls back to safe
        //     shade or unresolved_live_target when only kill-zone shades exist).
        let mut kz_atlas = sample_atlas(shade_dest, gate_pt);
        kz_atlas.system_mut(42).record_kill_zone(ghost_world::atlas::AtlasZone {
            label: "camp".to_owned(),
            position: shade_dest,
            radius_m: 50_000.0,
            recorded_ms: 1_700_000_000_000,
            notes: String::new(),
        });
        let kz_only_opts = RunOptions { atlas: Some(kz_atlas.clone()), ..RunOptions::default() };
        let kz_only_rep = plan_from_log(&hot_log, &just_shade, &kz_only_opts).await.unwrap();
        assert!(
            !kz_only_rep.feasible,
            "shade inside a recorded kill zone must be skipped: {kz_only_rep:?}"
        );
        assert!(
            kz_only_rep.unresolved_steps.iter().any(|u| u.contains("shade")),
            "{kz_only_rep:?}"
        );

        let safe_second_shade = [1.0e10, 600_000.0, 0.0];
        kz_atlas
            .system_mut(42)
            .record_verified_shade(AtlasShade {
                point: safe_second_shade,
                occluder_ball_id: String::new(),
                occluder_type_name: String::new(),
                external_k: 2.7,
                verified_ms: 1_700_000_000_000,
                notes: "Safe Backup Shade".to_owned(),
            });
        let kz_fallback_opts = RunOptions { atlas: Some(kz_atlas), ..RunOptions::default() };
        let kz_fb_rep = plan_from_log(&hot_log, &just_shade, &kz_fallback_opts).await.unwrap();
        assert!(
            (kz_fb_rep.legs[0].distance_m.unwrap_or(0.0) - 600_000.0).abs() < 1.0,
            "must skip kill-zone shade at 300 km and pick safe shade at 600 km: {kz_fb_rep:?}"
        );

        // 11. Recorded kill-zone radii are honored both live (find_shade) and offline (plan_from_log):
        //     a shade 40 km from a 50 km zone is skipped, while a shade 20 km from a 10 km zone is taken.
        let mut rad_atlas = sample_atlas(shade_dest, gate_pt);
        rad_atlas.system_mut(42).shades.clear();
        let shade_40km_from_50km = [1.0e10, 140_000.0, 0.0];
        let shade_20km_from_10km = [1.0e10, 220_000.0, 0.0];
        rad_atlas.system_mut(42).record_kill_zone(ghost_world::atlas::AtlasZone {
            label: "wide-50km".to_owned(),
            position: [1.0e10, 100_000.0, 0.0],
            radius_m: 50_000.0,
            recorded_ms: 1_700_000_000_000,
            notes: String::new(),
        });
        rad_atlas.system_mut(42).record_kill_zone(ghost_world::atlas::AtlasZone {
            label: "narrow-10km".to_owned(),
            position: [1.0e10, 200_000.0, 0.0],
            radius_m: 10_000.0,
            recorded_ms: 1_700_000_000_000,
            notes: String::new(),
        });
        for pt in [shade_40km_from_50km, shade_20km_from_10km] {
            rad_atlas.system_mut(42).record_verified_shade(AtlasShade {
                point: pt,
                occluder_ball_id: String::new(),
                occluder_type_name: String::new(),
                external_k: 2.7,
                verified_ms: 1_700_000_000_000,
                notes: String::new(),
            });
        }
        let rad_opts = RunOptions { atlas: Some(rad_atlas), ..RunOptions::default() };
        let rad_rep = plan_from_log(&hot_log, &just_shade, &rad_opts).await.unwrap();
        assert!(
            (rad_rep.legs[0].distance_m.unwrap_or(0.0) - 220_000.0).abs() < 1.0,
            "an offline flight to shade must skip shade 40 km from 50 km zone and pick shade 20 km from 10 km zone: {rad_rep:?}"
        );

        let mut live_client = gmind_client::MockClient::new();
        gmind_testgame::seed_safe_space(&mut live_client);
        live_client.set_default("list_nearby", json!({"objects": []}));
        let live_ship = json!({
            "in_space": true,
            "solar_system_id": 42,
            "position": start,
            "speed": 0.0,
            "max_speed": 61.0
        });
        let live_temp = json!({"external": 666.0, "internal": 80.0, "overheat_at": 500.0});
        live_client.set_default("get_ship_state", live_ship.clone());
        live_client.set_default("get_temperature", live_temp.clone());
        let live_snap = crate::safety::snapshot_from_values(
            &live_ship,
            &live_temp,
            &json!({}),
            &json!({}),
            &json!({"ships": []}),
            &crate::safety::SafetyLimits::default(),
        );
        let live_shade = crate::exec::shade::find_shade(&mut live_client, &live_snap, None, &rad_opts)
            .await
            .expect("live find_shade must find the shade 20 km from the 10 km zone");
        assert_eq!(
            live_shade.point, shade_20km_from_10km,
            "live find_shade must skip shade 40 km from 50 km zone and pick shade 20 km from 10 km zone"
        );

        // 12. Review round 3 finding 5: way-home casts keep only escape reserve (not
        //     return_casts_from_away), and mission-level return_casts / fuel_reserve_kg overrides
        //     apply in offline_plan just as in session.rs.
        let mut home_atlas = Atlas::default();
        let away_sys = home_atlas.system_mut(42);
        away_sys.system_name = "SYS-AWAY".to_owned();
        away_sys.stars = vec![[0.0, 0.0, 0.0]];
        away_sys.frostline_m = Some(1.0e10 * (200.0_f64 / 150.0).powi(2));
        let home_sys = home_atlas.system_mut(99);
        home_sys.system_name = "SYS-HOME".to_owned();
        home_sys.stars = vec![[0.0, 0.0, 0.0]];
        home_sys.frostline_m = Some(1.0e10 * (200.0_f64 / 150.0).powi(2));
        home_sys.record_verified_shade(AtlasShade {
            point: [1.0e10, 0.0, 0.0],
            occluder_ball_id: String::new(),
            occluder_type_name: String::new(),
            external_k: 2.7,
            verified_ms: 1_700_000_000_000,
            notes: "Home Shade".to_owned(),
        });
        let mut home_overlay = crate::overlay::LocalOverlay::default();
        home_overlay.fuel.home_system_id = Some(99);
        home_overlay.fuel.home_system_name = Some("SYS-HOME".to_owned());
        home_overlay.fuel.return_casts_from_away = Some(4);
        let home_opts = RunOptions {
            atlas: Some(home_atlas),
            overlay: std::sync::Arc::new(home_overlay),
            ..RunOptions::default()
        };
        let cast_home = mission_from_steps(
            "cast_home",
            json!([{"do": "laid_cast", "system": "SYS-HOME", "size_ls": 1.0}]),
        );
        // 400 kg covers 170 outbound + 0 return + 200 reserve = 370 kg (would fail if
        // return_casts_from_away=4 added 680 kg -> 1050 kg).
        let home_rep = plan_from_log(&low_return_cool_log, &cast_home, &home_opts)
            .await
            .unwrap();
        let home_surv = home_rep.survivability.as_ref().unwrap();
        assert_eq!(
            home_surv.finding(ghost_world::CheckPart::Fuel).unwrap().verdict,
            ghost_world::CheckVerdict::Fine,
            "way-home laid_cast must not charge return_casts_from_away: {home_rep:?}"
        );
        assert!(
            !home_rep.issues.iter().any(|i| i.contains("fuel shortfall")),
            "{home_rep:?}"
        );

        // Mission-level return_casts=0 and fuel_reserve_kg=50.0 override default policy on 400 kg cast.
        let mut custom_cast = bare_cast.clone();
        custom_cast[0].mission.return_casts = Some(0);
        custom_cast[0].mission.fuel_reserve_kg = Some(50.0);
        let custom_rep = plan_from_log(&low_return_cool_log, &custom_cast, &cool_opts)
            .await
            .unwrap();
        assert!(
            custom_rep.feasible,
            "mission fuel overrides (return_casts=0, reserve=50 kg) must allow 400 kg cast: {custom_rep:?}"
        );
    }

    #[tokio::test]
    async fn offline_plan_catches_blind_arrival_cast_cap_shortfall_with_remediation() {
        let mut atlas = Atlas::default();
        let sys = atlas.system_mut(42);
        sys.stars = vec![[0.0, 0.0, 0.0]];
        sys.frostline_m = Some(1.6e11); // 600 K at 10 Gm

        let make_log = |spread_m: f64| {
            [
                // Earlier Leap poll records calibrated 2,078 m/s speed on this 10 kt hull.
                json!({"kind": "poll", "name": "get_ship_state", "asset_id": "hull-10kt", "seq": 1, "ts_ms": 1_700_000_000_000u64, "result": {
                    "in_space": true, "ball_id": "hull-10kt", "solar_system_id": 42,
                    "position": [2.6e10, 0.0, 0.0], "speed": 2_078.0, "max_speed": 2_078.0
                }}),
                json!({"kind": "poll", "name": "get_ship_state", "asset_id": "hull-10kt", "seq": 2, "ts_ms": 1_700_000_005_000u64, "result": {
                    "in_space": true, "ball_id": "hull-10kt", "solar_system_id": 42,
                    "position": [2.6e10, 0.0, 0.0], "speed": 0.0, "max_speed": 77.7
                }}),
                json!({"kind": "poll", "name": "get_temperature", "asset_id": "hull-10kt", "seq": 3, "ts_ms": 1_700_000_005_000u64, "result": {
                    "external": 2.7, "internal": 40.0, "overheat_at": 500.0
                }}),
                json!({"kind": "poll", "name": "get_shell_status", "asset_id": "hull-10kt", "seq": 4, "ts_ms": 1_700_000_005_000u64, "result": {
                    "shell_points": 0.0, "shell_points_cap": 100.0
                }}),
                json!({"kind": "poll", "name": "get_vitals", "asset_id": "hull-10kt", "seq": 5, "ts_ms": 1_700_000_005_000u64, "result": {
                    "hull_hp": 5000.0, "hull_damage": 0.0, "capacitor": 497.0, "capacitor_capacity": 497.0, "fuel": 900.0
                }}),
                json!({"kind": "poll", "name": "list_modules", "asset_id": "hull-10kt", "seq": 6, "ts_ms": 1_700_000_005_000u64, "result": {
                    "modules": [
                        {"module_id": 102, "type_name": "Leap", "online": true},
                        {"module_id": 103, "type_name": "Leap Booster", "online": true},
                        {"module_id": 107, "type_name": "Torchlighter", "online": true},
                        {"module_id": 108, "type_name": "Cast Torch", "online": true}
                    ]
                }}),
                json!({"kind": "poll", "name": "list_cargo", "asset_id": "hull-10kt", "seq": 7, "ts_ms": 1_700_000_005_000u64, "result": {
                    "items": [{"item_id": 1, "type_name": "Thermal Salve", "quantity": 30.0}]
                }}),
                json!({"kind": "poll", "name": "get_cast_quote", "asset_id": "hull-10kt", "seq": 8, "ts_ms": 1_700_000_005_000u64, "result": {
                    "castable": true, "arrival": 1.0, "distance": 1.6e10, "landing_spread": spread_m, "fuel_kg": 165.0
                }}),
            ]
            .into_iter()
            .map(|v| v.to_string())
            .collect::<Vec<_>>()
            .join("\n")
        };

        let mission = mission_from_steps(
            "hot_cast",
            json!([{"do": "cast", "point": [1.0e10, 0.0, 0.0]}]),
        );
        let opts = RunOptions {
            atlas: Some(atlas),
            ..RunOptions::default()
        };

        let dir = tempfile::tempdir().unwrap();
        let bad_log = dir.path().join("bad_spread.ndjson");
        std::fs::write(&bad_log, make_log(487_000.0)).unwrap();
        let ok_log = dir.path().join("ok_spread.ndjson");
        std::fs::write(&ok_log, make_log(200_000.0)).unwrap();

        // 1. 487 km spread -> 687 km blind arrival exceeds 497 MJ even at calibrated 2,078 m/s.
        let bad_rep = plan_from_log(&bad_log, &mission, &opts)
            .await
            .unwrap();
        assert!(!bad_rep.feasible, "487 km spread must be infeasible offline: {bad_rep:?}");
        assert!(
            bad_rep.issues.iter().any(|i| {
                i.contains("blind-arrival cast cap shortfall") && i.contains("remediation:")
            }),
            "offline_plan must report blind-arrival shortfall with remediation: {:?}",
            bad_rep.issues
        );
        assert!(
            bad_rep.legs[0]
                .trip_heat_refusal
                .as_deref()
                .is_some_and(|r| r.contains("blind-arrival cast cap shortfall")),
            "{:?}",
            bad_rep.legs[0]
        );

        // 2. 200 km spread -> 400 km blind arrival fails at 1,000 m/s heuristic but passes using
        //    the calibrated 2,078 m/s Leap speed recorded in the ship log.
        let ok_rep = plan_from_log(&ok_log, &mission, &opts)
            .await
            .unwrap();
        assert!(
            !ok_rep.issues.iter().any(|i| i.contains("blind-arrival cast cap shortfall")),
            "200 km spread with calibrated 2,078 m/s must pass blind-arrival cap check: {:?}",
            ok_rep.issues
        );
    }
}

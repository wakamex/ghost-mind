//! Offline raw `watch.ndjson` wire-decoder, catalog-schema, and arbiter safety-replay auditor.
//!
//! Streams one or more recorded `watch.ndjson` files line-by-line (O(1) memory) and feeds every
//! real recorded Ghost Protocol poll reply and event into `gmind`'s live decoders
//! (`ghost_world::wire`, `ghost_world::cast`, `snapshot_from_values`, `ContactTracker`,
//! `ghost_world::safety_filter::chain`, and `EscapeMode::tick`) to detect schema mismatches,
//! silent `None` fallbacks, recorded RPC failures, and P0 safety behavioral regressions offline.

use crate::arbiter::{ArbiterWorld, EscapeMode, EscapeTick, ShipCommand};
use crate::daemon::{ContactTracker, is_incoming_combat_hit};
use crate::overlay::LocalOverlay;
use crate::resolve::parse_vec3;
use crate::runner::RunOptions;
use crate::safety::{SafetyLimits, snapshot_from_values};
use anyhow::{Context, Result};
use ghost_world::safety_filter::{
    LiveOccluder, RiskEnvelope, SafetyCalibration, chain,
};
use ghost_world::shapes::{Vec3, add, dot, norm, scale, sub};
use gmind_client::{CatalogSchema, GhostClient, validate_command_arguments};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;

const MAX_SAMPLES_PER_BUCKET: usize = 10;

/// Options controlling an offline wire-replay audit.
#[derive(Debug, Clone, Default)]
pub struct WireReplayConfig {
    /// Optional authoritative `gmind catalog --json` schema to validate recorded and emitted RPCs.
    pub catalog: Option<CatalogSchema>,
    /// Local private pilot overlay used when evaluating `ContactTracker` and `SafetyLimits`.
    pub overlay: LocalOverlay,
    /// Optional self character ID override (auto-populated from `meta/start` or `get_character_sheet`
    /// when omitted).
    pub self_character_id: Option<u64>,
    /// Optional filter on the `src` field (for example `"gmind-daemon"` or `"ghostd"`).
    pub src_filter: Option<String>,
    /// Optional maximum number of non-empty lines to read across all input files.
    pub max_records: Option<usize>,
}

/// One concise finding sample referencing a specific log line and sequence number.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WireSample {
    pub file: String,
    pub line: usize,
    pub seq: Option<u64>,
    pub ts_ms: Option<u64>,
    pub detail: String,
}

/// Aggregated error or violation bucket.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WireBucket {
    pub count: u64,
    pub first_seq: Option<u64>,
    pub last_seq: Option<u64>,
    pub samples: Vec<WireSample>,
}

impl WireBucket {
    fn record(&mut self, sample: WireSample) {
        self.count += 1;
        if self.first_seq.is_none() {
            self.first_seq = sample.seq;
        }
        if sample.seq.is_some() {
            self.last_seq = sample.seq;
        }
        if self.samples.len() < MAX_SAMPLES_PER_BUCKET {
            self.samples.push(sample);
        }
    }
}

/// Full structured report returned by `replay_wire_logs`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WireReplayReport {
    pub files_scanned: usize,
    pub lines_read: u64,
    pub records_matched: u64,
    pub invalid_json_lines: u64,
    pub envelope_issues: u64,
    pub seq_regressions: u64,
    pub ticks_evaluated: u64,
    pub catalog_commands_loaded: usize,
    pub detected_self_character_id: Option<u64>,
    pub poll_counts: BTreeMap<String, u64>,
    pub event_counts: BTreeMap<String, u64>,
    pub rpc_errors: BTreeMap<String, WireBucket>,
    pub recorded_catalog_violations: BTreeMap<String, WireBucket>,
    pub emitted_catalog_violations: BTreeMap<String, WireBucket>,
    pub decoder_anomalies: BTreeMap<String, WireBucket>,
    pub escape_ticks_by_contact: BTreeMap<String, u64>,
    pub escape_commands_proposed: BTreeMap<String, u64>,
    pub behavioral_findings: BTreeMap<String, WireBucket>,
}

impl WireReplayReport {
    /// Returns true if any catalog violation, decoder anomaly, or behavioral bug was observed.
    pub fn has_findings(&self) -> bool {
        !self.emitted_catalog_violations.is_empty()
            || !self.decoder_anomalies.is_empty()
            || !self.behavioral_findings.is_empty()
    }
}

#[derive(Default)]
struct RollingWireState {
    ship: Option<Value>,
    temp: Option<Value>,
    shell: Option<Value>,
    vitals: Option<Value>,
    ships: Option<Value>,
    cast_status: Option<Value>,
    dock_status: Option<Value>,
    abilities: Option<Value>,
    modules: Option<Value>,
    cargo: Option<Value>,
    landmarks: Option<Value>,
    nearby: Option<Value>,
    directions: HashMap<String, Value>,
    solar_system_id: u64,
    self_character_id: Option<u64>,
    baseline_hull: Option<f64>,
    pending_under_fire: bool,
    pending_locked: bool,
    cast_cooldown_until_ms: u64,
}

impl RollingWireState {
    fn reset_session(&mut self, override_char: Option<u64>) {
        self.baseline_hull = None;
        self.pending_under_fire = false;
        self.pending_locked = false;
        if override_char.is_some() {
            self.self_character_id = override_char;
        }
    }

    fn set_system(&mut self, sys: u64) {
        if sys != 0 && self.solar_system_id != sys {
            self.solar_system_id = sys;
            self.landmarks = None;
            self.nearby = None;
            self.directions.clear();
        }
    }
}

fn push_bucket(
    map: &mut BTreeMap<String, WireBucket>,
    key: impl Into<String>,
    file: &str,
    line: usize,
    seq: Option<u64>,
    ts_ms: Option<u64>,
    detail: impl Into<String>,
) {
    map.entry(key.into()).or_default().record(WireSample {
        file: file.to_owned(),
        line,
        seq,
        ts_ms,
        detail: detail.into(),
    });
}

fn validate_rpc_call(
    catalog: Option<&CatalogSchema>,
    command: &str,
    args: &Value,
) -> std::result::Result<(), String> {
    if let Some(cat) = catalog {
        cat.validate_call(command, args)?;
    }
    validate_command_arguments(command, args).map_err(|e| e.to_string())
}

fn ship_command_to_wire_calls(
    cmd: &ShipCommand,
    fitted_leap_id: Option<&Value>,
) -> Vec<(&'static str, Value)> {
    match cmd {
        ShipCommand::Stop => vec![("stop", json!({}))],
        ShipCommand::SetShipPower { powered } => {
            vec![("set_ship_power", json!({"on": *powered}))]
        }
        ShipCommand::CastAbort => vec![("cast_abort", json!({}))],
        ShipCommand::CancelDocking => vec![("cancel_docking", json!({}))],
        ShipCommand::UseConsumable { .. } => vec![("use_item", json!({"item_id": 1}))],
        ShipCommand::FlyToPoint {
            point,
            distance,
            go_around,
            activate_leap,
        } => {
            let mut out = vec![(
                "fly_to",
                json!({
                    "ball_id": 0,
                    "x": point[0],
                    "y": point[1],
                    "z": point[2],
                    "distance": distance,
                    "go_around": go_around,
                }),
            )];
            if *activate_leap
                && let Some(mid) = fitted_leap_id
            {
                out.push(("activate_module", json!({"module_id": mid})));
            }
            out
        }
        ShipCommand::DeactivateLeap => fitted_leap_id
            .map(|mid| vec![("deactivate_module", json!({"module_id": mid}))])
            .unwrap_or_default(),
        ShipCommand::CastToPoint { point } => vec![(
            "cast_plot",
            json!({
                "target_id": 0,
                "x": point[0],
                "y": point[1],
                "z": point[2],
                "distance": 5_000.0,
                "align": true,
            }),
        )],
        ShipCommand::EscapeCast => vec![(
            "cast_plot",
            json!({
                "target_id": 0,
                "x": 0.0,
                "y": 0.0,
                "z": 100_000.0,
                "distance": 200_000_000_000.0,
                "align": true,
            }),
        )],
        ShipCommand::StartCraft {
            recipe_id, runs, ..
        } => vec![(
            "start_job",
            json!({"module_id": 1, "recipe_id": recipe_id, "runs": runs}),
        )],
        ShipCommand::CollectCraft { .. } => vec![("collect_output", json!({"module_id": 1}))],
        ShipCommand::StartMining { target_ball_id } => vec![(
            "start_mining",
            json!({"module_id": 1, "ball_id": target_ball_id}),
        )],
        ShipCommand::StopMining => vec![("stop_mining", json!({"module_id": 1}))],
        ShipCommand::Dock { target_ball_id } => vec![("dock", json!({"ball_id": target_ball_id}))],
        ShipCommand::Undock => vec![("undock", json!({}))],
        ShipCommand::Refuel { .. } => vec![("refuel", json!({"item_id": 1}))],
        ShipCommand::JumpGate {
            target_ball_id: Some(bid),
            ..
        } => vec![("jump", json!({"ball_id": bid}))],
        ShipCommand::JumpGate { .. } | ShipCommand::ExecuteStep { .. } => Vec::new(),
    }
}

fn command_label(cmd: &ShipCommand) -> &'static str {
    match cmd {
        ShipCommand::Stop => "Stop",
        ShipCommand::SetShipPower { .. } => "SetShipPower",
        ShipCommand::CastAbort => "CastAbort",
        ShipCommand::CancelDocking => "CancelDocking",
        ShipCommand::UseConsumable { .. } => "UseConsumable",
        ShipCommand::FlyToPoint {
            activate_leap: true,
            ..
        } => "FlyToPoint(leap)",
        ShipCommand::FlyToPoint {
            activate_leap: false,
            ..
        } => "FlyToPoint(sublight)",
        ShipCommand::DeactivateLeap => "DeactivateLeap",
        ShipCommand::CastToPoint { .. } => "CastToPoint",
        ShipCommand::EscapeCast => "EscapeCast",
        ShipCommand::StartCraft { .. } => "StartCraft",
        ShipCommand::CollectCraft { .. } => "CollectCraft",
        ShipCommand::StartMining { .. } => "StartMining",
        ShipCommand::StopMining => "StopMining",
        ShipCommand::Dock { .. } => "Dock",
        ShipCommand::Undock => "Undock",
        ShipCommand::Refuel { .. } => "Refuel",
        ShipCommand::JumpGate { .. } => "JumpGate",
        ShipCommand::ExecuteStep { .. } => "ExecuteStep",
    }
}

fn audit_decoder_reply(
    name: &str,
    result: &Value,
    file: &str,
    line: usize,
    seq: Option<u64>,
    ts_ms: Option<u64>,
    report: &mut WireReplayReport,
) {
    match name {
        "list_modules" => {
            let parsed = ghost_world::wire::parse_fitted_modules(result);
            let raw_mods = result["modules"].as_array();
            if raw_mods.is_none() {
                push_bucket(
                    &mut report.decoder_anomalies,
                    "list_modules_missing_modules_array",
                    file,
                    line,
                    seq,
                    ts_ms,
                    format!("keys={:?}", result.as_object().map(|o| o.keys().collect::<Vec<_>>())),
                );
                return;
            }
            let arr = raw_mods.unwrap();
            let raw_has_online_leap = arr.iter().any(|m| {
                m["type_name"]
                    .as_str()
                    .or_else(|| m["name"].as_str())
                    .is_some_and(|n| n.eq_ignore_ascii_case("Leap"))
                    && m["online"].as_bool().unwrap_or(true)
            });
            if raw_has_online_leap && parsed.leap_module_id.is_none() {
                push_bucket(
                    &mut report.decoder_anomalies,
                    "list_modules_leap_not_extracted",
                    file,
                    line,
                    seq,
                    ts_ms,
                    "raw list_modules contained an online Leap module but parse_fitted_modules returned None",
                );
            }
            let raw_has_cast = arr.iter().any(|m| {
                m["type_name"]
                    .as_str()
                    .is_some_and(|n| n.to_ascii_lowercase().contains("torchlighter"))
            }) && arr.iter().any(|m| {
                m["type_name"]
                    .as_str()
                    .is_some_and(|n| n.to_ascii_lowercase().contains("cast torch"))
            });
            let raw_cast_online = arr.iter().any(|m| {
                m["type_name"]
                    .as_str()
                    .is_some_and(|n| n.to_ascii_lowercase().contains("torchlighter"))
                    && m["online"].as_bool().unwrap_or(false)
            }) && arr.iter().any(|m| {
                m["type_name"]
                    .as_str()
                    .is_some_and(|n| n.to_ascii_lowercase().contains("cast torch"))
                    && m["online"].as_bool().unwrap_or(false)
            });
            if raw_has_cast && raw_cast_online && !parsed.has_casting_gear {
                push_bucket(
                    &mut report.decoder_anomalies,
                    "list_modules_cast_gear_not_detected",
                    file,
                    line,
                    seq,
                    ts_ms,
                    "online Torchlighter + Cast Torch present but has_casting_gear=false",
                );
            }
        }
        "list_abilities" => {
            let parsed = ghost_world::wire::parse_abilities(result);
            if result.get("modules").is_none() && result.get("abilities").is_none() {
                push_bucket(
                    &mut report.decoder_anomalies,
                    "list_abilities_missing_modules_and_abilities",
                    file,
                    line,
                    seq,
                    ts_ms,
                    format!("keys={:?}", result.as_object().map(|o| o.keys().collect::<Vec<_>>())),
                );
            }
            if parsed.ship_powered.is_none() && result.get("ship_powered").is_some() {
                push_bucket(
                    &mut report.decoder_anomalies,
                    "list_abilities_non_bool_ship_powered",
                    file,
                    line,
                    seq,
                    ts_ms,
                    format!("ship_powered={}", result["ship_powered"]),
                );
            }
        }
        "get_cast_status" => {
            let parsed = ghost_world::cast::parse_cast_status(result);
            let Some(st) = parsed else {
                push_bucket(
                    &mut report.decoder_anomalies,
                    "get_cast_status_returned_none",
                    file,
                    line,
                    seq,
                    ts_ms,
                    format!("raw={result}"),
                );
                return;
            };
            if result.get("plot").is_some_and(|p| p.is_object()) && !st.plotted {
                push_bucket(
                    &mut report.decoder_anomalies,
                    "get_cast_status_plot_object_not_marked_plotted",
                    file,
                    line,
                    seq,
                    ts_ms,
                    format!("raw={result}"),
                );
            }
            if result
                .get("plot")
                .and_then(|p| p.get("aligned"))
                .and_then(Value::as_bool)
                == Some(true)
                && st.aligned != Some(true)
            {
                push_bucket(
                    &mut report.decoder_anomalies,
                    "get_cast_status_nested_aligned_missed",
                    file,
                    line,
                    seq,
                    ts_ms,
                    format!("raw={result}"),
                );
            }
            if result.get("arrival").is_some_and(|a| !a.is_null()) && !st.arrival_present {
                push_bucket(
                    &mut report.decoder_anomalies,
                    "get_cast_status_arrival_missed",
                    file,
                    line,
                    seq,
                    ts_ms,
                    format!("raw={result}"),
                );
            }
            if result.get("static").is_some_and(|s| s.is_object()) && !st.plotted && !st.charging {
                // Static cast active: record informational bucket so we verify static_cast handling.
                let inside = result["static"]["inside"].as_bool();
                let ready = result["static"]["ready"].as_bool();
                if inside.is_none() || ready.is_none() {
                    push_bucket(
                        &mut report.decoder_anomalies,
                        "get_cast_status_static_unexpected_shape",
                        file,
                        line,
                        seq,
                        ts_ms,
                        format!("static={}", result["static"]),
                    );
                }
            }
        }
        "get_cast_quote" if ghost_world::cast::parse_cast_quote(result).is_none() => {
            push_bucket(
                &mut report.decoder_anomalies,
                "get_cast_quote_returned_none",
                file,
                line,
                seq,
                ts_ms,
                format!("raw={result}"),
            );
        }
        "get_ship_state" => {
            // Post-jump system loading briefly returns `ball_id: null, position: null`; only flag
            // missing position when the ship ball is already loaded in space.
            let ball_loaded = !result["ball_id"].is_null();
            if ball_loaded
                && parse_vec3(&result["position"]).is_none()
                && result["in_space"].as_bool().unwrap_or(true)
                && !result["berthed"].as_bool().unwrap_or(false)
            {
                push_bucket(
                    &mut report.decoder_anomalies,
                    "get_ship_state_missing_position_in_space",
                    file,
                    line,
                    seq,
                    ts_ms,
                    format!("keys={:?}", result.as_object().map(|o| o.keys().collect::<Vec<_>>())),
                );
            }
            if result.get("solar_system_id").and_then(Value::as_u64).is_none() {
                push_bucket(
                    &mut report.decoder_anomalies,
                    "get_ship_state_missing_solar_system_id",
                    file,
                    line,
                    seq,
                    ts_ms,
                    format!("raw={result}"),
                );
            }
        }
        "get_temperature"
            if result["internal"].as_f64().is_none() || result["external"].as_f64().is_none() =>
        {
            push_bucket(
                &mut report.decoder_anomalies,
                "get_temperature_missing_internal_or_external",
                file,
                line,
                seq,
                ts_ms,
                format!("raw={result}"),
            );
        }
        "get_vitals"
            if result["hull_damage"].as_f64().is_none()
                || result["capacitor"].as_f64().is_none()
                || result["fuel"].as_f64().is_none() =>
        {
            push_bucket(
                &mut report.decoder_anomalies,
                "get_vitals_missing_core_fields",
                file,
                line,
                seq,
                ts_ms,
                format!("keys={:?}", result.as_object().map(|o| o.keys().collect::<Vec<_>>())),
            );
        }
        "get_shell_status" if result["shell_points"].as_f64().is_none() => {
            push_bucket(
                &mut report.decoder_anomalies,
                "get_shell_status_missing_shell_points",
                file,
                line,
                seq,
                ts_ms,
                format!("raw={result}"),
            );
        }
        _ => {}
    }
}

fn build_replay_world_state(
    state: &RollingWireState,
    snap: &crate::safety::SafetySnapshot,
    overlay: &LocalOverlay,
) -> (
    ghost_world::safety_filter::WorldState,
    Option<Value>,
    Option<Value>,
    bool,
) {
    let mut ws = snap.to_world_state(&overlay.avoid_zones);

    if let Some(ship_pos) = snap.position {
        // Resolve 3D player positions from recorded `get_direction` replies.
        for tp in &mut ws.nearby_players {
            if let Some(dir_reply) = state.directions.get(&tp.ball_id)
                && let Some(dir) = parse_vec3(&dir_reply["direction"])
            {
                let dist = dir_reply["centre_distance"]
                    .as_f64()
                    .or_else(|| dir_reply["distance"].as_f64())
                    .unwrap_or(norm(sub(tp.pos, ship_pos)));
                tp.pos = add(ship_pos, scale(dir, dist));
            }
        }

        // Stars from recorded `list_landmarks`.
        if let Some(ref landmarks) = state.landmarks {
            let mut suns = Vec::new();
            for lm in landmarks["landmarks"].as_array().into_iter().flatten() {
                let kind = lm["kind"].as_str().unwrap_or("");
                if (kind.eq_ignore_ascii_case("sun") || kind.eq_ignore_ascii_case("star"))
                    && let Some(p) = parse_vec3(&lm["position"])
                {
                    suns.push(p);
                }
            }
            if !suns.is_empty() {
                ws.sun_pos = suns[0];
                ws.suns = suns;
            }
        }

        // Occluders from recorded `list_nearby` + `get_direction`.
        if let Some(ref nearby) = state.nearby {
            let mut candidates: Vec<(f64, String, String, bool)> = nearby["objects"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|obj| {
                    let category = obj["category_name"].as_str().unwrap_or("");
                    let group = obj["group_name"].as_str().unwrap_or("");
                    let type_name = obj["type_name"].as_str().unwrap_or("");
                    if category.eq_ignore_ascii_case("Ship")
                        || category.eq_ignore_ascii_case("Drone")
                        || group.eq_ignore_ascii_case("Dungeon Decor")
                    {
                        return None;
                    }
                    let is_solid = category.eq_ignore_ascii_case("Asteroid")
                        || category.eq_ignore_ascii_case("Structure")
                        || group.contains("Wreck")
                        || type_name.contains("Wreck");
                    if !is_solid {
                        return None;
                    }
                    let ball_id = obj["ball_id"]
                        .as_str()
                        .map(str::to_owned)
                        .or_else(|| obj["ball_id"].as_u64().map(|n| n.to_string()))?;
                    let dist = obj["distance"].as_f64().unwrap_or(f64::INFINITY);
                    let despawnable = group.contains("Wreck") || type_name.contains("Wreck");
                    let label = if !type_name.is_empty() {
                        type_name.to_owned()
                    } else {
                        category.to_owned()
                    };
                    Some((dist, ball_id, label, despawnable))
                })
                .collect();
            candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
            for (dist, ball_id, name, despawnable) in candidates.into_iter().take(6) {
                if let Some(dir_reply) = state.directions.get(&ball_id)
                    && let Some(dir) = parse_vec3(&dir_reply["direction"])
                {
                    let centre_dist = dir_reply["centre_distance"]
                        .as_f64()
                        .unwrap_or(dist + 120.0);
                    let surface_dist = dir_reply["distance"].as_f64().unwrap_or(dist);
                    let radius_m = (centre_dist - surface_dist).max(20.0);
                    ws.occluders.push(LiveOccluder {
                        ball_id,
                        name,
                        pos: add(ship_pos, scale(dir, centre_dist)),
                        radius_m,
                        despawnable,
                        is_decor: false,
                        exact_shade_point: None,
                    });
                }
            }
        }
    }

    // Cargo consumables.
    if let Some(ref cargo) = state.cargo {
        let mut salves = 0u64;
        let mut psyche = 0u64;
        for item in cargo["items"].as_array().into_iter().flatten() {
            let name = item["type_name"].as_str().unwrap_or("");
            let qty = item["quantity"].as_f64().unwrap_or(0.0).max(0.0) as u64;
            if name.eq_ignore_ascii_case("Thermal Salve") {
                salves = salves.saturating_add(qty);
            } else if name.to_ascii_lowercase().contains("psyche") {
                psyche = psyche.saturating_add(qty);
            }
        }
        ws.thermal_salves = u32::try_from(salves).unwrap_or(u32::MAX);
        ws.psyche_inoculations = u32::try_from(psyche).unwrap_or(u32::MAX);
    }

    if let Some(ref dock) = state.dock_status {
        ws.docking_mode = dock["docking_mode"].as_bool().unwrap_or(false);
        ws.docked = dock["docked"].as_bool().unwrap_or(false);
    }
    if let Some(ref cast) = state.cast_status {
        ws.cast_plotted =
            ghost_world::cast::parse_cast_status(cast).is_some_and(|st| st.plotted);
    }

    let mut fitted_leap_id = None;
    let mut fitted_miner_id = None;
    let mut has_cast_gear = false;

    if let Some(ref abilities) = state.abilities {
        let parsed = ghost_world::wire::parse_abilities(abilities);
        if let Some(powered) = parsed.ship_powered {
            ws.ship_powered = powered;
        }
        if let Some(has_leap) = parsed.has_online_leap {
            ws.ship_params.has_online_leap = has_leap;
        }
        if fitted_leap_id.is_none() {
            fitted_leap_id = parsed.leap_module_id;
        }
    }
    if let Some(ref mods) = state.modules {
        let parsed = ghost_world::wire::parse_fitted_modules(mods);
        if parsed.has_online_leap {
            ws.ship_params.has_online_leap = true;
        }
        if parsed.online_boosters > 0 {
            ws.ship_params.online_boosters = parsed.online_boosters;
        }
        if parsed.estimated_leap_speed_mps > ws.ship_params.leap_speed_mps {
            ws.ship_params.leap_speed_mps = parsed.estimated_leap_speed_mps;
        }
        if parsed.leap_module_id.is_some() {
            fitted_leap_id = parsed.leap_module_id;
        }
        fitted_miner_id = parsed.laser_module_id;
        has_cast_gear = parsed.has_casting_gear;
    }

    (ws, fitted_leap_id, fitted_miner_id, has_cast_gear)
}

/// Streams one or more `watch.ndjson` logs and audits live wire decoding, Ghost Protocol catalog
/// compliance, recorded RPC errors, and `EscapeMode` P0 safety behavior tick-by-tick.
pub fn replay_wire_logs(
    logs: &[PathBuf],
    config: &WireReplayConfig,
) -> Result<WireReplayReport> {
    let mut report = WireReplayReport {
        catalog_commands_loaded: config.catalog.as_ref().map_or(0, |c| c.commands.len()),
        detected_self_character_id: config.self_character_id,
        ..WireReplayReport::default()
    };

    let cal = SafetyCalibration::default();
    let env = RiskEnvelope::default();
    let base_options = RunOptions::default();

    let mut state = RollingWireState {
        self_character_id: config.self_character_id,
        ..RollingWireState::default()
    };
    let mut contacts = ContactTracker::default();
    let mut escape = EscapeMode::default();
    let mut last_fly_proposal: Option<(Vec3, Vec3, Vec3, u64)> = None;
    let mut recent_fly_ts: VecDeque<u64> = VecDeque::new();
    let mut total_lines_cap_hit = false;

    for path in logs {
        if total_lines_cap_hit {
            break;
        }
        let file_label = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("watch.ndjson")
            .to_owned();
        let file = File::open(path)
            .with_context(|| format!("opening watch log {}", path.display()))?;
        let reader = BufReader::with_capacity(256 * 1024, file);
        report.files_scanned += 1;

        let mut prev_seq_by_src: HashMap<String, u64> = HashMap::new();

        for (idx, line_res) in reader.lines().enumerate() {
            let line_no = idx + 1;
            let raw = line_res.with_context(|| format!("reading {}:{}", path.display(), line_no))?;
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(limit) = config.max_records
                && report.lines_read as usize >= limit
            {
                total_lines_cap_hit = true;
                break;
            }
            report.lines_read += 1;

            let rec: Value = match serde_json::from_str(trimmed) {
                Ok(v) => v,
                Err(_) => {
                    report.invalid_json_lines += 1;
                    continue;
                }
            };

            let src = rec["src"].as_str().unwrap_or("");
            if let Some(ref want_src) = config.src_filter
                && src != want_src
            {
                continue;
            }
            report.records_matched += 1;

            let seq = rec["seq"].as_u64();
            let ts_ms = rec["ts_ms"].as_u64();
            let kind = rec["kind"].as_str().unwrap_or("");
            let name = rec["name"].as_str().unwrap_or("");

            if rec.get("v").is_none()
                || seq.is_none()
                || ts_ms.is_none()
                || src.is_empty()
                || kind.is_empty()
                || name.is_empty()
            {
                report.envelope_issues += 1;
            }

            if kind == "meta" && name == "start" {
                prev_seq_by_src.insert(src.to_owned(), seq.unwrap_or(0));
                state.reset_session(config.self_character_id);
                escape = EscapeMode::default();
                last_fly_proposal = None;
                recent_fly_ts.clear();
                if state.self_character_id.is_none() {
                    let cid = rec["payload"]["character_id"].as_u64().or_else(|| {
                        rec["payload"]["character_id"]
                            .as_str()
                            .and_then(|s| s.parse().ok())
                    });
                    if let Some(id) = cid {
                        state.self_character_id = Some(id);
                        report.detected_self_character_id = Some(id);
                    }
                }
                continue;
            }

            if let Some(s) = seq {
                if let Some(&prev) = prev_seq_by_src.get(src)
                    && s <= prev
                {
                    report.seq_regressions += 1;
                }
                prev_seq_by_src.insert(src.to_owned(), s);
            }

            if kind == "event" {
                *report.event_counts.entry(name.to_owned()).or_insert(0) += 1;
                let payload = rec.get("payload").unwrap_or(&Value::Null);
                match name {
                    "attacked_by" => {
                        if is_incoming_combat_hit(payload) {
                            state.pending_under_fire = true;
                        }
                    }
                    "locked_by" => {
                        state.pending_locked = true;
                    }
                    "cast_arrived" | "cast_landed" => {
                        if let Some(t) = ts_ms {
                            state.cast_cooldown_until_ms = t.saturating_add(20_000);
                        }
                    }
                    _ => {}
                }
                continue;
            }

            if kind != "poll" {
                continue;
            }

            *report.poll_counts.entry(name.to_owned()).or_insert(0) += 1;

            // Validate recorded outgoing RPC call arguments against catalog / core rules.
            if let Some(args) = rec.get("args")
                && let Err(msg) = validate_rpc_call(config.catalog.as_ref(), name, args)
            {
                push_bucket(
                    &mut report.recorded_catalog_violations,
                    format!("{name}: {msg}"),
                    &file_label,
                    line_no,
                    seq,
                    ts_ms,
                    format!("src={src} args={args}"),
                );
            }

            // Record any failed RPC call recorded in the log.
            let err_val = rec
                .get("error")
                .or_else(|| rec.get("err"))
                .filter(|v| !v.is_null());
            if let Some(ev) = err_val {
                let err_str = ev
                    .as_str()
                    .map(str::to_owned)
                    .unwrap_or_else(|| ev.to_string());
                let short_err = err_str.chars().take(120).collect::<String>();
                push_bucket(
                    &mut report.rpc_errors,
                    format!("{name} | {short_err}"),
                    &file_label,
                    line_no,
                    seq,
                    ts_ms,
                    format!("src={src} args={}", rec.get("args").unwrap_or(&Value::Null)),
                );
                continue;
            }

            let Some(result) = rec.get("result").filter(|v| !v.is_null()) else {
                continue;
            };

            // Audit live decoders on every successful poll reply.
            audit_decoder_reply(name, result, &file_label, line_no, seq, ts_ms, &mut report);

            match name {
                "get_character_sheet" => {
                    if state.self_character_id.is_none()
                        && let Some(cid) = result["character_id"].as_u64().or_else(|| {
                            result["character_id"]
                                .as_str()
                                .and_then(|s| s.parse().ok())
                        })
                    {
                        state.self_character_id = Some(cid);
                        report.detected_self_character_id = Some(cid);
                    }
                }
                "get_temperature" => state.temp = Some(result.clone()),
                "get_shell_status" => state.shell = Some(result.clone()),
                "get_vitals" => state.vitals = Some(result.clone()),
                "list_ships" => state.ships = Some(result.clone()),
                "get_cast_status" => state.cast_status = Some(result.clone()),
                "get_dock_status" => state.dock_status = Some(result.clone()),
                "list_abilities" => state.abilities = Some(result.clone()),
                "list_modules" => state.modules = Some(result.clone()),
                "list_cargo" => state.cargo = Some(result.clone()),
                "list_landmarks" => state.landmarks = Some(result.clone()),
                "list_nearby" => state.nearby = Some(result.clone()),
                "get_direction" => {
                    if let Some(bid) = rec["args"]["ball_id"]
                        .as_str()
                        .map(str::to_owned)
                        .or_else(|| rec["args"]["ball_id"].as_u64().map(|n| n.to_string()))
                    {
                        state.directions.insert(bid, result.clone());
                    }
                }
                "get_ship_state" => {
                    if let Some(sys) = result["solar_system_id"].as_u64() {
                        state.set_system(sys);
                    }
                    // Post-jump system-loading tick (`ball_id: null, position: null`): observe-only.
                    if result["ball_id"].is_null() && parse_vec3(&result["position"]).is_none() {
                        continue;
                    }
                    state.ship = Some(result.clone());

                    // Only evaluate an arbiter tick once the core 5 poll replies are present.
                    let (Some(ship), Some(temp), Some(shell), Some(vitals), Some(ships)) = (
                        state.ship.as_ref(),
                        state.temp.as_ref(),
                        state.shell.as_ref(),
                        state.vitals.as_ref(),
                        state.ships.as_ref(),
                    ) else {
                        continue;
                    };

                    let limits = config.overlay.tighten_limits(SafetyLimits {
                        self_character_id: state.self_character_id,
                        ..SafetyLimits::default()
                    });
                    let snap = snapshot_from_values(ship, temp, shell, vitals, ships, &limits);

                    // Verify own-character and unpiloted hull filtering on real live list_ships.
                    if let Some(self_id) = state.self_character_id {
                        let own_ball_ids: Vec<String> = ships["ships"]
                            .as_array()
                            .into_iter()
                            .flatten()
                            .filter(|s| {
                                let pid = s["pilot_id"].as_u64().or_else(|| {
                                    s["pilot_id"].as_str().and_then(|v| v.parse().ok())
                                });
                                let attacking = s["attacking_me"].as_bool().unwrap_or(false)
                                    || s["targeting_me"].as_bool().unwrap_or(false);
                                pid == Some(self_id) && !attacking
                            })
                            .filter_map(|s| {
                                s["ball_id"]
                                    .as_str()
                                    .map(str::to_owned)
                                    .or_else(|| s["ball_id"].as_u64().map(|n| n.to_string()))
                            })
                            .collect();
                        for bid in own_ball_ids {
                            if snap.all_players.iter().any(|p| p.ball_id == bid)
                                || snap.nearby_players.iter().any(|p| p.ball_id == bid)
                            {
                                push_bucket(
                                    &mut report.decoder_anomalies,
                                    "list_ships_own_hull_leaked_into_players",
                                    &file_label,
                                    line_no,
                                    seq,
                                    ts_ms,
                                    format!("own hull ball_id={bid} appeared in nearby/all_players"),
                                );
                            }
                        }
                    }
                    let unpiloted_ids: Vec<String> = ships["ships"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter(|s| {
                            !s["npc"].as_bool().unwrap_or(false)
                                && s["pilot_id"].is_null()
                                && !s["attacking_me"].as_bool().unwrap_or(false)
                                && !s["targeting_me"].as_bool().unwrap_or(false)
                        })
                        .filter_map(|s| {
                            s["ball_id"]
                                .as_str()
                                .map(str::to_owned)
                                .or_else(|| s["ball_id"].as_u64().map(|n| n.to_string()))
                        })
                        .collect();
                    for bid in unpiloted_ids {
                        if snap.all_players.iter().any(|p| p.ball_id == bid)
                            || snap.nearby_players.iter().any(|p| p.ball_id == bid)
                        {
                            push_bucket(
                                &mut report.decoder_anomalies,
                                "list_ships_unpiloted_hull_leaked",
                                &file_label,
                                line_no,
                                seq,
                                ts_ms,
                                format!("unpiloted ball_id={bid} leaked into players"),
                            );
                        }
                    }

                    // Lower baseline_hull if hull was repaired so subsequent damage is detected.
                    let base_hull = match state.baseline_hull {
                        None => {
                            state.baseline_hull = Some(snap.hull_damage);
                            snap.hull_damage
                        }
                        Some(prev) => {
                            if snap.hull_damage < prev {
                                state.baseline_hull = Some(snap.hull_damage);
                                snap.hull_damage
                            } else {
                                prev
                            }
                        }
                    };

                    let (mut ws, fitted_leap_id, fitted_miner_id, has_cast_gear) =
                        build_replay_world_state(&state, &snap, &config.overlay);
                    if state.pending_under_fire {
                        ws.threats.under_active_fire = true;
                        ws.threats.attacking_me = true;
                        state.pending_under_fire = false;
                    }
                    if state.pending_locked {
                        ws.threats.targeting_me = true;
                        state.pending_locked = false;
                    }
                    if snap.hull_damage > base_hull + 0.5 {
                        ws.threats.hull_damage_rose = true;
                    }

                    let _ = contacts.evaluate_tick(&snap, &limits, &config.overlay, &mut ws, None);
                    let chain_state = chain(&ws, &env, &cal);
                    let tick_now = ts_ms.unwrap_or(report.ticks_evaluated * 1_000);
                    report.ticks_evaluated += 1;

                    let world = ArbiterWorld {
                        tick: report.ticks_evaluated,
                        now_ms: tick_now,
                        snap,
                        ws,
                        chain_state,
                        industry: HashMap::new(),
                        cargo_counts: HashMap::new(),
                        fitted_leap_id: fitted_leap_id.clone(),
                        fitted_miner_id,
                        has_cast_gear,
                        craft_held_reason: None,
                    };

                    match escape.tick(&world, base_hull, &base_options) {
                        EscapeTick::Nominal => {
                            last_fly_proposal = None;
                        }
                        EscapeTick::Resolved { .. } => {
                            last_fly_proposal = None;
                        }
                        EscapeTick::Active {
                            proposals,
                            contact_label,
                            reason,
                            ..
                        } => {
                            *report
                                .escape_ticks_by_contact
                                .entry(contact_label.clone())
                                .or_insert(0) += 1;

                            let mut proposed_cast = false;
                            let mut proposed_sublight_fly = false;
                            let here = world.snap.position.unwrap_or(world.ws.pos);

                            for p in &proposals {
                                *report
                                    .escape_commands_proposed
                                    .entry(command_label(&p.command).to_owned())
                                    .or_insert(0) += 1;

                                for (rpc_cmd, rpc_args) in
                                    ship_command_to_wire_calls(&p.command, fitted_leap_id.as_ref())
                                {
                                    if let Err(msg) = validate_rpc_call(
                                        config.catalog.as_ref(),
                                        rpc_cmd,
                                        &rpc_args,
                                    ) {
                                        push_bucket(
                                            &mut report.emitted_catalog_violations,
                                            format!("{rpc_cmd}: {msg}"),
                                            &file_label,
                                            line_no,
                                            seq,
                                            ts_ms,
                                            format!("args={rpc_args} reason={}", p.reason),
                                        );
                                    }
                                }

                                match &p.command {
                                    ShipCommand::EscapeCast => proposed_cast = true,
                                    ShipCommand::FlyToPoint {
                                        point,
                                        activate_leap,
                                        ..
                                    } => {
                                        if !activate_leap {
                                            proposed_sublight_fly = true;
                                        }
                                        let dir_vec = sub(*point, here);
                                        let dir_len = norm(dir_vec);
                                        if dir_len > 1.0 {
                                            let unit = scale(dir_vec, 1.0 / dir_len);
                                            if let Some((prev_here, prev_target, prev_unit, prev_ts)) =
                                                last_fly_proposal
                                                && tick_now.saturating_sub(prev_ts) < 15_000
                                                && norm(sub(here, prev_here)) < 50_000.0
                                                && norm(sub(here, prev_target)) > 2_000.0
                                            {
                                                let cos_ang = dot(unit, prev_unit).clamp(-1.0, 1.0);
                                                let deg = cos_ang.acos().to_degrees();
                                                if deg > 45.0 {
                                                    push_bucket(
                                                        &mut report.behavioral_findings,
                                                        "escape_direction_flip_gt_45deg",
                                                        &file_label,
                                                        line_no,
                                                        seq,
                                                        ts_ms,
                                                        format!(
                                                            "flipped {deg:.1} deg within {} ms (contact={contact_label})",
                                                            tick_now.saturating_sub(prev_ts)
                                                        ),
                                                    );
                                                }
                                            }
                                            last_fly_proposal =
                                                Some((here, *point, unit, tick_now));
                                        }
                                        if world.snap.speed > 15.0 {
                                            recent_fly_ts.push_back(tick_now);
                                            while recent_fly_ts
                                                .front()
                                                .is_some_and(|&t| tick_now.saturating_sub(t) > 3_000)
                                            {
                                                recent_fly_ts.pop_front();
                                            }
                                            if recent_fly_ts.len() > 2 {
                                                push_bucket(
                                                    &mut report.behavioral_findings,
                                                    "escape_fly_to_spam_while_moving",
                                                    &file_label,
                                                    line_no,
                                                    seq,
                                                    ts_ms,
                                                    format!(
                                                        "{} fly_to proposals in 3s while speed={:.1} m/s",
                                                        recent_fly_ts.len(),
                                                        world.snap.speed
                                                    ),
                                                );
                                            }
                                        }
                                    }
                                    _ => {}
                                }
                            }

                            // Behavioral invariant 1: under fire with online cast gear + fuel +
                            // safe heat + not on post-cast cooldown should EscapeCast.
                            let cast_expected = !world.snap.aggressors.is_empty()
                                && world.has_cast_gear
                                && world.ws.internal_k < 800.0
                                && world.ws.fuel_kg >= 55.0
                                && tick_now >= state.cast_cooldown_until_ms;
                            if cast_expected && !proposed_cast {
                                push_bucket(
                                    &mut report.behavioral_findings,
                                    "combat_no_escape_cast_despite_gear",
                                    &file_label,
                                    line_no,
                                    seq,
                                    ts_ms,
                                    format!(
                                        "aggressors={} temp={:.1}K fuel={:.1}kg contact={contact_label} reason={reason}",
                                        world.snap.aggressors.len(),
                                        world.ws.internal_k,
                                        world.ws.fuel_kg
                                    ),
                                );
                            }

                            // Behavioral invariant 2: under fire without cast, if Leap is fitted
                            // and cap >= 40 MJ, must not crawl sublight on long escape legs.
                            if !world.snap.aggressors.is_empty()
                                && !proposed_cast
                                && proposed_sublight_fly
                                && world.fitted_leap_id.is_some()
                                && world.ws.cap_mj >= 40.0
                            {
                                push_bucket(
                                    &mut report.behavioral_findings,
                                    "combat_sublight_escape_despite_leap",
                                    &file_label,
                                    line_no,
                                    seq,
                                    ts_ms,
                                    format!(
                                        "aggressors={} cap={:.1}/{:.1}MJ contact={contact_label}",
                                        world.snap.aggressors.len(),
                                        world.ws.cap_mj,
                                        world.ws.cap_max_mj
                                    ),
                                );
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    Ok(report)
}

/// One endpoint check produced by `probe_live_wire_schema` (`gmind doctor --probe-live`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireProbeCheck {
    pub endpoint: String,
    pub status: String,
    pub detail: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unknown_keys: Vec<String>,
}

/// Summary report returned by `probe_live_wire_schema` (strictly read-only, zero writer lease).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiveWireProbeReport {
    pub ok: bool,
    pub pass_count: usize,
    pub warn_count: usize,
    pub fail_count: usize,
    pub checks: Vec<WireProbeCheck>,
}

fn unknown_object_keys(v: &Value, known: &[&str]) -> Vec<String> {
    let Some(obj) = v.as_object() else {
        return Vec::new();
    };
    let mut extra: Vec<String> = obj
        .keys()
        .filter(|k| !known.iter().any(|allowed| allowed == &k.as_str()))
        .cloned()
        .collect();
    extra.sort();
    extra
}

/// Runs a strictly read-only patch-day wire-schema compatibility probe across the key Ghost
/// Protocol telemetry endpoints (`get_ship_state`, `get_temperature`, `get_vitals`,
/// `get_shell_status`, `list_modules`, `list_abilities`, `list_ships`, `list_cast_targets`,
/// `get_cast_status`, `list_cargo`, `list_industry`) and flags missing required fields or newly
/// added/renamed keys before flying any mission.
pub async fn probe_live_wire_schema(client: &mut impl GhostClient) -> LiveWireProbeReport {
    let mut checks = Vec::new();
    let mut push = |endpoint: &str, status: &str, detail: String, unknown_keys: Vec<String>| {
        checks.push(WireProbeCheck {
            endpoint: endpoint.to_owned(),
            status: status.to_owned(),
            detail,
            unknown_keys,
        });
    };

    // 1. get_ship_state
    match client.call("get_ship_state", json!({})).await {
        Ok(v) => {
            let mut missing = Vec::new();
            if v["in_space"].as_bool().is_none() {
                missing.push("in_space");
            }
            if v["solar_system_id"].as_u64().is_none() {
                missing.push("solar_system_id");
            }
            if v["in_space"] == true && parse_vec3(&v["position"]).is_none() {
                missing.push("position");
            }
            let extra = unknown_object_keys(
                &v,
                &[
                    "ball_id",
                    "berthed",
                    "docked",
                    "fuel",
                    "fuel_capacity",
                    "hull_damage",
                    "hull_hp",
                    "in_space",
                    "position",
                    "ship_id",
                    "ship_name",
                    "ship_type",
                    "solar_system_id",
                    "solar_system_name",
                    "speed",
                    "type_id",
                    "type_name",
                    "velocity",
                ],
            );
            if !missing.is_empty() {
                push(
                    "get_ship_state",
                    "FAIL",
                    format!("missing required field(s): {}", missing.join(", ")),
                    extra,
                );
            } else if !extra.is_empty() {
                push(
                    "get_ship_state",
                    "WARN",
                    format!(
                        "ok (in_space={}, sys={}); new/unrecognized keys: {}",
                        v["in_space"],
                        v["solar_system_id"],
                        extra.join(", ")
                    ),
                    extra,
                );
            } else {
                push(
                    "get_ship_state",
                    "PASS",
                    format!("in_space={}, sys={}", v["in_space"], v["solar_system_id"]),
                    extra,
                );
            }
        }
        Err(err) => push("get_ship_state", "FAIL", format!("{err:#}"), Vec::new()),
    }

    // 2. get_temperature
    match client.call("get_temperature", json!({})).await {
        Ok(v) => {
            let ext = v["external"].as_f64();
            let int = v["internal"].as_f64();
            let ov = v["overheat_at"].as_f64();
            if ext.is_none() || int.is_none() || ov.is_none() {
                push(
                    "get_temperature",
                    "FAIL",
                    format!("missing numeric external/internal/overheat_at in {v}"),
                    Vec::new(),
                );
            } else {
                push(
                    "get_temperature",
                    "PASS",
                    format!(
                        "external={:.1} K internal={:.1} K overheat_at={:.1} K",
                        ext.unwrap_or(0.0),
                        int.unwrap_or(0.0),
                        ov.unwrap_or(0.0)
                    ),
                    Vec::new(),
                );
            }
        }
        Err(err) => push("get_temperature", "FAIL", format!("{err:#}"), Vec::new()),
    }

    // 3. get_vitals (also catches renamed shell-effect keys like `feralization`)
    match client.call("get_vitals", json!({})).await {
        Ok(v) => {
            let mut missing = Vec::new();
            if v["capacitor"].as_f64().is_none() {
                missing.push("capacitor");
            }
            if v["fuel"].as_f64().is_none() {
                missing.push("fuel");
            }
            if v["hull_damage"].as_f64().is_none() && v["hull_hp"].as_f64().is_none() {
                missing.push("hull_damage/hull_hp");
            }
            let mut unknown_effects = Vec::new();
            for eff in v["effects"].as_array().into_iter().flatten() {
                if let Some(k) = eff["key"].as_str() {
                    let lower = k.to_ascii_lowercase();
                    if !matches!(
                        lower.as_str(),
                        "heat"
                            | "overheat"
                            | "overheating"
                            | "thermal"
                            | "temporal_drift"
                            | "strain"
                            | "feralization"
                            | "corruption"
                    ) {
                        unknown_effects.push(k.to_owned());
                    }
                }
            }
            unknown_effects.sort();
            unknown_effects.dedup();
            if !missing.is_empty() {
                push(
                    "get_vitals",
                    "FAIL",
                    format!("missing required field(s): {}", missing.join(", ")),
                    unknown_effects,
                );
            } else if !unknown_effects.is_empty() {
                push(
                    "get_vitals",
                    "WARN",
                    format!(
                        "unrecognized vitals effect key(s): {}",
                        unknown_effects.join(", ")
                    ),
                    unknown_effects,
                );
            } else {
                push(
                    "get_vitals",
                    "PASS",
                    format!(
                        "cap={:.1}/{:.1} fuel={:.1} effects={}",
                        v["capacitor"].as_f64().unwrap_or(0.0),
                        v["capacitor_capacity"].as_f64().unwrap_or(0.0),
                        v["fuel"].as_f64().unwrap_or(0.0),
                        v["effects"].as_array().map_or(0, Vec::len)
                    ),
                    Vec::new(),
                );
            }
        }
        Err(err) => push("get_vitals", "FAIL", format!("{err:#}"), Vec::new()),
    }

    // 4. get_shell_status
    match client.call("get_shell_status", json!({})).await {
        Ok(v) => {
            let pts = v["shell_points"].as_f64().or_else(|| v["points"].as_f64());
            let cap = v["shell_points_cap"]
                .as_f64()
                .or_else(|| v["points_cap"].as_f64())
                .or_else(|| v["cap"].as_f64());
            if pts.is_none() || cap.is_none() {
                push(
                    "get_shell_status",
                    "FAIL",
                    format!("missing shell_points/cap in {v}"),
                    Vec::new(),
                );
            } else {
                push(
                    "get_shell_status",
                    "PASS",
                    format!(
                        "points={:.1}/{:.1}",
                        pts.unwrap_or(0.0),
                        cap.unwrap_or(0.0)
                    ),
                    Vec::new(),
                );
            }
        }
        Err(err) => push("get_shell_status", "FAIL", format!("{err:#}"), Vec::new()),
    }

    // 5. list_modules
    match client.call("list_modules", json!({})).await {
        Ok(v) => {
            if v["modules"].as_array().is_none() {
                push(
                    "list_modules",
                    "FAIL",
                    "missing `modules` array".into(),
                    Vec::new(),
                );
            } else {
                let parsed = ghost_world::wire::parse_fitted_modules(&v);
                push(
                    "list_modules",
                    "PASS",
                    format!(
                        "modules={} leap={} boosters={} cast_gear={} beam={}",
                        v["modules"].as_array().map_or(0, Vec::len),
                        parsed.has_online_leap,
                        parsed.online_boosters,
                        parsed.has_casting_gear,
                        parsed.laser_module_id.is_some()
                    ),
                    Vec::new(),
                );
            }
        }
        Err(err) => push("list_modules", "FAIL", format!("{err:#}"), Vec::new()),
    }

    // 6. list_abilities
    match client.call("list_abilities", json!({})).await {
        Ok(v) => {
            let parsed = ghost_world::wire::parse_abilities(&v);
            if v["ship_powered"].as_bool().is_none()
                && v["modules"].as_array().is_none()
                && v["abilities"].as_array().is_none()
            {
                push(
                    "list_abilities",
                    "FAIL",
                    "missing ship_powered and modules/abilities arrays".into(),
                    Vec::new(),
                );
            } else {
                push(
                    "list_abilities",
                    "PASS",
                    format!(
                        "ship_powered={:?} leap_id={}",
                        parsed.ship_powered,
                        parsed.leap_module_id.is_some()
                    ),
                    Vec::new(),
                );
            }
        }
        Err(err) => push("list_abilities", "FAIL", format!("{err:#}"), Vec::new()),
    }

    // 7. list_ships
    match client.call("list_ships", json!({})).await {
        Ok(v) => {
            if let Some(arr) = v["ships"].as_array() {
                let bad_entries = arr
                    .iter()
                    .filter(|s| {
                        (s["ball_id"].as_u64().is_none() && s["ball_id"].as_str().is_none())
                            || s["distance"].as_f64().is_none()
                    })
                    .count();
                let null_speeds = arr.iter().filter(|s| s["speed"].is_null()).count();
                if bad_entries > 0 {
                    push(
                        "list_ships",
                        "FAIL",
                        format!("{bad_entries}/{} ship entries missing ball_id or distance", arr.len()),
                        Vec::new(),
                    );
                } else {
                    push(
                        "list_ships",
                        "PASS",
                        format!("ships={} (null_speed={null_speeds})", arr.len()),
                        Vec::new(),
                    );
                }
            } else {
                push(
                    "list_ships",
                    "FAIL",
                    "missing `ships` array".into(),
                    Vec::new(),
                );
            }
        }
        Err(err) => push("list_ships", "FAIL", format!("{err:#}"), Vec::new()),
    }

    // 8. list_cast_targets
    match client.call("list_cast_targets", json!({})).await {
        Ok(v) => {
            if let Some(arr) = v["targets"].as_array() {
                let bad_ids = arr
                    .iter()
                    .filter(|t| {
                        t["target_id"].as_u64().is_none()
                            && t["target_id"]
                                .as_str()
                                .and_then(|s| s.parse::<u64>().ok())
                                .is_none()
                    })
                    .count();
                let string_ids = arr.iter().filter(|t| t["target_id"].is_string()).count();
                if bad_ids > 0 {
                    push(
                        "list_cast_targets",
                        "FAIL",
                        format!("{bad_ids}/{} entries have unparseable target_id", arr.len()),
                        Vec::new(),
                    );
                } else {
                    push(
                        "list_cast_targets",
                        "PASS",
                        format!("targets={} (string_ids={string_ids})", arr.len()),
                        Vec::new(),
                    );
                }
            } else {
                push(
                    "list_cast_targets",
                    "FAIL",
                    "missing `targets` array".into(),
                    Vec::new(),
                );
            }
        }
        Err(err) => push("list_cast_targets", "FAIL", format!("{err:#}"), Vec::new()),
    }

    // 9. get_cast_status
    match client.call("get_cast_status", json!({})).await {
        Ok(v) => {
            if let Some(parsed) = ghost_world::cast::parse_cast_status(&v) {
                push(
                    "get_cast_status",
                    "PASS",
                    format!(
                        "plotted={} charging={} aligned={:?} arrival_present={}",
                        parsed.plotted, parsed.charging, parsed.aligned, parsed.arrival_present
                    ),
                    Vec::new(),
                );
            } else {
                push(
                    "get_cast_status",
                    "FAIL",
                    "expected JSON object reply".into(),
                    Vec::new(),
                );
            }
        }
        Err(err) => push("get_cast_status", "FAIL", format!("{err:#}"), Vec::new()),
    }

    // 10. list_cargo
    match client.call("list_cargo", json!({})).await {
        Ok(v) => {
            if let Some(arr) = v["items"].as_array() {
                push(
                    "list_cargo",
                    "PASS",
                    format!("items={}", arr.len()),
                    Vec::new(),
                );
            } else {
                push(
                    "list_cargo",
                    "FAIL",
                    "missing `items` array".into(),
                    Vec::new(),
                );
            }
        }
        Err(err) => push("list_cargo", "FAIL", format!("{err:#}"), Vec::new()),
    }

    // 11. list_industry
    match client.call("list_industry", json!({})).await {
        Ok(v) => {
            if let Some(arr) = v["modules"].as_array() {
                push(
                    "list_industry",
                    "PASS",
                    format!("modules={}", arr.len()),
                    Vec::new(),
                );
            } else {
                push(
                    "list_industry",
                    "FAIL",
                    "missing `modules` array".into(),
                    Vec::new(),
                );
            }
        }
        Err(err) => push("list_industry", "FAIL", format!("{err:#}"), Vec::new()),
    }

    let pass_count = checks.iter().filter(|c| c.status == "PASS").count();
    let warn_count = checks.iter().filter(|c| c.status == "WARN").count();
    let fail_count = checks.iter().filter(|c| c.status == "FAIL").count();
    LiveWireProbeReport {
        ok: fail_count == 0,
        pass_count,
        warn_count,
        fail_count,
        checks,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn wire_replay_catches_catalog_violations_and_verifies_clean_combat_escape() {
        let dir = std::env::temp_dir().join(format!(
            "gmind_wire_replay_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let log_path = dir.join("watch.ndjson");
        let mut f = File::create(&log_path).unwrap();

        let records = vec![
            json!({"v":1,"seq":1,"ts_ms":1000,"src":"gmind-daemon","kind":"meta","name":"start","payload":{"character_id":1000001}}),
            json!({"v":1,"seq":2,"ts_ms":1001,"src":"gmind-daemon","kind":"poll","name":"list_modules","args":{},"result":{"modules":[
                {"module_id":1000000000102u64,"type_name":"Leap","online":true},
                {"module_id":1000000000103u64,"type_name":"Leap Booster","online":true},
                {"module_id":1000000000105u64,"type_name":"Torchlighter","online":true},
                {"module_id":1000000000106u64,"type_name":"Cast Torch","online":true}
            ]}}),
            json!({"v":1,"seq":3,"ts_ms":1002,"src":"gmind-daemon","kind":"poll","name":"list_abilities","args":{},"result":{"ship_powered":true,"modules":[]}}),
            json!({"v":1,"seq":4,"ts_ms":1003,"src":"gmind-daemon","kind":"poll","name":"get_temperature","args":{},"result":{"external":2.7,"internal":350.0,"overheat_at":500.0}}),
            json!({"v":1,"seq":5,"ts_ms":1004,"src":"gmind-daemon","kind":"poll","name":"get_shell_status","args":{},"result":{"shell_points":50.0,"shell_points_cap":100.0}}),
            json!({"v":1,"seq":6,"ts_ms":1005,"src":"gmind-daemon","kind":"poll","name":"get_vitals","args":{},"result":{"capacitor":250.0,"capacitor_capacity":257.0,"fuel":1200.0,"fuel_capacity":1500.0,"hull_damage":100.0,"hull_hp":2000.0}}),
            json!({"v":1,"seq":7,"ts_ms":1006,"src":"gmind-daemon","kind":"poll","name":"list_ships","args":{},"result":{"ships":[
                {"ball_id":"9000000000000000011","name":"Frail Mycena","npc":true,"distance":800.0,"speed":60.0,"attacking_me":true,"targeting_me":true},
                {"ball_id":"9000000000000000020","name":"Own Hull","npc":false,"pilot_id":1000001,"distance":2000.0,"speed":0.0,"attacking_me":false,"targeting_me":false}
            ]}}),
            json!({"v":1,"seq":8,"ts_ms":1007,"src":"gmind-daemon","kind":"poll","name":"get_cast_status","args":{},"result":{"arrival":null,"charging":false,"phase":null,"plot":null}}),
            // Deliberate invalid recorded call to verify recorded_catalog_violations triggers.
            json!({"v":1,"seq":9,"ts_ms":1008,"src":"gmind-daemon","kind":"poll","name":"get_beam_state","args":{},"error":"invalid_params"}),
            json!({"v":1,"seq":10,"ts_ms":1009,"src":"gmind-daemon","kind":"poll","name":"get_ship_state","args":{},"result":{"ball_id":"9000000000000000001","in_space":true,"berthed":false,"position":[10000.0,0.0,0.0],"speed":10.0,"solar_system_id":30000001}}),
        ];
        for r in records {
            writeln!(f, "{r}").unwrap();
        }
        drop(f);

        let report = replay_wire_logs(&[log_path], &WireReplayConfig::default()).unwrap();
        assert_eq!(report.ticks_evaluated, 1);
        assert_eq!(report.detected_self_character_id, Some(1000001));
        assert!(report.decoder_anomalies.is_empty(), "{:?}", report.decoder_anomalies);
        assert!(report.behavioral_findings.is_empty(), "{:?}", report.behavioral_findings);
        assert!(report.emitted_catalog_violations.is_empty());
        assert_eq!(report.recorded_catalog_violations.len(), 1);
        assert_eq!(report.rpc_errors.len(), 1);
        assert_eq!(report.escape_commands_proposed.get("EscapeCast"), Some(&1));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn live_wire_probe_passes_on_3871971_shapes_and_flags_patch_day_drift() {
        let mut ok_client = gmind_client::MockClient::new();
        ok_client.set_default(
            "get_ship_state",
            json!({"ball_id":"9000000000000000001","in_space":true,"position":[1000.0,0.0,0.0],"speed":0.0,"solar_system_id":30000001}),
        );
        ok_client.set_default(
            "get_temperature",
            json!({"external":2.7,"internal":80.0,"overheat_at":500.0}),
        );
        ok_client.set_default(
            "get_vitals",
            json!({"capacitor":250.0,"capacitor_capacity":257.0,"fuel":1200.0,"hull_damage":0.0,"effects":[{"key":"feralization","name":"Corruption","grace":0.0,"armed":false,"triggered":false}]}),
        );
        ok_client.set_default(
            "get_shell_status",
            json!({"shell_points":10.0,"shell_points_cap":100.0}),
        );
        ok_client.set_default(
            "list_modules",
            json!({"modules":[{"module_id":101,"type_name":"Leap","online":true}]}),
        );
        ok_client.set_default(
            "list_abilities",
            json!({"ship_powered":true,"modules":[]}),
        );
        ok_client.set_default(
            "list_ships",
            json!({"ships":[{"ball_id":"9000000000000000010","distance":1500.0,"speed":null}]}),
        );
        ok_client.set_default(
            "list_cast_targets",
            json!({"targets":[{"kind":"site","name":"D.XVB.M81","target_id":60006246,"distance":1.0e11},{"kind":"site","name":"Cluster","target_id":"9000000000000000074","distance":2.0e11}]}),
        );
        ok_client.set_default(
            "get_cast_status",
            json!({"arrival":null,"charging":false,"phase":null,"plot":null}),
        );
        ok_client.set_default("list_cargo", json!({"items":[]}));
        ok_client.set_default("list_industry", json!({"modules":[]}));

        let report = probe_live_wire_schema(&mut ok_client).await;
        assert!(report.ok, "{report:?}");
        assert_eq!(report.fail_count, 0);
        assert_eq!(report.warn_count, 0);
        assert_eq!(report.pass_count, 11);

        // Simulate patch-day schema drift: renamed effect key + missing external temp + bad modules.
        ok_client.set_default("get_temperature", json!({"internal":80.0}));
        ok_client.set_default(
            "get_vitals",
            json!({"capacitor":250.0,"fuel":1200.0,"hull_damage":0.0,"effects":[{"key":"void_rot","grace":0.2}]}),
        );
        ok_client.set_default("list_modules", json!({"fitted":[]}));
        let drifted = probe_live_wire_schema(&mut ok_client).await;
        assert!(!drifted.ok);
        assert_eq!(drifted.fail_count, 2);
        assert_eq!(drifted.warn_count, 1);
        assert!(drifted
            .checks
            .iter()
            .any(|c| c.endpoint == "get_vitals" && c.unknown_keys == vec!["void_rot"]));
    }
}

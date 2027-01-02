//! Unified safety and runtime least-privilege gate at the `GhostClient` boundary.
//!
//! Wraps mission step execution so every outgoing RPC is checked against:
//! 1. An unconditional block on wallet-spending commands (`WALLET_COMMANDS`).
//! 2. The active mission's declared `allow.scopes` (runtime least privilege).
//! 3. A latched supervisor-owned cut state driven by `ghost_world::safety_filter::chain`,
//!    control-file/stack stop requests (via an mtime-cached `StackManifestCache`), and urgent
//!    Pipe 1 combat signals so swallowed `let _ = client.call(...)` cleanup lines cannot mask a cut.


pub use gmind_spec::stack_file::StackManifestCache;

use crate::exec::escape::{Interrupted, break_off, combat_signal, stop_asked};
use crate::overlay::LocalOverlay;
use crate::resolve::{add, is_star_object, norm, object_ball_id, parse_vec3, scale, sub};
use crate::runner::RunOptions;
use crate::safety::{SafetyLimits, SafetySnapshot, SafetyVerdict, evaluate_preflight};
use anyhow::{Result, anyhow, bail};
use ghost_world::Atlas;
use ghost_world::safety_filter::{
    ChainState, EXTREME_HEAT_EXTERNAL_K, RiskEnvelope, SafetyCalibration, SafetyContact, chain,
};
use ghost_world::shapes::{Vec3, normalize};
use ghost_world::thermal::{is_sunlight, star_external_temp_k};
use gmind_client::{GhostClient, KeptGuard, WALLET_COMMANDS, scope_of};
use serde_json::{Value, json};
use std::collections::HashSet;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

/// Distance (m) around a star's centre refused unconditionally as a direct star destination even
/// before frostline calibration.
pub const STAR_CENTRE_REFUSAL_M: f64 = 1_000.0;

/// Distance tolerance (m) below which a post-jump position matching the pre-jump system position
/// is treated as stale telemetry from the previous solar system.
pub const STALE_SYS_POS_TOLERANCE_M: f64 = 1_000.0;

/// Per-system star geometry, star IDs, and radiative frostline used to reject star targets and
/// predict worst-case arrival temperature for casts and flights.
#[derive(Debug, Clone, Default)]
pub struct SystemStarThermal {
    pub stars: Vec<Vec3>,
    pub star_ids: HashSet<String>,
    pub frostline_m: Option<f64>,
    /// Per-star `(star_pos, frostline_m)` pairs for arbitrary 1..N sun systems from `Atlas::calibrated_suns`.
    pub star_frostlines_m: Vec<(Vec3, f64)>,
}

impl SystemStarThermal {
    /// Seeds stars and frostline(s) from the loaded local `Atlas` for `solar_system_id`.
    pub fn from_atlas(atlas: Option<&Atlas>, solar_system_id: u64) -> Self {
        let mut out = Self::default();
        if let Some(sys) = atlas.and_then(|a| a.system(solar_system_id)) {
            out.stars.extend(sys.stars.iter().copied());
            for lm in &sys.landmarks {
                let kind = lm.kind.trim().to_ascii_lowercase();
                if matches!(kind.as_str(), "sun" | "star" | "stellar_object")
                    && !out
                        .stars
                        .iter()
                        .any(|&s| norm(sub(s, lm.position)) <= STAR_CENTRE_REFUSAL_M)
                {
                    out.stars.push(lm.position);
                }
            }
            if let Some(calibrated) = sys.calibrated_suns() {
                out.star_frostlines_m = calibrated;
            }
            if out.stars.len() <= 1 {
                out.frostline_m = sys.frostline_m.filter(|f| f.is_finite() && *f > 0.0);
            }
        }
        out
    }

    /// Merges star positions and star IDs (`ball_id` and `item_id`) from a `list_landmarks` reply.
    pub fn ingest_landmarks(&mut self, lm: &Value) {
        for entry in lm["landmarks"].as_array().into_iter().flatten() {
            if !is_star_object(entry) {
                continue;
            }
            if let Some(bid) = object_ball_id(entry)
                && !bid.is_empty()
            {
                self.star_ids.insert(bid);
            }
            if let Some(iid) = entry["item_id"]
                .as_u64()
                .map(|n| n.to_string())
                .or_else(|| entry["item_id"].as_str().map(str::to_owned))
                && !iid.is_empty()
            {
                self.star_ids.insert(iid);
            }
            if let Some(pos) = parse_vec3(&entry["position"])
                && !self
                    .stars
                    .iter()
                    .any(|&s| norm(sub(s, pos)) <= STAR_CENTRE_REFUSAL_M)
            {
                self.stars.push(pos);
            }
        }
    }

    /// Infers `frostline_m` from a single sunlit observation `(pos, external_k)` when uncalibrated
    /// in a single-sun system. Skips multi-sun systems (2+ suns require per-sun `sun_frostline_m`).
    pub fn infer_frostline_from_reading(&mut self, pos: Vec3, external_k: f64) {
        if !self.star_frostlines_m.is_empty()
            || self.frostline_m.is_some()
            || self.stars.len() > 1
            || !is_sunlight(external_k)
            || !external_k.is_finite()
            || ghost_world::thermal::is_post_landing_sentinel_temp(external_k)
        {
            return;
        }
        let suns: &[Vec3] = if self.stars.is_empty() {
            &[[0.0, 0.0, 0.0]]
        } else {
            &self.stars
        };
        let min_d = suns
            .iter()
            .map(|&s| norm(sub(pos, s)))
            .fold(f64::INFINITY, f64::min);
        if !min_d.is_finite() || min_d <= 1.0 {
            return;
        }
        let guess_m = 1.0e12;
        let light: Vec<(f64, f64, f64)> = suns
            .iter()
            .map(|&s| (guess_m, norm(sub(pos, s)).max(1.0), f64::INFINITY))
            .collect();
        let guess_k = star_external_temp_k(&light);
        if guess_k > 0.0 && guess_k.is_finite() {
            let fl = guess_m * (external_k / guess_k).powi(2);
            if fl.is_finite() && fl > 0.0 {
                self.frostline_m = Some(fl);
            }
        }
    }

    /// Returns `true` when `id` matches a known star `ball_id` or `item_id` in this system.
    pub fn is_star_id(&self, id: &str) -> bool {
        let trimmed = id.trim();
        !trimmed.is_empty() && self.star_ids.contains(trimmed)
    }

    /// Returns `true` when `pos` sits directly on a known star's centre (within
    /// `STAR_CENTRE_REFUSAL_M`).
    pub fn is_star_centre(&self, pos: Vec3) -> bool {
        self.stars
            .iter()
            .any(|&s| norm(sub(pos, s)) <= STAR_CENTRE_REFUSAL_M)
    }

    /// Worst-case sunlit external temperature (K) within `spread_m` of `pos` (moving `spread_m`
    /// closer to each star, clamped to 1 m). Uses per-sun `star_frostlines_m` for arbitrary 1..N
    /// sun systems, falling back to scalar `frostline_m` only for single-sun systems.
    pub fn worst_case_sunlit_k(&self, pos: Vec3, spread_m: f64) -> Option<f64> {
        let s = spread_m.max(0.0);
        if !self.star_frostlines_m.is_empty() {
            let light: Vec<(f64, f64, f64)> = self
                .star_frostlines_m
                .iter()
                .map(|&(star, fl)| {
                    let d = (norm(sub(pos, star)) - s).max(1.0);
                    (fl, d, f64::INFINITY)
                })
                .collect();
            return Some(star_external_temp_k(&light));
        }
        if self.stars.len() > 1 {
            return None;
        }
        let frostline_m = self.frostline_m.filter(|f| f.is_finite() && *f > 0.0)?;
        let suns: &[Vec3] = if self.stars.is_empty() {
            &[[0.0, 0.0, 0.0]]
        } else {
            &self.stars
        };
        let light: Vec<(f64, f64, f64)> = suns
            .iter()
            .map(|&star| {
                let d = (norm(sub(pos, star)) - s).max(1.0);
                (frostline_m, d, f64::INFINITY)
            })
            .collect();
        Some(star_external_temp_k(&light))
    }
}

/// Parses a Kelvin temperature (such as `"73 K"` or `"1,246.6 K"`) from a `get_map_info` reply for
/// a celestial (`item_id != 0`), checking `header`, `chips`, and `properties`.
pub fn parse_map_info_local_temp_k(info: &Value) -> Option<f64> {
    fn parse_k_str(raw: &str) -> Option<f64> {
        let trimmed = raw.trim();
        let num_part = trimmed
            .strip_suffix(" K")
            .or_else(|| trimmed.strip_suffix("K"))?
            .trim()
            .replace(',', "");
        let k = num_part.parse::<f64>().ok()?;
        (k.is_finite() && k > 3.5 && k < 50_000.0).then_some(k)
    }

    // Prefer an explicitly labeled "Local Temperature" / "Temperature" chip first.
    for arr_key in ["header", "chips", "properties"] {
        if let Some(arr) = info[arr_key].as_array() {
            for chip in arr {
                let label = chip["label"]
                    .as_str()
                    .or_else(|| chip["caption"].as_str())
                    .or_else(|| chip["name"].as_str())
                    .or_else(|| chip["key"].as_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if label.contains("temp")
                    && let Some(val) = chip["text"]
                        .as_str()
                        .or_else(|| chip["value"].as_str())
                        .and_then(parse_k_str)
                        .or_else(|| {
                            chip["value"]
                                .as_f64()
                                .filter(|k| k.is_finite() && *k > 3.5 && *k < 50_000.0)
                        })
                {
                    return Some(val);
                }
            }
        }
    }
    // Fallback: any chip text ending in " K" (e.g. header chips with empty caption).
    for arr_key in ["header", "chips"] {
        if let Some(arr) = info[arr_key].as_array() {
            for chip in arr {
                if let Some(val) = chip["text"]
                    .as_str()
                    .or_else(|| chip.as_str())
                    .and_then(parse_k_str)
                {
                    return Some(val);
                }
            }
        }
    }
    None
}

/// Resolves star positions, star IDs, and `frostline_m` for `solar_system_id`:
/// 1. Loaded local `Atlas` / `landmarks.json` (`frostline_m` + `stars`).
/// 2. Live `list_landmarks({})` for star positions & IDs.
/// 3. Single-reading sunlit inference from `(here, current_external_k)` when currently sunlit.
/// 4. When still uncalibrated and `probe_map_temp` is true (e.g. first visit while in shade),
///    queries `get_map_info` for one non-star celestial with a known landmark position and
///    calibrates `frostline_m` from its `Local Temperature` chip.
pub async fn resolve_system_star_thermal(
    client: &mut impl GhostClient,
    solar_system_id: u64,
    atlas: Option<&Atlas>,
    here: Option<Vec3>,
    current_external_k: f64,
    probe_map_temp: bool,
) -> SystemStarThermal {
    let mut thermal = SystemStarThermal::from_atlas(atlas, solar_system_id);
    let mut landmark_entries: Vec<Value> = Vec::new();
    if let Ok(lm) = client.call("list_landmarks", json!({})).await {
        thermal.ingest_landmarks(&lm);
        if let Some(arr) = lm["landmarks"].as_array() {
            landmark_entries = arr.clone();
        }
    }
    if let Some(pos) = here {
        thermal.infer_frostline_from_reading(pos, current_external_k);
    }
    if thermal.star_frostlines_m.is_empty()
        && thermal.frostline_m.is_none()
        && thermal.stars.len() <= 1
        && probe_map_temp
        && !landmark_entries.is_empty()
        && let Ok(sys_map) = client.call("get_map_info", json!({"system": ""})).await
        && let Some(cels) = sys_map["celestials"].as_array()
    {
        for cel in cels {
            if is_star_object(cel) {
                continue;
            }
            let cel_kind = cel["kind"].as_str().unwrap_or("").to_ascii_lowercase();
            if matches!(cel_kind.as_str(), "asteroid_belt" | "asteroid_belt_cluster" | "trojan") {
                continue;
            }
            let Some(cel_id) = cel["item_id"]
                .as_u64()
                .or_else(|| cel["item_id"].as_str().and_then(|s| s.parse().ok()))
                .filter(|&id| id != 0)
            else {
                continue;
            };
            let cel_name = cel["name"].as_str().unwrap_or("").trim();
            let lm_pos = landmark_entries.iter().find_map(|lm| {
                if is_star_object(lm) {
                    return None;
                }
                let id_hit = lm["item_id"]
                    .as_u64()
                    .or_else(|| lm["item_id"].as_str().and_then(|s| s.parse().ok()))
                    == Some(cel_id)
                    || object_ball_id(lm).and_then(|b| b.parse::<u64>().ok()) == Some(cel_id);
                let name_hit = !cel_name.is_empty()
                    && lm["name"]
                        .as_str()
                        .is_some_and(|n| n.trim().eq_ignore_ascii_case(cel_name));
                (id_hit || name_hit).then(|| parse_vec3(&lm["position"])).flatten()
            });
            let Some(pos) = lm_pos else {
                continue;
            };
            let Ok(cel_info) = client
                .call("get_map_info", json!({"system": "", "item_id": cel_id}))
                .await
            else {
                continue;
            };
            if let Some(local_k) = parse_map_info_local_temp_k(&cel_info) {
                // Local Temperature is the radiative space temperature at this celestial's orbit.
                let suns: &[Vec3] = if thermal.stars.is_empty() {
                    &[[0.0, 0.0, 0.0]]
                } else {
                    &thermal.stars
                };
                let min_d = suns
                    .iter()
                    .map(|&s| norm(sub(pos, s)))
                    .fold(f64::INFINITY, f64::min);
                if min_d.is_finite() && min_d > STAR_CENTRE_REFUSAL_M {
                    let guess_m = 1.0e12;
                    let light: Vec<(f64, f64, f64)> = suns
                        .iter()
                        .map(|&s| (guess_m, norm(sub(pos, s)).max(1.0), f64::INFINITY))
                        .collect();
                    let guess_k = star_external_temp_k(&light);
                    if guess_k > 0.0 && guess_k.is_finite() {
                        let fl = guess_m * (local_k / guess_k).powi(2);
                        if fl.is_finite() && fl > 0.0 {
                            thermal.frostline_m = Some(fl);
                            break;
                        }
                    }
                }
            }
        }
    }
    thermal
}

/// Checks whether a movement endpoint `dest` (with optional `spread_m` for casts) is forbidden
/// because it lands on a star or in extreme star heat (`> EXTREME_HEAT_EXTERNAL_K`).
///
/// Escapes (`is_fleeing == true`) from a ship already in extreme star heat are allowed when `dest`
/// is strictly cooler than `here` (moving away from the star toward survivable space).
pub fn check_destination_star_and_heat(
    thermal: &SystemStarThermal,
    here: Option<Vec3>,
    dest: Vec3,
    spread_m: f64,
    is_fleeing: bool,
    context: &str,
) -> Result<Option<f64>> {
    if thermal.is_star_centre(dest) {
        bail!("{context} refused: destination is a star");
    }
    let Some(pred_k) = thermal.worst_case_sunlit_k(dest, spread_m) else {
        return Ok(None);
    };
    if pred_k > EXTREME_HEAT_EXTERNAL_K {
        let escaping_cooler = is_fleeing
            && here
                .and_then(|h| thermal.worst_case_sunlit_k(h, 0.0))
                .is_some_and(|here_k| here_k > EXTREME_HEAT_EXTERNAL_K && pred_k < here_k - 1.0);
        if !escaping_cooler {
            bail!(
                "{context} refused: destination is in extreme star heat ({pred_k:.0} K > {EXTREME_HEAT_EXTERNAL_K:.0} K)"
            );
        }
    }
    Ok(Some(pred_k))
}

/// Commands that only halt or disarm an active actuator and can never widen mission authority.
/// Intentionally excludes `deactivate_module` because lowering the Displacement Shield uses
/// `deactivate_module` and must always require `ship` scope and respect latched cuts.
fn is_neutralizing_call(command: &str, arguments: &Value) -> bool {
    matches!(
        command,
        "stop" | "stop_mining" | "stop_weapon" | "cast_abort" | "cancel_docking"
    ) || (command == "set_module_online" && arguments["online"] == false)
}




/// Reason latched by `GuardedClient` once a step is cut off for stop or danger.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CutReason {
    Stopped(String),
    Safety(String),
}

impl CutReason {
    pub fn into_error(self) -> anyhow::Error {
        match self {
            Self::Stopped(msg) => anyhow!("{msg}"),
            Self::Safety(msg) => Interrupted::new(msg).into(),
        }
    }
}

/// Passively observed spatial/star state inside `GuardedClient` so every outgoing movement RPC
/// enforces star-target and extreme-star-heat safety without disturbing mock call queues.
#[derive(Debug, Default)]
struct MovementGateState {
    solar_system_id: u64,
    position: Option<Vec3>,
    stale_sys_pos: Option<(u64, Vec3)>,
    external_k: Option<f64>,
    thermal: SystemStarThermal,
    suns_queried: bool,
    plotted_dest: Option<(Vec3, f64)>,
}

/// Shared runtime policy enforced on a `GuardedClient` and every `beside()` connection it opens.
#[derive(Clone)]
struct GatePolicy {
    allowed_scopes: Option<Arc<HashSet<String>>>,
    cut: Arc<Mutex<Option<CutReason>>>,
    options: RunOptions,
    cast_committed: Arc<Mutex<bool>>,
    defer_combat_signal: bool,
    movement: Arc<Mutex<MovementGateState>>,
}

impl GatePolicy {
    fn check_scope(&self, command: &str, arguments: &Value) -> Result<()> {
        if WALLET_COMMANDS.contains(&command) {
            bail!(
                "runtime scope gate refused wallet command \"{command}\": no mission may sign or spend from the wallet"
            );
        }
        let Some(allowed) = &self.allowed_scopes else {
            return Ok(());
        };
        if is_neutralizing_call(command, arguments) {
            return Ok(());
        }
        let needed = scope_of(command).unwrap_or("unknown");
        if needed == "observe" || allowed.contains(needed) {
            return Ok(());
        }
        let mut sorted: Vec<&str> = allowed.iter().map(String::as_str).collect();
        sorted.sort_unstable();
        bail!(
            "runtime scope gate refused \"{command}\" (needs scope \"{needed}\", mission allows: {})",
            sorted.join(", ")
        );
    }

    fn latched(&self) -> Option<CutReason> {
        self.cut.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }

    fn latch(&self, reason: CutReason) {
        let mut guard = self.cut.lock().unwrap_or_else(PoisonError::into_inner);
        if guard.is_none() {
            *guard = Some(reason);
        }
    }

    fn is_cast_committed(&self) -> bool {
        *self.cast_committed.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn set_cast_committed(&self, committed: bool) {
        *self.cast_committed.lock().unwrap_or_else(PoisonError::into_inner) = committed;
    }

    fn observe_reply(&self, command: &str, arguments: &Value, reply: &Value) {
        let mut mv = self.movement.lock().unwrap_or_else(PoisonError::into_inner);
        match command {
            "get_ship_state" => {
                let mut switched = false;
                if let Some(sys) = reply["solar_system_id"].as_u64()
                    && sys != 0
                    && sys != mv.solar_system_id
                {
                    let prev_sys = mv.solar_system_id;
                    let prev_pos = mv.position;
                    mv.solar_system_id = sys;
                    mv.thermal = SystemStarThermal::from_atlas(self.options.atlas.as_ref(), sys);
                    mv.suns_queried = false;
                    mv.plotted_dest = None;
                    mv.external_k = None;
                    mv.position = None;
                    mv.stale_sys_pos = prev_pos.filter(|_| prev_sys != 0).map(|p| (sys, p));
                    switched = true;
                }
                if let Some(pos) = parse_vec3(&reply["position"]) {
                    let is_stale = mv.stale_sys_pos.is_some_and(|(stale_sys, stale_pos)| {
                        stale_sys == mv.solar_system_id
                            && norm(sub(pos, stale_pos)) < STALE_SYS_POS_TOLERANCE_M
                    });
                    if is_stale {
                        return;
                    }
                    if !switched {
                        mv.stale_sys_pos = None;
                    }
                    mv.position = Some(pos);
                    if let Some(ext) = mv.external_k {
                        mv.thermal.infer_frostline_from_reading(pos, ext);
                    }
                }
            }
            "get_temperature" => {
                if let Some(ext) = reply["external"].as_f64().filter(|k| k.is_finite()) {
                    mv.external_k = Some(ext);
                    if let Some(pos) = mv.position {
                        mv.thermal.infer_frostline_from_reading(pos, ext);
                    }
                }
            }
            "list_landmarks" => {
                mv.thermal.ingest_landmarks(reply);
                let queried_suns = match arguments["kind"].as_str().map(str::trim) {
                    None | Some("") => true,
                    Some(k) => matches!(
                        k.to_ascii_lowercase().as_str(),
                        "sun" | "star" | "stellar_object"
                    ),
                };
                if queried_suns && reply["landmarks"].as_array().is_some() {
                    mv.suns_queried = true;
                }
            }
            "cast_plot" => {
                if let (Some(here), Some(dir), Some(dist)) = (
                    mv.position,
                    parse_vec3(&reply["plot"]["direction"]).and_then(normalize),
                    reply["plot"]["quote"]["distance"]
                        .as_f64()
                        .filter(|d| d.is_finite() && *d > 0.0),
                ) {
                    let spread = reply["plot"]["quote"]["landing_spread"]
                        .as_f64()
                        .unwrap_or(0.0);
                    mv.plotted_dest = Some((add(here, scale(dir, dist)), spread));
                }
            }
            "cast_abort" => {
                mv.plotted_dest = None;
            }
            _ => {}
        }
    }

    fn needs_star_lookup(&self, command: &str, arguments: &Value) -> bool {
        if !matches!(
            command,
            "fly_to"
                | "approach"
                | "orbit"
                | "keep_at_range"
                | "warp_to"
                | "dock"
                | "jump"
                | "cast_plot"
                | "deploy_cast"
                | "cast_commit"
        ) {
            return false;
        }
        let mv = self.movement.lock().unwrap_or_else(PoisonError::into_inner);
        if mv.suns_queried {
            return false;
        }
        let has_obj_id = extract_nonzero_id(arguments, "ball_id").is_some()
            || extract_nonzero_id(arguments, "target_id").is_some();
        let has_coords = extract_xyz(arguments).is_some() || mv.plotted_dest.is_some();
        has_obj_id || has_coords
    }

    fn check_movement(&self, command: &str, arguments: &Value) -> Result<()> {
        if !matches!(
            command,
            "fly_to"
                | "approach"
                | "orbit"
                | "keep_at_range"
                | "warp_to"
                | "dock"
                | "jump"
                | "cast_plot"
                | "deploy_cast"
                | "cast_commit"
        ) {
            return Ok(());
        }
        let mv = self.movement.lock().unwrap_or_else(PoisonError::into_inner);
        // 1. Refuse any object target ID known to be a star.
        for key in ["ball_id", "target_id"] {
            if let Some(id) = extract_nonzero_id(arguments, key) {
                if mv.thermal.is_star_id(&id) {
                    bail!("movement gate refused {command}: {key} {id} is a star");
                }
                if matches!(command, "cast_plot" | "deploy_cast")
                    && mv.solar_system_id != 0
                    && id.parse::<u64>().ok() == Some(mv.solar_system_id)
                {
                    bail!(
                        "movement gate refused {command}: target_id {id} is the current solar system"
                    );
                }
            }
        }
        // 2. Refuse any coordinate endpoint (or plotted cast destination on cast_commit) that sits
        //    on a star or in extreme star heat (> 800 K), keeping escapes toward cooler space open.
        if let Some(dest) = extract_xyz(arguments) {
            let allow_star_here = command == "fly_to"
                && mv.position
                    .is_some_and(|h| mv.thermal.is_star_centre(h));
            if !allow_star_here {
                check_destination_star_and_heat(
                    &mv.thermal,
                    mv.position,
                    dest,
                    0.0,
                    self.options.is_fleeing,
                    &format!("movement gate ({command})"),
                )?;
            }
        } else if command == "cast_commit"
            && let Some((dest, spread)) = mv.plotted_dest
        {
            check_destination_star_and_heat(
                &mv.thermal,
                mv.position,
                dest,
                spread,
                self.options.is_fleeing,
                "movement gate (cast_commit)",
            )?;
        }
        Ok(())
    }

    /// Checks whether control-file/stack stop or an urgent Pipe 1 combat event requires cutting
    /// this step before issuing a non-observe command.
    fn pending_cut(&self, command: &str, arguments: &Value) -> Option<CutReason> {
        if is_neutralizing_call(command, arguments) || scope_of(command) == Some("observe") {
            return None;
        }
        if let Some(reason) = stop_asked(&self.options) {
            return Some(CutReason::Stopped(format!("step stopped cleanly: {reason}")));
        }
        if !self.defer_combat_signal
            && !self.is_cast_committed()
            && !self.options.escape_overridden()
            && !self.options.stranger_escape_suppressed()
            && !self.options.policy_defers_combat_signal
            && let Some(reason) = combat_signal(&self.options, &self.options.limits)
        {
            return Some(CutReason::Safety(format!("aborted at client gate: {reason}")));
        }
        None
    }
}

/// Single-authority safety and runtime-scope gate wrapping a `GhostClient` for one mission step.
pub struct GuardedClient<'a, G: GhostClient> {
    inner: &'a mut G,
    policy: GatePolicy,
}

/// Owned sibling connection created by `GuardedClient::beside`, inheriting the same runtime scope
/// ceiling and latched cut handle.
pub struct GuardedBeside<G: GhostClient> {
    inner: G,
    policy: GatePolicy,
}

impl<'a, G: GhostClient> GuardedClient<'a, G> {
    pub fn new(inner: &'a mut G, options: &RunOptions, defer_combat_signal: bool) -> Self {
        let allowed_scopes = (!options.allowed_scopes.is_empty())
            .then(|| Arc::new(options.allowed_scopes.iter().cloned().collect()));
        Self {
            inner,
            policy: GatePolicy {
                allowed_scopes,
                cut: Arc::default(),
                options: options.clone(),
                cast_committed: Arc::default(),
                defer_combat_signal,
                movement: Arc::default(),
            },
        }
    }

    /// Returns the supervisor-owned latched cut reason, if the gate cut this step.
    pub fn cut_reason(&self) -> Option<CutReason> {
        self.policy.latched()
    }
}

fn extract_nonzero_id(arguments: &Value, key: &str) -> Option<String> {
    let val = arguments.get(key)?;
    if let Some(n) = val.as_u64() {
        return (n != 0).then(|| n.to_string());
    }
    val.as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "0")
        .map(str::to_owned)
}

fn extract_xyz(arguments: &Value) -> Option<Vec3> {
    let x = arguments.get("x")?.as_f64()?;
    let y = arguments.get("y")?.as_f64()?;
    let z = arguments.get("z")?.as_f64()?;
    (x.is_finite() && y.is_finite() && z.is_finite()).then_some([x, y, z])
}

async fn guarded_call<G: GhostClient>(
    inner: &mut G,
    policy: &GatePolicy,
    command: &str,
    arguments: Value,
) -> Result<Value> {
    let neutral = is_neutralizing_call(command, &arguments);
    if !neutral && let Some(cut) = policy.latched() {
        return Err(cut.into_error());
    }
    policy.check_scope(command, &arguments)?;
    if let Some(cut) = policy.pending_cut(command, &arguments) {
        let _ = inner.call("stop", json!({})).await;
        policy.latch(cut.clone());
        return Err(cut.into_error());
    }
    if policy.needs_star_lookup(command, &arguments) {
        let sun_query = json!({"kind": "sun"});
        if let Ok(lm) = inner.call("list_landmarks", sun_query.clone()).await {
            policy.observe_reply("list_landmarks", &sun_query, &lm);
        }
    }
    if let Err(err) = policy.check_movement(command, &arguments) {
        if command == "cast_commit" {
            let _ = inner.call("cast_abort", json!({})).await;
            policy.observe_reply("cast_abort", &Value::Null, &Value::Null);
        }
        return Err(err);
    }
    let res = inner.call(command, arguments.clone()).await;
    if let Ok(ref val) = res {
        policy.observe_reply(command, &arguments, val);
        if command == "cast_commit" {
            policy.set_cast_committed(true);
        } else if command == "cast_abort" {
            policy.set_cast_committed(false);
        }
    }
    res
}

async fn guarded_call_batch<G: GhostClient>(
    inner: &mut G,
    policy: &GatePolicy,
    calls: &[(&str, Value)],
) -> Result<Vec<Result<Value>>> {
    if let Some(cut) = policy.latched() {
        return Err(cut.into_error());
    }
    for (command, arguments) in calls {
        policy.check_scope(command, arguments)?;
        if policy.needs_star_lookup(command, arguments) {
            let sun_query = json!({"kind": "sun"});
            if let Ok(lm) = inner.call("list_landmarks", sun_query.clone()).await {
                policy.observe_reply("list_landmarks", &sun_query, &lm);
            }
        }
        policy.check_movement(command, arguments)?;
    }
    let results = inner.call_batch(calls).await?;
    for ((command, arguments), res) in calls.iter().zip(&results) {
        if let Ok(val) = res {
            policy.observe_reply(command, arguments, val);
        }
    }
    Ok(results)
}

async fn guarded_wait_event<G: GhostClient>(
    inner: &mut G,
    policy: &GatePolicy,
    names: &[&str],
    timeout: Duration,
) -> Result<Option<Value>> {
    if let Some(cut) = policy.latched() {
        return Err(cut.into_error());
    }
    let event = inner.wait_event(names, timeout).await?;
    if event.as_ref().is_some_and(|ev| ev["event"] == "cast_arrived") {
        policy.set_cast_committed(false);
    }
    Ok(event)
}

impl<G: GhostClient> GhostClient for GuardedClient<'_, G> {
    type Beside = GuardedBeside<G::Beside>;

    async fn call(&mut self, command: &str, arguments: Value) -> Result<Value> {
        guarded_call(self.inner, &self.policy, command, arguments).await
    }

    async fn beside(&self) -> Result<Self::Beside> {
        if let Some(cut) = self.policy.latched() {
            return Err(cut.into_error());
        }
        Ok(GuardedBeside {
            inner: self.inner.beside().await?,
            policy: self.policy.clone(),
        })
    }

    fn holds_lease(&self) -> bool {
        self.inner.holds_lease()
    }

    async fn try_claim(&mut self, controller_id: &str, ttl_seconds: u32) -> Result<Value> {
        self.inner.try_claim(controller_id, ttl_seconds).await
    }

    async fn release(&mut self) -> Result<()> {
        self.inner.release().await
    }

    async fn wait_event(&mut self, names: &[&str], timeout: Duration) -> Result<Option<Value>> {
        guarded_wait_event(self.inner, &self.policy, names, timeout).await
    }

    async fn call_batch(&mut self, calls: &[(&str, Value)]) -> Result<Vec<Result<Value>>> {
        guarded_call_batch(self.inner, &self.policy, calls).await
    }

    fn log_change(&mut self, name: &str, key: &str, payload: Value) {
        self.inner.log_change(name, key, payload);
    }

    fn kept(&mut self) -> Option<KeptGuard<'_>> {
        self.inner.kept()
    }

    fn since_landing(&self) -> Option<Duration> {
        self.inner.since_landing()
    }

    fn recent_events(&self, name: &str, within: Duration) -> Option<Vec<Value>> {
        self.inner.recent_events(name, within)
    }

    fn set_harmless(&self, ships: HashSet<String>) {
        self.inner.set_harmless(ships);
    }

    fn is_in_front(&self) -> Option<bool> {
        self.inner.is_in_front()
    }
}

impl<G: GhostClient> GhostClient for GuardedBeside<G> {
    type Beside = GuardedBeside<G::Beside>;

    async fn call(&mut self, command: &str, arguments: Value) -> Result<Value> {
        guarded_call(&mut self.inner, &self.policy, command, arguments).await
    }

    async fn beside(&self) -> Result<Self::Beside> {
        if let Some(cut) = self.policy.latched() {
            return Err(cut.into_error());
        }
        Ok(GuardedBeside {
            inner: self.inner.beside().await?,
            policy: self.policy.clone(),
        })
    }

    fn holds_lease(&self) -> bool {
        self.inner.holds_lease()
    }

    async fn try_claim(&mut self, controller_id: &str, ttl_seconds: u32) -> Result<Value> {
        self.inner.try_claim(controller_id, ttl_seconds).await
    }

    async fn release(&mut self) -> Result<()> {
        self.inner.release().await
    }

    async fn wait_event(&mut self, names: &[&str], timeout: Duration) -> Result<Option<Value>> {
        guarded_wait_event(&mut self.inner, &self.policy, names, timeout).await
    }

    async fn call_batch(&mut self, calls: &[(&str, Value)]) -> Result<Vec<Result<Value>>> {
        guarded_call_batch(&mut self.inner, &self.policy, calls).await
    }

    fn log_change(&mut self, name: &str, key: &str, payload: Value) {
        self.inner.log_change(name, key, payload);
    }

    fn kept(&mut self) -> Option<KeptGuard<'_>> {
        self.inner.kept()
    }

    fn since_landing(&self) -> Option<Duration> {
        self.inner.since_landing()
    }

    fn recent_events(&self, name: &str, within: Duration) -> Option<Vec<Value>> {
        self.inner.recent_events(name, within)
    }

    fn set_harmless(&self, ships: HashSet<String>) {
        self.inner.set_harmless(ships);
    }

    fn is_in_front(&self) -> Option<bool> {
        self.inner.is_in_front()
    }
}

/// Evaluates step safety through one unified judge combining live snapshot checks with
/// `ghost_world::safety_filter::chain` (Contacts 1 `Heat` and 4 `StrainAndCorruption`).
pub fn evaluate_step_safety(
    snapshot: &SafetySnapshot,
    baseline_hull_damage: f64,
    limits: &SafetyLimits,
    overlay: Option<&LocalOverlay>,
    atlas: Option<&Atlas>,
) -> SafetyVerdict {
    evaluate_step_safety_with_plan(snapshot, baseline_hull_damage, limits, overlay, atlas, None)
}

/// Like [`evaluate_step_safety`], passing the active [`ghost_world::PlannedFlightPath`] into the
/// safety filter so it compares continuing on the planned path against breaking off to shade.
pub fn evaluate_step_safety_with_plan(
    snapshot: &SafetySnapshot,
    baseline_hull_damage: f64,
    limits: &SafetyLimits,
    overlay: Option<&LocalOverlay>,
    atlas: Option<&Atlas>,
    planned_flight: Option<&ghost_world::PlannedFlightPath>,
) -> SafetyVerdict {
    // Consult the shared Predictive Safety Filter chain for Contacts 1 (thermal grace / extreme
    // heat) and 4 (Rift Strain and Feral Corruption) so running steps obey the same physical
    // envelope as the daemon loop (with no fixed 450 K cutoff).
    let avoid = overlay.map(|ov| ov.avoid_zones.as_slice()).unwrap_or(&[]);
    let mut ws = snapshot.to_world_state(avoid);
    if let Some(atlas) = atlas
        && snapshot.solar_system_id != 0
    {
        atlas.populate_world_state(snapshot.solar_system_id, &mut ws);
    }
    ws.planned_flight = planned_flight.cloned();
    let cal = SafetyCalibration::default();
    let planned_path_covers_heat = planned_flight.is_some_and(|pf| {
        let live = pf.live_remaining(&ws, &cal);
        pf.within_budget(&ws, &live)
    });
    let effective_limits = if planned_path_covers_heat
        && planned_flight.is_some_and(|pf| {
            pf.max_shell_injuries > 0.0
                || (snapshot.shell_points <= pf.initial_shell_points + 0.5
                    && snapshot.shell_points < snapshot.shell_points_cap - 1.0)
        })
    {
        let mut l = limits.clone();
        l.max_shell_injuries = l
            .max_shell_injuries
            .max((snapshot.shell_points_cap - 1.0).max(0.0));
        std::borrow::Cow::Owned(l)
    } else {
        std::borrow::Cow::Borrowed(limits)
    };
    let mut reasons = match evaluate_preflight(snapshot, effective_limits.as_ref()) {
        SafetyVerdict::Safe => Vec::new(),
        SafetyVerdict::Refuse(r) => r,
    };
    if snapshot.hull_damage > baseline_hull_damage + 0.5 && !snapshot.stands_raiders {
        reasons.push(format!(
            "hull damage increased from {:.1} to {:.1}",
            baseline_hull_damage, snapshot.hull_damage
        ));
    }
    if snapshot.hit_by_another {
        reasons.push(match limits.spars_with {
            Some(_) => "hit by someone other than the ship it spars with".into(),
            None => "hit by someone who may be no raider, with other players in view".into(),
        });
    }
    let salved_heat_bypass = limits.allow_hot_salved_step
        && snapshot.internal_k < ghost_world::thermal::SHIP_CRITICAL_TEMP_K - 100.0
        && (snapshot.heat_immune || snapshot.heat_grace < ghost_world::thermal::SAFE_PEAK_GRACE);

    if !salved_heat_bypass
        && !planned_path_covers_heat
        && !snapshot.is_shaded(limits.sunlit_k)
        && !snapshot.heat_immune
        && (snapshot.heat_triggered || snapshot.heat_grace >= ghost_world::thermal::SAFE_PEAK_GRACE)
    {
        reasons.push(format!(
            "Shell heat grace {:.0}% reached {:.0}% budget at {:.1} K in sunlight",
            snapshot.heat_grace * 100.0,
            ghost_world::thermal::SAFE_PEAK_GRACE * 100.0,
            snapshot.internal_k
        ));
    }
    let envelope = RiskEnvelope {
        parked_ok: limits.parked_ok_limit.filter(|_| snapshot.danger.is_none() && !snapshot.stranded),
        ..RiskEnvelope::default()
    };
    match chain(&ws, &envelope, &SafetyCalibration::default()) {
        ChainState::Open {
            contact: SafetyContact::StrainAndCorruption,
            reason,
            ..
        } => {
            if !snapshot.corruption_immune || snapshot.strain_armed || snapshot.strain_triggered {
                reasons.push(reason);
            }
        }
        ChainState::Open {
            contact: SafetyContact::Heat,
            reason,
            ..
        } if !salved_heat_bypass && !snapshot.is_shaded(limits.sunlit_k) && reasons.is_empty() => {
            reasons.push(reason);
        }
        _ => {}
    }

    if reasons.is_empty() {
        SafetyVerdict::Safe
    } else {
        SafetyVerdict::Refuse(reasons)
    }
}

/// Returns `Some((is_clean_stop, reason))` when a manual stop or Pipe 1 combat signal is pending,
/// without stopping the ship itself (for callers such as cast alignment that must run `cast_abort`
/// before returning).
pub fn pending_signal(options: &RunOptions, limits: &SafetyLimits) -> Option<(bool, String)> {
    if let Some(reason) = stop_asked(options) {
        return Some((true, reason));
    }
    if options.escape_overridden()
        || options.stranger_escape_suppressed()
        || options.policy_defers_combat_signal
    {
        return None;
    }
    combat_signal(options, limits).map(|reason| (false, reason))
}

/// Checks for manual stop/swap/park/stack-removal or an urgent Pipe 1 combat signal.
/// Stops the ship and returns an error (`Interrupted` for combat, plain error for clean stop).
pub async fn check_signals(
    client: &mut impl GhostClient,
    options: &RunOptions,
    limits: &SafetyLimits,
    doing: &str,
    stop_on_clean: bool,
) -> Result<()> {
    if let Some(reason) = stop_asked(options) {
        if stop_on_clean {
            let _ = client.call("stop", json!({})).await;
        }
        bail!("{doing} stopped cleanly: {reason}");
    }
    if !options.escape_overridden()
        && !options.stranger_escape_suppressed()
        && !options.policy_defers_combat_signal
        && let Some(reason) = combat_signal(options, limits)
    {
        return Err(break_off(client, &format!("aborted while {doing}"), &[reason]).await);
    }
    Ok(())
}

/// Checks only for a clean stop/swap/park/stack-removal request (ignoring combat signals, e.g.
/// for `kite_drill` or `leap_bursts` which evaluate ships on their own look).
pub async fn check_stop_only(
    client: &mut impl GhostClient,
    options: &RunOptions,
    doing: &str,
) -> Result<()> {
    if let Some(reason) = stop_asked(options) {
        let _ = client.call("stop", json!({})).await;
        bail!("{doing} stopped cleanly: {reason}");
    }
    Ok(())
}

fn kept_hull_base(
    client: &mut impl GhostClient,
    snap: &SafetySnapshot,
    baseline_hull_damage: f64,
) -> Option<(f64, f64)> {
    let since_landing = client.since_landing();
    let kept = client.kept()?;
    let saved = kept.hull_base.as_ref()?;
    let same_ship = saved.ship_ball_id == snap.ship_ball_id && saved.solar_system_id == snap.solar_system_id;
    let since_landing = since_landing.is_none_or(|since| saved.at.elapsed() <= since);
    let same_or_higher =
        (saved.step_baseline - baseline_hull_damage).abs() <= 1e-6 || baseline_hull_damage <= saved.base_hull;
    (same_ship && since_landing && same_or_higher).then_some((saved.base_hull, saved.last_hull))
}

/// Returns the effective hull-damage baseline including any damage already stood from harmless
/// raiders during the current step (excluding spars), tracked through `hull_base` so repairs
/// lower the baseline and cannot hide a subsequent unlisted hit.
pub fn stood_baseline(
    client: &mut impl GhostClient,
    snap: &SafetySnapshot,
    baseline_hull_damage: f64,
    limits: &SafetyLimits,
) -> f64 {
    if limits.spars_with.is_some() {
        return baseline_hull_damage;
    }
    let mut state =
        kept_hull_base(client, snap, baseline_hull_damage).or(Some((baseline_hull_damage, baseline_hull_damage)));
    crate::safety::hull_base(&mut state, snap.hull_damage, false)
}

/// Unified live-step safety check combining `evaluate_step_safety`, per-ship `hull_base`
/// absorption for stood harmless-raider damage, and deferred Pipe 1 combat signal checks.
/// Returns `Err(reasons)` when unsafe so callers with custom teardown (stopping a mining beam,
/// releasing a Leap, or aborting a cast) can clean up before calling `break_off`.
pub fn check_step_snapshot<G: GhostClient>(
    client: &mut G,
    snap: &SafetySnapshot,
    baseline_hull_damage: f64,
    limits: &SafetyLimits,
    options: &RunOptions,
) -> std::result::Result<(), Vec<String>> {
    if let Some(reason) = options.evaluate_live_policy(snap) {
        return Err(vec![reason]);
    }
    if options.escape_overridden() {
        return Ok(());
    }
    let suppress_stranger = options.stranger_escape_suppressed();
    let suppressed_stranger_snap = suppress_stranger.then(|| {
        let mut calm = snap.clone();
        calm.aggressors.retain(|a| a.npc);
        calm.all_players.clear();
        calm.nearby_players.clear();
        calm.stronger.clear();
        calm.hit_by_another = false;
        calm.danger = None;
        calm
    });
    let snap = suppressed_stranger_snap.as_ref().unwrap_or(snap);
    let effective_baseline_input = if suppress_stranger {
        snap.hull_damage
    } else {
        baseline_hull_damage
    };
    let use_hull_base = limits.spars_with.is_none();
    let mut state = if use_hull_base {
        kept_hull_base(client, snap, effective_baseline_input)
            .or(Some((effective_baseline_input, effective_baseline_input)))
    } else {
        None
    };
    let effective_baseline = if use_hull_base {
        crate::safety::hull_base(&mut state, snap.hull_damage, false)
    } else {
        effective_baseline_input
    };
    let save_hull_base = |client: &mut G, state: Option<(f64, f64)>| {
        if use_hull_base
            && let Some((base_hull, last_hull)) = state
            && let Some(mut kept) = client.kept()
        {
            kept.hull_base = Some(gmind_client::StoodHullBase {
                ship_ball_id: snap.ship_ball_id.clone(),
                solar_system_id: snap.solar_system_id,
                step_baseline: baseline_hull_damage,
                base_hull,
                last_hull,
                at: tokio::time::Instant::now(),
            });
        }
    };
    if let Some(graze) = crate::friends::harmless_tribe_graze(snap, effective_baseline, limits) {
        let tribe_ids: HashSet<&str> = snap
            .aggressors
            .iter()
            .filter(|s| s.tribe_member)
            .map(|s| s.ball_id.as_str())
            .collect();
        let tribe_names: HashSet<&str> = snap
            .aggressors
            .iter()
            .filter(|s| s.tribe_member && !s.name.is_empty())
            .map(|s| s.name.as_str())
            .collect();
        let confirmed = !snap.aggressors.is_empty();
        let hits_ok = crate::friends::hits_are_tribe_only(client, snap, &tribe_names);
        let signals_ok = options
            .signals
            .as_ref()
            .is_none_or(|sig| sig.forget_tribe_graze(&tribe_ids, &tribe_names, confirmed));
        if hits_ok && signals_ok {
            options.log_decision("friendly_fire_graze", graze.to_json());
            let mut calm = snap.clone();
            calm.aggressors.clear();
            calm.hit_by_another = false;
            calm.all_players.retain(|p| !p.tribe_member);
            let planned = options.planned_flight.lock().ok().and_then(|pf| pf.clone());
            if let SafetyVerdict::Refuse(reasons) = evaluate_step_safety_with_plan(
                &calm,
                snap.hull_damage,
                limits,
                Some(&options.overlay),
                options.atlas.as_ref(),
                planned.as_ref(),
            ) {
                save_hull_base(client, state);
                return Err(reasons);
            }
            // Keep pre-graze `base_hull` intact so sustained tribe fire crossing 5% escalates.
            save_hull_base(client, state);
            return Ok(());
        }
    }
    let planned = options.planned_flight.lock().ok().and_then(|pf| pf.clone());
    if let SafetyVerdict::Refuse(reasons) = evaluate_step_safety_with_plan(
        snap,
        effective_baseline,
        limits,
        Some(&options.overlay),
        options.atlas.as_ref(),
        planned.as_ref(),
    ) {
        save_hull_base(client, state);
        return Err(reasons);
    }
    if use_hull_base
        && !suppress_stranger
        && let Some(signals) = &options.signals
    {
        if !snap.stands_raiders {
            if let Some(reason) =
                combat_signal(options, &SafetyLimits { stands_raiders: false, ..limits.clone() })
            {
                save_hull_base(client, state);
                return Err(vec![reason]);
            }
        } else {
            let kept_raiders: Vec<String> = client
                .kept()
                .map(|kept| {
                    kept.ships
                        .values()
                        .filter(|ship| ship["npc"] == true)
                        .filter_map(|ship| ship["type_name"].as_str().map(str::to_owned))
                        .collect()
                })
                .unwrap_or_default();
            let raiders: std::collections::HashSet<&str> = snap
                .npcs
                .iter()
                .map(|npc| npc.type_name.as_str())
                .chain(kept_raiders.iter().map(String::as_str))
                .collect();
            let stood_npc_ids: std::collections::HashSet<&str> = snap
                .npcs
                .iter()
                .filter(|npc| !limits.is_left(npc))
                .map(|npc| npc.ball_id.as_str())
                .collect();
            if let Some(reason) = signals.check_and_forget_stood_raiders(
                &raiders,
                &stood_npc_ids,
                !snap.all_players.is_empty(),
            ) {
                save_hull_base(client, state);
                return Err(vec![reason.into()]);
            }
        }
    }
    if use_hull_base {
        crate::safety::hull_base(&mut state, snap.hull_damage, snap.stands_raiders);
        save_hull_base(client, state);
    }
    Ok(())
}

/// Evaluates `snap` through the unified safety judge and breaks off (stopping the ship and
/// returning `Interrupted`) when unsafe.
pub async fn verify_snapshot(
    client: &mut impl GhostClient,
    snap: &SafetySnapshot,
    baseline_hull_damage: f64,
    limits: &SafetyLimits,
    options: &RunOptions,
    label: &str,
) -> Result<()> {
    if let Err(reasons) = check_step_snapshot(client, snap, baseline_hull_damage, limits, options) {
        return Err(break_off(client, label, &reasons).await);
    }
    Ok(())
}


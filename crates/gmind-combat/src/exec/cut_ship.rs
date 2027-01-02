//! The `cut_ship` step: locks a target ship, aims at it, and holds beam weapons until the first
//! new piece appears, the target is destroyed, or hull reaches `least_hull`.
//!
//! Releases every held trigger (`stop_weapon`) on every exit path, including cancellation and
//! daemon shutdown.

use crate::exec::ExecContext;
use crate::exec::shield;
use crate::overlay::PilotThreatTier;
use crate::resolve::{ball_id_json_value, object_ball_id, parse_vec3, resolve_target};
use crate::safety::character_id;
use crate::step::{CutUntil, ModuleTarget, Target};
use anyhow::{Result, bail};
use ghost_world::shapes::{dot, norm, normalize, scale, sub};
use gmind_client::GhostClient;
use gmind_spec::ballistics::why_held_up;
use gmind_spec::escape::stop_asked;
use gmind_spec::run_options::is_beam_weapon_name;
use serde_json::{Value, json};
use std::collections::HashSet;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::time::Instant;

/// Default minimum hull fraction when `until` is `"piece"` and `least_hull` is omitted.
/// Pieces detach below 10% hull; keeping a 5% floor avoids destroying the hull on a retry.
pub const DEFAULT_PIECE_LEAST_HULL: f64 = 0.05;

/// Maximum consecutive `list_targets` polls without a hull reading while `least_hull` applies.
const MAX_UNKNOWN_HULL_POLLS: u32 = 5;

/// Maximum consecutive `poll_interval` polls without hull damage before giving up.
const MAX_NO_DAMAGE_POLLS: u32 = 5;

/// Tracks measured damage rate, shortest damaging burst, and no-damage burst backoff.
#[derive(Default)]
struct BurstTracker {
    total_damage: f64,
    total_firing_s: f64,
    next_burst: Option<Duration>,
    min_damage_burst: Option<Duration>,
    worst_damage_per_burst: f64,
    no_damage_polls: u32,
    burst_started: Option<Instant>,
}

impl BurstTracker {
    fn record_damage(&mut self, damage: f64, elapsed: Duration) {
        let elapsed_s = elapsed.as_secs_f64();
        if elapsed_s > 0.0 {
            self.total_damage += damage;
            self.total_firing_s += elapsed_s;
        }
        self.next_burst = None;
        self.no_damage_polls = 0;
        match self.min_damage_burst {
            None => {
                self.min_damage_burst = Some(elapsed);
                self.worst_damage_per_burst = damage;
            }
            Some(best) if elapsed < best => {
                self.min_damage_burst = Some(elapsed);
                if best <= elapsed.saturating_mul(2) {
                    self.worst_damage_per_burst = self.worst_damage_per_burst.max(damage);
                } else {
                    self.worst_damage_per_burst = damage;
                }
            }
            Some(best) if elapsed <= best.saturating_mul(2) => {
                self.worst_damage_per_burst = self.worst_damage_per_burst.max(damage);
            }
            Some(_) => {}
        }
    }

    fn record_no_damage_short(&mut self, elapsed: Duration, poll_interval: Duration) {
        let base = match self.next_burst {
            Some(prev) => prev.max(elapsed),
            None => elapsed,
        };
        let next = if base.is_zero() {
            Duration::from_millis(1)
        } else {
            base.saturating_mul(2)
        };
        self.next_burst = Some(next.min(poll_interval));
    }

    fn record_no_damage_poll(&mut self) -> bool {
        self.no_damage_polls += 1;
        self.no_damage_polls >= MAX_NO_DAMAGE_POLLS
    }

    fn next_wait(
        &self,
        least_hull: Option<f64>,
        hull_now: Option<f64>,
        poll_interval: Duration,
    ) -> (Duration, bool) {
        let Some((floor, curr)) = least_hull.zip(hull_now) else {
            return (poll_interval, false);
        };
        let derived = if self.total_damage > 0.0 && self.total_firing_s > 0.0 {
            let dps = self.total_damage / self.total_firing_s;
            let remaining = (curr - floor).max(0.0);
            let est_s = remaining / dps;
            let est = Duration::from_secs_f64((est_s * 0.5).max(0.0));
            match (self.next_burst, self.min_damage_burst) {
                (Some(b), Some(m)) => est.max(b).max(m),
                (Some(b), None) => est.max(b),
                (None, Some(m)) => est.max(m),
                (None, None) => est,
            }
        } else {
            self.next_burst.unwrap_or(Duration::ZERO)
        };
        if derived < poll_interval {
            (derived, true)
        } else {
            (poll_interval, false)
        }
    }

    fn would_reach_floor(&self, floor: f64, hull: f64) -> bool {
        self.min_damage_burst.is_some() && hull - self.worst_damage_per_burst <= floor
    }
}

/// Parameters for executing a `cut_ship` step.
#[derive(Debug, Clone)]
pub struct CutShipParams {
    pub target: Target,
    pub until: CutUntil,
    pub weapons: Option<Vec<ModuleTarget>>,
    pub least_hull: Option<f64>,
    pub allow_piloted: bool,
    pub allow_friend: bool,
}

/// Guards held weapon triggers so any exit or async cancellation queues `stop_weapon` cleanup.
struct TriggerGuard {
    held: Vec<Value>,
    pending: Arc<Mutex<Vec<Value>>>,
}

impl TriggerGuard {
    fn new(pending: Arc<Mutex<Vec<Value>>>) -> Self {
        Self { held: Vec::new(), pending }
    }

    fn hold(&mut self, module_id: Value) {
        if !self.held.contains(&module_id) {
            self.held.push(module_id);
        }
    }

    fn is_held(&self, module_id: &Value) -> bool {
        self.held.contains(module_id)
    }

    fn any_held(&self) -> bool {
        !self.held.is_empty()
    }

    async fn release_one(&mut self, client: &mut impl GhostClient, module_id: &Value) {
        if let Some(pos) = self.held.iter().position(|id| id == module_id)
            && client
                .call("stop_weapon", json!({"module_id": module_id}))
                .await
                .is_ok()
        {
            self.held.remove(pos);
        }
    }

    async fn release_all(&mut self, client: &mut impl GhostClient) {
        let mut remaining = Vec::new();
        for id in std::mem::take(&mut self.held) {
            if client
                .call("stop_weapon", json!({"module_id": &id}))
                .await
                .is_err()
            {
                remaining.push(id);
            }
        }
        self.held = remaining;
    }
}

impl Drop for TriggerGuard {
    fn drop(&mut self) {
        if self.held.is_empty() {
            return;
        }
        if let Ok(mut pending) = self.pending.lock() {
            for id in self.held.drain(..) {
                if !pending.contains(&id) {
                    pending.push(id);
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
struct BeamSlot {
    module_id: Value,
    name: String,
    last_aim: Option<[f64; 3]>,
}

fn entry_has_pilot(entry: &Value) -> bool {
    let has_id = entry
        .get("pilot_id")
        .is_some_and(|v| !v.is_null() && v.as_u64() != Some(0));
    let has_name = entry
        .get("pilot_name")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.trim().is_empty());
    has_id || has_name
}

fn entry_is_overlay_friend(entry: &Value, ctx: &ExecContext<'_>) -> bool {
    let names = [
        entry.get("pilot_name").and_then(Value::as_str),
        entry.get("owner_name").and_then(Value::as_str),
    ];
    for name in names.into_iter().flatten() {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            continue;
        }
        let is_friend = ctx.limits.pilot_profiles.iter().any(|profile| {
            profile.tier == PilotThreatTier::Friend && profile.name.eq_ignore_ascii_case(trimmed)
        }) || ctx.options.overlay.pilot_profiles.iter().any(|profile| {
            profile.tier == PilotThreatTier::Friend && profile.name.eq_ignore_ascii_case(trimmed)
        });
        if is_friend {
            return true;
        }
    }
    false
}

fn is_wreck_entry(entry: &Value) -> bool {
    let cat = entry.get("category_name").and_then(Value::as_str).unwrap_or("");
    let ty = entry.get("type_name").and_then(Value::as_str).unwrap_or("");
    let name = entry.get("name").and_then(Value::as_str).unwrap_or("");
    cat.to_ascii_lowercase().contains("wreck")
        || ty.to_ascii_lowercase().contains("wreck")
        || name.to_ascii_lowercase().contains("wreck")
}

fn entry_label(entry: &Value) -> String {
    for key in ["ship_name", "name", "type_name"] {
        if let Some(s) = entry.get(key).and_then(Value::as_str) {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                return trimmed.to_owned();
            }
        }
    }
    object_ball_id(entry).unwrap_or_else(|| "unknown".to_owned())
}

fn entry_owner(entry: &Value) -> String {
    if let Some(s) = entry.get("owner_name").and_then(Value::as_str) {
        let trimmed = s.trim();
        if !trimmed.is_empty() {
            return trimmed.to_owned();
        }
    }
    if let Some(id) = entry.get("owner_id").and_then(character_id).filter(|&id| id != 0) {
        return id.to_string();
    }
    if let Some(s) = entry.get("pilot_name").and_then(Value::as_str) {
        let trimmed = s.trim();
        if !trimmed.is_empty() {
            return trimmed.to_owned();
        }
    }
    "unknown".to_owned()
}

fn own_shield_is_up(abilities: &Value, ship_state: Option<&Value>) -> bool {
    if shield::is_up(abilities) {
        return true;
    }
    if shield::has_shield(abilities)
        && let Some(state) = ship_state
        && state.get("max_speed").and_then(Value::as_f64) == Some(0.0)
    {
        return true;
    }
    false
}

fn is_beam_module(module: &Value) -> bool {
    if module.get("fire_mode").and_then(Value::as_str) == Some("beam") {
        return true;
    }
    let name = module
        .get("type_name")
        .or_else(|| module.get("name"))
        .and_then(Value::as_str)
        .unwrap_or("");
    if is_beam_weapon_name(name) {
        return true;
    }
    module
        .get("abilities")
        .and_then(Value::as_array)
        .is_some_and(|abs| {
            abs.iter().any(|ab| {
                ab.get("commands")
                    .and_then(Value::as_array)
                    .is_some_and(|cmds| {
                        cmds.contains(&json!("fire_weapon")) && cmds.contains(&json!("stop_weapon"))
                    })
            })
        })
}

fn module_matches_target(module: &Value, wanted: &ModuleTarget) -> bool {
    match wanted {
        ModuleTarget::ById(id) => module.get("module_id").and_then(Value::as_u64) == Some(*id),
        ModuleTarget::ByName(name) => {
            let want = name.trim();
            ["type_name", "name"].iter().any(|k| {
                module
                    .get(*k)
                    .and_then(Value::as_str)
                    .is_some_and(|s| s.trim().eq_ignore_ascii_case(want))
            })
        }
        ModuleTarget::ByType(by) => {
            let want = by.type_name.trim();
            module
                .get("type_name")
                .and_then(Value::as_str)
                .is_some_and(|s| s.trim().eq_ignore_ascii_case(want))
        }
    }
}

fn classify_reason(reason: &str) -> &'static str {
    let lower = reason.to_ascii_lowercase();
    if lower.contains("nocharges") || lower.contains("no_charge") || lower.contains("empty") {
        "no charge"
    } else if lower.contains("notenoughenergy")
        || lower.contains("not_enough_energy")
        || lower.contains("energy")
        || lower.contains("capacitor")
    {
        "no energy"
    } else if lower.contains("toohot") || lower.contains("too_hot") || lower.contains("overheat") {
        "the beam overheated"
    } else if lower.contains("offline") {
        "the weapon is offline"
    } else if lower.contains("cooldown") {
        "the weapon is on cooldown"
    } else {
        "cannot fire"
    }
}

fn select_beam_slots(
    abilities: &Value,
    requested: Option<&[ModuleTarget]>,
) -> Result<(Vec<BeamSlot>, Vec<String>)> {
    let modules = abilities
        .get("modules")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let mut ready = Vec::new();
    let mut reasons = Vec::new();
    let mut matched_any = false;

    for module in modules {
        let wants = match requested {
            Some(list) if !list.is_empty() => list.iter().any(|w| module_matches_target(module, w)),
            _ => is_beam_module(module),
        };
        if !wants {
            continue;
        }
        matched_any = true;
        let id = module.get("module_id").cloned().unwrap_or(Value::Null);
        if id.is_null() {
            continue;
        }
        let name = module
            .get("type_name")
            .or_else(|| module.get("name"))
            .and_then(Value::as_str)
            .unwrap_or("beam")
            .to_owned();
        if let Some(why) = why_held_up(abilities, &id) {
            reasons.push(format!("{name}: {} ({why})", classify_reason(&why)));
            continue;
        }
        ready.push(BeamSlot { module_id: id, name, last_aim: None });
    }

    if !matched_any {
        bail!("no matching beam weapon fitted");
    }
    Ok((ready, reasons))
}

fn target_health(targets: &Value, target_ball_id: &str) -> (Option<f64>, Option<f64>) {
    let Some(health) = targets.get("health") else {
        return (None, None);
    };
    let entry = if let Some(obj) = health.as_object() {
        obj.get(target_ball_id)
    } else if let Some(arr) = health.as_array() {
        arr.iter().find(|item| object_ball_id(item).as_deref() == Some(target_ball_id))
    } else {
        None
    };
    let Some(entry) = entry else {
        return (None, None);
    };
    let shield = entry.get("shield").and_then(Value::as_f64);
    let hull = entry.get("hull").and_then(Value::as_f64);
    (shield, hull)
}

fn is_target_locked(targets: &Value, target_ball_id: &str) -> bool {
    targets
        .get("locked")
        .and_then(Value::as_array)
        .is_some_and(|list| list.iter().any(|v| {
            v.as_str() == Some(target_ball_id)
                || v.as_u64().map(|n| n.to_string()).as_deref() == Some(target_ball_id)
        }))
}

fn collect_ids(list: &Value, array_key: &str) -> HashSet<String> {
    list.get(array_key)
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(object_ball_id)
        .collect()
}

fn find_new_entry<'a>(
    list: &'a Value,
    array_key: &str,
    baseline: &HashSet<String>,
    self_ball: Option<&str>,
    target_ball: &str,
) -> Option<&'a Value> {
    list.get(array_key)
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .find(|entry| {
            let Some(id) = object_ball_id(entry) else {
                return false;
            };
            if id == target_ball || self_ball == Some(id.as_str()) {
                return false;
            }
            !baseline.contains(&id)
        })
}

fn find_ship_entry<'a>(ships: &'a Value, target_ball: &str) -> Option<&'a Value> {
    ships
        .get("ships")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .find(|entry| object_ball_id(entry).as_deref() == Some(target_ball))
}

async fn other_ship_on_line(
    client: &mut impl GhostClient,
    ships: &Value,
    self_ball: Option<&str>,
    target_ball: &str,
    target_dir: [f64; 3],
    target_centre_m: f64,
) -> Option<String> {
    let entries = ships.get("ships").and_then(Value::as_array)?;
    for entry in entries {
        let Some(id) = object_ball_id(entry) else {
            continue;
        };
        if id == target_ball || self_ball == Some(id.as_str()) {
            continue;
        }
        let dist = entry.get("distance").and_then(Value::as_f64).unwrap_or(f64::INFINITY);
        if dist >= target_centre_m {
            continue;
        }
        let Ok(way) = client
            .call("get_direction", json!({"ball_id": ball_id_json_value(&id)}))
            .await
        else {
            continue;
        };
        let Some(other_dir) = parse_vec3(&way["direction"]).and_then(normalize) else {
            continue;
        };
        let Some(other_centre_m) = way.get("centre_distance").and_then(Value::as_f64) else {
            continue;
        };
        if other_centre_m <= 0.0 || other_centre_m >= target_centre_m {
            continue;
        }
        let other_surface_m = way.get("distance").and_then(Value::as_f64).unwrap_or(other_centre_m);
        let other_radius_m = (other_centre_m - other_surface_m).max(0.0);
        let vec = scale(other_dir, other_centre_m);
        let proj = dot(vec, target_dir);
        if proj <= 0.0 || proj >= target_centre_m {
            continue;
        }
        let perp = norm(sub(vec, scale(target_dir, proj)));
        if perp <= other_radius_m {
            return Some(entry_label(entry));
        }
    }
    None
}

fn failure_reason_from_list(failures: &Value) -> Option<(String, Option<f64>)> {
    let arr = failures.as_array()?;
    for item in arr.iter().rev() {
        let reason = item.get("reason").and_then(Value::as_str).unwrap_or("");
        if reason.is_empty() {
            continue;
        }
        let release_in = item.get("release_in_s").and_then(Value::as_f64);
        return Some((reason.to_owned(), release_in));
    }
    None
}

async fn wait_for_beam_cool(
    client: &mut impl GhostClient,
    module_ids: &[Value],
    ctx: &ExecContext<'_>,
) -> Result<()> {
    for _ in 0..30 {
        if let Some(reason) = stop_asked(ctx.options) {
            bail!("cut_ship stopped cleanly: {reason}");
        }
        let mut max_wait_s = 0.0_f64;
        let mut any_overheated = false;
        for id in module_ids {
            let Ok(state) = client
                .call("get_beam_state", json!({"module_id": id}))
                .await
            else {
                continue;
            };
            if state.pointer("/heat/overheated") == Some(&Value::Bool(true)) {
                any_overheated = true;
                let w = state
                    .pointer("/heat/release_in_s")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0);
                max_wait_s = max_wait_s.max(w);
            }
        }
        if !any_overheated {
            return Ok(());
        }
        let wait_dur = if max_wait_s > 0.0 {
            Duration::from_secs_f64(max_wait_s).min(ctx.options.poll_interval)
        } else {
            ctx.options.poll_interval
        };
        let _ = client.wait_event(&[], wait_dur).await;
    }
    Ok(())
}

async fn check_held_beam_states(
    client: &mut impl GhostClient,
    guard: &mut TriggerGuard,
    target_ball: &str,
    target_name: &str,
    last_seq: &mut u64,
    notes: &mut Vec<String>,
) -> Result<Vec<Value>> {
    let held_snapshot: Vec<Value> = guard.held.clone();
    let mut overheated_ids = Vec::new();
    for module_id in held_snapshot {
        let Ok(state) = client
            .call(
                "get_beam_state",
                json!({"module_id": module_id, "failures_since": *last_seq}),
            )
            .await
        else {
            continue;
        };
        if let Some(seq) = state.get("last_seq").and_then(Value::as_u64) {
            *last_seq = (*last_seq).max(seq);
        }
        if state.get("hitting") != Some(&Value::Bool(false))
            && let Some(hit_id) = object_ball_id(
                &json!({"ball_id": state.get("hit_ball_id").cloned().unwrap_or(Value::Null)}),
            )
            && hit_id != "0"
            && hit_id != target_ball
        {
            guard.release_all(client).await;
            bail!(
                "stopped cutting {target_name}: the beam ended on something else than the target (hit_ball_id {hit_id})"
            );
        }
        if state.pointer("/heat/overheated") == Some(&Value::Bool(true)) {
            notes.push("the beam overheated; waiting to cool".to_owned());
            guard.release_one(client, &module_id).await;
            overheated_ids.push(module_id);
            continue;
        }
        if let Some((reason, _)) = failure_reason_from_list(&state["failures"]) {
            let kind = classify_reason(&reason);
            if kind == "the beam overheated" {
                notes.push(format!("the beam overheated ({reason}); waiting to cool"));
                guard.release_one(client, &module_id).await;
                overheated_ids.push(module_id);
            } else if kind == "no energy" {
                guard.release_all(client).await;
                bail!("stopped cutting {target_name}: no energy ({reason})");
            } else if kind == "no charge" {
                guard.release_one(client, &module_id).await;
                if !guard.any_held() {
                    bail!("stopped cutting {target_name}: no charge ({reason})");
                }
                notes.push(format!("beam stopped: no charge ({reason})"));
            }
        }
    }
    Ok(overheated_ids)
}

/// Executes `Step::CutShip`.
pub async fn execute_cut_ship(
    client: &mut impl GhostClient,
    params: &CutShipParams,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let resolved = resolve_target(client, &params.target).await?;
    let target_ball = resolved.ball_id.clone();
    let target_arg = ball_id_json_value(&target_ball);

    let ship_state = client.call("get_ship_state", json!({})).await.ok();
    let self_ball = ship_state.as_ref().and_then(object_ball_id);

    let ships = client.call("list_ships", json!({})).await.unwrap_or_default();
    let nearby = client.call("list_nearby", json!({})).await.unwrap_or_default();
    let mut baseline = collect_ids(&ships, "ships");
    baseline.extend(collect_ids(&nearby, "objects"));
    baseline.insert(target_ball.clone());
    if let Some(ref own) = self_ball {
        baseline.insert(own.clone());
    }

    let mut target_name = resolved.name.clone();
    if let Some(entry) = find_ship_entry(&ships, &target_ball) {
        if target_name.trim().is_empty() {
            target_name = entry_label(entry);
        }
        if !params.allow_piloted && entry_has_pilot(entry) {
            bail!("refusing to cut {}: target has a pilot aboard", target_name);
        }
        if !params.allow_friend && entry_is_overlay_friend(entry, ctx) {
            bail!(
                "refusing to cut {}: target is marked as a friend in the overlay",
                target_name
            );
        }
        if entry.get("shield_up") == Some(&Value::Bool(true)) {
            bail!("cannot cut {}: the target's shield is up", target_name);
        }
    }
    if target_name.trim().is_empty() {
        target_name = target_ball.clone();
    }

    let abilities = client.call("list_abilities", json!({})).await.unwrap_or_default();
    if own_shield_is_up(&abilities, ship_state.as_ref()) {
        bail!("cannot cut {}: own shield is up", target_name);
    }

    let (mut beams, unavailable) = select_beam_slots(&abilities, params.weapons.as_deref())?;
    if beams.is_empty() {
        let detail = if unavailable.is_empty() {
            "no charge".to_owned()
        } else {
            unavailable.join("; ")
        };
        bail!("cannot cut {}: {detail}", target_name);
    }

    let mut targets = client.call("list_targets", json!({})).await.unwrap_or_default();
    if !is_target_locked(&targets, &target_ball) {
        let lock_reply = client
            .call("lock_target", json!({"ball_id": target_arg}))
            .await?;
        targets = client.call("list_targets", json!({})).await.unwrap_or_default();
        if lock_reply.get("locked") != Some(&Value::Bool(true))
            || !is_target_locked(&targets, &target_ball)
        {
            for _ in 0..20 {
                if let Some(reason) = stop_asked(ctx.options) {
                    bail!("cut_ship stopped cleanly: {reason}");
                }
                let _ = client
                    .wait_event(&["target_locked"], ctx.options.poll_interval)
                    .await;
                targets = client.call("list_targets", json!({})).await.unwrap_or_default();
                if is_target_locked(&targets, &target_ball) {
                    break;
                }
            }
            if !is_target_locked(&targets, &target_ball) {
                bail!("cannot cut {target_name}: target lock did not complete");
            }
        }
    }

    let effective_least_hull = params.least_hull.or(if params.until == CutUntil::Piece {
        Some(DEFAULT_PIECE_LEAST_HULL)
    } else {
        None
    });

    let (mut init_shield, mut init_hull) = target_health(&targets, &target_ball);
    if effective_least_hull.is_some() && init_hull.is_none() {
        for _ in 0..MAX_UNKNOWN_HULL_POLLS {
            if let Some(reason) = stop_asked(ctx.options) {
                bail!("cut_ship stopped cleanly: {reason}");
            }
            let _ = client.wait_event(&[], ctx.options.poll_interval).await;
            targets = client.call("list_targets", json!({})).await.unwrap_or_default();
            (init_shield, init_hull) = target_health(&targets, &target_ball);
            if init_hull.is_some() {
                break;
            }
        }
        if init_hull.is_none() {
            bail!("cannot cut {target_name}: target hull is unknown");
        }
    }
    if init_shield.is_some_and(|s| s > 0.0) {
        bail!("cannot cut {target_name}: the target's shield is up");
    }
    if let (Some(floor), Some(hull)) = (effective_least_hull, init_hull)
        && hull <= floor
    {
        if params.until == CutUntil::Piece {
            bail!(
                "refusing to cut {target_name}: target hull ({hull:.3}) is already at or below least_hull ({floor:.3})"
            );
        }
        return Ok(json!({
            "action": "cut_ship",
            "target_ball_id": target_ball,
            "target_name": target_name,
            "outcome": "least_hull",
            "hull": hull,
            "least_hull": floor,
            "message": format!("stopped at least_hull ({hull:.3} <= {floor:.3}): no piece came off"),
        }));
    }

    let mut guard = TriggerGuard::new(Arc::clone(&ctx.options.pending_weapon_stops));
    let mut notes: Vec<String> = Vec::new();
    let mut last_hull = init_hull;
    let mut bursts = BurstTracker::default();
    let mut unknown_hull_polls: u32 = 0;
    let mut last_seq: u64 = 0;

    let outcome = loop {
        if let Some(reason) = stop_asked(ctx.options) {
            guard.release_all(client).await;
            bail!("cut_ship stopped cleanly: {reason}");
        }

        let ships_res = client.call("list_ships", json!({})).await;
        let ships = ships_res.as_ref().cloned().unwrap_or_default();
        let nearby = client.call("list_nearby", json!({})).await.unwrap_or_default();

        if params.until == CutUntil::Piece
            && let Some(new_obj) = find_new_entry(&nearby, "objects", &baseline, self_ball.as_deref(), &target_ball)
                .or_else(|| find_new_entry(&ships, "ships", &baseline, self_ball.as_deref(), &target_ball))
        {
            guard.release_all(client).await;
            let piece_id = object_ball_id(new_obj).unwrap_or_default();
            let piece_name = entry_label(new_obj);
            let owner = entry_owner(new_obj);
            let distance_m = new_obj.get("distance").and_then(Value::as_f64);
            break json!({
                "action": "cut_ship",
                "target_ball_id": target_ball,
                "target_name": target_name,
                "outcome": "piece",
                "piece_ball_id": piece_id,
                "piece_name": piece_name,
                "piece_owner": owner,
                "piece_distance_m": distance_m,
                "notes": notes,
                "message": format!(
                    "new piece {piece_name} ({piece_id}) owned by {owner} at {:.1} m",
                    distance_m.unwrap_or(0.0)
                ),
            });
        }

        let target_still_ship = find_ship_entry(&ships, &target_ball);
        let new_wreck = find_new_entry(&nearby, "objects", &baseline, self_ball.as_deref(), &target_ball)
            .filter(|e| is_wreck_entry(e));
        if (ships_res.is_ok() && target_still_ship.is_none())
            || (params.until == CutUntil::Destroyed && new_wreck.is_some())
        {
            guard.release_all(client).await;
            let wreck_info = new_wreck.map(|w| {
                json!({
                    "ball_id": object_ball_id(w),
                    "name": entry_label(w),
                    "distance_m": w.get("distance").and_then(Value::as_f64),
                })
            });
            break json!({
                "action": "cut_ship",
                "target_ball_id": target_ball,
                "target_name": target_name,
                "outcome": "destroyed",
                "wreck": wreck_info,
                "notes": notes,
                "message": format!("{target_name} destroyed"),
            });
        }

        if let Some(entry) = target_still_ship
            && entry.get("shield_up") == Some(&Value::Bool(true))
        {
            guard.release_all(client).await;
            bail!("stopped cutting {target_name}: the target's shield is up");
        }

        let abilities = client.call("list_abilities", json!({})).await.unwrap_or_default();
        let ship_state_now = client.call("get_ship_state", json!({})).await.ok();
        if own_shield_is_up(&abilities, ship_state_now.as_ref()) {
            guard.release_all(client).await;
            bail!("stopped cutting {target_name}: own shield is up");
        }

        let targets = client.call("list_targets", json!({})).await.unwrap_or_default();
        let (shield_now, hull_now) = target_health(&targets, &target_ball);
        if shield_now.is_some_and(|s| s > 0.0) {
            guard.release_all(client).await;
            bail!("stopped cutting {target_name}: the target's shield is up");
        }
        if effective_least_hull.is_some() && hull_now.is_none() {
            guard.release_all(client).await;
            bursts.burst_started = None;
            unknown_hull_polls += 1;
            if unknown_hull_polls >= MAX_UNKNOWN_HULL_POLLS {
                bail!("stopped cutting {target_name}: target hull is unknown");
            }
            let _ = client.wait_event(&[], ctx.options.poll_interval).await;
            continue;
        }
        unknown_hull_polls = 0;

        if let (Some(prev), Some(curr), Some(t0)) =
            (last_hull, hull_now, bursts.burst_started.take())
        {
            if curr < prev {
                bursts.record_damage(prev - curr, t0.elapsed());
            } else if bursts.record_no_damage_poll() {
                guard.release_all(client).await;
                bail!("stopped cutting {target_name}: the beams do nothing to the target");
            }
        }
        if let Some(curr) = hull_now {
            last_hull = Some(curr);
            if let Some(floor) = effective_least_hull
                && curr <= floor
            {
                guard.release_all(client).await;
                break json!({
                    "action": "cut_ship",
                    "target_ball_id": target_ball,
                    "target_name": target_name,
                    "outcome": "least_hull",
                    "hull": curr,
                    "least_hull": floor,
                    "notes": notes,
                    "message": format!("stopped at least_hull ({curr:.3} <= {floor:.3}): no piece came off"),
                });
            }
            if let Some(floor) = effective_least_hull
                && bursts.would_reach_floor(floor, curr)
            {
                guard.release_all(client).await;
                break json!({
                    "action": "cut_ship",
                    "target_ball_id": target_ball,
                    "target_name": target_name,
                    "outcome": "least_hull",
                    "hull": curr,
                    "least_hull": floor,
                    "notes": notes,
                    "message": format!(
                        "stopped at least_hull ({curr:.3}, next burst would drop below {floor:.3}): no piece came off"
                    ),
                });
            }
        }

        let way = client
            .call("get_direction", json!({"ball_id": target_arg}))
            .await?;
        let Some(target_dir) = parse_vec3(&way["direction"]).and_then(normalize) else {
            guard.release_all(client).await;
            bail!("cannot aim at {target_name}: no direction returned");
        };
        let target_centre_m = way
            .get("centre_distance")
            .and_then(Value::as_f64)
            .or_else(|| way.get("distance").and_then(Value::as_f64))
            .unwrap_or(f64::INFINITY);

        if let Some(blocker) = other_ship_on_line(
            client,
            &ships,
            self_ball.as_deref(),
            &target_ball,
            target_dir,
            target_centre_m,
        )
        .await
        {
            guard.release_all(client).await;
            bail!("stopped cutting {target_name}: another ship is on the line of fire ({blocker})");
        }

        let fire_t0 = Instant::now();
        let mut any_fired = false;
        let mut any_cooling = false;
        let mut last_fire_err: Option<String> = None;
        for beam in &mut beams {
            if guard.is_held(&beam.module_id) {
                any_fired = true;
                let unchanged = beam
                    .last_aim
                    .is_some_and(|prev| dot(prev, target_dir) >= 0.999_999_995);
                if !unchanged {
                    let _ = client
                        .call(
                            "aim_weapon",
                            json!({
                                "module_id": beam.module_id,
                                "x": target_dir[0],
                                "y": target_dir[1],
                                "z": target_dir[2],
                            }),
                        )
                        .await;
                    beam.last_aim = Some(target_dir);
                }
                continue;
            }
            if let Some(why) = why_held_up(&abilities, &beam.module_id) {
                let kind = classify_reason(&why);
                if kind == "the beam overheated" || kind == "the weapon is on cooldown" {
                    any_cooling = true;
                }
                last_fire_err = Some(format!("{}: {kind} ({why})", beam.name));
                continue;
            }
            match client
                .call(
                    "fire_weapon",
                    json!({
                        "module_id": beam.module_id,
                        "x": target_dir[0],
                        "y": target_dir[1],
                        "z": target_dir[2],
                    }),
                )
                .await
            {
                Ok(_) => {
                    guard.hold(beam.module_id.clone());
                    beam.last_aim = Some(target_dir);
                    any_fired = true;
                }
                Err(err) => {
                    let text = format!("{err:#}");
                    let kind = classify_reason(&text);
                    if kind == "the beam overheated" || kind == "the weapon is on cooldown" {
                        any_cooling = true;
                    }
                    last_fire_err = Some(format!("{}: {kind} ({text})", beam.name));
                }
            }
        }

        if !any_fired && !guard.any_held() {
            if any_cooling {
                notes.push("the beam overheated; waiting to cool".to_owned());
                bursts.burst_started = None;
                let ids: Vec<Value> = beams.iter().map(|b| b.module_id.clone()).collect();
                wait_for_beam_cool(client, &ids, ctx).await?;
                let _ = client.wait_event(&[], ctx.options.poll_interval).await;
                continue;
            }
            guard.release_all(client).await;
            let detail = last_fire_err.unwrap_or_else(|| "no charge".to_owned());
            bail!("cannot cut {target_name}: {detail}");
        }

        // Derive burst length from measured damage rate when approaching least_hull.
        // Before the rate is measured, start at Duration::ZERO and double after no-damage bursts.
        let (wait_dur, short_burst) =
            bursts.next_wait(effective_least_hull, hull_now, ctx.options.poll_interval);

        bursts.burst_started = Some(fire_t0);
        if let Ok(Some(ev)) = client.wait_event(&["beam_failed", "module_empty"], wait_dur).await {
            let ev_name = ev.get("event").and_then(Value::as_str).unwrap_or("");
            let payload = ev.get("payload").unwrap_or(&ev);
            if ev_name == "module_empty" {
                let empty_id = payload.get("module_id");
                if let Some(id) = empty_id {
                    guard.release_one(client, id).await;
                    if !guard.any_held() {
                        bail!("stopped cutting {target_name}: no charge (module_empty)");
                    }
                    notes.push("beam stopped: no charge (module_empty)".to_owned());
                } else {
                    guard.release_all(client).await;
                    bail!("stopped cutting {target_name}: no charge (module_empty)");
                }
                continue;
            }
            let reason = payload.get("reason").and_then(Value::as_str).unwrap_or("");
            let kind = classify_reason(reason);
            if kind == "no energy" {
                guard.release_all(client).await;
                bail!("stopped cutting {target_name}: no energy ({reason})");
            }
            if kind == "no charge" {
                guard.release_all(client).await;
                bail!("stopped cutting {target_name}: no charge ({reason})");
            }
            if kind == "the beam overheated" {
                notes.push(format!("the beam overheated ({reason}); waiting to cool"));
                bursts.burst_started = None;
                let ids: Vec<Value> = guard.held.clone();
                guard.release_all(client).await;
                wait_for_beam_cool(client, &ids, ctx).await?;
                continue;
            }
        }

        // Inspect beam state for mis-hit, overheat, energy, or charge failures (also on short bursts).
        let overheated_ids = check_held_beam_states(
            client,
            &mut guard,
            &target_ball,
            &target_name,
            &mut last_seq,
            &mut notes,
        )
        .await?;
        if !overheated_ids.is_empty() && !guard.any_held() {
            bursts.burst_started = None;
            wait_for_beam_cool(client, &overheated_ids, ctx).await?;
            continue;
        }

        if short_burst {
            guard.release_all(client).await;
            let elapsed = bursts.burst_started.take().map(|t| t.elapsed()).unwrap_or(Duration::ZERO);
            let targets_after = client.call("list_targets", json!({})).await.unwrap_or_default();
            let (_, hull_after) = target_health(&targets_after, &target_ball);
            if let (Some(prev), Some(curr)) = (last_hull, hull_after) {
                if curr < prev {
                    bursts.record_damage(prev - curr, elapsed);
                } else {
                    bursts.record_no_damage_short(elapsed, ctx.options.poll_interval);
                }
            }
            last_hull = hull_after.or(last_hull);
            if let (Some(floor), Some(curr)) = (effective_least_hull, hull_after)
                && curr <= floor
            {
                break json!({
                    "action": "cut_ship",
                    "target_ball_id": target_ball,
                    "target_name": target_name,
                    "outcome": "least_hull",
                    "hull": curr,
                    "least_hull": floor,
                    "notes": notes,
                    "message": format!("stopped at least_hull ({curr:.3} <= {floor:.3}): no piece came off"),
                });
            }
        }
    };

    guard.release_all(client).await;
    Ok(outcome)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::overlay::{LocalOverlay, PilotProfile};
    use crate::runner::RunOptions;
    use gmind_client::MockClient;

    fn beam_abilities(usable: bool, reason: &str) -> Value {
        json!({
            "modules": [{
                "module_id": 101,
                "type_name": "Cutting Laser",
                "fire_mode": "beam",
                "online": true,
                "abilities": [{
                    "commands": ["fire_weapon", "stop_weapon"],
                    "usable": usable,
                    "reason": reason,
                }],
            }]
        })
    }

    fn base_mock() -> MockClient {
        let mut client = MockClient::new();
        client.set_default(
            "get_ship_state",
            json!({"ball_id": 10, "position": [0.0, 0.0, 0.0], "max_speed": 200.0}),
        );
        client.set_default("list_landmarks", json!({"landmarks": []}));
        client.set_default(
            "list_ships",
            json!({
                "ships": [{
                    "ball_id": 20,
                    "ship_name": "Target Hull",
                    "type_name": "Test Ship",
                    "distance": 1000.0,
                    "pilot_id": null,
                    "pilot_name": null,
                    "owner_id": 999,
                    "owner_name": "Stranger",
                }]
            }),
        );
        client.set_default("list_nearby", json!({"objects": []}));
        client.set_default("list_abilities", beam_abilities(true, ""));
        client.set_default(
            "list_targets",
            json!({
                "locked": [20],
                "health": {"20": {"shield": 0.0, "armor": 0.5, "hull": 1.0}},
            }),
        );
        client.set_default(
            "get_direction",
            json!({"direction": [1.0, 0.0, 0.0], "distance": 1000.0, "centre_distance": 1050.0}),
        );
        client.set_default("fire_weapon", json!({"issued": true}));
        client.set_default("aim_weapon", json!({"ok": true}));
        client.set_default("stop_weapon", json!({"ok": true}));
        client.set_default("lock_target", json!({"locked": true}));
        client.set_default(
            "get_beam_state",
            json!({"firing": true, "hitting": true, "hit_ball_id": 20, "last_seq": 0, "failures": []}),
        );
        client
    }

    fn default_params(until: CutUntil) -> CutShipParams {
        CutShipParams {
            target: Target::ByBallId("20".to_owned()),
            until,
            weapons: None,
            least_hull: None,
            allow_piloted: false,
            allow_friend: false,
        }
    }

    #[tokio::test]
    async fn stops_at_first_new_piece_and_releases_trigger() {
        let mut client = base_mock();
        // 1: resolve_by_ball_id, 2: baseline, 3: loop tick 1 (no piece yet), 4: loop tick 2 (new piece)
        client.push_reply("list_nearby", json!({"objects": []}));
        client.push_reply("list_nearby", json!({"objects": []}));
        client.push_reply("list_nearby", json!({"objects": []}));
        client.push_reply(
            "list_nearby",
            json!({
                "objects": [{
                    "ball_id": 55,
                    "name": "Hull Piece",
                    "owner_name": "PieceOwner",
                    "distance": 420.0,
                }]
            }),
        );
        let opts = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);
        let out = execute_cut_ship(&mut client, &default_params(CutUntil::Piece), &mut ctx)
            .await
            .unwrap();
        assert_eq!(out["outcome"], "piece");
        assert_eq!(out["piece_owner"], "PieceOwner");
        assert_eq!(out["piece_distance_m"], 420.0);
        assert!(out["message"].as_str().unwrap().contains("PieceOwner"));
        assert!(client.history().iter().any(|c| c.command == "stop_weapon"));
    }

    #[tokio::test]
    async fn stops_at_least_hull_and_says_no_piece_came_off() {
        let mut client = base_mock();
        client.push_reply(
            "list_targets",
            json!({"locked": [20], "health": {"20": {"shield": 0.0, "hull": 0.8}}}),
        );
        client.push_reply(
            "list_targets",
            json!({"locked": [20], "health": {"20": {"shield": 0.0, "hull": 0.8}}}),
        );
        client.push_reply(
            "list_targets",
            json!({"locked": [20], "health": {"20": {"shield": 0.0, "hull": 0.5}}}),
        );
        client.push_reply(
            "list_targets",
            json!({"locked": [20], "health": {"20": {"shield": 0.0, "hull": 0.25}}}),
        );
        let opts = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);
        let mut params = default_params(CutUntil::Piece);
        params.least_hull = Some(0.3);
        let out = execute_cut_ship(&mut client, &params, &mut ctx).await.unwrap();
        assert_eq!(out["outcome"], "least_hull");
        assert!(out["message"].as_str().unwrap().contains("no piece came off"));
        assert!(client.history().iter().any(|c| c.command == "stop_weapon"));
    }

    #[tokio::test]
    async fn stops_at_wreck_when_until_destroyed() {
        let mut client = base_mock();
        client.push_reply(
            "list_ships",
            json!({"ships": [{"ball_id": 20, "ship_name": "Target Hull", "distance": 1000.0}]}),
        );
        client.push_reply(
            "list_ships",
            json!({"ships": [{"ball_id": 20, "ship_name": "Target Hull", "distance": 1000.0}]}),
        );
        client.push_reply("list_ships", json!({"ships": []}));
        // 1: resolve_by_ball_id, 2: baseline, 3: loop tick 1, 4: loop tick 2 (wreck appears)
        client.push_reply("list_nearby", json!({"objects": []}));
        client.push_reply("list_nearby", json!({"objects": []}));
        client.push_reply("list_nearby", json!({"objects": []}));
        client.push_reply(
            "list_nearby",
            json!({"objects": [{"ball_id": 77, "type_name": "Wreck", "distance": 980.0}]}),
        );
        let opts = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);
        let out = execute_cut_ship(&mut client, &default_params(CutUntil::Destroyed), &mut ctx)
            .await
            .unwrap();
        assert_eq!(out["outcome"], "destroyed");
        assert_eq!(out["wreck"]["ball_id"], "77");
        assert!(client.history().iter().any(|c| c.command == "stop_weapon"));
    }

    #[tokio::test]
    async fn refuses_when_own_shield_is_up() {
        let mut client = base_mock();
        client.set_default(
            "list_abilities",
            json!({
                "modules": [
                    {"module_id": 10, "type_name": "Displacement Shield", "active": true},
                    {"module_id": 101, "type_name": "Cutting Laser", "fire_mode": "beam", "abilities": [{"commands": ["fire_weapon", "stop_weapon"], "usable": true}]}
                ]
            }),
        );
        let opts = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = execute_cut_ship(&mut client, &default_params(CutUntil::Piece), &mut ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("own shield is up"), "{err}");
    }

    #[tokio::test]
    async fn refuses_when_target_shield_is_up() {
        let mut client = base_mock();
        client.set_default(
            "list_targets",
            json!({"locked": [20], "health": {"20": {"shield": 0.5, "hull": 1.0}}}),
        );
        let opts = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = execute_cut_ship(&mut client, &default_params(CutUntil::Piece), &mut ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("target's shield is up"), "{err}");
    }

    #[tokio::test]
    async fn refuses_when_no_charge() {
        let mut client = base_mock();
        client.set_default("list_abilities", beam_abilities(false, "empty"));
        let opts = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = execute_cut_ship(&mut client, &default_params(CutUntil::Piece), &mut ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("no charge"), "{err}");
    }

    #[tokio::test]
    async fn refuses_when_no_energy() {
        let mut client = base_mock();
        client.push_event("beam_failed", json!({"reason": "NotEnoughEnergy"}));
        let opts = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = execute_cut_ship(&mut client, &default_params(CutUntil::Piece), &mut ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("no energy"), "{err}");
        assert!(client.history().iter().any(|c| c.command == "stop_weapon"));
    }

    #[tokio::test]
    async fn waits_when_beam_overheated_then_finishes() {
        let mut client = base_mock();
        client.push_reply(
            "get_beam_state",
            json!({
                "firing": true,
                "hit_ball_id": 20,
                "heat": {"overheated": true, "release_in_s": 0.0},
                "last_seq": 1,
                "failures": []
            }),
        );
        // 1: resolve_by_ball_id, 2: baseline, 3: loop tick 1 (overheats), 4: loop tick 2 (new piece)
        client.push_reply("list_nearby", json!({"objects": []}));
        client.push_reply("list_nearby", json!({"objects": []}));
        client.push_reply("list_nearby", json!({"objects": []}));
        client.push_reply(
            "list_nearby",
            json!({"objects": [{"ball_id": 55, "name": "Detached", "owner_name": "Other", "distance": 100.0}]}),
        );
        let opts = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);
        let out = execute_cut_ship(&mut client, &default_params(CutUntil::Piece), &mut ctx)
            .await
            .unwrap();
        assert_eq!(out["outcome"], "piece");
        let notes = out["notes"].as_array().unwrap();
        assert!(notes.iter().any(|n| n.as_str().unwrap_or("").contains("overheated")));
        assert!(client.history().iter().any(|c| c.command == "stop_weapon"));
    }

    #[tokio::test]
    async fn refuses_when_other_ship_on_line_of_fire() {
        let mut client = base_mock();
        client.set_default(
            "list_ships",
            json!({
                "ships": [
                    {"ball_id": 20, "ship_name": "Target Hull", "distance": 1000.0},
                    {"ball_id": 30, "ship_name": "Bystander", "distance": 450.0},
                ]
            }),
        );
        // 1: resolve_by_ball_id (target 20), 2: loop aim (target 20), 3: line-of-fire check (bystander 30)
        client.push_reply(
            "get_direction",
            json!({"direction": [1.0, 0.0, 0.0], "distance": 1000.0, "centre_distance": 1050.0}),
        );
        client.push_reply(
            "get_direction",
            json!({"direction": [1.0, 0.0, 0.0], "distance": 1000.0, "centre_distance": 1050.0}),
        );
        client.push_reply(
            "get_direction",
            json!({"direction": [1.0, 0.0, 0.0], "distance": 450.0, "centre_distance": 500.0}),
        );
        let opts = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = execute_cut_ship(&mut client, &default_params(CutUntil::Piece), &mut ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("line of fire"), "{err}");
        assert!(err.contains("Bystander"), "{err}");
    }

    #[tokio::test]
    async fn stops_when_beam_hits_something_else() {
        let mut client = base_mock();
        client.set_default(
            "get_beam_state",
            json!({"firing": true, "hitting": true, "hit_ball_id": 99, "last_seq": 0, "failures": []}),
        );
        let opts = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = execute_cut_ship(&mut client, &default_params(CutUntil::Piece), &mut ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("something else than the target"), "{err}");
        assert!(err.contains("99"), "{err}");
        assert!(client.history().iter().any(|c| c.command == "stop_weapon"));
    }

    #[tokio::test]
    async fn refuses_piloted_target_unless_allowed() {
        let mut client = base_mock();
        client.set_default(
            "list_ships",
            json!({
                "ships": [{
                    "ball_id": 20,
                    "ship_name": "Target Hull",
                    "distance": 1000.0,
                    "pilot_id": 42,
                    "pilot_name": "PilotA",
                }]
            }),
        );
        let opts = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = execute_cut_ship(&mut client, &default_params(CutUntil::Piece), &mut ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("pilot aboard"), "{err}");
    }

    #[tokio::test]
    async fn refuses_overlay_friend_unless_allowed() {
        let mut client = base_mock();
        client.set_default(
            "list_ships",
            json!({
                "ships": [{
                    "ball_id": 20,
                    "ship_name": "Target Hull",
                    "distance": 1000.0,
                    "owner_name": "AllyOwner",
                }]
            }),
        );
        let mut overlay = LocalOverlay::default();
        overlay.pilot_profiles.push(PilotProfile {
            name: "AllyOwner".to_owned(),
            tier: PilotThreatTier::Friend,
            cast_ability: Default::default(),
            parked_radius_m: None,
            hours_played: None,
            notes: String::new(),
        });
        let opts = RunOptions { overlay: Arc::new(overlay), ..Default::default() };
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = execute_cut_ship(&mut client, &default_params(CutUntil::Piece), &mut ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("friend"), "{err}");
    }

    #[tokio::test]
    async fn refuses_without_firing_when_already_at_or_below_least_hull() {
        let mut client = base_mock();
        client.set_default(
            "list_targets",
            json!({"locked": [20], "health": {"20": {"shield": 0.0, "hull": 0.04}}}),
        );
        let opts = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = execute_cut_ship(&mut client, &default_params(CutUntil::Piece), &mut ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("least_hull"), "{err}");
        assert!(
            !client.history().iter().any(|c| c.command == "fire_weapon"),
            "must not fire when already at or below least_hull"
        );
    }

    #[tokio::test]
    async fn stops_when_module_empty_event_arrives() {
        let mut client = base_mock();
        client.push_event("module_empty", json!({"module_id": 101, "charge_type_id": 1}));
        let opts = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = execute_cut_ship(&mut client, &default_params(CutUntil::Piece), &mut ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("no charge"), "{err}");
        assert!(client.history().iter().any(|c| c.command == "stop_weapon"));
    }

    struct CancellingClient {
        inner: MockClient,
        fired: Arc<tokio::sync::Notify>,
    }

    impl GhostClient for CancellingClient {
        type Beside = <MockClient as GhostClient>::Beside;

        async fn beside(&self) -> Result<Self::Beside> {
            self.inner.beside().await
        }

        fn kept(&mut self) -> Option<gmind_client::KeptGuard<'_>> {
            self.inner.kept()
        }

        fn since_landing(&self) -> Option<Duration> {
            self.inner.since_landing()
        }

        fn recent_events(&self, name: &str, within: Duration) -> Option<Vec<Value>> {
            self.inner.recent_events(name, within)
        }

        fn set_harmless(&self, ball_ids: HashSet<String>) {
            self.inner.set_harmless(ball_ids)
        }

        fn is_in_front(&self) -> Option<bool> {
            self.inner.is_in_front()
        }

        async fn call(&mut self, command: &str, arguments: Value) -> Result<Value> {
            self.inner.call(command, arguments).await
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
            if self.inner.history().iter().any(|c| c.command == "fire_weapon") {
                self.fired.notify_one();
                std::future::pending::<()>().await;
            }
            self.inner.wait_event(names, timeout).await
        }
    }

    #[tokio::test]
    async fn releases_trigger_when_cancelled_mid_burst() {
        let fired = Arc::new(tokio::sync::Notify::new());
        let mut client = CancellingClient {
            inner: base_mock(),
            fired: Arc::clone(&fired),
        };
        let opts = RunOptions::default();
        {
            let mut ctx = ExecContext::new(0.0, &opts);
            let params = default_params(CutUntil::Piece);
            tokio::select! {
                _ = execute_cut_ship(&mut client, &params, &mut ctx) => {
                    panic!("execute_cut_ship should have been cancelled mid-burst");
                }
                _ = fired.notified() => {}
            }
        }
        assert!(
            client.inner.history().iter().any(|c| c.command == "fire_weapon"),
            "fire_weapon should have been issued before cancellation"
        );
        assert!(opts.has_pending_weapon_stops());
        opts.drain_pending_weapon_stops(&mut client.inner).await;
        assert!(!opts.has_pending_weapon_stops());
        assert!(
            client
                .inner
                .history()
                .iter()
                .any(|c| c.command == "stop_weapon" && c.arguments["module_id"] == 101)
        );
    }

    #[tokio::test]
    async fn refuses_without_firing_when_initial_hull_is_unknown() {
        let mut client = base_mock();
        client.set_default("list_targets", json!({"locked": [20], "health": {}}));
        let opts = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = execute_cut_ship(&mut client, &default_params(CutUntil::Piece), &mut ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("target hull is unknown"), "{err}");
        assert!(
            !client.history().iter().any(|c| c.command == "fire_weapon"),
            "must not fire when initial hull is unknown"
        );
    }

    #[tokio::test]
    async fn releases_trigger_when_hull_goes_missing_mid_cut() {
        let mut client = base_mock();
        client.set_default("list_targets", json!({"locked": [20], "health": {}}));
        // 1: before loop, 2: loop tick 1, 3: post-first-burst (tiny drop so tick 2 holds trigger),
        // 4: loop tick 2; default empty health hits tick 3 while the beam is held.
        client.push_reply(
            "list_targets",
            json!({"locked": [20], "health": {"20": {"shield": 0.0, "hull": 0.8}}}),
        );
        client.push_reply(
            "list_targets",
            json!({"locked": [20], "health": {"20": {"shield": 0.0, "hull": 0.8}}}),
        );
        client.push_reply(
            "list_targets",
            json!({"locked": [20], "health": {"20": {"shield": 0.0, "hull": 0.799999999}}}),
        );
        client.push_reply(
            "list_targets",
            json!({"locked": [20], "health": {"20": {"shield": 0.0, "hull": 0.799999999}}}),
        );
        let opts = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = execute_cut_ship(&mut client, &default_params(CutUntil::Piece), &mut ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("target hull is unknown"), "{err}");
        let hist = client.history();
        let fires: Vec<usize> = hist
            .iter()
            .enumerate()
            .filter_map(|(i, c)| (c.command == "fire_weapon").then_some(i))
            .collect();
        let stops: Vec<usize> = hist
            .iter()
            .enumerate()
            .filter_map(|(i, c)| (c.command == "stop_weapon").then_some(i))
            .collect();
        let targets: Vec<usize> = hist
            .iter()
            .enumerate()
            .filter_map(|(i, c)| (c.command == "list_targets").then_some(i))
            .collect();
        assert_eq!(fires.len(), 2, "must fire on tick 1 and tick 2, then not again");
        assert_eq!(stops.len(), 2, "must release after first burst and when hull goes missing");
        assert!(
            stops[1] > fires[1] && stops[1] > targets[4],
            "second stop_weapon must follow tick 2 fire_weapon and tick 3 empty list_targets"
        );
    }

    #[tokio::test]
    async fn releases_first_burst_before_next_look_and_stops_at_least_hull() {
        let mut client = base_mock();
        let target_ship = json!({
            "ships": [{"ball_id": 20, "ship_name": "Target Hull", "distance": 1000.0}]
        });
        // 1: baseline, 2: loop tick 1; default is wrecked (empty)
        client.set_default("list_ships", json!({"ships": []}));
        client.push_reply("list_ships", target_ship.clone());
        client.push_reply("list_ships", target_ship);
        // 1: before loop, 2: loop tick 1, 3: right after first burst; default is 0.0
        client.set_default(
            "list_targets",
            json!({"locked": [20], "health": {"20": {"shield": 0.0, "hull": 0.0}}}),
        );
        client.push_reply(
            "list_targets",
            json!({"locked": [20], "health": {"20": {"shield": 0.0, "hull": 0.08}}}),
        );
        client.push_reply(
            "list_targets",
            json!({"locked": [20], "health": {"20": {"shield": 0.0, "hull": 0.08}}}),
        );
        client.push_reply(
            "list_targets",
            json!({"locked": [20], "health": {"20": {"shield": 0.0, "hull": 0.04}}}),
        );
        let opts = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);
        let out = execute_cut_ship(&mut client, &default_params(CutUntil::Piece), &mut ctx)
            .await
            .unwrap();
        assert_eq!(out["outcome"], "least_hull");
        assert_eq!(out["hull"], 0.04);
        assert_eq!(client.wait_calls().first(), Some(&Duration::ZERO));
        let hist = client.history();
        let fire_pos = hist.iter().position(|c| c.command == "fire_weapon").unwrap();
        let stop_pos = hist.iter().position(|c| c.command == "stop_weapon").unwrap();
        let post_targets_pos = hist
            .iter()
            .rposition(|c| c.command == "list_targets")
            .unwrap();
        assert!(fire_pos < stop_pos && stop_pos < post_targets_pos);
        assert_eq!(
            hist.iter().filter(|c| c.command == "list_ships").count(),
            2,
            "must stop before the next list_ships look"
        );
    }

    struct SteppedBeamClient {
        inner: MockClient,
        hull: f64,
        step_damage: f64,
        step_interval: Duration,
        call_latency: Duration,
        firing_since: Option<Instant>,
        fire_count: usize,
        stop_count: usize,
    }

    impl SteppedBeamClient {
        fn new(hull: f64, step_damage: f64, step_interval: Duration) -> Self {
            Self {
                inner: base_mock(),
                hull,
                step_damage,
                step_interval,
                call_latency: Duration::from_millis(10),
                firing_since: None,
                fire_count: 0,
                stop_count: 0,
            }
        }

        fn apply_damage(&mut self) {
            if self.step_damage <= 0.0 {
                return;
            }
            let Some(mut since) = self.firing_since else {
                return;
            };
            let now = Instant::now();
            while now.duration_since(since) >= self.step_interval {
                self.hull = (self.hull - self.step_damage).max(0.0);
                since += self.step_interval;
            }
            self.firing_since = Some(since);
        }
    }

    impl GhostClient for SteppedBeamClient {
        type Beside = <MockClient as GhostClient>::Beside;

        async fn beside(&self) -> Result<Self::Beside> {
            self.inner.beside().await
        }

        fn kept(&mut self) -> Option<gmind_client::KeptGuard<'_>> {
            self.inner.kept()
        }

        fn since_landing(&self) -> Option<Duration> {
            self.inner.since_landing()
        }

        fn recent_events(&self, name: &str, within: Duration) -> Option<Vec<Value>> {
            self.inner.recent_events(name, within)
        }

        fn set_harmless(&self, ball_ids: HashSet<String>) {
            self.inner.set_harmless(ball_ids)
        }

        fn is_in_front(&self) -> Option<bool> {
            self.inner.is_in_front()
        }

        async fn call(&mut self, command: &str, arguments: Value) -> Result<Value> {
            match command {
                "fire_weapon" => {
                    self.fire_count += 1;
                    tokio::time::advance(self.call_latency).await;
                    if self.firing_since.is_none() {
                        self.firing_since = Some(Instant::now());
                    }
                    self.inner.call(command, arguments).await
                }
                "stop_weapon" => {
                    self.stop_count += 1;
                    self.apply_damage();
                    tokio::time::advance(self.call_latency).await;
                    self.firing_since = None;
                    self.inner.call(command, arguments).await
                }
                "get_beam_state" => {
                    tokio::time::advance(self.call_latency).await;
                    self.inner.call(command, arguments).await
                }
                "list_targets" => Ok(json!({
                    "locked": [20],
                    "health": {"20": {"shield": 0.0, "hull": self.hull}},
                })),
                _ => self.inner.call(command, arguments).await,
            }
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
            tokio::time::advance(timeout).await;
            self.apply_damage();
            self.inner.wait_event(names, timeout).await
        }
    }

    #[tokio::test(start_paused = true)]
    async fn stepped_beam_reaches_least_hull_without_going_below_in_bounded_bursts() {
        let mut client = SteppedBeamClient::new(0.4, 0.1, Duration::from_secs(1));
        let opts = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);
        let out = execute_cut_ship(&mut client, &default_params(CutUntil::Piece), &mut ctx)
            .await
            .unwrap();
        assert_eq!(out["outcome"], "least_hull");
        let hull = out["hull"].as_f64().unwrap();
        assert!(
            hull >= DEFAULT_PIECE_LEAST_HULL,
            "hull ({hull}) must not drop below least_hull ({DEFAULT_PIECE_LEAST_HULL})"
        );
        assert!(client.fire_count <= 20, "expected bounded bursts, got {}", client.fire_count);
        assert!(client.stop_count > 0, "must release weapon trigger");
    }

    #[tokio::test(start_paused = true)]
    async fn fails_when_target_takes_no_damage() {
        let mut client = SteppedBeamClient::new(0.4, 0.0, Duration::from_secs(1));
        let opts = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = execute_cut_ship(&mut client, &default_params(CutUntil::Piece), &mut ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("do nothing to the target"),
            "unexpected error: {err}"
        );
        assert!(client.fire_count <= 20, "expected bounded bursts, got {}", client.fire_count);
        assert!(client.stop_count > 0, "must release weapon trigger before failing");
    }

    #[test]
    fn jittered_faster_burst_keeps_worst_damage_for_floor_check() {
        let mut tracker = BurstTracker::default();
        tracker.record_damage(0.20, Duration::from_millis(2080));
        // Slightly faster burst with fewer damage ticks must not discard the 0.20 worst case.
        tracker.record_damage(0.10, Duration::from_millis(2040));
        assert_eq!(tracker.min_damage_burst, Some(Duration::from_millis(2040)));
        assert!((tracker.worst_damage_per_burst - 0.20).abs() < 1e-12);
        assert!(tracker.would_reach_floor(0.05, 0.20));

        // A genuinely much shorter burst (< best / 2) resets worst_damage_per_burst to its own damage.
        tracker.record_damage(0.05, Duration::from_millis(900));
        assert_eq!(tracker.min_damage_burst, Some(Duration::from_millis(900)));
        assert!((tracker.worst_damage_per_burst - 0.05).abs() < 1e-12);
        assert!(!tracker.would_reach_floor(0.05, 0.20));
    }
}

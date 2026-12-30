//! Unified safety and runtime least-privilege gate at the `GhostClient` boundary.
//!
//! Wraps mission step execution so every outgoing RPC is checked against:
//! 1. An unconditional block on wallet-spending commands (`WALLET_COMMANDS`).
//! 2. The active mission's declared `allow.scopes` (runtime least privilege).
//! 3. A latched supervisor-owned cut state driven by `ghost_world::safety_filter::chain`,
//!    control-file/stack stop requests (via an mtime-cached `StackManifestCache`), and urgent
//!    Pipe 1 combat signals so swallowed `let _ = client.call(...)` cleanup lines cannot mask a cut.

use crate::exec::escape::{Interrupted, break_off, combat_signal, stop_asked};
use crate::overlay::LocalOverlay;
use crate::runner::RunOptions;
use crate::safety::{SafetyLimits, SafetySnapshot, SafetyVerdict, evaluate_preflight};
use anyhow::{Result, anyhow, bail};
use ghost_world::Atlas;
use ghost_world::safety_filter::{
    ChainState, RiskEnvelope, SafetyCalibration, SafetyContact, chain,
};
use gmind_client::{GhostClient, KeptGuard, WALLET_COMMANDS, scope_of};
use serde_json::{Value, json};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, SystemTime};

/// Commands that only halt or disarm an active actuator and can never widen mission authority.
/// Intentionally excludes `deactivate_module` because lowering the Displacement Shield uses
/// `deactivate_module` and must always require `ship` scope and respect latched cuts.
fn is_neutralizing_call(command: &str, arguments: &Value) -> bool {
    matches!(
        command,
        "stop" | "stop_mining" | "cast_abort" | "cancel_docking"
    ) || (command == "set_module_online" && arguments["online"] == false)
}

/// Mtime-cached lookup of active mission IDs in `stack.toml` so `stop_asked` does not re-read and
/// re-parse TOML on every in-flight safety poll.
#[derive(Debug, Default)]
pub struct StackManifestCache {
    cached: Mutex<Option<CachedStack>>,
}

#[derive(Debug)]
struct CachedStack {
    path: PathBuf,
    mtime: Option<SystemTime>,
    ids: HashSet<String>,
}

impl StackManifestCache {
    /// Returns `true` when `stack_path` exists and does not contain `goal_id`, re-parsing the
    /// manifest only when its path or modification time changes.
    pub(crate) fn is_removed(&self, stack_path: &Path, goal_id: &str) -> bool {
        if !stack_path.exists() {
            return false;
        }
        let mtime = std::fs::metadata(stack_path).and_then(|meta| meta.modified()).ok();
        let mut guard = self.cached.lock().unwrap_or_else(PoisonError::into_inner);
        let fresh = guard
            .as_ref()
            .is_some_and(|c| c.path == stack_path && c.mtime.is_some() && c.mtime == mtime);
        if !fresh {
            let Ok(sf) = crate::stack::load_stack_file(stack_path) else {
                return false;
            };
            let ids = sf.missions.into_iter().map(|m| m.id).collect();
            *guard = Some(CachedStack {
                path: stack_path.to_owned(),
                mtime,
                ids,
            });
        }
        guard.as_ref().is_some_and(|c| !c.ids.contains(goal_id))
    }
}

/// Reason latched by `GuardedClient` once a step is cut off for stop or danger.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum CutReason {
    Stopped(String),
    Safety(String),
}

impl CutReason {
    pub(crate) fn into_error(self) -> anyhow::Error {
        match self {
            Self::Stopped(msg) => anyhow!("{msg}"),
            Self::Safety(msg) => Interrupted::new(msg).into(),
        }
    }
}

/// Shared runtime policy enforced on a `GuardedClient` and every `beside()` connection it opens.
#[derive(Clone)]
struct GatePolicy {
    allowed_scopes: Option<Arc<HashSet<String>>>,
    cut: Arc<Mutex<Option<CutReason>>>,
    options: RunOptions,
    cast_committed: Arc<Mutex<bool>>,
    defer_combat_signal: bool,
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
            && let Some(reason) = combat_signal(&self.options, &self.options.limits)
        {
            return Some(CutReason::Safety(format!("aborted at client gate: {reason}")));
        }
        None
    }
}

/// Single-authority safety and runtime-scope gate wrapping a `GhostClient` for one mission step.
pub(crate) struct GuardedClient<'a, G: GhostClient> {
    inner: &'a mut G,
    policy: GatePolicy,
}

/// Owned sibling connection created by `GuardedClient::beside`, inheriting the same runtime scope
/// ceiling and latched cut handle.
pub(crate) struct GuardedBeside<G: GhostClient> {
    inner: G,
    policy: GatePolicy,
}

impl<'a, G: GhostClient> GuardedClient<'a, G> {
    pub(crate) fn new(inner: &'a mut G, options: &RunOptions, defer_combat_signal: bool) -> Self {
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
            },
        }
    }

    /// Returns the supervisor-owned latched cut reason, if the gate cut this step.
    pub(crate) fn cut_reason(&self) -> Option<CutReason> {
        self.policy.latched()
    }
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
    let res = inner.call(command, arguments).await;
    if res.is_ok() {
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
    }
    inner.call_batch(calls).await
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
    let mut reasons = match evaluate_preflight(snapshot, limits) {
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
        && (snapshot.heat_immune || snapshot.heat_grace < 0.5);
    let at_overheat_margin = !salved_heat_bypass && snapshot.is_at_sunlit_overheat_margin(limits);
    if at_overheat_margin {
        reasons.push(format!(
            "internal temperature {:.1} K reached warning margin ({:.1} K below overheat {:.1} K) in sunlight",
            snapshot.internal_k, limits.overheat_margin_k, snapshot.overheat_at_k
        ));
    }

    // Consult the shared Predictive Safety Filter chain for Contacts 1 (thermal grace / extreme
    // heat) and 4 (Rift Strain and Feral Corruption) so running steps obey the same physical
    // envelope as the daemon loop.
    let avoid = overlay.map(|ov| ov.avoid_zones.as_slice()).unwrap_or(&[]);
    let mut ws = snapshot.to_world_state(avoid);
    if let Some(atlas) = atlas
        && snapshot.solar_system_id != 0
    {
        atlas.populate_world_state(snapshot.solar_system_id, &mut ws);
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
            plan: Some(_),
            reason,
        } if !salved_heat_bypass && !at_overheat_margin && !snapshot.is_shaded(limits.sunlit_k) => {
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
pub(crate) fn pending_signal(options: &RunOptions, limits: &SafetyLimits) -> Option<(bool, String)> {
    if let Some(reason) = stop_asked(options) {
        return Some((true, reason));
    }
    combat_signal(options, limits).map(|reason| (false, reason))
}

/// Checks for manual stop/swap/park/stack-removal or an urgent Pipe 1 combat signal.
/// Stops the ship and returns an error (`Interrupted` for combat, plain error for clean stop).
pub(crate) async fn check_signals(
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
    if let Some(reason) = combat_signal(options, limits) {
        return Err(break_off(client, &format!("aborted while {doing}"), &[reason]).await);
    }
    Ok(())
}

/// Checks only for a clean stop/swap/park/stack-removal request (ignoring combat signals, e.g.
/// for `kite_drill` or `leap_bursts` which evaluate ships on their own look).
pub(crate) async fn check_stop_only(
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
pub(crate) fn stood_baseline(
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
pub(crate) fn check_step_snapshot<G: GhostClient>(
    client: &mut G,
    snap: &SafetySnapshot,
    baseline_hull_damage: f64,
    limits: &SafetyLimits,
    options: &RunOptions,
) -> std::result::Result<(), Vec<String>> {
    let use_hull_base = limits.spars_with.is_none();
    let mut state = if use_hull_base {
        kept_hull_base(client, snap, baseline_hull_damage).or(Some((baseline_hull_damage, baseline_hull_damage)))
    } else {
        None
    };
    let effective_baseline = if use_hull_base {
        crate::safety::hull_base(&mut state, snap.hull_damage, false)
    } else {
        baseline_hull_damage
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
            if let SafetyVerdict::Refuse(reasons) = evaluate_step_safety(
                &calm,
                snap.hull_damage,
                limits,
                Some(&options.overlay),
                options.atlas.as_ref(),
            ) {
                save_hull_base(client, state);
                return Err(reasons);
            }
            // Keep pre-graze `base_hull` intact so sustained tribe fire crossing 5% escalates.
            save_hull_base(client, state);
            return Ok(());
        }
    }
    if let SafetyVerdict::Refuse(reasons) = evaluate_step_safety(
        snap,
        effective_baseline,
        limits,
        Some(&options.overlay),
        options.atlas.as_ref(),
    ) {
        save_hull_base(client, state);
        return Err(reasons);
    }
    if use_hull_base && let Some(signals) = &options.signals {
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
pub(crate) async fn verify_snapshot(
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

#[cfg(test)]
mod tests {
    use super::*;
    use gmind_client::MockClient;

    #[tokio::test]
    async fn guarded_client_enforces_runtime_scopes_and_blocks_wallet_rpcs() {
        let mut mock = MockClient::new();
        mock.set_default("get_ship_state", json!({"in_space": true}));
        mock.set_default("fly_to", json!({"ok": true}));
        mock.set_default("stop", json!({}));

        let options = RunOptions {
            allowed_scopes: vec!["observe".into(), "nav".into()],
            ..RunOptions::default()
        };
        let mut gate = GuardedClient::new(&mut mock, &options, false);

        // Declared observe + nav commands pass.
        assert!(gate.call("get_ship_state", json!({})).await.is_ok());
        assert!(gate.call("fly_to", json!({"ball_id": 0, "x": 1.0, "y": 0.0, "z": 0.0})).await.is_ok());
        assert!(gate.call("stop", json!({})).await.is_ok());

        // Undeclared industry, cargo, ship (including deactivate_module for Displacement Shield),
        // and combat commands are refused at runtime.
        let ind_err = gate.call("start_job", json!({})).await.unwrap_err().to_string();
        assert!(ind_err.contains("needs scope \"industry\""), "{ind_err}");
        let cargo_err = gate.call("jettison", json!({})).await.unwrap_err().to_string();
        assert!(cargo_err.contains("needs scope \"cargo\""), "{cargo_err}");
        let shield_err = gate
            .call("deactivate_module", json!({"module_id": 1}))
            .await
            .unwrap_err()
            .to_string();
        assert!(shield_err.contains("needs scope \"ship\""), "{shield_err}");

        // Wallet commands are refused even when wallet is in allowed_scopes.
        let wallet_opts = RunOptions {
            allowed_scopes: vec!["observe".into(), "wallet".into()],
            ..RunOptions::default()
        };
        let mut wallet_gate = GuardedClient::new(&mut mock, &wallet_opts, false);
        for cmd in WALLET_COMMANDS {
            let err = wallet_gate.call(cmd, json!({})).await.unwrap_err().to_string();
            assert!(err.contains("wallet command"), "{cmd}: {err}");
        }
    }

    #[tokio::test]
    async fn guarded_client_latches_cut_even_if_step_ignores_error() {
        let signals = Arc::new(crate::daemon::EventSignals::new());
        signals.ingest(&json!({"event": "locked_by", "payload": {}}), None);
        let mut mock = MockClient::new();
        mock.set_default("stop", json!({}));
        mock.set_default("fly_to", json!({}));

        let options = RunOptions {
            signals: Some(Arc::clone(&signals)),
            ..RunOptions::default()
        };
        let mut gate = GuardedClient::new(&mut mock, &options, false);
        let first = gate.call("fly_to", json!({})).await.unwrap_err();
        assert!(first.is::<Interrupted>(), "{first:#}");
        assert!(matches!(gate.cut_reason(), Some(CutReason::Safety(_))));

        // Even after clearing signals, the latched cut blocks all non-neutralizing calls
        // (including deactivate_module), while set_module_online(online=false) still disarms guns.
        signals.take_locked();
        let second = gate.call("get_ship_state", json!({})).await.unwrap_err();
        assert!(second.is::<Interrupted>(), "{second:#}");
        let deact = gate.call("deactivate_module", json!({"module_id": 1})).await.unwrap_err();
        assert!(deact.is::<Interrupted>(), "{deact:#}");
        assert_eq!(mock.history().len(), 1, "only the single neutralizing stop should reach the game");
        assert_eq!(mock.history()[0].command, "stop");
    }

    #[tokio::test(start_paused = true)]
    async fn shield_up_proceeds_under_lock_while_shield_down_requires_ship_scope() {
        use crate::exec::leap_game::{LeapGame, Shield};
        use crate::runner::execute_step;
        use crate::step::Step;

        // Raising the Displacement Shield must still succeed when locked by another ship.
        let mut game = LeapGame::new([0.0; 3], [100_000.0, 0.0, 0.0], 0.0);
        (game.sunny_k, game.shield) = (200.0, Some(Shield::down()));
        game.signals.ingest(&json!({"event": "locked_by", "payload": {}}), None);
        let opts = RunOptions {
            signals: Some(Arc::clone(&game.signals)),
            allowed_scopes: vec!["observe".into(), "ship".into()],
            ..RunOptions::default()
        };
        let raised = execute_step(&mut game, &Step::Shield { up: true, beside_parked: None }, 0.0, &opts).await;
        assert!(raised.is_ok() && game.is_shielded(), "{raised:?}");

        // Lowering the shield without `ship` scope is refused at the runtime scope gate.
        let no_ship = RunOptions {
            allowed_scopes: vec!["observe".into(), "nav".into()],
            ..RunOptions::default()
        };
        let err = execute_step(&mut game, &Step::Shield { up: false, beside_parked: None }, 0.0, &no_ship)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("needs scope \"ship\""), "{err}");
        assert!(game.is_shielded(), "shield must remain up when ship scope is absent");
    }

    #[tokio::test(start_paused = true)]
    async fn latched_cut_releases_active_leap_via_stop_without_deactivate_module() {
        use crate::exec::leap_game::{LEAP_ID, LeapGame};

        let mut game = LeapGame::new([0.0; 3], [100_000.0, 0.0, 0.0], 0.0);
        game.sunny_k = 200.0;
        game.call("activate_module", json!({"module_id": LEAP_ID})).await.unwrap();
        assert!(game.leaping());

        game.signals.ingest(&json!({"event": "locked_by", "payload": {}}), None);
        let opts = RunOptions {
            signals: Some(Arc::clone(&game.signals)),
            allowed_scopes: vec!["observe".into(), "nav".into(), "ship".into()],
            ..RunOptions::default()
        };
        let mut gate = GuardedClient::new(&mut game, &opts, false);
        let err = gate.call("fly_to", json!({"ball_id": 0, "x": 1.0, "y": 0.0, "z": 0.0})).await.unwrap_err();
        assert!(err.is::<Interrupted>(), "{err:#}");
        // Attempting deactivate_module after the latched cut is blocked, yet the single `stop`
        // emitted when latching the cut already released the active Leap cleanly.
        let deact = gate.call("deactivate_module", json!({"module_id": LEAP_ID})).await.unwrap_err();
        assert!(deact.is::<Interrupted>(), "{deact:#}");
        drop(gate);
        assert!(!game.leaping(), "stop on latched cut must release an active Leap cleanly");
    }

    #[test]
    fn evaluate_step_safety_catches_strain_and_corruption_via_safety_filter_chain() {
        let mut snap = crate::safety::snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 1, "position": [0.0, 0.0, 0.0], "speed": 0.0}),
            &json!({"external": 2.7, "internal": 120.0, "overheat_at": 500.0}),
            &json!({"shell_points": 4.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 2100.0, "hull_damage": 0.0, "capacitor": 200.0, "capacitor_capacity": 250.0, "fuel": 500.0}),
            &json!({"ships": []}),
            &SafetyLimits::default(),
        );
        assert_eq!(
            evaluate_step_safety(&snap, 0.0, &SafetyLimits::default(), None, None),
            SafetyVerdict::Safe
        );
        snap.strain_triggered = true;
        snap.strain_grace = 0.9;
        let verdict = evaluate_step_safety(&snap, 0.0, &SafetyLimits::default(), None, None);
        assert!(!verdict.is_safe(), "StrainAndCorruption contact must fire inside steps");
    }

    #[test]
    fn exec_modules_do_not_call_legacy_evaluate_inflight_or_combat_signal() {
        let exec_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/exec");
        for entry in std::fs::read_dir(&exec_dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().and_then(|s| s.to_str()) != Some("rs") {
                continue;
            }
            let name = path.file_name().unwrap().to_str().unwrap();
            if matches!(name, "gate.rs" | "escape.rs" | "interrupted.rs") || name.ends_with("_game.rs") {
                continue;
            }
            let raw = std::fs::read_to_string(&path).unwrap();
            let prod = raw.split("#[cfg(test)]").next().unwrap_or(&raw);
            assert!(
                !prod.contains("evaluate_inflight"),
                "{name} still references legacy evaluate_inflight"
            );
            assert!(
                !prod.contains("check_stop_or_combat_signal"),
                "{name} still references check_stop_or_combat_signal"
            );
            assert!(
                !prod.contains("combat_signal("),
                "{name} directly calls combat_signal instead of exec::gate"
            );
            assert!(
                !prod.contains("evaluate_step_safety("),
                "{name} directly calls evaluate_step_safety instead of check_step_snapshot / verify_snapshot"
            );
        }
    }

    #[test]
    fn check_step_snapshot_tracks_repair_and_preserves_pipe1_player_and_hull_low_signals() {
        use crate::daemon::EventSignals;
        use crate::exec::leap_game::LeapGame;
        use std::sync::Arc;

        let make_snap = |hull_damage: f64, stands_raiders: bool| {
            let mut snap = crate::safety::snapshot_from_values(
                &json!({"in_space": true, "ball_id": "self-1", "ship_item_id": 7, "solar_system_id": 1, "position": [0.0, 0.0, 0.0], "speed": 0.0}),
                &json!({"external": 2.7, "internal": 120.0, "overheat_at": 500.0}),
                &json!({"shell_points": 4.0, "shell_points_cap": 100.0}),
                &json!({"hull_hp": 2100.0, "hull_damage": hull_damage, "capacitor": 200.0, "capacitor_capacity": 250.0, "fuel": 500.0}),
                &json!({"ships": []}),
                &SafetyLimits::default(),
            );
            snap.stands_raiders = stands_raiders;
            snap
        };

        // 1. Stand 200 HP harmless feral hit -> repair to 0 HP -> unlisted 150 HP hit MUST refuse.
        let mut client = LeapGame::new([0.0; 3], [1.0, 0.0, 0.0], 0.0);
        let limits = SafetyLimits { stands_raiders: true, ..SafetyLimits::default() };
        let options = RunOptions { limits: limits.clone(), ..RunOptions::default() };
        assert!(check_step_snapshot(&mut client, &make_snap(200.0, true), 0.0, &limits, &options).is_ok());
        assert!(check_step_snapshot(&mut client, &make_snap(0.0, false), 0.0, &limits, &options).is_ok());
        let err = check_step_snapshot(&mut client, &make_snap(150.0, false), 0.0, &limits, &options).unwrap_err();
        assert!(
            err.iter().any(|r| r.contains("hull damage increased from 0.0 to 150.0")),
            "expected hull-damage refusal after repair, got {err:?}"
        );
        // Kept hull_base preserves base = 0.0 so the daemon loop also sees hull_damage_rose.
        let kept = client.kept().unwrap();
        let saved = kept.hull_base.as_ref().unwrap();
        assert_eq!((saved.base_hull, saved.last_hull), (0.0, 150.0));
        drop(kept);

        // A retry step starting with higher baseline (150.0) resets past the earlier aborted step's 0.0 baseline.
        assert!(check_step_snapshot(&mut client, &make_snap(150.0, false), 150.0, &limits, &options).is_ok());

        // 2. Pipe 1 hull_low while stands_raiders == true MUST refuse and MUST NOT wipe hull_low.
        let mut client = LeapGame::new([0.0; 3], [1.0, 0.0, 0.0], 0.0);
        let signals = Arc::new(EventSignals::default());
        let options = RunOptions { signals: Some(Arc::clone(&signals)), limits: limits.clone(), ..RunOptions::default() };
        signals.ingest(&json!({"event": "hull_low", "payload": {}}), None);
        let err = check_step_snapshot(&mut client, &make_snap(200.0, true), 0.0, &limits, &options).unwrap_err();
        assert!(err.iter().any(|r| r.contains("hull_low")), "{err:?}");
        assert!(signals.tells_of_hull_low(), "hull_low must not be wiped");

        // 3. Pipe 1 player locked_by racing in while stands_raiders == true MUST refuse and survive.
        let mut client = LeapGame::new([0.0; 3], [1.0, 0.0, 0.0], 0.0);
        let signals = Arc::new(EventSignals::default());
        let options = RunOptions { signals: Some(Arc::clone(&signals)), limits: limits.clone(), ..RunOptions::default() };
        signals.ingest(&json!({"event": "locked_by", "payload": {"ball_id": "p-stranger"}}), None);
        let err = check_step_snapshot(&mut client, &make_snap(0.0, true), 0.0, &limits, &options).unwrap_err();
        assert!(err.iter().any(|r| r.contains("locked")), "{err:?}");
        assert!(signals.tells_of_lock(), "player locked_by must not be wiped");

        // 4. Pipe 1 player-weapon combat hit racing in while stands_raiders == true MUST refuse.
        let mut client = LeapGame::new([0.0; 3], [1.0, 0.0, 0.0], 0.0);
        let signals = Arc::new(EventSignals::default());
        let options = RunOptions { signals: Some(Arc::clone(&signals)), limits: limits.clone(), ..RunOptions::default() };
        signals.ingest(
            &json!({"event": "game_message", "payload": {"kind": "combat", "text": "26 from Stranger [TAG] - Cutting Laser - Hits"}}),
            None,
        );
        let err = check_step_snapshot(&mut client, &make_snap(0.0, true), 0.0, &limits, &options).unwrap_err();
        assert!(err.iter().any(|r| r.contains("under active fire")), "{err:?}");
        assert!(signals.tells_of_hit(), "player combat hit must not be wiped");

        // 5. Pipe 1 locked_by with no raiders (stands_raiders == false) while limits.stands_raiders == true MUST refuse.
        let mut client = LeapGame::new([0.0; 3], [1.0, 0.0, 0.0], 0.0);
        let signals = Arc::new(EventSignals::default());
        let options = RunOptions { signals: Some(Arc::clone(&signals)), limits: limits.clone(), ..RunOptions::default() };
        signals.ingest(&json!({"event": "locked_by", "payload": {"ball_id": "p-stranger"}}), None);
        let err = check_step_snapshot(&mut client, &make_snap(0.0, false), 0.0, &limits, &options).unwrap_err();
        assert!(err.iter().any(|r| r.contains("locked")), "{err:?}");

        // 6. Close Mycena (within 15 km, so NOT in feed.harmless(), yet raid.must_leave() == false
        //    so snap.stands_raiders == true) sending locked_by/attacked_by MUST NOT falsely abort.
        let mut client = LeapGame::new([0.0; 3], [1.0, 0.0, 0.0], 0.0);
        let signals = Arc::new(EventSignals::default());
        let options = RunOptions { signals: Some(Arc::clone(&signals)), limits: limits.clone(), ..RunOptions::default() };
        let mut snap = make_snap(0.0, true);
        snap.npcs.push(crate::safety::NearbyShipSummary {
            ball_id: "npc-mycena".into(),
            name: String::new(),
            ship_name: String::new(),
            type_name: "Frail Mycena".into(),
            npc: true,
            empty_hull: false,
            distance_m: 10_000.0,
            speed_mps: 40.0,
            speed_known: true,
            attacking_me: true,
            targeting_me: true,
            pilot_id: None,
            friend: false,
            tribe_member: false,
            attacks_from_afar: false,
            position: None,
            target_shield: None,
        });
        signals.ingest(&json!({"event": "locked_by", "payload": {"ball_id": "npc-mycena"}}), None);
        signals.ingest(&json!({"event": "attacked_by", "payload": {"ball_id": "npc-mycena"}}), None);
        assert!(check_step_snapshot(&mut client, &snap, 0.0, &limits, &options).is_ok());
        assert!(!signals.tells_of_lock() && !signals.tells_of_hit());
    }

    #[tokio::test]
    async fn check_step_snapshot_absorbs_minor_tribe_graze_and_aborts_when_damage_escalates() {
        use crate::daemon::EventSignals;
        use crate::exec::leap_game::LeapGame;

        let mut client = LeapGame::new([0.0; 3], [1.0, 0.0, 0.0], 0.0);
        let signals = Arc::new(EventSignals::default());
        let limits = SafetyLimits::default();
        let options = RunOptions {
            signals: Some(Arc::clone(&signals)),
            limits: limits.clone(),
            ..RunOptions::default()
        };
        let tribe_ship = crate::safety::NearbyShipSummary {
            ball_id: "tribe-1".into(),
            name: "TribeMate".into(),
            ship_name: "MateHull".into(),
            type_name: "Assembly".into(),
            npc: false,
            empty_hull: false,
            distance_m: 2_600.0,
            speed_mps: 10.0,
            speed_known: true,
            attacking_me: true,
            targeting_me: true,
            pilot_id: Some(77),
            friend: true,
            tribe_member: true,
            attacks_from_afar: false,
            position: None,
            target_shield: None,
        };
        let mut snap = crate::safety::snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self", "position": [0.0, 0.0, 0.0]}),
            &json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
            &json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 5_677.0, "hull_damage": 93.0}),
            &json!({"ships": []}),
            &limits,
        );
        snap.aggressors.push(tribe_ship.clone());
        snap.all_players.push(tribe_ship);

        signals.ingest(&json!({"event": "attacked_by", "payload": {"ball_id": "tribe-1"}}), None);
        signals.ingest(
            &json!({"event": "game_message", "payload": {"kind": "combat", "text": "93 from TribeMate - Cutting Laser - Hits"}}),
            None,
        );
        assert!(
            check_step_snapshot(&mut client, &snap, 0.0, &limits, &options).is_ok(),
            "minor 1.6% tribe graze must not abort step"
        );
        assert!(!signals.tells_of_hit() && !signals.tells_of_lock());

        // Sustained tribe fire crossing 5% cumulative hull loss (350 / 5,677 = 6.2%) aborts cleanly.
        snap.hull_damage = 350.0;
        let err = check_step_snapshot(&mut client, &snap, 0.0, &limits, &options).unwrap_err();
        assert!(!err.is_empty(), "sustained tribe damage > 5% must abort step");

        // A combat game_message naming a non-tribe shooter alongside a tribe mate MUST fail closed.
        snap.hull_damage = 93.0;
        signals.ingest(&json!({"event": "attacked_by", "payload": {"ball_id": "tribe-1"}}), None);
        signals.ingest(
            &json!({"event": "game_message", "payload": {"kind": "combat", "text": "93 from DistantSniper - Railgun - Hits"}}),
            None,
        );
        let err = check_step_snapshot(&mut client, &snap, 0.0, &limits, &options).unwrap_err();
        assert!(!err.is_empty(), "non-tribe shooter in combat game_message must fail closed");
        assert!(signals.tells_of_hit(), "non-tribe hit flag must stay set after fail-closed refusal");
    }
}

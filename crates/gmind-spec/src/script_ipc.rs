//! Structured order outcomes, comparable failure reasons, script hull claims, and cross-platform
//! daemon IPC for separate `gmind run` script processes.
//!
//! Every order sent by a script carries a unique `order_id`. The daemon stores the order before
//! its first step and records its terminal [`OrderOutcome`] in `daemon_state.json`, so daemon
//! restarts or swaps never fly an order twice and returning scripts always get the stored result.

use crate::daemon_core::now_ms;
use crate::duel::WhenAttacked;
use crate::mission::Requirements;
use crate::overlay::AvoidZone;
use crate::policy_fn::PolicyFn;
use crate::step::{MissionStep, Right};
use anyhow::{Context, Result, bail};
use ghost_world::atomic_write_file;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// How long a script may fall silent with no order under way before its claim lapses (5 minutes).
pub const CLAIM_LAPSE_MS: u64 = 5 * 60 * 1_000;
/// Default interval between coordinator mission check-ins (2 minutes).
pub const DEFAULT_CHECK_IN_EVERY_S: f64 = 120.0;
/// Default number of consecutive check-ins with no progress (outside planned waits) before
/// gmind brings the ship to a safe place and ends the mission as stuck.
pub const DEFAULT_STUCK_AFTER_CHECK_INS: u32 = 3;
/// Default maximum time (seconds) a mission has to reach its next safe stopping point after a
/// coordinator switch is requested (5 minutes).
pub const DEFAULT_SWITCH_WAIT_S: f64 = 300.0;
/// Maximum stored terminal outcomes retained in `daemon_state.json` (oldest evicted beyond cap).
pub const MAX_STORED_OUTCOMES: usize = 2_000;
/// Maximum pruned `order_id` tombstones retained so polls can distinguish "daemon never had it"
/// (`order_unknown`, safe to resend) from "daemon had it and later pruned its outcome" (`order_pruned`).
pub const MAX_PRUNED_ORDER_IDS: usize = 20_000;
/// Subdirectory under the daemon directory holding script IPC request and response files.
pub const SCRIPT_IPC_DIR: &str = "script_ipc";

/// Terminal state of an ordered `fly(...)` flight.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OrderState {
    Done,
    Failed,
    Refused,
}

impl OrderState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Done => "done",
            Self::Failed => "failed",
            Self::Refused => "refused",
        }
    }
}

/// Tested, canonical list of machine-comparable failure and refusal reason codes returned by
/// `fly(...)` and recorded in operation telemetry.
pub const REASON_CODES: &[&str] = &[
    "",
    "nothing_to_harvest",
    "hold_full",
    "missing_materials",
    "low_fuel",
    "no_lens",
    "no_fit_spot",
    "way_blocked",
    "target_gone",
    "in_danger",
    "too_hot",
    "low_capacitor",
    "docked",
    "shield_up",
    "cooldown",
    "timeout",
    "wrong_system",
    "stayed_in_system",
    "cast_chance_too_low",
    "cast_missed",
    "players_too_close",
    "missing_requirement",
    "missing_right",
    "avoid_zone",
    "invalid_step",
    "ship_lost",
    "ship_claimed",
    "claim_lost",
    "owner_stopped",
    "cancelled",
    "paused",
    "stuck",
    "order_unknown",
    "order_pruned",
    "outcome_unknown",
    "game_refused",
    "execution_error",
];

/// Strips double-quoted spans (such as module or item names like `"Displacement Shield"`) so
/// generic state-keyword checks do not misclassify fit or lookup errors by the item's name.
fn strip_quoted_spans(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_quote = false;
    for ch in s.chars() {
        if ch == '"' {
            in_quote = !in_quote;
            out.push(' ');
        } else if !in_quote {
            out.push(ch);
        }
    }
    out
}

/// Classifies an execution or preflight error message into a stable, comparable reason code from
/// [`REASON_CODES`].
pub fn classify_reason(error: &str) -> &'static str {
    let lower = error.to_ascii_lowercase();
    if lower.contains("ship_lost")
        || lower.contains("ship lost")
        || lower.contains("ship destroyed")
        || lower.contains("hull destroyed")
    {
        return "ship_lost";
    }
    if lower.contains("ship_claimed") || lower.contains("another script holds the ship") {
        return "ship_claimed";
    }
    if lower.contains("claim_lost") || lower.contains("claim has lapsed") || lower.contains("evicted") {
        return "claim_lost";
    }
    if lower.contains("outcome_unknown") {
        return "outcome_unknown";
    }
    if lower.contains("order_pruned") {
        return "order_pruned";
    }
    if lower.contains("order_unknown") {
        return "order_unknown";
    }
    if lower.contains("cancelled") || lower.contains("canceled") {
        return "cancelled";
    }
    if lower.contains("owner_stopped") || lower.contains("stopped by owner") || lower.contains("removed from stack manifest") {
        return "owner_stopped";
    }
    if lower == "paused" || lower.starts_with("paused:") || lower.starts_with("paused ") {
        return "paused";
    }
    if lower == "stuck" || lower.starts_with("stuck:") || lower.contains("script_stuck") {
        return "stuck";
    }
    if lower.contains("missing_right")
        || lower.contains("has not granted")
        || lower.contains("without --allow")
        || lower.contains("--allow ")
        || lower.contains("attack-player")
        || lower.contains("attack_player")
        || lower.contains("never_attack")
    {
        return "missing_right";
    }
    if lower.contains("avoid zone") || lower.contains("kill zone") || lower.contains("avoid_pilot") {
        return "avoid_zone";
    }
    if lower.contains("no loaded lens") || lower.contains("no spare lens") {
        return "no_lens";
    }
    if lower.contains("no_fit_spot")
        || lower.contains("no interior fit spot")
        || lower.contains("no exterior fit spot")
        || lower.contains("no fit spot")
        || lower.contains("no matching exterior spot")
        || lower.contains("no matching interior spot")
        || lower.contains("exterior ceiling")
        || lower.contains("mergeexteriorceiling")
    {
        return "no_fit_spot";
    }
    if lower.contains("notenoughcargospace")
        || lower.contains("destinationfull")
        || lower.contains("shipcargooverloaded")
        || lower.contains("no hold has room")
        || lower.contains("output exceeds")
        || lower.contains("craft output too large")
        || lower.contains("larger than largest cargo container")
        || lower.contains("creationcargonocontainer")
        || lower.contains("no cargo container")
        || (lower.contains("cargo") && (lower.contains("space") || lower.contains("room") || lower.contains("full")))
        || lower.contains("hold_full")
    {
        return "hold_full";
    }
    if lower.contains("bingo")
        || lower.contains("not enough fuel")
        || lower.contains("short of fuel")
        || lower.contains("insufficient fuel")
        || lower.contains("refuel loaded 0 kg")
        || lower.contains("refuel {")
        || lower.contains("below fuel")
        || lower.contains("low fuel")
    {
        return "low_fuel";
    }
    if lower.contains("nothing_to_harvest")
        || lower.contains("no harvestable")
        || lower.contains("nothing left to cut")
        || lower.contains("yielded 0 wanted stock")
        || lower.contains("yielded nothing aboard")
        || lower.contains("brought nothing aboard")
        || lower.contains("no matching regolith dropped")
        || lower.contains("rock depleted")
    {
        return "nothing_to_harvest";
    }
    if lower.contains("nothing in reach fits")
        || lower.contains("craft_shortages")
        || lower.contains("missing material")
        || lower.contains("cover not even one run")
        || lower.contains(": short")
        || lower.contains("short)")
        || lower.contains("short ")
        || (lower.contains("only ") && lower.contains(" in cargo"))
        || lower.contains("requires 3 spare cast torches")
    {
        return "missing_materials";
    }
    if lower.contains("requires ")
        || lower.contains("requirement")
        || lower.contains("unmet")
        || lower.contains("missing required")
    {
        return "missing_requirement";
    }
    if lower.contains("wrong_system") || lower.contains("is the current solar system") {
        return "wrong_system";
    }
    if lower.contains("stayed in system") || lower.contains("would stay inside the current") {
        return "stayed_in_system";
    }
    if lower.contains("below min_chance") || lower.contains("cast_chance_too_low") {
        return "cast_chance_too_low";
    }
    if lower.contains("missed: the ship came down elsewhere") || lower.contains("cast_missed") {
        return "cast_missed";
    }
    if lower.contains("other players are too close") || lower.contains("players_too_close") {
        return "players_too_close";
    }
    if lower.contains("displaced by escape")
        || lower.contains("estimated chance of dying")
        || lower.contains("chance of dying")
        || lower.contains("caught by")
        || lower.contains("preempted")
        || lower.contains("danger")
        || lower.contains("raider")
        || lower.contains("attacked")
        || lower.contains("hostile")
    {
        return "in_danger";
    }
    let unquoted = strip_quoted_spans(&lower);
    if unquoted.contains("overheat")
        || unquoted.contains("too_hot")
        || unquoted.contains("too hot")
        || unquoted.contains("toohot")
        || unquoted.contains("no shade")
        || unquoted.contains("sunlit")
    {
        return "too_hot";
    }
    if unquoted.contains("shield_up")
        || unquoted.contains("held_still")
        || unquoted.contains("shield stays up")
        || unquoted.contains("shield is up")
        || unquoted.contains("shield up")
        || unquoted.contains("shield raised")
        || unquoted.contains("shield is active")
        || unquoted.contains("lower the shield")
        || unquoted.contains("lower shield")
        || unquoted.contains("while shielded")
        || unquoted.contains("behind its shield")
        || unquoted.contains("shield blocks")
    {
        return "shield_up";
    }
    if unquoted.contains("docked") || unquoted.contains("undock first") {
        return "docked";
    }
    if lower.contains("exceeds deployed torch capacity")
        || lower.contains("refusereachcistern")
    {
        return "way_blocked";
    }
    if unquoted.contains("capacitor")
        || unquoted.contains("notenoughenergy")
        || unquoted.contains("no power")
    {
        return "low_capacitor";
    }
    if unquoted.contains("cooldown") || unquoted.contains("rate limit") || unquoted.contains("busy") {
        return "cooldown";
    }
    if lower.contains("gave no answer")
        || lower.contains("timeout")
        || lower.contains("timed out")
        || lower.contains("deadline")
    {
        return "timeout";
    }
    if lower.contains("no way through")
        || lower.contains("no_rotation_authority")
        || lower.contains("blocked")
        || lower.contains("stalled")
        || lower.contains("collision")
        || lower.contains("unreachable")
        || lower.contains("cannot cast")
        || lower.contains("cast quote refused")
        || lower.contains("over payload capacity")
        || lower.contains("cast split refused")
        || lower.contains("hidden base cast refused")
        || lower.contains("and travel covers ")
        || lower.contains("beyond engine travel limit")
        || lower.contains("no path")
    {
        return "way_blocked";
    }
    if lower.contains("target is gone")
        || lower.contains("not found")
        || (unquoted.contains("no ") && unquoted.contains("found in cargo"))
        || lower.contains("unknown_item")
        || lower.contains("no matching")
        || lower.contains("no assembly ")
        || lower.contains("no ship_item_id ")
        || lower.contains("could not locate")
        || lower.contains("is no longer")
        || lower.contains("left behind")
    {
        return "target_gone";
    }
    if lower.contains("invalid_params")
        || lower.contains("-32602")
        || lower.contains("invalid_step")
        || lower.contains("unknown step")
        || lower.contains("unknown field")
        || lower.contains("invalid fly()")
    {
        return "invalid_step";
    }
    if lower.contains("game_error") || lower.contains("refused") {
        return "game_refused";
    }
    "execution_error"
}

/// Terminal outcome of one `order_id`, persisted in `daemon_state.json` across restarts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrderOutcome {
    pub order_id: String,
    pub state: OrderState,
    pub done: bool,
    pub reason: String,
    pub text: String,
    /// 0-based failing/refused step index, or `-1` when not tied to a single step.
    pub step: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<Value>,
    pub recorded_ms: u64,
}

impl OrderOutcome {
    pub fn done(order_id: impl Into<String>, text: impl Into<String>, step: i64, detail: Option<Value>) -> Self {
        Self {
            order_id: order_id.into(),
            state: OrderState::Done,
            done: true,
            reason: String::new(),
            text: text.into(),
            step,
            detail,
            recorded_ms: now_ms(),
        }
    }

    pub fn failed(order_id: impl Into<String>, error: &str, step: i64) -> Self {
        Self::failed_with_detail(order_id, error, step, None)
    }

    pub fn failed_with_detail(
        order_id: impl Into<String>,
        error: &str,
        step: i64,
        detail: Option<Value>,
    ) -> Self {
        Self {
            order_id: order_id.into(),
            state: OrderState::Failed,
            done: false,
            reason: classify_reason(error).to_owned(),
            text: error.to_owned(),
            step,
            detail,
            recorded_ms: now_ms(),
        }
    }

    pub fn refused(order_id: impl Into<String>, reason: &str, text: impl Into<String>, step: i64) -> Self {
        let code = if REASON_CODES.contains(&reason) {
            reason
        } else {
            classify_reason(reason)
        };
        Self {
            order_id: order_id.into(),
            state: OrderState::Refused,
            done: false,
            reason: code.to_owned(),
            text: text.into(),
            step,
            detail: None,
            recorded_ms: now_ms(),
        }
    }

    pub fn paused(
        order_id: impl Into<String>,
        text: impl Into<String>,
        step: i64,
        detail: Option<Value>,
    ) -> Self {
        Self {
            order_id: order_id.into(),
            state: OrderState::Failed,
            done: false,
            reason: "paused".to_owned(),
            text: text.into(),
            step,
            detail,
            recorded_ms: now_ms(),
        }
    }
}

/// Active ship hull claim held by one running script process.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScriptClaim {
    pub script_id: String,
    /// Monotonic epoch assigned when this script acquired the ship.
    pub claim_seq: u64,
    /// Last heartbeat or order activity timestamp (Unix ms).
    pub last_seen_ms: u64,
    /// True while this script has at least one active foreground order in `ArbiterState::goals`.
    #[serde(default)]
    pub has_active_order: bool,
}

impl ScriptClaim {
    /// True when the script has fallen silent for more than `lapse_ms` with no order under way.
    pub fn is_lapsed(&self, current_ms: u64, lapse_ms: u64) -> bool {
        !self.has_active_order && current_ms.saturating_sub(self.last_seen_ms) > lapse_ms
    }
}

/// Scheduling mode requested by `gmind run`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClaimMode {
    /// Refuse immediately (`ship_claimed`) if another script or round holds the ship.
    #[default]
    Normal,
    /// Wait in queue until the current holder ends or lapses (`--next`).
    Next,
    /// Evict the current holder and take the ship immediately (`--replace`).
    Replace,
}

/// Structured wait metadata attached to a sleeping script's `Heartbeat` so daemon telemetry
/// records what the script is waiting for, how it tells the wait is over, and its longest time.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct ScriptSleepInfo {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub until: Option<String>,
    pub max_s: f64,
}

/// Validates mission-level check-in timer overrides.
pub fn validate_check_in_settings(
    check_in_every_s: Option<f64>,
    stuck_after_check_ins: Option<u32>,
) -> Result<()> {
    if let Some(secs) = check_in_every_s
        && (!secs.is_finite() || secs <= 0.0)
    {
        bail!("check_in_every_s must be finite and > 0.0, got {secs}");
    }
    if let Some(count) = stuck_after_check_ins
        && count == 0
    {
        bail!("stuck_after_check_ins must be >= 1, got 0");
    }
    Ok(())
}

/// Validates mission-level `switch_wait_s` override (finite and > 0.0).
pub fn validate_switch_wait_s(switch_wait_s: Option<f64>) -> Result<()> {
    if let Some(secs) = switch_wait_s
        && (!secs.is_finite() || secs <= 0.0)
    {
        bail!("switch_wait_s must be finite and > 0.0, got {secs}");
    }
    Ok(())
}

/// Validates mission-level `max_online_leaps` override (`>= 1`).
pub fn validate_max_online_leaps(max_online_leaps: Option<usize>) -> Result<()> {
    if let Some(0) = max_online_leaps {
        bail!("max_online_leaps must be >= 1, got 0");
    }
    Ok(())
}

/// Validates mission-level `raider_outlook_s` override (between 0.0, which is off, and an hour).
pub fn validate_raider_outlook_s(raider_outlook_s: Option<f64>) -> Result<()> {
    if let Some(secs) = raider_outlook_s
        && !(0.0..=3_600.0).contains(&secs)
    {
        bail!("raider_outlook_s must be between 0.0 and 3600.0, got {secs}");
    }
    Ok(())
}

/// Validates mission-level `max_gear_loss_chance` override (between 0.0 and 1.0, which is off).
pub fn validate_max_gear_loss_chance(max_gear_loss_chance: Option<f64>) -> Result<()> {
    if let Some(chance) = max_gear_loss_chance
        && !(0.0..=1.0).contains(&chance)
    {
        bail!("max_gear_loss_chance must be between 0.0 and 1.0, got {chance}");
    }
    Ok(())
}

/// Periodic progress report emitted by gmind during a coordinator mission (default every 2 minutes).
/// Carries either one number for what is left to do (`remaining`) or the stated Unix-ms end time
/// of an active planned wait (`wait_until_ms`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CheckInReport {
    pub goal_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub order_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub script_id: Option<String>,
    pub step: usize,
    pub total_steps: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remaining: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remaining_unit: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wait_until_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wait_reason: Option<String>,
    pub flat_check_ins: u32,
    pub stuck_after_check_ins: u32,
    pub check_in_every_s: f64,
    pub at_ms: u64,
}

/// Optional coordinator answer to a mission check-in (`None` or an error means carry on).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum CheckInReply {
    CarryOn,
    Switch {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        to_job: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
    },
}

/// One request written by `gmind run` into `<daemon_dir>/script_ipc/requests/<req_id>.json`.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum ScriptRequest {
    Fly {
        script_id: String,
        #[serde(default)]
        claim_seq: Option<u64>,
        order_id: String,
        steps: Vec<MissionStep>,
        #[serde(default)]
        requires: Box<Requirements>,
        #[serde(default)]
        when_attacked: Option<WhenAttacked>,
        #[serde(default)]
        max_death_chance: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        raider_outlook_s: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        loot_kills: Option<Box<crate::kills::LootKills>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_gear_loss_chance: Option<f64>,
        #[serde(default)]
        avoid_zones: Vec<AvoidZone>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        override_escape: bool,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        shield_on_failure: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fuel_reserve_kg: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        return_casts: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_shell_injuries: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        on_stranger: Option<Box<PolicyFn>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        on_escape: Option<Box<PolicyFn>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        check_in_every_s: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        stuck_after_check_ins: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        switch_wait_s: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_online_leaps: Option<usize>,
        #[serde(default)]
        allow_rights: Vec<Right>,
        #[serde(default)]
        mode: ClaimMode,
    },
    Poll {
        script_id: String,
        #[serde(default)]
        claim_seq: Option<u64>,
        order_id: String,
    },
    /// Cancels one active order owned by `script_id` (queued, in-flight, or background) without
    /// releasing the script's claim or touching any other holder's orders. Records a terminal
    /// `"cancelled"` outcome (distinct from `"owner_stopped"`).
    CancelOrder {
        script_id: String,
        #[serde(default)]
        claim_seq: Option<u64>,
        order_id: String,
    },
    /// Coordinator request to pause `order_id` at its next safe stopping point (or once its
    /// `switch_wait_s` limit expires, never mid-Leap or mid-cast) so the ship can switch to a
    /// strictly higher-priority job.
    SwitchOrder {
        script_id: String,
        #[serde(default)]
        claim_seq: Option<u64>,
        order_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        to_job: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
    },
    /// Marks a script-chosen safe stopping point; if a coordinator switch is pending for this
    /// script/order, gmind pauses at this safe point (once safe and not mid-Leap/cast).
    SafePoint {
        script_id: String,
        #[serde(default)]
        claim_seq: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        order_id: Option<String>,
    },
    Heartbeat {
        script_id: String,
        #[serde(default)]
        claim_seq: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sleep: Option<ScriptSleepInfo>,
    },
    /// Records mission-owned progress counts (e.g. mined, crafted, left) in daemon telemetry.
    Progress {
        script_id: String,
        #[serde(default)]
        claim_seq: Option<u64>,
        counts: BTreeMap<String, f64>,
    },
    /// Ends the script as stuck with its own reason, instructs the daemon to get the ship safe,
    /// and emits one failure message with that reason for the dispatcher.
    Stuck {
        script_id: String,
        #[serde(default)]
        claim_seq: Option<u64>,
        reason: String,
    },
    Release {
        script_id: String,
        #[serde(default)]
        claim_seq: Option<u64>,
    },
    See {
        what: String,
    },
    /// Internal local-IPC request used by `gmind-comms` (`Cockpit::take_off_lapsed`) to evict
    /// any active claim or foreground/background orders belonging to a revoked or lapsed co-pilot.
    /// Never accepted over remote comms (`validate_remote_script_request` refuses it).
    EvictPrefix {
        prefix: String,
        reason: String,
        text: String,
    },
}

/// Response written by the daemon into `<daemon_dir>/script_ipc/responses/<req_id>.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ScriptResponse {
    Accepted {
        order_id: String,
        claim_seq: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        advisory: Option<String>,
    },
    /// Claim is currently held by another script and `mode == ClaimMode::Next`; caller waits and retries.
    Queued {
        holder: String,
    },
    Pending {
        order_id: String,
        step: usize,
        claim_seq: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
    },
    Outcome {
        outcome: OrderOutcome,
        claim_seq: Option<u64>,
    },
    Switching {
        order_id: String,
        until_ms: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        claim_seq: Option<u64>,
    },
    SafePointOk {
        switch_requested: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        to_job: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        claim_seq: Option<u64>,
    },
    HeartbeatOk {
        claim_seq: Option<u64>,
    },
    ProgressOk {
        claim_seq: Option<u64>,
    },
    StuckAck {
        reason: String,
        safe_action: String,
    },
    Released,
    Evicted {
        reason: String,
    },
    Seen {
        data: Value,
    },
    Error {
        reason: String,
        text: String,
    },
}

/// Envelope stored on disk for each IPC request.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IpcEnvelope {
    pub req_id: String,
    pub sent_ms: u64,
    pub request: ScriptRequest,
}

/// Paths for the cross-platform atomic-file script IPC spool under `daemon_dir`.
#[derive(Debug, Clone)]
pub struct ScriptIpcPaths {
    pub root: PathBuf,
    pub requests: PathBuf,
    pub responses: PathBuf,
}

impl ScriptIpcPaths {
    pub fn from_daemon_dir(daemon_dir: &Path) -> Self {
        let root = daemon_dir.join(SCRIPT_IPC_DIR);
        Self {
            requests: root.join("requests"),
            responses: root.join("responses"),
            root,
        }
    }

    pub fn from_status_file(status_file: &Path) -> Self {
        let dir = status_file.parent().unwrap_or_else(|| Path::new("."));
        Self::from_daemon_dir(dir)
    }

    pub fn ensure_dirs(&self) -> Result<()> {
        std::fs::create_dir_all(&self.requests)
            .with_context(|| format!("creating {}", self.requests.display()))?;
        std::fs::create_dir_all(&self.responses)
            .with_context(|| format!("creating {}", self.responses.display()))?;
        Ok(())
    }

    pub fn request_path(&self, req_id: &str) -> PathBuf {
        self.requests.join(format!("{req_id}.json"))
    }

    pub fn response_path(&self, req_id: &str) -> PathBuf {
        self.responses.join(format!("{req_id}.json"))
    }

    /// Sends one request to the daemon and waits up to `timeout` for the response file.
    /// Automatically survives daemon restarts while waiting.
    pub async fn round_trip(
        &self,
        req_id: &str,
        request: ScriptRequest,
        timeout: Duration,
    ) -> Result<ScriptResponse> {
        self.ensure_dirs()?;
        let req_path = self.request_path(req_id);
        let resp_path = self.response_path(req_id);
        let _ = std::fs::remove_file(&resp_path);
        let envelope = IpcEnvelope { req_id: req_id.to_owned(), sent_ms: now_ms(), request };
        let bytes = serde_json::to_vec(&envelope)?;
        atomic_write_file(&req_path, &bytes)
            .with_context(|| format!("writing script IPC request {}", req_path.display()))?;
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            if resp_path.exists()
                && let Ok(raw) = std::fs::read_to_string(&resp_path)
                && let Ok(resp) = serde_json::from_str::<ScriptResponse>(&raw)
            {
                let _ = std::fs::remove_file(&resp_path);
                let _ = std::fs::remove_file(&req_path);
                return Ok(resp);
            }
            if tokio::time::Instant::now() >= deadline {
                let _ = std::fs::remove_file(&req_path);
                bail!("daemon did not answer script request within {} s", timeout.as_secs());
            }
            // Bounded 25 ms spool poll interval for cross-platform atomic-file script IPC.
            #[allow(clippy::disallowed_methods)]
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    }

    /// Peeks pending `.json` request files in `requests/` and returns `(has_actionable_order,
    /// has_state_only)`:
    /// - `has_actionable_order`: true when a new actionable `Fly` (not a `ClaimMode::Next` retry
    ///   blocked behind another script's active claim), `CancelOrder`, or `EvictPrefix` should wake
    ///   the daemon's main observe loop early.
    /// - `has_state_only`: true when a `Release`, `Heartbeat`, or `Poll` request can be answered
    ///   immediately from in-memory daemon state with zero game RPCs.
    pub fn peek_wake(&self, claim_holder: Option<&str>) -> (bool, bool) {
        let Ok(entries) = std::fs::read_dir(&self.requests) else {
            return (false, false);
        };
        let (mut actionable, mut state_only) = (false, false);
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.extension().is_some_and(|ext| ext == "json") {
                continue;
            }
            let Ok(raw) = std::fs::read_to_string(&path) else {
                continue;
            };
            let Ok(env) = serde_json::from_str::<IpcEnvelope>(&raw) else {
                continue;
            };
            match env.request {
                ScriptRequest::Fly { script_id, mode, .. } => {
                    if !(mode == ClaimMode::Next && claim_holder.is_some_and(|h| h != script_id)) {
                        actionable = true;
                    }
                }
                ScriptRequest::CancelOrder { .. }
                | ScriptRequest::SwitchOrder { .. }
                | ScriptRequest::SafePoint { .. }
                | ScriptRequest::Stuck { .. }
                | ScriptRequest::EvictPrefix { .. } => {
                    actionable = true;
                }
                ScriptRequest::Release { .. }
                | ScriptRequest::Heartbeat { .. }
                | ScriptRequest::Progress { .. }
                | ScriptRequest::Poll { .. } => {
                    state_only = true;
                }
                ScriptRequest::See { .. } => {}
            }
            if actionable && state_only {
                break;
            }
        }
        (actionable, state_only)
    }

    /// Reads and drains only state-only requests (`Release`, `Heartbeat`, `Poll`) that can be
    /// answered from in-memory daemon state with zero game RPCs while waiting between ticks.
    pub fn drain_state_only_requests(&self) -> Vec<IpcEnvelope> {
        let Ok(entries) = std::fs::read_dir(&self.requests) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            if let Ok(raw) = std::fs::read_to_string(&path)
                && let Ok(env) = serde_json::from_str::<IpcEnvelope>(&raw)
                && matches!(
                    env.request,
                    ScriptRequest::Release { .. }
                        | ScriptRequest::Heartbeat { .. }
                        | ScriptRequest::Progress { .. }
                        | ScriptRequest::Poll { .. }
                )
            {
                let _ = std::fs::remove_file(&path);
                out.push(env);
            }
        }
        out.sort_by_key(|e| e.sent_ms);
        out
    }

    /// Fast read-only check of `<daemon_dir>/daemon_state.json` for a `Poll` request.
    /// Returns `Some(Outcome)` when `order_id` already has a stored terminal outcome, or
    /// `Some(Pending)` while `order_id` is actively executing in the daemon (avoiding IPC timeouts
    /// while a multi-minute flight/harvest step is in progress).
    pub fn peek_poll_state(&self, script_id: &str, order_id: &str) -> Option<ScriptResponse> {
        let daemon_dir = self.root.parent()?;
        let state_path = daemon_dir.join("daemon_state.json");
        #[derive(Deserialize)]
        struct PeekGoal {
            #[serde(default)]
            order_id: Option<String>,
            #[serde(default)]
            step_idx: usize,
            #[serde(default)]
            cancelling: bool,
        }
        #[derive(Deserialize)]
        struct PeekState {
            #[serde(default)]
            script_claim: Option<ScriptClaim>,
            #[serde(default)]
            order_outcomes: std::collections::BTreeMap<String, OrderOutcome>,
            #[serde(default)]
            goals: Vec<PeekGoal>,
            #[serde(default)]
            pruned_order_ids: std::collections::HashSet<String>,
        }
        let raw = std::fs::read_to_string(&state_path).ok()?;
        let state: PeekState = serde_json::from_str(&raw).ok()?;
        let claim_seq = state
            .script_claim
            .as_ref()
            .filter(|c| c.script_id == script_id)
            .map(|c| c.claim_seq);
        if let Some(outcome) = state.order_outcomes.get(order_id).cloned() {
            return Some(ScriptResponse::Outcome { outcome, claim_seq });
        }
        if let Some(goal) = state
            .goals
            .iter()
            .find(|g| g.order_id.as_deref() == Some(order_id))
        {
            return Some(ScriptResponse::Pending {
                order_id: order_id.to_owned(),
                step: goal.step_idx,
                claim_seq,
                reason: goal.cancelling.then(|| "cast_goes_on".to_owned()),
            });
        }
        if state.pruned_order_ids.contains(order_id) {
            return Some(ScriptResponse::Outcome {
                outcome: OrderOutcome::refused(
                    order_id,
                    "order_pruned",
                    "order was previously recorded and its outcome was pruned past retention cap",
                    -1,
                ),
                claim_seq,
            });
        }
        None
    }

    /// Reads and drains pending requests that can be answered immediately while a foreground step
    /// or safety escape is running (`CancelOrder`, `Heartbeat`, `Poll`, `Release`, `Fly`,
    /// `EvictPrefix`, and cached `See("ship")`), leaving only live-RPC `See("hold"|"surroundings"|"machines")`
    /// requests for the main arbiter tick.
    pub fn drain_beside_requests(&self) -> Vec<IpcEnvelope> {
        let Ok(entries) = std::fs::read_dir(&self.requests) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            if let Ok(raw) = std::fs::read_to_string(&path)
                && let Ok(env) = serde_json::from_str::<IpcEnvelope>(&raw)
                && match &env.request {
                    ScriptRequest::CancelOrder { .. }
                    | ScriptRequest::SwitchOrder { .. }
                    | ScriptRequest::SafePoint { .. }
                    | ScriptRequest::Heartbeat { .. }
                    | ScriptRequest::Progress { .. }
                    | ScriptRequest::Poll { .. }
                    | ScriptRequest::Release { .. }
                    | ScriptRequest::Fly { .. }
                    | ScriptRequest::EvictPrefix { .. } => true,
                    ScriptRequest::Stuck { .. } => false,
                    ScriptRequest::See { what } => what == "ship",
                }
            {
                let _ = std::fs::remove_file(&path);
                out.push(env);
            }
        }
        out.sort_by_key(|e| (e.sent_ms, e.req_id.clone()));
        out
    }

    /// Reads and drains all pending request envelopes in FIFO order (by filename/sent_ms).
    pub fn drain_requests(&self) -> Vec<IpcEnvelope> {
        let Ok(entries) = std::fs::read_dir(&self.requests) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            if let Ok(raw) = std::fs::read_to_string(&path)
                && let Ok(env) = serde_json::from_str::<IpcEnvelope>(&raw)
            {
                let _ = std::fs::remove_file(&path);
                out.push(env);
            }
        }
        out.sort_by_key(|e| (e.sent_ms, e.req_id.clone()));
        out
    }

    /// Writes the daemon's response atomically so the script process reads a complete JSON file.
    pub fn write_response(&self, req_id: &str, response: &ScriptResponse) -> Result<()> {
        self.ensure_dirs()?;
        let bytes = serde_json::to_vec(response)?;
        atomic_write_file(&self.response_path(req_id), &bytes)?;
        Ok(())
    }
}

/// Inserts an outcome into `outcomes`, evicting the oldest entries if the map exceeds
/// [`MAX_STORED_OUTCOMES`].
pub fn record_outcome(outcomes: &mut BTreeMap<String, OrderOutcome>, outcome: OrderOutcome) {
    let mut ignored = BTreeSet::new();
    record_outcome_tracked(outcomes, &mut ignored, outcome);
}

/// Inserts an outcome into `outcomes` and records any pruned `order_id`s in `pruned` (bounded to
/// [`MAX_PRUNED_ORDER_IDS`]) so subsequent polls can distinguish `"order_pruned"` (daemon had it,
/// do not resend) from `"order_unknown"` (daemon never saw it, safe to send).
pub fn record_outcome_tracked(
    outcomes: &mut BTreeMap<String, OrderOutcome>,
    pruned: &mut BTreeSet<String>,
    outcome: OrderOutcome,
) {
    pruned.remove(&outcome.order_id);
    outcomes.insert(outcome.order_id.clone(), outcome);
    while outcomes.len() > MAX_STORED_OUTCOMES {
        let Some(oldest_key) = outcomes
            .iter()
            .min_by_key(|(_, o)| o.recorded_ms)
            .map(|(k, _)| k.clone())
        else {
            break;
        };
        outcomes.remove(&oldest_key);
        pruned.insert(oldest_key);
        while pruned.len() > MAX_PRUNED_ORDER_IDS {
            let Some(first) = pruned.iter().next().cloned() else { break };
            pruned.remove(&first);
        }
    }
}

/// Bounds `evicted_scripts` so long-lived daemons do not grow `daemon_state.json` unboundedly.
pub fn remember_evicted(evicted: &mut BTreeSet<String>, script_id: String) {
    evicted.insert(script_id);
    while evicted.len() > MAX_STORED_OUTCOMES {
        let Some(first) = evicted.iter().next().cloned() else { break };
        evicted.remove(&first);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn switch_order_and_paused_outcome_wire_format_and_validation() {
        let raw = r#"{"op": "switch_order", "script_id": "coord-1", "order_id": "ord-7", "to_job": "job-x", "reason": "higher priority"}"#;
        let req: ScriptRequest = serde_json::from_str(raw).unwrap();
        match req {
            ScriptRequest::SwitchOrder { script_id, claim_seq, order_id, to_job, reason } => {
                assert_eq!(script_id, "coord-1");
                assert_eq!(claim_seq, None);
                assert_eq!(order_id, "ord-7");
                assert_eq!(to_job.as_deref(), Some("job-x"));
                assert_eq!(reason.as_deref(), Some("higher priority"));
            }
            other => panic!("expected SwitchOrder, got {other:?}"),
        }

        let resp = ScriptResponse::Switching {
            order_id: "ord-7".into(),
            until_ms: 1_700_000_300_000,
            claim_seq: None,
        };
        let encoded: Value = serde_json::to_value(&resp).unwrap();
        assert_eq!(
            encoded,
            json!({"kind": "switching", "order_id": "ord-7", "until_ms": 1_700_000_300_000u64})
        );

        assert!(REASON_CODES.contains(&"paused"));
        assert_eq!(classify_reason("paused to switch to job-x"), "paused");
        let outcome = OrderOutcome::paused(
            "ord-7",
            "paused to switch to job-x (between_steps)",
            1,
            Some(json!({"to_job": "job-x", "stopped_at": "between_steps", "safe_action": "already_safe"})),
        );
        assert_eq!(outcome.state, OrderState::Failed);
        assert!(!outcome.done);
        assert_eq!(outcome.reason, "paused");
        assert_eq!(outcome.step, 1);
        assert_eq!(outcome.detail.as_ref().unwrap()["stopped_at"], json!("between_steps"));

        assert!(validate_switch_wait_s(None).is_ok());
        assert!(validate_switch_wait_s(Some(DEFAULT_SWITCH_WAIT_S)).is_ok());
        assert!(validate_switch_wait_s(Some(0.5)).is_ok());
        assert!(validate_switch_wait_s(Some(0.0)).is_err());
        assert!(validate_switch_wait_s(Some(-10.0)).is_err());
        assert!(validate_switch_wait_s(Some(f64::NAN)).is_err());
        assert!(validate_switch_wait_s(Some(f64::INFINITY)).is_err());
    }
}

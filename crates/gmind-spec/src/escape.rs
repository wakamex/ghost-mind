//! What a step does about danger: it only stops the ship. The loop (`session.rs`) flies the escape and starts the step
//! again.

use crate::daemon_core::{park_requested, stop_requested, swap_request_full};
use crate::run_options::RunOptions;
use crate::safety::SafetyLimits;
use gmind_client::GhostClient;
use serde_json::json;

/// The reasons to end a step that come from events instead of a look.
#[doc(hidden)]
pub const UNDER_FIRE: &str = "Pipe 1 combat event (under active fire)";

#[doc(hidden)]
pub const LOCKED: &str = "Pipe 1 event (locked by another ship)";

/// Why a step broke off in danger.
#[derive(Debug)]
pub struct Interrupted(String);

impl Interrupted {
    pub fn new(reason: String) -> Self {
        Self(reason)
    }
}

impl std::fmt::Display for Interrupted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Interrupted {}

/// Why the mission is to stop, as its pilot asks by the control file or by taking it off the stack.
pub fn stop_asked(options: &RunOptions) -> Option<String> {
    if let Some(ref ctrl) = options.control_file {
        if let Some(reason) = stop_requested(ctrl) {
            return Some(format!("daemon stop requested: {reason}"));
        }
        if let Some((reason, safe_only, _)) = swap_request_full(ctrl)
            && !safe_only
        {
            return Some(format!("daemon swap requested: {reason}"));
        }
        if let Some(reason) = park_requested(ctrl) {
            return Some(format!("daemon park requested: {reason}"));
        }
    }
    if !options.is_script_order
        && let (Some(stack_path), Some(goal_id)) = (&options.stack_file, &options.active_goal_id)
        && options.stack_cache.is_removed(stack_path, goal_id)
    {
        return Some(format!("mission \"{goal_id}\" removed from stack manifest"));
    }
    None
}

/// What the game has told of an attack on the ship, which is a reason to leave under `limits`. An attack by a ship that
/// the last look has found to be [no danger](crate::safety::SafetySnapshot::harmless) is none.
pub fn combat_signal(options: &RunOptions, limits: &SafetyLimits) -> Option<String> {
    // The loop takes them up when it gets the ship away. Where the ship stands raiders or spars, the next look tells
    // whether such an attack is a reason to leave.
    let looks_first = limits.stands_raiders || limits.spars_with.is_some();
    let signals = options.signals.as_ref().filter(|_| !looks_first)?;
    signals.forget_harmless_attackers();
    let hit = signals.tells_of_hit();
    let why = if hit { UNDER_FIRE } else { LOCKED };
    (hit || signals.tells_of_lock()).then(|| why.into())
}

/// Stops the ship, and tells why the step breaks off.
pub async fn break_off(client: &mut impl GhostClient, label: &str, reasons: &[String]) -> anyhow::Error {
    let _ = client.call("stop", json!({})).await;
    Interrupted(format!("{label}: {}", reasons.join("; "))).into()
}


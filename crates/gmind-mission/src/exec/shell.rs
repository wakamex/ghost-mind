//! Keeps Corruption from injuring the pilot's shell. Once it has risen to the full, it takes 10 points every 3 s, of
//! which 100 kill, and then as many every 21 to 26 s until it has drained away, wherever the ship is. A Psyche
//! Inoculation keeps it off for some 30 s.

use crate::exec::repair::repair_hull;
use crate::resolve::find_cargo_item;
use crate::runner::RunOptions;
use crate::safety::{SafetyLimits, SafetySnapshot};
use anyhow::{Context, Result};
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::time::Duration;
use tokio::time::Instant;

pub(crate) const INOCULATION: &str = "Psyche Inoculation";
pub(crate) const THERMAL_SALVE: &str = "Thermal Salve";
/// How long an inoculation or salve counts before the game reflects it in `get_shell_status`
/// (usually 0.5 to 1.7 s).
const SHOWS_WITHIN: Duration = Duration::from_secs(5);

/// Uses one item of this type from the hold.
pub(crate) async fn use_item(client: &mut impl GhostClient, type_name: &str) -> Result<Value> {
    let item_id = find_cargo_item(client, type_name).await?;
    let item_id = item_id.with_context(|| format!("no \"{type_name}\" found in cargo"))?;
    let used = client.call("use_item", json!({"item_id": item_id})).await?;
    if let Some(mut kept) = client.kept() {
        if type_name.eq_ignore_ascii_case(INOCULATION) {
            kept.inoculated = Some(Instant::now());
        } else if type_name.eq_ignore_ascii_case(THERMAL_SALVE) {
            kept.salved = Some(Instant::now());
        }
    }
    Ok(used)
}

/// Whether the pilot has just taken an inoculation, which keeps Corruption off before the game shows it.
pub(crate) fn just_inoculated(client: &mut impl GhostClient) -> bool {
    let last = client.kept().and_then(|kept| kept.inoculated);
    last.is_some_and(|at| at.elapsed() < SHOWS_WITHIN)
}

/// Whether the pilot has just wrapped a Thermal Salve, which holds heat immunity before the game shows it.
pub(crate) fn just_salved(client: &mut impl GhostClient) -> bool {
    let last = client.kept().and_then(|kept| kept.salved);
    last.is_some_and(|at| at.elapsed() < SHOWS_WITHIN)
}

/// Wraps a Thermal Salve mid-travel when the ship hits the sunlit overheat warning margin without
/// active heat immunity (and before internal temperature reaches critical hull-damage heat).
/// Returns `true` when a salve was wrapped so the caller can treat the ship as heat-immune on the
/// current tick.
pub(crate) async fn wrap_salve(
    client: &mut impl GhostClient,
    snap: &SafetySnapshot,
    limits: &SafetyLimits,
    options: &RunOptions,
) -> bool {
    if !snap.is_at_sunlit_overheat_margin(limits)
        || snap.heat_immune
        || snap.internal_k >= ghost_world::thermal::MAX_SAFE_LEAP_INTERNAL_K
    {
        return false;
    }
    if use_item(client, THERMAL_SALVE).await.is_ok() {
        options.log_decision(
            "thermal_salve",
            json!({
                "internal_k": snap.internal_k.round(),
                "external_k": snap.external_k.round(),
                "heat_grace": (snap.heat_grace * 100.0).round() / 100.0,
            }),
        );
        return true;
    }
    false
}

/// Whether Corruption injures the pilot's shell, and nothing keeps it off.
pub(crate) fn wants_inoculation(snap: &SafetySnapshot) -> bool {
    snap.corruption_triggered && !snap.corruption_immune
}

/// Has the pilot take an inoculation when Corruption injures the shell and there is one in the hold.
pub(crate) async fn inoculate(client: &mut impl GhostClient, snap: &SafetySnapshot, options: &RunOptions) {
    if wants_inoculation(snap) && use_item(client, INOCULATION).await.is_ok() {
        options.log_decision("inoculation", json!({"shell_points": snap.shell_points}));
    }
}

/// Sees to the pilot's shell and to the hull after a look that found no danger.
pub(crate) async fn look_after(client: &mut impl GhostClient, snap: &SafetySnapshot, options: &RunOptions) {
    inoculate(client, snap, options).await;
    // A run that the game refuses is tried again at the next look.
    let _ = repair_hull(client, snap, options).await;
}

//! Keeps Corruption from injuring the pilot's shell. Once it has risen to the full, it takes 10 points every 3 s, of
//! which 100 kill, and then as many every 21 to 26 s until it has drained away, wherever the ship is. A Psyche
//! Inoculation keeps it off for some 30 s.

use crate::exec::repair::repair_hull;
use crate::resolve::{find_cargo_item, resolve_module};
use crate::runner::RunOptions;
use crate::safety::{SafetyLimits, SafetySnapshot};
use crate::step::ModuleTarget;
use anyhow::{Context, Result, anyhow, ensure};
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::collections::HashSet;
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

fn parse_u64_id(val: &Value) -> Option<u64> {
    val.as_u64()
        .or_else(|| val.as_str().and_then(|s| s.parse::<u64>().ok()))
}

/// Runs `create_crown` once and records the exact game answer (`crown_item_id`, `woven`) or exact
/// refusal (`CrownCooldown`, `NoMemories`, `NotYourMemories`, `NotEnoughSpace`, etc.) in a
/// `create_crown` decision record.
pub(crate) async fn execute_create_crown(
    client: &mut impl GhostClient,
    memory_ids: &[u64],
    options: &RunOptions,
) -> Result<Value> {
    ensure!(
        memory_ids.len() <= 6,
        "create_crown refused: at most 6 memory_ids allowed, got {}",
        memory_ids.len()
    );
    let mut seen = HashSet::with_capacity(memory_ids.len());
    for &id in memory_ids {
        ensure!(
            seen.insert(id),
            "create_crown refused: duplicate memory_id {id}"
        );
    }
    let args = if memory_ids.is_empty() {
        json!({})
    } else {
        json!({"memory_ids": memory_ids})
    };
    match client.call("create_crown", args).await {
        Ok(reply) => {
            options.log_decision(
                "create_crown",
                json!({
                    "ok": true,
                    "crown_item_id": reply["crown_item_id"],
                    "woven": reply["woven"],
                    "result": reply,
                }),
            );
            Ok(reply)
        }
        Err(err) => {
            let reason = err.to_string();
            options.log_decision(
                "create_crown",
                json!({
                    "ok": false,
                    "error": reason,
                }),
            );
            Err(anyhow!("create_crown refused: {reason}"))
        }
    }
}

/// Runs `crown_shell` once to crown an uncrowned Shell in the ship's Nest with a Crown from cargo,
/// recording the exact Nest answer or refusal in a `crown_shell` decision record.
pub(crate) async fn execute_crown_shell(
    client: &mut impl GhostClient,
    module: Option<&ModuleTarget>,
    item_id: Option<u64>,
    crown_id: Option<u64>,
    options: &RunOptions,
) -> Result<Value> {
    let fail = |msg: String, nest: Option<u64>, shell: Option<u64>, crown: Option<u64>| -> anyhow::Error {
        options.log_decision(
            "crown_shell",
            json!({
                "ok": false,
                "module_id": nest,
                "item_id": shell,
                "crown_id": crown,
                "error": msg,
            }),
        );
        anyhow!("crown_shell refused: {msg}")
    };

    let nest_id = match module {
        Some(target) => match resolve_module(client, target).await {
            Ok(m) => match parse_u64_id(&m.module_id) {
                Some(id) => id,
                None => {
                    return Err(fail(
                        format!("resolved Nest module_id is not a u64: {}", m.module_id),
                        None,
                        item_id,
                        crown_id,
                    ));
                }
            },
            Err(err) => return Err(fail(err.to_string(), None, item_id, crown_id)),
        },
        None => {
            let modules = match client.call("list_modules", json!({})).await {
                Ok(v) => v,
                Err(err) => return Err(fail(format!("list_modules failed: {err}"), None, item_id, crown_id)),
            };
            let picked = modules["modules"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|m| {
                    m["type_name"]
                        .as_str()
                        .or_else(|| m["name"].as_str())
                        .is_some_and(|n| n.eq_ignore_ascii_case("Nest"))
                })
                .max_by_key(|m| m["online"] == true)
                .and_then(|m| parse_u64_id(&m["module_id"]));
            match picked {
                Some(id) => id,
                None => return Err(fail("no fitted Nest module found".into(), None, item_id, crown_id)),
            }
        }
    };

    let shell_id = match item_id {
        Some(id) if id > 0 => id,
        Some(_) => return Err(fail("item_id must be positive".into(), Some(nest_id), item_id, crown_id)),
        None => {
            let nest = match client.call("list_nest", json!({"module_id": nest_id})).await {
                Ok(v) => v,
                Err(err) => return Err(fail(format!("list_nest failed: {err}"), Some(nest_id), None, crown_id)),
            };
            let picked = nest["shells"]
                .as_array()
                .into_iter()
                .flatten()
                .find(|s| s["yours"] != false && s["crowned"] != true)
                .and_then(|s| parse_u64_id(&s["item_id"]));
            match picked {
                Some(id) => id,
                None => {
                    return Err(fail(
                        format!("no uncrowned shell of yours found in Nest {nest_id}"),
                        Some(nest_id),
                        None,
                        crown_id,
                    ));
                }
            }
        }
    };

    let resolved_crown_id = match crown_id {
        Some(id) if id > 0 => id,
        Some(_) => return Err(fail("crown_id must be positive".into(), Some(nest_id), Some(shell_id), crown_id)),
        None => {
            let cargo = match client.call("list_cargo", json!({})).await {
                Ok(v) => v,
                Err(err) => {
                    return Err(fail(
                        format!("list_cargo failed: {err}"),
                        Some(nest_id),
                        Some(shell_id),
                        None,
                    ));
                }
            };
            let items = cargo["items"].as_array().map_or(&[][..], Vec::as_slice);
            let exact = items
                .iter()
                .find(|it| it["type_name"].as_str().is_some_and(|t| t.eq_ignore_ascii_case("Crown")));
            let fuzzy = exact.or_else(|| {
                items.iter().find(|it| {
                    it["type_name"]
                        .as_str()
                        .is_some_and(|t| t.to_ascii_lowercase().contains("crown"))
                })
            });
            match fuzzy.and_then(|it| parse_u64_id(&it["item_id"])) {
                Some(id) => id,
                None => {
                    return Err(fail(
                        "no Crown found in cargo".into(),
                        Some(nest_id),
                        Some(shell_id),
                        None,
                    ));
                }
            }
        }
    };

    let order = json!({
        "module_id": nest_id,
        "item_id": shell_id,
        "crown_id": resolved_crown_id,
    });
    match client.call("crown_shell", order).await {
        Ok(reply) => {
            let out = json!({
                "ok": true,
                "module_id": nest_id,
                "item_id": shell_id,
                "crown_id": resolved_crown_id,
                "result": reply,
            });
            options.log_decision("crown_shell", out.clone());
            Ok(out)
        }
        Err(err) => Err(fail(
            err.to_string(),
            Some(nest_id),
            Some(shell_id),
            Some(resolved_crown_id),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::telemetry::LogSink;
    use gmind_client::{GameError, MockClient};

    #[tokio::test]
    async fn create_crown_runs_once_and_logs_success_or_exact_refusal() {
        // 1. Default Weave pick (empty memory_ids -> {}) succeeds and logs crown_item_id + woven.
        let dir = tempfile::tempdir().unwrap();
        let log_path = dir.path().join("watch.ndjson");
        let opts = RunOptions {
            log: Some(LogSink::spawn(&log_path, "test").unwrap()),
            ..RunOptions::default()
        };
        let mut client = MockClient::new();
        client.set_default(
            "create_crown",
            json!({
                "crown_item_id": 900123,
                "woven": [{"memory_id": 55, "title": "Orbital Mechanics", "depth": 3}]
            }),
        );
        let out = execute_create_crown(&mut client, &[], &opts).await.unwrap();
        assert_eq!(out["crown_item_id"], 900123);
        assert_eq!(client.history().len(), 1);
        assert_eq!(client.history()[0].arguments, json!({}));

        // 2. Explicit memory_ids forwarded verbatim.
        let mut explicit = MockClient::new();
        explicit.set_default("create_crown", json!({"crown_item_id": 900124, "woven": []}));
        execute_create_crown(&mut explicit, &[10, 20], &opts).await.unwrap();
        assert_eq!(explicit.history()[0].arguments, json!({"memory_ids": [10, 20]}));

        // 3. Refusal (e.g. CrownCooldown / NoMemories) runs once, logs exact refusal, returns fatal prefix.
        let mut refused = MockClient::new();
        refused.push_error("create_crown", GameError::new(-32000, "game_error", "CrownCooldown"));
        let err = execute_create_crown(&mut refused, &[], &opts)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.starts_with("create_crown refused:") && err.contains("CrownCooldown"), "{err}");
        assert_eq!(refused.history().len(), 1);

        if let Some(sink) = opts.log.as_ref() {
            sink.flush();
        }
        drop(opts);
        let logged = std::fs::read_to_string(&log_path).unwrap();
        assert!(logged.contains("\"name\":\"create_crown\"") && logged.contains("900123"), "{logged}");
        assert!(logged.contains("CrownCooldown"), "{logged}");
    }

    #[tokio::test]
    async fn crown_shell_auto_resolves_nest_uncrowned_owned_shell_and_cargo_crown() {
        let opts = RunOptions::default();
        let mut client = MockClient::new();
        client.set_default(
            "list_modules",
            json!({
                "modules": [
                    {"module_id": 500, "type_name": "Nest", "online": false},
                    {"module_id": 501, "type_name": "Nest", "online": true},
                ]
            }),
        );
        client.set_default(
            "list_nest",
            json!({
                "shells": [
                    {"item_id": 701, "yours": false, "crowned": false},
                    {"item_id": 702, "yours": true, "crowned": true},
                    {"item_id": 703, "yours": true, "crowned": false},
                ]
            }),
        );
        client.set_default(
            "list_cargo",
            json!({
                "items": [
                    {"item_id": 801, "type_name": "Water", "quantity": 100.0},
                    {"item_id": 802, "type_name": "Crown", "quantity": 1.0},
                ]
            }),
        );
        client.set_default("crown_shell", json!({"shells": [{"item_id": 703, "crowned": true}]}));

        let out = execute_crown_shell(&mut client, None, None, None, &opts)
            .await
            .unwrap();
        assert_eq!(out["module_id"], 501);
        assert_eq!(out["item_id"], 703);
        assert_eq!(out["crown_id"], 802);
        let call = client.history().iter().find(|c| c.command == "crown_shell").unwrap();
        assert_eq!(call.arguments, json!({"module_id": 501, "item_id": 703, "crown_id": 802}));

        // Refusal runs once with fatal prefix.
        let mut refused = MockClient::new();
        refused.set_default(
            "list_modules",
            json!({"modules": [{"module_id": 501, "type_name": "Nest", "online": true}]}),
        );
        refused.push_error("crown_shell", GameError::new(-32000, "game_error", "crowned-Shell limit reached"));
        let err = execute_crown_shell(&mut refused, Some(&ModuleTarget::ById(501)), Some(703), Some(802), &opts)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.starts_with("crown_shell refused:") && err.contains("limit reached"), "{err}");
    }
}

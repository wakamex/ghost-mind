//! Keeps Corruption from injuring the pilot's shell. Once it has risen to the full, it takes 10 points every 3 s, of
//! which 100 kill, and then as many every 21 to 26 s until it has drained away, wherever the ship is. A Psyche
//! Inoculation keeps it off for some 30 s.

use crate::exec::repair::repair_hull;
use crate::resolve::{find_cargo_item, resolve_module};
use crate::runner::RunOptions;
use crate::safety::{SafetyLimits, SafetySnapshot};
use crate::step::ModuleTarget;
use anyhow::{Context, Result, anyhow, bail, ensure};
use gmind_client::{GameError, GhostClient};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashSet};
use std::time::Duration;
use tokio::time::Instant;

pub const INOCULATION: &str = "Psyche Inoculation";
pub const THERMAL_SALVE: &str = "Thermal Salve";
/// How long an inoculation or salve counts before the game reflects it in `get_shell_status`
/// (usually 0.5 to 1.7 s).
const SHOWS_WITHIN: Duration = Duration::from_secs(5);

/// Uses one item of this type from the hold.
pub async fn use_item(client: &mut impl GhostClient, type_name: &str) -> Result<Value> {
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
pub fn just_inoculated(client: &mut impl GhostClient) -> bool {
    let last = client.kept().and_then(|kept| kept.inoculated);
    last.is_some_and(|at| at.elapsed() < SHOWS_WITHIN)
}

/// Whether the pilot has just wrapped a Thermal Salve, which holds heat immunity before the game shows it.
pub fn just_salved(client: &mut impl GhostClient) -> bool {
    let last = client.kept().and_then(|kept| kept.salved);
    last.is_some_and(|at| at.elapsed() < SHOWS_WITHIN)
}

/// Wraps a Thermal Salve mid-travel when the ship builds significant Shell heat grace (`>= 0.5`)
/// or triggers heat injury in sunlight without active heat immunity.
/// Returns `true` when a salve was wrapped so the caller can treat the ship as heat-immune on the
/// current tick.
pub async fn wrap_salve(
    client: &mut impl GhostClient,
    snap: &SafetySnapshot,
    limits: &SafetyLimits,
    options: &RunOptions,
) -> bool {
    if !snap.is_sunlit_overheating(limits)
        || (!snap.heat_triggered && snap.heat_grace < 0.5)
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
pub fn wants_inoculation(snap: &SafetySnapshot) -> bool {
    snap.corruption_triggered && !snap.corruption_immune
}

/// Has the pilot take an inoculation when Corruption injures the shell and there is one in the hold.
pub async fn inoculate(client: &mut impl GhostClient, snap: &SafetySnapshot, options: &RunOptions) {
    if wants_inoculation(snap) && use_item(client, INOCULATION).await.is_ok() {
        options.log_decision("inoculation", json!({"shell_points": snap.shell_points}));
    }
}

/// Sees to the pilot's shell and to the hull after a look that found no danger.
pub async fn look_after(client: &mut impl GhostClient, snap: &SafetySnapshot, options: &RunOptions) {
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
pub async fn execute_create_crown(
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
pub async fn execute_crown_shell(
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

/// Minimum spacing between automatic `sever_connection`, `respawn_at`, or `enter_game` calls so
/// slow server transitions never double-fire.
const AUTO_RESPAWN_COOLDOWN: Duration = Duration::from_secs(8);

/// One selectable respawn destination parsed from `get_respawn_state`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RespawnChoice {
    pub solar_system_id: u64,
    pub solar_system_name: String,
    pub title: String,
    pub method: String,
    pub spawn_index: u64,
    pub method_index: u64,
}

/// One character entry parsed from `list_characters`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CharacterChoice {
    pub character_id: u64,
    pub name: String,
}

/// Picks an available "Emergency Shell" destination from a `get_respawn_state` payload in
/// `choosing_location` phase. Returns `None` if no available Emergency Shell is offered so the
/// caller never falls back to a Creche silently.
pub fn pick_emergency_shell_location(respawn_state: &Value) -> Option<RespawnChoice> {
    if respawn_state["phase"].as_str() != Some("choosing_location") {
        return None;
    }
    let locations = respawn_state["locations"].as_array()?;
    let parse_loc = |loc: &Value| -> Option<RespawnChoice> {
        if loc["available"].as_bool() != Some(true) {
            return None;
        }
        let title = loc["title"].as_str()?.trim();
        let solar_system_id = parse_u64_id(&loc["solar_system_id"])?;
        let spawn_index = parse_u64_id(&loc["spawn_index"])?;
        let method_index = parse_u64_id(&loc["method_index"])?;
        Some(RespawnChoice {
            solar_system_id,
            solar_system_name: loc["solar_system_name"].as_str().unwrap_or("").trim().to_owned(),
            title: title.to_owned(),
            method: loc["method"].as_str().unwrap_or("").trim().to_owned(),
            spawn_index,
            method_index,
        })
    };
    let available: Vec<RespawnChoice> = locations.iter().filter_map(parse_loc).collect();
    available
        .iter()
        .find(|loc| loc.title.eq_ignore_ascii_case("Emergency Shell"))
        .or_else(|| {
            available
                .iter()
                .find(|loc| loc.title.to_ascii_lowercase().contains("emergency shell"))
        })
        .cloned()
}

/// Parses a single selectable respawn entry from `get_respawn_state["locations"]`.
fn parse_respawn_location(loc: &Value) -> Option<RespawnChoice> {
    if loc["available"].as_bool() != Some(true) {
        return None;
    }
    let title = loc["title"].as_str()?.trim();
    if title.is_empty() {
        return None;
    }
    let solar_system_id = parse_u64_id(&loc["solar_system_id"])?;
    let spawn_index = parse_u64_id(&loc["spawn_index"])?;
    let method_index = parse_u64_id(&loc["method_index"])?;
    Some(RespawnChoice {
        solar_system_id,
        solar_system_name: loc["solar_system_name"].as_str().unwrap_or("").trim().to_owned(),
        title: title.to_owned(),
        method: loc["method"].as_str().unwrap_or("").trim().to_owned(),
        spawn_index,
        method_index,
    })
}

/// Picks the single available respawn destination matching `at` (case-insensitive title) and
/// optional `system` (case-insensitive `solar_system_name` or numeric `solar_system_id`) from a
/// `get_respawn_state` payload in `choosing_location` phase. Refuses when none matches or when
/// more than one matches, naming what was offered.
pub fn pick_respawn_location(
    respawn_state: &Value,
    at: &str,
    system: Option<&str>,
) -> Result<RespawnChoice> {
    ensure!(
        respawn_state["phase"].as_str() == Some("choosing_location"),
        "respawn state is not in choosing_location phase"
    );
    let locations = respawn_state["locations"]
        .as_array()
        .context("get_respawn_state missing locations array")?;
    let want_at = at.trim();
    ensure!(!want_at.is_empty(), "respawn destination `at` must not be empty");
    let want_system = system.map(str::trim).filter(|s| !s.is_empty());

    let available: Vec<RespawnChoice> = locations.iter().filter_map(parse_respawn_location).collect();
    let matches: Vec<RespawnChoice> = available
        .iter()
        .filter(|loc| loc.title.eq_ignore_ascii_case(want_at))
        .filter(|loc| match want_system {
            None => true,
            Some(sys) => {
                loc.solar_system_name.eq_ignore_ascii_case(sys)
                    || loc.solar_system_id.to_string() == sys
            }
        })
        .cloned()
        .collect();

    let format_choices = |choices: &[RespawnChoice]| -> String {
        if choices.is_empty() {
            return "none".to_owned();
        }
        choices
            .iter()
            .map(|c| {
                if c.solar_system_name.is_empty() {
                    format!("{} ({})", c.title, c.solar_system_id)
                } else {
                    format!("{} in {} ({})", c.title, c.solar_system_name, c.solar_system_id)
                }
            })
            .collect::<Vec<_>>()
            .join(", ")
    };

    if matches.is_empty() {
        match want_system {
            Some(sys) => bail!(
                "no available respawn location matches \"{want_at}\" in {sys}; offered: {}",
                format_choices(&available)
            ),
            None => bail!(
                "no available respawn location matches \"{want_at}\"; offered: {}",
                format_choices(&available)
            ),
        }
    }
    if matches.len() > 1 {
        bail!(
            "respawn destination \"{want_at}\" is ambiguous; matching locations: {}",
            format_choices(&matches)
        );
    }
    Ok(matches.into_iter().next().unwrap())
}

fn parse_finite_non_neg_qty(val: &Value) -> Option<f64> {
    let q = val
        .as_f64()
        .or_else(|| val.as_str().and_then(|s| s.trim().parse::<f64>().ok()))?;
    (q.is_finite() && q >= 0.0).then_some(q)
}

/// Checks `list_modules` and `list_cargo` replies before destroying a ship. Refuses when either
/// reply cannot be read, when any entry lacks a name or has an unknown/invalid quantity, when any
/// unlisted module or good is aboard, or when a listed module or good exceeds its allowed count.
pub fn check_expendable_loadout(
    modules_reply: &Value,
    cargo_reply: &Value,
    allowed_modules: &BTreeMap<String, u64>,
    allowed_cargo: &BTreeMap<String, f64>,
) -> Result<()> {
    for (name, &qty) in allowed_cargo {
        ensure!(
            !name.trim().is_empty() && qty.is_finite() && qty >= 0.0,
            "invalid allowed cargo entry {name:?}: {qty}"
        );
    }

    let modules = modules_reply["modules"]
        .as_array()
        .context("refused to destroy ship: cannot list modules (missing `modules` array)")?;
    let mut seen_modules: BTreeMap<String, (String, u64)> = BTreeMap::new();
    for entry in modules {
        let name = entry["type_name"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .context("refused to destroy ship: module entry missing type_name")?;
        let key = name.to_ascii_lowercase();
        let slot = seen_modules.entry(key).or_insert_with(|| (name.to_owned(), 0));
        slot.1 += 1;
    }
    for (key, (display_name, count)) in &seen_modules {
        let allowed = allowed_modules
            .iter()
            .find(|(k, _)| k.trim().to_ascii_lowercase() == *key)
            .map(|(_, &v)| v);
        match allowed {
            None => bail!(
                "refused to destroy ship: unlisted module \"{display_name}\" (count {count}) is aboard"
            ),
            Some(max) if *count > max => bail!(
                "refused to destroy ship: module \"{display_name}\" count {count} exceeds allowed {max}"
            ),
            Some(_) => {}
        }
    }

    let items = cargo_reply["items"]
        .as_array()
        .context("refused to destroy ship: cannot list cargo hold (missing `items` array)")?;
    let mut seen_cargo: BTreeMap<String, (String, f64)> = BTreeMap::new();
    for entry in items {
        let name = entry["type_name"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .context("refused to destroy ship: cargo entry missing type_name")?;
        let qty = parse_finite_non_neg_qty(&entry["quantity"]).with_context(|| {
            format!("refused to destroy ship: unknown quantity for cargo item \"{name}\"")
        })?;
        let key = name.to_ascii_lowercase();
        let slot = seen_cargo.entry(key).or_insert_with(|| (name.to_owned(), 0.0));
        slot.1 += qty;
    }
    for (key, (display_name, total)) in &seen_cargo {
        if *total == 0.0 {
            continue;
        }
        let allowed = allowed_cargo
            .iter()
            .find(|(k, _)| k.trim().to_ascii_lowercase() == *key)
            .map(|(_, &v)| v);
        match allowed {
            None => bail!(
                "refused to destroy ship: unlisted cargo \"{display_name}\" (quantity {total}) is aboard"
            ),
            Some(max) if *total > max + 1e-9 => bail!(
                "refused to destroy ship: cargo \"{display_name}\" quantity {total} exceeds allowed {max}"
            ),
            Some(_) => {}
        }
    }
    Ok(())
}

/// Default timeout while waiting for the respawn map and a new ship after `self_destruct`.
const RESPAWN_DEFAULT_TIMEOUT_S: u64 = 180;

/// Executes `Step::Respawn`: verifies the current ship ID, lists modules and cargo hold right
/// before destroying, refuses if either cannot be listed or anything unlisted (or over its
/// allowed count) is aboard, then calls `self_destruct`, waits for `choosing_location`, calls
/// `respawn_at` for the named destination, and completes only once `get_ship_state` reports a
/// different `ship_item_id`.
pub async fn execute_respawn(
    client: &mut impl GhostClient,
    at: &str,
    system: Option<&str>,
    allowed_modules: &BTreeMap<String, u64>,
    allowed_cargo: &BTreeMap<String, f64>,
    timeout_s: Option<u64>,
    options: &RunOptions,
) -> Result<Value> {
    execute_respawn_with_poll(
        client,
        at,
        system,
        allowed_modules,
        allowed_cargo,
        timeout_s,
        Duration::from_secs(2),
        options,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn execute_respawn_with_poll(
    client: &mut impl GhostClient,
    at: &str,
    system: Option<&str>,
    allowed_modules: &BTreeMap<String, u64>,
    allowed_cargo: &BTreeMap<String, f64>,
    timeout_s: Option<u64>,
    poll_interval: Duration,
    options: &RunOptions,
) -> Result<Value> {
    let want_at = at.trim();
    ensure!(!want_at.is_empty(), "respawn destination `at` must not be empty");
    let timeout = timeout_s.unwrap_or(RESPAWN_DEFAULT_TIMEOUT_S);
    ensure!(timeout >= 1, "respawn timeout_s must be at least 1");

    let ship_state = client
        .call("get_ship_state", json!({}))
        .await
        .context("refused to destroy ship: cannot read current ship state")?;
    let old_ship_id = parse_u64_id(&ship_state["ship_item_id"])
        .filter(|&id| id > 0)
        .context("refused to destroy ship: current ship_item_id is unknown")?;

    let modules_reply = client
        .call("list_modules", json!({}))
        .await
        .context("refused to destroy ship: cannot list modules")?;
    let cargo_reply = client
        .call("list_cargo", json!({}))
        .await
        .context("refused to destroy ship: cannot list cargo hold")?;
    check_expendable_loadout(&modules_reply, &cargo_reply, allowed_modules, allowed_cargo)?;

    let sd_reply = client
        .call("self_destruct", json!({"confirm": true}))
        .await
        .context("self_destruct failed")?;
    let outcome = sd_reply["outcome"].as_str().unwrap_or("");
    ensure!(
        outcome == "accepted",
        "self_destruct not accepted (outcome: {outcome:?})"
    );
    options.log_decision(
        "respawn_self_destruct",
        json!({
            "old_ship_id": old_ship_id,
            "at": want_at,
            "system": system,
        }),
    );

    let deadline = Instant::now() + Duration::from_secs(timeout);
    let mut last_sever: Option<Instant> = None;
    let mut last_phase = String::new();
    let mut last_ship_id = Some(old_ship_id);
    let mut chosen: Option<RespawnChoice> = None;

    loop {
        if Instant::now() >= deadline {
            match chosen {
                Some(choice) => bail!(
                    "timed out waiting for a new ship after respawn_at \"{}\" (old_ship_id {old_ship_id}, last_ship_id {last_ship_id:?})",
                    choice.title
                ),
                None => bail!(
                    "timed out waiting for respawn map after self_destruct (old_ship_id {old_ship_id}, last_phase {last_phase:?})"
                ),
            }
        }

        if let Some(ref choice) = chosen {
            if let Ok(state) = client.call("get_ship_state", json!({})).await
                && let Some(new_id) = parse_u64_id(&state["ship_item_id"]).filter(|&id| id > 0)
            {
                last_ship_id = Some(new_id);
                if new_id != old_ship_id {
                    return Ok(json!({
                        "old_ship_id": old_ship_id,
                        "new_ship_id": new_id,
                        "at": choice.title,
                        "method": choice.method,
                        "solar_system_id": choice.solar_system_id,
                        "solar_system_name": choice.solar_system_name,
                        "spawn_index": choice.spawn_index,
                        "method_index": choice.method_index,
                    }));
                }
            }
            tokio::time::sleep(poll_interval).await;
            continue;
        }

        if let Ok(state) = client.call("get_respawn_state", json!({})).await {
            let phase = state["phase"].as_str().unwrap_or("");
            last_phase = phase.to_owned();
            match phase {
                "death_screen" => {
                    let ready = last_sever
                        .is_none_or(|at| at.elapsed() >= AUTO_RESPAWN_COOLDOWN);
                    if ready {
                        match client.call("sever_connection", json!({})).await {
                            Ok(_) => last_sever = Some(Instant::now()),
                            Err(err) if is_respawn_transition_err(&err, "no_death_screen") => {}
                            Err(err) => return Err(err).context("sever_connection failed"),
                        }
                    }
                }
                "choosing_location" => {
                    let choice = pick_respawn_location(&state, want_at, system)?;
                    let args = json!({
                        "solar_system_id": choice.solar_system_id,
                        "spawn_index": choice.spawn_index,
                        "method_index": choice.method_index,
                    });
                    match client.call("respawn_at", args).await {
                        Ok(reply) => {
                            if let Some(mut kept) = client.kept() {
                                kept.note_other_ship();
                            }
                            options.log_decision(
                                "respawn_chosen",
                                json!({
                                    "old_ship_id": old_ship_id,
                                    "title": choice.title,
                                    "method": choice.method,
                                    "solar_system_id": choice.solar_system_id,
                                    "solar_system_name": choice.solar_system_name,
                                    "spawn_index": choice.spawn_index,
                                    "method_index": choice.method_index,
                                    "reply": reply,
                                }),
                            );
                            chosen = Some(choice);
                            continue;
                        }
                        Err(err) if is_respawn_transition_err(&err, "not_choosing") => {}
                        Err(err) => return Err(err).context("respawn_at failed"),
                    }
                }
                _ => {}
            }
        }
        tokio::time::sleep(poll_interval).await;
    }
}

/// Picks a character to enter from a `list_characters` payload when `in_game` is null.
/// Matches `preferred_id`, then case-insensitive `preferred_name`, and only falls back to the sole
/// listed character when neither preference was set.
pub fn pick_character_to_enter(
    list_chars: &Value,
    preferred_name: Option<&str>,
    preferred_id: Option<u64>,
) -> Option<CharacterChoice> {
    if !list_chars["in_game"].is_null() {
        return None;
    }
    let chars: Vec<CharacterChoice> = list_chars["characters"]
        .as_array()?
        .iter()
        .filter_map(|c| {
            let character_id = parse_u64_id(&c["character_id"])?;
            let name = c["name"].as_str()?.trim().to_owned();
            Some(CharacterChoice { character_id, name })
        })
        .collect();
    if let Some(want_id) = preferred_id
        && let Some(hit) = chars.iter().find(|c| c.character_id == want_id)
    {
        return Some(hit.clone());
    }
    if let Some(want_name) = preferred_name.map(str::trim).filter(|s| !s.is_empty()) {
        return chars
            .into_iter()
            .find(|c| c.name.eq_ignore_ascii_case(want_name));
    }
    if preferred_id.is_none() && chars.len() == 1 {
        return chars.into_iter().next();
    }
    None
}

fn is_character_scope_refusal(err: &anyhow::Error) -> bool {
    if let Some(ge) = err.downcast_ref::<GameError>() {
        let low_err = ge.reason.to_ascii_lowercase();
        let low_msg = ge.message.to_ascii_lowercase();
        if low_err.contains("scope")
            || low_err.contains("unauthorized")
            || low_err.contains("forbidden")
            || low_msg.contains("scope")
            || low_msg.contains("unauthorized")
            || low_msg.contains("forbidden")
            || low_msg.contains("not allowed")
        {
            return true;
        }
    }
    let low = err.to_string().to_ascii_lowercase();
    low.contains("missing scope") || low.contains("scope_required") || low.contains("requires scope")
}

fn is_respawn_transition_err(err: &anyhow::Error, code: &str) -> bool {
    if let Some(ge) = err.downcast_ref::<GameError>()
        && (ge.reason.eq_ignore_ascii_case(code)
            || ge.message.to_ascii_lowercase().contains(&code.to_ascii_lowercase()))
    {
        return true;
    }
    err.to_string().to_ascii_lowercase().contains(&code.to_ascii_lowercase())
}

/// Unattended recovery controller for the daemon loop: answers `death_screen` via
/// `sever_connection`, picks an available "Emergency Shell" on `choosing_location` via
/// `respawn_at` (reporting rather than silently choosing a Creche when absent), and enters the
/// game from character selection via `list_characters` + `enter_game`.
/// Rate-limited reporter for `decision/session_state` while the daemon is out of game
/// (`character_select`, `no_character`, `dying`, `death_screen`, `choosing_location`, `loading`,
/// `game_unreachable`, `game_closed`) and once when transitioning back to `in_game`.
#[derive(Debug, Default)]
pub struct SessionStateTracker {
    last_payload: Option<Value>,
    last_emitted: Option<Instant>,
}

impl SessionStateTracker {
    const OUT_OF_GAME_REPEAT: Duration = Duration::from_secs(60);

    /// Returns a `decision/session_state` payload when the state/details changed or when 60 s have
    /// elapsed while out of game (`state != "in_game"`). Suppresses initial `"in_game"` emissions
    /// until an out-of-game state was previously reported.
    pub fn update(&mut self, payload: Value, now: Instant) -> Option<Value> {
        let is_in_game = payload["state"].as_str() == Some("in_game");
        if self.last_payload.is_none() && is_in_game {
            self.last_payload = Some(payload);
            self.last_emitted = Some(now);
            return None;
        }
        let changed = self.last_payload.as_ref() != Some(&payload);
        let repeat_due = !is_in_game
            && self
                .last_emitted
                .is_none_or(|at| now.saturating_duration_since(at) >= Self::OUT_OF_GAME_REPEAT);
        if changed || repeat_due {
            self.last_payload = Some(payload.clone());
            self.last_emitted = Some(now);
            Some(payload)
        } else {
            None
        }
    }
}

#[derive(Debug, Default)]
pub struct AutoRespawn {
    last_action: Option<(&'static str, Instant)>,
    active_phase: bool,
    current_phase: Option<String>,
    last_probe: Option<Instant>,
    scope_denied: bool,
    reported_no_emergency: Option<String>,
    reported_ambiguous_chars: bool,
    last_error_key: Option<String>,
    char_select_action: Option<&'static str>,
    char_select_wait_reason: Option<String>,
    char_select_count: Option<usize>,
}

const AUTO_RESPAWN_PROBE_INTERVAL: Duration = Duration::from_secs(15);

impl AutoRespawn {
    /// Clears per-incident deduplication flags once a normal in-space/docked tick succeeds.
    pub fn note_healthy_tick(&mut self) {
        self.active_phase = false;
        self.current_phase = None;
        self.reported_no_emergency = None;
        self.reported_ambiguous_chars = false;
        self.last_error_key = None;
        self.char_select_action = None;
        self.char_select_wait_reason = None;
        self.char_select_count = None;
        if self.last_probe.is_none() {
            self.last_probe = Some(Instant::now());
        }
    }

    /// Builds the `decision/session_state` payload describing the active out-of-game phase.
    pub fn session_state_payload(&self) -> Option<Value> {
        let state = self.current_phase.as_deref()?;
        let mut obj = serde_json::Map::new();
        obj.insert("state".to_owned(), json!(state));
        if state == "character_select" {
            if let Some(action) = self.char_select_action {
                obj.insert("action".to_owned(), json!(action));
            }
            if let Some(ref why) = self.char_select_wait_reason {
                obj.insert("wait_reason".to_owned(), json!(why));
            }
            if let Some(count) = self.char_select_count {
                obj.insert("characters_count".to_owned(), json!(count));
            }
        } else if state == "choosing_location" && self.reported_no_emergency.is_some() {
            obj.insert("action".to_owned(), json!("waiting"));
            obj.insert("wait_reason".to_owned(), json!("no_emergency_shell"));
        } else if self.scope_denied {
            obj.insert("action".to_owned(), json!("waiting"));
            obj.insert("wait_reason".to_owned(), json!("missing_character_scope"));
        }
        Some(Value::Object(obj))
    }

    /// True while a death/respawn phase (`dying`, `death_screen`, `choosing_location`) was seen
    /// and has not yet resolved back to a live ship.
    pub fn is_active(&self) -> bool {
        self.active_phase
    }

    /// Latest active death/respawn or character-select phase (`"dying"`, `"death_screen"`,
    /// `"choosing_location"`, `"character_select"`), or `None` on a live ship.
    pub fn current_phase(&self) -> Option<&str> {
        self.current_phase.as_deref()
    }

    /// True when the ship is in a confirmed death/respawn phase (`dying`, `death_screen`, or
    /// `choosing_location`), distinct from being docked or at character select.
    pub fn is_ship_lost(&self) -> bool {
        matches!(
            self.current_phase.as_deref(),
            Some("dying" | "death_screen" | "choosing_location")
        )
    }

    /// True when the periodic safety probe for silent death screens (for example after
    /// `self_destruct` without a Pipe 1 event or tick error) is due.
    pub fn probe_due(&self) -> bool {
        self.last_probe
            .is_some_and(|at| at.elapsed() >= AUTO_RESPAWN_PROBE_INTERVAL)
    }

    fn cooling_down(&self, command: &str) -> bool {
        self.last_action
            .is_some_and(|(cmd, at)| cmd == command && at.elapsed() < AUTO_RESPAWN_COOLDOWN)
    }

    fn note_scope_denied(&mut self, command: &str, err: &anyhow::Error, options: &RunOptions) {
        if !self.scope_denied {
            self.scope_denied = true;
            let reason = format!("{err:#}");
            options.log_decision(
                "auto_respawn_scope_missing",
                json!({
                    "command": command,
                    "scope": "character",
                    "error": reason,
                }),
            );
            options.say(&format!(
                "auto-respawn cannot run {command} without the character pairing scope: {reason}"
            ));
        }
    }

    fn note_error(&mut self, command: &str, err: &anyhow::Error, options: &RunOptions) {
        let reason = format!("{err:#}");
        let key = format!("{command}:{reason}");
        if self.last_error_key.as_deref() != Some(key.as_str()) {
            self.last_error_key = Some(key);
            options.log_decision(
                "auto_respawn_error",
                json!({
                    "command": command,
                    "error": reason,
                }),
            );
        }
    }

    /// Periodic safety probe run on live-looking ticks: checks `get_respawn_state` for silent
    /// `dying` or `death_screen` states (e.g. after `self_destruct` with no event or tick error)
    /// without ever issuing `respawn_at` while a live ship is in space.
    pub async fn probe_death_screen_only(
        &mut self,
        client: &mut impl GhostClient,
        options: &RunOptions,
    ) -> bool {
        self.last_probe = Some(Instant::now());
        let Ok(state) = client.call("get_respawn_state", json!({})).await else {
            return false;
        };
        match state["phase"].as_str().unwrap_or("") {
            "dying" => {
                self.active_phase = true;
                self.current_phase = Some("dying".to_owned());
                true
            }
            "death_screen" => {
                self.active_phase = true;
                self.current_phase = Some("death_screen".to_owned());
                if self.scope_denied || self.cooling_down("sever_connection") {
                    return true;
                }
                match Self::call_mutating(client, "sever_connection", json!({})).await {
                    Ok(reply) => {
                        self.last_action = Some(("sever_connection", Instant::now()));
                        self.last_error_key = None;
                        options.log_decision(
                            "auto_respawn_severed",
                            json!({
                                "death": state["death"],
                                "reply": reply,
                            }),
                        );
                        options.say("death screen detected; severed connection to open respawn map");
                    }
                    Err(err) if is_character_scope_refusal(&err) => {
                        self.note_scope_denied("sever_connection", &err, options);
                    }
                    Err(err) if is_respawn_transition_err(&err, "no_death_screen") => {}
                    Err(err) => {
                        self.last_action = Some(("sever_connection", Instant::now()));
                        self.note_error("sever_connection", &err, options);
                    }
                }
                true
            }
            _ => {
                self.active_phase = false;
                self.current_phase = None;
                false
            }
        }
    }

    /// Inspects `get_respawn_state` (and, when `check_char_select` is true and no death/respawn
    /// Executes a mutating respawn/character-select RPC under a brief writer lease when the client
    /// does not already hold one, releasing that temporary lease immediately afterwards so the
    /// daemon never stays parked on a lease during `auto_respawn_wait`.
    async fn call_mutating(
        client: &mut impl GhostClient,
        command: &str,
        args: Value,
    ) -> anyhow::Result<Value> {
        let claimed = if client.holds_lease() {
            false
        } else {
            client
                .try_claim(
                    crate::daemon::DAEMON_CONTROLLER_ID,
                    crate::daemon::DAEMON_LEASE_TTL_S,
                )
                .await
                .is_ok()
        };
        let outcome = client.call(command, args).await;
        if claimed {
            let _ = client.release().await;
        }
        outcome
    }

    /// phase is active, `list_characters`) to recover from death or character selection without
    /// manual intervention. Returns `true` when the client is actively in a death/respawn or
    /// character-select state so the daemon stays connected and waits instead of disconnecting.
    pub async fn handle_respawn_or_char_select(
        &mut self,
        client: &mut impl GhostClient,
        preferred_name: Option<&str>,
        preferred_id: Option<u64>,
        check_char_select: bool,
        options: &RunOptions,
    ) -> bool {
        self.last_probe = Some(Instant::now());
        if let Ok(state) = client.call("get_respawn_state", json!({})).await {
            match state["phase"].as_str().unwrap_or("") {
                "dying" => {
                    self.active_phase = true;
                    self.current_phase = Some("dying".to_owned());
                    return true;
                }
                "death_screen" => {
                    self.active_phase = true;
                    self.current_phase = Some("death_screen".to_owned());
                    if self.scope_denied || self.cooling_down("sever_connection") {
                        return true;
                    }
                    match Self::call_mutating(client, "sever_connection", json!({})).await {
                        Ok(reply) => {
                            self.last_action = Some(("sever_connection", Instant::now()));
                            self.last_error_key = None;
                            options.log_decision(
                                "auto_respawn_severed",
                                json!({
                                    "death": state["death"],
                                    "reply": reply,
                                }),
                            );
                            options.say("death screen detected; severed connection to open respawn map");
                        }
                        Err(err) if is_character_scope_refusal(&err) => {
                            self.note_scope_denied("sever_connection", &err, options);
                        }
                        Err(err) if is_respawn_transition_err(&err, "no_death_screen") => {}
                        Err(err) => {
                            self.last_action = Some(("sever_connection", Instant::now()));
                            self.note_error("sever_connection", &err, options);
                        }
                    }
                    return true;
                }
                "choosing_location" => {
                    self.current_phase = Some("choosing_location".to_owned());
                    if let Some(choice) = pick_emergency_shell_location(&state) {
                        if self.scope_denied || self.cooling_down("respawn_at") {
                            return true;
                        }
                        self.active_phase = true;
                        let args = json!({
                            "solar_system_id": choice.solar_system_id,
                            "spawn_index": choice.spawn_index,
                            "method_index": choice.method_index,
                        });
                        match Self::call_mutating(client, "respawn_at", args).await {
                            Ok(reply) => {
                                self.last_action = Some(("respawn_at", Instant::now()));
                                self.active_phase = false;
                                self.reported_no_emergency = None;
                                self.last_error_key = None;
                                options.log_decision(
                                    "auto_respawned",
                                    json!({
                                        "title": choice.title,
                                        "method": choice.method,
                                        "solar_system_id": choice.solar_system_id,
                                        "solar_system_name": choice.solar_system_name,
                                        "spawn_index": choice.spawn_index,
                                        "method_index": choice.method_index,
                                        "reply": reply,
                                    }),
                                );
                                options.say(&format!(
                                    "respawning at {} in {}",
                                    choice.title, choice.solar_system_name
                                ));
                            }
                            Err(err) if is_character_scope_refusal(&err) => {
                                self.note_scope_denied("respawn_at", &err, options);
                            }
                            Err(err) if is_respawn_transition_err(&err, "not_choosing") => {}
                            Err(err) => {
                                self.last_action = Some(("respawn_at", Instant::now()));
                                self.note_error("respawn_at", &err, options);
                            }
                        }
                    } else {
                        self.active_phase = true;
                        let offered: Vec<Value> = state["locations"]
                            .as_array()
                            .into_iter()
                            .flatten()
                            .map(|loc| {
                                json!({
                                    "title": loc["title"],
                                    "method": loc["method"],
                                    "solar_system_id": loc["solar_system_id"],
                                    "solar_system_name": loc["solar_system_name"],
                                    "available": loc["available"],
                                })
                            })
                            .collect();
                        let key = serde_json::to_string(&offered).unwrap_or_default();
                        if self.reported_no_emergency.as_deref() != Some(key.as_str()) {
                            self.reported_no_emergency = Some(key);
                            options.log_decision(
                                "auto_respawn_no_emergency_shell",
                                json!({
                                    "offered": offered,
                                    "reason": "no available Emergency Shell on respawn map; refusing to pick a Creche silently",
                                }),
                            );
                            options.say(
                                "respawn map has no available Emergency Shell; waiting instead of picking a Creche silently",
                            );
                        }
                    }
                    return true;
                }
                _ => {
                    self.active_phase = false;
                    self.current_phase = None;
                }
            }
        }

        if !check_char_select {
            return false;
        }
        let chars = match client.call("list_characters", json!({})).await {
            Ok(v) => v,
            Err(err) => {
                let low = format!("{err:#}").to_ascii_lowercase();
                if low.contains("no_character") || low.contains("no character") {
                    self.current_phase = Some("no_character".to_owned());
                    self.char_select_action = None;
                    self.char_select_wait_reason = None;
                    self.char_select_count = None;
                }
                return false;
            }
        };
        if !chars["in_game"].is_null() {
            return false;
        }
        self.current_phase = Some("character_select".to_owned());
        let char_count = chars["characters"].as_array().map_or(0, Vec::len);
        self.char_select_count = Some(char_count);
        if let Some(choice) = pick_character_to_enter(&chars, preferred_name, preferred_id) {
            if self.scope_denied {
                self.char_select_action = Some("waiting");
                self.char_select_wait_reason = Some("missing_character_scope".to_owned());
                return true;
            }
            self.char_select_action = Some("auto_enter");
            self.char_select_wait_reason = None;
            if self.cooling_down("enter_game") {
                return true;
            }
            match Self::call_mutating(
                client,
                "enter_game",
                json!({"character_id": choice.character_id}),
            )
            .await
            {
                Ok(reply) => {
                    self.last_action = Some(("enter_game", Instant::now()));
                    self.reported_ambiguous_chars = false;
                    self.last_error_key = None;
                    options.log_decision(
                        "auto_enter_game",
                        json!({
                            "character_id": choice.character_id,
                            "name": choice.name,
                            "reply": reply,
                        }),
                    );
                    options.say(&format!(
                        "character select detected; entering game as {} ({})",
                        choice.name, choice.character_id
                    ));
                }
                Err(err) if is_character_scope_refusal(&err) => {
                    self.note_scope_denied("enter_game", &err, options);
                    self.char_select_action = Some("waiting");
                    self.char_select_wait_reason = Some("missing_character_scope".to_owned());
                }
                Err(err) if is_respawn_transition_err(&err, "already_in_game") => {}
                Err(err) => {
                    self.last_action = Some(("enter_game", Instant::now()));
                    self.note_error("enter_game", &err, options);
                }
            }
        } else {
            self.char_select_action = Some("waiting");
            self.char_select_wait_reason = Some(if char_count > 1 {
                "multiple_characters".to_owned()
            } else {
                "no_matching_character".to_owned()
            });
            if !self.reported_ambiguous_chars {
                self.reported_ambiguous_chars = true;
                options.log_decision(
                    "auto_enter_game_ambiguous",
                    json!({
                        "preferred_name": preferred_name,
                        "preferred_id": preferred_id,
                        "characters": chars["characters"],
                    }),
                );
                options.say(
                    "character select detected, but multiple characters or no matching preference; waiting without guessing",
                );
            }
        }
        true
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

    #[tokio::test(start_paused = true)]
    async fn auto_respawn_severs_and_prefers_emergency_shell_over_creche() {
        let dir = tempfile::tempdir().unwrap();
        let log_path = dir.path().join("watch.ndjson");
        let opts = RunOptions {
            log: Some(LogSink::spawn(&log_path, "test").unwrap()),
            ..RunOptions::default()
        };
        let mut client = MockClient::new();
        client.push_reply(
            "get_respawn_state",
            json!({
                "phase": "death_screen",
                "death": {
                    "title": "Shell Destroyed",
                    "died_at": 1700000000,
                    "solar_system_name": "TEST-1",
                    "cause": "hull_loss"
                },
                "locations": null
            }),
        );
        client.set_default("sever_connection", json!({"issued": true, "pending": true}));
        client.push_reply(
            "get_respawn_state",
            json!({
                "phase": "choosing_location",
                "death": null,
                "locations": [
                    {
                        "solar_system_id": 1001,
                        "solar_system_name": "CRECHE-SYS",
                        "title": "Creche",
                        "method": "creche",
                        "spawn_index": 0,
                        "method_index": 0,
                        "available": true,
                        "ship_type_id": null
                    },
                    {
                        "solar_system_id": 2002,
                        "solar_system_name": "HOME-SYS",
                        "title": "Emergency Shell",
                        "method": "emergency_shell",
                        "spawn_index": 1,
                        "method_index": 2,
                        "available": true,
                        "ship_type_id": 500
                    }
                ]
            }),
        );
        client.set_default(
            "respawn_at",
            json!({"issued": true, "pending": true, "solar_system_name": "HOME-SYS"}),
        );

        let mut auto = AutoRespawn::default();
        assert!(auto.handle_respawn_or_char_select(&mut client, None, None, true, &opts).await);
        // Advance past cooldown for the next phase transition.
        tokio::time::advance(AUTO_RESPAWN_COOLDOWN + Duration::from_secs(1)).await;
        assert!(auto.handle_respawn_or_char_select(&mut client, None, None, true, &opts).await);

        let sever_calls: Vec<_> = client
            .history()
            .iter()
            .filter(|c| c.command == "sever_connection")
            .collect();
        assert_eq!(sever_calls.len(), 1);
        let respawn_calls: Vec<_> = client
            .history()
            .iter()
            .filter(|c| c.command == "respawn_at")
            .collect();
        assert_eq!(respawn_calls.len(), 1);
        assert_eq!(
            respawn_calls[0].arguments,
            json!({"solar_system_id": 2002, "spawn_index": 1, "method_index": 2})
        );

        if let Some(sink) = opts.log.as_ref() {
            sink.flush();
        }
        drop(opts);
        let logged = std::fs::read_to_string(&log_path).unwrap();
        assert!(logged.contains("\"name\":\"auto_respawn_severed\""), "{logged}");
        assert!(logged.contains("\"name\":\"auto_respawned\"") && logged.contains("HOME-SYS"), "{logged}");
    }

    #[tokio::test(start_paused = true)]
    async fn auto_respawn_reports_and_never_picks_creche_when_no_emergency_shell_available() {
        let dir = tempfile::tempdir().unwrap();
        let log_path = dir.path().join("watch.ndjson");
        let opts = RunOptions {
            log: Some(LogSink::spawn(&log_path, "test").unwrap()),
            ..RunOptions::default()
        };
        let mut client = MockClient::new();
        client.set_default(
            "get_respawn_state",
            json!({
                "phase": "choosing_location",
                "death": null,
                "locations": [
                    {
                        "solar_system_id": 1001,
                        "solar_system_name": "CRECHE-SYS",
                        "title": "Creche",
                        "method": "creche",
                        "spawn_index": 0,
                        "method_index": 0,
                        "available": true,
                        "ship_type_id": null
                    },
                    {
                        "solar_system_id": 2002,
                        "solar_system_name": "HOME-SYS",
                        "title": "Emergency Shell",
                        "method": "emergency_shell",
                        "spawn_index": 1,
                        "method_index": 0,
                        "available": false,
                        "ship_type_id": null
                    }
                ]
            }),
        );

        let mut auto = AutoRespawn::default();
        assert!(auto.handle_respawn_or_char_select(&mut client, None, None, true, &opts).await);
        // Repeated tick with the same locations stays deduped and still never calls respawn_at.
        assert!(auto.handle_respawn_or_char_select(&mut client, None, None, true, &opts).await);

        assert!(
            client.history().iter().all(|c| c.command != "respawn_at"),
            "must never call respawn_at when no Emergency Shell is available"
        );
        if let Some(sink) = opts.log.as_ref() {
            sink.flush();
        }
        drop(opts);
        let records: Vec<Value> = std::fs::read_to_string(&log_path)
            .unwrap()
            .lines()
            .filter_map(|l| serde_json::from_str(l).ok())
            .filter(|v: &Value| v["name"] == "auto_respawn_no_emergency_shell")
            .collect();
        assert_eq!(records.len(), 1, "expected deduped single report: {records:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn auto_enter_game_selects_preferred_or_sole_character_and_refuses_ambiguous() {
        let opts = RunOptions::default();

        // 1. Multiple characters + preferred_name -> enters matching character.
        let mut client = MockClient::new();
        client.push_error("get_respawn_state", GameError::new(-32000, "not_in_game", "Not in game"));
        client.set_default(
            "list_characters",
            json!({
                "in_game": null,
                "characters": [
                    {"character_id": 111, "name": "Alpha"},
                    {"character_id": 222, "name": "Bravo"}
                ]
            }),
        );
        client.set_default(
            "enter_game",
            json!({"issued": true, "pending": true, "character_id": 222}),
        );
        let mut auto = AutoRespawn::default();
        assert!(
            auto.handle_respawn_or_char_select(&mut client, Some("bravo"), None, true, &opts)
                .await
        );
        let enters: Vec<_> = client.history().iter().filter(|c| c.command == "enter_game").collect();
        assert_eq!(enters.len(), 1);
        assert_eq!(enters[0].arguments, json!({"character_id": 222}));

        // 2. Multiple characters + no preference -> never guesses.
        let mut ambig = MockClient::new();
        ambig.set_default("get_respawn_state", json!({"phase": "none", "death": null, "locations": null}));
        ambig.set_default(
            "list_characters",
            json!({
                "in_game": null,
                "characters": [
                    {"character_id": 111, "name": "Alpha"},
                    {"character_id": 222, "name": "Bravo"}
                ]
            }),
        );
        let mut auto2 = AutoRespawn::default();
        assert!(auto2.handle_respawn_or_char_select(&mut ambig, None, None, true, &opts).await);
        assert!(ambig.history().iter().all(|c| c.command != "enter_game"));

        // 3. Already in game -> returns false so normal error handling runs.
        let mut ingame = MockClient::new();
        ingame.set_default("get_respawn_state", json!({"phase": "none", "death": null, "locations": null}));
        ingame.set_default(
            "list_characters",
            json!({"in_game": 111, "characters": [{"character_id": 111, "name": "Alpha"}]}),
        );
        let mut auto3 = AutoRespawn::default();
        assert!(!auto3.handle_respawn_or_char_select(&mut ingame, Some("Alpha"), None, true, &opts).await);
    }

    #[tokio::test(start_paused = true)]
    async fn auto_respawn_latches_scope_refusal_without_retrying() {
        let dir = tempfile::tempdir().unwrap();
        let log_path = dir.path().join("watch.ndjson");
        let opts = RunOptions {
            log: Some(LogSink::spawn(&log_path, "test").unwrap()),
            ..RunOptions::default()
        };
        let mut client = MockClient::new();
        client.set_default(
            "get_respawn_state",
            json!({"phase": "death_screen", "death": {"title": "Dead"}, "locations": null}),
        );
        client.push_error(
            "sever_connection",
            GameError::new(-32003, "scope_required", "Command sever_connection requires scope character"),
        );

        let mut auto = AutoRespawn::default();
        assert!(auto.handle_respawn_or_char_select(&mut client, None, None, true, &opts).await);
        tokio::time::advance(AUTO_RESPAWN_COOLDOWN + Duration::from_secs(5)).await;
        assert!(auto.handle_respawn_or_char_select(&mut client, None, None, true, &opts).await);

        let sever_calls = client
            .history()
            .iter()
            .filter(|c| c.command == "sever_connection")
            .count();
        assert_eq!(sever_calls, 1, "scope refusal must latch without retrying");
        if let Some(sink) = opts.log.as_ref() {
            sink.flush();
        }
        drop(opts);
        let records: Vec<Value> = std::fs::read_to_string(&log_path)
            .unwrap()
            .lines()
            .filter_map(|l| serde_json::from_str(l).ok())
            .filter(|v: &Value| v["name"] == "auto_respawn_scope_missing")
            .collect();
        assert_eq!(records.len(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn auto_respawn_stays_active_from_dying_through_death_screen() {
        let opts = RunOptions::default();
        let mut client = MockClient::new();
        client.push_reply("get_respawn_state", json!({"phase": "dying", "death": null, "locations": null}));
        client.push_reply(
            "get_respawn_state",
            json!({"phase": "death_screen", "death": {"title": "Self-destructed"}, "locations": null}),
        );
        client.push_reply("get_respawn_state", json!({"phase": "none", "death": null, "locations": null}));
        client.set_default("sever_connection", json!({"ok": true}));

        let mut auto = AutoRespawn::default();
        assert!(auto.handle_respawn_or_char_select(&mut client, None, None, false, &opts).await);
        assert!(auto.is_active(), "must stay active after dying phase so next tick polls death_screen");
        assert!(auto.handle_respawn_or_char_select(&mut client, None, None, false, &opts).await);
        assert!(auto.is_active());
        assert_eq!(
            client
                .history()
                .iter()
                .filter(|c| c.command == "sever_connection")
                .count(),
            1,
            "must call sever_connection as soon as phase transitions to death_screen"
        );
        assert!(!auto.handle_respawn_or_char_select(&mut client, None, None, false, &opts).await);
        assert!(!auto.is_active(), "must clear active_phase once respawn finishes");

        // Live-looking periodic probe catches death_screen, latches active_phase, and hands off
        // to handle_respawn_or_char_select to complete choosing_location -> respawn_at.
        let mut live_client = MockClient::new();
        live_client.push_reply(
            "get_respawn_state",
            json!({"phase": "death_screen", "death": {"title": "Self-destructed"}, "locations": null}),
        );
        live_client.push_reply(
            "get_respawn_state",
            json!({
                "phase": "choosing_location",
                "death": null,
                "locations": [{
                    "solar_system_id": 2002,
                    "solar_system_name": "HOME-1",
                    "title": "Emergency Shell",
                    "method": "emergency_shell",
                    "spawn_index": 0,
                    "method_index": 1,
                    "available": true,
                    "ship_type_id": 500
                }]
            }),
        );
        live_client.set_default("sever_connection", json!({"ok": true}));
        live_client.set_default("respawn_at", json!({"issued": true}));

        let mut live_auto = AutoRespawn::default();
        assert!(live_auto.probe_death_screen_only(&mut live_client, &opts).await);
        assert!(
            live_auto.is_active(),
            "probe_death_screen_only must latch active_phase after death_screen"
        );
        assert!(
            live_auto
                .handle_respawn_or_char_select(&mut live_client, None, None, false, &opts)
                .await
        );
        assert!(
            !live_auto.is_active(),
            "active_phase must clear once respawn_at succeeds"
        );
        assert_eq!(
            live_client
                .history()
                .iter()
                .filter(|c| c.command == "sever_connection")
                .count(),
            1
        );
        assert_eq!(
            live_client
                .history()
                .iter()
                .filter(|c| c.command == "respawn_at")
                .count(),
            1
        );
    }

    #[tokio::test]
    async fn session_state_tracker_distinguishes_confirmed_character_select_from_no_character() {
        let opts = RunOptions::default();

        // 1. Client answering no_character to list_characters records "no_character", NOT "character_select".
        let mut nc_client = MockClient::new();
        nc_client.push_error("get_respawn_state", GameError::new(-32000, "no_character", "No character is in session"));
        nc_client.push_error("list_characters", GameError::new(-32000, "no_character", "No character is in session"));
        let mut auto_nc = AutoRespawn::default();
        assert!(!auto_nc.handle_respawn_or_char_select(&mut nc_client, Some("PilotA"), None, true, &opts).await);
        assert_eq!(auto_nc.session_state_payload(), Some(json!({"state": "no_character"})));

        // 2. Confirmed character_select with ambiguous characters reports action=waiting and count.
        let mut cs_client = MockClient::new();
        cs_client.push_error("get_respawn_state", GameError::new(-32000, "no_character", "No character is in session"));
        cs_client.set_default(
            "list_characters",
            json!({
                "in_game": null,
                "characters": [
                    {"character_id": 1001, "name": "Alpha"},
                    {"character_id": 1002, "name": "Beta"}
                ]
            }),
        );
        let mut auto_cs = AutoRespawn::default();
        assert!(auto_cs.handle_respawn_or_char_select(&mut cs_client, None, None, true, &opts).await);
        let payload = auto_cs.session_state_payload().unwrap();
        assert_eq!(payload["state"], "character_select");
        assert_eq!(payload["action"], "waiting");
        assert_eq!(payload["wait_reason"], "multiple_characters");
        assert_eq!(payload["characters_count"], 2);

        // 3. Tracker emits on change, repeats after 60 s out of game, and emits once on in_game.
        let mut tracker = SessionStateTracker::default();
        let t0 = Instant::now();
        assert!(tracker.update(json!({"state": "in_game"}), t0).is_none());
        assert!(tracker.update(json!({"state": "no_character"}), t0 + Duration::from_secs(1)).is_some());
        assert!(tracker.update(json!({"state": "no_character"}), t0 + Duration::from_secs(30)).is_none());
        assert!(tracker.update(json!({"state": "no_character"}), t0 + Duration::from_secs(62)).is_some());
        assert_eq!(
            tracker.update(json!({"state": "in_game"}), t0 + Duration::from_secs(70)),
            Some(json!({"state": "in_game"}))
        );
        assert!(tracker.update(json!({"state": "in_game"}), t0 + Duration::from_secs(140)).is_none());
    }

    #[tokio::test]
    async fn respawn_refuses_unlisted_or_unknown_loadout_without_self_destruct() {
        let opts = RunOptions::default();

        // 1. Unlisted module is named in the refusal and self_destruct is not called.
        let mut client = MockClient::new();
        client.set_default("get_ship_state", json!({"in_space": true, "ship_item_id": 100}));
        client.set_default(
            "list_modules",
            json!({"modules": [{"type_name": "Mining Laser"}]}),
        );
        client.set_default("list_cargo", json!({"items": []}));
        let err = execute_respawn_with_poll(
            &mut client,
            "Emergency Shell",
            None,
            &BTreeMap::new(),
            &BTreeMap::new(),
            Some(5),
            Duration::from_millis(1),
            &opts,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("Mining Laser"), "unexpected error: {err}");
        assert!(client.history().iter().all(|c| c.command != "self_destruct"));

        // 2. Module count above allowed count is refused.
        let mut client = MockClient::new();
        client.set_default("get_ship_state", json!({"in_space": true, "ship_item_id": 100}));
        client.set_default(
            "list_modules",
            json!({"modules": [{"type_name": "Thruster"}, {"type_name": "Thruster"}]}),
        );
        client.set_default("list_cargo", json!({"items": []}));
        let allowed_mods = BTreeMap::from([("Thruster".to_owned(), 1)]);
        let err = execute_respawn_with_poll(
            &mut client,
            "Emergency Shell",
            None,
            &allowed_mods,
            &BTreeMap::new(),
            Some(5),
            Duration::from_millis(1),
            &opts,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("Thruster"), "unexpected error: {err}");
        assert!(client.history().iter().all(|c| c.command != "self_destruct"));

        // 3. Unlisted cargo good is named in the refusal and self_destruct is not called.
        let mut client = MockClient::new();
        client.set_default("get_ship_state", json!({"in_space": true, "ship_item_id": 100}));
        client.set_default("list_modules", json!({"modules": []}));
        client.set_default(
            "list_cargo",
            json!({"items": [{"type_name": "Salvage Crate", "quantity": 2.0}]}),
        );
        let err = execute_respawn_with_poll(
            &mut client,
            "Emergency Shell",
            None,
            &BTreeMap::new(),
            &BTreeMap::new(),
            Some(5),
            Duration::from_millis(1),
            &opts,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("Salvage Crate"), "unexpected error: {err}");
        assert!(client.history().iter().all(|c| c.command != "self_destruct"));

        // 4. Unknown cargo quantity is not treated as zero.
        let mut client = MockClient::new();
        client.set_default("get_ship_state", json!({"in_space": true, "ship_item_id": 100}));
        client.set_default("list_modules", json!({"modules": []}));
        client.set_default(
            "list_cargo",
            json!({"items": [{"type_name": "D-Fuel", "quantity": null}]}),
        );
        let allowed_cargo = BTreeMap::from([("D-Fuel".to_owned(), 100.0)]);
        let err = execute_respawn_with_poll(
            &mut client,
            "Emergency Shell",
            None,
            &BTreeMap::new(),
            &allowed_cargo,
            Some(5),
            Duration::from_millis(1),
            &opts,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("D-Fuel"), "unexpected error: {err}");
        assert!(client.history().iter().all(|c| c.command != "self_destruct"));

        // 5. Failure to list modules or cargo refuses before self_destruct.
        let mut client = MockClient::new();
        client.set_default("get_ship_state", json!({"in_space": true, "ship_item_id": 100}));
        client.push_error("list_modules", GameError::new(-32000, "unavailable", "modules unavailable"));
        client.set_default("list_cargo", json!({"items": []}));
        let err = execute_respawn_with_poll(
            &mut client,
            "Emergency Shell",
            None,
            &BTreeMap::new(),
            &BTreeMap::new(),
            Some(5),
            Duration::from_millis(1),
            &opts,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("modules"), "unexpected error: {err}");
        assert!(client.history().iter().all(|c| c.command != "self_destruct"));

        let mut client = MockClient::new();
        client.set_default("get_ship_state", json!({"in_space": true, "ship_item_id": 100}));
        client.set_default("list_modules", json!({"modules": []}));
        client.push_error("list_cargo", GameError::new(-32000, "unavailable", "cargo unavailable"));
        let err = execute_respawn_with_poll(
            &mut client,
            "Emergency Shell",
            None,
            &BTreeMap::new(),
            &BTreeMap::new(),
            Some(5),
            Duration::from_millis(1),
            &opts,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("cargo"), "unexpected error: {err}");
        assert!(client.history().iter().all(|c| c.command != "self_destruct"));

        // 6. Missing `items` array in list_cargo reply is refused.
        let mut client = MockClient::new();
        client.set_default("get_ship_state", json!({"in_space": true, "ship_item_id": 100}));
        client.set_default("list_modules", json!({"modules": []}));
        client.set_default("list_cargo", json!({}));
        assert!(
            execute_respawn_with_poll(
                &mut client,
                "Emergency Shell",
                None,
                &BTreeMap::new(),
                &BTreeMap::new(),
                Some(5),
                Duration::from_millis(1),
                &opts,
            )
            .await
            .is_err()
        );
        assert!(client.history().iter().all(|c| c.command != "self_destruct"));
    }

    #[tokio::test]
    async fn respawn_destroys_waits_for_map_wakes_and_requires_new_ship_id() {
        let opts = RunOptions::default();
        let mut client = MockClient::new();
        client.push_reply("get_ship_state", json!({"in_space": true, "ship_item_id": 100}));
        client.push_reply("get_ship_state", json!({"in_space": true, "ship_item_id": 100}));
        client.push_reply("get_ship_state", json!({"in_space": true, "ship_item_id": 0}));
        client.set_default("get_ship_state", json!({"in_space": true, "ship_item_id": 200}));
        client.set_default(
            "list_modules",
            json!({"modules": [{"type_name": "Thruster"}]}),
        );
        client.set_default(
            "list_cargo",
            json!({"items": [{"type_name": "D-Fuel", "quantity": 5.0}]}),
        );
        client.set_default("self_destruct", json!({"outcome": "accepted", "asked": false}));
        client.push_reply("get_respawn_state", json!({"phase": "dying", "locations": null}));
        client.push_reply("get_respawn_state", json!({"phase": "death_screen", "locations": null}));
        client.set_default("sever_connection", json!({"issued": true}));
        client.push_reply(
            "get_respawn_state",
            json!({
                "phase": "choosing_location",
                "locations": [
                    {
                        "solar_system_id": 1001,
                        "solar_system_name": "SYS-A",
                        "title": "Creche",
                        "method": "creche",
                        "spawn_index": 0,
                        "method_index": 0,
                        "available": true
                    },
                    {
                        "solar_system_id": 1002,
                        "solar_system_name": "SYS-B",
                        "title": "Emergency Shell",
                        "method": "shell",
                        "spawn_index": 1,
                        "method_index": 2,
                        "available": true
                    }
                ]
            }),
        );
        client.set_default("respawn_at", json!({"issued": true}));

        let allowed_mods = BTreeMap::from([("Thruster".to_owned(), 1)]);
        let allowed_cargo = BTreeMap::from([("D-Fuel".to_owned(), 5.0)]);
        let result = execute_respawn_with_poll(
            &mut client,
            "Emergency Shell",
            Some("SYS-B"),
            &allowed_mods,
            &allowed_cargo,
            Some(5),
            Duration::from_millis(1),
            &opts,
        )
        .await
        .unwrap();

        assert_eq!(result["old_ship_id"], 100);
        assert_eq!(result["new_ship_id"], 200);
        assert_eq!(result["solar_system_id"], 1002);
        assert_eq!(result["spawn_index"], 1);
        assert_eq!(result["method_index"], 2);

        let history: Vec<&str> = client.history().iter().map(|c| c.command.as_str()).collect();
        let sd_pos = history.iter().position(|&c| c == "self_destruct").unwrap();
        let sev_pos = history.iter().position(|&c| c == "sever_connection").unwrap();
        let resp_pos = history.iter().position(|&c| c == "respawn_at").unwrap();
        assert!(sd_pos < sev_pos && sev_pos < resp_pos, "unexpected order: {history:?}");

        let sd_call = client.history().iter().find(|c| c.command == "self_destruct").unwrap();
        assert_eq!(sd_call.arguments, json!({"confirm": true}));
        let resp_call = client.history().iter().find(|c| c.command == "respawn_at").unwrap();
        assert_eq!(
            resp_call.arguments,
            json!({
                "solar_system_id": 1002,
                "spawn_index": 1,
                "method_index": 2,
            })
        );
    }

    #[tokio::test]
    async fn respawn_fails_immediately_when_self_destruct_is_refused() {
        let opts = RunOptions::default();
        let mut client = MockClient::new();
        client.set_default("get_ship_state", json!({"in_space": true, "ship_item_id": 100}));
        client.set_default("list_modules", json!({"modules": []}));
        client.set_default("list_cargo", json!({"items": []}));
        client.set_default("self_destruct", json!({"outcome": "refused", "asked": true}));

        let err = execute_respawn_with_poll(
            &mut client,
            "Emergency Shell",
            None,
            &BTreeMap::new(),
            &BTreeMap::new(),
            Some(5),
            Duration::from_millis(1),
            &opts,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("refused"), "unexpected error: {err}");
        assert!(client.history().iter().all(|c| c.command != "get_respawn_state"));
        assert!(client.history().iter().all(|c| c.command != "respawn_at"));
    }

    #[test]
    fn raw_self_destruct_remains_refused() {
        assert!(crate::lint::is_forbidden_raw_command("self_destruct"));
    }
}

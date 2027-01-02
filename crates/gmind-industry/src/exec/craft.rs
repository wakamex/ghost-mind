//! Jobs in printers and other facilities.

use gmind_spec::industry_types::{IndustrySlot, find_slot, module_target_machine_key, parse_industry_slots};
use crate::exec::can::{is_split_space_error, roomy_holds_for_item};
use crate::exec::dock::{is_full_hold_error, room_needed_m3};
use crate::runner::RunOptions;
use crate::step::{FlightTo, Step};
use anyhow::{Context, Result, bail, ensure};
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::time::Duration;

/// Fatal error prefix when `craft` with `leave: true` cannot start all requested runs in one job.
pub const CRAFT_LEAVE_SHORT_PREFIX: &str = "craft with leave: true ";

/// Maximum `move_to_container` transfers attempted to consolidate fragmented free cargo space
/// across general holds when `collect_output` hits `DestinationFull`.
const MAX_CONSOLIDATE_MOVES: usize = 12;

/// Collects a finished industry job's output from `module_id`.
///
/// On `DestinationFull`:
/// 1. If another non-dedicated cargo container already has enough free space (`>= required_m3`),
///    retries `collect_output` directly with `destination_id`.
/// 2. If total free space across multiple non-dedicated holds is `>= required_m3` but fragmented
///    so no single hold fits an indivisible output (for example `free 8.71, required 8` split
///    across three holds), moves stacks out of the roomiest hold into the other holds via
///    `move_to_container` and retries `collect_output` with `destination_id`.
///
/// Returns `Ok(Value::Null)` when the facility already has no active job.
pub async fn collect_output(
    client: &mut impl GhostClient,
    module_id: &Value,
    options: &RunOptions,
) -> Result<Value> {
    let first = client.call("collect_output", json!({"module_id": module_id})).await;
    let err = match first {
        Ok(collected) => return Ok(collected),
        Err(err) if is_no_active_job_error(&err.to_string()) => return Ok(Value::Null),
        Err(err) => err,
    };
    let reason = err.to_string();
    if !is_full_hold_error(&reason) {
        return Err(err);
    }
    let Ok(cargo) = client.call("list_cargo", json!({})).await else {
        return Err(err);
    };
    let required_m3 = room_needed_m3(&reason);
    let max_general_cap = cargo["containers"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|c| c["dedicated"] != true)
        .filter_map(|c| c["capacity"].as_f64().filter(|cap| cap.is_finite() && *cap > 0.0))
        .fold(0.0f64, f64::max);
    if let Some(req) = required_m3
        && max_general_cap > 0.0
        && req > max_general_cap + 1e-4
    {
        options.log_decision(
            "craft_output_too_large",
            json!({
                "module_id": module_id,
                "required_m3": (req * 100.0).round() / 100.0,
                "largest_container_m3": (max_general_cap * 100.0).round() / 100.0,
            }),
        );
        bail!(
            "{CRAFT_OUTPUT_TOO_LARGE_PREFIX}: finished job on module {module_id} requires {req:.1} m3, larger than largest cargo container ({max_general_cap:.1} m3); install directly with from_module or clear the printer with finish_orders (jettison_uncollectable: true)"
        );
    }
    let mut containers: Vec<(u64, f64)> = cargo["containers"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|c| c["dedicated"] != true)
        .filter_map(|c| {
            let id = c["container_id"]
                .as_u64()
                .or_else(|| c["container_id"].as_str()?.parse().ok())
                .filter(|&id| id != 0)?;
            let free = c["free"].as_f64().filter(|f| f.is_finite())?.max(0.0);
            Some((id, free))
        })
        .collect();
    if containers.is_empty() {
        return Err(err);
    }
    let total_free: f64 = containers.iter().map(|(_, free)| *free).sum();
    if let Some(req) = required_m3
        && total_free + 1e-4 < req
    {
        return Err(err);
    }
    containers.sort_by(|a, b| b.1.total_cmp(&a.1));

    // Phase 1: try any general container that already has >= required_m3 free.
    for &(dest_id, free) in &containers {
        if free <= 0.0 || required_m3.is_some_and(|req| free + 1e-4 < req) {
            continue;
        }
        match client
            .call("collect_output", json!({"module_id": module_id, "destination_id": dest_id}))
            .await
        {
            Ok(collected) => {
                options.log_decision(
                    "collect_output_rerouted",
                    json!({
                        "module_id": module_id,
                        "destination_id": dest_id,
                        "free_m3": (free * 100.0).round() / 100.0,
                        "required_m3": required_m3,
                    }),
                );
                return Ok(collected);
            }
            Err(e) if is_no_active_job_error(&e.to_string()) => return Ok(Value::Null),
            Err(e) if is_full_hold_error(&e.to_string()) => continue,
            Err(e) => return Err(e),
        }
    }

    // Phase 2: total free space >= required_m3, but fragmented across >= 2 general containers.
    // Consolidate stacks out of the roomiest hold into the other holds, then collect there.
    let Some(req) = required_m3 else {
        return Err(err);
    };
    if containers.len() < 2 || containers[0].1 + 1e-4 >= req {
        return Err(err);
    }
    let (target_id, mut target_free) = containers[0];
    let mut others = containers[1..].to_vec();

    struct Movable {
        id: u64,
        vol: f64,
        qty: f64,
    }
    let mut movables: Vec<Movable> = cargo["items"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|it| {
            it["container_id"]
                .as_u64()
                .or_else(|| it["container_id"].as_str()?.parse().ok())
                == Some(target_id)
        })
        .filter_map(|it| {
            let id = it["item_id"]
                .as_u64()
                .or_else(|| it["item_id"].as_str()?.parse().ok())?;
            let vol = it["volume"].as_f64().filter(|v| v.is_finite() && *v > 1e-6)?;
            let qty = it["quantity"].as_f64().filter(|q| q.is_finite() && *q > 0.0)?;
            Some(Movable { id, vol, qty })
        })
        .collect();
    movables.sort_by(|a, b| b.vol.total_cmp(&a.vol));

    let mut moves = 0usize;
    let mut any_pending = false;
    while target_free + 1e-4 < req && moves < MAX_CONSOLIDATE_MOVES {
        // Prefer moving a whole stack that fits in another hold.
        if let Some((m_idx, o_idx)) = movables.iter().enumerate().find_map(|(mi, m)| {
            others
                .iter()
                .enumerate()
                .find(|(_, (_, ofree))| m.vol <= *ofree + 1e-6)
                .map(|(oi, _)| (mi, oi))
        }) {
            let item = &movables[m_idx];
            let dest_id = others[o_idx].0;
            match client
                .call("move_to_container", json!({"item_id": item.id, "container_id": dest_id}))
                .await
            {
                Ok(reply) => {
                    any_pending |= reply["pending"] == true;
                    let vol = item.vol;
                    target_free += vol;
                    others[o_idx].1 = (others[o_idx].1 - vol).max(0.0);
                    movables.remove(m_idx);
                    moves += 1;
                }
                Err(_) => {
                    // Drop non-movable/locked stack so we never spin on it or fall through to partial split.
                    movables.remove(m_idx);
                }
            }
            continue;
        }
        // Otherwise split a divisible stack (quantity > 1) into the roomiest remaining other hold.
        let need_m3 = (req - target_free).max(0.0);
        let Some((o_idx, &(_, max_other_free))) = others
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.1.total_cmp(&b.1.1))
            .filter(|(_, (_, free))| *free > 1e-4)
        else {
            break;
        };
        let dest_id = others[o_idx].0;
        let partial = movables.iter().enumerate().find_map(|(mi, m)| {
            if m.qty <= 1.0 {
                return None;
            }
            let unit_vol = m.vol / m.qty;
            if unit_vol <= 0.0 || unit_vol > max_other_free {
                return None;
            }
            let want_m3 = need_m3.min(max_other_free) + 1e-4;
            let move_qty = if m.qty.fract().abs() < 1e-6 {
                let whole_fit = (max_other_free / unit_vol).floor();
                let whole_need = (want_m3 / unit_vol).ceil();
                whole_need.min(whole_fit)
            } else {
                (want_m3 / unit_vol).min((max_other_free / unit_vol) * 0.995)
            };
            (move_qty > 0.0 && move_qty < m.qty).then_some((mi, move_qty, move_qty * unit_vol))
        });
        let Some((m_idx, move_qty, moved_vol)) = partial else {
            break;
        };
        let item_id = movables[m_idx].id;
        match client
            .call(
                "move_to_container",
                json!({"item_id": item_id, "container_id": dest_id, "quantity": move_qty}),
            )
            .await
        {
            Ok(reply) => {
                any_pending |= reply["pending"] == true;
                target_free += moved_vol;
                others[o_idx].1 = (others[o_idx].1 - moved_vol).max(0.0);
                movables[m_idx].qty -= move_qty;
                movables[m_idx].vol = (movables[m_idx].vol - moved_vol).max(0.0);
                moves += 1;
            }
            Err(_) => {
                movables.remove(m_idx);
            }
        }
    }

    if moves > 0 && target_free + 1e-4 >= req {
        if any_pending {
            let step = options.poll_interval.min(std::time::Duration::from_millis(250));
            for _ in 0..6 {
                let _ = client.wait_event(&[], step).await;
                let Ok(refreshed) = client.call("list_cargo", json!({})).await else {
                    break;
                };
                let live_free = refreshed["containers"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .find(|c| {
                        c["container_id"]
                            .as_u64()
                            .or_else(|| c["container_id"].as_str()?.parse().ok())
                            == Some(target_id)
                    })
                    .and_then(|c| c["free"].as_f64())
                    .unwrap_or(0.0);
                if live_free + 1e-4 >= req {
                    break;
                }
            }
        }
        match client
            .call("collect_output", json!({"module_id": module_id, "destination_id": target_id}))
            .await
        {
            Ok(collected) => {
                options.log_decision(
                    "collect_output_consolidated",
                    json!({
                        "module_id": module_id,
                        "destination_id": target_id,
                        "moves": moves,
                        "free_m3": (target_free * 100.0).round() / 100.0,
                        "required_m3": req,
                    }),
                );
                return Ok(collected);
            }
            Err(e) if is_no_active_job_error(&e.to_string()) => return Ok(Value::Null),
            Err(e) => return Err(e),
        }
    }
    Err(err)
}

/// Minimum total cargo stacks and mergeable same-container duplicate stacks before `stack_all`
/// runs once at the start of a multi-batch craft chain. Live logs (n=581) show `collect_output`
/// scales by ~8-11 ms/stack (median 1.21 s at <50 stacks vs 3.79 s at 350-399 stacks).
const CRAFT_STACK_ALL_MIN_STACKS: usize = 100;
const CRAFT_STACK_ALL_MIN_SPLIT: usize = 40;

/// Returns `Some((total_stacks, mergeable_split_stacks))` when a hold is badly split enough that
/// one upfront `stack_all` before a multi-batch craft chain pays for itself on `collect_output`.
/// Counts duplicates per `(container_id, type_name)` because `stack_all` only merges within a
/// container.
pub fn badly_split_cargo(cargo: &Value) -> Option<(usize, usize)> {
    let items = cargo["items"].as_array()?;
    let total = items.len();
    if total < CRAFT_STACK_ALL_MIN_STACKS {
        return None;
    }
    let mut unique = std::collections::HashSet::with_capacity(total);
    for item in items {
        let Some(name) = item["type_name"].as_str() else {
            continue;
        };
        let container_id = item["container_id"].to_string();
        unique.insert((container_id, name));
    }
    let split = total.saturating_sub(unique.len());
    (split >= CRAFT_STACK_ALL_MIN_SPLIT).then_some((total, split))
}

/// Merges a badly split hold via `stack_all` once before a multi-batch craft chain begins. When
/// `wait_for_settle` is true (crafts with `keep` that select explicit `item_ids`), waits briefly
/// for stack counts to stop dropping so `start_job` does not pick stack IDs mid-merge.
pub async fn merge_split_hold_before_craft(
    client: &mut impl GhostClient,
    cargo: &Value,
    wait_for_settle: bool,
    options: &RunOptions,
) -> Option<(usize, usize)> {
    let (total, split) = badly_split_cargo(cargo)?;
    client.call("stack_all", json!({})).await.ok()?;
    if wait_for_settle {
        let step = if options.poll_interval.is_zero() {
            Duration::ZERO
        } else {
            options
                .poll_interval
                .clamp(Duration::from_millis(100), Duration::from_millis(500))
        };
        let mut prev = total;
        for _ in 0..4 {
            if !step.is_zero() {
                #[allow(clippy::disallowed_methods)]
                tokio::time::sleep(step).await;
            }
            let Ok(next_cargo) = client.call("list_cargo", json!({})).await else {
                break;
            };
            let next_count = next_cargo["items"].as_array().map_or(prev, Vec::len);
            if next_count >= prev {
                break;
            }
            prev = next_count;
        }
    }
    options.log_decision(
        "craft_stacked_hold",
        json!({"stacks_before": total, "split_before": split}),
    );
    Some((total, split))
}

/// Starts a job, which takes nothing of the materials that `keep` names. When an input fits nothing else aboard, no
/// job starts. Of more runs than the game takes in one job it starts as many as that, which the answer tells.
///
/// When two trait inputs share the same sole available material (for example Nest r319 C-Salt or Leap r94 Silica),
/// the game without `item_ids` gives every stack of that material to the first input and refuses the second with
/// `Nothing in reach fits`. In that case `start_job` partitions the shared material's stacks (splitting a single
/// merged stack if needed) so the earlier input gets explicit stack IDs in `item_ids` and the later input draws
/// cleanly from the remaining cargo stacks.
pub async fn start_job(
    client: &mut impl GhostClient,
    module_id: &Value,
    recipe_id: u64,
    runs: Option<u64>,
    keep: &[String],
    options: &RunOptions,
) -> Result<Value> {
    start_job_with_exact(client, module_id, recipe_id, runs, keep, false, options).await
}

pub async fn start_job_with_exact(
    client: &mut impl GhostClient,
    module_id: &Value,
    recipe_id: u64,
    runs: Option<u64>,
    keep: &[String],
    exact_runs: bool,
    options: &RunOptions,
) -> Result<Value> {
    let mut job = json!({"module_id": module_id, "recipe_id": recipe_id});
    let mut requested_runs = runs;
    let initial_want = runs.unwrap_or(1).max(1);
    let mut cached_recipe: Option<Value> = None;
    let mut cached_cargo: Option<Value> = None;
    let mut active_plan: Option<StackPlan> = None;
    let mut used_shared_split = false;
    let mut shared_deferral_failed = false;

    if !keep.is_empty() {
        let listed = client.call("list_recipes", job.clone()).await?;
        let cargo = client.call("list_cargo", json!({})).await?;
        let recipe = listed["recipes"]
            .as_array()
            .into_iter()
            .flatten()
            .find(|recipe| recipe["recipe_id"] == recipe_id)
            .cloned()
            .unwrap_or(Value::Null);
        let plan = plan_stacks_inner(&recipe, &cargo, keep, initial_want, true)?;
        if let Some(adj_runs) = plan.adjusted_runs {
            if exact_runs && adj_runs < initial_want {
                bail!(
                    "{CRAFT_LEAVE_SHORT_PREFIX}requires all {initial_want} runs in one job, but aboard stock only allows {adj_runs}"
                );
            }
            requested_runs = Some(adj_runs);
        }
        used_shared_split = plan.split.is_some();
        let stacks = materialize_plan(client, &plan, &cargo, options).await?;
        // (for an empty list the game would pick freely)
        ensure!(!stacks.is_empty(), "the game names no inputs of recipe {recipe_id}");
        job["item_ids"] = json!(stacks);
        cached_recipe = Some(recipe);
        cached_cargo = Some(cargo);
        active_plan = Some(plan);
    }
    if let Some(runs) = requested_runs {
        job["runs"] = json!(runs);
    }
    let mut started = client.call("start_job", job.clone()).await;

    // If a shared-material deferral (with `keep`) hit a short/missing auto-pick or capped below
    // what an explicit distinct-material plan covers, fall back to distinct explicit `item_ids`.
    if let Err(ref err) = started
        && active_plan.as_ref().is_some_and(|p| p.has_deferred)
    {
        let short_or_shared = is_shared_input_refusal(err) || is_auto_pick_short_refusal(err);
        let capped_below_cap = most_runs_limit(err)
            .filter(|(most, cap)| cap.is_none_or(|c| *most < c))
            .map(|(most, _)| most);
        if short_or_shared || capped_below_cap.is_some() {
            if used_shared_split
                && let Ok(listed) = client
                    .call("list_recipes", json!({"module_id": module_id, "recipe_id": recipe_id}))
                    .await
                && let Ok(cargo) = client.call("list_cargo", json!({})).await
                && let Some(recipe) = listed["recipes"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .find(|recipe| recipe["recipe_id"] == recipe_id)
                    .cloned()
            {
                cached_recipe = Some(recipe);
                cached_cargo = Some(cargo);
            }
            if is_auto_pick_short_refusal(err)
                && let Some(recipe) = cached_recipe.take()
            {
                cached_recipe = Some(apply_auto_pick_refusal(recipe, err));
            }
            if let (Some(recipe), Some(cargo)) = (cached_recipe.as_ref(), cached_cargo.as_ref())
                && let Ok(distinct_plan) = plan_stacks_inner(recipe, cargo, keep, initial_want, false)
                && distinct_plan.covers_one_run
                && capped_below_cap.is_none_or(|most| distinct_plan.planned_runs > most)
                && let Ok(stacks) = materialize_plan(client, &distinct_plan, cargo, options).await
                && !stacks.is_empty()
            {
                shared_deferral_failed = short_or_shared;
                requested_runs = runs;
                if let Some(r) = requested_runs {
                    job["runs"] = json!(r);
                } else {
                    job.as_object_mut().map(|o| o.remove("runs"));
                }
                job["item_ids"] = json!(stacks);
                active_plan = Some(distinct_plan);
                started = client.call("start_job", job.clone()).await;
            }
        }
    }

    if let Err(ref err) = started && keep.is_empty() {
        let shared_refusal = is_shared_input_refusal(err);
        let auto_short_refusal = is_auto_pick_short_refusal(err);
        let stock_capped = most_runs_limit(err)
            .filter(|(most, cap)| cap.is_none_or(|c| *most < c))
            .map(|(most, _)| most);
        if (shared_refusal || auto_short_refusal || stock_capped.is_some())
            && let Ok(listed) = client
                .call("list_recipes", json!({"module_id": module_id, "recipe_id": recipe_id}))
                .await
            && let Ok(cargo) = client.call("list_cargo", json!({})).await
            && let Some(recipe) = listed["recipes"]
                .as_array()
                .into_iter()
                .flatten()
                .find(|recipe| recipe["recipe_id"] == recipe_id)
                .cloned()
        {
            let recipe = apply_auto_pick_refusal(recipe, err);
            let (fallback_plan, decision_name) = if shared_refusal {
                (
                    plan_shared_fallback(&recipe, &cargo, initial_want).ok(),
                    "craft_shared_input_partition",
                )
            } else if auto_short_refusal {
                (
                    plan_auto_pick_fallback(&recipe, &cargo, initial_want).ok(),
                    "craft_auto_pick_fallback",
                )
            } else {
                let most = stock_capped.unwrap_or(0);
                (
                    plan_stacks_inner(&recipe, &cargo, &[], initial_want, true)
                        .ok()
                        .filter(|p| p.covers_one_run && p.planned_runs > most),
                    "craft_auto_pick_fallback",
                )
            };
            cached_recipe = Some(recipe);
            cached_cargo = Some(cargo);
            if let Some(plan) = fallback_plan
                && !(exact_runs && plan.adjusted_runs.is_some_and(|r| r < initial_want))
            {
                let cargo_ref = cached_cargo.as_ref().expect("just set");
                let mut try_job = job.clone();
                let mut try_runs = requested_runs;
                if let Some(adj_runs) = plan.adjusted_runs {
                    try_runs = Some(adj_runs);
                    try_job["runs"] = json!(adj_runs);
                }
                let had_split = plan.split.is_some();
                if let Ok(stacks) = materialize_plan(client, &plan, cargo_ref, options).await
                    && !stacks.is_empty()
                {
                    options.log_decision(
                        decision_name,
                        json!({
                            "module_id": module_id,
                            "recipe_id": recipe_id,
                            "item_ids": stacks,
                            "split": had_split,
                            "runs": try_runs,
                        }),
                    );
                    try_job["item_ids"] = json!(stacks);
                    let retried = client.call("start_job", try_job.clone()).await;
                    // If a shared-deferral retry after a stock cap hit short auto-pick, try distinct explicit stacks.
                    if let Err(ref retry_err) = retried
                        && plan.has_deferred
                        && (is_shared_input_refusal(retry_err) || is_auto_pick_short_refusal(retry_err))
                    {
                        shared_deferral_failed = true;
                        if had_split
                            && let Ok(fresh_listed) = client
                                .call("list_recipes", json!({"module_id": module_id, "recipe_id": recipe_id}))
                                .await
                            && let Ok(fresh_cargo) = client.call("list_cargo", json!({})).await
                            && let Some(fresh_recipe) = fresh_listed["recipes"]
                                .as_array()
                                .into_iter()
                                .flatten()
                                .find(|r| r["recipe_id"] == recipe_id)
                                .cloned()
                        {
                            let fresh_recipe = apply_auto_pick_refusal(fresh_recipe, err);
                            cached_recipe = Some(apply_auto_pick_refusal(fresh_recipe, retry_err));
                            cached_cargo = Some(fresh_cargo);
                        } else if let Some(prev) = cached_recipe.take() {
                            cached_recipe = Some(apply_auto_pick_refusal(prev, retry_err));
                        }
                        if let (Some(r), Some(c)) = (cached_recipe.as_ref(), cached_cargo.as_ref())
                            && let Ok(distinct) = plan_stacks_inner(r, c, &[], initial_want, false)
                            && distinct.covers_one_run
                            && stock_capped.is_none_or(|most| distinct.planned_runs > most)
                            && let Ok(dstacks) = materialize_plan(client, &distinct, c, options).await
                            && !dstacks.is_empty()
                        {
                            if let Some(orig) = requested_runs {
                                try_job["runs"] = json!(orig);
                            }
                            try_job["item_ids"] = json!(dstacks);
                            job = try_job;
                            active_plan = Some(distinct);
                            started = client.call("start_job", job.clone()).await;
                        } else if stock_capped.is_none() {
                            job = try_job;
                            active_plan = Some(plan);
                            started = retried;
                        }
                    } else {
                        job = try_job;
                        active_plan = Some(plan);
                        started = retried;
                    }
                }
            }
        }
    }

    let Some((most, facility_cap)) = started.as_ref().err().and_then(most_runs_limit) else {
        if let Ok(ref mut val) = started {
            let actual_runs = val["runs"]
                .as_u64()
                .or_else(|| job["runs"].as_u64())
                .unwrap_or(initial_want);
            if exact_runs && actual_runs < initial_want {
                bail!(
                    "{CRAFT_LEAVE_SHORT_PREFIX}requires all {initial_want} runs in one job, but only {actual_runs} started"
                );
            }
            if let Some(sent_runs) = job["runs"].as_u64()
                && sent_runs < initial_want
            {
                let has_more = cached_recipe
                    .as_ref()
                    .zip(cached_cargo.as_ref())
                    .is_some_and(|(recipe, cargo)| {
                        has_more_stock_after_batch(
                            recipe,
                            cargo,
                            keep,
                            active_plan.as_ref(),
                            sent_runs,
                            !shared_deferral_failed,
                        )
                    });
                if let Some(obj) = val.as_object_mut() {
                    obj.entry("runs").or_insert_with(|| json!(sent_runs));
                    if !has_more {
                        obj.insert("clipped_to_stock".into(), json!(true));
                    }
                }
            }
        }
        return started;
    };
    if exact_runs && most < initial_want {
        if let Some(cap) = facility_cap
            && most >= cap
        {
            bail!(
                "{CRAFT_LEAVE_SHORT_PREFIX}requires all {initial_want} runs in one job, but facility caps recipe {recipe_id} at {cap} run(s) per job"
            );
        }
        bail!(
            "{CRAFT_LEAVE_SHORT_PREFIX}requires all {initial_want} runs in one job, but aboard stock only allows {most}"
        );
    }
    job["runs"] = json!(most);
    let mut retried = client.call("start_job", job).await?;
    let facility_limited = facility_cap.is_some_and(|cap| most >= cap);
    let mut clipped_to_stock = !facility_limited;
    if clipped_to_stock {
        if cached_recipe.is_none()
            && let Ok(listed) = client
                .call("list_recipes", json!({"module_id": module_id, "recipe_id": recipe_id}))
                .await
            && let Ok(cargo) = client.call("list_cargo", json!({})).await
            && let Some(recipe) = listed["recipes"]
                .as_array()
                .into_iter()
                .flatten()
                .find(|recipe| recipe["recipe_id"] == recipe_id)
                .cloned()
        {
            cached_recipe = Some(recipe);
            cached_cargo = Some(cargo);
        }
        if let (Some(recipe), Some(cargo)) = (cached_recipe.as_ref(), cached_cargo.as_ref())
            && has_more_stock_after_batch(
                recipe,
                cargo,
                keep,
                active_plan.as_ref(),
                most,
                !shared_deferral_failed,
            )
        {
            clipped_to_stock = false;
        }
    }
    if let Some(obj) = retried.as_object_mut() {
        obj.entry("runs").or_insert_with(|| json!(most));
        if let Some(cap) = facility_cap {
            obj.insert("facility_cap".into(), json!(cap));
        }
        if clipped_to_stock {
            obj.insert("clipped_to_stock".into(), json!(true));
        }
    }
    Ok(retried)
}

fn is_shared_input_refusal(err: &anyhow::Error) -> bool {
    let low = err.to_string().to_ascii_lowercase();
    low.contains("nothing in reach fits") || low.contains("missing_input") || low.contains("no_run")
}

fn is_auto_pick_short_refusal(err: &anyhow::Error) -> bool {
    let low = err.to_string().to_ascii_lowercase();
    low.contains("the stacks picked cover not even one run")
        || low.contains("name another material's stacks with item_ids")
}

/// Parses `(slot_name, material_name)` from a game auto-pick short refusal such as
/// `The stacks picked cover not even one run: Any item carrying: Capacitor Dielectric drew Pyroxene (23789.5 of 27000 kg a run: short)`.
fn parse_auto_pick_short(err: &anyhow::Error) -> Option<(Option<String>, String)> {
    let text = err.to_string();
    let (before_drew, after_drew) = text.split_once(" drew ")?;
    let material = after_drew.split_once(" (")?.0.trim();
    if material.is_empty() {
        return None;
    }
    let slot_name = before_drew
        .split_once("cover not even one run:")
        .map(|(_, s)| s.trim())
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    Some((slot_name, material.to_owned()))
}

fn normalize_slot_tokens(name: &str) -> Vec<String> {
    let lower = name.trim().to_ascii_lowercase();
    let rest = lower
        .strip_prefix("any item carrying")
        .map(|s| s.trim_start_matches(|c: char| c.is_whitespace() || c == ':' || c == '\u{b7}'))
        .unwrap_or(lower.as_str());
    rest.split([',', '\u{b7}'])
        .map(|tok| tok.trim().to_owned())
        .filter(|tok| !tok.is_empty())
        .collect()
}

fn recipe_without_material_in_slot(
    recipe: &Value,
    slot_name: Option<&str>,
    material: &str,
) -> Value {
    let mut filtered = recipe.clone();
    let Some(inputs) = filtered["inputs_per_run"].as_array_mut() else {
        return filtered;
    };
    let strip_mat = |input: &mut Value| {
        if let Some(stacks) = input["stacks"].as_array_mut() {
            stacks.retain(|s| {
                !s["type_name"]
                    .as_str()
                    .is_some_and(|m| m.trim().eq_ignore_ascii_case(material))
            });
        }
    };
    let mut matched_slot = false;
    if let Some(target) = slot_name {
        let target_tokens = normalize_slot_tokens(target);
        if !target_tokens.is_empty() {
            for input in inputs.iter_mut() {
                let matches = input["name"]
                    .as_str()
                    .is_some_and(|n| normalize_slot_tokens(n) == target_tokens);
                if matches {
                    strip_mat(input);
                    matched_slot = true;
                }
            }
        }
    }
    if !matched_slot {
        for input in inputs.iter_mut() {
            strip_mat(input);
        }
    }
    filtered
}

fn apply_auto_pick_refusal(recipe: Value, err: &anyhow::Error) -> Value {
    if is_auto_pick_short_refusal(err)
        && let Some((slot_name, refused)) = parse_auto_pick_short(err)
    {
        return recipe_without_material_in_slot(&recipe, slot_name.as_deref(), &refused);
    }
    recipe
}

/// Parses `(most_runs, facility_cap)` from the game's run-limit refusal. Returns `None` if `most`
/// is missing or 0. When `most < facility_cap` (or no facility cap is mentioned), the stacks
/// aboard rather than the facility's per-job cap limited the batch.
fn most_runs_limit(refused: &anyhow::Error) -> Option<(u64, Option<u64>)> {
    let text = refused.to_string();
    let (_, after) = text.split_once("than these stacks allow here: at most ")?;
    let most: u64 = after.split(|c: char| !c.is_ascii_digit()).next()?.parse().ok()?;
    if most == 0 {
        return None;
    }
    let facility_cap = after
        .split_once("facility caps the runs at ")
        .and_then(|(_, rest)| rest.split(|c: char| !c.is_ascii_digit()).next())
        .and_then(|digits| digits.parse::<u64>().ok());
    Some((most, facility_cap))
}

#[derive(Clone)]
struct StackSplit {
    /// Index into `StackPlan::slots` where the newly split stack ID should be inserted.
    slot_index: usize,
    item_id: u64,
    quantity: f64,
}

struct StackPlan {
    /// Per-input stack IDs (in recipe input order); empty means the input is intentionally left
    /// out of `item_ids` so it draws remaining unallocated stacks of its shared material from cargo.
    slots: Vec<Vec<Value>>,
    /// Optional single stack split needed when a shared material cannot be partitioned with whole stacks.
    split: Option<StackSplit>,
    /// Lowered run count if the shared material only covers fewer runs than requested.
    adjusted_runs: Option<u64>,
    /// True when every planned input's qualifying stacks cover at least one full run.
    covers_one_run: bool,
    /// Minimum floored runs covered across all inputs (capped at `want_runs`).
    planned_runs: u64,
    /// Material assigned to each recipe input (including both ends of any shared pair).
    chosen_materials: Vec<Option<String>>,
    /// True when at least one input is deferred out of `item_ids` for shared-material partitioning.
    has_deferred: bool,
}

#[derive(Clone)]
struct RecipeStack<'a> {
    id_val: &'a Value,
    id_u64: Option<u64>,
    qty: f64,
}

fn parse_recipe_stack(stack: &Value) -> Option<(&str, RecipeStack<'_>)> {
    let material = stack["type_name"].as_str()?;
    let qty = stack["quantity"].as_f64().filter(|q| q.is_finite() && *q > 0.0)?;
    let id_val = &stack["item_id"];
    let id_u64 = id_val
        .as_u64()
        .or_else(|| id_val.as_str().and_then(|s| s.parse().ok()));
    Some((material, RecipeStack { id_val, id_u64, qty }))
}

fn per_run_kg_for_material(input: &Value, cargo: &Value, material: &str) -> f64 {
    if let Some(m3) = input["per_run_m3"].as_f64().filter(|v| v.is_finite() && *v > 0.0)
        && let Some(dens) = density(cargo, material)
    {
        return m3 * dens;
    }
    input["per_run"].as_f64().filter(|v| v.is_finite() && *v > 0.0).unwrap_or(0.0)
}

fn cargo_container_free_by_item(cargo: &Value) -> BTreeMap<u64, f64> {
    let mut free_by_cid: BTreeMap<u64, f64> = BTreeMap::new();
    for c in cargo["containers"].as_array().into_iter().flatten() {
        let cid = c["container_id"]
            .as_u64()
            .or_else(|| c["container_id"].as_str().and_then(|s| s.parse().ok()));
        if let (Some(cid), Some(free)) = (cid, c["free"].as_f64().filter(|f| f.is_finite())) {
            free_by_cid.insert(cid, free);
        }
    }
    let mut by_item = BTreeMap::new();
    for it in cargo["items"].as_array().into_iter().flatten() {
        let iid = it["item_id"]
            .as_u64()
            .or_else(|| it["item_id"].as_str().and_then(|s| s.parse().ok()));
        let cid = it["container_id"]
            .as_u64()
            .or_else(|| it["container_id"].as_str().and_then(|s| s.parse().ok()));
        if let (Some(iid), Some(cid)) = (iid, cid)
            && let Some(&free) = free_by_cid.get(&cid)
        {
            by_item.insert(iid, free);
        }
    }
    by_item
}

struct SharedPartition {
    whole: Vec<Value>,
    split: Option<(u64, f64)>,
}

/// Partitions `stacks` of a shared material so the earlier input receives `>= need_a` (with a
/// small safety margin when headroom allows) via explicit `item_ids` while leaving `>= need_b` in
/// the remaining unallocated cargo stacks for the later input.
fn partition_shared_stacks(
    stacks: &[RecipeStack<'_>],
    need_a: f64,
    need_b: f64,
    item_container_free: &BTreeMap<u64, f64>,
) -> Option<SharedPartition> {
    let total: f64 = stacks.iter().map(|s| s.qty).sum();
    if need_a <= 0.0 || need_b <= 0.0 || total + 1e-6 < need_a + need_b {
        return None;
    }
    let headroom = (total - need_a - need_b).max(0.0);
    let need_a_safe = need_a + (need_a * 0.01).min(headroom * 0.5);
    let need_b_safe = need_b + (need_b * 0.01).min(headroom * 0.5);

    // 1. Prefer a single existing stack that satisfies A while leaving enough for B (zero splits).
    for (req_a, req_b) in [(need_a_safe, need_b_safe), (need_a, need_b)] {
        if let Some(best) = stacks
            .iter()
            .filter(|s| s.qty + 1e-6 >= req_a && (total - s.qty) + 1e-6 >= req_b)
            .min_by(|a, b| a.qty.total_cmp(&b.qty))
        {
            return Some(SharedPartition {
                whole: vec![best.id_val.clone()],
                split: None,
            });
        }
    }

    // 2. Try accumulating smallest stacks until >= req_a while remaining >= req_b (zero splits).
    let mut asc: Vec<&RecipeStack<'_>> = stacks.iter().collect();
    asc.sort_by(|a, b| a.qty.total_cmp(&b.qty));
    for (req_a, req_b) in [(need_a_safe, need_b_safe), (need_a, need_b)] {
        let mut chosen = Vec::new();
        let mut sum = 0.0;
        for s in &asc {
            chosen.push(s.id_val.clone());
            sum += s.qty;
            if sum + 1e-6 >= req_a {
                break;
            }
        }
        if sum + 1e-6 >= req_a && (total - sum) + 1e-6 >= req_b && chosen.len() < stacks.len() {
            return Some(SharedPartition {
                whole: chosen,
                split: None,
            });
        }
    }

    // 3. No whole-stack subset fits both inputs: split one stack (preferring a roomy container).
    let split_rank = |s: &RecipeStack<'_>| {
        let free = s
            .id_u64
            .and_then(|id| item_container_free.get(&id).copied())
            .unwrap_or(0.0);
        let ok = free >= -1e-3;
        (ok, free)
    };
    let best_split_id = |cands: &[&RecipeStack<'_>]| -> Option<u64> {
        cands
            .iter()
            .copied()
            .filter(|s| s.id_u64.is_some())
            .max_by(|a, b| {
                let (a_ok, a_free) = split_rank(a);
                let (b_ok, b_free) = split_rank(b);
                a_ok.cmp(&b_ok)
                    .then_with(|| a_free.total_cmp(&b_free))
                    .then_with(|| b.qty.total_cmp(&a.qty))
            })
            .and_then(|s| s.id_u64)
    };

    let big_enough: Vec<&RecipeStack<'_>> = asc
        .iter()
        .copied()
        .filter(|s| s.qty > need_a_safe + 1e-6)
        .collect();
    if let Some(split_id) = best_split_id(&big_enough) {
        return Some(SharedPartition {
            whole: Vec::new(),
            split: Some((split_id, need_a_safe)),
        });
    }

    let mut whole = Vec::new();
    let mut sum = 0.0;
    let mut split_idx = asc.len();
    for (i, s) in asc.iter().enumerate() {
        if sum + s.qty <= need_a_safe + 1e-6 {
            whole.push(s.id_val.clone());
            sum += s.qty;
        } else {
            split_idx = i;
            break;
        }
    }
    let rem = (need_a_safe - sum).max(0.0);
    if rem <= 1e-6 && whole.len() < stacks.len() {
        return Some(SharedPartition { whole, split: None });
    }
    let split_cands: Vec<&RecipeStack<'_>> = asc[split_idx..]
        .iter()
        .copied()
        .filter(|s| s.qty > rem + 1e-6)
        .collect();
    let split_id = best_split_id(&split_cands)?;
    Some(SharedPartition {
        whole,
        split: Some((split_id, rem)),
    })
}

fn material_runs_f64(input: &Value, cargo: &Value, material: &str, stacks: &[RecipeStack<'_>]) -> f64 {
    let total: f64 = stacks.iter().map(|s| s.qty).sum();
    let per_run = per_run_kg_for_material(input, cargo, material);
    if per_run > 0.0 {
        total / per_run
    } else {
        total
    }
}

fn material_runs_floored(input: &Value, cargo: &Value, material: &str, stacks: &[RecipeStack<'_>]) -> Option<u64> {
    let per_run = per_run_kg_for_material(input, cargo, material);
    if per_run > 0.0 {
        let total: f64 = stacks.iter().map(|s| s.qty).sum();
        Some(((total + 1e-6) / per_run).floor().max(0.0) as u64)
    } else {
        None
    }
}

/// Returns true if deferring `input` out of `item_ids` could let the game consume any kept
/// material aboard. Kept stacks strictly below 90% of one run cannot cover even a single run, so
/// the game can never consume them.
fn input_has_usable_kept(
    input: &Value,
    aboard: &BTreeMap<&str, Vec<RecipeStack<'_>>>,
    cargo: &Value,
    is_kept: &impl Fn(&str) -> bool,
) -> bool {
    let has_volume_req = input["per_run_m3"]
        .as_f64()
        .is_some_and(|v| v.is_finite() && v > 0.0);
    aboard.iter().any(|(&mat, stacks)| {
        if !is_kept(mat) {
            return false;
        }
        if has_volume_req && density(cargo, mat).is_none() {
            return true;
        }
        let per_run = per_run_kg_for_material(input, cargo, mat);
        if per_run <= 0.0 {
            return true;
        }
        let total: f64 = stacks.iter().map(|s| s.qty).sum();
        total >= per_run * 0.9
    })
}

/// Plans `item_ids` for `recipe` respecting `keep` (and handling shared-material input collisions
/// when safe to defer the second sharing input out of `item_ids`).
fn plan_stacks(recipe: &Value, cargo: &Value, keep: &[String], want_runs: u64) -> Result<StackPlan> {
    plan_stacks_inner(recipe, cargo, keep, want_runs, true)
}

fn plan_stacks_inner(
    recipe: &Value,
    cargo: &Value,
    keep: &[String],
    want_runs: u64,
    allow_sharing: bool,
) -> Result<StackPlan> {
    let inputs = recipe["inputs_per_run"].as_array().map_or(&[][..], Vec::as_slice);
    let is_kept = |material: &str| keep.iter().any(|name| name.trim().eq_ignore_ascii_case(material));

    let mut input_abords: Vec<BTreeMap<&str, Vec<RecipeStack<'_>>>> = Vec::with_capacity(inputs.len());
    for input in inputs {
        let mut aboard: BTreeMap<&str, Vec<RecipeStack<'_>>> = BTreeMap::new();
        for stack in input["stacks"].as_array().into_iter().flatten() {
            if let Some((material, parsed)) = parse_recipe_stack(stack) {
                aboard.entry(material).or_default().push(parsed);
            }
        }
        input_abords.push(aboard);
    }

    let mut taken_by: BTreeMap<&str, usize> = BTreeMap::new();
    let mut chosen_material: Vec<Option<&str>> = vec![None; inputs.len()];
    let mut slots: Vec<Vec<Value>> = vec![Vec::new(); inputs.len()];
    let mut shared_pairs: Vec<(usize, usize, &str)> = Vec::new();
    let mut deferred_inputs: BTreeSet<usize> = BTreeSet::new();
    let item_free = cargo_container_free_by_item(cargo);

    // Visit inputs from most constrained (fewest un-kept materials aboard) to least constrained,
    // breaking ties by recipe order, so single-material inputs claim their sole material first
    // before broader inputs steal it. Output slots remain in original recipe input order.
    let mut order: Vec<usize> = (0..inputs.len()).collect();
    order.sort_by_key(|&idx| {
        let count = input_abords[idx]
            .keys()
            .filter(|m| !is_kept(m))
            .count();
        (count, idx)
    });

    for idx in order {
        let input = &inputs[idx];
        let aboard = &input_abords[idx];

        let overlaps_earlier_deferred = |candidate_idx: usize, mat: &str| {
            deferred_inputs
                .iter()
                .any(|&def_idx| def_idx < candidate_idx && input_abords[def_idx].contains_key(mat))
        };

        let pick_best_free = |target_idx: usize, taken: &BTreeMap<&str, usize>| -> Option<(&str, f64, u64)> {
            let target_input = &inputs[target_idx];
            let target_aboard = &input_abords[target_idx];
            let mut cands: Vec<(&str, f64, u64)> = target_aboard
                .iter()
                .filter(|(m, _)| !is_kept(m) && !taken.contains_key(*m))
                .map(|(&m, st)| {
                    let rf = material_runs_f64(target_input, cargo, m, st);
                    let rcap = material_runs_floored(target_input, cargo, m, st)
                        .unwrap_or(want_runs)
                        .min(want_runs);
                    (m, rf, rcap)
                })
                .collect();
            let non_overlap: Vec<_> = cands
                .iter()
                .copied()
                .filter(|(m, _, _)| !overlaps_earlier_deferred(target_idx, m))
                .collect();
            if !non_overlap.is_empty() {
                cands = non_overlap;
            }
            cands.into_iter().max_by(|a, b| a.1.total_cmp(&b.1))
        };

        let best_free = pick_best_free(idx, &taken_by);
        let best_free_cap = best_free.map_or(0, |(_, _, c)| c);

        // If the best free material does not cover `want_runs`, check whether swapping with an
        // already-assigned input raises the pair's minimum runs without needing any stack split.
        let mut best_swap: Option<(usize, &str, &str, u64)> = None;
        if best_free.is_none() || best_free_cap < want_runs {
            for (&mat, st) in aboard {
                if is_kept(mat) || overlaps_earlier_deferred(idx, mat) {
                    continue;
                }
                let Some(&other_idx) = taken_by.get(mat) else {
                    continue;
                };
                if shared_pairs.iter().any(|(_, _, m)| *m == mat) {
                    continue;
                }
                let Some((alt_mat, _, alt_cap)) = pick_best_free(other_idx, &taken_by) else {
                    continue;
                };
                let idx_cap = material_runs_floored(input, cargo, mat, st)
                    .unwrap_or(want_runs)
                    .min(want_runs);
                let old_other_cap = material_runs_floored(
                    &inputs[other_idx],
                    cargo,
                    mat,
                    &input_abords[other_idx][mat],
                )
                .unwrap_or(want_runs)
                .min(want_runs);
                let cur_pair = if best_free.is_some() {
                    best_free_cap.min(old_other_cap)
                } else {
                    0
                };
                let swap_pair = idx_cap.min(alt_cap);
                if swap_pair > cur_pair
                    && best_swap.is_none_or(|(_, _, _, prev)| swap_pair > prev)
                {
                    best_swap = Some((other_idx, mat, alt_mat, swap_pair));
                }
            }
        }

        // Also check whether sharing an already-assigned material (partitioning its stacks so the
        // earlier input gets explicit `item_ids` and the later draws from cargo) covers strictly
        // more runs than `best_free` / `best_swap`, while never risking any usable kept material.
        let mut best_share: Option<(usize, usize, &str, u64, bool)> = None;
        if allow_sharing && (best_free.is_none() || best_free_cap < want_runs) {
            let existing_needs_split = shared_pairs.iter().any(|&(fa, fb, m)| {
                let st = &input_abords[fa][m];
                let pa = per_run_kg_for_material(&inputs[fa], cargo, m);
                let pb = per_run_kg_for_material(&inputs[fb], cargo, m);
                let tot: f64 = st.iter().map(|s| s.qty).sum();
                let eff = if pa + pb > 0.0 {
                    ((tot + 1e-6) / (pa + pb)).floor().max(0.0).min(want_runs as f64)
                } else {
                    want_runs as f64
                };
                partition_shared_stacks(st, pa * eff, pb * eff, &item_free)
                    .is_some_and(|p| p.split.is_some())
            });
            for &mat in aboard.keys() {
                if is_kept(mat) {
                    continue;
                }
                let Some(&other_idx) = taken_by.get(mat) else {
                    continue;
                };
                if shared_pairs.iter().any(|(_, _, m)| *m == mat) {
                    continue;
                }
                let (first_idx, second_idx) = if other_idx < idx {
                    (other_idx, idx)
                } else {
                    (idx, other_idx)
                };
                if input_has_usable_kept(&inputs[second_idx], &input_abords[second_idx], cargo, &is_kept) {
                    continue;
                }
                // Check no already-assigned later input overlaps `second_idx`.
                let later_overlaps = chosen_material
                    .iter()
                    .enumerate()
                    .skip(second_idx + 1)
                    .any(|(_, m)| m.is_some_and(|lm| input_abords[second_idx].contains_key(lm)));
                if later_overlaps {
                    continue;
                }
                let stacks = &input_abords[first_idx][mat];
                let per_a = per_run_kg_for_material(&inputs[first_idx], cargo, mat);
                let per_b = per_run_kg_for_material(&inputs[second_idx], cargo, mat);
                let total: f64 = stacks.iter().map(|s| s.qty).sum();
                let shared_runs = if per_a + per_b > 0.0 {
                    ((total + 1e-6) / (per_a + per_b)).floor().max(0.0) as u64
                } else {
                    want_runs
                };
                let shared_cap = shared_runs.min(want_runs);
                let old_other_cap = material_runs_floored(
                    &inputs[other_idx],
                    cargo,
                    mat,
                    &input_abords[other_idx][mat],
                )
                .unwrap_or(want_runs)
                .min(want_runs);
                let cur_pair = if best_free.is_some() {
                    best_free_cap.min(old_other_cap)
                } else {
                    0
                };
                // When a free material exists, only share if sharing strictly beats both free and
                // swap AND can actually partition stacks without exceeding the 1-split budget.
                if best_free.is_some() {
                    if shared_cap <= cur_pair || shared_cap == 0 {
                        continue;
                    }
                    let Some(part) = partition_shared_stacks(
                        stacks,
                        per_a * shared_cap as f64,
                        per_b * shared_cap as f64,
                        &item_free,
                    ) else {
                        continue;
                    };
                    if part.split.is_some() && existing_needs_split {
                        continue;
                    }
                }
                if best_share.is_none_or(|(_, _, _, prev_cap, _)| shared_cap > prev_cap) {
                    best_share = Some((first_idx, second_idx, mat, shared_cap, shared_runs > 0));
                }
            }
        }

        // Prefer swap over share on ties (no split/auto-pick), and prefer share over free only
        // when share strictly beats free (or when no free material exists).
        let swap_score = best_swap.map_or(0, |(_, _, _, s)| s);
        let share_score = best_share.map_or(0, |(_, _, _, s, _)| s);

        if let Some((other_idx, mat, alt_mat, _)) = best_swap
            && swap_score >= share_score
        {
            taken_by.insert(alt_mat, other_idx);
            chosen_material[other_idx] = Some(alt_mat);
            slots[other_idx] = input_abords[other_idx][alt_mat]
                .iter()
                .map(|s| s.id_val.clone())
                .collect();
            taken_by.insert(mat, idx);
            chosen_material[idx] = Some(mat);
            slots[idx] = input_abords[idx][mat].iter().map(|s| s.id_val.clone()).collect();
            continue;
        }
        if let Some((first_idx, second_idx, mat, _, _)) = best_share
            && (best_free.is_none() || share_score > best_free_cap)
        {
            chosen_material[first_idx] = Some(mat);
            chosen_material[second_idx] = None;
            slots[second_idx].clear();
            shared_pairs.push((first_idx, second_idx, mat));
            deferred_inputs.insert(second_idx);
            continue;
        }
        if let Some((mat, _, _)) = best_free {
            taken_by.insert(mat, idx);
            chosen_material[idx] = Some(mat);
            slots[idx] = input_abords[idx][mat].iter().map(|s| s.id_val.clone()).collect();
            continue;
        }

        let left_out = aboard.keys().map(|material| match is_kept(material) {
            true => format!("{material} is to be kept"),
            false => format!("{material} goes into another input"),
        });
        let why = if aboard.is_empty() {
            "no stack fits it".into()
        } else {
            left_out.collect::<Vec<_>>().join(", ")
        };
        bail!(
            "nothing aboard is left for the input {} of {}: {why}",
            input["name"],
            recipe["name"]
        );
    }

    // Ensure no later input's chosen material also fits a deferred input (which would cause the
    // deferred input to steal that later input's stacks from `item_ids`).
    for &def_idx in &deferred_inputs {
        let def_aboard = &input_abords[def_idx];
        for (later_idx, mat) in chosen_material.iter().enumerate().skip(def_idx + 1) {
            if let Some(m) = mat
                && def_aboard.contains_key(m)
            {
                bail!(
                    "input {} of {} overlaps later input {} on {m}",
                    inputs[def_idx]["name"],
                    recipe["name"],
                    inputs[later_idx]["name"]
                );
            }
        }
    }

    let mut chosen_materials: Vec<Option<String>> = chosen_material
        .iter()
        .map(|m| m.map(str::to_owned))
        .collect();
    let mut split: Option<StackSplit> = None;
    let mut adjusted_runs: Option<u64> = None;
    let mut planned_runs = if inputs.is_empty() { 0 } else { want_runs };

    for &(first_idx, second_idx, material) in &shared_pairs {
        chosen_materials[first_idx] = Some(material.to_owned());
        chosen_materials[second_idx] = Some(material.to_owned());
        let stacks = &input_abords[first_idx][material];
        let per_a = per_run_kg_for_material(&inputs[first_idx], cargo, material);
        let per_b = per_run_kg_for_material(&inputs[second_idx], cargo, material);
        let total: f64 = stacks.iter().map(|s| s.qty).sum();
        let eff_runs = if total + 1e-6 >= (per_a + per_b) * want_runs as f64 {
            want_runs
        } else if per_a + per_b > 0.0 {
            let max_r = ((total + 1e-6) / (per_a + per_b)).floor().max(0.0) as u64;
            if max_r == 0 {
                bail!(
                    "not enough {material} aboard ({total:.1} kg) for both shared inputs of {} ({:.1} + {:.1} kg)",
                    recipe["name"],
                    per_a,
                    per_b
                );
            }
            adjusted_runs = Some(adjusted_runs.map_or(max_r, |r| r.min(max_r)));
            max_r
        } else {
            want_runs
        };
        planned_runs = planned_runs.min(eff_runs);
        let SharedPartition {
            whole,
            split: maybe_split,
        } = partition_shared_stacks(
            stacks,
            per_a * eff_runs as f64,
            per_b * eff_runs as f64,
            &item_free,
        )
        .with_context(|| {
            format!(
                "could not partition {material} stacks for shared inputs of {}",
                recipe["name"]
            )
        })?;
        slots[first_idx] = whole;
        if let Some((item_id, quantity)) = maybe_split {
            ensure!(
                split.is_none(),
                "multiple shared-material stack splits needed for {}",
                recipe["name"]
            );
            split = Some(StackSplit {
                slot_index: first_idx,
                item_id,
                quantity,
            });
        }
    }

    for (idx, mat) in chosen_material.iter().enumerate() {
        if deferred_inputs.contains(&idx) || shared_pairs.iter().any(|&(f, _, _)| f == idx) {
            continue;
        }
        if let Some(material) = mat
            && let Some(st) = input_abords[idx].get(material)
            && let Some(runs_cov) = material_runs_floored(&inputs[idx], cargo, material, st)
        {
            planned_runs = planned_runs.min(runs_cov);
        }
    }

    let covers_one_run = !inputs.is_empty() && planned_runs >= 1;
    let has_deferred = !deferred_inputs.is_empty();

    Ok(StackPlan {
        slots,
        split,
        adjusted_runs,
        covers_one_run,
        planned_runs,
        chosen_materials,
        has_deferred,
    })
}

/// Checks whether at least one additional run of `recipe` remains possible after a `started_runs`
/// batch consumes its inputs, using other allowed materials or remaining shared stacks aboard.
fn has_more_stock_after_batch(
    recipe: &Value,
    cargo: &Value,
    keep: &[String],
    plan: Option<&StackPlan>,
    started_runs: u64,
    allow_sharing: bool,
) -> bool {
    let Some(inputs) = recipe["inputs_per_run"].as_array() else {
        return false;
    };
    if inputs.is_empty() || started_runs == 0 {
        return false;
    }
    let is_kept = |material: &str| keep.iter().any(|name| name.trim().eq_ignore_ascii_case(material));

    // Estimate kg consumed per material across the recipe's inputs and mark any bottleneck
    // material that the server just exhausted (runs <= started_runs) as fully depleted so small
    // density-estimate differences never loop on the same exhausted material.
    let mut consumed_kg: BTreeMap<String, f64> = BTreeMap::new();
    let mut exhausted: BTreeSet<String> = BTreeSet::new();

    if let Some(plan) = plan {
        for (idx, input) in inputs.iter().enumerate() {
            let Some(mat) = plan.chosen_materials.get(idx).and_then(|m| m.as_deref()) else {
                continue;
            };
            let per_run = per_run_kg_for_material(input, cargo, mat);
            if per_run > 0.0 {
                *consumed_kg.entry(mat.to_owned()).or_default() += per_run * started_runs as f64;
            }
            let total: f64 = input["stacks"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(parse_recipe_stack)
                .filter(|(m, _)| *m == mat)
                .map(|(_, s)| s.qty)
                .sum();
            let est_runs = if per_run > 0.0 {
                ((total + 1e-6) / per_run).floor().max(0.0) as u64
            } else {
                u64::MAX
            };
            if est_runs <= started_runs.saturating_add(1) {
                exhausted.insert(mat.to_owned());
            }
            // If this input was deferred and the server capped below our planned shared runs,
            // also mark any un-kept material on this input whose stock matched `started_runs`.
            if plan.slots.get(idx).is_some_and(Vec::is_empty) && started_runs < plan.planned_runs {
                let mut by_mat: BTreeMap<&str, f64> = BTreeMap::new();
                for stack in input["stacks"].as_array().into_iter().flatten() {
                    if let Some((m, parsed)) = parse_recipe_stack(stack)
                        && !is_kept(m)
                    {
                        *by_mat.entry(m).or_default() += parsed.qty;
                    }
                }
                for (m, tot) in by_mat {
                    let pr = per_run_kg_for_material(input, cargo, m);
                    if pr > 0.0 {
                        let r = ((tot + 1e-6) / pr).floor().max(0.0) as u64;
                        if r <= started_runs.saturating_add(1) {
                            exhausted.insert(m.to_owned());
                        }
                    }
                }
            }
        }
    } else {
        // Auto-picked batch (`keep` empty): mark any un-kept material covering `<= started_runs + 1`
        // as exhausted (the likely bottleneck the game picked) and subtract `started_runs` from
        // the largest single remaining material on inputs without a matching bottleneck.
        for input in inputs {
            let mut by_mat: BTreeMap<&str, f64> = BTreeMap::new();
            for stack in input["stacks"].as_array().into_iter().flatten() {
                if let Some((m, parsed)) = parse_recipe_stack(stack)
                    && !is_kept(m)
                {
                    *by_mat.entry(m).or_default() += parsed.qty;
                }
            }
            let mut hit_bottleneck = false;
            for (&m, &tot) in &by_mat {
                let pr = per_run_kg_for_material(input, cargo, m);
                if pr > 0.0 {
                    let r = ((tot + 1e-6) / pr).floor().max(0.0) as u64;
                    if r >= started_runs.saturating_sub(1) && r <= started_runs.saturating_add(1) {
                        exhausted.insert(m.to_owned());
                        hit_bottleneck = true;
                    }
                }
            }
            if !hit_bottleneck
                && let Some((&m, _)) = by_mat.iter().max_by(|a, b| a.1.total_cmp(b.1))
            {
                let pr = per_run_kg_for_material(input, cargo, m);
                if pr > 0.0 {
                    *consumed_kg.entry(m.to_owned()).or_default() += pr * started_runs as f64;
                }
            }
        }
    }

    let mut remaining = recipe.clone();
    if let Some(rem_inputs) = remaining["inputs_per_run"].as_array_mut() {
        for input in rem_inputs {
            let Some(stacks) = input["stacks"].as_array_mut() else {
                continue;
            };
            let mut rem_to_drain = consumed_kg.clone();
            let mut kept_stacks = Vec::with_capacity(stacks.len());
            for mut st in stacks.drain(..) {
                let mat = st["type_name"].as_str().unwrap_or("").to_owned();
                if exhausted.contains(&mat) {
                    continue;
                }
                if let Some(drain) = rem_to_drain.get_mut(&mat)
                    && *drain > 0.0
                    && let Some(qty) = st["quantity"].as_f64()
                {
                    if qty <= *drain + 1e-6 {
                        *drain = (*drain - qty).max(0.0);
                        continue;
                    }
                    st["quantity"] = json!(qty - *drain);
                    *drain = 0.0;
                }
                kept_stacks.push(st);
            }
            *stacks = kept_stacks;
        }
    }

    plan_stacks_inner(&remaining, cargo, keep, 1, allow_sharing)
        .is_ok_and(|next_plan| next_plan.covers_one_run)
}

/// Fallback planner when `keep` is empty and the game refused `start_job` without `item_ids`:
/// only returns a plan when the recipe genuinely has a shared-material input collision (so a real
/// missing input keeps the game's original error).
fn plan_shared_fallback(recipe: &Value, cargo: &Value, want_runs: u64) -> Result<StackPlan> {
    let inputs = recipe["inputs_per_run"].as_array().map_or(&[][..], Vec::as_slice);
    ensure!(!inputs.is_empty(), "recipe has no inputs");
    let plan = plan_stacks(recipe, cargo, &[], want_runs)?;
    let has_deferred = plan.slots.iter().any(Vec::is_empty);
    ensure!(has_deferred, "no shared-material input collision detected");
    Ok(plan)
}

/// Fallback planner when `keep` is empty and the game's auto-pick chose a short material while
/// another qualifying material in `list_recipes` covers at least one run.
fn plan_auto_pick_fallback(recipe: &Value, cargo: &Value, want_runs: u64) -> Result<StackPlan> {
    let inputs = recipe["inputs_per_run"].as_array().map_or(&[][..], Vec::as_slice);
    ensure!(!inputs.is_empty(), "recipe has no inputs");
    let plan = plan_stacks(recipe, cargo, &[], want_runs)?;
    ensure!(plan.covers_one_run, "no qualifying material covers even one run");
    Ok(plan)
}

async fn materialize_plan(
    client: &mut impl GhostClient,
    plan: &StackPlan,
    cargo: &Value,
    options: &RunOptions,
) -> Result<Vec<Value>> {
    let mut slots = plan.slots.clone();
    if let Some(split) = plan.split.as_ref() {
        let answer = match client
            .call(
                "split_stack",
                json!({"item_id": split.item_id, "quantity": split.quantity}),
            )
            .await
        {
            Ok(ans) => ans,
            Err(err) if is_split_space_error(&err) => {
                let mut moved = false;
                let dests = roomy_holds_for_item(cargo, split.item_id).unwrap_or_default();
                let step = options.poll_interval.min(Duration::from_millis(250));
                for dest_cid in dests {
                    let Ok(reply) = client
                        .call(
                            "move_to_container",
                            json!({"item_id": split.item_id, "container_id": dest_cid}),
                        )
                        .await
                    else {
                        continue;
                    };
                    if reply["pending"] == true {
                        for _ in 0..6 {
                            let _ = client.wait_event(&[], step).await;
                            let Ok(fresh) = client.call("list_cargo", json!({})).await else {
                                break;
                            };
                            let arrived = fresh["items"].as_array().into_iter().flatten().any(|it| {
                                let iid = it["item_id"]
                                    .as_u64()
                                    .or_else(|| it["item_id"].as_str()?.parse().ok());
                                let cid = it["container_id"]
                                    .as_u64()
                                    .or_else(|| it["container_id"].as_str()?.parse().ok());
                                iid == Some(split.item_id) && cid == Some(dest_cid)
                            });
                            if arrived {
                                break;
                            }
                        }
                    }
                    moved = true;
                    break;
                }
                if moved {
                    client
                        .call(
                            "split_stack",
                            json!({"item_id": split.item_id, "quantity": split.quantity}),
                        )
                        .await?
                } else {
                    return Err(err);
                }
            }
            Err(err) => return Err(err),
        };
        let new_id = answer["new_item_id"]
            .as_u64()
            .or_else(|| answer["new_item_id"].as_str()?.parse().ok())
            .with_context(|| format!("split_stack named no new_item_id: {answer}"))?;
        slots[split.slot_index].push(json!(new_id));
    }
    Ok(slots.into_iter().flatten().collect())
}

/// The stacks for a job of `recipe`, as listed for the facility, without the materials that `keep` names.
#[cfg(test)]
fn stacks_beside(recipe: &Value, cargo: &Value, keep: &[String]) -> Result<Vec<Value>> {
    let plan = plan_stacks(recipe, cargo, keep, 1)?;
    Ok(plan.slots.into_iter().flatten().collect())
}

/// What a cubic metre of a material aboard weighs (kg).
fn density(cargo: &Value, material: &str) -> Option<f64> {
    let stacks = cargo["items"].as_array()?.iter().filter(|stack| stack["type_name"] == material);
    let (kg, m3) = stacks.fold((0.0, 0.0), |(kg, m3), stack| {
        (kg + stack["quantity"].as_f64().unwrap_or(0.0), m3 + stack["volume"].as_f64().unwrap_or(0.0))
    });
    (kg > 0.0 && m3 > 0.0).then(|| kg / m3)
}

pub fn is_no_active_job_error(reason: &str) -> bool {
    let low = reason.to_ascii_lowercase();
    low.contains("facility has no job") || low.contains("start_job first")
}

/// Whether `collect_output` was refused because the finished job is a ship Section that must be
/// delivered via `deliver_section` (or jettisoned via `jettison_section`) rather than put in cargo.
pub fn is_deliver_only_error(err: &anyhow::Error) -> bool {
    let low = err.to_string().to_ascii_lowercase();
    low.contains("constructiondeliveronly") || low.contains("deliver_section")
}

/// Fatal error prefix returned when pre-mission cumulative craft-input verification finds shortages.
pub const CRAFT_SHORTAGES_PREFIX: &str = "craft inputs short across mission";
/// Fatal error prefix returned when a craft's output exceeds every cargo container's capacity.
pub const CRAFT_OUTPUT_TOO_LARGE_PREFIX: &str =
    "craft output too large for any cargo container";

/// One upcoming craft step to check cumulatively against cargo before launching or starting crafts.
#[derive(Debug, Clone)]
pub struct CraftCheckEntry {
    pub step_no: usize,
    pub machine_key: String,
    pub recipe_id: u64,
    pub runs: u64,
    pub keep: Vec<String>,
    /// True when a following `install { from_module }`, `deliver_section`, `jettison_section`,
    /// or `leave: true` leaves the finished output in the machine rather than collecting into cargo.
    pub leaves_in_machine: bool,
    /// True when the craft step sets `fit: true` (installs directly from the machine onto the hull
    /// when a spot exists, falling back to cargo only when no hull spot is available).
    pub fit: bool,
    /// True when the craft step sets `leave: true` (must start all requested runs in one job and
    /// does not collect outputs for later steps in the same mission).
    pub leave: bool,
}

/// Whether a step can acquire new craft inputs into cargo or switch ships, ending the cumulative
/// pre-check window for later craft steps.
pub fn step_acquires_cargo_for_craft(step: &Step) -> bool {
    matches!(
        step,
        Step::Harvest { .. }
            | Step::Extract { .. }
            | Step::LootNearby { .. }
            | Step::TakeNearby { .. }
            | Step::CanTake { .. }
            | Step::Acquire { .. }
            | Step::WreckRound { .. }
            | Step::BoardShip { .. }
            | Step::Flight(FlightTo::Dock { take: true, .. })
            | Step::KiteDrill { loot_kills: Some(true), .. }
            | Step::FinishOrders { .. }
            | Step::Uninstall { .. }
            | Step::Call { .. }
    )
}

fn step_leaves_craft_in_machine<'a>(
    cur_key: &str,
    later_steps: impl IntoIterator<Item = &'a Step>,
) -> bool {
    let matches_machine = |target: &crate::step::ModuleTarget| {
        cur_key.is_empty() || cur_key == module_target_machine_key(target)
    };
    for later in later_steps {
        match later {
            Step::Craft { module, module_id, .. } => {
                let k = match (module, module_id) {
                    (Some(t), _) => module_target_machine_key(t),
                    (None, Some(id)) => format!("id:{id}"),
                    (None, None) => "type:printer".into(),
                };
                if k == cur_key {
                    return false;
                }
            }
            Step::Install { from_module: Some(from), .. } if matches_machine(from) => return true,
            Step::DeliverSection { module, .. } if matches_machine(module) => return true,
            Step::Call { command, .. }
                if command == "jettison_section" || command == "jettison_industry_items" =>
            {
                return true;
            }
            _ => {}
        }
    }
    false
}

/// Collects all `Step::Craft` entries in `steps` before the first cargo-acquiring step.
pub fn collect_craft_checks_from_steps<'a>(
    steps: impl IntoIterator<Item = &'a Step>,
) -> Vec<CraftCheckEntry> {
    let all: Vec<&'a Step> = steps.into_iter().collect();
    let mut out = Vec::new();
    for (idx, step) in all.iter().enumerate() {
        if step_acquires_cargo_for_craft(step) {
            break;
        }
        if let Step::Craft {
            module,
            module_id,
            recipe_id,
            runs,
            keep,
            fit,
            leave,
        } = step
        {
            let machine_key = match (module, module_id) {
                (Some(target), _) => module_target_machine_key(target),
                (None, Some(id)) => format!("id:{id}"),
                (None, None) => "type:printer".into(),
            };
            let leaves_in_machine =
                *leave || step_leaves_craft_in_machine(&machine_key, all[idx + 1..].iter().copied());
            out.push(CraftCheckEntry {
                step_no: idx + 1,
                machine_key,
                recipe_id: *recipe_id,
                runs: runs.unwrap_or(1).max(1),
                keep: keep.clone(),
                leaves_in_machine,
                fit: *fit,
                leave: *leave,
            });
        }
    }
    out
}



#[derive(Debug, Clone)]
struct CraftInputCandidate {
    material: String,
    needed: f64,
    qualifying: f64,
    non_qualifying: f64,
    kept: bool,
    reason: &'static str,
}

impl CraftInputCandidate {
    fn format_passed_over(&self, fmt_qty: &impl Fn(f64) -> String) -> String {
        if self.kept {
            if self.qualifying > 1e-6 && self.non_qualifying > 1e-6 {
                format!(
                    "{} {} qualifying + {} non-qualifying (kept)",
                    self.material,
                    fmt_qty(self.qualifying),
                    fmt_qty(self.non_qualifying)
                )
            } else if self.qualifying > 1e-6 {
                format!("{} {} kept", self.material, fmt_qty(self.qualifying))
            } else if self.non_qualifying > 1e-6 {
                format!(
                    "{} {} does not qualify (kept)",
                    self.material,
                    fmt_qty(self.non_qualifying)
                )
            } else {
                format!("{} kept", self.material)
            }
        } else if self.reason == "used_earlier" {
            format!("{} used by earlier step", self.material)
        } else if self.qualifying <= 1e-6 && self.non_qualifying > 1e-6 {
            format!(
                "{} {} does not qualify",
                self.material,
                fmt_qty(self.non_qualifying)
            )
        } else if self.non_qualifying > 1e-6 {
            format!(
                "{} {} qualifying + {} non-qualifying (short)",
                self.material,
                fmt_qty(self.qualifying),
                fmt_qty(self.non_qualifying)
            )
        } else {
            format!("{} {} short", self.material, fmt_qty(self.qualifying))
        }
    }

    fn to_json(&self) -> Value {
        json!({
            "material": self.material,
            "needed": (self.needed * 100.0).round() / 100.0,
            "qualifying": (self.qualifying * 100.0).round() / 100.0,
            "non_qualifying": (self.non_qualifying * 100.0).round() / 100.0,
            "kept": self.kept,
            "reason": self.reason,
        })
    }
}

#[derive(Debug, Clone)]
struct CraftInputShortage {
    step_no: usize,
    recipe_id: u64,
    recipe_name: String,
    runs: u64,
    input_name: String,
    needed: f64,
    have: f64,
    non_qualifying: f64,
    material: Option<String>,
    kept_only: bool,
    candidates: Vec<CraftInputCandidate>,
}

impl CraftInputShortage {
    fn format_short(&self) -> String {
        let short = (self.needed - self.have).max(0.0);
        let fmt_qty = |v: f64| {
            if (v - v.round()).abs() < 1e-4 {
                format!("{:.0}", v.round())
            } else {
                format!("{v:.1}")
            }
        };
        let mut suffix = if self.kept_only {
            "all matching materials are kept".to_owned()
        } else if let Some(mat) = &self.material
            && self.non_qualifying > 1e-6
        {
            format!(
                "have {} qualifying {mat} ({} in cargo does not qualify), short {}",
                fmt_qty(self.have),
                fmt_qty(self.non_qualifying),
                fmt_qty(short)
            )
        } else if let Some(mat) = &self.material
            && self.have > 1e-6
        {
            format!("have {} {mat}, short {}", fmt_qty(self.have), fmt_qty(short))
        } else {
            format!("have 0, short {}", fmt_qty(short))
        };
        let passed_over: Vec<String> = self
            .candidates
            .iter()
            .filter(|c| {
                self.material
                    .as_deref()
                    .is_none_or(|primary| !primary.eq_ignore_ascii_case(&c.material))
            })
            .map(|c| c.format_passed_over(&fmt_qty))
            .collect();
        if !passed_over.is_empty() {
            suffix.push_str("; passed over: ");
            suffix.push_str(&passed_over.join(", "));
        }
        format!(
            "step {} ({} r{} x{}): {} needs {} ({})",
            self.step_no,
            self.recipe_name,
            self.recipe_id,
            self.runs,
            self.input_name,
            fmt_qty(self.needed),
            suffix
        )
    }

    fn to_json(&self) -> Value {
        json!({
            "step": self.step_no,
            "recipe_id": self.recipe_id,
            "recipe_name": self.recipe_name,
            "runs": self.runs,
            "input": self.input_name,
            "needed": (self.needed * 100.0).round() / 100.0,
            "have": (self.have * 100.0).round() / 100.0,
            "non_qualifying": (self.non_qualifying * 100.0).round() / 100.0,
            "short": ((self.needed - self.have).max(0.0) * 100.0).round() / 100.0,
            "material": self.material,
            "kept_only": self.kept_only,
            "candidates": self.candidates.iter().map(CraftInputCandidate::to_json).collect::<Vec<_>>(),
        })
    }
}

fn input_accepts(input: &Value) -> (String, Vec<String>) {
    let label = input["type_name"]
        .as_str()
        .or_else(|| input["name"].as_str())
        .unwrap_or("input")
        .trim()
        .to_owned();
    let mut accepts: Vec<String> = Vec::new();
    let push_unique = |list: &mut Vec<String>, name: &str| {
        let trimmed = name.trim();
        if !trimmed.is_empty() && !list.iter().any(|e| e.eq_ignore_ascii_case(trimmed)) {
            list.push(trimmed.to_owned());
        }
    };
    for q in input["qualifying_types"].as_array().into_iter().flatten() {
        if let Some(s) = q.as_str().or_else(|| q["type_name"].as_str()) {
            push_unique(&mut accepts, s);
        }
    }
    for s in input["stacks"].as_array().into_iter().flatten() {
        if let Some(tn) = s["type_name"].as_str() {
            push_unique(&mut accepts, tn);
        }
    }
    if let Some(trait_name) = input["name"].as_str()
        && let Some((_, mats)) = ghost_world::chemistry::chemistry_data()
            .traits
            .iter()
            .find(|(t, _)| t.eq_ignore_ascii_case(trait_name.trim()))
    {
        for mat in mats {
            push_unique(&mut accepts, mat);
        }
    }
    if accepts.is_empty() && !label.is_empty() {
        push_unique(&mut accepts, &label);
    }
    (label, accepts)
}

fn input_per_run_for_material(input: &Value, cargo: &Value, material: &str) -> f64 {
    let base = per_run_kg_for_material(input, cargo, material);
    if base > 0.0 {
        return base;
    }
    input["quantity"]
        .as_f64()
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(0.0)
}

struct RecipeOutput {
    name: String,
    qty: f64,
    type_id: Option<u64>,
    volume_m3: Option<f64>,
}

fn recipe_outputs(recipe: &Value) -> Vec<RecipeOutput> {
    let mut out = Vec::new();
    let parse_entry = |o: &Value| -> Option<RecipeOutput> {
        let name = o["type_name"]
            .as_str()
            .or_else(|| o["name"].as_str())?
            .trim();
        if name.is_empty() {
            return None;
        }
        let qty = o["per_run"]
            .as_f64()
            .or_else(|| o["quantity"].as_f64())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(1.0);
        let type_id = o["type_id"]
            .as_u64()
            .or_else(|| o["type_id"].as_str().and_then(|s| s.parse().ok()));
        let volume_m3 = o["volume"]
            .as_f64()
            .or_else(|| o["unit_volume"].as_f64())
            .or_else(|| o["per_run_m3"].as_f64())
            .filter(|v| v.is_finite() && *v > 0.0);
        Some(RecipeOutput {
            name: name.to_owned(),
            qty,
            type_id,
            volume_m3,
        })
    };
    if let Some(arr) = recipe["outputs_per_run"].as_array() {
        for o in arr {
            if let Some(parsed) = parse_entry(o) {
                out.push(parsed);
            }
        }
    }
    if out.is_empty()
        && let Some(arr) = recipe["outputs"].as_array()
    {
        for o in arr {
            if let Some(parsed) = parse_entry(o) {
                out.push(parsed);
            }
        }
    }
    if out.is_empty() {
        let name = recipe["output_name"]
            .as_str()
            .or_else(|| recipe["output"]["type_name"].as_str())
            .or_else(|| recipe["name"].as_str())
            .unwrap_or("")
            .trim();
        if !name.is_empty() {
            let qty = recipe["output_qty"]
                .as_f64()
                .or_else(|| recipe["output_quantity"].as_f64())
                .or_else(|| recipe["output"]["quantity"].as_f64())
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(1.0);
            let type_id = recipe["output_type_id"]
                .as_u64()
                .or_else(|| recipe["output"]["type_id"].as_u64());
            let volume_m3 = recipe["output_volume"]
                .as_f64()
                .or_else(|| recipe["output"]["volume"].as_f64())
                .filter(|v| v.is_finite() && *v > 0.0);
            out.push(RecipeOutput {
                name: name.to_owned(),
                qty,
                type_id,
                volume_m3,
            });
        }
    }
    out
}

async fn resolve_craft_module_id<C: GhostClient>(
    client: &mut C,
    machine_key: &str,
    industry: Option<&HashMap<String, IndustrySlot>>,
    owned_industry: &mut Option<HashMap<String, IndustrySlot>>,
) -> Option<Value> {
    if let Some(slots) = industry
        && let Some(slot) = find_slot(slots, machine_key)
    {
        return Some(slot.module_id.clone());
    }
    if let Some(raw_id) = machine_key.strip_prefix("id:")
        && let Ok(id) = raw_id.parse::<u64>()
    {
        return Some(json!(id));
    }
    if owned_industry.is_none()
        && let Ok(ind) = client.call("list_industry", json!({})).await
    {
        *owned_industry = Some(parse_industry_slots(&ind));
    }
    owned_industry
        .as_ref()
        .and_then(|slots| find_slot(slots, machine_key))
        .map(|slot| slot.module_id.clone())
}

fn spot_matches_placement(spot: &Value, placement: &Value) -> bool {
    spot["section_id"].as_u64() == placement["section_id"].as_u64()
        && spot["level"].as_i64() == placement["level"].as_i64()
        && spot["x"].as_i64() == placement["x"].as_i64()
        && spot["y"].as_i64() == placement["y"].as_i64()
        && spot["rotation"].as_i64() == placement["rotation"].as_i64()
        && spot["tip_x"].as_i64().unwrap_or(0) == placement["tip_x"].as_i64().unwrap_or(0)
        && spot["tip_y"].as_i64().unwrap_or(0) == placement["tip_y"].as_i64().unwrap_or(0)
}

fn describe_no_fit_reason(resp: &Value, fallback: &str) -> String {
    match resp["why"].as_str().map(str::trim).filter(|s| !s.is_empty()) {
        Some("hull_limit") => {
            if let (Some(fitted), Some(max)) = (resp["fitted"].as_u64(), resp["max"].as_u64()) {
                format!("hull_limit ({fitted}/{max} fitted)")
            } else {
                "hull_limit".to_owned()
            }
        }
        Some(why) => why.to_owned(),
        None => fallback.to_owned(),
    }
}

/// Checks whether an interior hull fit spot is available for `fit: true` craft output `out_name` /
/// `out_type_id` before starting the job.
///
/// Returns:
/// - `Some(Ok(()))` when a hull spot is confirmed available,
/// - `Some(Err(why))` when no interior hull spot is available,
/// - `None` when no probeable item/module/ready job exists yet (e.g. crafting the ship's first
///   instance of this module on an idle printer).
async fn probe_hull_fit_spot<C: GhostClient>(
    client: &mut C,
    module_id: &Value,
    ready_same_recipe: bool,
    out_type_id: Option<u64>,
    out_name: &str,
    cargo_items: &[Value],
    cached_modules: &mut Option<Vec<Value>>,
) -> Option<std::result::Result<(), String>> {
    // 1. If the machine already holds a finished job of this recipe, probe `-module_id` directly.
    if ready_same_recipe
        && let Some(builder_id) = module_id
            .as_i64()
            .or_else(|| module_id.as_str().and_then(|s| s.parse::<i64>().ok()))
            .filter(|&id| id > 0)
        && let Ok(resp) = client
            .call("list_fit_spots", json!({"item_id": -builder_id}))
            .await
        && let Some(spots) = resp["spots"].as_array()
    {
        return if spots.is_empty() {
            Some(Err(describe_no_fit_reason(&resp, "no interior fit spot")))
        } else {
            Some(Ok(()))
        };
    }

    // 2. If cargo already contains an item of the same type, probe its `item_id`.
    let matches_output = |item: &Value| {
        out_type_id.is_some_and(|tid| item["type_id"].as_u64() == Some(tid))
            || item["type_name"]
                .as_str()
                .or_else(|| item["name"].as_str())
                .is_some_and(|n| n.eq_ignore_ascii_case(out_name))
    };
    if let Some(item_id) = cargo_items
        .iter()
        .find(|it| matches_output(it))
        .and_then(|it| it.get("item_id"))
        .filter(|id| !id.is_null())
        && let Ok(resp) = client
            .call("list_fit_spots", json!({"item_id": item_id}))
            .await
        && let Some(spots) = resp["spots"].as_array()
    {
        return if spots.is_empty() {
            Some(Err(describe_no_fit_reason(&resp, "no interior fit spot")))
        } else {
            Some(Ok(()))
        };
    }

    // 3. If the ship already has a fitted module of the same type, probe it: `list_fit_spots` on a
    //    fitted module counts its own cells as free, so require either non-empty spots excluding
    //    its own current placement, or fail when none exist / `hull_limit`.
    if cached_modules.is_none() {
        let mods = client
            .call("list_modules", json!({}))
            .await
            .ok()
            .and_then(|v| v["modules"].as_array().cloned())
            .unwrap_or_default();
        *cached_modules = Some(mods);
    }
    let fitted = cached_modules
        .as_deref()
        .unwrap_or(&[])
        .iter()
        .find(|m| matches_output(m))?;
    if fitted["side"].as_str() == Some("exterior") {
        return Some(Err(
            "exterior module cannot be installed directly from the machine".to_owned(),
        ));
    }
    let fitted_id = fitted.get("module_id").filter(|id| !id.is_null())?;
    let resp = client
        .call("list_fit_spots", json!({"item_id": fitted_id}))
        .await
        .ok()?;
    let spots = resp["spots"].as_array()?;
    let placement = fitted.get("placement").filter(|p| p.is_object());
    let has_other_spot = spots
        .iter()
        .any(|spot| placement.is_none_or(|own| !spot_matches_placement(spot, own)));
    if has_other_spot {
        Some(Ok(()))
    } else {
        Some(Err(describe_no_fit_reason(&resp, "no free interior fit spot")))
    }
}

/// Checks all upcoming craft steps in `entries` cumulatively against cargo (crediting outputs of
/// earlier craft steps in the same mission) and fails with all shortages reported at once instead
/// of letting the mission discover one short input per attempt.
///
/// Standalone `runs > 1` batches that can still complete at least 1 run (stock-clipped refining)
/// are allowed unless a downstream craft step depends on their output and runs short.
pub async fn check_mission_craft_inputs(
    client: &mut impl GhostClient,
    entries: &[CraftCheckEntry],
    industry: Option<&HashMap<String, IndustrySlot>>,
    options: Option<&RunOptions>,
) -> Result<()> {
    if entries.is_empty() {
        return Ok(());
    }
    let Ok(cargo) = client.call("list_cargo", json!({})).await else {
        return Ok(());
    };
    let Some(cargo_items) = cargo["items"].as_array() else {
        return Ok(());
    };

    let mut owned_industry: Option<HashMap<String, IndustrySlot>> = None;
    let mut recipe_cache: HashMap<(String, u64), Option<Value>> = HashMap::new();
    let mut resolved_steps: Vec<(&CraftCheckEntry, Value, bool, Value)> = Vec::new();
    for entry in entries {
        let Some(mid) =
            resolve_craft_module_id(client, &entry.machine_key, industry, &mut owned_industry).await
        else {
            continue;
        };
        let ready_same_recipe = industry
            .or(owned_industry.as_ref())
            .and_then(|slots| find_slot(slots, &entry.machine_key))
            .is_some_and(|slot| {
                slot.state == gmind_spec::industry_types::IndustryJobState::Ready
                    && slot.started_by_you
                    && slot.recipe_id == Some(entry.recipe_id)
            });
        let cache_key = (mid.to_string(), entry.recipe_id);
        let recipe = if let Some(cached) = recipe_cache.get(&cache_key) {
            cached.clone()
        } else {
            let found = client
                .call(
                    "list_recipes",
                    json!({"module_id": mid, "recipe_id": entry.recipe_id}),
                )
                .await
                .ok()
                .and_then(|listed| {
                    listed["recipes"]
                        .as_array()?
                        .iter()
                        .find(|r| r["recipe_id"].as_u64() == Some(entry.recipe_id))
                        .cloned()
                });
            recipe_cache.insert(cache_key, found.clone());
            found
        };
        if let Some(recipe) = recipe
            && recipe["inputs_per_run"]
                .as_array()
                .is_some_and(|arr| !arr.is_empty())
        {
            resolved_steps.push((entry, mid, ready_same_recipe, recipe));
        }
    }
    if resolved_steps.is_empty() {
        return Ok(());
    }

    // Refuse before starting any job whose collected output is larger than the ship's largest
    // general cargo container capacity (e.g. a 384 m3 Cargo Hold on a ship whose largest container
    // is 349.8 m3) unless a following `install { from_module }` / section delivery handles it, or
    // `fit: true` (single run) can install it directly from the machine onto an open hull spot.
    let max_general_cap = cargo["containers"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|c| c["dedicated"] != true)
        .filter_map(|c| c["capacity"].as_f64().filter(|cap| cap.is_finite() && *cap > 0.0))
        .fold(0.0f64, f64::max);
    if max_general_cap > 0.0 {
        let mut type_info_cache: HashMap<u64, Option<(f64, bool)>> = HashMap::new();
        let mut cached_modules: Option<Vec<Value>> = None;
        for (entry, mid, ready_same_recipe, recipe) in &resolved_steps {
            if entry.leaves_in_machine {
                continue;
            }
            let recipe_name = recipe["name"]
                .as_str()
                .or_else(|| recipe["output_name"].as_str())
                .unwrap_or("recipe")
                .trim();
            for out in recipe_outputs(recipe) {
                let mut is_section = out.name.to_ascii_lowercase().contains("section");
                let mut unit_vol = out.volume_m3;
                if unit_vol.is_none()
                    && let Some(tid) = out.type_id
                {
                    let info = if let Some(cached) = type_info_cache.get(&tid) {
                        *cached
                    } else {
                        let fetched = client
                            .call("show_info", json!({"type_id": tid}))
                            .await
                            .ok()
                            .and_then(|v| {
                                let vol = v["volume"]
                                    .as_f64()
                                    .filter(|f| f.is_finite() && *f > 0.0)?;
                                let grp = v["group_name"]
                                    .as_str()
                                    .or_else(|| v["category_name"].as_str())
                                    .unwrap_or("")
                                    .to_ascii_lowercase();
                                Some((vol, grp.contains("section")))
                            });
                        type_info_cache.insert(tid, fetched);
                        fetched
                    };
                    if let Some((v, sec)) = info {
                        unit_vol = Some(v);
                        is_section |= sec;
                    }
                }
                if !is_section
                    && let Some(vol) = unit_vol
                    && vol > max_general_cap + 1e-4
                {
                    if entry.fit {
                        if entry.runs > 1 {
                            if let Some(opts) = options {
                                opts.log_decision(
                                    "craft_output_too_large",
                                    json!({
                                        "step": entry.step_no,
                                        "recipe_id": entry.recipe_id,
                                        "recipe_name": recipe_name,
                                        "output": out.name,
                                        "output_m3": (vol * 100.0).round() / 100.0,
                                        "largest_container_m3": (max_general_cap * 100.0).round() / 100.0,
                                        "fit": true,
                                        "runs": entry.runs,
                                    }),
                                );
                            }
                            bail!(
                                "{CRAFT_OUTPUT_TOO_LARGE_PREFIX}: step {} ({recipe_name} r{}) with fit: true produces {} x \"{}\" ({vol:.1} m3 each), larger than largest cargo container ({max_general_cap:.1} m3); direct install fits one piece at a time, so use runs: 1",
                                entry.step_no,
                                entry.recipe_id,
                                entry.runs,
                                out.name
                            );
                        }
                        if let Some(Err(why)) = probe_hull_fit_spot(
                            client,
                            mid,
                            *ready_same_recipe,
                            out.type_id,
                            &out.name,
                            cargo_items,
                            &mut cached_modules,
                        )
                        .await
                        {
                            if let Some(opts) = options {
                                opts.log_decision(
                                    "craft_output_too_large",
                                    json!({
                                        "step": entry.step_no,
                                        "recipe_id": entry.recipe_id,
                                        "recipe_name": recipe_name,
                                        "output": out.name,
                                        "output_m3": (vol * 100.0).round() / 100.0,
                                        "largest_container_m3": (max_general_cap * 100.0).round() / 100.0,
                                        "fit": true,
                                        "no_hull_spot": true,
                                        "why": why,
                                    }),
                                );
                            }
                            bail!(
                                "{CRAFT_OUTPUT_TOO_LARGE_PREFIX}: step {} ({recipe_name} r{}) with fit: true produces \"{}\" ({vol:.1} m3), larger than largest cargo container ({max_general_cap:.1} m3), and no interior fit spot is available on the hull ({why})",
                                entry.step_no,
                                entry.recipe_id,
                                out.name
                            );
                        }
                        continue;
                    }
                    if let Some(opts) = options {
                        opts.log_decision(
                            "craft_output_too_large",
                            json!({
                                "step": entry.step_no,
                                "recipe_id": entry.recipe_id,
                                "recipe_name": recipe_name,
                                "output": out.name,
                                "output_m3": (vol * 100.0).round() / 100.0,
                                "largest_container_m3": (max_general_cap * 100.0).round() / 100.0,
                            }),
                        );
                    }
                    bail!(
                        "{CRAFT_OUTPUT_TOO_LARGE_PREFIX}: step {} ({recipe_name} r{}) produces \"{}\" ({vol:.1} m3), larger than largest cargo container ({max_general_cap:.1} m3); use fit: true, follow craft with install using from_module, or fit a larger Cargo Hold",
                        entry.step_no,
                        entry.recipe_id,
                        out.name
                    );
                }
            }
        }
    }

    // Initialize virtual stock from ship cargo, then merge the max with any stacks reported by
    // list_recipes on first sight per material (covering stacks in reach or test fixtures without
    // double-counting across steps).
    let mut stock: BTreeMap<String, (String, f64)> = BTreeMap::new();
    for item in cargo_items {
        if let Some(tn) = item["type_name"].as_str()
            && let Some(qty) = item["quantity"].as_f64().filter(|q| q.is_finite() && *q > 0.0)
        {
            let key = tn.trim().to_ascii_lowercase();
            stock
                .entry(key)
                .and_modify(|(_, sum)| *sum += qty)
                .or_insert_with(|| (tn.trim().to_owned(), qty));
        }
    }
    let mut seen_recipe_mats: BTreeSet<String> = BTreeSet::new();
    for (_, _, _, recipe) in &resolved_steps {
        let mut by_mat: BTreeMap<String, (String, f64)> = BTreeMap::new();
        for inp in recipe["inputs_per_run"].as_array().into_iter().flatten() {
            let mut inp_sum: BTreeMap<String, (String, f64)> = BTreeMap::new();
            for st in inp["stacks"].as_array().into_iter().flatten() {
                if let Some(tn) = st["type_name"].as_str()
                    && let Some(qty) = st["quantity"].as_f64().filter(|q| q.is_finite() && *q > 0.0)
                {
                    let key = tn.trim().to_ascii_lowercase();
                    inp_sum
                        .entry(key)
                        .and_modify(|(_, sum)| *sum += qty)
                        .or_insert_with(|| (tn.trim().to_owned(), qty));
                }
            }
            for (k, (disp, qty)) in inp_sum {
                by_mat
                    .entry(k)
                    .and_modify(|(_, cur)| *cur = cur.max(qty))
                    .or_insert((disp, qty));
            }
        }
        for (k, (disp, qty)) in by_mat {
            if seen_recipe_mats.insert(k.clone()) {
                stock
                    .entry(k)
                    .and_modify(|(_, cur)| *cur = cur.max(qty))
                    .or_insert((disp, qty));
            }
        }
    }

    let mut produced: BTreeMap<String, f64> = BTreeMap::new();
    let mut consumed: BTreeMap<String, f64> = BTreeMap::new();
    let mut hard_shortages: Vec<CraftInputShortage> = Vec::new();
    let mut clipped_shortages: Vec<CraftInputShortage> = Vec::new();

    for (entry, _, _, recipe) in &resolved_steps {
        let recipe_name = recipe["name"]
            .as_str()
            .or_else(|| recipe["output_name"].as_str())
            .unwrap_or("recipe")
            .trim()
            .to_owned();
        let inputs = recipe["inputs_per_run"].as_array().map_or(&[][..], Vec::as_slice);
        let is_kept = |mat: &str| {
            entry
                .keep
                .iter()
                .any(|k| k.trim().eq_ignore_ascii_case(mat.trim()))
        };

        // When list_recipes provides an explicit `stacks` array for an input, the game has already
        // filtered out stacks whose per-stack traits/grade do not qualify (even if they share the
        // same `type_name`). Cap that input's initial cargo stock to those qualifying stacks while
        // still crediting outputs produced by earlier craft steps in this mission.
        let qualifying_caps: Vec<Option<BTreeMap<String, f64>>> = inputs
            .iter()
            .map(|inp| {
                let arr = inp.get("stacks").and_then(Value::as_array)?;
                let mut by_mat: BTreeMap<String, f64> = BTreeMap::new();
                for st in arr {
                    if let Some(tn) = st["type_name"].as_str()
                        && let Some(qty) = st["quantity"].as_f64().filter(|q| q.is_finite() && *q > 0.0)
                    {
                        *by_mat.entry(tn.trim().to_ascii_lowercase()).or_default() += qty;
                    }
                }
                Some(by_mat)
            })
            .collect();

        // Evaluate inputs most-constrained-first (fewest un-kept qualifying materials currently
        // present in stock), preserving recipe order on ties.
        let parsed: Vec<(String, Vec<String>)> = inputs.iter().map(input_accepts).collect();
        let avail_for_input = |idx: usize,
                               key: &str,
                               cur_stock: &BTreeMap<String, (String, f64)>,
                               cur_consumed: &BTreeMap<String, f64>|
         -> (f64, f64) {
            let cargo_avail = cur_stock.get(key).map_or(0.0, |(_, q)| *q);
            if let Some(ref caps) = qualifying_caps[idx] {
                let qual_init = caps.get(key).copied().unwrap_or(0.0);
                let prod = produced.get(key).copied().unwrap_or(0.0);
                let used = cur_consumed.get(key).copied().unwrap_or(0.0);
                let qual_cap = (qual_init + prod - used).max(0.0);
                let avail = cargo_avail.min(qual_cap);
                let non_qual = (cargo_avail - avail).max(0.0);
                (avail, non_qual)
            } else {
                (cargo_avail, 0.0)
            }
        };
        let mut order: Vec<usize> = (0..inputs.len()).collect();
        order.sort_by_key(|&idx| {
            let count = parsed[idx]
                .1
                .iter()
                .filter(|m| {
                    !is_kept(m) && avail_for_input(idx, &m.to_ascii_lowercase(), &stock, &consumed).0 > 1e-6
                })
                .count();
            (count, idx)
        });

        let eval_runs = |base_stock: &BTreeMap<String, (String, f64)>,
                         base_consumed: &BTreeMap<String, f64>,
                         runs: u64| {
            let mut next_stock = base_stock.clone();
            let mut next_consumed = base_consumed.clone();
            let mut shortages: Vec<(usize, CraftInputShortage)> = Vec::new();
            let mut min_achievable = runs;
            for &idx in &order {
                let inp = &inputs[idx];
                let (ref label, ref accepts) = parsed[idx];
                let fallback_per = inp["per_run"]
                    .as_f64()
                    .or_else(|| inp["quantity"].as_f64())
                    .unwrap_or(0.0);
                let mut best: Option<(String, String, f64, f64, f64)> = None;
                let mut had_kept_stock = false;
                let mut candidates: Vec<CraftInputCandidate> = Vec::new();
                for mat in accepts {
                    let key = mat.to_ascii_lowercase();
                    let (avail, non_qual) = avail_for_input(idx, &key, &next_stock, &next_consumed);
                    let used_earlier = next_consumed.get(&key).copied().unwrap_or(0.0);
                    let disp = next_stock
                        .get(&key)
                        .map_or_else(|| mat.clone(), |(d, _)| d.clone());
                    let kept = is_kept(mat);
                    let per_run = input_per_run_for_material(inp, &cargo, mat);
                    let cand_needed = if per_run > 0.0 { per_run } else { fallback_per } * runs as f64;
                    if avail > 1e-6 || non_qual > 1e-6 {
                        let reason = if kept {
                            "kept"
                        } else if avail <= 1e-6 {
                            "non_qualifying"
                        } else {
                            "short"
                        };
                        candidates.push(CraftInputCandidate {
                            material: disp.clone(),
                            needed: cand_needed,
                            qualifying: avail,
                            non_qualifying: non_qual,
                            kept,
                            reason,
                        });
                    } else if used_earlier > 1e-6 {
                        candidates.push(CraftInputCandidate {
                            material: disp.clone(),
                            needed: cand_needed,
                            qualifying: 0.0,
                            non_qualifying: 0.0,
                            kept,
                            reason: if kept { "kept" } else { "used_earlier" },
                        });
                    }
                    if kept {
                        if avail > 1e-6 {
                            had_kept_stock = true;
                        }
                        continue;
                    }
                    if per_run <= 0.0 {
                        continue;
                    }
                    let ratio = avail / per_run;
                    let better = best.as_ref().is_none_or(|(_, _, b_avail, b_per, b_non_qual)| {
                        let b_ratio = *b_avail / *b_per;
                        ratio > b_ratio + 1e-9
                            || ((ratio - b_ratio).abs() <= 1e-9 && non_qual > *b_non_qual + 1e-6)
                    });
                    if better {
                        best = Some((key, disp, avail, per_run, non_qual));
                    }
                }
                let sort_candidates = |list: &mut Vec<CraftInputCandidate>, primary: Option<&str>| {
                    let rank = |c: &CraftInputCandidate| -> (u8, u8) {
                        let is_primary = primary
                            .is_some_and(|p| p.eq_ignore_ascii_case(&c.material));
                        let group = if is_primary {
                            0
                        } else if !c.kept && c.qualifying > 1e-6 {
                            1
                        } else if c.kept {
                            2
                        } else if c.non_qualifying > 1e-6 {
                            3
                        } else {
                            4
                        };
                        (group, 0)
                    };
                    list.sort_by(|a, b| {
                        rank(a)
                            .cmp(&rank(b))
                            .then_with(|| {
                                let ar = if a.needed > 0.0 { a.qualifying / a.needed } else { 0.0 };
                                let br = if b.needed > 0.0 { b.qualifying / b.needed } else { 0.0 };
                                br.total_cmp(&ar)
                            })
                            .then_with(|| b.non_qualifying.total_cmp(&a.non_qualifying))
                            .then_with(|| a.material.cmp(&b.material))
                    });
                };
                let Some((key, disp, avail, per_run, non_qual)) = best else {
                    if fallback_per > 0.0 {
                        min_achievable = 0;
                        sort_candidates(&mut candidates, None);
                        shortages.push((
                            idx,
                            CraftInputShortage {
                                step_no: entry.step_no,
                                recipe_id: entry.recipe_id,
                                recipe_name: recipe_name.clone(),
                                runs,
                                input_name: label.clone(),
                                needed: fallback_per * runs as f64,
                                have: 0.0,
                                non_qualifying: 0.0,
                                material: None,
                                kept_only: had_kept_stock,
                                candidates,
                            },
                        ));
                    }
                    continue;
                };
                let need_total = per_run * runs as f64;
                let max_for_input = if avail + 1e-6 >= need_total {
                    runs
                } else {
                    ((avail + 1e-6) / per_run).floor().max(0.0) as u64
                };
                min_achievable = min_achievable.min(max_for_input);
                if avail + 1e-6 >= need_total {
                    if let Some((_, q)) = next_stock.get_mut(&key) {
                        *q = (*q - need_total).max(0.0);
                    }
                    *next_consumed.entry(key).or_default() += need_total;
                } else {
                    if let Some((_, q)) = next_stock.get_mut(&key) {
                        *q = (*q - avail).max(0.0);
                    }
                    *next_consumed.entry(key).or_default() += avail;
                    let primary = (avail > 1e-6 || non_qual > 1e-6).then_some(disp);
                    sort_candidates(&mut candidates, primary.as_deref());
                    shortages.push((
                        idx,
                        CraftInputShortage {
                            step_no: entry.step_no,
                            recipe_id: entry.recipe_id,
                            recipe_name: recipe_name.clone(),
                            runs,
                            input_name: label.clone(),
                            needed: need_total,
                            have: avail,
                            non_qualifying: non_qual,
                            material: primary,
                            kept_only: avail <= 1e-6 && non_qual <= 1e-6 && had_kept_stock,
                            candidates,
                        },
                    ));
                }
            }
            shortages.sort_by_key(|(idx, _)| *idx);
            let shortages: Vec<CraftInputShortage> = shortages.into_iter().map(|(_, s)| s).collect();
            (next_stock, next_consumed, shortages, min_achievable)
        };

        let (next_stock, next_consumed, step_shortages, achievable) =
            eval_runs(&stock, &consumed, entry.runs);
        if step_shortages.is_empty() {
            stock = next_stock;
            consumed = next_consumed;
            if !entry.leave && !entry.fit {
                for out in recipe_outputs(recipe) {
                    let key = out.name.to_ascii_lowercase();
                    let added = out.qty * entry.runs as f64;
                    *produced.entry(key.clone()).or_default() += added;
                    stock
                        .entry(key)
                        .and_modify(|(_, q)| *q += added)
                        .or_insert((out.name, added));
                }
            }
        } else if !entry.leave && !entry.fit && entry.runs > 1 && achievable >= 1 && achievable < entry.runs {
            let (clipped_stock, clipped_consumed, _, _) = eval_runs(&stock, &consumed, achievable);
            stock = clipped_stock;
            consumed = clipped_consumed;
            for out in recipe_outputs(recipe) {
                let key = out.name.to_ascii_lowercase();
                let added = out.qty * achievable as f64;
                *produced.entry(key.clone()).or_default() += added;
                stock
                    .entry(key)
                    .and_modify(|(_, q)| *q += added)
                    .or_insert((out.name, added));
            }
            clipped_shortages.extend(step_shortages);
        } else {
            stock = next_stock;
            consumed = next_consumed;
            hard_shortages.extend(step_shortages);
        }
    }

    if hard_shortages.is_empty() {
        return Ok(());
    }
    let mut all_shortages = clipped_shortages;
    all_shortages.extend(hard_shortages);
    let summary = all_shortages
        .iter()
        .map(CraftInputShortage::format_short)
        .collect::<Vec<_>>()
        .join("; ");
    if let Some(opts) = options {
        opts.log_decision(
            "craft_shortages",
            json!({
                "count": all_shortages.len(),
                "shortages": all_shortages.iter().map(CraftInputShortage::to_json).collect::<Vec<_>>(),
            }),
        );
    }
    bail!(
        "{CRAFT_SHORTAGES_PREFIX} ({} short): {summary}",
        all_shortages.len()
    )
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use gmind_client::MockClient;

    /// A printer that makes recipe `recipe_id` from a volume of metal and some filler, with stacks aboard, and the
    /// stacks of a job without Platinoids.
    pub fn stock_up(client: &mut MockClient, recipe_id: u64) -> Value {
        let stack = |item_id: u64, material: &str, kg: f64| json!({"item_id": item_id, "type_name": material, "quantity": kg});
        let (iron, copper) = ([stack(10, "Nickel-iron", 9_000.0), stack(11, "Nickel-iron", 7_000.0)], stack(12, "Copper", 10_000.0));
        let (platinoids, feldspar) = (stack(13, "Platinoids", 90_000.0), stack(20, "Feldspar", 100_000.0));
        let metal = json!([copper, iron[0], iron[1], platinoids]);
        let recipe = json!({"recipe_id": recipe_id, "name": "Plate", "inputs_per_run": [
            {"name": "Metal", "per_run": 1_360.0, "per_run_m3": 0.17, "stacks": metal},
            {"name": "Filler", "per_run": 150.0, "stacks": [platinoids, iron[0], iron[1], copper, feldspar]},
        ]});
        client.set_default("list_recipes", json!({"recipes": [recipe]}));
        client.set_default("list_cargo", json!({"items": [
            {"type_name": "Nickel-iron", "quantity": 9_000.0, "volume": 1.125},
            {"type_name": "Copper", "quantity": 8_960.0, "volume": 1.0},
            {"type_name": "Copper", "quantity": 1_040.0, "volume": 0.116},
        ]}));
        client.set_default("start_job", json!({"started": true}));
        json!([10, 11, 20])
    }

    async fn start(client: &mut MockClient, keep: &[&str]) -> Result<Value> {
        let keep: Vec<String> = keep.iter().map(|name| name.to_string()).collect();
        start_job(client, &json!(7), 69, Some(2), &keep, &RunOptions::default()).await
    }

    #[tokio::test]
    async fn a_job_takes_nothing_of_the_materials_that_it_is_to_keep() {
        let mut client = MockClient::new();
        let without_platinoids = stock_up(&mut client, 69);
        for (keep, stacks) in [
            (vec!["Platinoids"], without_platinoids),
            (vec!["platinoids ", "Salts", "nickel-iron"], json!([12, 20])),
            // What the first input takes is not there for the second.
            (vec!["Platinoids", "Feldspar"], json!([10, 11, 12])),
        ] {
            start(&mut client, &keep).await.unwrap();
            let job = client.history().last().unwrap();
            let wanted = json!({"module_id": 7, "recipe_id": 69, "runs": 2, "item_ids": stacks});
            assert_eq!((job.command.as_str(), &job.arguments), ("start_job", &wanted), "{keep:?}");
        }
        // Without such a list the game picks, and is asked nothing before.
        let asked = client.history().len();
        start(&mut client, &[]).await.unwrap();
        let sent: Vec<_> = client.history()[asked..].iter().map(|call| (call.command.as_str(), &call.arguments)).collect();
        assert_eq!(sent, [("start_job", &json!({"module_id": 7, "recipe_id": 69, "runs": 2}))]);
    }

    #[tokio::test]
    async fn no_job_starts_when_an_input_has_nothing_left_to_take() {
        let nothing = json!({"name": "Metal", "per_run": 1.0, "stacks": []});
        for (keep, recipes, told) in [
            (vec!["Platinoids", "Nickel-iron", "Feldspar"], None, "\"Filler\" of \"Plate\": Copper goes into another input, Feldspar is to be kept, Nickel-iron is to be kept, Platinoids is to be kept"),
            (vec!["Platinoids"], Some(json!([{"recipe_id": 69, "name": "Plate", "inputs_per_run": [nothing]}])), "\"Metal\" of \"Plate\": no stack fits it"),
            // The game picks freely for a job without stacks, so the list has to be the one that was asked for.
            (vec!["Platinoids"], Some(json!([])), "names no inputs of recipe 69"),
        ] {
            let mut client = MockClient::new();
            stock_up(&mut client, 69);
            if let Some(recipes) = recipes {
                client.set_default("list_recipes", json!({"recipes": recipes}));
            }
            let refused = start(&mut client, &keep).await.unwrap_err().to_string();
            assert!(refused.contains(told), "{refused}");
            assert!(client.history().iter().all(|call| call.command != "start_job"), "{told}");
        }
    }

    #[tokio::test]
    async fn a_job_takes_as_many_runs_as_the_game_allows() {
        let stock_clipped = "20 runs is more than these stacks allow here: at most 17 (each input takes one material, \
                             drawn from every stack of it the job lists, and the facility caps the runs at 25)";
        let facility_capped = "50 runs is more than these stacks allow here: at most 25 (each input takes one material, \
                               drawn from every stack of it the job lists, and the facility caps the runs at 25)";
        for (refusal, req, expected_runs, expected_clipped) in [
            (stock_clipped, 20, vec![20, 17], Some(true)),
            (facility_capped, 50, vec![50, 25], Some(false)),
            ("The printer is busy: at most 1 job", 25, vec![25], None),
        ] {
            let mut client = MockClient::new();
            client.set_default("start_job", json!({"started": true}));
            client.push_error("start_job", gmind_client::GameError::new(-32000, "game_error", refusal));
            let done = start_job(&mut client, &json!(7), 18, Some(req), &[], &RunOptions::default()).await;
            let sent: Vec<_> = client
                .history()
                .iter()
                .filter(|call| call.command == "start_job")
                .map(|call| call.arguments["runs"].as_u64().unwrap())
                .collect();
            assert_eq!((sent, done.is_ok()), (expected_runs, expected_clipped.is_some()), "{refusal}");
            if let Some(want_clip) = expected_clipped {
                let val = done.unwrap();
                assert_eq!(val["clipped_to_stock"] == true, want_clip, "{refusal}: {val}");
            }
        }
    }

    #[test]
    fn an_input_takes_the_material_that_is_enough_for_the_most_runs() {
        let stack = |item_id: u64, material: &str, kg: f64| json!({"item_id": item_id, "type_name": material, "quantity": kg});
        let cargo = json!({"items": [
            {"type_name": "Foam", "quantity": 100.0, "volume": 1.0},
            {"type_name": "Copper", "quantity": 8_960.0, "volume": 1.0},
        ]});
        let mut input = json!({"name": "Any", "per_run": 896.0, "stacks": [
            stack(1, "Copper", 8_960.0), stack(2, "Foam", 1_000.0), stack(3, "Elsewhere", 5_000.0),
        ]});
        let mut taken = || {
            let recipe = json!({"name": "Plate", "inputs_per_run": [input]});
            input["per_run_m3"] = json!(0.1);
            stacks_beside(&recipe, &cargo, &["Salts".into()]).unwrap()
        };
        // 1 m³ of copper weighs more than 10 m³ of foam. A material that is not in the hold counts as what the game takes.
        assert_eq!((taken(), taken()), (vec![json!(1)], vec![json!(2)]));
    }

    #[tokio::test]
    async fn collect_output_reroutes_or_consolidates_multi_hold_destination_full() {
        let opts = RunOptions::default();

        // 1. Default destination full while a second general hold already has >= required m3 free
        //    -> retries directly with destination_id (no moves needed).
        let mut reroute = MockClient::new();
        reroute.push_error(
            "collect_output",
            gmind_client::GameError::new(
                -32000,
                "game_error",
                "DigitalChemistryJobError_DestinationFull: free 2.0, required 8",
            ),
        );
        reroute.set_default("collect_output", json!({"items": [{"type_name": "Cast Torch", "quantity": 1}]}));
        reroute.set_default(
            "list_cargo",
            json!({
                "containers": [
                    {"container_id": 101, "free": 2.0, "dedicated": false},
                    {"container_id": 102, "free": 28.46, "dedicated": false},
                ],
                "items": []
            }),
        );
        let out = collect_output(&mut reroute, &json!(11), &opts).await.unwrap();
        assert_eq!(out["items"][0]["type_name"], "Cast Torch");
        let collects: Vec<_> = reroute
            .history()
            .iter()
            .filter(|c| c.command == "collect_output")
            .collect();
        assert_eq!(collects.len(), 2);
        assert_eq!(collects[1].arguments, json!({"module_id": 11, "destination_id": 102}));

        // 2. Live fragmented case (free 8.70876, required 8 split across 3 holds: 5.0 + 3.4 + 0.31)
        //    -> consolidates stacks out of the roomiest hold via move_to_container and collects.
        let mut consolidate = MockClient::new();
        consolidate.push_error(
            "collect_output",
            gmind_client::GameError::new(
                -32000,
                "game_error",
                "DigitalChemistryJobError_DestinationFull: free 8.70876, required 8",
            ),
        );
        consolidate.set_default("collect_output", json!({"items": [{"type_name": "Cast Torch", "quantity": 1}]}));
        consolidate.set_default("move_to_container", json!({"moved": true}));
        consolidate.set_default(
            "list_cargo",
            json!({
                "containers": [
                    {"container_id": 201, "free": 5.0, "dedicated": false},
                    {"container_id": 202, "free": 3.4, "dedicated": false},
                    {"container_id": 203, "free": 0.31, "dedicated": false},
                ],
                "items": [
                    {"item_id": 9001, "container_id": 201, "type_name": "Conductor Winding", "quantity": 20.0, "volume": 2.2},
                    {"item_id": 9002, "container_id": 201, "type_name": "Signal Wiring", "quantity": 10.0, "volume": 1.0},
                ]
            }),
        );
        let out2 = collect_output(&mut consolidate, &json!(11), &opts).await.unwrap();
        assert_eq!(out2["items"][0]["type_name"], "Cast Torch");
        let moves: Vec<_> = consolidate
            .history()
            .iter()
            .filter(|c| c.command == "move_to_container")
            .collect();
        assert_eq!(moves.len(), 2, "must move 2.2 + 1.0 m3 out of hold 201 into 202");
        assert_eq!(moves[0].arguments, json!({"item_id": 9001, "container_id": 202}));
        assert_eq!(moves[1].arguments, json!({"item_id": 9002, "container_id": 202}));
        let last_collect = consolidate
            .history()
            .iter()
            .rfind(|c| c.command == "collect_output")
            .unwrap();
        assert_eq!(last_collect.arguments, json!({"module_id": 11, "destination_id": 201}));

        // 3. Truly full holds (total free 1.28 < required 2) -> fails immediately without extra
        //    collect_output or move_to_container calls.
        let mut truly_full = MockClient::new();
        truly_full.push_error(
            "collect_output",
            gmind_client::GameError::new(
                -32000,
                "game_error",
                "DigitalChemistryJobError_DestinationFull: free 1.28332, required 2",
            ),
        );
        truly_full.set_default(
            "list_cargo",
            json!({
                "containers": [{"container_id": 301, "free": 1.28, "dedicated": false}],
                "items": []
            }),
        );
        assert!(collect_output(&mut truly_full, &json!(11), &opts).await.is_err());
        assert_eq!(
            truly_full.history().iter().filter(|c| c.command == "collect_output").count(),
            1
        );
        assert_eq!(
            truly_full.history().iter().filter(|c| c.command == "move_to_container").count(),
            0
        );

        // 4. Failed whole-stack move skips the failing stack cleanly (no retry loop), container_id 0
        //    is ignored, and pending: true polls list_cargo until target free space reflects the move.
        let fast_opts = RunOptions {
            poll_interval: std::time::Duration::ZERO,
            ..RunOptions::default()
        };
        let mut pending = MockClient::new();
        pending.push_error(
            "collect_output",
            gmind_client::GameError::new(
                -32000,
                "game_error",
                "DigitalChemistryJobError_DestinationFull: free 8.70876, required 8",
            ),
        );
        pending.set_default("collect_output", json!({"items": [{"type_name": "Cast Torch", "quantity": 1}]}));
        pending.push_error(
            "move_to_container",
            gmind_client::GameError::new(-32000, "refused", "stack locked"),
        );
        pending.set_default("move_to_container", json!({"pending": true}));
        pending.push_reply(
            "list_cargo",
            json!({
                "containers": [
                    {"container_id": 0, "free": 99.0, "dedicated": false},
                    {"container_id": 401, "free": 5.0, "dedicated": false},
                    {"container_id": 402, "free": 4.0, "dedicated": false},
                ],
                "items": [
                    {"item_id": 9101, "container_id": 401, "type_name": "Locked", "quantity": 5.0, "volume": 3.5},
                    {"item_id": 9102, "container_id": 401, "type_name": "Plate", "quantity": 10.0, "volume": 3.2},
                ]
            }),
        );
        // First poll after pending move still shows old free (5.0), second poll shows settled 8.2.
        pending.push_reply(
            "list_cargo",
            json!({"containers": [{"container_id": 401, "free": 5.0, "dedicated": false}], "items": []}),
        );
        pending.set_default(
            "list_cargo",
            json!({"containers": [{"container_id": 401, "free": 8.2, "dedicated": false}], "items": []}),
        );
        let out4 = collect_output(&mut pending, &json!(11), &fast_opts).await.unwrap();
        assert_eq!(out4["items"][0]["type_name"], "Cast Torch");
        let moved_ids: Vec<_> = pending
            .history()
            .iter()
            .filter(|c| c.command == "move_to_container")
            .map(|c| c.arguments["item_id"].as_u64().unwrap())
            .collect();
        assert_eq!(moved_ids, vec![9101, 9102], "locked stack 9101 must be tried once and skipped");
        let cargo_polls = pending.history().iter().filter(|c| c.command == "list_cargo").count();
        assert_eq!(cargo_polls, 3, "initial list_cargo plus 2 polls waiting for pending move");
        let final_dest = pending
            .history()
            .iter()
            .rfind(|c| c.command == "collect_output")
            .unwrap()
            .arguments["destination_id"]
            .as_u64();
        assert_eq!(final_dest, Some(401), "container_id 0 must never be selected");
    }

    fn nest_recipe_json(c_salt_stacks: Value) -> Value {
        json!({
            "recipe_id": 319,
            "name": "Nest",
            "inputs_per_run": [
                {
                    "index": 0,
                    "name": "Any item carrying: Structural Metal Density",
                    "per_run": 19_713.0,
                    "per_run_m3": 2.5,
                    "stacks": [
                        {"item_id": 1001, "type_name": "Nickel-iron", "quantity": 50_000.0},
                        {"item_id": 1002, "type_name": "Platinoids", "quantity": 80_000.0},
                    ]
                },
                {
                    "index": 1,
                    "name": "Any item carrying: Glass Formation, Mineral Density",
                    "per_run": 3_188.0,
                    "per_run_m3": 1.2,
                    "stacks": [{"item_id": 2001, "type_name": "Feldspar", "quantity": 40_000.0}]
                },
                {
                    "index": 2,
                    "name": "Any item carrying: Melt Cooling, Light Material Density",
                    "per_run": 1_996.0,
                    "per_run_m3": 2.0,
                    "stacks": [{"item_id": 3001, "type_name": "Water", "quantity": 8_000.0}]
                },
                {
                    "index": 3,
                    "name": "Any item carrying: Entanglement, Quick Signal, Light Material Density",
                    "per_run": 100.0,
                    "per_run_m3": 0.05,
                    "stacks": c_salt_stacks
                },
                {
                    "index": 4,
                    "name": "Any item carrying: Quick Signal, Light Material Density",
                    "per_run": 200.0,
                    "per_run_m3": 0.1,
                    "stacks": c_salt_stacks
                }
            ]
        })
    }

    #[tokio::test]
    async fn start_job_partitions_shared_material_inputs_and_splits_single_stack_for_nest() {
        let opts = RunOptions::default();

        // 1. Multiple C-Salt stacks (like live Nest r319) with keep=[]: initial start_job without
        //    item_ids fails with "Nothing in reach fits"; retry picks one C-Salt stack for input 3
        //    and leaves the remaining C-Salt stacks out of item_ids for input 4, without splitting.
        let mut multi = MockClient::new();
        let c_salts = json!([
            {"item_id": 4001, "type_name": "C-Salt", "quantity": 786.0},
            {"item_id": 4002, "type_name": "C-Salt", "quantity": 180.0},
            {"item_id": 4003, "type_name": "C-Salt", "quantity": 55.0},
        ]);
        multi.push_error(
            "start_job",
            gmind_client::GameError::new(
                -32000,
                "game_error",
                "Nothing in reach fits Any item carrying: Quick Signal, Light Material Density (0.1 m3 per run)",
            ),
        );
        multi.set_default("start_job", json!({"started": true}));
        multi.set_default("list_recipes", json!({"recipes": [nest_recipe_json(c_salts)]}));
        multi.set_default(
            "list_cargo",
            json!({
                "containers": [{"container_id": 1, "free": 100.0, "dedicated": false}],
                "items": [
                    {"item_id": 4001, "container_id": 1, "type_name": "C-Salt", "quantity": 786.0, "volume": 0.393},
                    {"item_id": 4002, "container_id": 1, "type_name": "C-Salt", "quantity": 180.0, "volume": 0.09},
                    {"item_id": 4003, "container_id": 1, "type_name": "C-Salt", "quantity": 55.0, "volume": 0.0275},
                ]
            }),
        );
        start_job(&mut multi, &json!(99), 319, Some(1), &[], &opts).await.unwrap();
        let start_calls: Vec<_> = multi
            .history()
            .iter()
            .filter(|c| c.command == "start_job")
            .collect();
        assert_eq!(start_calls.len(), 2);
        assert!(start_calls[0].arguments.get("item_ids").is_none());
        let retry_ids = start_calls[1].arguments["item_ids"].as_array().unwrap();
        assert!(retry_ids.contains(&json!(4002)), "smallest C-Salt stack >= 100 kg must go to input 3: {retry_ids:?}");
        assert!(!retry_ids.contains(&json!(4001)), "remaining C-Salt must stay out of item_ids for input 4: {retry_ids:?}");
        assert!(
            multi.history().iter().all(|c| c.command != "split_stack"),
            "multiple C-Salt stacks need no split_stack"
        );

        // 2. Single merged 500 kg C-Salt stack in an over-capacity hold -> moves to roomy hold,
        //    splits ~101 kg off into new stack 4999, passes 4999 in item_ids, leaves ~399 kg in cargo.
        let mut single = MockClient::new();
        let merged = json!([{"item_id": 4100, "type_name": "C-Salt", "quantity": 500.0}]);
        single.push_error(
            "start_job",
            gmind_client::GameError::new(
                -32000,
                "game_error",
                "Nothing in reach fits Any item carrying: Quick Signal, Light Material Density",
            ),
        );
        single.set_default("start_job", json!({"started": true}));
        single.set_default("list_recipes", json!({"recipes": [nest_recipe_json(merged)]}));
        single.set_default(
            "list_cargo",
            json!({
                "containers": [
                    {"container_id": 1, "free": -0.5, "dedicated": false},
                    {"container_id": 2, "free": 50.0, "dedicated": false},
                ],
                "items": [
                    {"item_id": 4100, "container_id": 1, "type_name": "C-Salt", "quantity": 500.0, "volume": 0.25},
                ]
            }),
        );
        single.push_error(
            "split_stack",
            gmind_client::GameError::new(-32000, "game_error", "NotEnoughCargoSpace available -0.5"),
        );
        single.set_default("move_to_container", json!({"ok": true}));
        single.set_default("split_stack", json!({"new_item_id": 4999}));
        start_job(&mut single, &json!(99), 319, Some(1), &[], &opts).await.unwrap();
        assert!(
            single
                .history()
                .iter()
                .any(|c| c.command == "move_to_container" && c.arguments == json!({"item_id": 4100, "container_id": 2}))
        );
        let split_call = single.history().iter().rfind(|c| c.command == "split_stack").unwrap();
        let split_qty = split_call.arguments["quantity"].as_f64().unwrap();
        assert!((100.0..=105.0).contains(&split_qty), "split_qty={split_qty}");
        let last_start = single.history().iter().rfind(|c| c.command == "start_job").unwrap();
        let ids = last_start.arguments["item_ids"].as_array().unwrap();
        assert!(ids.contains(&json!(4999)) && !ids.contains(&json!(4100)), "{ids:?}");

        // 3. With keep=["Platinoids"]: Nest skips Platinoids (picks Nickel-iron), partitions C-Salt
        //    cleanly (since Platinoids does not fit input 4), and starts on the first start_job call.
        let mut with_keep = MockClient::new();
        let c_salts2 = json!([
            {"item_id": 4201, "type_name": "C-Salt", "quantity": 400.0},
            {"item_id": 4202, "type_name": "C-Salt", "quantity": 150.0},
        ]);
        with_keep.set_default("list_recipes", json!({"recipes": [nest_recipe_json(c_salts2)]}));
        with_keep.set_default(
            "list_cargo",
            json!({
                "items": [
                    {"item_id": 4201, "type_name": "C-Salt", "quantity": 400.0, "volume": 0.2},
                    {"item_id": 4202, "type_name": "C-Salt", "quantity": 150.0, "volume": 0.075},
                ]
            }),
        );
        with_keep.set_default("start_job", json!({"started": true}));
        start_job(&mut with_keep, &json!(99), 319, Some(1), &["Platinoids".into()], &opts)
            .await
            .unwrap();
        let call = with_keep.history().iter().rfind(|c| c.command == "start_job").unwrap();
        let ids = call.arguments["item_ids"].as_array().unwrap();
        assert_eq!(ids, &[json!(1001), json!(2001), json!(3001), json!(4202)]);

        // 4. Genuine shortage (only 150 kg C-Salt total < 100 + 200 kg): no split_stack, original error returned.
        let mut short = MockClient::new();
        let short_salt = json!([{"item_id": 4301, "type_name": "C-Salt", "quantity": 150.0}]);
        short.push_error(
            "start_job",
            gmind_client::GameError::new(
                -32000,
                "game_error",
                "Nothing in reach fits Any item carrying: Quick Signal, Light Material Density",
            ),
        );
        short.set_default("list_recipes", json!({"recipes": [nest_recipe_json(short_salt)]}));
        short.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 4301, "type_name": "C-Salt", "quantity": 150.0, "volume": 0.075}]}),
        );
        let err = start_job(&mut short, &json!(99), 319, Some(1), &[], &opts)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("Nothing in reach fits"), "{err}");
        assert!(short.history().iter().all(|c| c.command != "split_stack"));
    }

    #[tokio::test]
    async fn check_mission_craft_inputs_reports_all_shortages_cumulatively_and_credits_intermediates() {
        // 1. Single craft step missing 2 distinct parts reports BOTH shortages in one error.
        let mut client = MockClient::new();
        client.set_default(
            "list_industry",
            json!({"modules": [{"module_id": 50, "name": "Emergency Assembler", "job": {"state": "idle"}}]}),
        );
        client.set_default(
            "list_cargo",
            json!({"items": [
                {"item_id": 1, "type_name": "Structural Plate", "quantity": 100.0, "volume": 10.0},
                {"item_id": 2, "type_name": "Conductor Winding", "quantity": 40.0, "volume": 4.0},
            ]}),
        );
        client.set_default(
            "list_recipes",
            json!({"recipes": [{
                "recipe_id": 233,
                "name": "Command Pod",
                "output_name": "Command Pod",
                "output_qty": 1.0,
                "inputs_per_run": [
                    {"type_name": "Structural Plate", "per_run": 300.0},
                    {"type_name": "Conductor Winding", "per_run": 40.0},
                    {"type_name": "Control Frame", "per_run": 3.0},
                ]
            }]}),
        );
        let steps = crate::parse_mission_str(
            r#"[{"do": "craft", "module": "Emergency Assembler", "recipe_id": 233, "runs": 1}]"#,
        )
        .unwrap();
        let err = check_mission_craft_inputs(
            &mut client,
            &collect_craft_checks_from_steps(steps.iter().map(|ps| &ps.step)),
            None,
            None,
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(err.starts_with(CRAFT_SHORTAGES_PREFIX), "{err}");
        assert!(err.contains("2 short"), "expected both missing parts at once: {err}");
        assert!(err.contains("Structural Plate") && err.contains("short 200"), "{err}");
        assert!(err.contains("Control Frame") && err.contains("short 3"), "{err}");

        // 2. Two craft steps cumulatively exceeding shared cargo report the second step's shortage upfront.
        let mut cum = MockClient::new();
        cum.set_default(
            "list_industry",
            json!({"modules": [{"module_id": 50, "name": "Emergency Printer", "job": {"state": "idle"}}]}),
        );
        cum.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 1, "type_name": "Logic Die", "quantity": 3.0, "volume": 0.3}]}),
        );
        cum.set_default(
            "list_recipes",
            json!({"recipes": [{
                "recipe_id": 198,
                "name": "Control Frame",
                "output_name": "Control Frame",
                "output_qty": 1.0,
                "inputs_per_run": [{"type_name": "Logic Die", "per_run": 2.0}]
            }]}),
        );
        let two_steps = crate::parse_mission_str(
            r#"[
                {"do": "craft", "module": "Emergency Printer", "recipe_id": 198, "runs": 1},
                {"do": "craft", "module": "Emergency Printer", "recipe_id": 198, "runs": 1}
            ]"#,
        )
        .unwrap();
        let err2 = check_mission_craft_inputs(
            &mut cum,
            &collect_craft_checks_from_steps(two_steps.iter().map(|ps| &ps.step)),
            None,
            None,
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(err2.contains("step 2") && err2.contains("have 1 Logic Die, short 1"), "{err2}");

        // 3. Two-stage craft chain credits step 1's output into step 2 with zero false shortages.
        let mut chain = MockClient::new();
        chain.set_default(
            "list_industry",
            json!({"modules": [{"module_id": 50, "name": "Emergency Printer", "job": {"state": "idle"}}]}),
        );
        chain.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 1, "type_name": "Silica", "quantity": 50.0, "volume": 1.0}]}),
        );
        chain.set_default(
            "list_recipes",
            json!({"recipes": [
                {
                    "recipe_id": 197,
                    "name": "Logic Die",
                    "output_name": "Logic Die",
                    "output_qty": 2.0,
                    "inputs_per_run": [{"type_name": "Silica", "per_run": 10.0}]
                },
                {
                    "recipe_id": 198,
                    "name": "Control Frame",
                    "output_name": "Control Frame",
                    "output_qty": 1.0,
                    "inputs_per_run": [{"type_name": "Logic Die", "per_run": 2.0}]
                }
            ]}),
        );
        let chain_steps = crate::parse_mission_str(
            r#"[
                {"do": "craft", "module": "Emergency Printer", "recipe_id": 197, "runs": 1},
                {"do": "craft", "module": "Emergency Printer", "recipe_id": 198, "runs": 1}
            ]"#,
        )
        .unwrap();
        check_mission_craft_inputs(
            &mut chain,
            &collect_craft_checks_from_steps(chain_steps.iter().map(|ps| &ps.step)),
            None,
            None,
        )
        .await
        .expect("step 2 must see Logic Die credited from step 1");

        // 4. Craft after can_take is skipped before cargo acquisition; standalone clipped runs > 1 passes.
        let after_take = crate::parse_mission_str(
            r#"[
                {"do": "can_take"},
                {"do": "craft", "module": "Refinery", "recipe_id": 2, "runs": 20}
            ]"#,
        )
        .unwrap();
        assert!(collect_craft_checks_from_steps(after_take.iter().map(|ps| &ps.step)).is_empty());

        let mut clipped = MockClient::new();
        clipped.set_default(
            "list_industry",
            json!({"modules": [{"module_id": 60, "name": "Refinery", "job": {"state": "idle"}}]}),
        );
        clipped.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 1, "type_name": "Pyroxenite", "quantity": 17.0, "volume": 17.0}]}),
        );
        clipped.set_default(
            "list_recipes",
            json!({"recipes": [{
                "recipe_id": 2,
                "name": "Refine Pyroxenite",
                "output_name": "Nickel-iron",
                "output_qty": 100.0,
                "inputs_per_run": [{"type_name": "Pyroxenite", "per_run": 1.0}]
            }]}),
        );
        let refine_steps = crate::parse_mission_str(
            r#"[{"do": "craft", "module": "Refinery", "recipe_id": 2, "runs": 20}]"#,
        )
        .unwrap();
        check_mission_craft_inputs(
            &mut clipped,
            &collect_craft_checks_from_steps(refine_steps.iter().map(|ps| &ps.step)),
            None,
            None,
        )
        .await
        .expect("standalone runs > 1 batch with >= 1 achievable run must allow stock clipping");

        // 5. Craft output larger than largest cargo container (e.g. 384 m3 Cargo Hold vs 349.8 m3 hold)
        //    is refused before starting unless followed by install { from_module }.
        let mut oversized = MockClient::new();
        oversized.set_default(
            "list_industry",
            json!({"modules": [{"module_id": 70, "name": "Emergency Printer", "job": {"state": "idle"}}]}),
        );
        oversized.set_default(
            "list_cargo",
            json!({
                "containers": [{"container_id": 1, "name": "Cargo Hold", "capacity": 349.8, "free": 300.0, "dedicated": false}],
                "items": [{"item_id": 1, "type_name": "Structural Plate", "quantity": 500.0, "volume": 50.0}]
            }),
        );
        oversized.set_default(
            "list_recipes",
            json!({"recipes": [{
                "recipe_id": 233,
                "name": "Cargo Hold",
                "outputs_per_run": [{"type_id": 99901, "type_name": "Cargo Hold", "per_run": 1.0}],
                "inputs_per_run": [{"type_name": "Structural Plate", "per_run": 100.0}]
            }]}),
        );
        oversized.set_default(
            "show_info",
            json!({"type_id": 99901, "name": "Cargo Hold", "group_name": "Cargo Hold", "volume": 384.0}),
        );
        let bare_hold = crate::parse_mission_str(
            r#"[{"do": "craft", "module": "Emergency Printer", "recipe_id": 233, "runs": 1}]"#,
        )
        .unwrap();
        let err_big = check_mission_craft_inputs(
            &mut oversized,
            &collect_craft_checks_from_steps(bare_hold.iter().map(|ps| &ps.step)),
            None,
            None,
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(err_big.starts_with(CRAFT_OUTPUT_TOO_LARGE_PREFIX), "{err_big}");
        assert!(err_big.contains("384.0 m3") && err_big.contains("349.8 m3"), "{err_big}");

        // Followed by install { from_module } -> allowed!
        let direct_hold = crate::parse_mission_str(
            r#"[
                {"do": "craft", "module": "Emergency Printer", "recipe_id": 233, "runs": 1},
                {"do": "install", "from_module": "Emergency Printer"}
            ]"#,
        )
        .unwrap();
        check_mission_craft_inputs(
            &mut oversized,
            &collect_craft_checks_from_steps(direct_hold.iter().map(|ps| &ps.step)),
            None,
            None,
        )
        .await
        .expect("craft followed by install from_module must be allowed even when > container capacity");

        // fit: true with a hull spot available (another spot beyond the fitted Cargo Hold) -> allowed!
        let fit_hold = crate::parse_mission_str(
            r#"[{"do": "craft", "module": "Emergency Printer", "recipe_id": 233, "runs": 1, "fit": true}]"#,
        )
        .unwrap();
        oversized.set_default(
            "list_modules",
            json!({"modules": [{
                "module_id": 42,
                "type_id": 99901,
                "type_name": "Cargo Hold",
                "side": "interior",
                "placement": {"section_id": 1, "level": 0, "x": 0, "y": 0, "rotation": 0}
            }]}),
        );
        oversized.set_default(
            "list_fit_spots",
            json!({"spots": [
                {"section_id": 1, "level": 0, "x": 0, "y": 0, "rotation": 0},
                {"section_id": 1, "level": 0, "x": 3, "y": 0, "rotation": 0}
            ]}),
        );
        check_mission_craft_inputs(
            &mut oversized,
            &collect_craft_checks_from_steps(fit_hold.iter().map(|ps| &ps.step)),
            None,
            None,
        )
        .await
        .expect("craft with fit: true and an open hull spot must be allowed even when > container capacity");

        // fit: true with NO hull spot (hull_limit / only own placement) AND > container capacity -> refused!
        oversized.set_default(
            "list_fit_spots",
            json!({"spots": [{"section_id": 1, "level": 0, "x": 0, "y": 0, "rotation": 0}], "why": "no_room"}),
        );
        let err_neither = check_mission_craft_inputs(
            &mut oversized,
            &collect_craft_checks_from_steps(fit_hold.iter().map(|ps| &ps.step)),
            None,
            None,
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(err_neither.starts_with(CRAFT_OUTPUT_TOO_LARGE_PREFIX), "{err_neither}");
        assert!(err_neither.contains("no interior fit spot"), "{err_neither}");

        // fit: true with NO hull spot BUT a large enough cargo container -> allowed (falls back to hold).
        oversized.set_default(
            "list_cargo",
            json!({
                "containers": [{"container_id": 1, "name": "Large Hold", "capacity": 500.0, "free": 450.0, "dedicated": false}],
                "items": [{"item_id": 1, "type_name": "Structural Plate", "quantity": 500.0, "volume": 50.0}]
            }),
        );
        check_mission_craft_inputs(
            &mut oversized,
            &collect_craft_checks_from_steps(fit_hold.iter().map(|ps| &ps.step)),
            None,
            None,
        )
        .await
        .expect("craft with fit: true, no hull spot, and enough cargo container capacity must be allowed");

        // collect_output hitting DestinationFull with required > largest container capacity gives clear error.
        let mut stuck_collect = MockClient::new();
        stuck_collect.push_error(
            "collect_output",
            gmind_client::GameError::new(
                -32000,
                "game_error",
                "DigitalChemistryJobError_DestinationFull: free 123.375, required 384",
            ),
        );
        stuck_collect.set_default(
            "list_cargo",
            json!({
                "containers": [{"container_id": 1, "name": "Cargo Hold", "capacity": 349.8, "free": 123.375, "dedicated": false}],
                "items": []
            }),
        );
        let err_col = collect_output(&mut stuck_collect, &json!(70), &RunOptions::default())
            .await
            .unwrap_err()
            .to_string();
        assert!(err_col.starts_with(CRAFT_OUTPUT_TOO_LARGE_PREFIX), "{err_col}");
        assert!(err_col.contains("jettison_uncollectable"), "{err_col}");
    }

    #[tokio::test]
    async fn check_mission_craft_inputs_respects_qualifying_stacks_when_cargo_has_non_qualifying_grade() {
        // Cargo holds 12,143 kg of a higher-density non-qualifying Pyroxene stack plus 650.6 kg of
        // qualifying Pyroxene stacks. list_recipes only lists the qualifying stacks in `stacks`.
        // Preflight must catch the shortage upfront and distinguish qualifying vs non-qualifying cargo.
        let mut client = MockClient::new();
        client.set_default(
            "list_industry",
            json!({"modules": [{"module_id": 50, "name": "Emergency Printer", "job": {"state": "idle"}}]}),
        );
        client.set_default(
            "list_cargo",
            json!({"items": [
                {"item_id": 1001, "type_name": "Pyroxene", "quantity": 12143.0, "volume": 3.5959},
                {"item_id": 1002, "type_name": "Pyroxene", "quantity": 214.0, "volume": 0.066875},
                {"item_id": 1003, "type_name": "Pyroxene", "quantity": 436.6, "volume": 0.1364375},
                {"item_id": 1004, "type_name": "Chromite-spinel", "quantity": 3922.2, "volume": 1.0},
            ]}),
        );
        client.set_default(
            "list_recipes",
            json!({"recipes": [{
                "recipe_id": 30,
                "name": "Fusion Head",
                "output_name": "Fusion Head",
                "output_qty": 1.0,
                "inputs_per_run": [{
                    "name": "Any item carrying: Melt Containment",
                    "per_run": 11480.0,
                    "qualifying_types": ["Chromite-spinel", "Olivine", "Pyroxene", "Silica"],
                    "stacks": [
                        {"item_id": 1002, "type_name": "Pyroxene", "quantity": 214.0},
                        {"item_id": 1003, "type_name": "Pyroxene", "quantity": 436.6},
                        {"item_id": 1004, "type_name": "Chromite-spinel", "quantity": 3922.2},
                    ]
                }]
            }]}),
        );
        let steps = crate::parse_mission_str(
            r#"[{"do": "craft", "module": "Emergency Printer", "recipe_id": 30, "runs": 1, "keep": ["Chromite-spinel", "Silica", "Olivine"]}]"#,
        )
        .unwrap();
        let err = check_mission_craft_inputs(
            &mut client,
            &collect_craft_checks_from_steps(steps.iter().map(|ps| &ps.step)),
            None,
            None,
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(err.starts_with(CRAFT_SHORTAGES_PREFIX), "{err}");
        assert!(err.contains("have 650.6 qualifying Pyroxene"), "{err}");
        assert!(err.contains("12143 in cargo does not qualify"), "{err}");
        assert!(err.contains("short 10829.4"), "{err}");
        assert!(err.contains("Chromite-spinel 3922.2 kept"), "{err}");
    }

    #[tokio::test]
    async fn check_mission_craft_inputs_lists_all_aboard_candidates_and_reasons_when_short() {
        let log_path = std::env::temp_dir().join(format!(
            "gmind-craft-shortages-cands-{}.ndjson",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&log_path);
        let sink = gmind_spec::telemetry::LogSink::spawn(&log_path, "test").unwrap();
        let opts = RunOptions {
            log: Some(sink.clone()),
            ..RunOptions::default()
        };

        let mut client = MockClient::new();
        client.set_default(
            "list_industry",
            json!({"modules": [{"module_id": 60, "name": "Printer", "job": {"state": "idle"}}]}),
        );
        client.set_default(
            "list_cargo",
            json!({"items": [
                {"item_id": 2001, "type_name": "Water", "quantity": 699.0, "volume": 0.7},
                {"item_id": 2002, "type_name": "Carbon Dioxide", "quantity": 386.7, "volume": 0.4},
                {"item_id": 2003, "type_name": "Magnetite", "quantity": 2000.0, "volume": 0.5},
                {"item_id": 2004, "type_name": "Salts", "quantity": 3048.0, "volume": 1.3},
            ]}),
        );
        client.set_default(
            "list_recipes",
            json!({"recipes": [{
                "recipe_id": 73,
                "name": "Oxidiser",
                "output_name": "Oxidiser",
                "output_qty": 100.0,
                "inputs_per_run": [{
                    "name": "Any item carrying: Electrolysis",
                    "per_run": 1125.0,
                    "qualifying_types": [
                        {"type_id": 96701, "type_name": "Carbon Dioxide"},
                        {"type_id": 96717, "type_name": "Water"},
                        {"type_id": 97997, "type_name": "Magnetite"},
                        {"type_id": 97999, "type_name": "Salts"},
                    ],
                    "stacks": [
                        {"item_id": 2001, "type_name": "Water", "quantity": 699.0},
                        {"item_id": 2002, "type_name": "Carbon Dioxide", "quantity": 386.7},
                        {"item_id": 2003, "type_name": "Magnetite", "quantity": 2000.0},
                    ]
                }]
            }]}),
        );
        let steps = crate::parse_mission_str(
            r#"[{"do": "craft", "module": "Printer", "recipe_id": 73, "runs": 1, "keep": ["Magnetite"]}]"#,
        )
        .unwrap();
        let err = check_mission_craft_inputs(
            &mut client,
            &collect_craft_checks_from_steps(steps.iter().map(|ps| &ps.step)),
            None,
            Some(&opts),
        )
        .await
        .unwrap_err()
        .to_string();
        sink.flush();

        assert!(err.contains("have 699 Water, short 426"), "{err}");
        assert!(err.contains("Carbon Dioxide 386.7 short"), "{err}");
        assert!(err.contains("Magnetite 2000 kept"), "{err}");
        assert!(err.contains("Salts 3048 does not qualify"), "{err}");

        let log_text = std::fs::read_to_string(&log_path).unwrap();
        let rec = log_text
            .lines()
            .filter_map(|l| serde_json::from_str::<Value>(l).ok())
            .find(|v| v["kind"] == "decision" && v["name"] == "craft_shortages")
            .expect("craft_shortages decision logged");
        let cands = rec["payload"]["shortages"][0]["candidates"]
            .as_array()
            .expect("candidates array");
        assert_eq!(cands.len(), 4, "{cands:?}");
        assert_eq!(
            cands.iter().map(|c| (c["material"].as_str().unwrap(), c["reason"].as_str().unwrap())).collect::<Vec<_>>(),
            vec![
                ("Water", "short"),
                ("Carbon Dioxide", "short"),
                ("Magnetite", "kept"),
                ("Salts", "non_qualifying"),
            ]
        );
        assert_eq!(cands[3]["qualifying"].as_f64(), Some(0.0));
        assert_eq!(cands[3]["non_qualifying"].as_f64(), Some(3048.0));
        assert_eq!(cands[2]["kept"].as_bool(), Some(true));
        let _ = std::fs::remove_file(&log_path);

        // When qualifying Salts stacks cover the run (even while Water is short), preflight passes.
        client.set_default(
            "list_recipes",
            json!({"recipes": [{
                "recipe_id": 73,
                "name": "Oxidiser",
                "output_name": "Oxidiser",
                "output_qty": 100.0,
                "inputs_per_run": [{
                    "name": "Any item carrying: Electrolysis",
                    "per_run": 1125.0,
                    "qualifying_types": [
                        {"type_id": 96701, "type_name": "Carbon Dioxide"},
                        {"type_id": 96717, "type_name": "Water"},
                        {"type_id": 97997, "type_name": "Magnetite"},
                        {"type_id": 97999, "type_name": "Salts"},
                    ],
                    "stacks": [
                        {"item_id": 2001, "type_name": "Water", "quantity": 699.0},
                        {"item_id": 2004, "type_name": "Salts", "quantity": 3048.0},
                    ]
                }]
            }]}),
        );
        check_mission_craft_inputs(
            &mut client,
            &collect_craft_checks_from_steps(steps.iter().map(|ps| &ps.step)),
            None,
            None,
        )
        .await
        .expect("qualifying Salts covering the run should pass preflight");
    }

    #[tokio::test]
    async fn start_job_retries_with_explicit_item_ids_when_auto_pick_chooses_short_material() {
        let opts = RunOptions::default();

        // 1. Auto-pick chooses short Chromite-spinel while qualifying Pyroxene covers the run ->
        //    start_job retries with explicit Pyroxene item_ids.
        let mut client = MockClient::new();
        client.push_error(
            "start_job",
            gmind_client::GameError::new(
                -32000,
                "game_error",
                "The stacks picked cover not even one run: Any item carrying: Melt Containment drew Chromite-spinel (3922.2 of 11480 kg a run: short). Name another material's stacks with item_ids",
            ),
        );
        client.set_default("start_job", json!({"started": true}));
        client.set_default(
            "list_recipes",
            json!({"recipes": [{
                "recipe_id": 30,
                "name": "Fusion Head",
                "inputs_per_run": [{
                    "name": "Any item carrying: Melt Containment",
                    "per_run": 11480.0,
                    "stacks": [
                        {"item_id": 2001, "type_name": "Chromite-spinel", "quantity": 3922.2},
                        {"item_id": 2002, "type_name": "Pyroxene", "quantity": 12000.0},
                    ]
                }]
            }]}),
        );
        client.set_default(
            "list_cargo",
            json!({"items": [
                {"item_id": 2001, "type_name": "Chromite-spinel", "quantity": 3922.2, "volume": 1.0},
                {"item_id": 2002, "type_name": "Pyroxene", "quantity": 12000.0, "volume": 3.75},
            ]}),
        );
        start_job(&mut client, &json!(7), 30, Some(1), &[], &opts)
            .await
            .unwrap();
        let starts: Vec<_> = client
            .history()
            .iter()
            .filter(|c| c.command == "start_job")
            .collect();
        assert_eq!(starts.len(), 2);
        assert!(starts[0].arguments.get("item_ids").is_none());
        assert_eq!(starts[1].arguments["item_ids"], json!([2002]));

        // 2. When no qualifying material covers a full run, do not retry and keep original error.
        let mut short = MockClient::new();
        short.push_error(
            "start_job",
            gmind_client::GameError::new(
                -32000,
                "game_error",
                "The stacks picked cover not even one run: Any item carrying: Melt Containment drew Chromite-spinel (3922.2 of 11480 kg a run: short)",
            ),
        );
        short.set_default(
            "list_recipes",
            json!({"recipes": [{
                "recipe_id": 30,
                "name": "Fusion Head",
                "inputs_per_run": [{
                    "name": "Any item carrying: Melt Containment",
                    "per_run": 11480.0,
                    "stacks": [
                        {"item_id": 2001, "type_name": "Chromite-spinel", "quantity": 3922.2},
                        {"item_id": 2002, "type_name": "Pyroxene", "quantity": 650.6},
                    ]
                }]
            }]}),
        );
        short.set_default("list_cargo", json!({"items": []}));
        let err = start_job(&mut short, &json!(7), 30, Some(1), &[], &opts)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("The stacks picked cover not even one run"), "{err}");
        assert_eq!(
            short.history().iter().filter(|c| c.command == "start_job").count(),
            1
        );
    }

    #[tokio::test]
    async fn start_job_excludes_refused_short_material_even_when_listed_mass_is_larger() {
        let opts = RunOptions::default();

        // 1. Single-slot recipe: Pyroxene has more listed mass than Olivine, so without
        //    excluding the refused material the retry would re-pick Pyroxene (3001).
        let mut single = MockClient::new();
        single.push_error(
            "start_job",
            gmind_client::GameError::new(
                -32000,
                "game_error",
                "The stacks picked cover not even one run: Any item carrying: Capacitor Dielectric drew Pyroxene (23789.5 of 27000 kg a run: short). Name another material's stacks with item_ids",
            ),
        );
        single.set_default("start_job", json!({"started": true}));
        single.set_default(
            "list_recipes",
            json!({"recipes": [{
                "recipe_id": 129,
                "name": "Capacitor",
                "inputs_per_run": [{
                    "name": "Any item carrying \u{b7} Capacitor Dielectric",
                    "per_run": 27000.0,
                    "stacks": [
                        {"item_id": 3001, "type_name": "Pyroxene", "quantity": 60000.0},
                        {"item_id": 3002, "type_name": "Olivine", "quantity": 52793.9},
                    ]
                }]
            }]}),
        );
        single.set_default(
            "list_cargo",
            json!({"items": [
                {"item_id": 3001, "type_name": "Pyroxene", "quantity": 60000.0, "volume": 18.75},
                {"item_id": 3002, "type_name": "Olivine", "quantity": 52793.9, "volume": 16.0},
            ]}),
        );
        start_job(&mut single, &json!(7), 129, Some(1), &[], &opts)
            .await
            .unwrap();
        let single_starts: Vec<_> = single
            .history()
            .iter()
            .filter(|c| c.command == "start_job")
            .collect();
        assert_eq!(single_starts.len(), 2);
        assert!(single_starts[0].arguments.get("item_ids").is_none());
        assert_eq!(single_starts[1].arguments["item_ids"], json!([3002]));

        // 2. Multi-slot recipe with middle-dot list_recipes names: stripping Pyroxene from
        //    Capacitor Dielectric leaves Pyroxene available for Melt Containment.
        let mut client = MockClient::new();
        client.push_error(
            "start_job",
            gmind_client::GameError::new(
                -32000,
                "game_error",
                "The stacks picked cover not even one run: Any item carrying: Capacitor Dielectric drew Pyroxene (23789.5 of 27000 kg a run: short). Name another material's stacks with item_ids",
            ),
        );
        client.set_default("start_job", json!({"started": true}));
        client.set_default(
            "list_recipes",
            json!({"recipes": [{
                "recipe_id": 129,
                "name": "Capacitor",
                "inputs_per_run": [
                    {
                        "name": "Any item carrying \u{b7} Capacitor Dielectric",
                        "per_run": 27000.0,
                        "stacks": [
                            {"item_id": 3001, "type_name": "Pyroxene", "quantity": 60000.0},
                            {"item_id": 3002, "type_name": "Olivine", "quantity": 52793.9},
                        ]
                    },
                    {
                        "name": "Any item carrying \u{b7} Melt Containment",
                        "per_run": 1000.0,
                        "stacks": [
                            {"item_id": 3001, "type_name": "Pyroxene", "quantity": 60000.0},
                        ]
                    }
                ]
            }]}),
        );
        client.set_default(
            "list_cargo",
            json!({"items": [
                {"item_id": 3001, "type_name": "Pyroxene", "quantity": 60000.0, "volume": 18.75},
                {"item_id": 3002, "type_name": "Olivine", "quantity": 52793.9, "volume": 16.0},
            ]}),
        );
        start_job(&mut client, &json!(7), 129, Some(1), &[], &opts)
            .await
            .unwrap();
        let starts: Vec<_> = client
            .history()
            .iter()
            .filter(|c| c.command == "start_job")
            .collect();
        assert_eq!(starts.len(), 2);
        assert!(starts[0].arguments.get("item_ids").is_none());
        assert_eq!(starts[1].arguments["item_ids"], json!([3002, 3001]));
    }

    #[tokio::test]
    async fn start_job_shares_abundant_material_and_continues_across_alternate_materials_before_clipping() {
        let opts = RunOptions::default();
        let keep = vec!["Tetrataenite".to_owned(), "Platinoids".to_owned()];

        let make_r69 = |ni_stacks: Value, sch_kg: f64, pyr_kg: f64, tetra_kg: f64, plat_kg: f64| {
            let mut input0 = ni_stacks.as_array().cloned().unwrap_or_default();
            if tetra_kg > 0.0 {
                input0.push(json!({"item_id": 9001, "type_name": "Tetrataenite", "quantity": tetra_kg}));
            }
            if plat_kg > 0.0 {
                input0.push(json!({"item_id": 9002, "type_name": "Platinoids", "quantity": plat_kg}));
            }
            let mut input1 = ni_stacks.as_array().cloned().unwrap_or_default();
            if sch_kg > 0.0 {
                input1.push(json!({"item_id": 5002, "type_name": "Schreibersite", "quantity": sch_kg}));
            }
            if pyr_kg > 0.0 {
                input1.push(json!({"item_id": 5003, "type_name": "Pyroxene", "quantity": pyr_kg}));
            }
            if tetra_kg > 0.0 {
                input1.push(json!({"item_id": 9001, "type_name": "Tetrataenite", "quantity": tetra_kg}));
            }
            if plat_kg > 0.0 {
                input1.push(json!({"item_id": 9002, "type_name": "Platinoids", "quantity": plat_kg}));
            }
            json!({"recipes": [{
                "recipe_id": 69,
                "name": "Structural Plate",
                "inputs_per_run": [
                    {"name": "Any item carrying: Structural", "per_run": 1353.36, "per_run_m3": 0.17047, "stacks": input0},
                    {"name": "Any item carrying: Reinforcement", "per_run": 205.3, "per_run_m3": 0.05682, "stacks": input1},
                ]
            }]})
        };
        let cargo_for = |ni_kg: f64, sch_kg: f64, pyr_kg: f64, tetra_kg: f64, plat_kg: f64| {
            let mut items = vec![
                json!({"item_id": 5001, "container_id": 1, "type_name": "Nickel-iron", "quantity": ni_kg, "volume": ni_kg / 7940.0}),
            ];
            if sch_kg > 0.0 {
                items.push(json!({"item_id": 5002, "container_id": 1, "type_name": "Schreibersite", "quantity": sch_kg, "volume": sch_kg / 7100.0}));
            }
            if pyr_kg > 0.0 {
                items.push(json!({"item_id": 5003, "container_id": 1, "type_name": "Pyroxene", "quantity": pyr_kg, "volume": pyr_kg / 3200.0}));
            }
            if tetra_kg > 0.0 {
                items.push(json!({"item_id": 9001, "container_id": 1, "type_name": "Tetrataenite", "quantity": tetra_kg, "volume": tetra_kg / 8290.0}));
            }
            if plat_kg > 0.0 {
                items.push(json!({"item_id": 9002, "container_id": 1, "type_name": "Platinoids", "quantity": plat_kg, "volume": plat_kg / 18640.0}));
            }
            json!({
                "containers": [{"container_id": 1, "free": 50.0, "dedicated": false}],
                "items": items,
            })
        };

        // 1. 60 runs requested with 417,580 kg Nickel-iron, 10,206 kg Schreibersite (25 runs),
        //    1,039 kg Pyroxene (5 runs), and kept Tetrataenite (274 kg < 1 run) + Platinoids (130 kg < 1 run):
        //    shares Nickel-iron (splitting ~82t off for input 0) so all 60 runs start in one job.
        let mut shared = MockClient::new();
        shared.set_default(
            "list_recipes",
            make_r69(
                json!([{"item_id": 5001, "type_name": "Nickel-iron", "quantity": 417580.0}]),
                10206.0,
                1039.0,
                274.0,
                130.0,
            ),
        );
        shared.set_default("list_cargo", cargo_for(417580.0, 10206.0, 1039.0, 274.0, 130.0));
        shared.set_default("split_stack", json!({"new_item_id": 5999}));
        shared.set_default("start_job", json!({"started": true, "runs": 60}));
        let res = start_job(&mut shared, &json!(7), 69, Some(60), &keep, &opts)
            .await
            .unwrap();
        assert_eq!(res["runs"], json!(60));
        assert!(res.get("clipped_to_stock").is_none());
        let split_call = shared.history().iter().find(|c| c.command == "split_stack").unwrap();
        let split_qty = split_call.arguments["quantity"].as_f64().unwrap();
        assert!(
            (81_000.0..=83_000.0).contains(&split_qty),
            "expected ~82t Nickel-iron split for 60 runs, got {split_qty}"
        );
        let start_call = shared.history().iter().rfind(|c| c.command == "start_job").unwrap();
        assert_eq!(start_call.arguments["runs"], json!(60));
        assert_eq!(start_call.arguments["item_ids"], json!([5999]));

        // 2. If server auto-pick on the deferred slot hits a short kept stack, start_job re-fetches
        //    recipes/cargo, falls back to explicit distinct stacks (Nickel-iron + Schreibersite),
        //    starts 25 runs, and leaves clipped_to_stock FALSE because Pyroxene (5 runs) remains.
        let mut fallback = MockClient::new();
        fallback.push_reply(
            "list_recipes",
            make_r69(
                json!([{"item_id": 5001, "type_name": "Nickel-iron", "quantity": 417580.0}]),
                10206.0,
                1039.0,
                274.0,
                130.0,
            ),
        );
        fallback.set_default(
            "list_recipes",
            make_r69(
                json!([
                    {"item_id": 5001, "type_name": "Nickel-iron", "quantity": 335580.0},
                    {"item_id": 5999, "type_name": "Nickel-iron", "quantity": 82000.0},
                ]),
                10206.0,
                1039.0,
                274.0,
                130.0,
            ),
        );
        fallback.set_default("list_cargo", cargo_for(417580.0, 10206.0, 1039.0, 274.0, 130.0));
        fallback.set_default("split_stack", json!({"new_item_id": 5999}));
        fallback.push_error(
            "start_job",
            gmind_client::GameError::new(
                -32000,
                "game_error",
                "The stacks picked cover not even one run: Any item carrying: Reinforcement drew Tetrataenite (274 of 471 kg a run: short)",
            ),
        );
        fallback.push_error(
            "start_job",
            gmind_client::GameError::new(
                -32000,
                "game_error",
                "60 runs is more than these stacks allow here: at most 25 (each input takes one material, drawn from every stack of it the job lists, and the facility caps the runs at 1000)",
            ),
        );
        fallback.set_default("start_job", json!({"started": true}));
        let res = start_job(&mut fallback, &json!(7), 69, Some(60), &keep, &opts)
            .await
            .unwrap();
        assert_eq!(res["runs"], json!(25));
        assert!(
            res.get("clipped_to_stock").is_none(),
            "Pyroxene still covers 5 more runs, so batch 1 must not clip: {res}"
        );
        let start_calls: Vec<_> = fallback
            .history()
            .iter()
            .filter(|c| c.command == "start_job")
            .collect();
        assert_eq!(start_calls.len(), 3);
        assert_eq!(start_calls[2].arguments["runs"], json!(25));
        assert_eq!(start_calls[2].arguments["item_ids"], json!([5001, 5999, 5002]));

        // 3. When kept Tetrataenite covers >= 1 run (1,000 kg), never defer input 1 (protects keep).
        //    Batch 1 runs 25 on Schreibersite with clipped_to_stock=false (Pyroxene remains);
        //    Batch 2 runs 5 on Pyroxene with clipped_to_stock=true (no allowed material remains).
        let mut usable_kept = MockClient::new();
        usable_kept.set_default(
            "list_recipes",
            make_r69(
                json!([{"item_id": 5001, "type_name": "Nickel-iron", "quantity": 417580.0}]),
                10206.0,
                1039.0,
                1000.0,
                130.0,
            ),
        );
        usable_kept.set_default("list_cargo", cargo_for(417580.0, 10206.0, 1039.0, 1000.0, 130.0));
        usable_kept.push_error(
            "start_job",
            gmind_client::GameError::new(
                -32000,
                "game_error",
                "60 runs is more than these stacks allow here: at most 25 (each input takes one material, drawn from every stack of it the job lists, and the facility caps the runs at 1000)",
            ),
        );
        usable_kept.set_default("start_job", json!({"started": true}));
        let batch1 = start_job(&mut usable_kept, &json!(7), 69, Some(60), &keep, &opts)
            .await
            .unwrap();
        assert!(
            usable_kept.history().iter().all(|c| c.command != "split_stack"),
            "must never defer/split when kept Tetrataenite covers >= 1 run"
        );
        assert_eq!(batch1["runs"], json!(25));
        assert!(
            batch1.get("clipped_to_stock").is_none(),
            "Pyroxene remains, so batch 1 must continue: {batch1}"
        );

        let mut last_batch = MockClient::new();
        last_batch.set_default(
            "list_recipes",
            make_r69(
                json!([{"item_id": 5001, "type_name": "Nickel-iron", "quantity": 383746.0}]),
                120.0,
                1039.0,
                1000.0,
                130.0,
            ),
        );
        last_batch.set_default("list_cargo", cargo_for(383746.0, 120.0, 1039.0, 1000.0, 130.0));
        last_batch.push_error(
            "start_job",
            gmind_client::GameError::new(
                -32000,
                "game_error",
                "35 runs is more than these stacks allow here: at most 5 (each input takes one material, drawn from every stack of it the job lists, and the facility caps the runs at 1000)",
            ),
        );
        last_batch.set_default("start_job", json!({"started": true}));
        let batch2 = start_job(&mut last_batch, &json!(7), 69, Some(35), &keep, &opts)
            .await
            .unwrap();
        assert_eq!(batch2["runs"], json!(5));
        assert_eq!(
            batch2["clipped_to_stock"],
            json!(true),
            "only when all allowed materials are exhausted should batch clip: {batch2}"
        );

        // 4. Input swap: Input 0 has Nickel-iron (100 runs) + Copper (60 runs), Input 1 has
        //    Nickel-iron (100 runs) + Schreibersite (25 runs) -> swaps Input 0 to Copper and
        //    Input 1 to Nickel-iron so all 60 runs run in one job without splitting.
        let mut swap_client = MockClient::new();
        swap_client.set_default(
            "list_recipes",
            json!({"recipes": [{
                "recipe_id": 69,
                "name": "Structural Plate",
                "inputs_per_run": [
                    {
                        "name": "Structural",
                        "per_run": 1000.0,
                        "stacks": [
                            {"item_id": 101, "type_name": "Nickel-iron", "quantity": 100_000.0},
                            {"item_id": 102, "type_name": "Copper", "quantity": 60_000.0},
                        ]
                    },
                    {
                        "name": "Reinforcement",
                        "per_run": 500.0,
                        "stacks": [
                            {"item_id": 101, "type_name": "Nickel-iron", "quantity": 100_000.0},
                            {"item_id": 103, "type_name": "Schreibersite", "quantity": 12_500.0},
                        ]
                    }
                ]
            }]}),
        );
        swap_client.set_default("list_cargo", json!({"items": []}));
        swap_client.set_default("start_job", json!({"started": true, "runs": 60}));
        start_job(&mut swap_client, &json!(7), 69, Some(60), &keep, &opts)
            .await
            .unwrap();
        let swap_call = swap_client.history().iter().rfind(|c| c.command == "start_job").unwrap();
        assert_eq!(swap_call.arguments["item_ids"], json!([102, 101]));
        assert!(swap_client.history().iter().all(|c| c.command != "split_stack"));

        // 5. Shared adjusted_runs below initial_want:
        //    (a) 50 shared runs of Nickel-iron + 25 runs of Schreibersite with 80 requested and no
        //        other Structural material left after Nickel-iron is exhausted -> starts 50 and
        //        sets clipped_to_stock=true so arbiter finishes cleanly instead of failing batch 2.
        let mut adj_exhausted = MockClient::new();
        let ni_50 = 50.0 * (0.17047 + 0.05682) * 7940.0 + 10.0;
        adj_exhausted.set_default(
            "list_recipes",
            make_r69(
                json!([{"item_id": 5001, "type_name": "Nickel-iron", "quantity": ni_50}]),
                10206.0,
                0.0,
                274.0,
                130.0,
            ),
        );
        adj_exhausted.set_default("list_cargo", cargo_for(ni_50, 10206.0, 0.0, 274.0, 130.0));
        adj_exhausted.set_default("split_stack", json!({"new_item_id": 5999}));
        adj_exhausted.set_default("start_job", json!({"started": true}));
        let res_exhausted = start_job(&mut adj_exhausted, &json!(7), 69, Some(80), &keep, &opts)
            .await
            .unwrap();
        assert_eq!(res_exhausted["runs"], json!(50));
        assert_eq!(
            res_exhausted["clipped_to_stock"],
            json!(true),
            "exhausted adjusted_runs batch must clip to stock: {res_exhausted}"
        );

        //    (b) Same 50 shared runs of Nickel-iron, but Copper (30 runs) + Schreibersite (25 runs)
        //        remain for a follow-up batch -> starts 50 and leaves clipped_to_stock unset.
        let mut adj_more = MockClient::new();
        let mut r69_with_copper = make_r69(
            json!([{"item_id": 5001, "type_name": "Nickel-iron", "quantity": ni_50}]),
            10206.0,
            0.0,
            274.0,
            130.0,
        );
        r69_with_copper["recipes"][0]["inputs_per_run"][0]["stacks"]
            .as_array_mut()
            .unwrap()
            .push(json!({"item_id": 5004, "type_name": "Copper", "quantity": 45_000.0}));
        let mut cargo_with_copper = cargo_for(ni_50, 10206.0, 0.0, 274.0, 130.0);
        cargo_with_copper["items"].as_array_mut().unwrap().push(json!({
            "item_id": 5004,
            "container_id": 1,
            "type_name": "Copper",
            "quantity": 45_000.0,
            "volume": 45_000.0 / 8960.0,
        }));
        adj_more.set_default("list_recipes", r69_with_copper);
        adj_more.set_default("list_cargo", cargo_with_copper);
        adj_more.set_default("split_stack", json!({"new_item_id": 5999}));
        adj_more.set_default("start_job", json!({"started": true}));
        let res_more = start_job(&mut adj_more, &json!(7), 69, Some(80), &keep, &opts)
            .await
            .unwrap();
        assert_eq!(res_more["runs"], json!(50));
        assert!(
            res_more.get("clipped_to_stock").is_none(),
            "Copper + Schreibersite remain for batch 2, so batch 1 must continue: {res_more}"
        );

        // 6. Unknown density for a kept material on a per_run_m3 input conservatively refuses to
        //    defer/share input 1 so kept stacks cannot be misclassified as < 1 run.
        let mut unknown_dens = MockClient::new();
        unknown_dens.set_default(
            "list_recipes",
            make_r69(
                json!([{"item_id": 5001, "type_name": "Nickel-iron", "quantity": 417580.0}]),
                10206.0,
                0.0,
                150.0,
                0.0,
            ),
        );
        // Cargo omits Tetrataenite volume so density("Tetrataenite") is None.
        unknown_dens.set_default("list_cargo", cargo_for(417580.0, 10206.0, 0.0, 0.0, 0.0));
        unknown_dens.set_default("start_job", json!({"started": true}));
        start_job(&mut unknown_dens, &json!(7), 69, Some(60), &keep, &opts)
            .await
            .unwrap();
        assert!(
            unknown_dens.history().iter().all(|c| c.command != "split_stack"),
            "unknown kept-material density must never defer/split input 1"
        );
        let call = unknown_dens.history().iter().rfind(|c| c.command == "start_job").unwrap();
        assert_eq!(call.arguments["item_ids"], json!([5001, 5002]));
    }


    #[tokio::test]
    async fn start_job_with_exact_refuses_short_batches_without_starting_partial_job() {
        let opts = RunOptions::default();

        // 1. Facility cap refusal (30 requested, facility caps at 1) must fail cleanly without
        //    retrying start_job with runs=1.
        let mut cap_mock = MockClient::new();
        cap_mock.set_holds_lease(true);
        cap_mock.push_error(
            "start_job",
            gmind_client::GameError::new(
                -32000,
                "invalid_input",
                "30 runs is more than these stacks allow here: at most 1 (each input takes one material, drawn from every stack of it the job lists, and the facility caps the runs at 1)",
            ),
        );
        let err = start_job_with_exact(&mut cap_mock, &json!(7), 97, Some(30), &[], true, &opts)
            .await
            .expect_err("exact_runs must fail on facility cap");
        let msg = format!("{err:#}");
        assert!(msg.contains(CRAFT_LEAVE_SHORT_PREFIX), "{msg}");
        assert!(msg.contains("facility caps recipe 97 at 1"), "{msg}");
        assert_eq!(
            cap_mock.history().iter().filter(|c| c.command == "start_job").count(),
            1,
            "must not start a reduced 1-run job when exact_runs is true"
        );

        // 2. Stock shortage refusal (30 requested, only 12 in stock, facility cap 200) must also
        //    fail cleanly without starting a 12-run job.
        let mut short_mock = MockClient::new();
        short_mock.set_holds_lease(true);
        short_mock.push_error(
            "start_job",
            gmind_client::GameError::new(
                -32000,
                "invalid_input",
                "30 runs is more than these stacks allow here: at most 12 (each input takes one material, drawn from every stack of it the job lists, and the facility caps the runs at 200)",
            ),
        );
        short_mock.set_default("list_recipes", json!({"recipes": []}));
        short_mock.set_default("list_cargo", json!({"containers": []}));
        let err2 = start_job_with_exact(&mut short_mock, &json!(7), 37, Some(30), &[], true, &opts)
            .await
            .expect_err("exact_runs must fail on stock shortage");
        let msg2 = format!("{err2:#}");
        assert!(msg2.contains(CRAFT_LEAVE_SHORT_PREFIX), "{msg2}");
        assert!(msg2.contains("only allows 12"), "{msg2}");
        assert_eq!(
            short_mock.history().iter().filter(|c| c.command == "start_job").count(),
            1
        );
    }

    #[tokio::test]
    async fn check_mission_craft_inputs_handles_leave_oversized_uncollected_and_partial_stock() {
        let industry = json!({"modules": [
            {"module_id": 10, "name": "Small Assembler", "state": "idle"},
            {"module_id": 11, "name": "Emergency Printer", "state": "idle"},
        ]});

        // 1. Oversized output (384 m3 Cargo Hold on 349.8 m3 container) is rejected when leave: false
        //    but allowed when leave: true because the finished product stays in the machine.
        let mut oversized = MockClient::new();
        oversized.set_default("list_industry", industry.clone());
        oversized.set_default(
            "list_cargo",
            json!({
                "items": [{"item_id": 101, "type_name": "Plate", "quantity": 100.0}],
                "containers": [{
                    "container_id": 1,
                    "dedicated": false,
                    "capacity": 349.8
                }]
            }),
        );
        oversized.set_default(
            "list_recipes",
            json!({"recipes": [{
                "recipe_id": 200,
                "name": "Cargo Hold",
                "inputs_per_run": [{"type_name": "Plate", "per_run": 10.0}],
                "outputs_per_run": [{"type_name": "Cargo Hold", "quantity": 1.0, "volume": 384.0}]
            }]}),
        );
        let collect_steps = crate::step::parse_mission_str(
            r#"[{"do": "craft", "module": "Small Assembler", "recipe_id": 200, "runs": 1}]"#,
        )
        .unwrap();
        let collect_entries = collect_craft_checks_from_steps(collect_steps.iter().map(|s| &s.step));
        let oversized_err = check_mission_craft_inputs(&mut oversized, &collect_entries, None, None)
            .await
            .expect_err("leave: false must reject oversized output");
        assert!(format!("{oversized_err:#}").contains(CRAFT_OUTPUT_TOO_LARGE_PREFIX), "{oversized_err:#}");

        let leave_steps = crate::step::parse_mission_str(
            r#"[{"do": "craft", "module": "Small Assembler", "recipe_id": 200, "runs": 1, "leave": true}]"#,
        )
        .unwrap();
        let entries = collect_craft_checks_from_steps(leave_steps.iter().map(|s| &s.step));
        assert!(entries[0].leave && entries[0].leaves_in_machine);
        check_mission_craft_inputs(&mut oversized, &entries, None, None)
            .await
            .expect("leave: true must allow oversized output that stays in machine");

        // 2. Uncollected output from a leave: true step must NOT be credited to a later step that
        //    consumes that output (whereas leave: false credits it).
        let mut chain_mock = MockClient::new();
        chain_mock.set_default("list_industry", industry.clone());
        chain_mock.set_default(
            "list_cargo",
            json!({
                "items": [{"item_id": 101, "type_name": "Copper", "quantity": 100.0}],
                "containers": [{
                    "container_id": 1,
                    "dedicated": false,
                    "capacity": 500.0
                }]
            }),
        );
        chain_mock.set_default(
            "list_recipes",
            json!({"recipes": [
                {
                    "recipe_id": 301,
                    "name": "Wire",
                    "inputs_per_run": [{"type_name": "Copper", "per_run": 10.0}],
                    "outputs_per_run": [{"type_name": "Wire", "quantity": 10.0}]
                },
                {
                    "recipe_id": 302,
                    "name": "Coil",
                    "inputs_per_run": [{"type_name": "Wire", "per_run": 5.0}],
                    "outputs_per_run": [{"type_name": "Coil", "quantity": 1.0}]
                }
            ]}),
        );
        let collected_chain = crate::step::parse_mission_str(
            r#"[
                {"do": "craft", "module": "Small Assembler", "recipe_id": 301, "runs": 1},
                {"do": "craft", "module": "Emergency Printer", "recipe_id": 302, "runs": 1}
            ]"#,
        )
        .unwrap();
        let collected_entries = collect_craft_checks_from_steps(collected_chain.iter().map(|s| &s.step));
        check_mission_craft_inputs(&mut chain_mock, &collected_entries, None, None)
            .await
            .expect("leave: false must credit collected Wire to step 2");

        let dep_steps = crate::step::parse_mission_str(
            r#"[
                {"do": "craft", "module": "Small Assembler", "recipe_id": 301, "runs": 1, "leave": true},
                {"do": "craft", "module": "Emergency Printer", "recipe_id": 302, "runs": 1}
            ]"#,
        )
        .unwrap();
        let dep_entries = collect_craft_checks_from_steps(dep_steps.iter().map(|s| &s.step));
        let dep_err = check_mission_craft_inputs(&mut chain_mock, &dep_entries, None, None)
            .await
            .expect_err("leave: true output must not be credited to dependent step");
        assert!(format!("{dep_err:#}").contains("Wire"), "{dep_err:#}");

        // 3. Partial stock (12 of 30 runs) passes preflight when leave: false (clipped to stock),
        //    but fails preflight as a hard shortage when leave: true.
        let mut partial_mock = MockClient::new();
        partial_mock.set_default("list_industry", industry);
        partial_mock.set_default(
            "list_cargo",
            json!({
                "items": [{"item_id": 101, "type_name": "Copper", "quantity": 120.0}],
                "containers": [{
                    "container_id": 1,
                    "dedicated": false,
                    "capacity": 500.0
                }]
            }),
        );
        partial_mock.set_default(
            "list_recipes",
            json!({"recipes": [{
                "recipe_id": 37,
                "name": "Ion Detector (Tube)",
                "inputs_per_run": [{"type_name": "Copper", "per_run": 10.0}],
                "outputs_per_run": [{"name": "Ion Detector Tube", "quantity": 1.0}]
            }]}),
        );
        let clip_ok_steps = crate::step::parse_mission_str(
            r#"[{"do": "craft", "module": "Small Assembler", "recipe_id": 37, "runs": 30}]"#,
        )
        .unwrap();
        let clip_ok_entries = collect_craft_checks_from_steps(clip_ok_steps.iter().map(|s| &s.step));
        check_mission_craft_inputs(&mut partial_mock, &clip_ok_entries, None, None)
            .await
            .expect("leave: false with 12/30 stock is allowed as clipped_to_stock");

        let partial_steps = crate::step::parse_mission_str(
            r#"[{"do": "craft", "module": "Small Assembler", "recipe_id": 37, "runs": 30, "leave": true}]"#,
        )
        .unwrap();
        let partial_entries = collect_craft_checks_from_steps(partial_steps.iter().map(|s| &s.step));
        let partial_err = check_mission_craft_inputs(&mut partial_mock, &partial_entries, None, None)
            .await
            .expect_err("leave: true with partial stock (12/30) must fail preflight");
        assert!(format!("{partial_err:#}").contains(CRAFT_SHORTAGES_PREFIX), "{partial_err:#}");
    }

    #[tokio::test]
    async fn start_job_reports_facility_cap_when_capped_by_printer() {
        let mut client = MockClient::new();
        client.push_error(
            "start_job",
            gmind_client::GameError::new(
                -32000,
                "invalid_runs",
                "requested 60 runs, more than these stacks allow here: at most 25 (facility caps the runs at 25)",
            ),
        );
        client.push_reply("start_job", json!({"started": true, "runs": 25}));

        let out = start_job(&mut client, &json!(71), 12, Some(60), &[], &RunOptions::default())
            .await
            .unwrap();
        assert_eq!(out["runs"], json!(25));
        assert_eq!(out["facility_cap"], json!(25));
        assert!(out.get("clipped_to_stock").is_none());
    }

    #[tokio::test]
    async fn badly_split_cargo_and_merge_before_craft_only_trigger_on_fragmented_holds() {
        // 1. Small hold (50 duplicate stacks) stays below the 100-stack threshold.
        let small = json!({
            "items": (0..50).map(|i| json!({"item_id": i, "container_id": 1, "type_name": "Silicate"})).collect::<Vec<_>>()
        });
        assert_eq!(badly_split_cargo(&small), None);

        // 2. 100 stacks of 80 distinct types (only 20 split) stays below the 40-split threshold.
        let diverse = json!({
            "items": (0..100).map(|i| json!({"item_id": i, "container_id": 1, "type_name": format!("Item{}", i % 80)})).collect::<Vec<_>>()
        });
        assert_eq!(badly_split_cargo(&diverse), None);

        // 3. 120 stacks across 2 containers of 10 types each -> 100 mergeable duplicates -> triggers.
        let split_cargo = json!({
            "items": (0..120).map(|i| json!({
                "item_id": i,
                "container_id": if i < 60 { 1 } else { 2 },
                "type_name": format!("Ore{}", i % 10),
            })).collect::<Vec<_>>()
        });
        assert_eq!(badly_split_cargo(&split_cargo), Some((120, 100)));

        // Without wait_for_settle (keep empty): calls stack_all once and does not poll list_cargo.
        let mut fast_client = MockClient::new();
        fast_client.set_default("stack_all", json!({"ok": true}));
        let res = merge_split_hold_before_craft(&mut fast_client, &split_cargo, false, &RunOptions::default()).await;
        assert_eq!(res, Some((120, 100)));
        assert_eq!(fast_client.history().iter().filter(|c| c.command == "stack_all").count(), 1);
        assert_eq!(fast_client.history().iter().filter(|c| c.command == "list_cargo").count(), 0);

        // With wait_for_settle (keep non-empty): polls list_cargo until stack count stabilizes.
        let mut settle_client = MockClient::new();
        settle_client.set_default("stack_all", json!({"ok": true}));
        settle_client.push_reply(
            "list_cargo",
            json!({"items": (0..40).map(|i| json!({"item_id": i})).collect::<Vec<_>>()}),
        );
        settle_client.set_default(
            "list_cargo",
            json!({"items": (0..20).map(|i| json!({"item_id": i})).collect::<Vec<_>>()}),
        );
        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let res2 = merge_split_hold_before_craft(&mut settle_client, &split_cargo, true, &opts).await;
        assert_eq!(res2, Some((120, 100)));
        assert_eq!(settle_client.history().iter().filter(|c| c.command == "stack_all").count(), 1);
        assert_eq!(settle_client.history().iter().filter(|c| c.command == "list_cargo").count(), 3);
    }
}

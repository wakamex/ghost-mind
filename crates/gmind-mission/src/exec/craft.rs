//! Jobs in printers and other facilities.

use crate::exec::dock::{is_full_hold_error, room_needed_m3};
use crate::runner::RunOptions;
use anyhow::{Result, bail, ensure};
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::collections::BTreeMap;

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
pub(crate) async fn collect_output(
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

/// Starts a job, which takes nothing of the materials that `keep` names. When an input fits nothing else aboard, no
/// job starts. Of more runs than the game takes in one job it starts as many as that, which the answer tells.
pub(crate) async fn start_job(
    client: &mut impl GhostClient,
    module_id: &Value,
    recipe_id: u64,
    runs: Option<u64>,
    keep: &[String],
) -> Result<Value> {
    let mut job = json!({"module_id": module_id, "recipe_id": recipe_id});
    if !keep.is_empty() {
        let listed = client.call("list_recipes", job.clone()).await?;
        let cargo = client.call("list_cargo", json!({})).await?;
        let mut recipes = listed["recipes"].as_array().into_iter().flatten();
        let recipe = recipes.find(|recipe| recipe["recipe_id"] == recipe_id);
        let stacks = stacks_beside(recipe.unwrap_or(&Value::Null), &cargo, keep)?;
        // (for an empty list the game would pick freely)
        ensure!(!stacks.is_empty(), "the game names no inputs of recipe {recipe_id}");
        job["item_ids"] = json!(stacks);
    }
    if let Some(runs) = runs {
        job["runs"] = json!(runs);
    }
    let started = client.call("start_job", job.clone()).await;
    let Some((most, facility_cap)) = started.as_ref().err().and_then(most_runs_limit) else {
        return started;
    };
    job["runs"] = json!(most);
    let mut retried = client.call("start_job", job).await?;
    let clipped_to_stock = facility_cap.is_none_or(|cap| most < cap);
    if let Some(obj) = retried.as_object_mut() {
        obj.entry("runs").or_insert_with(|| json!(most));
        if clipped_to_stock {
            obj.insert("clipped_to_stock".into(), json!(true));
        }
    }
    Ok(retried)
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

/// The stacks for a job of `recipe`, as listed for the facility, without the materials that `keep` names.
///
/// The game gives an input the material of the first stack named that fits it, and an input that none of them fits
/// whatever is aboard. So these are stacks for every input: all of the material that is enough for the most runs, and
/// that no input before it takes.
fn stacks_beside(recipe: &Value, cargo: &Value, keep: &[String]) -> Result<Vec<Value>> {
    let (mut taken, mut stacks) = (Vec::new(), Vec::new());
    for input in recipe["inputs_per_run"].as_array().into_iter().flatten() {
        let mut aboard: BTreeMap<&str, Vec<&Value>> = BTreeMap::new();
        for stack in input["stacks"].as_array().into_iter().flatten() {
            if let Some(material) = stack["type_name"].as_str() {
                aboard.entry(material).or_default().push(stack);
            }
        }
        let is_kept = |material: &str| keep.iter().any(|name| name.trim().eq_ignore_ascii_case(material));
        // An input that asks for a volume weighs what the game itself would take for it.
        let volume_m3 = input["per_run_m3"].as_f64();
        let usual = volume_m3.and_then(|m3| Some(input["per_run"].as_f64()? / m3));
        let runs = |material: &str, stacks: &[&Value]| {
            let amount: f64 = stacks.iter().filter_map(|stack| stack["quantity"].as_f64()).sum();
            amount / usual.map_or(1.0, |usual| density(cargo, material).unwrap_or(usual))
        };
        let free = aboard.iter().filter(|(material, _)| !is_kept(material) && !taken.contains(*material));
        let Some((material, best)) = free.max_by(|a, b| runs(a.0, a.1).total_cmp(&runs(b.0, b.1))) else {
            let left_out = aboard.keys().map(|material| match is_kept(material) {
                true => format!("{material} is to be kept"),
                false => format!("{material} goes into another input"),
            });
            let why = if aboard.is_empty() { "no stack fits it".into() } else { left_out.collect::<Vec<_>>().join(", ") };
            bail!("nothing aboard is left for the input {} of {}: {why}", input["name"], recipe["name"]);
        };
        taken.push(*material);
        stacks.extend(best.iter().map(|stack| stack["item_id"].clone()));
    }
    Ok(stacks)
}

/// What a cubic metre of a material aboard weighs (kg).
fn density(cargo: &Value, material: &str) -> Option<f64> {
    let stacks = cargo["items"].as_array()?.iter().filter(|stack| stack["type_name"] == material);
    let (kg, m3) = stacks.fold((0.0, 0.0), |(kg, m3), stack| {
        (kg + stack["quantity"].as_f64().unwrap_or(0.0), m3 + stack["volume"].as_f64().unwrap_or(0.0))
    });
    (kg > 0.0 && m3 > 0.0).then(|| kg / m3)
}

pub(crate) fn is_no_active_job_error(reason: &str) -> bool {
    let low = reason.to_ascii_lowercase();
    low.contains("facility has no job") || low.contains("start_job first")
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use gmind_client::MockClient;

    /// A printer that makes recipe `recipe_id` from a volume of metal and some filler, with stacks aboard, and the
    /// stacks of a job without Platinoids.
    pub(crate) fn stock_up(client: &mut MockClient, recipe_id: u64) -> Value {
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
        start_job(client, &json!(7), 69, Some(2), &keep).await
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
            let done = start_job(&mut client, &json!(7), 18, Some(req), &[]).await;
            let sent: Vec<_> = client.history().iter().map(|call| call.arguments["runs"].as_u64().unwrap()).collect();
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
}

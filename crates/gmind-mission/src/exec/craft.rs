//! Jobs in printers and other facilities: starting one, and taking out what it has made.

use crate::exec::fit::fit_collected;
use crate::exec::pace::Patience;
use crate::resolve::{ResolvedModule, resolve_module};
use crate::runner::RunOptions;
use crate::safety::{SafetyVerdict, evaluate_inflight, read_safety_snapshot};
use crate::step::ModuleTarget;
use anyhow::{Result, bail, ensure};
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::time::Duration;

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
    let Some(most) = started.as_ref().err().and_then(most_runs) else { return started };
    job["runs"] = json!(most);
    client.call("start_job", job).await
}

/// How many runs the game takes in the job that it has refused for asking for more. The machine limits that, and so do
/// the inputs aboard.
fn most_runs(refused: &anyhow::Error) -> Option<u64> {
    let text = refused.to_string();
    let (_, most) = text.split_once("than these stacks allow here: at most ")?;
    most.split(|c: char| !c.is_ascii_digit()).next()?.parse().ok()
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

#[allow(clippy::too_many_arguments)]
pub(crate) async fn execute_craft(
    client: &mut impl GhostClient,
    module: Option<&ModuleTarget>,
    module_id: Option<u64>,
    recipe_id: u64,
    runs: Option<u64>,
    keep: &[String],
    fit: bool,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<Value> {
    let mtarget = match (module, module_id) {
        (Some(m), _) => m.clone(),
        (None, Some(id)) => ModuleTarget::ById(id),
        (None, None) => bail!("craft requires module or module_id"),
    };
    let snap = read_safety_snapshot(client, &options.limits).await?;
    if let Some((dist_m, why)) = crate::safety::craft_player_hold(&snap, false, &[]) {
        bail!(
            "craft held: {why} ({:.1} km away)",
            dist_m / 1000.0
        );
    }
    let resolved = resolve_module(client, &mtarget).await?;

    // A facility takes one job at a time, so what it has made or is still making comes out first.
    if let Ok(ind) = client.call("list_industry", json!({})).await {
        match module_job_state(&ind, &resolved.module_id).as_deref() {
            Some("ready") => {
                client.call("collect_output", json!({"module_id": resolved.module_id})).await?;
            }
            Some("running") => {
                collect_when_done(client, &resolved, baseline_hull_damage, options).await?;
            }
            _ => {}
        }
    }

    start_job(client, &resolved.module_id, recipe_id, Some(runs.unwrap_or(1)), keep).await?;
    let Some(collected) = collect_when_done(client, &resolved, baseline_hull_damage, options).await? else {
        return Ok(json!({
            "module": resolved.type_name,
            "recipe_id": recipe_id,
            "state": "idle",
        }));
    };
    if fit {
        fit_collected(client, &collected).await;
    }
    Ok(json!({
        "module": resolved.type_name,
        "recipe_id": recipe_id,
        "collected": collected,
    }))
}

/// Waits for the job that a facility runs, and collects it. `None` when the facility turns out to have none.
///
/// Monitors safety meanwhile, wakes at once on `industry_job_ready`, and otherwise looks again within 30 s.
async fn collect_when_done(
    client: &mut impl GhostClient,
    facility: &ResolvedModule,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<Option<Value>> {
    let industry_poll = options.poll_interval.min(Duration::from_secs(30));
    let mut patience = Patience::new(options.max_flight_polls, industry_poll);
    while patience.wait(client, &["industry_job_ready"], industry_poll).await {
        let snap = read_safety_snapshot(client, &options.limits).await?;
        if let SafetyVerdict::Refuse(reasons) =
            evaluate_inflight(&snap, baseline_hull_damage, &options.limits)
        {
            bail!("craft aborted while waiting on job for safety: {}", reasons.join("; "));
        }
        let ind = client.call("list_industry", json!({})).await?;
        match module_job_state(&ind, &facility.module_id).as_deref() {
            Some("ready") | Some("complete") | Some("done") => {
                return match client.call("collect_output", json!({"module_id": facility.module_id})).await {
                    Ok(v) => Ok(Some(v)),
                    Err(err) if is_no_active_job_error(&err.to_string()) => {
                        Ok(Some(json!({"skipped": true, "reason": err.to_string()})))
                    }
                    Err(err) => Err(err),
                };
            }
            Some("idle") | None => return Ok(None),
            _ => {}
        }
    }
    bail!("craft job on {} did not finish before timeout", facility.type_name)
}

pub(crate) fn is_no_active_job_error(reason: &str) -> bool {
    let low = reason.to_ascii_lowercase();
    low.contains("facility has no job") || low.contains("start_job first")
}

pub(crate) fn module_job_state(industry: &Value, module_id: &Value) -> Option<String> {
    industry["modules"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|m| m.get("module_id") == Some(module_id))
        .and_then(|m| m["job"]["state"].as_str())
        .map(str::to_owned)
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
        let too_many = "25 runs is more than these stacks allow here: at most 16 (each input takes one material, drawn \
                        from every stack of it the job lists, and the facility caps the runs at 25)";
        for (refusal, runs) in [(too_many, vec![25, 16]), ("The printer is busy: at most 1 job", vec![25])] {
            let mut client = MockClient::new();
            client.set_default("start_job", json!({"started": true}));
            client.push_error("start_job", gmind_client::GameError::new(-32000, "game_error", refusal));
            let done = start_job(&mut client, &json!(7), 18, Some(25), &[]).await;
            let sent: Vec<_> = client.history().iter().map(|call| call.arguments["runs"].as_u64().unwrap()).collect();
            assert_eq!((sent, done.is_ok()), (runs.clone(), runs.len() > 1), "{refusal}");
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
}

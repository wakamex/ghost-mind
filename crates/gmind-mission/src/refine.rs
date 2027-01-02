//! What becomes of the Debris that a ship loots. Ten pieces make a tonne of metal and more, so a ship whose mission
//! throws goods out of a full hold refines them first.
//!
//! The game answers other orders late while one goes to a processor. So these go out while the ship only waits: while a
//! cast takes it along, while it recharges, and at rest. During a step [`MachineWork`](crate::machines::MachineWork)
//! gives them, and the daemon's loop between two steps.

use crate::arbiter::{
    ActiveGoal, ArbiterState, CommandProposal, GoalKind, IndustryJobState, IndustrySlot, ShipCommand,
};
use crate::machines::LOOK_AGAIN;
use serde_json::Value;
use std::collections::HashMap;
use std::ops::RangeInclusive;
use std::time::Duration;

/// The goal id of these orders, which are the daemon's own.
pub(crate) const REFINING: &str = "P1:refine";
/// How long the next one waits when the game has refused one. A ship whose pairing does not allow them tries ever more
/// rarely.
pub(crate) const REFUSED_FOR: RangeInclusive<Duration> = LOOK_AGAIN..=Duration::MAX;
/// The goods to refine, by which recipe, and how many pieces a run takes.
pub(crate) use gmind_spec::industry_types::SALVAGE;
/// How many runs of these the game takes in one job.
const MOST_RUNS: f64 = 10.0;

/// The next orders to the processors aboard, by what is in the `hold`: to take a job with such goods out, and to put the
/// next one in. Without a mission that throws goods out, only what these orders have put in comes out again.
pub(crate) fn refining(
    state: &ArbiterState,
    slots: &HashMap<String, IndustrySlot>,
    hold: &Value,
) -> Vec<CommandProposal> {
    let throws_out = state.goals.iter().any(ActiveGoal::throws_out);
    let refines_ore = state.goals.iter().any(|g| {
        g.throws_out()
            && g.steps().iter().any(|s| {
                matches!(
                    s,
                    GoalKind::DelegatedStep { step, .. }
                        if matches!(step.as_ref(), crate::step::Step::Harvest { drop: Some(true), .. })
                )
            })
    });
    let mut orders = Vec::new();
    for (machine_key, slot) in processors(slots) {
        let (command, reason) = match slot.state {
            IndustryJobState::Ready
                if slot.started_by_you
                    && (is_own(state, machine_key, slot)
                        || (throws_out && is_salvage(slot))
                        || (refines_ore && is_regolith_recipe(slot))) =>
            {
                let recipe_id = slot.recipe_id.unwrap_or_default();
                let take_out = ShipCommand::CollectCraft {
                    machine_key: machine_key.into(),
                    recipe_id,
                    fit: false,
                    collect_mode: crate::arbiter::CollectMode::Standard,
                };
                (take_out, format!("take out what recipe {recipe_id} has refined"))
            }
            IndustryJobState::Idle if throws_out => {
                let Some((name, recipe_id, runs)) = SALVAGE
                    .iter()
                    .find_map(|(name, recipe_id, a_run)| {
                        let runs = (pieces(hold, name) / a_run).floor().min(MOST_RUNS);
                        (runs >= 1.0).then_some((*name, *recipe_id, runs as u32))
                    })
                    .or_else(|| {
                        if !refines_ore {
                            return None;
                        }
                        ghost_world::chemistry::chemistry_data()
                            .regoliths
                            .iter()
                            .find_map(|reg| {
                                let runs = pieces(hold, &reg.name).floor().min(MOST_RUNS);
                                (runs >= 1.0).then_some((
                                    reg.name.as_str(),
                                    reg.refine_recipe_id,
                                    runs as u32,
                                ))
                            })
                    })
                else {
                    continue;
                };
                let (machine_key, keep) = (machine_key.into(), Vec::new());
                let put_in = ShipCommand::StartCraft {
                    machine_key,
                    recipe_id,
                    runs,
                    keep,
                    exact_runs: false,
                };
                (put_in, format!("refine {name} in {runs} runs of recipe {recipe_id}"))
            }
            _ => continue,
        };
        // Whatever a mission wants of the machine comes first.
        let (goal_id, resource) = (REFINING.into(), slot.resource());
        orders.push(CommandProposal { priority: u8::MAX, goal_id, resource, command, reason });
    }
    orders
}

/// Whether a job that these orders have put in is still in its processor.
pub(crate) fn is_refining(state: &ArbiterState, slots: &HashMap<String, IndustrySlot>) -> bool {
    processors(slots).into_iter().any(|(machine_key, slot)| is_own(state, machine_key, slot))
}

/// The processors that work, each once and by its id.
fn processors(slots: &HashMap<String, IndustrySlot>) -> Vec<(&str, &IndustrySlot)> {
    let by_id = slots.iter().filter(|(key, slot)| key.starts_with("id:") && slot.is_refiner);
    let mut found: Vec<_> = by_id.map(|(key, slot)| (&key[..], slot)).collect();
    found.sort_by_key(|(key, _)| *key);
    found
}

fn is_salvage(slot: &IndustrySlot) -> bool {
    SALVAGE.iter().any(|(_, recipe_id, _)| slot.recipe_id == Some(*recipe_id))
}

fn is_regolith_recipe(slot: &IndustrySlot) -> bool {
    ghost_world::chemistry::chemistry_data()
        .regoliths
        .iter()
        .any(|reg| slot.recipe_id == Some(reg.refine_recipe_id))
}

fn is_own(state: &ArbiterState, machine_key: &str, slot: &IndustrySlot) -> bool {
    let is_put_in = state.active_jobs.get(machine_key) == slot.recipe_id.as_ref()
        && state.active_job_owners.get(machine_key).is_none_or(|owner| owner == REFINING);
    slot.started_by_you
        && (is_salvage(slot) || is_regolith_recipe(slot))
        && slot.state != IndustryJobState::Idle
        && is_put_in
}

fn pieces(hold: &Value, name: &str) -> f64 {
    let stacks = hold["items"].as_array().into_iter().flatten().filter(|stack| stack["type_name"] == name);
    stacks.filter_map(|stack| stack["quantity"].as_f64()).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arbiter::tests::goal_of;
    use crate::arbiter::{arbitrate, parse_industry_slots};
    use serde_json::json;

    const ROUND: &str = r#"[{"do": "wreck_round", "repeat": true}]"#;
    const FLIGHT: &str = r#"[{"do": "flight", "to": "point", "point": [0, 0, 0]}]"#;

    /// The goods of a hold, a stack each.
    fn hold(stacks: &[(&str, f64)]) -> Value {
        let stack = |(name, count): &(&str, f64)| json!({"type_name": name, "quantity": count});
        json!({"items": stacks.iter().map(stack).collect::<Vec<_>>()})
    }

    /// What is ordered with such machines, goods and mission. `is_own` says whether the job in the machine is one of
    /// these orders.
    fn ordered(machine: Value, stacks: &[(&str, f64)], mission: &str, is_own: bool) -> Vec<CommandProposal> {
        let slots = parse_industry_slots(&json!({"modules": [machine]}));
        let mut state = ArbiterState { goals: vec![goal_of(mission)], ..ArbiterState::default() };
        if is_own {
            state.active_jobs.insert("id:7".into(), 158);
        }
        refining(&state, &slots, &hold(stacks))
    }

    fn processor(job: Value) -> Value {
        json!({"module_id": 7, "name": "Emergency Processor", "kind": "processor", "online": true, "job": job})
    }

    #[test]
    fn mined_ore_is_refined_when_harvest_has_drop_and_refused_without_jettison_right() {
        let idle = || processor(Value::Null);
        let harvest_no_drop = r#"[{"do": "harvest", "kind": "Spar", "stock": 10}]"#;
        let harvest_with_drop = r#"[{"do": "harvest", "kind": "Spar", "stock": 10, "drop": true}]"#;

        // Without drop: true, harvest does not require Right::Jettison and P1:refine does not start.
        assert!(ordered(idle(), &[("Pyroxenite", 5.0)], harvest_no_drop, false).is_empty());

        // With drop: true, harvest requires Right::Jettison and P1:refine refines Pyroxenite (r16) in whole runs.
        let orders = ordered(idle(), &[("Pyroxenite", 25.0)], harvest_with_drop, false);
        assert_eq!(orders.len(), 1, "{orders:?}");
        assert!(
            matches!(
                &orders[0].command,
                ShipCommand::StartCraft { recipe_id, runs: 10, .. } if *recipe_id > 0
            ),
            "{orders:?}"
        );
    }

    #[test]
    fn debris_goes_into_a_processor_in_jobs_of_whole_runs() {
        let idle = || processor(Value::Null);
        let with = |name: &str, value: Value| {
            let mut machine = idle();
            machine[name] = value;
            machine
        };
        for (machine, stacks, mission, job) in [
            (idle(), &[("Debris", 57.0), ("Iron sulfide", 900.0)][..], ROUND, Some((158, 5))),
            // Of several stacks the game takes what it needs, and it takes no more than ten runs in a job.
            (idle(), &[("Debris", 6.0), ("Debris", 4.0)], ROUND, Some((158, 1))),
            (idle(), &[("Debris", 250.0)], ROUND, Some((158, 10))),
            (idle(), &[("Cargo Debris", 13.0), ("Debris", 9.0)], ROUND, Some((157, 2))),
            (idle(), &[("Cargo Debris", 13.0), ("Debris", 10.0)], ROUND, Some((158, 1))),
            (idle(), &[("Debris", 9.0), ("Cargo Debris", 4.0)], ROUND, None),
            (idle(), &[], ROUND, None),
            // Only for a mission that would throw it out some day.
            (idle(), &[("Debris", 57.0)], FLIGHT, None),
            (idle(), &[("Debris", 57.0)], r#"[{"do": "loot_nearby"}]"#, Some((158, 5))),
            (with("online", json!(false)), &[("Debris", 57.0)], ROUND, None),
            (with("kind", json!("printer")), &[("Debris", 57.0)], ROUND, None),
        ] {
            let told = format!("{machine} with {stacks:?} for {mission}");
            let orders = ordered(machine, stacks, mission, false);
            let jobs: Vec<_> = orders.iter().map(|order| match &order.command {
                ShipCommand::StartCraft { machine_key, recipe_id, runs, .. } => {
                    assert_eq!((&machine_key[..], &order.goal_id[..]), ("id:7", REFINING), "{told}");
                    (*recipe_id, *runs)
                }
                other => panic!("{told}: {other:?}"),
            }).collect();
            assert_eq!(jobs, Vec::from_iter(job), "{told}");
        }
    }

    #[test]
    fn what_a_processor_has_made_of_debris_comes_aboard() {
        let job = |recipe_id: u64, state: &str| processor(json!({"recipe_id": recipe_id, "state": state}));
        for (machine, mission, is_own, is_taken_out) in [
            (job(158, "ready"), ROUND, false, true),
            (job(157, "ready"), ROUND, false, true),
            // Without such a mission what someone else has put in is not the daemon's.
            (job(158, "ready"), FLIGHT, false, false),
            (job(158, "ready"), FLIGHT, true, true),
            (job(158, "running"), ROUND, true, false),
            // Anything else is the business of whoever has started it.
            (job(12, "ready"), ROUND, false, false),
        ] {
            let told = format!("{machine} for {mission}, own: {is_own}");
            let orders = ordered(machine, &[("Debris", 57.0)], mission, is_own);
            let takes_out = |order: &&CommandProposal| matches!(order.command, ShipCommand::CollectCraft { .. });
            let taken_out = orders.iter().filter(takes_out).count();
            assert_eq!([taken_out, orders.len()], [usize::from(is_taken_out); 2], "{told}: {orders:?}");
        }
    }

    #[test]
    fn a_mission_that_wants_the_same_processor_goes_first() {
        let mut orders = ordered(processor(Value::Null), &[("Debris", 57.0)], ROUND, false);
        let wanted = CommandProposal { priority: 200, goal_id: "ore".into(), ..orders[0].clone() };
        orders.push(wanted);
        let winners = arbitrate(orders, &Default::default());
        assert_eq!(winners.iter().map(|win| &win.goal_id[..]).collect::<Vec<_>>(), ["ore"]);
    }
}

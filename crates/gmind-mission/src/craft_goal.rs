//! GoalKind-aware craft preflight check helpers built over `gmind_industry::exec::craft`.

use crate::arbiter::{GoalKind, module_target_machine_key};
use crate::exec::craft::{CraftCheckEntry, step_acquires_cargo_for_craft};
use crate::step::Step;

/// Collects all unstarted `GoalKind::CraftOrder` entries remaining in `goal` before any
/// cargo-acquiring step or already-running craft job.
pub fn collect_craft_checks_from_goal(goal: &GoalKind) -> Vec<CraftCheckEntry> {
    let mut out = Vec::new();
    match goal {
        GoalKind::CraftOrder {
            machine_key,
            recipe_id,
            runs,
            keep,
            target_batches,
            completed_batches,
            batch_started,
            fit,
            leave,
            in_flight,
            rest,
            ..
        } => {
            if !*batch_started && !*in_flight && *completed_batches < *target_batches {
                let total_runs = if *rest > 0 {
                    u64::from(*rest)
                } else {
                    u64::from(target_batches - completed_batches) * u64::from((*runs).max(1))
                };
                out.push(CraftCheckEntry {
                    step_no: 1,
                    machine_key: machine_key.clone(),
                    recipe_id: *recipe_id,
                    runs: total_runs,
                    keep: keep.clone(),
                    leaves_in_machine: *leave,
                    fit: *fit,
                    leave: *leave,
                });
            }
        }
        GoalKind::Sequence { steps, cursor } => {
            let tail = steps.get(*cursor..).unwrap_or(&[]);
            for (offset, sub) in tail.iter().enumerate() {
                match sub {
                    GoalKind::CraftOrder {
                        machine_key,
                        recipe_id,
                        runs,
                        keep,
                        target_batches,
                        completed_batches,
                        batch_started,
                        fit,
                        leave,
                        in_flight,
                        rest,
                        ..
                    } => {
                        if *batch_started || *in_flight {
                            break;
                        }
                        if *completed_batches < *target_batches {
                            let total_runs = if *rest > 0 {
                                u64::from(*rest)
                            } else {
                                u64::from(target_batches - completed_batches)
                                    * u64::from((*runs).max(1))
                            };
                            let mut leaves_in_machine = *leave;
                            for later in &tail[offset + 1..] {
                                if leaves_in_machine {
                                    break;
                                }
                                match later {
                                    GoalKind::CraftOrder { machine_key: mk, .. } if mk == machine_key => {
                                        break;
                                    }
                                    GoalKind::DelegatedStep { step, .. } => match step.as_ref() {
                                        Step::Install { from_module: Some(from), .. }
                                            if module_target_machine_key(from) == *machine_key =>
                                        {
                                            leaves_in_machine = true;
                                            break;
                                        }
                                        Step::DeliverSection { module, .. }
                                            if module_target_machine_key(module) == *machine_key =>
                                        {
                                            leaves_in_machine = true;
                                            break;
                                        }
                                        Step::Call { command, .. }
                                            if command == "jettison_section"
                                                || command == "jettison_industry_items" =>
                                        {
                                            leaves_in_machine = true;
                                            break;
                                        }
                                        _ => {}
                                    },
                                    _ => {}
                                }
                            }
                            out.push(CraftCheckEntry {
                                step_no: cursor + offset + 1,
                                machine_key: machine_key.clone(),
                                recipe_id: *recipe_id,
                                runs: total_runs,
                                keep: keep.clone(),
                                leaves_in_machine,
                                fit: *fit,
                                leave: *leave,
                            });
                        }
                    }
                    GoalKind::FinishOrders { .. } => break,
                    GoalKind::DelegatedStep {
                        step,
                        completed: false,
                        ..
                    } if step_acquires_cargo_for_craft(step) => break,
                    _ => {}
                }
            }
        }
        _ => {}
    }
    out
}

/// Whether `goal`'s current step is an unstarted `GoalKind::CraftOrder`.
pub fn goal_cursor_is_unstarted_craft(goal: &GoalKind) -> bool {
    match goal {
        GoalKind::CraftOrder {
            batch_started,
            in_flight,
            completed_batches,
            target_batches,
            ..
        } => !*batch_started && !*in_flight && *completed_batches < *target_batches,
        GoalKind::Sequence { steps, cursor } => matches!(
            steps.get(*cursor),
            Some(GoalKind::CraftOrder {
                batch_started: false,
                in_flight: false,
                completed_batches,
                target_batches,
                ..
            }) if completed_batches < target_batches
        ),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arbiter::GoalKind;

    #[test]
    fn in_flight_craft_order_is_not_rechecked_as_unstarted() {
        let make = |in_flight: bool, batch_started: bool| GoalKind::Sequence {
            steps: vec![GoalKind::CraftOrder {
                machine_key: "type:nursery".into(),
                recipe_id: 280,
                runs: 1,
                requested_runs: 1,
                runs_made: 0,
                clipped_to_stock: false,
                keep: Vec::new(),
                target_batches: 1,
                completed_batches: 0,
                batch_started,
                fit: false,
                leave: false,
                facility_cap: None,
                active_slot_key: None,
                in_flight,
                recovered_in_flight: false,
                rest: 0,
            }],
            cursor: 0,
        };

        let unstarted = make(false, false);
        assert!(goal_cursor_is_unstarted_craft(&unstarted));
        assert_eq!(collect_craft_checks_from_goal(&unstarted).len(), 1);

        // Once StartCraft has been dispatched asynchronously (in_flight: true) before book_craft
        // sets batch_started: true, preflight must not re-run against the already-consumed cargo.
        let dispatched = make(true, false);
        assert!(!goal_cursor_is_unstarted_craft(&dispatched));
        assert!(collect_craft_checks_from_goal(&dispatched).is_empty());
    }

}

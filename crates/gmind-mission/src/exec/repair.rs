//! Repairs the hull of the ship with the unit that it has fitted for that, one run at a time, whenever a look at the
//! ship finds damage and charge to spare.
//!
//! A run lasts 12 to 13 s. It takes 30 MJ as it begins and gives back up to 300 hull points as it ends. It goes on
//! through flights and Leaps, and while a cast charges and forms, but the transit of a cast cuts it off.

use crate::exec::pace::{Patience, SOON, up_to};
use crate::exec::shield;
use crate::runner::RunOptions;
use crate::safety::SafetySnapshot;
use anyhow::{Result, ensure};
use gmind_client::GhostClient;
use serde_json::{Value, json};

/// How full the capacitor is when a run may begin. A ship with a single Capacitor then keeps 85 MJ, twice what a Leap
/// starts with, and one with two keeps 200 MJ. So an escape finds its charge, and so do a cast and most flights.
const CHARGED: f64 = 0.9;
/// From the order for a run until the hull has its points back.
pub(crate) const RUN_S: f64 = 14.0;
/// Hull points that a run gives back.
pub(crate) const RUN_HP: f64 = 297.0;
/// How fast the reactor charges the capacitor, in MJ/s: 3.4 to 4.5 in an escape, until the cast forms.
const CHARGES_MW: f64 = 3.4;
/// How often a unit is told to stop. The game refuses that until it shows the unit running, which it does within 0.8 s of
/// the start.
const STOP_TRIES: usize = 8;

/// The units that repair the hull of the ship itself, by the answer to `list_modules` or `list_abilities`. An "External
/// Section Repair Unit" repairs others.
fn repair_units(modules: &Value) -> impl Iterator<Item = &Value> {
    modules["modules"].as_array().into_iter().flatten().filter(|module| {
        let name = module["type_name"].as_str().or(module["name"].as_str());
        name.is_some_and(|name| name.starts_with("Section Repair Unit"))
    })
}

pub(crate) fn has_repair_unit(modules: &Value) -> bool {
    repair_units(modules).next().is_some()
}

/// The id of a unit that can begin a run now, by the answer to `list_abilities`. Behind a shield the game shows one as
/// usable too, but nothing comes of the order.
pub(crate) fn idle_repair_unit(abilities: &Value) -> Option<&Value> {
    unit_with(abilities, "activate_effect").filter(|_| !shield::is_up(abilities))
}

/// The id of an idle repair unit regardless of whether the Displacement Shield is up, used by
/// `shield_at_rest` to lower the shield before repairing the hull.
pub(crate) fn fitted_idle_repair_unit(abilities: &Value) -> Option<&Value> {
    unit_with(abilities, "activate_effect")
}

/// The id of a unit that runs, also when it has been told to stop at the end of the run.
pub(crate) fn running_repair_unit(abilities: &Value) -> Option<&Value> {
    unit_with(abilities, "deactivate_effect")
}

fn unit_with<'a>(abilities: &'a Value, usable: &str) -> Option<&'a Value> {
    let has_it = |unit: &&Value| {
        let mut abilities = unit["abilities"].as_array().into_iter().flatten();
        abilities.any(|ability| ability["ability"] == usable && ability["usable"] == true)
    };
    repair_units(abilities).find(has_it).map(|unit| &unit["module_id"])
}

pub(crate) fn is_damaged(snap: &SafetySnapshot) -> bool {
    snap.hull_damage > 0.5
}

/// Whether the hull is damaged and the capacitor full enough for a run.
pub(crate) fn wants_repair(snap: &SafetySnapshot) -> bool {
    let is_charged = snap.capacitor_capacity > 0.0 && snap.capacitor >= CHARGED * snap.capacitor_capacity;
    is_damaged(snap) && is_charged
}

/// Seconds until a run has given back its points that begins as soon as the capacitor is full enough.
pub(crate) fn repaired_in_s(snap: &SafetySnapshot) -> f64 {
    RUN_S + (CHARGED * snap.capacitor_capacity - snap.capacitor).max(0.0) / CHARGES_MW
}

/// Has the unit do one run if the hull [wants it](wants_repair). The orders take about a second, so this is not for a look
/// at a Leap, which has to be let go of on time. It fails when the unit does not start.
pub(crate) async fn repair_hull(
    client: &mut impl GhostClient,
    snap: &SafetySnapshot,
    options: &RunOptions,
) -> Result<()> {
    if !options.limits.has_repair_unit || !wants_repair(snap) {
        return Ok(());
    }
    let abilities = client.call("list_abilities", json!({})).await?;
    let Some(unit) = idle_repair_unit(&abilities).map(|id| json!({"module_id": id})) else { return Ok(()) };
    let told = client.call("activate_module", unit.clone()).await?;
    ensure!(told["active"] == true, "the repair unit does not start: {}", told["note"].as_str().unwrap_or_default());
    // Left on, it would do one run after the other, also with a whole hull. Told to stop, it still ends this one.
    let pause = up_to(SOON, options.poll_interval);
    let mut patience = Patience::new(STOP_TRIES, pause);
    while patience.wait(client, &[], pause).await && client.call("deactivate_module", unit.clone()).await.is_err() {}
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::ExecContext;
    use crate::exec::cast::execute_cast;
    use crate::exec::flight::fly_point_guarded;
    use crate::exec::leap_game::{self, LeapGame, RepairUnit};
    use crate::exec::nav::{fly_rock_waypoints, travel_point_multihop};
    use crate::safety::SafetyLimits;
    use anyhow::Result;
    use std::sync::Arc;
    use std::time::Duration;

    /// A ship at rest with a unit and so much hull damage, and the options of a step that knows of the unit.
    fn worn(hull_damage: f64) -> (LeapGame, RunOptions) {
        let mut game = LeapGame::new([0.0; 3], [100_000.0, 0.0, 0.0], 0.0);
        (game.sunny_k, game.ship.hull_damage) = (200.0, hull_damage);
        game.repair_unit = Some(RepairUnit::default());
        let signals = Some(Arc::clone(&game.signals));
        let limits = SafetyLimits { has_repair_unit: true, ..SafetyLimits::default() };
        (game, RunOptions { limits, signals, ..RunOptions::default() })
    }

    /// When the unit began each run.
    fn runs(game: &LeapGame) -> &[f64] {
        &game.repair_unit.as_ref().unwrap().runs
    }

    /// When it did while a step waited for so long, and how the wait ended.
    async fn wait(game: &mut LeapGame, seconds: u64, options: &RunOptions) -> (Vec<f64>, Result<Option<Value>>) {
        let mut ctx = ExecContext::new(game.hull_damage(), options);
        let ended = ctx.watch(game, &[], Duration::from_secs(seconds), "waiting").await;
        (runs(game).to_vec(), ended)
    }

    #[tokio::test(start_paused = true)]
    async fn a_step_repairs_the_hull_run_by_run_and_leaves_the_unit_switched_off() {
        let (mut game, options) = worn(2.0 * leap_game::RUN_HP + 50.0);
        let (runs, ended) = wait(&mut game, 120, &options).await;
        assert!(ended.is_ok() && runs.len() == 3 && game.hull_damage() == 0.0, "{runs:?}, {} left", game.hull_damage());

        // As much damage as before the repair is new after it.
        game.later = vec![(game.time_s + 10.0, |game| game.ship.hull_damage += 50.0)];
        let mut ctx = ExecContext::new(2.0 * leap_game::RUN_HP + 50.0, &options);
        let hurt = ctx.watch(&mut game, &[], Duration::from_secs(60), "waiting").await.unwrap_err();
        assert!(format!("{hurt:#}").contains("hull damage increased from 0.0 to 50.0"), "{hurt:#}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_run_waits_for_charge_and_for_the_end_of_a_landing() {
        // The simulated ship charges by 2 MJ a second, and a run begins from 225 of its 250 MJ on.
        let (mut game, options) = worn(100.0);
        game.capacitor_mj = 100.0;
        let (runs, _) = wait(&mut game, 120, &options).await;
        assert!(runs.len() == 1 && (62.5..65.0).contains(&runs[0]), "{runs:?}");

        // The game holds the ship for 6.1 s after a landing.
        let (mut game, options) = worn(100.0);
        game.landed_s = 0.0;
        let (runs, _) = wait(&mut game, 60, &options).await;
        assert!(runs.len() == 1 && (6.1..9.0).contains(&runs[0]), "{runs:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn nothing_is_asked_with_a_whole_hull_or_without_a_unit() {
        for (hull_damage, has_repair_unit) in [(0.4, true), (900.0, false)] {
            let (mut game, mut options) = worn(hull_damage);
            options.limits.has_repair_unit = has_repair_unit;
            let (runs, _) = wait(&mut game, 60, &options).await;
            assert_eq!((runs.len(), game.calls.get("list_abilities")), (0, None), "{hull_damage} of damage");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_start_that_comes_to_nothing_is_followed_by_no_order_to_stop() {
        let (mut game, options) = worn(100.0);
        game.landed_s = 0.0;
        let (runs, _) = wait(&mut game, 5, &options).await;
        assert!(runs.is_empty() && game.calls["activate_module"] > 1, "{runs:?}, {:?}", game.calls);
        assert_eq!(game.calls.get("deactivate_module"), None);
    }

    #[test]
    fn a_unit_for_the_hulls_of_others_is_none_and_one_that_runs_or_is_offline_can_begin_no_run() {
        let told = |name: &str, usable: bool| {
            let [stop, start] = [("deactivate_effect", true), ("activate_effect", usable)]
                .map(|(ability, usable)| json!({"ability": ability, "usable": usable}));
            let module = |id: u64, name: &str| json!({"module_id": id, "name": name, "abilities": [stop, start]});
            json!({"modules": [module(1, "Leap"), module(2, name)]})
        };
        let own = "Section Repair Unit (SRU)";
        let external = told("External Section Repair Unit (ESRU)", true);
        assert_eq!((has_repair_unit(&external), idle_repair_unit(&external)), (false, None));
        assert_eq!(idle_repair_unit(&told(own, true)), Some(&json!(2)));
        assert_eq!((has_repair_unit(&told(own, false)), idle_repair_unit(&told(own, false))), (true, None));
        assert!(has_repair_unit(&json!({"modules": [{"module_id": 2, "type_name": own}]})), "as `list_modules` names it");
    }

    #[tokio::test(start_paused = true)]
    async fn a_cast_repairs_the_hull_while_it_charges_and_forms() {
        let (mut game, options) = worn(500.0);
        game.fit_cast_gear();
        let to = Some([3.0e6, 0.0, 0.0]);
        execute_cast(&mut game, None, to, None, false, 500.0, &options).await.unwrap();
        // The simulated cast charges for 4 s, forms for 19 s and flies for 3 s, which cuts the second run off.
        let found = (game.casts.len(), runs(&game).len(), game.hull_damage());
        assert_eq!(found, (1, 2, 500.0 - leap_game::RUN_HP), "{:?}", runs(&game));
    }

    #[tokio::test(start_paused = true)]
    async fn a_flight_repairs_the_hull_but_for_its_leap_and_the_charge_that_this_takes() {
        let near = [3_000.0, 0.0, 0.0];
        let (mut game, options) = worn(100.0);
        travel_point_multihop(&mut game, near, 100.0, &mut ExecContext::new(100.0, &options)).await.unwrap();
        assert_eq!(runs(&game).len(), 1);
        let (mut game, options) = worn(100.0);
        fly_rock_waypoints(&mut game, &[near], 100.0, &mut ExecContext::new(100.0, &options)).await.unwrap();
        assert_eq!(runs(&game).len(), 1);
        let (mut game, options) = worn(100.0);
        fly_point_guarded(&mut game, near, 100.0, 100.0, &options).await.unwrap();
        assert_eq!(runs(&game).len(), 1);

        // The farther way takes 225 MJ, which the ship has after 10 s.
        for (charge_mj, to_km) in [(250.0, 124.0), (205.0, 700.0)] {
            let (mut game, options) = worn(100.0);
            game.capacitor_mj = charge_mj;
            let to = [1_000.0 * to_km, 0.0, 0.0];
            travel_point_multihop(&mut game, to, 2_000.0, &mut ExecContext::new(100.0, &options)).await.unwrap();
            let (leaps_s, runs) = (game.engaged[0].0, runs(&game));
            assert!(runs.iter().all(|at| *at > leaps_s), "{to_km} km: leaps at {leaps_s} s, repairs at {runs:?}");
        }
    }
}

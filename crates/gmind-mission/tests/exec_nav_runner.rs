#![allow(clippy::disallowed_methods, unused_imports)]
mod interrupted {
//! Puts the ship in danger after each request of a step in turn. The step then stops the ship and ends, the ship gets
//! away, and the step starts again. It has to end as it does without any danger, with nothing done twice.

use gmind_mission::exec::escape::Interrupted;
use gmind_testgame::leap_game::{GameLink, LeapGame};
use gmind_mission::overlay::LocalOverlay;
use gmind_mission::runner::{RunOptions, execute_step};
use gmind_mission::step::{Step, parse_mission_str};
use ghost_world::shapes::{Vec3, add, norm, sub};
use serde_json::{Value, json};
use std::sync::Arc;

/// After how many of its requests a step is interrupted, spread over all of them.
const TRIES: usize = 20;
/// How long an escape takes.
const ESCAPE_S: f64 = 20.0;
/// Where it takes the ship from where it is, every other time.
const AWAY: Vec3 = [0.0, 60_000.0, 0.0];
const HERE: Vec3 = [500_000.0, 0.0, 0.0];

struct Scene {
    step: Value,
    begin: fn() -> LeapGame,
    away: Vec3,
    /// What has to come out the same, from the game and the seconds that the step took.
    end: fn(&LeapGame, f64) -> Value,
}

/// Flies a step to its end. Returns how often it was interrupted.
async fn fly(game: &mut LeapGame, step: &Step, away: Vec3) -> usize {
    let signals = Some(Arc::clone(&game.signals));
    // The danger that is no lock is a hurt pilot, who stops a step only above a limit of the pilot's own.
    let careful = LocalOverlay { max_shell_injuries: Some(30.0), ..LocalOverlay::default() };
    let options = RunOptions { auto_escape: false, signals, ..RunOptions::by(careful) };
    let mut interrupted = 0;
    let try_it = async |mut link: GameLink| Box::pin(execute_step(&mut link, step, 0.0, &options)).await;
    while let Err(error) = game.share(try_it).await {
        assert!(error.is::<Interrupted>() && game.danger.take().is_some(), "{step:?}: {error:#}");
        interrupted += 1;
        game.signals.take_locked();
        game.pass(ESCAPE_S).await;
        (game.position, game.velocity) = (add(game.position, away), [0.0; 3]);
    }
    interrupted
}

async fn interrupt_everywhere(scene: Scene) {
    let steps = parse_mission_str(&json!([scene.step]).to_string()).unwrap();
    let step = &steps[0].step;
    let mut game = (scene.begin)();
    assert_eq!(fly(&mut game, step, scene.away).await, 0);
    let (requests, end) = (game.requests, (scene.end)(&game, game.time_s));
    let mut interrupted = 0;
    for (n, at) in (1..=requests).step_by(requests.div_ceil(TRIES)).enumerate() {
        let mut game = (scene.begin)();
        game.danger = Some((at, n % 2 == 1));
        let tries = fly(&mut game, step, if n / 2 % 2 == 0 { scene.away } else { [0.0; 3] }).await;
        interrupted += tries;
        let seen = (scene.end)(&game, game.time_s - ESCAPE_S * tries as f64);
        let LeapGame { position, casts, cuts_s, aboard, looted, .. } = &game;
        assert_eq!(
            seen, end,
            "{step:?} with danger after request {at} of {requests}, {tries} times interrupted: at {position:?}, \
             cast to {casts:?}, cut for {cuts_s:?} s, {aboard} aboard, looted {looted:?}"
        );
    }
    assert!(interrupted > 2, "{step:?} was interrupted {interrupted} times");
}

/// A ship at rest in mild sunlight, with its nose `off_deg` degrees off the way to `target`.
fn in_mild_sunlight(target: Vec3, off_deg: f64) -> LeapGame {
    let mut game = LeapGame::new(HERE, target, off_deg);
    (game.sunny_k, game.sun_k) = (200.0, 250.0);
    game
}

/// A cool ship in the sun, 1.5 km from a rock.
fn beside_a_rock() -> LeapGame {
    let mut game = LeapGame::new(HERE, [502_000.0, 0.0, 0.0], 0.0);
    (game.rock, game.sunny_k) = (Some(([502_000.0, 0.0, 0.0], 500.0)), 200.0);
    game
}

fn is_at(game: &LeapGame, place: Vec3, within_m: f64) -> bool {
    norm(sub(place, game.position)) <= within_m
}

#[tokio::test(start_paused = true)]
async fn an_interrupted_harvest_goes_on_with_what_it_has() {
    interrupt_everywhere(Scene {
        step: json!({"do": "harvest", "kind": "Silicate", "stock": 12, "yields": {"Silicate Ore": 1}, "max_cuts": 9}),
        begin: beside_a_rock,
        away: AWAY,
        // A cut breaks off two to five pieces, plus any broken off by an early beam on the return flight.
        end: |game, _| json!((12.0..25.0).contains(&game.aboard)),
    })
    .await;
}

#[tokio::test(start_paused = true)]
async fn an_interrupted_pickup_takes_no_more_than_asked_for() {
    interrupt_everywhere(Scene {
        step: json!({"do": "take_nearby", "type": "Silicate Ore", "count": 2}),
        begin: || {
            let mut game = in_mild_sunlight([0.0; 3], 0.0);
            let beside = add(HERE, [0.0, 0.0, 800.0]);
            game.loose = ["one", "two", "three", "four"].map(|id| (id.to_owned(), 3.0, beside)).into();
            game
        },
        away: [0.0; 3],
        // The one on its way comes aboard all the same.
        end: |game, _| json!(game.aboard),
    })
    .await;
}

#[tokio::test(start_paused = true)]
async fn an_interrupted_flight_ends_at_its_goal() {
    const GOAL: Vec3 = [500_000.0, 0.0, 300_000.0];
    interrupt_everywhere(Scene {
        step: json!({"do": "flight", "to": "point", "point": GOAL}),
        begin: || in_mild_sunlight(GOAL, 90.0),
        away: AWAY,
        end: |game, _| json!(is_at(game, GOAL, 110.0)),
    })
    .await;
}

#[tokio::test(start_paused = true)]
async fn a_ship_interrupted_on_its_way_into_shade_ends_there() {
    interrupt_everywhere(Scene {
        step: json!({"do": "flight", "to": "shade"}),
        begin: beside_a_rock,
        away: [0.0; 3],
        end: |game, _| json!(game.shaded()),
    })
    .await;
}

const FROM: Vec3 = [172e9, 0.0, 0.0];
const TO: Vec3 = [82e9, 0.0, 0.0];

/// A ship that casts over 90e9 m, at most `reach_m` at once.
fn caster(reach_m: f64) -> LeapGame {
    let mut game = LeapGame::new(FROM, TO, 40.0);
    game.fit_cast_gear();
    game.reach_m = reach_m;
    game
}

async fn interrupt_cast(begin: fn() -> LeapGame) {
    interrupt_everywhere(Scene {
        step: json!({"do": "cast", "point": TO, "refuel": false}),
        begin,
        away: AWAY,
        end: |game, _| json!([game.casts.len(), is_at(game, TO, 100_000.0)]),
    })
    .await;
}

#[tokio::test(start_paused = true)]
async fn an_interrupted_cast_lands_where_it_should() {
    interrupt_cast(|| caster(1.7e16)).await;
}

#[tokio::test(start_paused = true)]
async fn an_interrupted_cast_in_two_legs_goes_on_from_the_second() {
    interrupt_cast(|| {
        let mut game = caster(60e9);
        // With a Leap a second leg that fails goes to a place beside the point.
        game.strip();
        game
    })
    .await;
}

#[tokio::test(start_paused = true)]
async fn an_interrupted_jump_goes_through_once() {
    interrupt_everywhere(Scene {
        step: json!({"do": "jump", "gate_to": "SYS-B"}),
        begin: || {
            let mut game = in_mild_sunlight([500_000.0, 0.0, -76_200.0], 140.0);
            game.gate = Some(([500_000.0, 0.0, -76_200.0], 18_200.0));
            game
        },
        away: AWAY,
        end: |game, _| json!([game.jump_stage(), game.calls["jump"]]),
    })
    .await;
}

#[tokio::test(start_paused = true)]
async fn an_interrupted_jump_to_a_far_gate_casts_to_it_once() {
    interrupt_everywhere(Scene {
        step: json!({"do": "jump", "gate_to": "SYS-B"}),
        begin: || {
            let mut game = caster(1.7e16);
            game.gate = Some((TO, 18_200.0));
            game
        },
        away: AWAY,
        end: |game, _| json!([game.jump_stage(), game.calls["jump"], game.casts.len()]),
    })
    .await;
}

#[tokio::test(start_paused = true)]
async fn an_interrupted_laid_cast_is_laid_once() {
    interrupt_everywhere(Scene {
        step: json!({"do": "laid_cast", "system": "SYS-B"}),
        begin: || {
            let mut game = LeapGame::new([2.0e12, 0.0, 0.0], [0.0; 3], 0.0);
            game.laid.torches = 6;
            game
        },
        away: AWAY,
        end: |game, _| json!([game.jump_stage(), game.laid.laid.len(), game.laid.torches]),
    })
    .await;
}

#[tokio::test(start_paused = true)]
async fn an_interrupted_wreck_round_goes_on_in_the_field_it_chose() {
    interrupt_everywhere(Scene {
        step: json!({"do": "wreck_round", "return_to": HERE}),
        begin: || {
            let mut game = in_mild_sunlight([0.0; 3], 72.0);
            game.fuel_kg = 9_000.0;
            let place = |y: f64, z: f64| add(HERE, [0.0, 1_000.0 * y, 1_000.0 * z]);
            let wreck = |id, at| (id, "Spawn Container", at);
            game.wrecks = vec![
                wreck("north", place(150.0, 0.0)),
                wreck("east", place(0.0, 200.0)),
                wreck("west", place(20.0, -90.0)),
                wreck("far", place(0.0, 700.0)),
            ];
            game.hidden = vec!["north", "east", "west", "far"];
            game
        },
        away: AWAY,
        end: |game, _| {
            let mut looted = game.looted.clone();
            looted.sort_unstable();
            looted.dedup();
            // It leaves out the one that it was at or on its way to, and scans again on all sides if it has not yet.
            let is_all = looted.len() == game.looted.len() && looted.len() >= 3;
            json!([is_all, game.scans.len() <= 14, is_at(game, HERE, 1_000.0)])
        },
    })
    .await;
}

#[tokio::test(start_paused = true)]
async fn an_interrupted_wreck_round_goes_on_where_it_was() {
    const FIRST: Vec3 = [128.0e9, 0.0, 0.0];
    let beacons = |point: Vec3| [90_000.0, -90_000.0].map(|y| add(point, [0.0, y, 0.0])).to_vec();
    let lookouts = [FIRST, add(FIRST, [0.0, 0.0, 400_000.0])];
    let lookouts = lookouts.map(|point| json!({"point": point, "beacons": beacons(point)}));
    interrupt_everywhere(Scene {
        step: json!({"do": "wreck_round", "lookouts": lookouts, "return_to": HERE}),
        begin: || {
            let mut game = in_mild_sunlight(FIRST, 72.0);
            game.fuel_kg = 9_000.0;
            let place = |y: f64, z: f64| add(FIRST, [0.0, y, z]);
            game.wrecks = vec![
                ("between", "Spawn Container", place(0.0, 200_000.0)),
                ("south", "Spawn Container", place(0.0, -100_000.0)),
                ("beyond", "Spawn Container", place(0.0, 500_000.0)),
                ("aside", "Spawn Container", place(-90_000.0, 400_000.0)),
            ];
            // Only a scan shows these from afar, and one also from close by.
            game.hidden = vec!["south", "beyond"];
            game.veiled = vec!["aside"];
            game
        },
        away: AWAY,
        end: |game, _| {
            let mut looted = game.looted.clone();
            looted.sort_unstable();
            looted.dedup();
            // It leaves out the one that it was at or on its way to, and scans again where it was interrupted.
            let is_all = looted.len() == game.looted.len() && looted.len() >= 3;
            json!([is_all, game.scans.len() <= 8, is_at(game, HERE, 1_000.0)])
        },
    })
    .await;
}

#[tokio::test(start_paused = true)]
async fn an_interrupted_loot_nearby_loots_each_wreck_at_most_once() {
    interrupt_everywhere(Scene {
        step: json!({"do": "loot_nearby", "radius": 30_000.0}),
        begin: || {
            let mut game = in_mild_sunlight([0.0; 3], 0.0);
            game.wrecks = vec![
                ("w-1", "Wreck", add(HERE, [8_000.0, 0.0, 0.0])),
                ("w-2", "Wreck", add(HERE, [0.0, 10_000.0, 0.0])),
            ];
            game
        },
        away: [0.0; 3],
        end: |game, _| {
            let mut looted = game.looted.clone();
            looted.sort_unstable();
            let unique_before = looted.len();
            looted.dedup();
            json!([unique_before == looted.len(), looted])
        },
    })
    .await;
}

#[tokio::test(start_paused = true)]
async fn an_interrupted_refuel_reaches_target_fuel_once() {
    interrupt_everywhere(Scene {
        step: json!({"do": "refuel", "to_kg": 4_000.0}),
        begin: || {
            let mut game = in_mild_sunlight([0.0; 3], 0.0);
            game.fuel_kg = 1_000.0;
            game.hold_kg = 4_000.0;
            game
        },
        away: [0.0; 3],
        end: |game, _| {
            assert!(game.fuel_kg >= 4_000.0, "expected refuel to reach 4000 kg, got {}", game.fuel_kg);
            json!(game.fuel_kg >= 4_000.0)
        },
    })
    .await;
}

}
mod dock_tests {
    use gmind_mission::exec::flight::is_cloak_refusal;
    use anyhow::{Result, bail};
    use ghost_world::atlas::Atlas;
    use ghost_world::safety_filter::{LiveOccluder, WorldState};
    use ghost_world::shapes::{Vec3, add, dot, normalize, scale};
    use gmind_client::GhostClient;
    use gmind_mission::exec::ExecContext;
    use gmind_mission::exec::escape::Interrupted;
    use gmind_mission::exec::nav::NoWay;
    use gmind_mission::runner::RunOptions;
    use gmind_mission::safety::{SafetyLimits, SafetySnapshot, SafetyVerdict, read_safety_snapshot};
    use gmind_mission::step::{MissionStep, Step, Target, parse_mission_str};
    use serde_json::{Value, json};
    use std::collections::{BTreeMap, HashSet};
    use std::sync::Arc;
    use std::time::Duration;
    use tokio::time::Instant;
    use gmind_mission::exec::dock::*;
    use gmind_testgame::creche_game::{CrecheGame, Dock, Outfit};
    use gmind_testgame::leap_game::LeapGame;
    use ghost_world::shapes::{norm, sub};
    use gmind_client::{GameError, MockClient};

    fn fast_opts() -> RunOptions {
        RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        }
    }

    fn seed_clean(client: &mut MockClient) {
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 1, "position": [0.0, 0.0, 0.0]}),
        );
        client.set_default(
            "get_temperature",
            json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
        );
        client.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
        client.set_default(
            "get_vitals",
            json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 200.0, "capacitor_capacity": 250.0, "fuel": 300.0}),
        );
        client.set_default("list_ships", json!({"ships": []}));
    }

    #[tokio::test]
    async fn refuel_respects_floor_kg_and_loops_until_full() {
        let mut client = MockClient::new();
        seed_clean(&mut client);
        let opts = fast_opts();
        let mut ctx = ExecContext::new(0.0, &opts);
        let below = |floor: f64| FuelWanted { floor_kg: Some(floor), ..FuelWanted::default() };

        // Fuel 300 >= floor 250 -> skipped without calling refuel.
        let skipped = execute_refuel(&mut client, below(250.0), &opts, Some(&mut ctx)).await.unwrap();
        assert_eq!(skipped["skipped"], json!(true));
        assert!(!client.history().iter().any(|c| c.command == "refuel"));

        // Fuel 300 < floor 500 -> loops until pending=false, loads=0.
        client.push_reply("refuel", json!({"issued": true, "loads": 1, "pending": true}));
        client.set_default("refuel", json!({"issued": true, "loads": 0, "pending": false}));
        let out = execute_refuel(&mut client, below(500.0), &opts, Some(&mut ctx)).await.unwrap();
        assert_eq!(out["loads"], json!(1));
        assert_eq!(
            client.history().iter().filter(|c| c.command == "refuel").count(),
            2
        );
    }

    #[tokio::test]
    async fn refuel_leaves_stacks_under_one_kilogram_alone() {
        let d_fuel = |id: u64, kg: f64| {
            json!({"item_id": id, "type_id": 98667, "type_name": "D-Fuel", "is_fuel": true, "quantity": kg})
        };
        // The remainders that whole-kilogram loads leave behind, one per earlier load.
        let mut items: Vec<Value> = (0..23).map(|i| d_fuel(5000 + i, 0.9)).collect();
        let mut client = MockClient::new();
        seed_clean(&mut client);
        client.set_default("list_cargo", json!({"items": items}));
        client.set_default(
            "refuel",
            json!({"amount": 0.0, "issued": true, "loads": 0, "pending": false, "requested": 0}),
        );
        let opts = fast_opts();
        let mut ctx = ExecContext::new(0.0, &opts);
        let refuels = |client: &MockClient| -> Vec<Value> {
            let calls = client.history().iter().filter(|c| c.command == "refuel");
            calls.map(|c| c.arguments["item_id"].clone()).collect()
        };

        let all = FuelWanted::default();
        execute_refuel(&mut client, all, &opts, Some(&mut ctx)).await.unwrap();
        execute_refuel(&mut client, all, &opts, None).await.unwrap();
        assert_eq!(refuels(&client), Vec::<Value>::new());

        // A stack the game can load is still used, and it is the only one tried.
        items.push(d_fuel(6000, 40.5));
        client.set_default("list_cargo", json!({"items": items}));
        let d_fuel = FuelWanted { fuel_type: Some("D-Fuel"), ..all };
        execute_refuel(&mut client, d_fuel, &opts, Some(&mut ctx)).await.unwrap();
        execute_refuel(&mut client, all, &opts, None).await.unwrap();
        assert_eq!(refuels(&client), vec![json!(6000), json!(6000)]);
    }

    #[tokio::test]
    async fn an_amount_of_fuel_is_ordered_once() {
        for pending in [false, true] {
            let mut client = MockClient::new();
            seed_clean(&mut client);
            let stack = json!({"item_id": 1, "type_id": 98667, "type_name": "D-Fuel", "quantity": 500.0});
            client.set_default("list_cargo", json!({"items": [stack]}));
            client.set_default("refuel", json!({"issued": true, "loads": 1, "pending": pending}));
            let wanted = FuelWanted { amount: Some(100), ..FuelWanted::default() };
            let out = execute_refuel(&mut client, wanted, &fast_opts(), None).await.unwrap();
            let orders: Vec<_> = client.history().iter().filter(|call| call.command == "refuel").collect();
            assert_eq!((orders.len(), &orders[0].arguments, &out["loads"]), (1, &json!({"item_id": 1, "amount": 100}), &json!(1)));
        }
    }

    #[tokio::test]
    async fn a_refuelling_asks_no_stack_again_that_the_bays_refuse() {
        for why in ["other_fuel: the bay holds another fuel", "tank_full: no bay takes it"] {
            let mut client = MockClient::new();
            seed_clean(&mut client);
            let stack = |id: u64, kind: &str| json!({"item_id": id, "type_name": kind, "quantity": 500.0, "is_fuel": true});
            client.set_default("list_cargo", json!({"items": [stack(1, "D-Fuel"), stack(2, "C-Fuel")]}));
            client.push_error("refuel", GameError::new(-32000, "game_error", why));
            client.set_default("refuel", json!({"amount": 100.0, "loads": 1, "pending": false, "requested": 500}));
            execute_refuel(&mut client, FuelWanted::default(), &fast_opts(), None).await.unwrap();
            let orders = client.history().iter().filter(|call| call.command == "refuel");
            let stacks: Vec<_> = orders.map(|call| &call.arguments["item_id"]).collect();
            assert_eq!(stacks, [&json!(1), &json!(2)], "{why}");
        }
    }

    #[tokio::test]
    async fn a_refuelling_ends_with_as_much_as_was_asked_for() {
        let mut client = MockClient::new();
        seed_clean(&mut client);
        let bays = |kg: f64| json!({"hull_hp": 2000.0, "hull_damage": 0.0, "fuel": kg, "fuel_capacity": 1400.0});
        // One look before the first load, and one before the second.
        for kg in [300.0, 300.0] {
            client.push_reply("get_vitals", bays(kg));
        }
        client.set_default("get_vitals", bays(700.0));
        let stack = json!({"item_id": 1, "type_id": TYPE_ID_D_FUEL, "type_name": "D-Fuel", "quantity": 900.0});
        client.set_default("list_cargo", json!({"items": [stack]}));
        client.set_default("refuel", json!({"amount": 400.0, "loads": 1, "pending": false, "requested": 400}));
        let up_to = FuelWanted { to_kg: Some(700.0), ..FuelWanted::default() };
        let out = execute_refuel(&mut client, up_to, &fast_opts(), None).await.unwrap();
        assert_eq!((&out["loads"], &out["fuel_kg"]), (&json!(1), &json!(700.0)));
    }

    #[tokio::test]
    async fn nobody_goes_aboard_another_ship_in_danger() {
        for attacked in [false, true] {
            let mut client = MockClient::new();
            seed_clean(&mut client);
            let hull = json!({"ball_id": "77", "name": "Barge 1", "type_name": "Assembly", "distance": 500.0});
            client.set_default("list_nearby", json!({"objects": [hull]}));
            client.set_default("list_overview", json!({"objects": [hull]}));
            client.set_default("board_ship", json!({"settled": true}));
            let stranger = json!({"ball_id": "9", "type_name": "Reflex", "npc": false, "pilot_id": 5, "distance": 3000.0,
                "targeting_me": attacked, "attacking_me": attacked, "speed": 0.0});
            client.set_default("list_ships", json!({"ships": if attacked { vec![stranger] } else { vec![] }}));
            let opts = fast_opts();
            let mut ctx = ExecContext::new(0.0, &opts);
            let aboard = execute_board_ship(&mut client, &Target::ByBallId("77".into()), false, &mut ctx).await;
            let ordered = client.history().iter().any(|call| call.command == "board_ship");
            assert_eq!((aboard.is_ok(), ordered), (!attacked, !attacked), "{aboard:?}");
        }
    }

    #[tokio::test]
    async fn a_hull_beyond_boarding_range_is_approached_first() {
        for (distance, near) in [(2_300.0, true), (4_000.0, false)] {
            let mut client = MockClient::new();
            seed_clean(&mut client);
            let hull = json!({"ball_id": "77", "name": "Barge 1", "type_name": "Assembly", "distance": distance});
            client.set_default("list_nearby", json!({"objects": [hull]}));
            client.set_default("list_overview", json!({"objects": [hull]}));
            client.set_default("list_ships", json!({"ships": []}));
            client.set_default("board_ship", json!({"settled": true}));
            let opts = fast_opts();
            let mut ctx = ExecContext::new(0.0, &opts);
            let target = Target::ByBallId("77".into());
            let aboard = execute_board_ship(&mut client, &target, false, &mut ctx);
            // The mock's hull never comes closer, so an approach does not end by itself.
            let _ = tokio::time::timeout(std::time::Duration::from_millis(500), aboard).await;
            let ordered = client.history().iter().any(|call| call.command == "board_ship");
            assert_eq!(ordered, near, "{distance} m: {:?}", client.history());
        }
    }

    #[tokio::test]
    async fn board_ship_succeeds_as_noop_when_already_aboard_target_assembly() {
        let mut client = MockClient::new();
        seed_clean(&mut client);
        client.set_default(
            "get_ship_state",
            json!({
                "ball_id": "42",
                "ship_name": "Hauler 5",
                "ship_item_id": 5005,
                "position": [0.0, 0.0, 0.0],
                "speed": 0.0,
            }),
        );
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default("list_nearby", json!({"objects": []}));
        client.set_default("list_overview", json!({"objects": []}));

        let opts = fast_opts();
        let mut ctx = ExecContext::new(0.0, &opts);
        let by_name = Target::ByAssembly(gmind_mission::step::AssemblyTarget {
            assembly: "Hauler 5".into(),
            ship_item_id: None,
            max_distance: None,
        });
        let out = execute_board_ship(&mut client, &by_name, false, &mut ctx).await.unwrap();
        assert_eq!(out["already_aboard"], true);
        assert_eq!(out["skipped"], true);
        assert_eq!(out["target_name"], "Hauler 5");
        assert!(!client.history().iter().any(|c| c.command == "board_ship"));

        // Mismatched ship_item_id with the same name must not falsely match.
        let wrong_id = Target::ByAssembly(gmind_mission::step::AssemblyTarget {
            assembly: "Hauler 5".into(),
            ship_item_id: Some(9999),
            max_distance: None,
        });
        assert!(execute_board_ship(&mut client, &wrong_id, false, &mut ctx).await.is_err());
    }

    #[tokio::test]
    async fn board_ship_checks_leaving_hull_hatch_and_reports_cant_board_no_hatch() {
        let setup_target = |client: &mut MockClient| {
            seed_clean(client);
            let hull = json!({"ball_id": "77", "name": "Barge 1", "type_name": "Assembly", "distance": 500.0});
            client.set_default("list_nearby", json!({"objects": [hull]}));
            client.set_default("list_overview", json!({"objects": [hull]}));
            client.set_default("list_ships", json!({"ships": []}));
            client.set_default("board_ship", json!({"settled": true}));
        };
        let target = Target::ByBallId("77".into());
        let opts = fast_opts();

        // 1. Refused without a Hatch; no board_ship call is sent.
        let mut no_hatch = MockClient::new();
        setup_target(&mut no_hatch);
        no_hatch.set_default(
            "list_modules",
            json!({"modules": [{"module_id": 10, "type_name": "Command Pod"}]}),
        );
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = execute_board_ship(&mut no_hatch, &target, false, &mut ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("no Hatch")
                && err.contains("install_exterior Hatch")
                && err.contains("link_modules"),
            "unexpected error: {err}"
        );
        assert!(!no_hatch.history().iter().any(|c| c.command == "board_ship"));

        // 2. Refused with a Hatch that is not linked to a Command Pod; no board_ship call is sent.
        let mut unlinked = MockClient::new();
        setup_target(&mut unlinked);
        unlinked.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 10, "type_name": "Command Pod"},
                {"module_id": 20, "type_name": "Hatch"}
            ]}),
        );
        unlinked.set_default(
            "list_module_links",
            json!({"modules": [{"module_id": 10, "role": "free"}]}),
        );
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = execute_board_ship(&mut unlinked, &target, false, &mut ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("not linked")
                && err.contains("install_exterior Hatch")
                && err.contains("link_modules"),
            "unexpected error: {err}"
        );
        assert!(!unlinked.history().iter().any(|c| c.command == "board_ship"));

        // 3. Goes with a linked Hatch.
        let mut linked = MockClient::new();
        setup_target(&mut linked);
        linked.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 10, "type_name": "Command Pod"},
                {"module_id": 20, "type_name": "Hatch"}
            ]}),
        );
        linked.set_default(
            "list_module_links",
            json!({"modules": [{"module_id": 10, "role": "linked"}]}),
        );
        let mut ctx = ExecContext::new(0.0, &opts);
        let out = execute_board_ship(&mut linked, &target, false, &mut ctx).await.unwrap();
        assert!(out.get("hatch_note").is_none());
        assert!(linked.history().iter().any(|c| c.command == "board_ship"));

        // 4. Goes with allow_no_hatch: true even without a Hatch.
        let mut allowed = MockClient::new();
        setup_target(&mut allowed);
        allowed.set_default(
            "list_modules",
            json!({"modules": [{"module_id": 10, "type_name": "Command Pod"}]}),
        );
        let mut ctx = ExecContext::new(0.0, &opts);
        execute_board_ship(&mut allowed, &target, true, &mut ctx).await.unwrap();
        assert!(allowed.history().iter().any(|c| c.command == "board_ship"));

        // 5. Goes with a note when links are unknown.
        let mut unknown = MockClient::new();
        setup_target(&mut unknown);
        unknown.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 10, "type_name": "Command Pod"},
                {"module_id": 20, "type_name": "Hatch"}
            ]}),
        );
        unknown.push_error(
            "list_module_links",
            GameError::new(-32000, "game_error", "unavailable"),
        );
        let mut ctx = ExecContext::new(0.0, &opts);
        let out = execute_board_ship(&mut unknown, &target, false, &mut ctx).await.unwrap();
        assert!(out["hatch_note"].as_str().is_some_and(|s| !s.is_empty()), "got {out}");
        assert!(unknown.history().iter().any(|c| c.command == "board_ship"));

        // 6. Dry run says the same: refuses without Hatch, goes with a note when links are unknown.
        let dry_opts = RunOptions { dry_run: true, ..fast_opts() };
        let steps = parse_mission_str(r#"[{"do": "board_ship", "target": "77"}]"#).unwrap();
        let mut dry_no_hatch = MockClient::new();
        setup_target(&mut dry_no_hatch);
        dry_no_hatch.set_default(
            "list_modules",
            json!({"modules": [{"module_id": 10, "type_name": "Command Pod"}]}),
        );
        let dry_err = gmind_mission::runner::run_mission(&mut dry_no_hatch, &steps, &dry_opts)
            .await
            .unwrap_err()
            .to_string();
        assert!(dry_err.contains("no Hatch") && dry_err.contains("link_modules"), "got: {dry_err}");

        let mut dry_unknown = MockClient::new();
        setup_target(&mut dry_unknown);
        dry_unknown.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 10, "type_name": "Command Pod"},
                {"module_id": 20, "type_name": "Hatch"}
            ]}),
        );
        dry_unknown.push_error(
            "list_module_links",
            GameError::new(-32000, "game_error", "unavailable"),
        );
        let dry_report = gmind_mission::runner::run_mission(&mut dry_unknown, &steps, &dry_opts)
            .await
            .unwrap();
        assert!(
            dry_report.steps[0].detail["hatch_note"]
                .as_str()
                .is_some_and(|s| !s.is_empty()),
            "got: {:?}",
            dry_report.steps[0].detail
        );

        // A mission gives up at the first refusal: another try ends the same way.
        let mut flown = MockClient::new();
        setup_target(&mut flown);
        flown.set_default(
            "list_modules",
            json!({"modules": [{"module_id": 10, "type_name": "Command Pod"}]}),
        );
        let err = gmind_mission::runner::run_mission(&mut flown, &steps, &opts).await.unwrap_err().to_string();
        assert!(err.contains("no Hatch"), "got: {err}");
        assert!(!flown.history().iter().any(|c| c.command == "board_ship"));

        // 7. Target refused with CantBoardNoHatch is reported with the cure and not retried.
        let mut target_no_hatch = MockClient::new();
        setup_target(&mut target_no_hatch);
        target_no_hatch.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 10, "type_name": "Command Pod"},
                {"module_id": 20, "type_name": "Hatch"}
            ]}),
        );
        target_no_hatch.set_default(
            "list_module_links",
            json!({"modules": [{"module_id": 10, "role": "linked"}]}),
        );
        target_no_hatch.push_error(
            "board_ship",
            GameError::new(-32000, "refused", "CantBoardNoHatch"),
        );
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = execute_board_ship(&mut target_no_hatch, &target, false, &mut ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("CantBoardNoHatch")
                && err.contains("install_exterior Hatch")
                && err.contains("link_modules"),
            "unexpected error: {err}"
        );
        let board_calls = target_no_hatch
            .history()
            .iter()
            .filter(|c| c.command == "board_ship")
            .count();
        assert_eq!(board_calls, 1, "CantBoardNoHatch must not be retried");
    }

    #[tokio::test]
    async fn loot_that_does_not_fit_is_taken_once_there_is_room() {
        let mut client = MockClient::new();
        seed_clean(&mut client);
        let hold = json!({"container_id": 1, "capacity": 500.0, "free": 70.0, "dedicated": false});
        let junk = |id: u8, name| {
            json!({"item_id": id, "container_id": 1, "type_name": name, "quantity": 500.0, "volume": 20.0})
        };
        let junk = [junk(9, "Iron sulfide"), junk(8, "Serpentine")];
        client.set_default("list_cargo", json!({"containers": [hold], "items": junk}));
        let full = "Your cargo has 1.5 m3 free; the smallest unit here needs 10.0 m3";
        client.push_error("loot", GameError::new(-32000, "cargo_full", full));
        client.set_default("loot", json!({"taken": 1}));
        client.set_default("jettison", json!({"issued": true}));
        let opts = fast_opts();
        let mut ctx = ExecContext::new(0.0, &opts);
        loot_with_room(&mut client, "wreck", 60.0, &mut ctx).await.unwrap().unwrap();
        let orders: Vec<_> = client.history().iter().map(|call| &call.command[..]).collect();
        let orders: Vec<_> = orders.into_iter().filter(|name| ["loot", "jettison"].contains(name)).collect();
        assert_eq!(orders, ["loot", "jettison", "loot"]);
        let thrown = client.history().iter().find(|call| call.command == "jettison").unwrap();
        assert_eq!(thrown.arguments["item_ids"], json!([9]), "80 m3 are enough for one that does not fit");
    }

    #[tokio::test(start_paused = true)]
    async fn a_loot_that_may_fit_does_not_wait_for_a_throw_that_the_game_would_refuse() {
        let opts = fast_opts();
        for (throws, orders) in [(4, vec!["jettison", "loot"]), (5, vec!["loot"])] {
            let mut client = MockClient::new();
            seed_clean(&mut client);
            let hold = json!({"container_id": 1, "capacity": 500.0, "free": 10.0, "dedicated": false});
            let junk = json!({"item_id": 9, "container_id": 1, "type_name": "Debris", "quantity": 1.0, "volume": 60.0});
            client.set_default("list_cargo", json!({"containers": [hold], "items": [junk]}));
            client.set_default("jettison", json!({"issued": true}));
            client.set_default("loot", json!({"taken": 1}));
            let mut ctx = ExecContext::new(0.0, &opts);
            ctx.thrown = vec![Instant::now(); throws];
            loot_with_room(&mut client, "wreck", 20.0, &mut ctx).await.unwrap().unwrap();
            let given = client.history().iter().map(|call| &call.command[..]);
            let given: Vec<_> = given.filter(|name| ["loot", "jettison"].contains(name)).collect();
            assert_eq!(given, orders, "after {throws} throws");
        }
    }

    #[tokio::test]
    async fn a_loot_that_lacks_room_gets_three_times_what_it_needs() {
        let mut client = MockClient::new();
        seed_clean(&mut client);
        let hold = json!({"container_id": 1, "capacity": 500.0, "free": 10.0, "dedicated": false});
        let goods = [(1, "Serpentine"), (2, "Emergency Container"), (3, "Iron sulfide"), (4, "Debris")];
        let junk = goods.map(|(id, name)| json!({"item_id": id, "type_name": name, "quantity": 1.0, "volume": 20.0}));
        client.set_default("list_cargo", json!({"containers": [hold], "items": junk}));
        client.set_default("jettison", json!({"issued": true}));
        client.set_default("loot", json!({"taken": 1}));
        let opts = fast_opts();
        loot_with_room(&mut client, "wreck", 20.0, &mut ExecContext::new(0.0, &opts)).await.unwrap().unwrap();
        let thrown = client.history().iter().find(|call| call.command == "jettison").unwrap();
        assert_eq!(thrown.arguments["item_ids"], json!([2, 3, 1]));
    }

    #[tokio::test]
    async fn refuel_goes_on_with_the_next_stack_when_one_gives_less_than_asked() {
        let opts = fast_opts();
        for step in [true, false] {
            let mut client = MockClient::new();
            seed_clean(&mut client);
            client.set_default(
                "list_cargo",
                json!({"items": [
                    {"item_id": 1, "type_id": 98667, "type_name": "D-Fuel", "quantity": 554.9},
                    {"item_id": 2, "type_id": 98667, "type_name": "D-Fuel", "quantity": 147.0}
                ]}),
            );
            client.push_reply(
                "refuel",
                json!({"amount": 66.6, "loads": 2, "pending": false, "requested": 199}),
            );
            client.push_reply(
                "refuel",
                json!({"amount": 133.0, "loads": 1, "pending": false, "requested": 133}),
            );
            client.set_default(
                "refuel",
                json!({"amount": 0.03, "loads": 1, "pending": false, "requested": 1}),
            );
            let mut ctx = ExecContext::new(0.0, &opts);
            let ctx = step.then_some(&mut ctx);
            execute_refuel(&mut client, FuelWanted::default(), &opts, ctx).await.unwrap();
            let calls = client.history().iter().filter(|c| c.command == "refuel");
            let stacks: Vec<&Value> = calls.map(|c| &c.arguments["item_id"]).collect();
            assert_eq!(stacks[..2], [&json!(1), &json!(2)]);
            assert!(stacks[2..].iter().all(|&id| id == &json!(2)), "{stacks:?}");
        }
    }

    const PLACE: [f64; 3] = [500_000.0, 0.0, 0.0];

    /// A ship `distance_m` from a dock.
    fn ship_at_a_dock(distance_m: f64, dock: Dock) -> CrecheGame {
        let ship = LeapGame::new([PLACE[0], 0.0, -distance_m], PLACE, 60.0);
        CrecheGame::new(ship, vec![dock])
    }

    #[tokio::test(start_paused = true)]
    async fn a_dock_step_takes_the_hold_once_docked_and_undocks_unless_it_stays() {
        let opts = RunOptions::default();
        let target = Target::ByBallId("dock-1".into());
        for stay in [false, true] {
            // Left to itself, the game does not get the ship docked here.
            let mut game = ship_at_a_dock(1_000.0, Dock {
                id: "dock-1",
                place: PLACE,
                lane: "quay",
                ready: [1, 1],
                closes: |pair| pair.is_some(),
                hold: vec!["Thermal Salve", "Gravity Sensor"],
            });
            let mut ctx = ExecContext::new(0.0, &opts);
            let out = execute_dock(
                &mut game,
                &target,
                DockOptions { take: true, stay, ..DockOptions::default() },
                &mut ctx,
            )
            .await
            .unwrap();
            assert_eq!(game.taken, ["Thermal Salve", "Gravity Sensor"]);
            assert_eq!(out["taken"]["left"], json!([]));
            assert_eq!((game.asked.len(), game.is_docked()), (1, stay));
            assert!(game.ship.time_s < 60.0, "{} s", game.ship.time_s);

            // The next flight undocks the ship first.
            let away = [PLACE[0] + 2_000.0, 0.0, 0.0];
            gmind_mission::exec::nav::travel_point_multihop(&mut game, away, 100.0, &mut ctx).await.unwrap();
            assert!(norm(sub(game.ship.position, away)) < 200.0);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn an_undock_step_leaves_a_ship_that_is_not_docked_as_it_is() {
        let opts = RunOptions::default();
        let dock = Dock { id: "dock-1", place: PLACE, lane: "quay", ready: [1, 1], closes: |_| true, hold: vec![] };
        let mut game = ship_at_a_dock(1_000.0, dock);
        for docked in [false, true] {
            if docked {
                let mut ctx = ExecContext::new(0.0, &opts);
                execute_dock(
                    &mut game,
                    &Target::ByBallId("dock-1".into()),
                    DockOptions { stay: true, ..DockOptions::default() },
                    &mut ctx,
                )
                .await
                .unwrap();
            }
            assert_eq!(game.is_docked(), docked);
            let undock = gmind_mission::step::Step::Undock {};
            Box::pin(gmind_mission::runner::execute_step(&mut game, &undock, 0.0, &opts)).await.unwrap();
            assert!(!game.is_docked());
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_docking_begins_near_enough_also_when_the_last_flight_ends_at_once() {
        let opts = RunOptions::default();
        for distance_m in [1_000.0, 200.0, 60.0] {
            let mut game = ship_at_a_dock(distance_m, quay(|_| true));
            game.stops_in_reach = true;
            let mut ctx = ExecContext::new(0.0, &opts);
            execute_dock(
                &mut game,
                &Target::ByBallId("dock-1".into()),
                DockOptions { stay: true, ..DockOptions::default() },
                &mut ctx,
            )
            .await
            .unwrap();
            assert_eq!((game.is_docked(), game.asked.len()), (true, 1), "from {distance_m} m");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_docking_flies_also_after_a_failed_call_left_the_ship_in_docking_mode() {
        let opts = RunOptions::default();
        let mut game = ship_at_a_dock(200.0, quay(|pair| pair.is_none()));
        game.call("dock", json!({"ball_id": "dock-1", "ship_port": [7, 0], "target_port": ["dock-1", 0]})).await.unwrap();
        tokio::time::sleep(Duration::from_secs(30)).await;
        assert_eq!(game.call("get_dock_status", json!({})).await.unwrap()["docking_mode"], true);
        let mut ctx = ExecContext::new(0.0, &opts);
        execute_dock(
            &mut game,
            &Target::ByBallId("dock-1".into()),
            DockOptions { stay: true, ..DockOptions::default() },
            &mut ctx,
        )
        .await
        .unwrap();
        assert!(game.is_docked());
    }

    #[tokio::test(start_paused = true)]
    async fn a_dock_step_with_named_ports_docks_only_that_pair_and_refuses_unready_with_ready_list() {
        let dir = tempfile::tempdir().unwrap();
        let log_path = dir.path().join("pinned_dock.ndjson");
        let sink = gmind_mission::telemetry::LogSink::spawn(&log_path, "test").unwrap();
        let opts = RunOptions { log: Some(sink.clone()), ..RunOptions::default() };
        let dock_step = |ship_port: [u64; 2], target_port: [u64; 2]| {
            Step::Flight(gmind_mission::step::FlightTo::Dock {
                target: Target::ByBallId("assembly-1".into()),
                take: false,
                stay: true,
                connect: true,
                ship_port: Some(ship_port),
                target_port: Some(target_port),
            })
        };

        // 1. Named ready pair in the connect lane docks only with that exact pair.
        let mut game_ok = ship_at_a_dock(100.0, Dock {
            id: "assembly-1",
            place: PLACE,
            lane: "connect",
            ready: [3, 2],
            closes: |pair| pair == Some([2, 1]),
            hold: vec![],
        });
        game_ok.extra_dock_lane = true;
        game_ok.target_section_id = Some(2001);
        let step_ok = dock_step([7, 2], [2001, 1]);
        let out = Box::pin(gmind_mission::runner::execute_step(&mut game_ok, &step_ok, 0.0, &opts))
            .await
            .unwrap();
        assert!(game_ok.is_docked());
        let asked_ok: Vec<_> = game_ok.asked.iter().map(|(_, p)| *p).collect();
        assert_eq!(asked_ok, vec![Some([2, 1])], "must pin only the named port pair");
        assert_eq!(out["ship_port"], json!([7, 2]));
        assert_eq!(out["target_port"], json!([2001, 1]));

        // 2. Named offline port refuses before calling dock and lists ready ports + logs lanes.
        let mut game_offline = ship_at_a_dock(100.0, Dock {
            id: "assembly-1",
            place: PLACE,
            lane: "connect",
            ready: [3, 2],
            closes: |_| true,
            hold: vec![],
        });
        game_offline.extra_dock_lane = true;
        game_offline.target_section_id = Some(2001);
        let step_offline = dock_step([7, 9], [2001, 0]);
        let err_offline = Box::pin(gmind_mission::runner::execute_step(
            &mut game_offline,
            &step_offline,
            0.0,
            &opts,
        ))
        .await
        .unwrap_err()
        .to_string();
        assert!(!game_offline.is_docked() && game_offline.asked.is_empty(), "must not call dock");
        assert!(
            err_offline.contains("ship_port [7, 9] is offline")
                && err_offline.contains("[7, 2] (up)")
                && err_offline.contains("[2001, 1] (up)"),
            "{err_offline}"
        );

        // 3. Ready pair in a non-connect lane is refused when connect=true without calling dock.
        let mut game_lane = ship_at_a_dock(100.0, Dock {
            id: "assembly-1",
            place: PLACE,
            lane: "connect",
            ready: [2, 2],
            closes: |_| true,
            hold: vec![],
        });
        game_lane.extra_dock_lane = true;
        game_lane.target_section_id = Some(2001);
        let step_lane = dock_step([7, 99], [2001, 99]);
        let err_lane = Box::pin(gmind_mission::runner::execute_step(
            &mut game_lane,
            &step_lane,
            0.0,
            &opts,
        ))
        .await
        .unwrap_err()
        .to_string();
        assert!(!game_lane.is_docked() && game_lane.asked.is_empty(), "must not call dock");
        assert!(
            err_lane.contains("not in a connect lane")
                && err_lane.contains("[7, 0] (up)")
                && err_lane.contains("[2001, 0] (up)"),
            "{err_lane}"
        );

        // 4. Game PortPairBlocked on the named pair refuses immediately with ready ports and never
        // falls back to another ready pair or unnamed dock.
        let mut game_blocked = ship_at_a_dock(100.0, Dock {
            id: "assembly-1",
            place: PLACE,
            lane: "connect",
            ready: [3, 2],
            closes: |_| true,
            hold: vec![],
        });
        game_blocked.extra_dock_lane = true;
        game_blocked.target_section_id = Some(2001);
        game_blocked.dock_refusal = Some(|pair| {
            (pair == Some([2, 1])).then_some("PortPairBlocked: geometry overlaps")
        });
        let err_blocked = Box::pin(gmind_mission::runner::execute_step(
            &mut game_blocked,
            &step_ok,
            0.0,
            &opts,
        ))
        .await
        .unwrap_err()
        .to_string();
        assert!(!game_blocked.is_docked());
        let asked_blocked: Vec<_> = game_blocked.asked.iter().map(|(_, p)| *p).collect();
        assert_eq!(asked_blocked, vec![Some([2, 1])], "must not fall back to other pairs");
        assert!(
            err_blocked.contains("PortPairBlocked: geometry overlaps")
                && err_blocked.contains("ready ports:")
                && err_blocked.contains("[7, 0] (up)"),
            "{err_blocked}"
        );

        sink.flush();
        let log_text = std::fs::read_to_string(&log_path).unwrap();
        assert!(
            log_text.contains("\"name\":\"dock_pair_refused\"") && log_text.contains("\"lanes\""),
            "must log structured dock_pair_refused with lanes: {log_text}"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_docking_tries_other_ports_when_the_ship_hangs_in_front_of_one() {
        let opts = RunOptions::default();
        for (closes, asked) in [
            ((|pair| pair.is_none()) as fn(Option<[u64; 2]>) -> bool, vec![None]),
            (|pair| pair == Some([0, 1]), vec![None, Some([0, 0]), Some([1, 1]), Some([0, 1])]),
            (|_| false, vec![None, Some([0, 0]), Some([1, 1]), Some([0, 1])]),
        ] {
            let mut game = ship_at_a_dock(100.0, Dock {
                id: "assembly-1",
                place: PLACE,
                lane: "connect",
                ready: [2, 2],
                closes,
                hold: vec![],
            });
            let mut ctx = ExecContext::new(0.0, &opts);
            let docking = dock_at(&mut game, "assembly-1", false, &mut ctx).await.unwrap();
            let pairs: Vec<_> = game.asked.iter().map(|(_, pair)| *pair).collect();
            assert_eq!((pairs, docking.is_ok()), (asked, game.is_docked()));
            // A try that hangs is over as soon as the game says so.
            let tries = game.asked.windows(2).map(|t| t[1].0 - t[0].0);
            assert!(tries.clone().all(|s| s < 26.0), "{:?} s", tries.collect::<Vec<_>>());
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_docking_for_a_merge_takes_only_connectors() {
        let port = |section: u64, n: u64, mark: &str| json!({"port": [section, n], "mark": mark});
        let ports = json!({"lanes": [
            {"kind": "connect", "ship_ports": [port(1, 2, "ready"), port(1, 3, "blocked")],
             "target_ports": [port(8, 1, "ready"), port(8, 2, "ready")]},
            {"kind": "dock", "ship_ports": [port(2, 0, "ready")], "target_ports": [port(9, 0, "ready")]},
        ]});
        let ask = |connect: bool, asked: usize| {
            ports_to_ask(ready_pairs(&ports, connect), asked).map(|(_, target)| target)
        };
        assert_eq!((0..4).map(|n| ask(true, n)).collect::<Vec<_>>(), [None, Some(json!([8, 1])), Some(json!([8, 2])), None]);
        assert_eq!(ask(false, 1), Some(json!([9, 0])));
        assert!(is_docking_module(&ports, &json!({"target_port": [9, 0]})));
        assert!(!is_docking_module(&ports, &json!({"target_port": [8, 2]})) && !is_docking_module(&ports, &json!({})));

        // The connector that faces away from the ship's others comes first, one between them last, and every pair is
        // still there. For a docking without a merge the game's order stays.
        let at = |n: u64, facing: &str, position: [f64; 3]| {
            json!({"port": [1, n], "mark": "ready", "facing": facing, "position": position})
        };
        let ship_ports = [
            at(0, "y+", [0.0, 0.0, -9.0]),
            at(1, "up", [0.0, 2.0, 0.0]),
            at(2, "x-", [-14.0, 0.0, 0.0]),
            at(3, "down", [2.0, -4.0, 9.0]),
        ];
        let ports = json!({"lanes": [
            {"kind": "connect", "ship_ports": ship_ports, "target_ports": [port(8, 1, "ready"), port(8, 2, "ready")]},
        ]});
        let order = |connect: bool| -> Vec<u64> {
            ready_pairs(&ports, connect).iter().map(|(ship_port, _)| ship_port[1].as_u64().unwrap()).collect()
        };
        assert_eq!(order(true), [2, 3, 1, 0, 2, 3, 1, 0]);
        assert_eq!(order(false), [0, 0, 1, 1, 2, 2, 3, 3]);
        let mut pairs = ready_pairs(&ports, true);
        pairs.sort_by_key(|pair| format!("{pair:?}"));
        pairs.dedup();
        assert_eq!(pairs.len(), 8);

        let opts = RunOptions::default();
        for (lane, asked) in [("connect", 1), ("dock", 0)] {
            let dock = Dock { id: "assembly-1", place: PLACE, lane, ready: [1, 1], closes: |_| true, hold: vec![] };
            let mut game = ship_at_a_dock(100.0, dock);
            let mut ctx = ExecContext::new(0.0, &opts);
            let docking = dock_at(&mut game, "assembly-1", true, &mut ctx).await.unwrap();
            assert_eq!((docking.is_ok(), game.is_docked(), game.asked.len()), (asked == 1, asked == 1, asked), "{lane}");
        }

        // Case 1 (#99 proof): one ready connector pair that the game refuses + a free Docking
        // Module: given up immediately after trying the named pair, returning that pair's own
        // refusal (not "chose a Docking Module"), logging dock_pair_refused, and sending zero
        // unnamed dock orders.
        let dir = tempfile::tempdir().unwrap();
        let log_path = dir.path().join("dock_refused.ndjson");
        let sink = gmind_mission::telemetry::LogSink::spawn(&log_path, "test").unwrap();
        let log_opts = RunOptions { log: Some(sink.clone()), ..RunOptions::default() };
        let dock_one = Dock { id: "assembly-1", place: PLACE, lane: "connect", ready: [1, 1], closes: |_| true, hold: vec![] };
        let mut game_one = ship_at_a_dock(100.0, dock_one);
        game_one.extra_dock_lane = true;
        game_one.dock_refusal = Some(|_| Some("PortPairBlocked: connector face obstructed"));
        let mut ctx_one = ExecContext::new(0.0, &log_opts);
        let res_one = dock_at(&mut game_one, "assembly-1", true, &mut ctx_one).await.unwrap();
        let err_one = res_one.expect_err("single refused connector pair must give up");
        assert!(
            err_one.contains("PortPairBlocked: connector face obstructed"),
            "must report the named pair's own refusal: {err_one}"
        );
        assert!(
            !err_one.contains("Docking Module"),
            "must never fall back to unnamed Docking Module: {err_one}"
        );
        let asked_one: Vec<_> = game_one.asked.iter().map(|(_, p)| *p).collect();
        assert_eq!(asked_one, vec![Some([0, 0])], "must try only the single named connector pair");
        sink.flush();
        let log_text = std::fs::read_to_string(&log_path).unwrap();
        assert!(
            log_text.contains("\"name\":\"dock_pair_refused\"")
                && log_text.contains("PortPairBlocked: connector face obstructed"),
            "must log dock_pair_refused with pair refusal: {log_text}"
        );

        // Case 2 (#99 proof): two ready connector pairs + a free Docking Module, first refused:
        // moves straight to the second named pair and docks without any unnamed dock order.
        let dock_two = Dock { id: "assembly-1", place: PLACE, lane: "connect", ready: [1, 2], closes: |_| true, hold: vec![] };
        let mut game_two = ship_at_a_dock(100.0, dock_two);
        game_two.extra_dock_lane = true;
        game_two.dock_refusal = Some(|pair| (pair == Some([0, 0])).then_some("PortPairBlocked: first pair blocked"));
        let mut ctx_two = ExecContext::new(0.0, &opts);
        let res_two = dock_at(&mut game_two, "assembly-1", true, &mut ctx_two).await.unwrap();
        assert!(res_two.is_ok() && game_two.is_docked(), "must dock on second connector pair: {res_two:?}");
        let asked_two: Vec<_> = game_two.asked.iter().map(|(_, p)| *p).collect();
        assert_eq!(
            asked_two,
            vec![Some([0, 0]), Some([0, 1])],
            "must try first named pair then second named pair, never unnamed"
        );
        // Immediate PortPairBlocked refusal does not trigger a second approach flight.
        assert_eq!(game_two.ship.flown_from.len(), 1, "immediate pair refusal must not re-fly");

        // Case 3 (#99 review): ready [2, 5] where only ship connector 1 fits (approach ends for
        // ship connector 0): interleaved ready_pairs switches to ship connector 1 on try 2 instead
        // of burning all 4 tries on ship connector 0.
        let dock_second = Dock {
            id: "assembly-1",
            place: PLACE,
            lane: "connect",
            ready: [2, 5],
            closes: |pair| pair.is_none_or(|p| p[0] == 1),
            hold: vec![],
        };
        let mut game_second = ship_at_a_dock(100.0, dock_second);
        game_second.extra_dock_lane = true;
        let mut ctx_second = ExecContext::new(0.0, &opts);
        let res_second = dock_at(&mut game_second, "assembly-1", true, &mut ctx_second).await.unwrap();
        assert!(res_second.is_ok() && game_second.is_docked(), "must dock via second ship connector: {res_second:?}");
        let asked_second: Vec<_> = game_second.asked.iter().map(|(_, p)| *p).collect();
        assert_eq!(asked_second, vec![Some([0, 0]), Some([1, 1])]);

        // Case 4 (#99 review): ready [2, 5] where 7 pairs immediately return PortPairBlocked before
        // pair [1, 4] fits: probes through all 7 immediate refusals without extra flights or
        // burning DOCK_TRIES, and docks on pair [1, 4].
        let dock_many = Dock {
            id: "assembly-1",
            place: PLACE,
            lane: "connect",
            ready: [2, 5],
            closes: |_| true,
            hold: vec![],
        };
        let mut game_many = ship_at_a_dock(100.0, dock_many);
        game_many.extra_dock_lane = true;
        game_many.dock_refusal = Some(|pair| {
            (pair != Some([1, 4])).then_some("PortPairBlocked: hulls would overlap")
        });
        let mut ctx_many = ExecContext::new(0.0, &opts);
        let res_many = dock_at(&mut game_many, "assembly-1", true, &mut ctx_many).await.unwrap();
        assert!(res_many.is_ok() && game_many.is_docked(), "must probe past 7 PortPairBlocked pairs: {res_many:?}");
        assert_eq!(game_many.ship.flown_from.len(), 1, "must probe all immediate refusals in 1 flight");
        assert_eq!(game_many.asked.len(), 8, "expected 7 refused pairs + 1 accepted pair: {:?}", game_many.asked);
        assert!(game_many.asked.iter().all(|(_, p)| p.is_some()), "never send unnamed dock order");
    }

    #[tokio::test(start_paused = true)]
    async fn only_a_docking_for_a_merge_asks_for_the_sections() {
        let opts = RunOptions::default();
        let mut asked = Vec::new();
        for connect in [false, true] {
            let dock = Dock { id: "assembly-1", place: PLACE, lane: "connect", ready: [1, 1], closes: |_| true, hold: vec![] };
            let mut game = ship_at_a_dock(100.0, dock);
            let mut ctx = ExecContext::new(0.0, &opts);
            assert!(dock_at(&mut game, "assembly-1", connect, &mut ctx).await.unwrap().is_ok());
            asked.push(game.ship.calls.get("list_sections").copied().unwrap_or(0));
        }
        // What the guard asks on the way is the same for both.
        assert_eq!(asked[1], asked[0] + 1);
    }

    fn quay(closes: fn(Option<[u64; 2]>) -> bool) -> Dock {
        Dock { id: "dock-1", place: PLACE, lane: "quay", ready: [1, 1], closes, hold: vec![] }
    }

    #[tokio::test(start_paused = true)]
    async fn a_docking_at_named_ports_begins_from_the_clear_distance() {
        let opts = RunOptions::default();
        // From where an approach ends it goes straight out, without a flight. From 6 m it first flies clear, and after a
        // try that hangs 5 m off it does so before the next one.
        for (distance_m, hangs, tries) in [(65.0, 0, 1), (6.0, 0, 1), (65.0, 1, 2)] {
            let mut game = ship_at_a_dock(distance_m, quay(|_| true));
            game.target_section_id = Some(2001);
            game.hangs = hangs;
            let mut ctx = ExecContext::new(0.0, &opts);
            let pinned = Some(([7, 0], [2001, 0]));
            let docking = dock_at_ports(&mut game, "dock-1", false, pinned, &mut ctx).await.unwrap();
            assert_eq!((docking, game.is_docked(), game.asked.len()), (Ok(()), true, tries), "from {distance_m} m");
            let flies = usize::from(distance_m < 60.0 || hangs > 0);
            assert_eq!(game.ship.flown_from.len(), flies, "from {distance_m} m");
            if flies > 0 {
                let off = sub(game.ship.position, PLACE);
                // The target's port faces up.
                assert!(norm(off) > 60.0 && off[1] > 50.0, "{off:?}");
            }
            if hangs > 0 {
                let gave_up_s = game.ship.flown_from[0].0 - game.asked[0].0;
                assert!(gave_up_s < 15.0, "{gave_up_s} s");
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_that_the_magnet_let_go_of_flies_in_again_at_once() {
        let mut game = ship_at_a_dock(100.0, quay(|_| true));
        game.lets_go = 1;
        let docking = dock_at(&mut game, "dock-1", false, &mut ExecContext::new(0.0, &RunOptions::default())).await.unwrap();
        assert_eq!((docking.is_ok(), game.is_docked(), game.asked.len()), (true, true, 2));
        assert!(game.asked[1].0 - game.asked[0].0 < 25.0, "{:?}", game.asked);
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_that_the_magnet_lost_while_moving_stops_and_docks_on_the_second_try_without_leaving() {
        let mut game = ship_at_a_dock(100.0, quay(|_| true));
        game.lets_go = 1;
        game.slips_velocity = Some([10.0, 0.0, 0.0]);
        let opts = RunOptions::default();
        let docking = dock_at(&mut game, "dock-1", false, &mut ExecContext::new(0.0, &opts)).await.unwrap();
        assert_eq!((docking.is_ok(), game.is_docked(), game.asked.len()), (true, true, 2));
        assert_eq!(game.asked[0].1, game.asked[1].1, "must retry with the same ports");
        assert_eq!(game.ship.flown_from.len(), 1, "must not fly away for a new run-in");
        assert!(game.ship.stops >= 1, "must stop the moving ship before retrying");
    }

    #[tokio::test(start_paused = true)]
    async fn a_multi_section_hull_docks_with_the_port_hull_reaches_past_least() {
        let dock = Dock {
            id: "dock-1",
            place: PLACE,
            lane: "dock",
            ready: [2, 1],
            closes: |pair| pair == Some([1, 0]),
            hold: vec![],
        };
        let mut game = ship_at_a_dock(100.0, dock);
        game.ship_ports = Some(vec![
            json!({"port": [7, 0], "mark": "ready", "facing": "x+", "position": [0.0, 0.0, 0.0]}),
            json!({"port": [7, 1], "mark": "ready", "facing": "y-", "position": [0.0, 0.0, -20.0]}),
            json!({"port": [9, 0], "mark": "offline", "facing": "x-", "position": [24.0, 0.0, 0.0]}),
        ]);
        let opts = RunOptions::default();
        let docking = dock_at(&mut game, "dock-1", false, &mut ExecContext::new(0.0, &opts)).await.unwrap();
        assert_eq!((docking.is_ok(), game.is_docked()), (true, true));
        let asked: Vec<_> = game.asked.iter().map(|(_, p)| *p).collect();
        assert_eq!(asked, vec![Some([1, 0])], "must pick the clear port first");
    }

    #[tokio::test(start_paused = true)]
    async fn stopped_short_at_one_port_a_docking_tries_the_next_free_port() {
        let dock = Dock {
            id: "dock-1",
            place: PLACE,
            lane: "dock",
            ready: [2, 4],
            closes: |pair| pair.is_some_and(|p| p[0] == 1),
            hold: vec![],
        };
        let mut game = ship_at_a_dock(100.0, dock);
        game.ship_ports = Some(vec![
            json!({"port": [7, 0], "mark": "ready", "facing": "x+", "position": [0.0, 0.0, 0.0]}),
            json!({"port": [7, 1], "mark": "ready", "facing": "x-", "position": [0.0, 0.0, 0.0]}),
            json!({"port": [9, 0], "mark": "offline", "facing": "x-", "position": [3.2, 0.0, 0.0]}),
            json!({"port": [10, 0], "mark": "offline", "facing": "x+", "position": [-24.0, 0.0, 0.0]}),
        ]);
        let opts = RunOptions::default();
        let docking = dock_at(&mut game, "dock-1", false, &mut ExecContext::new(0.0, &opts)).await.unwrap();
        assert_eq!((docking.is_ok(), game.is_docked()), (true, true));
        let asked: Vec<_> = game.asked.iter().map(|(_, p)| *p).collect();
        assert_eq!(asked, vec![Some([0, 0]), Some([1, 1])], "must switch ship port on next try even with multiple target ports");

        // Equal measured overhang on both ship ports with 4 target ports: still interleaves
        // across ship ports so s1 is tried before exhausting all 4 target ports on s0.
        let equal_dock = Dock {
            id: "dock-1",
            place: PLACE,
            lane: "dock",
            ready: [2, 4],
            closes: |pair| pair.is_some_and(|p| p[0] == 1),
            hold: vec![],
        };
        let mut equal_game = ship_at_a_dock(100.0, equal_dock);
        equal_game.ship_ports = Some(vec![
            json!({"port": [7, 0], "mark": "ready", "facing": "x+", "position": [0.0, 0.0, 0.0]}),
            json!({"port": [7, 1], "mark": "ready", "facing": "x-", "position": [0.0, 0.0, 0.0]}),
        ]);
        let docking = dock_at(&mut equal_game, "dock-1", false, &mut ExecContext::new(0.0, &opts)).await.unwrap();
        assert_eq!((docking.is_ok(), equal_game.is_docked()), (true, true));
        let asked_equal: Vec<_> = equal_game.asked.iter().map(|(_, p)| *p).collect();
        assert_eq!(asked_equal, vec![None, Some([0, 0]), Some([1, 1])]);
    }

    #[tokio::test(start_paused = true)]
    async fn a_multi_bay_tank_is_filled_to_to_kg_at_a_dock() {
        let mut outfit = Outfit::new(vec![]);
        outfit.fuel_docks = vec!["dock-1"];
        outfit.fuel_bay_kg = Some(499.0);
        outfit.fuel_capacity_kg = Some(1_497.0);
        let mut game = ship_at_a_dock(10.0, quay(|_| true)).with_outfit(outfit);
        game.ship.fuel_kg = 0.0;
        game.set_docked(Some(0));
        let opts = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);
        let out = execute_refuel(
            &mut game,
            FuelWanted { to_kg: Some(1_200.0), ..FuelWanted::default() },
            &opts,
            Some(&mut ctx),
        )
        .await
        .unwrap();
        assert_eq!(game.ship.calls.get("refuel_at_dock").copied().unwrap_or(0), 3);
        assert!(game.ship.fuel_kg >= 1_200.0, "fuel_kg={} out={out}", game.ship.fuel_kg);
    }

    #[tokio::test(start_paused = true)]
    async fn a_docking_that_the_flight_before_it_cancels_is_ordered_again_at_the_same_ports() {
        // For a merge at the only free connector, and at a quay.
        for (lane, connect) in [("connect", true), ("quay", false)] {
            let mut game = ship_at_a_dock(100.0, Dock { lane, ..quay(|_| true) });
            game.flight_cancels_docking = true;
            let opts = RunOptions::default();
            let docking = dock_at(&mut game, "dock-1", connect, &mut ExecContext::new(0.0, &opts)).await.unwrap();
            assert_eq!((docking, game.is_docked()), (Ok(()), true), "{lane}");
            assert_eq!((game.asked.len(), game.ship.flown_from.len()), (2, 1), "{lane}: one flight, the same order twice");
            assert_eq!(game.asked[0].1, game.asked[1].1);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_that_the_magnet_still_draws_in_is_waited_for() {
        let mut game = ship_at_a_dock(100.0, quay(|_| true));
        game.pulls_s = 3.0;
        let docking = dock_at(&mut game, "dock-1", false, &mut ExecContext::new(0.0, &RunOptions::default())).await.unwrap();
        assert_eq!((docking.is_ok(), game.is_docked(), game.asked.len()), (true, true, 1));
    }

    #[tokio::test(start_paused = true)]
    async fn a_docking_flies_in_again_after_a_flight_that_ended_too_far_out() {
        let opts = RunOptions::default();
        for (short_flights, docked) in [(1, true), (9, false)] {
            let mut game = ship_at_a_dock(1_000.0, quay(|_| true));
            game.short_flights = short_flights;
            let mut ctx = ExecContext::new(0.0, &opts);
            let docking = dock_at(&mut game, "dock-1", false, &mut ctx).await.unwrap();
            assert_eq!((game.is_docked(), docking.is_ok()), (docked, docked));
            assert_eq!(game.asked.len(), usize::from(docked));
            let why = docking.err().unwrap_or_default();
            assert!(docked || why.contains("Get within 250 m"), "{why}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_docking_stops_when_asked_and_leaves_docking_mode() {
        let dir = tempfile::tempdir().unwrap();
        let control = dir.path().join("control.json");
        let opts = RunOptions { control_file: Some(control.clone()), ..RunOptions::default() };
        let mut game = ship_at_a_dock(100.0, quay(|_| false));
        let stop = move || gmind_mission::daemon::write_stop_request(&control, "test").map(drop).unwrap();
        game.ship.then = Some((15.0, Box::new(stop)));
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = dock_at(&mut game, "dock-1", false, &mut ctx).await.unwrap_err();
        assert!(err.to_string().starts_with("docking stopped cleanly"), "{err}");
        assert_eq!(game.call("get_dock_status", json!({})).await.unwrap()["docking_mode"], json!(false));
    }

    #[tokio::test]
    async fn make_loot_room_jettisons_only_cheap_junk_above_floor() {
        let mut client = MockClient::new();
        client.set_default(
            "list_cargo",
            json!({
                "containers": [{"container_id": 1, "capacity": 500.0, "free": 10.0, "dedicated": false}],
                "items": [
                    {"item_id": "rare-1", "container_id": 1, "type_name": "Feral Data", "quantity": 5.0, "volume": 50.0},
                    {"item_id": "junk-1", "container_id": 1, "type_name": "Serpentine", "quantity": 5e2, "volume": 60.0},
                    {"item_id": "junk-0", "container_id": 1, "type_name": "Iron sulfide", "quantity": 3e2, "volume": 54.0},
                    {"item_id": "floor-1", "container_id": 1, "type_name": "Carbon", "quantity": 5000.0, "volume": 50.0}
                ]
            }),
        );
        client.set_default("jettison", json!({"ok": true}));

        let opts = fast_opts();
        let mut ctx = ExecContext::new(0.0, &opts);
        assert!(!make_loot_room(&mut client, 10.0, 200.0, false, &mut ctx).await.unwrap(), "10 m3 are free");
        let (one, both) = (json!(["junk-0"]), json!(["junk-0", "junk-1"]));
        for (needs_m3, frees_m3, thrown) in [(50.0, 50.0, &one), (50.0, 75.0, &both), (200.0, 200.0, &both)] {
            assert!(make_loot_room(&mut client, needs_m3, frees_m3, false, &mut ctx).await.unwrap());
            let call = client.history().iter().rfind(|c| c.command == "jettison").unwrap();
            assert_eq!(&call.arguments["item_ids"], thrown, "{frees_m3} m3 for one that needs {needs_m3}");
        }
    }

    #[tokio::test]
    async fn a_throw_takes_all_of_a_good_but_what_the_ship_keeps() {
        let stack = |id: &str, name: &str, kg: f64, m3: f64| {
            json!({"item_id": id, "container_id": 1, "type_name": name, "quantity": kg, "volume": m3})
        };
        let items = [
            stack("water-20", "Water", 20_000.0, 20.0),
            stack("water-12", "Water", 12_000.0, 12.0),
            stack("water-4", "Water", 4_000.0, 4.0),
            stack("organics-30", "Organics", 30_000.0, 27.0),
            stack("organics-15", "Organics", 15_000.0, 13.5),
            stack("organics-1", "Organics", 1_000.0, 0.9),
            stack("iron-70", "Nickel-iron", 70_000.0, 9.0),
            stack("iron-30", "Nickel-iron", 30_000.0, 4.0),
            stack("iron-10", "Nickel-iron", 10_000.0, 1.3),
        ];
        let mut client = MockClient::new();
        let holds = json!([{"container_id": 1, "capacity": 500.0, "free": 0.0, "dedicated": false}]);
        client.set_default("list_cargo", json!({"containers": holds, "items": items}));
        client.set_default("jettison", json!({"ok": true}));
        let opts = fast_opts();
        let mut ctx = ExecContext::new(0.0, &opts);
        // Of each good that it throws out goes all that may, though one stack would do.
        for (m3, last) in [(5.0, 2), (400.0, 4)] {
            assert!(make_loot_room(&mut client, m3, m3, false, &mut ctx).await.unwrap());
            let thrown = client.history().iter().rfind(|c| c.command == "jettison").unwrap();
            let goes = ["organics-15", "organics-1", "water-20", "iron-30"];
            assert_eq!(thrown.arguments["item_ids"], json!(goes[..last]), "{m3} m3");
        }
    }

    /// The names of what a ship with these goods throws out when it needs all the room that it can get, each good in two
    /// stacks of `kg`, a small one and a larger one.
    async fn thrown_out(goods: &[&str], kg: f64, overlay: Value, step: Value) -> Vec<String> {
        let mut client = MockClient::new();
        let stack = |id: usize, share: f64| {
            json!({"item_id": id, "container_id": 1, "type_name": goods[id / 2], "quantity": share * kg, "volume": share})
        };
        let items: Vec<_> = (0..2 * goods.len()).map(|id| stack(id, [0.25, 0.75][id % 2])).collect();
        let holds = json!([{"container_id": 1, "capacity": 500.0, "free": 0.0, "dedicated": false}]);
        client.set_default("list_cargo", json!({"containers": holds, "items": items}));
        client.set_default("jettison", json!({"ok": true}));
        let mut opts = fast_opts();
        std::sync::Arc::make_mut(&mut opts.overlay).keep = serde_json::from_value(overlay).unwrap();
        let mut ctx = ExecContext::new(0.0, &opts);
        ctx.keep.add(&serde_json::from_value(step).unwrap());
        make_loot_room(&mut client, 400.0, 400.0, false, &mut ctx).await.unwrap();
        let thrown = client.history().iter().rfind(|call| call.command == "jettison");
        let ids = thrown.and_then(|call| call.arguments["item_ids"].as_array()).into_iter().flatten();
        let ids = ids.map(|id| id.as_u64().unwrap() as usize);
        ids.map(|id| format!("{}{}", goods[id / 2], ["/4", ""][id % 2])).collect()
    }

    #[tokio::test]
    async fn metal_and_the_debris_that_gives_it_are_the_last_to_go() {
        let goods = [
            "Debris", "Copper", "Water", "Feldspar", "Olivine", "Silica", "Emergency Container", "Cargo Debris",
            "Nickel-iron", "Organics", "Carbon", "Pyroxene", "Serpentine", "Iron sulfide", "Feral Data", "D-Fuel",
        ];
        let order = [
            "Emergency Container", "Iron sulfide", "Silica", "Serpentine", "Olivine", "Pyroxene", "Feldspar", "Carbon",
            "Organics", "Water", "Nickel-iron", "Copper", "Debris", "Cargo Debris",
        ];
        let thrown = thrown_out(&goods, 1.0e9, json!({}), json!({})).await;
        // The larger stack of each goes first, and the smaller one as well where nothing has to stay.
        let kinds: Vec<_> = thrown.iter().filter(|name| !name.ends_with("/4")).cloned().collect();
        assert_eq!(kinds, order);
        let whole: Vec<_> = thrown.iter().filter_map(|name| name.strip_suffix("/4")).collect();
        assert_eq!(whole, ["Emergency Container", "Iron sulfide", "Serpentine", "Debris", "Cargo Debris"]);
    }

    #[tokio::test]
    async fn metal_makes_no_more_room_than_the_next_loots_need() {
        // One stack of the iron has to stay.
        let iron = ["iron", "iron too", "iron that stays"].map(|id| (id, "Nickel-iron", 6.0));
        // So many m3 are free. A loot needs 20, for which metal makes 30, and other goods as many as the ship would like.
        for (free_m3, to_free_m3, junk_m3, thrown) in [
            (19.0, 60.0, 0.0, &["iron", "iron too"][..]),
            (14.0, 60.0, 0.0, &["iron", "iron too", "debris"]),
            (14.0, 60.0, 5.0, &["junk", "iron", "iron too"]),
            (14.0, 60.0, 11.0, &["junk", "iron"]),
            (14.0, 60.0, 16.0, &["junk"]),
            (14.0, 60.0, 80.0, &["junk"]),
            (14.0, 20.0, 0.0, &["iron"]),
        ] {
            let junk = (junk_m3 > 0.0).then_some(("junk", "Iron sulfide", junk_m3));
            let stack = |(id, name, m3): (&str, &str, f64)| {
                json!({"item_id": id, "container_id": 1, "type_name": name, "quantity": 1.0e5, "volume": m3})
            };
            let items: Vec<_> = iron.into_iter().chain([("debris", "Debris", 6.0)]).chain(junk).map(stack).collect();
            let holds = json!([{"container_id": 1, "capacity": 200.0, "free": free_m3, "dedicated": false}]);
            let mut client = MockClient::new();
            client.set_default("list_cargo", json!({"containers": holds, "items": items}));
            client.set_default("jettison", json!({"ok": true}));
            let opts = fast_opts();
            let mut ctx = ExecContext::new(0.0, &opts);
            assert!(make_loot_room(&mut client, 20.0, to_free_m3, false, &mut ctx).await.unwrap());
            let order = client.history().iter().rfind(|call| call.command == "jettison").unwrap();
            assert_eq!(order.arguments["item_ids"], json!(thrown), "{free_m3} m3 free, {junk_m3} m3 of junk");
        }
    }

    #[tokio::test]
    async fn a_ship_throws_out_nothing_while_one_of_its_holds_has_room() {
        // The capacity of each container and how much of it is used. The last one takes only ore.
        let ore = (900.0, 0.0);
        for (holds, thrown) in [
            ([(349.8, 349.76), (12.3, 12.29), (12.3, 12.25), (349.8, 28.48), ore], None),
            ([(349.8, 28.48), (12.3, 12.29), (12.3, 12.25), (349.8, 349.76), ore], None),
            // From the one with more room, wherever it stands in the list.
            ([(349.8, 349.76), (12.3, 0.0), (12.3, 12.25), (349.8, 345.0), ore], Some(3)),
            ([(349.8, 345.0), (12.3, 0.0), (12.3, 12.25), (349.8, 349.76), ore], Some(0)),
        ] {
            let containers: Vec<_> = holds.iter().enumerate().map(|(id, (capacity, used))| {
                json!({"container_id": id, "capacity": capacity, "used": used, "free": capacity - used,
                    "dedicated": *capacity == ore.0})
            }).collect();
            // Each of them holds a stack that may go, or only the full one of the two large ones does.
            let full = holds.iter().position(|(_, used)| *used == 349.76).unwrap();
            for (all, thrown) in [(true, thrown), (false, thrown.map(|_| full))] {
                let stacks = (0..holds.len()).filter(|id| all || *id == full);
                let iron = |id| {
                    let kind = "Iron sulfide";
                    json!({"item_id": id, "container_id": id, "type_name": kind, "quantity": 1e3, "volume": 9.0})
                };
                let items: Vec<_> = stacks.map(iron).collect();
                let mut client = MockClient::new();
                client.set_default("list_cargo", json!({"containers": containers, "items": items}));
                client.set_default("jettison", json!({"ok": true}));
                let opts = fast_opts();
                let mut ctx = ExecContext::new(0.0, &opts);
                let has_thrown = make_loot_room(&mut client, 20.0, 60.0, false, &mut ctx).await.unwrap();
                let order = client.history().iter().rfind(|call| call.command == "jettison");
                let ids = order.map(|call| call.arguments["item_ids"].clone());
                assert_eq!((has_thrown, ids), (thrown.is_some(), thrown.map(|id| json!([id]))), "{holds:?}, all: {all}");
            }
        }
    }

    #[tokio::test]
    async fn a_ship_keeps_what_its_overlay_and_its_step_name() {
        let goods = ["Iron sulfide", "Olivine", "Nickel-iron", "Debris"];
        for (overlay, step, kg, thrown) in [
            // Of 100 t only the smaller stack of Olivine, and none of 80 t of metal, may go.
            (json!({}), json!({}), 1.0e5, vec!["Iron sulfide", "Iron sulfide/4", "Olivine/4", "Debris", "Debris/4"]),
            (json!({"Iron sulfide": 3e4}), json!({}), 1.0e5, vec!["Iron sulfide/4", "Olivine/4", "Debris", "Debris/4"]),
            (json!({}), json!({"Iron sulfide": 3e4}), 1.0e5, vec!["Iron sulfide/4", "Olivine/4", "Debris", "Debris/4"]),
            // The larger amount of the two holds, and never less than any ship keeps.
            (json!({"Iron sulfide": 3e4}), json!({"Iron sulfide": 9e4}), 1.0e5, vec!["Olivine/4", "Debris", "Debris/4"]),
            (json!({"Iron sulfide": 9e4}), json!({"Iron sulfide": 3e4}), 1.0e5, vec!["Olivine/4", "Debris", "Debris/4"]),
            (json!({"Olivine": 1.0}), json!({"Debris": 1e9}), 1.0e5, vec!["Iron sulfide", "Iron sulfide/4", "Olivine/4"]),
            (json!({"Iron sulfide": 1e9, "Olivine": 1e9}), json!({"Nickel-iron": 1e9, "Debris": 1e9}), 1.0e8, vec![]),
        ] {
            let told = format!("{overlay} and {step}");
            assert_eq!(thrown_out(&goods, kg, overlay, step).await, thrown, "{told}");
        }
    }

    #[test]
    fn only_goods_that_a_ship_throws_out_can_be_kept() {
        for (keep, why) in [
            (json!({"Nickel iron": 9e4}), "names \"Nickel iron\", which no ship throws out. It takes these goods: "),
            (json!({"Feral Data": 1}), "which no ship throws out"),
            (json!({"Debris": -1}), "`keep` says -1 of \"Debris\": give an amount, such as 5000"),
        ] {
            let error = serde_json::from_value::<Keep>(keep).unwrap_err().to_string();
            assert!(error.contains(why), "{error}");
        }
    }

    #[tokio::test]
    async fn refuel_treats_followup_custom_notify_after_pending_load_as_full() {
        let mut client = MockClient::new();
        client.set_default(
            "get_vitals",
            json!({"fuel": 1468.0, "fuel_capacity": 1498.4}),
        );
        client.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 1000000000001u64, "type_id": 98667, "type_name": "D-Fuel", "quantity": 30.0}]}),
        );
        client.push_reply(
            "refuel",
            json!({"issued": true, "loads": 1, "pending": true, "requested": 30}),
        );
        client.push_error(
            "refuel",
            gmind_client::GameError::new(
                -32000,
                "game_error",
                "The game refused it (CustomNotify); the same call fails again until the situation changes",
            ),
        );

        let opts = fast_opts();
        let out = execute_refuel(&mut client, FuelWanted::default(), &opts, None)
            .await
            .expect("follow-up CustomNotify after a successful refuel load must stop cleanly");
        assert_eq!(out["loads"], json!(1));
        assert_eq!(
            client.history().iter().filter(|c| c.command == "refuel").count(),
            2
        );
    }

    #[tokio::test]
    async fn refuel_skips_zero_load_incompatible_stack_and_never_spins() {
        // Case 1: first stack (Field Fuel) returns loads=0; skips it and loads second stack (D-Fuel).
        let mut client = MockClient::new();
        client.set_default("get_vitals", json!({"fuel": 1082.0, "fuel_capacity": 1400.0}));
        client.set_default(
            "list_cargo",
            json!({
                "items": [
                    {"item_id": 1000000000010u64, "type_id": 99001, "type_name": "Field Fuel", "is_fuel": true, "quantity": 500.0},
                    {"item_id": 1000000000011u64, "type_id": 98667, "type_name": "D-Fuel", "is_fuel": true, "quantity": 400.0}
                ]
            }),
        );
        // Even if D-Fuel is tried first and returns loads=0 (e.g. bay holds Field Fuel),
        // it must try the next stack (Field Fuel) instead of looping on the first stack!
        client.push_reply(
            "refuel",
            json!({"amount": 0.0, "loads": 0, "pending": false, "requested": 0}),
        );
        client.push_reply(
            "refuel",
            json!({"amount": 318.0, "loads": 1, "pending": false, "requested": 318}),
        );
        client.set_default(
            "refuel",
            json!({"amount": 0.0, "loads": 0, "pending": false, "requested": 0}),
        );

        let opts = fast_opts();
        let up_to = FuelWanted { to_kg: Some(1400.0), ..FuelWanted::default() };
        let out = execute_refuel(&mut client, up_to, &opts, None)
            .await
            .expect("must skip 0-load stack and load the compatible second stack");
        assert_eq!(out["loads"], json!(1));
        let refuel_ids: Vec<u64> = client
            .history()
            .iter()
            .filter(|c| c.command == "refuel")
            .filter_map(|c| c.arguments["item_id"].as_u64())
            .collect();
        assert!(refuel_ids.contains(&1000000000011));
        assert!(refuel_ids.contains(&1000000000010));

        // Case 2: only incompatible Field Fuel in cargo (loads=0):
        // - Without explicit to_kg: accepts current bay level cleanly after 1 attempt.
        // - With explicit to_kg=1400 while bays are 1082: fails cleanly with reason, never spins.
        let mut incompat = MockClient::new();
        incompat.set_default("get_vitals", json!({"fuel": 1082.0, "fuel_capacity": 1400.0}));
        incompat.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 1000000000020u64, "type_id": 99001, "type_name": "Field Fuel", "is_fuel": true, "quantity": 500.0}]}),
        );
        incompat.set_default(
            "refuel",
            json!({"amount": 0.0, "loads": 0, "pending": false, "requested": 0}),
        );

        let ok_res = execute_refuel(&mut incompat, FuelWanted::default(), &opts, None)
            .await
            .expect("best-effort refuel with only incompatible stack must accept current level");
        assert_eq!(ok_res["loads"], json!(0));
        assert_eq!(ok_res["accepted_current"], json!(true));
        assert_eq!(
            incompat.history().iter().filter(|c| c.command == "refuel").count(),
            1,
            "must try incompatible stack at most once, never spinning"
        );

        let err = execute_refuel(&mut incompat, up_to, &opts, None)
            .await
            .expect_err("explicit to_kg target must fail cleanly when 0 kg loaded across all stacks");
        assert!(err.to_string().contains("loaded 0 kg across"), "{err:#}");

        // With 0 fuel stacks in cargo and to_kg set while docked at a Fueling Dock, falls back to
        // refuel_at_dock and succeeds.
        let mut fuel_dock = MockClient::new();
        seed_clean(&mut fuel_dock);
        fuel_dock.push_reply("get_vitals", json!({"hull_hp": 2000.0, "hull_damage": 0.0, "fuel": 180.0, "fuel_capacity": 1500.0, "docked_point_id": 42}));
        fuel_dock.push_reply("get_vitals", json!({"hull_hp": 2000.0, "hull_damage": 0.0, "fuel": 180.0, "fuel_capacity": 1500.0, "docked_point_id": 42}));
        fuel_dock.push_reply("get_vitals", json!({"hull_hp": 2000.0, "hull_damage": 0.0, "fuel": 180.0, "fuel_capacity": 1500.0, "docked_point_id": 42}));
        fuel_dock.set_default("get_vitals", json!({"hull_hp": 2000.0, "hull_damage": 0.0, "fuel": 1500.0, "fuel_capacity": 1500.0, "docked_point_id": 42}));
        fuel_dock.set_default("list_cargo", json!({"items": []}));
        fuel_dock.set_default("refuel_at_dock", json!({"ok": true}));
        let out = execute_refuel(&mut fuel_dock, FuelWanted { to_kg: Some(1400.0), ..FuelWanted::default() }, &opts, None).await.unwrap();
        assert_eq!((out["loads"].as_u64(), out["fuel_kg"].as_f64()), (Some(1), Some(1500.0)));

        // Docked at a non-fueling Supply Dock with 0 cargo fuel and to_kg set -> fails with dock refusal.
        let mut supply_dock = MockClient::new();
        seed_clean(&mut supply_dock);
        supply_dock.set_default("get_vitals", json!({"hull_hp": 2000.0, "hull_damage": 0.0, "fuel": 180.0, "fuel_capacity": 1500.0, "docked_point_id": 99}));
        supply_dock.set_default("list_cargo", json!({"items": []}));
        supply_dock.push_error("refuel_at_dock", GameError::new(-32000, "refused", "not a fueling dock"));
        let err_dock = execute_refuel(&mut supply_dock, FuelWanted { to_kg: Some(1400.0), ..FuelWanted::default() }, &opts, None)
            .await
            .unwrap_err()
            .to_string();
        assert!(err_dock.contains("no matching fuel stack in cargo") && err_dock.contains("not a fueling dock"), "{err_dock}");

        // Undocked with 0 cargo fuel and to_kg set -> fails instead of silently succeeding.
        let mut empty_space = MockClient::new();
        seed_clean(&mut empty_space);
        empty_space.set_default("get_vitals", json!({"hull_hp": 2000.0, "hull_damage": 0.0, "fuel": 180.0, "fuel_capacity": 1500.0}));
        empty_space.set_default("list_cargo", json!({"items": []}));
        let err_space = execute_refuel(&mut empty_space, FuelWanted { to_kg: Some(1400.0), ..FuelWanted::default() }, &opts, None)
            .await
            .unwrap_err()
            .to_string();
        assert!(err_space.contains("no matching fuel stack in cargo"), "{err_space}");
    }

    #[test]
    fn room_needed_and_free_room_read_full_hold_refusals_and_containers() {
        for (reason, expected) in [
            ("DestinationFull: free 2, required 14.3", Some(14.3)),
            ("DestinationFull: free 2.0 m3, required: 14.3 m3", Some(14.3)),
            ("message:NotEnoughCargoSpace: 21.00 cargo units would be required to complete this operation.", Some(21.0)),
            ("Your cargo has 2.0 m3 free; the smallest unit here needs 24.0 m3", Some(24.0)),
            ("DestinationFull", None),
            ("The facility is busy: required 10", None),
        ] {
            assert_eq!(room_needed_m3(reason), expected, "{reason}");
        }
        let cargo = json!({"containers": [
            {"container_id": 1, "free": 2.0, "dedicated": false},
            {"container_id": 2, "free": 500.0, "dedicated": true},
            {"container_id": 3, "free": 18.5},
        ]});
        assert_eq!(free_room_m3(&cargo), Some(18.5));
        assert_eq!(free_room_m3(&json!({"items": []})), None);
    }

    #[tokio::test]
    async fn drop_goods_validates_overrides_builtin_floors_respects_overlay_keep_and_jettisons_proactively() {
        // Validation accepts known bulk goods and rejects typos or precious items.
        let valid = DropGoods::try_from(vec!["Feldspar".into(), "Carbon".into(), "Silica".into()]).unwrap();
        assert_eq!(valid.to_string(), "Carbon,Feldspar,Silica");
        assert!(DropGoods::try_from(vec!["Feral Data".into()]).is_err());
        assert!(DropGoods::try_from(vec!["D-Fuel".into()]).is_err());
        assert!(DropGoods::try_from(vec!["Feldsapr".into()]).is_err());

        // Proactive drop_unwanted jettisons Feldspar, Carbon, Silica even when hold has plenty of free space,
        // ignores hardcoded floors (Silica 1_000, Feldspar 1_000, Carbon 10_000), leaves Feral Data and
        // Nickel-iron untouched, and respects explicit overlay/step keep protection (here: Carbon kept).
        let mut client = MockClient::new();
        client.set_default(
            "list_cargo",
            json!({
                "containers": [{"container_id": 1, "capacity": 500.0, "free": 300.0, "dedicated": false}],
                "items": [
                    {"item_id": 10, "container_id": 1, "type_name": "Feldspar", "quantity": 500.0, "volume": 5.0},
                    {"item_id": 11, "container_id": 1, "type_name": "Silica", "quantity": 400.0, "volume": 4.0},
                    {"item_id": 12, "container_id": 1, "type_name": "Carbon", "quantity": 2_000.0, "volume": 8.0},
                    {"item_id": 13, "container_id": 1, "type_name": "Nickel-iron", "quantity": 10_000.0, "volume": 10.0},
                    {"item_id": 14, "container_id": 1, "type_name": "Feral Data", "quantity": 3.0, "volume": 0.3}
                ]
            }),
        );
        client.set_default("jettison", json!({"issued": true}));

        let overlay = gmind_mission::overlay::LocalOverlay {
            keep: Keep::try_from(BTreeMap::from([("Carbon".into(), 1.0e9)])).unwrap(),
            ..Default::default()
        };
        let opts = RunOptions { overlay: std::sync::Arc::new(overlay), ..fast_opts() };
        let mut ctx = ExecContext::new(0.0, &opts);
        ctx.drop.add(&valid);

        let dropped = drop_unwanted(&mut client, false, &mut ctx).await.unwrap();
        assert_eq!(dropped, 2);
        let call = client.history().iter().find(|c| c.command == "jettison").unwrap();
        assert_eq!(call.arguments["item_ids"], json!([10, 11]), "Carbon explicitly kept; Feldspar & Silica dropped");

        // In make_loot_room (full hold), dropped goods go BEFORE normal junk with floor 0.
        let mut room_client = MockClient::new();
        room_client.set_default(
            "list_cargo",
            json!({
                "containers": [{"container_id": 1, "capacity": 500.0, "free": 10.0, "dedicated": false}],
                "items": [
                    {"item_id": 20, "container_id": 1, "type_name": "Iron sulfide", "quantity": 1_000.0, "volume": 40.0},
                    {"item_id": 21, "container_id": 1, "type_name": "Feldspar", "quantity": 500.0, "volume": 50.0},
                    {"item_id": 22, "container_id": 1, "type_name": "Carbon", "quantity": 5_000.0, "volume": 50.0}
                ]
            }),
        );
        room_client.set_default("jettison", json!({"issued": true}));
        let plain_opts = fast_opts();
        let mut room_ctx = ExecContext::new(0.0, &plain_opts);
        room_ctx.drop = DropGoods::try_from(vec!["Feldspar".into(), "Carbon".into()]).unwrap();
        assert!(make_loot_room(&mut room_client, 20.0, 40.0, false, &mut room_ctx).await.unwrap());
        let call = room_client.history().iter().find(|c| c.command == "jettison").unwrap();
        // Feldspar & Carbon (both below built-in floors 1_000 & 10_000) are thrown first without touching Iron sulfide.
        assert_eq!(call.arguments["item_ids"], json!([21, 22]));
    }

    #[tokio::test(start_paused = true)]
    async fn drop_unwanted_dedups_sent_item_ids_across_multi_batch_jettisons() {
        let items: Vec<Value> = (1..=250)
            .map(|id| json!({"item_id": id, "container_id": 1, "type_name": "Feldspar", "quantity": 10.0, "volume": 0.1}))
            .collect();
        let mut client = MockClient::new();
        // Persistent mock that simulates live 1-3 s server lag where list_cargo still lists sent stacks.
        client.set_default(
            "list_cargo",
            json!({
                "containers": [{"container_id": 1, "capacity": 500.0, "free": 300.0, "dedicated": false}],
                "items": items
            }),
        );
        client.set_default("jettison", json!({"issued": true}));
        let opts = fast_opts();
        let mut ctx = ExecContext::new(0.0, &opts);
        ctx.drop = DropGoods::try_from(vec!["Feldspar".into()]).unwrap();

        let dropped = drop_unwanted(&mut client, false, &mut ctx).await.unwrap();
        assert_eq!(dropped, 250);
        let calls: Vec<_> = client.history().iter().filter(|c| c.command == "jettison").collect();
        assert_eq!(calls.len(), 2, "expected 2 batches (200 + 50), got {}", calls.len());
        let batch1: std::collections::HashSet<u64> = calls[0].arguments["item_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        let batch2: std::collections::HashSet<u64> = calls[1].arguments["item_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        assert_eq!(batch1.len(), 200);
        assert_eq!(batch2.len(), 50);
        assert!(batch1.is_disjoint(&batch2), "batch 2 must not re-send already-jettisoned item_ids");
    }

    #[tokio::test(start_paused = true)]
    async fn loot_breaks_cloak_and_loot_nearby_never_drops_refused_loot_silently() {
        use gmind_testgame::seed_safe_space;
        use gmind_mission::step::parse_mission_str;

        // 1. Reactive cloak break on loot_with_room retries loot and succeeds.
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        client.push_reply("get_ship_state", json!({"in_space": true, "speed": 0.0, "mode_name": "stop"}));
        client.set_default("get_ship_state", json!({"in_space": true, "speed": 4.0, "mode_name": "manual"}));
        client.set_default("get_flight_input", json!({"suppressed": false}));
        client.set_default("set_throttle", json!({"issued": true}));
        client.set_default("stop", json!({"issued": true}));
        client.push_error(
            "loot",
            GameError::new(
                -32000,
                "refused",
                "Interference from the cloaking you are doing is preventing your systems from functioning at this time.",
            ),
        );
        client.set_default("loot", json!({"taken": [{"type_name": "Feral Data", "quantity": 1}]}));
        let opts = fast_opts();
        let mut ctx = ExecContext::new(0.0, &opts);
        let res = loot_with_room(&mut client, "cache-1", 0.0, &mut ctx).await.unwrap();
        assert!(res.is_ok(), "expected loot retry after breaking cloak to succeed: {res:?}");
        assert!(
            client
                .history()
                .iter()
                .any(|c| c.command == "set_throttle" && c.arguments["fraction"].as_f64().unwrap_or(0.0) > 0.0),
            "expected throttle pulse to end cloak before retrying loot"
        );

        // 2. Stale cloak notify from an earlier event must NOT trigger another break_cloak or false
        // cloak abort on a subsequent unrelated loot error (No object) after break_cloak cleared it.
        let mut game = gmind_testgame::leap_game::LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.signals.ingest(
            &json!({
                "event": "game_message",
                "payload": {
                    "kind": "notify",
                    "text": "Interference from the cloaking you are doing is preventing your systems from functioning at this time."
                }
            }),
            None,
        );
        let leap_opts = RunOptions { signals: Some(std::sync::Arc::clone(&game.signals)), ..RunOptions::default() };
        let mut leap_ctx = ExecContext::new(0.0, &leap_opts);
        assert!(gmind_mission::exec::flight::break_cloak(&mut game, &mut leap_ctx, "test").await.unwrap());
        tokio::time::sleep(Duration::from_secs(1)).await;
        let throttles_before = game.calls.get("set_throttle").copied().unwrap_or(0);
        // Simulate a subsequent unrelated error (No object) within 12 s of the old cloak notify.
        game.mock.push_error("loot", GameError::new(-32000, "game_error", "No object"));
        let res = loot_with_room(&mut game, "gone-cache", 0.0, &mut leap_ctx).await.unwrap();
        assert!(res.is_err());
        assert_eq!(
            game.calls.get("set_throttle").copied().unwrap_or(0),
            throttles_before,
            "stale cloak notify must not trigger a spurious break_cloak on an unrelated No object error"
        );
        assert!(
            is_cloak_refusal(&game, Some("No object"), Duration::from_millis(50)).is_none(),
            "call-scoped cloak check must ignore stale pre-call cloak notify"
        );

        // 3. Step::LootNearby never silently drops a refused cache: returns Err if loot fails and uncloak cannot fix it.
        let mut stuck = MockClient::new();
        seed_safe_space(&mut stuck);
        stuck.set_default(
            "list_nearby",
            json!({"objects": [{"ball_id": "cache-2", "group_name": "Spawn Container", "type_name": "Damaged Drifting Cache", "distance": 500.0}]}),
        );
        stuck.set_default("get_direction", json!({"distance": 500.0}));
        stuck.set_default("set_throttle", json!({"issued": true}));
        stuck.set_default("stop", json!({"issued": true}));
        stuck.set_default(
            "loot",
            json!({}),
        );
        stuck.push_error(
            "loot",
            GameError::new(
                -32000,
                "refused",
                "Interference from the cloaking you are doing is preventing your systems from functioning at this time.",
            ),
        );
        stuck.push_error(
            "loot",
            GameError::new(
                -32000,
                "refused",
                "Interference from the cloaking you are doing is preventing your systems from functioning at this time.",
            ),
        );
        let steps = parse_mission_str(r#"[{"do": "loot_nearby"}]"#).unwrap();
        let err = gmind_mission::runner::run_steps(&mut stuck, &steps, &fast_opts())
            .await
            .unwrap_err();
        assert!(format!("{err:#}").contains("cloaking"), "expected cloak refusal error, got: {err:#}");
    }

    #[tokio::test]
    async fn loot_with_room_never_calls_loot_when_stack_exceeds_free_space() {
        let mut client = MockClient::new();
        client.set_default("list_abilities", json!({"modules": []}));
        client.set_default(
            "list_cargo",
            json!({
                "containers": [{"container_id": 1, "capacity": 712.0, "free": 26.0, "dedicated": false}],
                "items": []
            }),
        );
        client.set_default(
            "list_container",
            json!({
                "items": [{"item_id": 501, "type_name": "Silica", "quantity": 100.0, "volume": 100.0}]
            }),
        );
        client.set_default("take_from_container", json!({"ok": true}));

        let opts = fast_opts();
        let mut ctx = ExecContext::new(0.0, &opts);
        let res = loot_with_room(&mut client, "9001", 10.0, &mut ctx)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(res["partial"], true);
        assert_eq!(res["taken"][0]["quantity"], 26.0);
        assert!(
            !client.history().iter().any(|c| c.command == "loot"),
            "must never call loot when container exceeds free cargo space"
        );
        let takes: Vec<_> = client
            .history()
            .iter()
            .filter(|c| c.command == "take_from_container")
            .collect();
        assert_eq!(takes.len(), 1);
        assert_eq!(takes[0].arguments["quantity"], 26.0);
    }

    /// Half the hold's room would go to the ore, which the wreck lists first.
    #[tokio::test]
    async fn a_tight_hold_takes_modules_and_packed_parts_before_ore() {
        let mut client = MockClient::new();
        client.set_default("list_abilities", json!({"modules": []}));
        let hold = json!({"container_id": 1, "capacity": 712.0, "free": 26.0, "dedicated": false});
        client.set_default("list_cargo", json!({"containers": [hold], "items": []}));
        client.set_default("list_container", json!({"items": [
            {"item_id": 501, "type_name": "Silicate Ore", "quantity": 100.0, "volume": 100.0, "unit": "kg"},
            {"item_id": 502, "type_name": "Silica", "quantity": 50.0, "volume": 50.0},
            {"item_id": 503, "type_name": "Railgun", "quantity": 1, "volume": 15.0},
            {"item_id": 504, "type_name": "Packaged Section", "quantity": 1, "volume": 10.0}
        ]}));
        client.set_default("take_from_container", json!({"ok": true}));
        let opts = fast_opts();
        let mut ctx = ExecContext::new(0.0, &opts);
        loot_with_room(&mut client, "9001", 0.0, &mut ctx).await.unwrap().unwrap();
        let history = client.history();
        let takes: Vec<(u64, f64)> = history
            .iter()
            .filter(|call| call.command == "take_from_container")
            .map(|call| (call.arguments["item_id"].as_u64().unwrap(), call.arguments["quantity"].as_f64().unwrap()))
            .collect();
        let [(503, 1.0), (504, 1.0), (501, ore)] = takes[..] else { panic!("{takes:?}") };
        assert!((0.9..=1.0).contains(&ore), "what is left of the hold takes 1 m3: {ore}");
    }

    #[tokio::test]
    async fn make_loot_room_logs_dropped_goods_with_reason_and_quantities() {
        let dir = tempfile::tempdir().unwrap();
        let log_path = dir.path().join("watch.ndjson");
        let sink = gmind_mission::telemetry::LogSink::spawn(&log_path, "test").unwrap();
        let mut opts = fast_opts();
        opts.log = Some(sink.clone());

        let mut client = MockClient::new();
        client.set_default("list_abilities", json!({"modules": []}));
        client.set_default(
            "list_cargo",
            json!({
                "containers": [{"container_id": 1, "capacity": 100.0, "free": 5.0, "dedicated": false}],
                "items": [
                    {"item_id": 701, "container_id": 1, "type_name": "Organics", "quantity": 54222.0, "volume": 50.0},
                    {"item_id": 702, "container_id": 1, "type_name": "Organics", "quantity": 20499.0, "volume": 19.0}
                ]
            }),
        );
        client.set_default("jettison", json!({"issued": true}));

        let mut ctx = ExecContext::new(0.0, &opts);
        assert!(make_loot_room(&mut client, 20.0, 40.0, false, &mut ctx).await.unwrap());
        drop(ctx);
        sink.flush();
        drop(opts);
        drop(sink);

        let lines = std::fs::read_to_string(&log_path).unwrap();
        let rec: Value = lines
            .lines()
            .filter_map(|l| serde_json::from_str::<Value>(l).ok())
            .find(|v| v["kind"] == "decision" && v["name"] == "dropped_goods")
            .expect("make_loot_room must log decision/dropped_goods");
        assert_eq!(rec["payload"]["reason"], "make_loot_room");
        assert_eq!(rec["payload"]["stacks"], 1);
        assert_eq!(rec["payload"]["goods"], json!(["Organics"]));
        assert_eq!(rec["payload"]["quantities"]["Organics"], json!(54222.0));
    }
}

mod flight_tests {
    use gmind_mission::resolve::object_ball_id;
    use anyhow::{Result, bail};
    use ghost_world::atlas::Atlas;
    use ghost_world::safety_filter::{LiveOccluder, WorldState};
    use ghost_world::shapes::{Vec3, add, dot, norm, normalize, scale, sub};
    use gmind_client::GhostClient;
    use gmind_mission::exec::ExecContext;
    use gmind_mission::exec::escape::Interrupted;
    use gmind_mission::exec::nav::NoWay;
    use gmind_mission::runner::RunOptions;
    use gmind_mission::safety::{SafetyLimits, SafetySnapshot, SafetyVerdict, read_safety_snapshot};
    use gmind_mission::step::{MissionStep, Step, Target};
    use serde_json::{Value, json};
    use std::collections::{BTreeMap, HashSet};
    use std::sync::Arc;
    use tokio::time::Instant;
    use gmind_mission::exec::flight::*;
    use gmind_testgame::leap_game::LeapGame;
    use gmind_mission::runner::{run_mission, run_steps};
    use gmind_testgame::seed_safe_space;
    use gmind_mission::step::parse_mission_str;
    use gmind_client::MockClient;
    use std::time::Duration;

    #[tokio::test]
    async fn refuses_flight_when_player_is_within_25km() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        client.set_default(
            "list_ships",
            json!({"ships": [{"ball_id": "other-1", "npc": false, "pilot_name": "NearbyPilot", "distance": 12_000.0}]}),
        );

        let steps = parse_mission_str(r#"[{"do": "flight", "to": "shade"}]"#).unwrap();
        let err = run_mission(&mut client, &steps, &RunOptions::default())
            .await
            .unwrap_err();
        assert!(format!("{err:#}").contains("NearbyPilot"));
        assert!(!client.history().iter().any(|c| c.command == "fly_to"));
    }

    #[tokio::test]
    async fn shade_step_succeeds_immediately_when_already_at_rest_in_shade_with_stranger_nearby() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        client.set_default(
            "get_temperature",
            json!({"external": 2.7, "internal": 15.0, "overheat_at": 500.0}),
        );
        client.set_default(
            "list_ships",
            json!({"ships": [{"ball_id": "other-1", "npc": false, "pilot_name": "NearbyPilot", "distance": 2_300.0}]}),
        );

        let steps = parse_mission_str(r#"[{"do": "flight", "to": "shade"}]"#).unwrap();

        // Direct step execution (as in daemon / script_ipc) succeeds immediately with 0 flights.
        let report_steps = run_steps(&mut client, &steps, &RunOptions::default())
            .await
            .expect("shade step must succeed when already at rest in shade with a stranger nearby");
        assert_eq!(report_steps.steps.len(), 1);
        assert_eq!(report_steps.steps[0].detail["shaded"], json!(true));
        assert_eq!(report_steps.steps[0].detail["flights"], json!(0));
        assert!(!client.history().iter().any(|c| c.command == "fly_to"));

        // Unknown external temperature (0 K fallback) must not count as verified shade.
        client.set_default(
            "get_temperature",
            json!({"internal": 15.0, "overheat_at": 500.0}),
        );
        let err_unknown = run_steps(&mut client, &steps, &RunOptions::default())
            .await
            .unwrap_err();
        assert!(format!("{err_unknown:#}").contains("NearbyPilot"), "{err_unknown:#}");
        assert!(!client.history().iter().any(|c| c.command == "fly_to"));

        // If the ship is still moving (not at rest), nearby player danger is still enforced.
        client.set_default(
            "get_temperature",
            json!({"external": 2.7, "internal": 15.0, "overheat_at": 500.0}),
        );
        client.set_default(
            "get_ship_state",
            json!({
                "in_space": true,
                "ball_id": "self-1",
                "ship_name": "Starter",
                "type_name": "Reflex",
                "solar_system_id": 1,
                "position": [10_000.0, 0.0, 0.0],
                "speed": 15.0
            }),
        );
        let err = run_steps(&mut client, &steps, &RunOptions::default())
            .await
            .unwrap_err();
        assert!(format!("{err:#}").contains("NearbyPilot"), "{err:#}");
        assert!(!client.history().iter().any(|c| c.command == "fly_to"));
    }

    #[tokio::test]
    async fn aborts_and_stops_when_ship_is_targeted_mid_flight() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        client.set_default(
            "get_temperature",
            json!({"external": 300.0, "internal": 180.0, "overheat_at": 500.0}),
        );
        // The looks before the flight are clear; the first one in flight reports an attacker.
        client.push_reply("list_ships", json!({"ships": []}));
        client.push_reply("list_ships", json!({"ships": []}));
        client.set_default(
            "list_ships",
            json!({"ships": [{"ball_id": "att-1", "npc": true, "type_name": "Raider", "distance": 18_000.0, "targeting_me": true}]}),
        );

        let steps = parse_mission_str(r#"[{"do": "flight", "to": "point", "point": [5000.0, 0.0, 0.0]}]"#).unwrap();
        let err = run_steps(
            &mut client,
            &steps,
            &RunOptions {
                poll_interval: Duration::ZERO,
                ..RunOptions::default()
            },
        )
        .await
        .unwrap_err();
        assert!(format!("{err:#}").contains("aborted flight for safety"));
        assert!(client.history().iter().any(|c| c.command == "stop"));
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_that_does_not_answer_the_keys_is_taken_in_hand_again() {
        const HERE: Vec3 = [500_000.0, 0.0, 0.0];
        for keys_dead in [false, true] {
            let mut game = LeapGame::new(HERE, [500_000.0, 0.0, 5.0e10], 0.0);
            game.players = vec![("Partner", sub(HERE, scale(game.nose, 400.0)), [0.0; 3])];
            game.tribe = Some(vec!["Partner"]);
            game.keys_dead = keys_dead;
            let id = object_ball_id(&game.call("list_ships", json!({})).await.unwrap()["ships"][0]).unwrap();
            let begun_s = game.time_s;
            fly_object_guarded(&mut game, &id, 70.0, 0.0, &RunOptions::default()).await.unwrap();
            let took_s = game.time_s - begun_s;
            assert!(took_s < 60.0, "{keys_dead}: {took_s}");
            // Once for the flight, and once more where the keys were dead.
            assert_eq!(game.taken_in_hand, 1 + usize::from(keys_dead));
        }
    }

    #[tokio::test(start_paused = true)]
    async fn leap_without_booster_or_permanent_refusal_flies_on_engines_without_retrying() {
        const HERE: Vec3 = [500_000.0, 0.0, 0.0];
        const TARGET_DIST_M: f64 = 2_849.0;
        const NO_BOOSTER_ERR: &str =
            "The game starts no Leap without an online Booster (LeapNeedsBooster)";
        const CARRIER_OFFLINE_ERR: &str =
            "the interior module carrying it is offline";
        const HUD_SLOT_OFFLINE_ERR: &str =
            "The module's HUD slot shows it cannot run: offline, though the game reads the module online: the slot is not coming online by itself; switch it off and on with set_module_online";

        let no_booster_mods = json!({"modules": [
            {"module_id": 102, "type_name": "Leap", "online": true, "slot_online": true},
            {"module_id": 110, "type_name": "Gravity Sensor", "online": true, "slot_online": true},
        ]});
        let no_booster_abilities_explicit = json!({"ship_powered": true, "modules": [
            {"module_id": 102, "name": "Leap", "online": true, "abilities": [
                {"ability": "activate_effect", "commands": ["activate_module"], "usable": false, "reason": "no_booster"}
            ]}
        ]});
        let no_booster_abilities_unmarked = json!({"ship_powered": true, "modules": [
            {"module_id": 102, "name": "Leap", "online": true, "abilities": [
                {"ability": "activate_effect", "commands": ["activate_module"], "usable": true}
            ]}
        ]});
        let carrier_offline_abilities = json!({"ship_powered": true, "modules": [
            {"module_id": 102, "name": "Leap", "online": true, "abilities": [
                {"ability": "activate_effect", "commands": ["activate_module"], "usable": false, "reason": "carrier_offline"}
            ]}
        ]});

        // (1) Online Leap without any online Booster (both when list_abilities flags `no_booster`
        //     and when only list_modules lacks a Booster): arrives on engines with 0 activate_module.
        for (tag, abilities) in [
            ("explicit_no_booster", no_booster_abilities_explicit.clone()),
            ("missing_booster_in_modules", no_booster_abilities_unmarked.clone()),
        ] {
            let mut game = LeapGame::new(HERE, [500_000.0, 0.0, 5.0e10], 0.0);
            let target_pos = add(HERE, scale(game.nose, TARGET_DIST_M));
            game.players = vec![("Piece", target_pos, [0.0; 3])];
            game.tribe = Some(vec!["Piece"]);
            game.mock.set_default("list_modules", no_booster_mods.clone());
            game.mock.set_default("list_abilities", abilities);
            game.leap_refusal_message = Some(NO_BOOSTER_ERR.to_owned());

            let id = object_ball_id(&game.call("list_ships", json!({})).await.unwrap()["ships"][0])
                .unwrap();
            let opts = RunOptions::default();
            fly_object_guarded(&mut game, &id, 70.0, 0.0, &opts).await.unwrap();
            let activates = game.calls.get("activate_module").copied().unwrap_or(0);
            assert_eq!(activates, 0, "{tag}: must not call activate_module without a Booster");
            assert!(
                norm(sub(target_pos, game.position)) <= 120.0,
                "{tag}: ship must arrive on engines, ended {:.0} m off",
                norm(sub(target_pos, game.position))
            );
        }

        // (2) Refused once with LeapNeedsBooster while list_modules shows Leap + Booster online,
        //     then cause is gone with the exact same module IDs: Flight 1 finishes on engines with
        //     1 activate_module, build_live_world_state reports has_online_leap = true again, and
        //     the next flight Leaps.
        {
            let mut game = LeapGame::new(HERE, [500_000.0, 0.0, 5.0e10], 0.0);
            let target_pos = add(HERE, scale(game.nose, TARGET_DIST_M));
            game.players = vec![("Piece", target_pos, [0.0; 3])];
            game.tribe = Some(vec!["Piece"]);
            game.leap_refusal_message = Some(NO_BOOSTER_ERR.to_owned());

            let id = object_ball_id(&game.call("list_ships", json!({})).await.unwrap()["ships"][0])
                .unwrap();
            let opts = RunOptions::default();
            fly_object_guarded(&mut game, &id, 70.0, 0.0, &opts).await.unwrap();
            assert_eq!(
                game.calls.get("activate_module").copied().unwrap_or(0),
                1,
                "wrongly-reported Booster + LeapNeedsBooster must try activate_module at most once"
            );
            assert!(
                norm(sub(target_pos, game.position)) <= 120.0,
                "ship must arrive on engines after permanent Leap refusal"
            );

            // Cause is gone with the exact same Leap + Booster module IDs.
            game.position = HERE;
            game.velocity = [0.0; 3];
            game.leap_refusal_message = None;
            let snap = gmind_mission::safety::read_safety_snapshot(&mut game, &opts.limits)
                .await
                .unwrap();
            let ws = gmind_mission::safety::build_live_world_state(&mut game, &snap, &[]).await;
            assert!(
                ws.ship_params.has_online_leap,
                "has_online_leap must recover to true once cause is gone under the same IDs"
            );

            fly_object_guarded(&mut game, &id, 70.0, 0.0, &opts).await.unwrap();
            assert!(
                !game.engaged.is_empty(),
                "next flight must Leap once cause is gone under the same IDs"
            );
        }

        // (3) Carrier module offline ("the interior module carrying it is offline"):
        //     Flight 1 tries activate_module once and finishes on engines; while carrier stays
        //     offline (list_abilities usable=false), has_online_leap stays false and Flight 2
        //     makes 0 tries; once carrier returns online (same Leap + Booster IDs, usable=true),
        //     has_online_leap is true again and Flight 3 Leaps.
        {
            let mut game = LeapGame::new(HERE, [500_000.0, 0.0, 5.0e10], 0.0);
            let target_pos = add(HERE, scale(game.nose, TARGET_DIST_M));
            game.players = vec![("Piece", target_pos, [0.0; 3])];
            game.tribe = Some(vec!["Piece"]);
            game.leap_refusal_message = Some(CARRIER_OFFLINE_ERR.to_owned());

            let id = object_ball_id(&game.call("list_ships", json!({})).await.unwrap()["ships"][0])
                .unwrap();
            let opts = RunOptions::default();
            fly_object_guarded(&mut game, &id, 70.0, 0.0, &opts).await.unwrap();
            assert_eq!(
                game.calls.get("activate_module").copied().unwrap_or(0),
                1,
                "carrier-offline refusal must try activate_module at most once in a flight"
            );
            assert!(
                norm(sub(target_pos, game.position)) <= 120.0,
                "ship must arrive on engines after carrier-offline refusal"
            );

            // Carrier stays offline (same Leap/Booster IDs in list_modules, usable=false in list_abilities).
            game.mock
                .set_default("list_abilities", carrier_offline_abilities);
            game.position = HERE;
            game.velocity = [0.0; 3];
            let snap_off = gmind_mission::safety::read_safety_snapshot(&mut game, &opts.limits)
                .await
                .unwrap();
            let ws_off =
                gmind_mission::safety::build_live_world_state(&mut game, &snap_off, &[]).await;
            assert!(
                !ws_off.ship_params.has_online_leap,
                "has_online_leap must stay false while carrier stays offline"
            );
            fly_object_guarded(&mut game, &id, 70.0, 0.0, &opts).await.unwrap();
            assert_eq!(
                game.calls.get("activate_module").copied().unwrap_or(0),
                1,
                "second flight while carrier stays offline must make 0 additional activate_module calls"
            );

            // Carrier returns online (exact same Leap/Booster IDs, list_abilities reports usable=true).
            game.leap_refusal_message = None;
            game.mock
                .set_default("list_abilities", no_booster_abilities_unmarked.clone());
            game.position = HERE;
            game.velocity = [0.0; 3];
            let snap_on = gmind_mission::safety::read_safety_snapshot(&mut game, &opts.limits)
                .await
                .unwrap();
            let ws_on =
                gmind_mission::safety::build_live_world_state(&mut game, &snap_on, &[]).await;
            assert!(
                ws_on.ship_params.has_online_leap,
                "has_online_leap must recover to true once carrier returns online"
            );
            fly_object_guarded(&mut game, &id, 70.0, 0.0, &opts).await.unwrap();
            assert!(
                !game.engaged.is_empty(),
                "next flight must Leap once carrier returns online under the same IDs"
            );
        }

        // (4) HUD slot stuck offline refusal: recognised as lasting, tried at most once in a
        //     flight, and the flight finishes on engines.
        {
            let mut game = LeapGame::new(HERE, [500_000.0, 0.0, 5.0e10], 0.0);
            let target_pos = add(HERE, scale(game.nose, TARGET_DIST_M));
            game.players = vec![("Piece", target_pos, [0.0; 3])];
            game.tribe = Some(vec!["Piece"]);
            game.leap_refusal_message = Some(HUD_SLOT_OFFLINE_ERR.to_owned());

            let id = object_ball_id(&game.call("list_ships", json!({})).await.unwrap()["ships"][0])
                .unwrap();
            let opts = RunOptions::default();
            fly_object_guarded(&mut game, &id, 70.0, 0.0, &opts).await.unwrap();
            assert_eq!(
                game.calls.get("activate_module").copied().unwrap_or(0),
                1,
                "HUD slot offline refusal must try activate_module at most once in a flight"
            );
            assert!(
                norm(sub(target_pos, game.position)) <= 120.0,
                "ship must arrive on engines after HUD slot offline refusal"
            );
        }

        // (5) Transient client HUD-slot refusals ("cooling down", "clamped to a port",
        //     "the ship is powered off") are NOT permanent: rendezvous_loop backs off between
        //     retries without poisoning Kept, and a long 400 km flight whose cooldown clears
        //     after 4 s still Leaps and arrives.
        for transient_msg in [
            "The module's HUD slot shows it cannot run: cooling down",
            "The module's HUD slot shows it cannot run: modules are blocked while clamped to a port",
            "The module's HUD slot shows it cannot run: the ship is powered off (set_ship_power)",
        ] {
            assert!(
                !ghost_world::wire::is_permanent_leap_refusal(transient_msg),
                "transient client slot refusal must not classify as permanent: {transient_msg}"
            );
            let mut game = LeapGame::new(HERE, [500_000.0, 0.0, 5.0e10], 0.0);
            let target_pos = add(HERE, scale(game.nose, TARGET_DIST_M));
            game.players = vec![("Piece", target_pos, [0.0; 3])];
            game.tribe = Some(vec!["Piece"]);
            game.leap_refusal_message = Some(transient_msg.to_owned());

            let id = object_ball_id(&game.call("list_ships", json!({})).await.unwrap()["ships"][0])
                .unwrap();
            let opts = RunOptions::default();
            fly_object_guarded(&mut game, &id, 70.0, 0.0, &opts).await.unwrap();
            let activates = game.calls.get("activate_module").copied().unwrap_or(0);
            assert!(
                (1..=10).contains(&activates),
                "transient refusal {transient_msg:?} must back off between retries (got {activates})"
            );
            assert!(
                norm(sub(target_pos, game.position)) <= 120.0,
                "ship must arrive on engines during transient Leap refusal {transient_msg:?}"
            );
            assert!(
                !game
                    .kept()
                    .is_some_and(|k| k.is_leap_permanently_refused(Some("self-1"))),
                "transient refusal {transient_msg:?} must not mark Kept::leap_permanently_refused"
            );
        }
        {
            let far = [500_000.0, 0.0, 400_000.0];
            let mut game = LeapGame::new(HERE, far, 0.0);
            game.leap_refusal_message =
                Some("The module's HUD slot shows it cannot run: cooling down".to_owned());
            game.later = vec![(4.0, |g| {
                g.leap_refusal_message = None;
            })];
            let opts = RunOptions::default();
            let mut ctx = gmind_mission::exec::ExecContext::new(0.0, &opts);
            gmind_mission::exec::nav::travel_point_multihop(&mut game, far, 50.0, &mut ctx)
                .await
                .unwrap();
            assert!(
                !game.engaged.is_empty(),
                "400 km flight after 4 s client HUD cooldown refusal must still Leap"
            );
            assert!(
                norm(sub(far, game.position)) <= 120.0,
                "400 km flight after 4 s cooldown must arrive, ended {:.0} m off",
                norm(sub(far, game.position))
            );
        }

        // (6) Working Leap + Booster stays as it is (engages Leap on 2.8 km flight).
        {
            let mut game = LeapGame::new(HERE, [500_000.0, 0.0, 5.0e10], 0.0);
            let target_pos = add(HERE, scale(game.nose, TARGET_DIST_M));
            game.players = vec![("Piece", target_pos, [0.0; 3])];
            game.tribe = Some(vec!["Piece"]);
            let id = object_ball_id(&game.call("list_ships", json!({})).await.unwrap()["ships"][0])
                .unwrap();
            let opts = RunOptions::default();
            fly_object_guarded(&mut game, &id, 70.0, 0.0, &opts).await.unwrap();
            assert!(
                !game.engaged.is_empty(),
                "working Leap + Booster must continue to engage Leap"
            );
        }

        // (7) Multi-hop point travel (nav.rs + LeapLeg LegState::Refused) when list_modules
        //     wrongly shows a Booster and the game refuses with LeapNeedsBooster: finishes on
        //     engines with at most 1 activate_module, suppresses retries while list_abilities
        //     confirms no_booster, and Leaps again once the Booster returns with the same IDs.
        {
            let far = [500_000.0, 0.0, 15_000.0];
            let mut game = LeapGame::new(HERE, far, 0.0);
            game.leap_refusal_message = Some(NO_BOOSTER_ERR.to_owned());
            let opts = RunOptions::default();
            let mut ctx = gmind_mission::exec::ExecContext::new(0.0, &opts);
            gmind_mission::exec::nav::travel_point_multihop(&mut game, far, 50.0, &mut ctx)
                .await
                .unwrap();
            assert_eq!(
                game.calls.get("activate_module").copied().unwrap_or(0),
                1,
                "travel_point_multihop must try activate_module at most once on LeapNeedsBooster"
            );
            assert!(
                norm(sub(far, game.position)) <= 120.0,
                "travel_point_multihop must arrive on engines after LeapNeedsBooster"
            );
            // Second multi-hop flight while list_abilities reports no_booster makes 0 additional tries.
            game.mock
                .set_default("list_abilities", no_booster_abilities_explicit);
            game.position = HERE;
            game.velocity = [0.0; 3];
            let mut ctx2 = gmind_mission::exec::ExecContext::new(0.0, &opts);
            gmind_mission::exec::nav::travel_point_multihop(&mut game, far, 50.0, &mut ctx2)
                .await
                .unwrap();
            assert_eq!(
                game.calls.get("activate_module").copied().unwrap_or(0),
                1,
                "second travel_point_multihop while no_booster persists must not retry Leap"
            );
            // Booster returns online under the same IDs: next multi-hop flight Leaps again.
            game.leap_refusal_message = None;
            game.mock
                .set_default("list_abilities", no_booster_abilities_unmarked);
            game.position = HERE;
            game.velocity = [0.0; 3];
            let mut ctx3 = gmind_mission::exec::ExecContext::new(0.0, &opts);
            gmind_mission::exec::nav::travel_point_multihop(&mut game, far, 50.0, &mut ctx3)
                .await
                .unwrap();
            assert!(
                !game.engaged.is_empty(),
                "travel_point_multihop must Leap again once cause clears under the same IDs"
            );
        }
    }

    #[tokio::test(start_paused = true)]
    async fn gate_cloak_tracking_and_uncloak_pulse_work_cleanly() {
        use gmind_mission::daemon::EventSignals;
        use std::sync::Arc;

        // 1. Self-cloak error classifier distinguishes self cloak from target cloak and normal messages.
        assert!(is_self_cloak_error(
            "Interference from the cloaking you are doing is preventing your systems from functioning at this time."
        ));
        assert!(is_self_cloak_error("CantDockWhileCloaked"));
        assert!(is_self_cloak_error("CantJumpWhileCloaked"));
        assert!(is_self_cloak_error("DeniedTargetingCloaked"));
        assert!(!is_self_cloak_error("DeniedTargetingTargetCloaked"));
        assert!(!is_self_cloak_error("Ship stopping"));

        // 2. EventSignals marks gate jumps (not cross-system casts) as cloaked for 65 s, and clears on cast/dock.
        let signals = EventSignals::new();
        assert!(!signals.is_cloaked());
        signals.ingest(
            &json!({"event": "jumped", "payload": {"from_solar_system_id": 1, "to_solar_system_id": 2}}),
            None,
        );
        assert!(signals.is_cloaked());
        signals.ingest(&json!({"event": "dock_changed", "payload": {"docked": true}}), None);
        assert!(!signals.is_cloaked());

        // Cross-system cast emits cast_arrived then jumped to same system -> not gate-cloaked.
        signals.ingest(
            &json!({"event": "cast_arrived", "payload": {"outcome": "arrived", "solar_system_id": 3}}),
            None,
        );
        signals.ingest(
            &json!({"event": "jumped", "payload": {"from_solar_system_id": 2, "to_solar_system_id": 3}}),
            None,
        );
        assert!(!signals.is_cloaked());

        // Notify game_message about cloaking interference marks cloaked and expires after 65 s.
        signals.ingest(
            &json!({"event": "game_message", "payload": {"kind": "notify", "text": "Interference from the cloaking you are doing is preventing your systems from functioning at this time."}}),
            None,
        );
        assert!(signals.is_cloaked());
        tokio::time::sleep(Duration::from_secs(66)).await;
        assert!(!signals.is_cloaked());

        // 3. ensure_uncloaked is zero-RPC when not cloaked, and pulses set_throttle(0.1) -> 0.0 -> stop when cloaked.
        let mut client = MockClient::new();
        client.push_reply("get_ship_state", json!({"in_space": true, "speed": 0.0, "mode_name": "stop"}));
        client.set_default("get_ship_state", json!({"in_space": true, "speed": 4.0, "mode_name": "manual"}));
        client.set_default("get_flight_input", json!({"suppressed": false}));
        client.set_default("set_throttle", json!({"issued": true}));
        client.set_default("stop", json!({"issued": true}));
        let opts = RunOptions {
            signals: Some(Arc::clone(&signals)),
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        };
        let mut ctx = ExecContext::new(0.0, &opts);
        assert!(!ensure_uncloaked(&mut client, &mut ctx, "test").await.unwrap());
        assert!(client.history().is_empty(), "must issue zero RPCs when not cloaked");

        signals.note_cloaked();
        assert!(ensure_uncloaked(&mut client, &mut ctx, "test").await.unwrap());
        assert!(!signals.is_cloaked(), "cloak flag must clear after uncloak pulse");
        let throttles: Vec<f64> = client
            .history()
            .iter()
            .filter(|c| c.command == "set_throttle")
            .filter_map(|c| c.arguments["fraction"].as_f64())
            .collect();
        assert_eq!(throttles, vec![CLOAK_BREAK_THROTTLE, 0.0]);
        assert!(client.history().iter().any(|c| c.command == "stop"));

        // 4. break_cloak returns Ok(false) and keeps cloak flag set when neither set_throttle nor fly_to moves the ship.
        let mut stuck = MockClient::new();
        stuck.set_default("get_ship_state", json!({"in_space": true, "speed": 0.0, "mode_name": "stop"}));
        stuck.set_default("get_flight_input", json!({"suppressed": false}));
        stuck.set_default("set_throttle", json!({"issued": true}));
        stuck.set_default("stop", json!({"issued": true}));
        signals.note_cloaked();
        assert!(!break_cloak(&mut stuck, &mut ctx, "immobile").await.unwrap());
        assert!(signals.is_cloaked(), "cloak flag must stay set when the ship never moved");
        assert!(stuck.history().iter().any(|c| c.command == "stop"));
    }

    #[tokio::test]
    async fn monitor_guided_flight_exits_cleanly_when_detours_stall_at_zero_throttle() {
        // Case 1: stalled in detours at 51 m for gap 35 m (within +25 m slack) -> stops and succeeds.
        let mut close = MockClient::new();
        seed_safe_space(&mut close);
        close.set_default(
            "get_flight_input",
            json!({"throttle": 0.0, "guided": {"flight": "fly_to", "detours": 11}}),
        );
        close.set_default("get_direction", json!({"distance": 51.0}));
        let opts = RunOptions {
            poll_interval: Duration::ZERO,
            max_flight_polls: 20,
            ..RunOptions::default()
        };
        let snap = monitor_guided_flight(&mut close, Destination::Object("partner-1"), 35.0, 0.0, &opts)
            .await
            .unwrap();
        assert!(snap.speed < 1.0);
        assert!(close.history().iter().any(|c| c.command == "stop"));

        // Case 2: stalled in detours at 400 m for gap 35 m (far from target) -> stops and returns NoWay.
        let mut far = MockClient::new();
        seed_safe_space(&mut far);
        far.set_default(
            "get_flight_input",
            json!({"throttle": 0.0, "guided": {"flight": "fly_to", "detours": 17}}),
        );
        far.set_default("get_direction", json!({"distance": 400.0}));
        let err = monitor_guided_flight(&mut far, Destination::Object("partner-1"), 35.0, 0.0, &opts)
            .await
            .unwrap_err();
        assert!(err.is::<NoWay>(), "{err:#}");
        assert!(err.to_string().contains("stalled in 17 detours"), "{err:#}");
        assert!(far.history().iter().any(|c| c.command == "stop"));
    }

    #[tokio::test]
    async fn monitor_guided_flight_probes_dock_status_and_reports_captured_immobility() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        client.set_default(
            "get_ship_state",
            json!({"position": [100.0, 0.0, 0.0], "speed": 0.0, "max_speed": 77.7, "in_space": true}),
        );
        client.set_default(
            "get_flight_input",
            json!({"throttle": 1.0, "suppressed": false, "guided": {"flight": "fly_to", "detours": 0}}),
        );
        client.set_default("get_direction", json!({"distance": 5_000.0}));
        client.set_default(
            "get_dock_status",
            json!({"docked": false, "docking_mode": false, "approach": {"state": "captured"}}),
        );
        let opts = RunOptions {
            poll_interval: Duration::ZERO,
            max_flight_polls: 20,
            ..RunOptions::default()
        };
        let err = monitor_guided_flight(&mut client, Destination::Object("gate-1"), 50.0, 0.0, &opts)
            .await
            .unwrap_err();
        assert!(err.is::<NoWay>(), "{err:#}");
        assert!(err.to_string().contains("approach.state=captured"), "{err:#}");
        assert_eq!(
            classify_immobile_dock_status(&json!({"docked": true, "approach": {"state": "captured"}})),
            "docked"
        );
        assert_eq!(
            classify_immobile_dock_status(&json!({"docked": false, "approach": {"state": "captured"}})),
            "dock_status_captured"
        );
        assert!(client.history().iter().any(|c| c.command == "get_dock_status"));
        assert!(client.history().iter().any(|c| c.command == "stop"));
    }

    #[tokio::test]
    async fn travel_to_nearby_ship_ignores_stale_guided_last_end_from_previous_flight() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        client.set_default(
            "get_ship_state",
            json!({
                "ball_id": "self-1",
                "position": [0.0, 0.0, 0.0],
                "velocity": [0.0, 0.0, 0.0],
                "speed": 0.0,
                "max_speed": 77.8,
                "radius": 32.0,
                "in_space": true
            }),
        );
        client.set_default(
            "get_ship_stats",
            json!({
                "total_mass": 4_000_000.0,
                "max_speed": 77.8,
                "thrust": 80_000_000.0,
                "inertia_modifier": 2.0
            }),
        );
        // Stale guided.last_end left over from an earlier unrelated flight.
        client.set_default(
            "get_flight_input",
            json!({
                "suppressed": false,
                "throttle": 0.0,
                "forward": [1.0, 0.0, 0.0],
                "guided": {"flight": null, "last_end": "the target is gone", "detours": 0}
            }),
        );
        client.set_default(
            "list_ships",
            json!({
                "ships": [{
                    "ball_id": "mate-9",
                    "name": "Mate Hull",
                    "type_name": "Assembly",
                    "npc": false,
                    "pilot_id": 222,
                    "pilot_name": "Mate",
                    "distance": 6.8,
                    "speed": 0.0
                }]
            }),
        );
        client.set_default(
            "list_tribe_members",
            json!({"members": [{"character_id": 111}, {"character_id": 222}]}),
        );
        client.set_default(
            "get_direction",
            json!({
                "ball_id": "mate-9",
                "distance": 6.8,
                "centre_distance": 71.0,
                "direction": [1.0, 0.0, 0.0]
            }),
        );
        let mut opts = RunOptions {
            poll_interval: Duration::ZERO,
            max_flight_polls: 20,
            ..RunOptions::default()
        };
        opts.limits.self_character_id = Some(111);
        opts.limits.player_clearance_m = 0.0;
        let mission = parse_mission_str(
            r#"[{"do": "flight", "to": "object", "target": {"assembly": "Mate Hull"}, "gap": 50}]"#,
        )
        .unwrap();
        let report = run_mission(&mut client, &mission, &opts).await.unwrap();
        assert_eq!(report.steps.len(), 1);
        assert!(
            client.history().iter().all(|c| c.command != "fly_to"),
            "already-at-target ship rendezvous must not issue fly_to or fail on stale guided.last_end"
        );
    }

    #[tokio::test]
    async fn fly_point_guarded_clears_overlapping_detached_hull_on_detour_stall() {
        let opts = RunOptions {
            poll_interval: Duration::ZERO,
            max_flight_polls: 20,
            ..RunOptions::default()
        };
        let target = [3_684.0, 0.0, 0.0];

        // 1. Overlapping detached hull at distance 0.0 m blocks go_around: true in 5 detours ->
        //    clears straight away (-dir) with go_around: false, then retries go_around: true and arrives.
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        client.set_default("list_nearby", json!({"objects": []}));
        client.set_default(
            "list_ships",
            json!({
                "ships": [{
                    "ball_id": "detached-1",
                    "name": "Assembly #SPLIT",
                    "type_name": "Assembly",
                    "npc": false,
                    "pilot_id": null,
                    "distance": 0.0,
                    "speed": 0.0
                }]
            }),
        );
        // Wait_for_flight_unsuppressed + 3 stalled polls of initial go_around: true flight.
        client.push_reply("get_flight_input", json!({"suppressed": false, "throttle": 0.0, "guided": {"flight": null}}));
        for _ in 0..DETOUR_STALL_POLLS {
            client.push_reply(
                "get_flight_input",
                json!({"suppressed": false, "throttle": 0.0, "guided": {"flight": "fly_to", "detours": 5}}),
            );
        }
        // After overlap clear moves the ship 80 m away, the retried go_around: true flight arrives cleanly.
        client.set_default(
            "get_flight_input",
            json!({"suppressed": false, "throttle": 0.0, "guided": {"flight": null, "last_end": "arrived"}}),
        );
        // Initial 3 stalled snapshots + start_pos + cur_pos at [0, 0, 0]; then clearing poll moves to [-80, 0, 0].
        for _ in 0..(DETOUR_STALL_POLLS + 2) {
            client.push_reply(
                "get_ship_state",
                json!({"ball_id": "self-1", "position": [0.0, 0.0, 0.0], "speed": 0.0, "max_speed": 77.7, "radius": 38.75, "in_space": true}),
            );
        }
        client.set_default(
            "get_ship_state",
            json!({"ball_id": "self-1", "position": [-80.0, 0.0, 0.0], "speed": 20.0, "max_speed": 77.7, "radius": 38.75, "in_space": true}),
        );
        // First get_direction for detached-1 points +X (so away = -X); after moving -80 m, gap is 80 m.
        client.push_reply(
            "get_direction",
            json!({"ball_id": "detached-1", "distance": 0.0, "centre_distance": 30.0, "direction": [1.0, 0.0, 0.0]}),
        );
        client.set_default(
            "get_direction",
            json!({"ball_id": "detached-1", "distance": 80.0, "centre_distance": 110.0, "direction": [1.0, 0.0, 0.0]}),
        );
        client.set_default("fly_to", json!({"issued": true}));

        let snap = fly_point_guarded(&mut client, target, 50.0, 0.0, &opts).await.unwrap();
        assert!(snap.in_space);
        let flights: Vec<_> = client
            .history()
            .iter()
            .filter(|c| c.command == "fly_to")
            .collect();
        assert_eq!(flights.len(), 3, "expected stalled go_around, go_around:false clear, and retried go_around: {flights:?}");
        assert_eq!(flights[0].arguments["go_around"], true);
        assert_eq!(flights[1].arguments["go_around"], false);
        assert!(
            flights[1].arguments["x"].as_f64().unwrap() < -100.0,
            "clear leg must fly straight away (-X) from detached hull: {}",
            flights[1].arguments
        );
        assert_eq!(flights[2].arguments["go_around"], true);
        assert_eq!(flights[2].arguments["x"], 3_684.0);

        // 2. With no overlapping obstacle within 15 m, detour stall still returns NoWay immediately
        //    without issuing any go_around: false leg.
        let mut clear_space = MockClient::new();
        seed_safe_space(&mut clear_space);
        clear_space.set_default("list_ships", json!({"ships": []}));
        clear_space.set_default("list_nearby", json!({"objects": []}));
        clear_space.set_default(
            "get_ship_state",
            json!({"ball_id": "self-1", "position": [0.0, 0.0, 0.0], "speed": 0.0, "max_speed": 77.7, "radius": 38.75, "in_space": true}),
        );
        clear_space.push_reply("get_flight_input", json!({"suppressed": false, "throttle": 0.0, "guided": {"flight": null}}));
        clear_space.set_default(
            "get_flight_input",
            json!({"suppressed": false, "throttle": 0.0, "guided": {"flight": "fly_to", "detours": 5}}),
        );
        clear_space.set_default("fly_to", json!({"issued": true}));
        let err = fly_point_guarded(&mut clear_space, target, 50.0, 0.0, &opts)
            .await
            .unwrap_err();
        assert!(err.is::<NoWay>(), "{err:#}");
        assert!(err.to_string().contains("stalled in 5 detours"), "{err:#}");
        assert!(
            clear_space
                .history()
                .iter()
                .filter(|c| c.command == "fly_to")
                .all(|c| c.arguments["go_around"] == true),
            "no go_around: false leg when no overlapping obstacle exists"
        );

        // 3. When the way out is genuinely blocked (ship cannot move away from the overlapping
        //    hull on any escape leg), stop cleanly and name the blocker instead of retrying.
        let mut boxed_in = MockClient::new();
        seed_safe_space(&mut boxed_in);
        boxed_in.set_default("list_nearby", json!({"objects": []}));
        boxed_in.set_default(
            "list_ships",
            json!({
                "ships": [{
                    "ball_id": "detached-1",
                    "name": "Assembly #SPLIT",
                    "type_name": "Assembly",
                    "npc": false,
                    "pilot_id": null,
                    "distance": 0.0,
                    "speed": 0.0
                }]
            }),
        );
        boxed_in.set_default(
            "get_ship_state",
            json!({"ball_id": "self-1", "position": [0.0, 0.0, 0.0], "speed": 0.0, "max_speed": 77.7, "radius": 38.75, "in_space": true}),
        );
        boxed_in.set_default(
            "get_direction",
            json!({"ball_id": "detached-1", "distance": 0.0, "centre_distance": 30.0, "direction": [1.0, 0.0, 0.0]}),
        );
        boxed_in.push_reply("get_flight_input", json!({"suppressed": false, "throttle": 0.0, "guided": {"flight": null}}));
        boxed_in.set_default(
            "get_flight_input",
            json!({"suppressed": false, "throttle": 0.0, "guided": {"flight": "fly_to", "detours": 5}}),
        );
        boxed_in.set_default("fly_to", json!({"issued": true}));
        let blocked_err = fly_point_guarded(&mut boxed_in, target, 50.0, 0.0, &opts)
            .await
            .unwrap_err();
        assert!(blocked_err.is::<NoWay>(), "{blocked_err:#}");
        let msg = blocked_err.to_string();
        assert!(
            msg.contains("Assembly #SPLIT") && msg.contains("detached-1"),
            "truly blocked overlap clear must name the blocker: {msg}"
        );
        assert_eq!(
            boxed_in
                .history()
                .iter()
                .filter(|c| c.command == "fly_to" && c.arguments["go_around"] == true)
                .count(),
            1,
            "must not retry go_around: true when overlap clear was blocked"
        );
        assert!(boxed_in.history().last().is_some_and(|c| c.command == "stop"));
    }

    struct SleepingMock(MockClient);

    impl GhostClient for SleepingMock {
        type Beside = MockClient;

        async fn call(&mut self, command: &str, args: Value) -> Result<Value> {
            self.0.call(command, args).await
        }

        async fn call_batch(&mut self, calls: &[(&str, Value)]) -> Result<Vec<Result<Value>>> {
            self.0.call_batch(calls).await
        }

        async fn beside(&self) -> Result<Self::Beside> {
            self.0.beside().await
        }

        fn holds_lease(&self) -> bool {
            self.0.holds_lease()
        }

        async fn try_claim(&mut self, controller_id: &str, ttl_s: u32) -> Result<Value> {
            self.0.try_claim(controller_id, ttl_s).await
        }

        async fn release(&mut self) -> Result<()> {
            self.0.release().await
        }

        fn kept(&mut self) -> Option<gmind_client::KeptGuard<'_>> {
            self.0.kept()
        }

        fn since_landing(&self) -> Option<Duration> {
            self.0.since_landing()
        }

        fn recent_events(&self, name: &str, within: Duration) -> Option<Vec<Value>> {
            self.0.recent_events(name, within)
        }

        fn set_harmless(&self, ships: std::collections::HashSet<String>) {
            self.0.set_harmless(ships);
        }

        fn is_in_front(&self) -> Option<bool> {
            self.0.is_in_front()
        }

        async fn wait_event(&mut self, _events: &[&str], timeout: Duration) -> Result<Option<Value>> {
            tokio::time::sleep(timeout).await;
            Ok(None)
        }
    }

    #[tokio::test(start_paused = true)]
    async fn rendezvous_and_guided_align_fail_fast_with_no_rotation_authority() {
        let opts = RunOptions {
            poll_interval: Duration::from_secs(1),
            max_flight_polls: 120,
            ..RunOptions::default()
        };

        // 1. Manual closed-loop rendezvous: ship has base thrust (max_speed=45) but zero online
        //    Thrusters, target sits behind the nose (-X), forward vector stays frozen despite
        //    commanded pitch/yaw -> fails fast (~15 s) with rendezvous_no_rotation_authority.
        let mut manual_inner = MockClient::new();
        seed_safe_space(&mut manual_inner);
        manual_inner.set_default("list_abilities", json!({"ship_powered": true, "modules": []}));
        manual_inner.set_default("list_modules", json!({"modules": [
            {"module_id": 10, "type_name": "Cutting Laser", "online": true}
        ]}));
        manual_inner.set_default(
            "get_ship_state",
            json!({"ball_id": "self-1", "position": [0.0, 0.0, 0.0], "velocity": [0.0, 0.0, 0.0], "speed": 0.0, "max_speed": 45.0, "radius": 20.0, "in_space": true}),
        );
        manual_inner.set_default(
            "get_ship_stats",
            json!({"sections": [{"stats": [
                {"label": "Mass", "value": 500_000.0},
                {"label": "Inertia Modifier", "value": 2.1}
            ]}]}),
        );
        manual_inner.set_default(
            "get_direction",
            json!({"ball_id": "target-9", "distance": 212.0, "centre_distance": 250.0, "direction": [-1.0, 0.0, 0.0]}),
        );
        manual_inner.set_default(
            "get_flight_input",
            json!({"assisted_flight": false, "suppressed": false, "throttle": 0.0, "forward": [1.0, 0.0, 0.0], "guided": {"flight": null, "last_end": "arrived"}}),
        );
        manual_inner.set_default("set_flight_mode", json!({"assisted": false}));
        manual_inner.set_default("set_flight_input", json!({"ok": true}));
        manual_inner.set_default("set_throttle", json!({"ok": true}));
        manual_inner.set_default("stop", json!({"ok": true}));
        let mut manual = SleepingMock(manual_inner);
        let err = rendezvous_with_ship(&mut manual, "target-9", 70.0, 75.0, false, 0.0, &opts)
            .await
            .unwrap_err();
        assert!(err.is::<NoWay>(), "{err:#}");
        let msg = err.to_string();
        assert!(
            msg.contains("rendezvous_no_rotation_authority")
                && msg.contains("no online Thruster")
                && msg.contains("pitch=")
                && msg.contains("yaw="),
            "expected rotation-authority diagnostic, got: {msg}"
        );

        // 2. Guided align fallback: guided flight holds throttle 0 with pitch=1.0 yaw=-1.0 and
        //    unchanged forward/position -> fails fast with rendezvous_no_rotation_authority.
        let mut guided_inner = MockClient::new();
        seed_safe_space(&mut guided_inner);
        guided_inner.set_default("list_modules", json!({"modules": [
            {"module_id": 11, "type_name": "Thruster", "online": false}
        ]}));
        guided_inner.set_default(
            "get_ship_state",
            json!({"ball_id": "self-1", "position": [100.0, 0.0, 0.0], "speed": 0.0, "max_speed": 45.0, "in_space": true}),
        );
        guided_inner.set_default(
            "get_direction",
            json!({"ball_id": "target-9", "distance": 212.0, "centre_distance": 250.0, "direction": [-1.0, 0.0, 0.0]}),
        );
        guided_inner.push_reply("get_flight_input", json!({"suppressed": false, "throttle": 0.0, "guided": {"flight": null}}));
        guided_inner.set_default(
            "get_flight_input",
            json!({"suppressed": false, "throttle": 0.0, "pitch": 1.0, "yaw": -1.0, "forward": [0.1, 0.99, -0.07], "guided": {"flight": "fly_to", "detours": 0}}),
        );
        guided_inner.set_default("fly_to", json!({"issued": true}));
        guided_inner.set_default("stop", json!({"ok": true}));
        let mut guided = SleepingMock(guided_inner);
        let gerr = steer_to_object(&mut guided, "target-9", 70.0, 0.0, &opts)
            .await
            .unwrap_err();
        assert!(gerr.is::<NoWay>(), "{gerr:#}");
        let gmsg = gerr.to_string();
        assert!(
            gmsg.contains("rendezvous_no_rotation_authority") && gmsg.contains("1 offline"),
            "expected guided align rotation-authority diagnostic, got: {gmsg}"
        );
    }
}

mod gate_tests {
    use gmind_client::catalog::WALLET_COMMANDS;
    use anyhow::{Result, bail};
    use ghost_world::atlas::Atlas;
    use ghost_world::safety_filter::{LiveOccluder, WorldState};
    use ghost_world::shapes::{Vec3, add, dot, norm, normalize, scale, sub};
    use gmind_client::GhostClient;
    use gmind_mission::exec::ExecContext;
    use gmind_mission::exec::escape::Interrupted;
    use gmind_mission::exec::nav::NoWay;
    use gmind_mission::runner::RunOptions;
    use gmind_mission::safety::{SafetyLimits, SafetySnapshot, SafetyVerdict, read_safety_snapshot};
    use gmind_mission::step::{MissionStep, Step, Target, parse_mission_str};
    use serde_json::{Value, json};
    use std::collections::{BTreeMap, HashSet};
    use std::sync::Arc;
    use std::time::Duration;
    use tokio::time::Instant;
    use gmind_mission::exec::gate::*;
    use gmind_client::MockClient;

    #[tokio::test]
    async fn guarded_client_enforces_runtime_scopes_and_blocks_wallet_rpcs() {
        let mut mock = MockClient::new();
        mock.set_default("get_ship_state", json!({"in_space": true}));
        mock.set_default("fly_to", json!({"ok": true}));
        mock.set_default("stop", json!({}));

        let options = RunOptions {
            allowed_scopes: vec!["observe".into(), "nav".into()],
            ..RunOptions::default()
        };
        let mut gate = GuardedClient::new(&mut mock, &options, false);

        // Declared observe + nav commands pass.
        assert!(gate.call("get_ship_state", json!({})).await.is_ok());
        assert!(gate.call("fly_to", json!({"ball_id": 0, "x": 1.0, "y": 0.0, "z": 0.0})).await.is_ok());
        assert!(gate.call("stop", json!({})).await.is_ok());

        // Undeclared industry, cargo, ship (including deactivate_module for Displacement Shield),
        // and combat commands are refused at runtime.
        let ind_err = gate.call("start_job", json!({})).await.unwrap_err().to_string();
        assert!(ind_err.contains("needs scope \"industry\""), "{ind_err}");
        let cargo_err = gate.call("jettison", json!({})).await.unwrap_err().to_string();
        assert!(cargo_err.contains("needs scope \"cargo\""), "{cargo_err}");
        let shield_err = gate
            .call("deactivate_module", json!({"module_id": 1}))
            .await
            .unwrap_err()
            .to_string();
        assert!(shield_err.contains("needs scope \"ship\""), "{shield_err}");

        // Wallet commands are refused even when wallet is in allowed_scopes.
        let wallet_opts = RunOptions {
            allowed_scopes: vec!["observe".into(), "wallet".into()],
            ..RunOptions::default()
        };
        let mut wallet_gate = GuardedClient::new(&mut mock, &wallet_opts, false);
        for cmd in WALLET_COMMANDS {
            let err = wallet_gate.call(cmd, json!({})).await.unwrap_err().to_string();
            assert!(err.contains("wallet command"), "{cmd}: {err}");
        }
    }

    #[tokio::test]
    async fn guarded_client_latches_cut_even_if_step_ignores_error() {
        let signals = Arc::new(gmind_mission::daemon::EventSignals::new());
        signals.ingest(&json!({"event": "locked_by", "payload": {}}), None);
        let mut mock = MockClient::new();
        mock.set_default("stop", json!({}));
        mock.set_default("fly_to", json!({}));

        let options = RunOptions {
            signals: Some(Arc::clone(&signals)),
            ..RunOptions::default()
        };
        let mut gate = GuardedClient::new(&mut mock, &options, false);
        let first = gate.call("fly_to", json!({})).await.unwrap_err();
        assert!(first.is::<Interrupted>(), "{first:#}");
        assert!(matches!(gate.cut_reason(), Some(CutReason::Safety(_))));

        // Even after clearing signals, the latched cut blocks all non-neutralizing calls
        // (including deactivate_module), while set_module_online(online=false) still disarms guns.
        signals.take_locked();
        let second = gate.call("get_ship_state", json!({})).await.unwrap_err();
        assert!(second.is::<Interrupted>(), "{second:#}");
        let deact = gate.call("deactivate_module", json!({"module_id": 1})).await.unwrap_err();
        assert!(deact.is::<Interrupted>(), "{deact:#}");
        assert_eq!(mock.history().len(), 1, "only the single neutralizing stop should reach the game");
        assert_eq!(mock.history()[0].command, "stop");
    }

    #[tokio::test(start_paused = true)]
    async fn shield_up_proceeds_under_lock_while_shield_down_requires_ship_scope() {
        use gmind_testgame::leap_game::{LeapGame, Shield};
        use gmind_mission::runner::execute_step;
        use gmind_mission::step::Step;

        // Raising the Displacement Shield must still succeed when locked by another ship.
        let mut game = LeapGame::new([0.0; 3], [100_000.0, 0.0, 0.0], 0.0);
        (game.sunny_k, game.shield) = (200.0, Some(Shield::down()));
        game.signals.ingest(&json!({"event": "locked_by", "payload": {}}), None);
        let opts = RunOptions {
            signals: Some(Arc::clone(&game.signals)),
            allowed_scopes: vec!["observe".into(), "ship".into()],
            ..RunOptions::default()
        };
        let raised = execute_step(&mut game, &Step::Shield { up: true, beside_parked: None }, 0.0, &opts).await;
        assert!(raised.is_ok() && game.is_shielded(), "{raised:?}");

        // Lowering the shield without `ship` scope is refused at the runtime scope gate.
        let no_ship = RunOptions {
            allowed_scopes: vec!["observe".into(), "nav".into()],
            ..RunOptions::default()
        };
        let err = execute_step(&mut game, &Step::Shield { up: false, beside_parked: None }, 0.0, &no_ship)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("needs scope \"ship\""), "{err}");
        assert!(game.is_shielded(), "shield must remain up when ship scope is absent");
    }

    #[tokio::test(start_paused = true)]
    async fn latched_cut_releases_active_leap_via_stop_without_deactivate_module() {
        use gmind_testgame::leap_game::{LEAP_ID, LeapGame};

        let mut game = LeapGame::new([0.0; 3], [100_000.0, 0.0, 0.0], 0.0);
        game.sunny_k = 200.0;
        game.call("activate_module", json!({"module_id": LEAP_ID})).await.unwrap();
        assert!(game.leaping());

        game.signals.ingest(&json!({"event": "locked_by", "payload": {}}), None);
        let opts = RunOptions {
            signals: Some(Arc::clone(&game.signals)),
            allowed_scopes: vec!["observe".into(), "nav".into(), "ship".into()],
            ..RunOptions::default()
        };
        let mut gate = GuardedClient::new(&mut game, &opts, false);
        let err = gate.call("fly_to", json!({"ball_id": 0, "x": 1.0, "y": 0.0, "z": 0.0})).await.unwrap_err();
        assert!(err.is::<Interrupted>(), "{err:#}");
        // Attempting deactivate_module after the latched cut is blocked, yet the single `stop`
        // emitted when latching the cut already released the active Leap cleanly.
        let deact = gate.call("deactivate_module", json!({"module_id": LEAP_ID})).await.unwrap_err();
        assert!(deact.is::<Interrupted>(), "{deact:#}");
        drop(gate);
        assert!(!game.leaping(), "stop on latched cut must release an active Leap cleanly");
    }

    #[test]
    fn evaluate_step_safety_catches_strain_and_corruption_via_safety_filter_chain() {
        let mut snap = gmind_mission::safety::snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 1, "position": [0.0, 0.0, 0.0], "speed": 0.0}),
            &json!({"external": 2.7, "internal": 120.0, "overheat_at": 500.0}),
            &json!({"shell_points": 4.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 2100.0, "hull_damage": 0.0, "capacitor": 200.0, "capacitor_capacity": 250.0, "fuel": 500.0}),
            &json!({"ships": []}),
            &SafetyLimits::default(),
        );
        assert_eq!(
            evaluate_step_safety(&snap, 0.0, &SafetyLimits::default(), None, None),
            SafetyVerdict::Safe
        );
        snap.strain_triggered = true;
        snap.strain_grace = 0.9;
        let verdict = evaluate_step_safety(&snap, 0.0, &SafetyLimits::default(), None, None);
        assert!(!verdict.is_safe(), "StrainAndCorruption contact must fire inside steps");
    }

    #[test]
    fn exec_modules_do_not_call_legacy_evaluate_inflight_or_combat_signal() {
        let crates_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("crates dir");
        for krate in ["gmind-nav", "gmind-industry", "gmind-combat", "gmind-mission"] {
            let exec_dir = crates_dir.join(krate).join("src/exec");
            if !exec_dir.exists() {
                continue;
            }
            for entry in std::fs::read_dir(&exec_dir).unwrap() {
                let path = entry.unwrap().path();
                if path.extension().and_then(|s| s.to_str()) != Some("rs") {
                    continue;
                }
                let name = path.file_name().unwrap().to_str().unwrap();
                if matches!(name, "gate.rs" | "escape.rs" | "interrupted.rs") || name.ends_with("_game.rs") {
                    continue;
                }
                let raw = std::fs::read_to_string(&path).unwrap();
                let prod = raw.split("#[cfg(test)]").next().unwrap_or(&raw);
                assert!(
                    !prod.contains("evaluate_inflight"),
                    "{krate}/{name} still references legacy evaluate_inflight"
                );
                assert!(
                    !prod.contains("check_stop_or_combat_signal"),
                    "{krate}/{name} still references check_stop_or_combat_signal"
                );
                assert!(
                    !prod.contains("combat_signal("),
                    "{krate}/{name} directly calls combat_signal instead of exec::gate"
                );
                assert!(
                    !prod.contains("evaluate_step_safety("),
                    "{krate}/{name} directly calls evaluate_step_safety instead of check_step_snapshot / verify_snapshot"
                );
            }
        }
    }

    #[test]
    fn check_step_snapshot_tracks_repair_and_preserves_pipe1_player_and_hull_low_signals() {
        use gmind_mission::daemon::EventSignals;
        use gmind_testgame::leap_game::LeapGame;
        use std::sync::Arc;

        let make_snap = |hull_damage: f64, stands_raiders: bool| {
            let mut snap = gmind_mission::safety::snapshot_from_values(
                &json!({"in_space": true, "ball_id": "self-1", "ship_item_id": 7, "solar_system_id": 1, "position": [0.0, 0.0, 0.0], "speed": 0.0}),
                &json!({"external": 2.7, "internal": 120.0, "overheat_at": 500.0}),
                &json!({"shell_points": 4.0, "shell_points_cap": 100.0}),
                &json!({"hull_hp": 2100.0, "hull_damage": hull_damage, "capacitor": 200.0, "capacitor_capacity": 250.0, "fuel": 500.0}),
                &json!({"ships": []}),
                &SafetyLimits::default(),
            );
            snap.stands_raiders = stands_raiders;
            snap
        };

        // 1. Stand 200 HP harmless feral hit -> repair to 0 HP -> unlisted 150 HP hit MUST refuse.
        let mut client = LeapGame::new([0.0; 3], [1.0, 0.0, 0.0], 0.0);
        let limits = SafetyLimits { stands_raiders: true, ..SafetyLimits::default() };
        let options = RunOptions { limits: limits.clone(), ..RunOptions::default() };
        assert!(check_step_snapshot(&mut client, &make_snap(200.0, true), 0.0, &limits, &options).is_ok());
        assert!(check_step_snapshot(&mut client, &make_snap(0.0, false), 0.0, &limits, &options).is_ok());
        let err = check_step_snapshot(&mut client, &make_snap(150.0, false), 0.0, &limits, &options).unwrap_err();
        assert!(
            err.iter().any(|r| r.contains("hull damage increased from 0.0 to 150.0")),
            "expected hull-damage refusal after repair, got {err:?}"
        );
        // Kept hull_base preserves base = 0.0 so the daemon loop also sees hull_damage_rose.
        let kept = client.kept().unwrap();
        let saved = kept.hull_base.as_ref().unwrap();
        assert_eq!((saved.base_hull, saved.last_hull), (0.0, 150.0));
        drop(kept);

        // A retry step starting with higher baseline (150.0) resets past the earlier aborted step's 0.0 baseline.
        assert!(check_step_snapshot(&mut client, &make_snap(150.0, false), 150.0, &limits, &options).is_ok());

        // 2. Pipe 1 hull_low while stands_raiders == true MUST refuse and MUST NOT wipe hull_low.
        let mut client = LeapGame::new([0.0; 3], [1.0, 0.0, 0.0], 0.0);
        let signals = Arc::new(EventSignals::default());
        let options = RunOptions { signals: Some(Arc::clone(&signals)), limits: limits.clone(), ..RunOptions::default() };
        signals.ingest(&json!({"event": "hull_low", "payload": {}}), None);
        let err = check_step_snapshot(&mut client, &make_snap(200.0, true), 0.0, &limits, &options).unwrap_err();
        assert!(err.iter().any(|r| r.contains("hull_low")), "{err:?}");
        assert!(signals.tells_of_hull_low(), "hull_low must not be wiped");

        // 3. Pipe 1 player locked_by racing in while stands_raiders == true MUST refuse and survive.
        let mut client = LeapGame::new([0.0; 3], [1.0, 0.0, 0.0], 0.0);
        let signals = Arc::new(EventSignals::default());
        let options = RunOptions { signals: Some(Arc::clone(&signals)), limits: limits.clone(), ..RunOptions::default() };
        signals.ingest(&json!({"event": "locked_by", "payload": {"ball_id": "p-stranger"}}), None);
        let err = check_step_snapshot(&mut client, &make_snap(0.0, true), 0.0, &limits, &options).unwrap_err();
        assert!(err.iter().any(|r| r.contains("locked")), "{err:?}");
        assert!(signals.tells_of_lock(), "player locked_by must not be wiped");

        // 4. Pipe 1 player-weapon combat hit racing in while stands_raiders == true MUST refuse.
        let mut client = LeapGame::new([0.0; 3], [1.0, 0.0, 0.0], 0.0);
        let signals = Arc::new(EventSignals::default());
        let options = RunOptions { signals: Some(Arc::clone(&signals)), limits: limits.clone(), ..RunOptions::default() };
        signals.ingest(
            &json!({"event": "game_message", "payload": {"kind": "combat", "text": "26 from Stranger [TAG] - Cutting Laser - Hits"}}),
            None,
        );
        let err = check_step_snapshot(&mut client, &make_snap(0.0, true), 0.0, &limits, &options).unwrap_err();
        assert!(err.iter().any(|r| r.contains("under active fire")), "{err:?}");
        assert!(signals.tells_of_hit(), "player combat hit must not be wiped");

        // 5. Pipe 1 locked_by with no raiders (stands_raiders == false) while limits.stands_raiders == true MUST refuse.
        let mut client = LeapGame::new([0.0; 3], [1.0, 0.0, 0.0], 0.0);
        let signals = Arc::new(EventSignals::default());
        let options = RunOptions { signals: Some(Arc::clone(&signals)), limits: limits.clone(), ..RunOptions::default() };
        signals.ingest(&json!({"event": "locked_by", "payload": {"ball_id": "p-stranger"}}), None);
        let err = check_step_snapshot(&mut client, &make_snap(0.0, false), 0.0, &limits, &options).unwrap_err();
        assert!(err.iter().any(|r| r.contains("locked")), "{err:?}");

        // 6. Close Mycena (within 15 km, so NOT in feed.harmless(), yet raid.must_leave() == false
        //    so snap.stands_raiders == true) sending locked_by/attacked_by MUST NOT falsely abort.
        let mut client = LeapGame::new([0.0; 3], [1.0, 0.0, 0.0], 0.0);
        let signals = Arc::new(EventSignals::default());
        let options = RunOptions { signals: Some(Arc::clone(&signals)), limits: limits.clone(), ..RunOptions::default() };
        let mut snap = make_snap(0.0, true);
        snap.npcs.push(gmind_mission::safety::NearbyShipSummary {
            ball_id: "npc-mycena".into(),
            name: String::new(),
            ship_name: String::new(),
            type_name: "Frail Mycena".into(),
            npc: true,
            empty_hull: false,
            distance_m: 10_000.0,
            speed_mps: 40.0,
            speed_known: true,
            closing: false,
            attacking_me: true,
            targeting_me: true,
            pilot_id: None,
            friend: false,
            tribe_member: false,
            attacks_from_afar: false,
            position: None,
            target_shield: None,
        });
        signals.ingest(&json!({"event": "locked_by", "payload": {"ball_id": "npc-mycena"}}), None);
        signals.ingest(&json!({"event": "attacked_by", "payload": {"ball_id": "npc-mycena"}}), None);
        assert!(check_step_snapshot(&mut client, &snap, 0.0, &limits, &options).is_ok());
        assert!(!signals.tells_of_lock() && !signals.tells_of_hit());
    }

    #[tokio::test]
    async fn check_step_snapshot_absorbs_minor_tribe_graze_and_aborts_when_damage_escalates() {
        use gmind_mission::daemon::EventSignals;
        use gmind_testgame::leap_game::LeapGame;

        let mut client = LeapGame::new([0.0; 3], [1.0, 0.0, 0.0], 0.0);
        let signals = Arc::new(EventSignals::default());
        let limits = SafetyLimits::default();
        let options = RunOptions {
            signals: Some(Arc::clone(&signals)),
            limits: limits.clone(),
            ..RunOptions::default()
        };
        let tribe_ship = gmind_mission::safety::NearbyShipSummary {
            ball_id: "tribe-1".into(),
            name: "TribeMate".into(),
            ship_name: "MateHull".into(),
            type_name: "Assembly".into(),
            npc: false,
            empty_hull: false,
            distance_m: 2_600.0,
            speed_mps: 10.0,
            speed_known: true,
            closing: false,
            attacking_me: true,
            targeting_me: true,
            pilot_id: Some(77),
            friend: true,
            tribe_member: true,
            attacks_from_afar: false,
            position: None,
            target_shield: None,
        };
        let mut snap = gmind_mission::safety::snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self", "position": [0.0, 0.0, 0.0]}),
            &json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
            &json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 5_677.0, "hull_damage": 93.0}),
            &json!({"ships": []}),
            &limits,
        );
        snap.aggressors.push(tribe_ship.clone());
        snap.all_players.push(tribe_ship);

        signals.ingest(&json!({"event": "attacked_by", "payload": {"ball_id": "tribe-1"}}), None);
        signals.ingest(
            &json!({"event": "game_message", "payload": {"kind": "combat", "text": "93 from TribeMate - Cutting Laser - Hits"}}),
            None,
        );
        assert!(
            check_step_snapshot(&mut client, &snap, 0.0, &limits, &options).is_ok(),
            "minor 1.6% tribe graze must not abort step"
        );
        assert!(!signals.tells_of_hit() && !signals.tells_of_lock());

        // Sustained tribe fire crossing 5% cumulative hull loss (350 / 5,677 = 6.2%) aborts cleanly.
        snap.hull_damage = 350.0;
        let err = check_step_snapshot(&mut client, &snap, 0.0, &limits, &options).unwrap_err();
        assert!(!err.is_empty(), "sustained tribe damage > 5% must abort step");

        // A combat game_message naming a non-tribe shooter alongside a tribe mate MUST fail closed.
        snap.hull_damage = 93.0;
        signals.ingest(&json!({"event": "attacked_by", "payload": {"ball_id": "tribe-1"}}), None);
        signals.ingest(
            &json!({"event": "game_message", "payload": {"kind": "combat", "text": "93 from DistantSniper - Railgun - Hits"}}),
            None,
        );
        let err = check_step_snapshot(&mut client, &snap, 0.0, &limits, &options).unwrap_err();
        assert!(!err.is_empty(), "non-tribe shooter in combat game_message must fail closed");
        assert!(signals.tells_of_hit(), "non-tribe hit flag must stay set after fail-closed refusal");
    }

    #[tokio::test]
    async fn movement_gate_refuses_star_by_id_name_and_coordinates_across_movement_kinds() {
        use gmind_client::MockClient;

        let mut atlas = Atlas::default();
        let sys = atlas.system_mut(30000001);
        sys.system_name = "SYS-STAR".into();
        sys.record_stars(&[[0.0, 0.0, 0.0]], 1_000);
        sys.frostline_m = Some(2.92e10);

        let make_mock = || {
            let mut m = MockClient::new();
            m.set_default(
                "get_ship_state",
                json!({
                    "in_space": true,
                    "ball_id": "self-1",
                    "solar_system_id": 30000001,
                    "position": [1.478e11, 0.0, 0.0],
                    "speed": 0.0
                }),
            );
            m.set_default(
                "get_temperature",
                json!({"external": 66.7, "internal": 60.0, "overheat_at": 500.0}),
            );
            m.set_default(
                "list_landmarks",
                json!({
                    "solar_system_id": 30000001,
                    "solar_system_name": "SYS-STAR",
                    "landmarks": [
                        {"kind": "sun", "ball_id": "40000100", "item_id": 40000100, "name": "SYS-STAR", "position": [0.0, 0.0, 0.0]}
                    ]
                }),
            );
            m.set_default("fly_to", json!({"ok": true}));
            m.set_default("dock", json!({"ok": true}));
            m.set_default("jump", json!({"ok": true}));
            m.set_default("approach", json!({"ok": true}));
            m.set_default("cast_plot", json!({"ok": true}));
            m.set_default("deploy_cast", json!({"ok": true}));
            m
        };

        let opts = RunOptions {
            atlas: Some(atlas.clone()),
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        };

        // 1. Star by ID refused across fly_to, approach, dock, jump, cast_plot, deploy_cast.
        for (cmd, args) in [
            ("fly_to", json!({"ball_id": "40000100", "distance": 200.0})),
            ("approach", json!({"ball_id": "40000100"})),
            ("dock", json!({"ball_id": 40000100})),
            ("jump", json!({"ball_id": "40000100"})),
            ("cast_plot", json!({"target_id": 40000100})),
            ("deploy_cast", json!({"target_id": 40000100})),
        ] {
            let mut m = make_mock();
            let mut gate = GuardedClient::new(&mut m, &opts, false);
            let _ = gate.call("get_ship_state", json!({})).await.unwrap();
            let err = gate
                .call(cmd, args)
                .await
                .expect_err(&format!("{cmd} targeting star ID must be refused"))
                .to_string();
            assert!(err.contains("star"), "{cmd}: {err}");
            assert!(
                m.history().iter().all(|c| c.command != cmd),
                "{cmd} must never reach inner client"
            );
        }

        // 2. Current solar system ID on cast_plot / deploy_cast refused.
        for cmd in ["cast_plot", "deploy_cast"] {
            let mut m = make_mock();
            let mut gate = GuardedClient::new(&mut m, &opts, false);
            let _ = gate.call("get_ship_state", json!({})).await.unwrap();
            let err = gate
                .call(cmd, json!({"target_id": 30000001}))
                .await
                .expect_err(&format!("{cmd} targeting current system ID must be refused"))
                .to_string();
            assert!(err.contains("current solar system"), "{cmd}: {err}");
        }

        // 3. Star coordinates ([0,0,0]) and extreme-heat coordinates ([4.23e8,0,0] = 1,246 K) refused
        //    for fly_to, cast_plot, and deploy_cast.
        for point in [[0.0, 0.0, 0.0], [4.23e8, 0.0, 0.0]] {
            for cmd in ["fly_to", "cast_plot", "deploy_cast"] {
                let mut m = make_mock();
                let mut gate = GuardedClient::new(&mut m, &opts, false);
                let _ = gate.call("get_ship_state", json!({})).await.unwrap();
                let err = gate
                    .call(
                        cmd,
                        json!({"target_id": 0, "x": point[0], "y": point[1], "z": point[2], "distance": 50.0}),
                    )
                    .await
                    .expect_err(&format!("{cmd} to {point:?} must be refused"))
                    .to_string();
                assert!(
                    err.contains("star") || err.contains("extreme star heat"),
                    "{cmd} {point:?}: {err}"
                );
            }
        }

        // 4. Escape exception: a ship ALREADY in 1,246 K star heat fleeing to a cooler point
        //    ([8.0e8, 0, 0] = 906 K < 1,246 K) is allowed, while moving closer to the star is refused.
        let mut flee_mock = make_mock();
        flee_mock.set_default(
            "get_ship_state",
            json!({
                "in_space": true,
                "ball_id": "self-1",
                "solar_system_id": 30000001,
                "position": [4.23e8, 0.0, 0.0],
                "speed": 0.0
            }),
        );
        let flee_opts = RunOptions {
            atlas: Some(atlas),
            is_fleeing: true,
            ..RunOptions::default()
        };
        let mut flee_gate = GuardedClient::new(&mut flee_mock, &flee_opts, false);
        let _ = flee_gate.call("get_ship_state", json!({})).await.unwrap();
        assert!(
            flee_gate
                .call(
                    "fly_to",
                    json!({"ball_id": 0, "x": 8.0e8, "y": 0.0, "z": 0.0, "distance": 50.0})
                )
                .await
                .is_ok(),
            "escape moving strictly farther/cooler from star must be allowed"
        );
        assert!(
            flee_gate
                .call(
                    "fly_to",
                    json!({"ball_id": 0, "x": 2.0e8, "y": 0.0, "z": 0.0, "distance": 50.0})
                )
                .await
                .is_err(),
            "even during escape, moving closer/hotter toward the star must be refused"
        );

        // 5. Filtered list_landmarks({"kind": "stargate"}) must NOT suppress the sun lookup, and
        //    switching solar_system_id must clear external_k / ignore stale pre-jump position so
        //    the previous system's heat never poisons the new system's frostline.
        let mut seq_mock = MockClient::new();
        seq_mock.set_default("fly_to", json!({"ok": true}));
        seq_mock.push_reply(
            "get_ship_state",
            json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 30000001, "position": [1.0e11, 0.0, 0.0], "speed": 0.0}),
        );
        // Second get_ship_state switches to system 30000002 while still carrying the old position.
        seq_mock.push_reply(
            "get_ship_state",
            json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 30000002, "position": [1.0e11, 0.0, 0.0], "speed": 0.0}),
        );
        seq_mock.push_reply(
            "get_temperature",
            json!({"external": 600.0, "internal": 100.0, "overheat_at": 500.0}),
        );
        // First list_landmarks is stargate-only (no suns).
        seq_mock.push_reply(
            "list_landmarks",
            json!({"landmarks": [{"kind": "stargate", "ball_id": "60000100", "name": "SYS-B", "position": [1.0e12, 0.0, 0.0]}]}),
        );
        // Next list_landmarks (triggered by GuardedClient's sun lookup) returns the star.
        seq_mock.set_default(
            "list_landmarks",
            json!({"landmarks": [{"kind": "sun", "ball_id": "40000100", "item_id": 40000100, "name": "SYS-A", "position": [0.0, 0.0, 0.0]}]}),
        );
        let plain_opts = RunOptions::default();
        let mut seq_gate = GuardedClient::new(&mut seq_mock, &plain_opts, false);
        let _ = seq_gate.call("get_ship_state", json!({})).await.unwrap();
        let _ = seq_gate.call("get_temperature", json!({})).await.unwrap();
        let _ = seq_gate
            .call("list_landmarks", json!({"kind": "stargate"}))
            .await
            .unwrap();
        let star_err = seq_gate
            .call("fly_to", json!({"ball_id": "40000100", "distance": 200.0}))
            .await
            .expect_err("stargate-only list_landmarks must not suppress star lookup")
            .to_string();
        assert!(star_err.contains("star"), "{star_err}");

        // Now jump to system 30000002 while get_ship_state still carries the old position [1e11,0,0]
        // and external_k from system 30000001 was 600 K (which would imply frostline 1.6e12 m!).
        // A safe fly_to at [5e10, 0, 0] in cold system 30000002 must NOT be poisoned by system 1's 600 K.
        let _ = seq_gate.call("get_ship_state", json!({})).await.unwrap();
        assert!(
            seq_gate
                .call("fly_to", json!({"ball_id": 0, "x": 5.0e10, "y": 0.0, "z": 0.0, "distance": 50.0}))
                .await
                .is_ok(),
            "old system external_k and stale pre-jump pos must not poison new system frostline"
        );
    }
}

mod scan_tests {
    use gmind_mission::resolve::object_ball_id;
    use anyhow::{Result, bail};
    use ghost_world::atlas::Atlas;
    use ghost_world::safety_filter::{LiveOccluder, WorldState};
    use ghost_world::shapes::{Vec3, add, normalize, scale, sub};
    use gmind_client::{GhostClient, MockClient};
    use gmind_mission::exec::ExecContext;
    use gmind_mission::exec::escape::Interrupted;
    use gmind_mission::exec::nav::NoWay;
    use gmind_mission::safety::{SafetyLimits, SafetySnapshot, SafetyVerdict, read_safety_snapshot};
    use gmind_mission::step::{MissionStep, Step, Target};
    use serde_json::{Value, json};
    use std::collections::{BTreeMap, HashSet};
    use std::time::Duration;
    use tokio::time::Instant;
    use gmind_mission::exec::scan::*;
    use gmind_testgame::leap_game::{LeapGame, SCANNER_ID};
    use gmind_mission::runner::{RunOptions, run_mission};
    use gmind_mission::step::parse_mission_str;
    use ghost_world::shapes::{dot, norm};
    use std::collections::VecDeque;
    use std::sync::Arc;

    #[test]
    fn all_around_directions_cover_full_sphere_within_45_deg() {
        let dirs = all_around_directions();
        assert_eq!(dirs.len(), 10);
        for d in &dirs {
            assert!((norm(*d) - 1.0).abs() < 1e-9, "not unit length: {d:?}");
        }
        // Y is up: cones 8 (+Y) and 9 (-Y) are the two polar cones, placed last by default.
        assert_eq!(dirs[8], [0.0, 1.0, 0.0]);
        assert_eq!(dirs[9], [0.0, -1.0, 0.0]);
        for (idx, d) in dirs[..8].iter().enumerate() {
            assert!(
                d[1].abs() < 0.5,
                "plane cone {idx} should sit near X-Z plane (25 deg), got {d:?}"
            );
        }
        // Every direction on the X-Z system plane is covered within 34 deg (< 45 deg) by cones
        // 0..8 alone (worst azimuth midpoint is acos(cos(25)*cos(22.5)) = 33.1 deg).
        for k in 0..360 {
            let a = f64::from(k).to_radians();
            let p = [a.cos(), 0.0, a.sin()];
            let best_plane = dirs[..8].iter().map(|d| dot(p, *d)).fold(-1.0_f64, f64::max);
            let deg = best_plane.clamp(-1.0, 1.0).acos().to_degrees();
            assert!(deg < 34.0, "X-Z plane angle {k} deg uncovered by plane cones ({deg:.2} deg)");
        }
        let n = 20_000usize;
        let phi = (1.0 + 5.0_f64.sqrt()) / 2.0;
        let mut worst_cos = 1.0_f64;
        for i in 0..n {
            let z = 1.0 - 2.0 * (i as f64 + 0.5) / n as f64;
            let r = (1.0 - z * z).max(0.0).sqrt();
            let theta = std::f64::consts::TAU * i as f64 / phi;
            let p = [r * theta.cos(), r * theta.sin(), z];
            let best = dirs.iter().map(|d| dot(p, *d)).fold(-1.0_f64, f64::max);
            worst_cos = worst_cos.min(best);
        }
        let worst_deg = worst_cos.clamp(-1.0, 1.0).acos().to_degrees();
        assert!(worst_deg < 43.0, "worst uncovered angle {worst_deg:.2} deg exceeds 43 deg");
    }

    #[test]
    fn rank_scan_cones_puts_contacts_then_hints_then_plane_then_y_poles_last() {
        let dirs = all_around_directions();

        // With nothing known, all 8 X-Z plane cones come first and +Y/-Y poles (8, 9) are last.
        assert_eq!(rank_scan_cones(&[], &[]), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);

        // Recent contact beats hints, multiple hints beat single hint, unhinted plane cones come
        // before unhinted Y poles.
        let order = rank_scan_cones(
            &[dirs[3]],
            &[dirs[6], dirs[6], dirs[1]],
        );
        assert_eq!(order[0], 3, "contact cone must rank first: {order:?}");
        assert_eq!(order[1], 6, "multi-hint cone must rank second: {order:?}");
        assert_eq!(order[2], 1, "single-hint cone must rank third: {order:?}");
        assert_eq!(&order[8..], &[8, 9], "unhinted Y poles must remain last: {order:?}");

        // A real hint straight up (+Y) does promote cone 8 while leaving -Y (9) last.
        let up_order = rank_scan_cones(&[], &[[0.0, 1.0, 0.0]]);
        assert_eq!(up_order[0], 8, "hinted +Y cone must move to front: {up_order:?}");
        assert_eq!(up_order[9], 9, "unhinted -Y cone must remain last: {up_order:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn gather_scan_cone_ranking_uses_in_reach_hints_and_ignores_far_landmarks() {
        let dirs = all_around_directions();
        let mut mock = gmind_client::MockClient::new();
        // Unresolved signature within reach in cone 5; resolved signature in cone 2 (ignored);
        // far signature beyond SCAN_HINT_REACH_M in cone 9 (-Y, ignored).
        mock.set_default(
            "list_signatures",
            json!({
                "signatures": [
                    {"scan_id": "1", "distance": 250_000.0, "direction": dirs[5], "resolved": false},
                    {"scan_id": "2", "distance": 150_000.0, "direction": dirs[2], "resolved": true},
                    {"scan_id": "3", "distance": 2_500_000.0, "direction": dirs[9], "resolved": false}
                ]
            }),
        );
        // Atlas has an in-reach landmark in cone 7 (180 km) and a far landmark in cone 8 (+Y, 5,000 km).
        let mut atlas = ghost_world::atlas::Atlas::default();
        let sys = atlas.system_mut(30_000_001);
        sys.landmarks.push(ghost_world::atlas::AtlasLandmark {
            kind: "gate".into(),
            name: "Near Gate".into(),
            position: [dirs[7][0] * 180_000.0, dirs[7][1] * 180_000.0, dirs[7][2] * 180_000.0],
            to_system_id: None,
            to_system_name: None,
            radius_m: None,
            frostline_m: None,
            sun_frostline_m: None,
        });
        sys.landmarks.push(ghost_world::atlas::AtlasLandmark {
            kind: "planet".into(),
            name: "Far Planet".into(),
            position: [0.0, 5_000_000.0, 0.0],
            to_system_id: None,
            to_system_name: None,
            radius_m: None,
            frostline_m: None,
            sun_frostline_m: None,
        });

        let opts = RunOptions {
            atlas: Some(atlas),
            ..RunOptions::default()
        };
        let ctx = ExecContext::new(0.0, &opts);
        let order = gather_scan_cone_ranking(&mut mock, &ctx, Some(30_000_001), Some([0.0; 3]), &[]).await;
        assert!(
            order[..2].contains(&5) && order[..2].contains(&7),
            "expected in-reach signature (5) and landmark (7) in top 2, got {order:?}"
        );
        assert_eq!(
            &order[8..],
            &[8, 9],
            "far landmark (+Y, 5000 km) and far signature (-Y, 2500 km) must not promote poles: {order:?}"
        );
    }

    /// Minimal client simulating a far player ship that only appears briefly on `object_added`
    /// during cone #4 and drops back out of `list_ships` before `scan_finished`.
    struct ScanMock {
        scans: Vec<[f64; 3]>,
        pending_events: VecDeque<Value>,
        transient_visible: bool,
        energy_fail_once: bool,
        burst_count_on_cone_1: usize,
        timeout_cone_1: bool,
        timeout_all: bool,
        cloaked: bool,
        throttle_calls: Vec<f64>,
        list_ships_calls: usize,
        refuse_reason: Option<(&'static str, &'static str)>,
        modules: Vec<Value>,
    }

    impl ScanMock {
        fn new() -> Self {
            Self {
                scans: Vec::new(),
                pending_events: VecDeque::new(),
                transient_visible: false,
                energy_fail_once: false,
                burst_count_on_cone_1: 0,
                timeout_cone_1: false,
                timeout_all: false,
                cloaked: false,
                throttle_calls: Vec::new(),
                list_ships_calls: 0,
                refuse_reason: None,
                modules: vec![
                    json!({"module_id": SCANNER_ID, "type_name": "Directional Scanner", "online": true}),
                    json!({"module_id": 106, "type_name": "Gravity Sensor", "online": true}),
                ],
            }
        }
    }

    impl GhostClient for ScanMock {
        type Beside = gmind_client::MockClient;

        async fn call(&mut self, command: &str, arguments: Value) -> Result<Value> {
            match command {
                "list_modules" => Ok(json!({"modules": self.modules})),
                "get_ship_state" => {
                    let moving = self.throttle_calls.last().copied().unwrap_or(0.0).abs() > 0.01;
                    Ok(json!({
                        "in_space": true,
                        "solar_system_id": 30000001,
                        "position": [0.0, 0.0, 0.0],
                        "speed": if moving { 5.0 } else { 0.0 },
                        "mode_name": if moving { "manual" } else { "stop" },
                        "velocity": [0.0, 0.0, 0.0],
                        "hull_damage": 0.0,
                        "hull_hp": 2100.0,
                    }))
                }
                "get_vitals" => Ok(json!({
                    "in_space": true,
                    "capacitor": 500.0,
                    "max_capacitor": 600.0,
                    "hull_damage": 0.0,
                    "hull_hp": 2100.0,
                })),
                "get_temperature" => Ok(json!({"external_k": 20.0, "internal_k": 290.0, "overheat_at": 600.0})),
                "get_shell_status" => Ok(json!({"injuries": 0.0, "strain": 0.0, "corruption": 0.0})),
                "list_ships" => {
                    self.list_ships_calls += 1;
                    let mut ships = vec![
                        json!({
                            "ball_id": "2001",
                            "name": "Manned Hull",
                            "type_name": "Skiff",
                            "npc": false,
                            "pilot_name": "Alice",
                            "pilot_id": 1001,
                            "owner_name": "Alice",
                            "owner_id": 1001,
                            "distance": 180000.0,
                        }),
                        json!({
                            "ball_id": "2002",
                            "name": "Parked Mule",
                            "type_name": "Barge",
                            "npc": false,
                            "pilot_id": null,
                            "owner_name": "Bob",
                            "owner_id": 1002,
                            "distance": 420000.0,
                        }),
                        json!({
                            "ball_id": "3001",
                            "name": "Frail Mycena",
                            "type_name": "Frail Mycena",
                            "npc": true,
                            "distance": 90000.0,
                        }),
                    ];
                    if self.transient_visible {
                        ships.push(json!({
                            "ball_id": "2003",
                            "name": "Far Scout",
                            "type_name": "Needle",
                            "npc": false,
                            "pilot_name": "Cara",
                            "pilot_id": 1003,
                            "owner_name": "Cara",
                            "owner_id": 1003,
                            "distance": 1250000.0,
                        }));
                    }
                    Ok(json!({"ships": ships}))
                }
                "get_direction" => match arguments["ball_id"].as_str() {
                    Some("2001") => Ok(json!({"direction": [1.0, 0.0, 0.0], "centre_distance": 180000.0})),
                    Some("2002") => Ok(json!({"direction": [0.0, 1.0, 0.0], "centre_distance": 420000.0})),
                    Some("2003") if self.transient_visible => {
                        Ok(json!({"direction": [0.0, 0.0, -1.0], "centre_distance": 1250000.0}))
                    }
                    _ => bail!("No object"),
                },
                "set_throttle" => {
                    let frac = arguments["fraction"].as_f64().unwrap_or(0.0);
                    self.throttle_calls.push(frac);
                    if frac.abs() > 0.01 {
                        self.cloaked = false;
                        self.refuse_reason = None;
                    }
                    Ok(json!({"issued": true, "requested_fraction": frac}))
                }
                "stop" => Ok(json!({"issued": true})),
                "directional_scan" => {
                    assert_eq!(arguments["module_id"], json!(SCANNER_ID));
                    assert_eq!(arguments["angle"], json!(45.0));
                    let aim = [
                        arguments["x"].as_f64().unwrap(),
                        arguments["y"].as_f64().unwrap(),
                        arguments["z"].as_f64().unwrap(),
                    ];
                    self.scans.push(aim);
                    if self.cloaked {
                        self.refuse_reason = Some((
                            "REFUSED",
                            "Interference from the cloaking you are doing is preventing your systems from functioning at this time.",
                        ));
                        self.pending_events.push_back(json!({
                            "event": "scan_finished",
                            "payload": {"outcome": "failed", "reason": "REFUSED"},
                        }));
                    } else if let Some((reason, _)) = self.refuse_reason {
                        self.pending_events.push_back(json!({
                            "event": "scan_finished",
                            "payload": {"outcome": "failed", "reason": reason},
                        }));
                    } else if self.energy_fail_once && self.scans.len() == 2 {
                        self.energy_fail_once = false;
                        self.pending_events.push_back(json!({
                            "event": "scan_finished",
                            "payload": {"outcome": "failed", "reason": "NOT_ENOUGH_ENERGY"},
                        }));
                    } else if self.timeout_all || (self.timeout_cone_1 && self.scans.len() == 1) {
                        // Emit nothing so the cone times out without scan_finished.
                    } else {
                        if self.scans.len() == 1 {
                            for _ in 0..self.burst_count_on_cone_1 {
                                self.pending_events.push_back(json!({"event": "object_added"}));
                            }
                        }
                        if self.scans.len() == 4 {
                            self.pending_events.push_back(json!({"event": "object_added"}));
                        }
                        self.pending_events.push_back(json!({
                            "event": "scan_finished",
                            "payload": {"outcome": "finished"},
                        }));
                    }
                    Ok(json!({"issued": true}))
                }
                _ => Ok(json!({})),
            }
        }

        async fn beside(&self) -> Result<Self::Beside> {
            bail!("not needed in ScanMock")
        }

        fn holds_lease(&self) -> bool {
            true
        }

        async fn try_claim(&mut self, _: &str, _: u32) -> Result<Value> {
            Ok(json!({"granted": true}))
        }

        async fn release(&mut self) -> Result<()> {
            Ok(())
        }

        async fn wait_event(&mut self, names: &[&str], timeout: Duration) -> Result<Option<Value>> {
            if !names.is_empty()
                && let Some(ev) = self.pending_events.pop_front()
            {
                self.transient_visible = ev["event"] == "object_added";
                return Ok(Some(ev));
            }
            if !timeout.is_zero() {
                tokio::time::sleep(timeout).await;
            }
            Ok(None)
        }

        fn recent_events(&self, name: &str, _: Duration) -> Option<Vec<Value>> {
            if name == "game_message"
                && let Some((_, text)) = self.refuse_reason
            {
                return Some(vec![json!({"payload": {"kind": "notify", "text": text}})]);
            }
            Some(Vec::new())
        }

        fn kept(&mut self) -> Option<gmind_client::KeptGuard<'_>> {
            None
        }

        fn since_landing(&self) -> Option<Duration> {
            None
        }

        fn set_harmless(&self, _: HashSet<String>) {}

        fn is_in_front(&self) -> Option<bool> {
            None
        }
    }

    #[tokio::test(start_paused = true)]
    async fn scan_around_captures_transient_far_player_ships_with_name_owner_distance_and_direction() {
        let mut mock = ScanMock::new();
        mock.energy_fail_once = true;
        let opts = RunOptions {
            allowed_scopes: vec!["observe".into(), "ship".into()],
            ..RunOptions::default()
        };
        let steps = parse_mission_str(r#"[{"do": "scan_around"}]"#).unwrap();
        let report = run_mission(&mut mock, &steps, &opts).await.unwrap();
        let out = &report.steps[0].detail;

        // 10 cones + 1 retry after NOT_ENOUGH_ENERGY.
        assert_eq!(mock.scans.len(), 11);
        assert_eq!(out["cones"], 10);
        assert_eq!(out["scans_completed"], 10);
        assert_eq!(out["scans_failed"], 0);
        assert_eq!(out["interrupted"], false);

        let ships = out["ships"].as_array().unwrap();
        // NPC 3001 excluded; manned 2001, empty player hull 2002, and transient far ship 2003 kept.
        assert_eq!(ships.len(), 3, "{ships:?}");
        assert_eq!(ships[0]["ball_id"], "2001");
        assert_eq!(ships[0]["name"], "Manned Hull");
        assert_eq!(ships[0]["owner_name"], "Alice");
        assert_eq!(ships[0]["distance_m"], 180000.0);
        assert_eq!(ships[0]["direction"], json!([1.0, 0.0, 0.0]));
        assert_eq!(ships[0]["off_plane_deg"], json!(0.0));

        assert_eq!(ships[1]["ball_id"], "2002");
        assert_eq!(ships[1]["name"], "Parked Mule");
        assert_eq!(ships[1]["owner_name"], "Bob");
        assert_eq!(ships[1]["empty_hull"], true);
        assert_eq!(ships[1]["direction"], json!([0.0, 1.0, 0.0]));
        assert_eq!(ships[1]["off_plane_deg"], json!(90.0));

        assert_eq!(ships[2]["ball_id"], "2003");
        assert_eq!(ships[2]["name"], "Far Scout");
        assert_eq!(ships[2]["pilot_name"], "Cara");
        assert_eq!(ships[2]["owner_name"], "Cara");
        assert_eq!(ships[2]["distance_m"], 1250000.0);
        assert_eq!(ships[2]["direction"], json!([0.0, 0.0, -1.0]));
        assert_eq!(ships[2]["off_plane_deg"], json!(0.0));

        // Up (+Y) and down (-Y) poles must be the last two cones scanned when nothing points there.
        let last_two = &mock.scans[mock.scans.len() - 2..];
        assert_eq!(last_two[0], [0.0, 1.0, 0.0]);
        assert_eq!(last_two[1], [0.0, -1.0, 0.0]);
    }

    #[tokio::test(start_paused = true)]
    async fn scan_around_requires_scanner_and_sensor_and_fails_on_shield_refusal() {
        let mut missing_sensor = ScanMock::new();
        missing_sensor.modules.retain(|m| m["type_name"] != "Gravity Sensor");
        let opts = RunOptions::default();
        let steps = parse_mission_str(r#"[{"do": "scan_around"}]"#).unwrap();
        let err = run_mission(&mut missing_sensor, &steps, &opts).await.unwrap_err();
        assert!(err.to_string().contains("Gravity Sensor"), "{err:#}");
        assert!(missing_sensor.scans.is_empty());

        let mut shielded = ScanMock::new();
        shielded.refuse_reason = Some(("REFUSED", "Not possible while the Mass Displacement Shield is active."));
        let err = run_mission(&mut shielded, &steps, &opts).await.unwrap_err();
        assert!(err.to_string().contains("Mass Displacement Shield"), "{err:#}");

        // Works through LeapGame with real scanner module and signal hooks.
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        let opts = RunOptions {
            signals: Some(Arc::clone(&game.signals)),
            allowed_scopes: vec!["observe".into(), "ship".into()],
            ..RunOptions::default()
        };
        let report = run_mission(&mut game, &steps, &opts).await.unwrap();
        assert_eq!(game.scans.len(), 10);
        assert_eq!(report.steps[0].detail["scans_completed"], 10);

        // Strict lint rejects numeric scanner_id.
        let strict = gmind_mission::lint::lint_steps(
            parse_mission_str(r#"[{"do": "scan_around", "scanner_id": 105}]"#).unwrap(),
            gmind_mission::lint::LintOptions { strict: true },
        );
        assert!(strict.has_errors(), "strict lint must reject numeric scanner_id");
    }

    #[tokio::test(start_paused = true)]
    async fn scan_around_throttles_object_added_bursts_counts_timeouts_and_rejects_offline_modules() {
        let steps = parse_mission_str(r#"[{"do": "scan_around"}]"#).unwrap();
        let opts = RunOptions {
            allowed_scopes: vec!["observe".into(), "ship".into()],
            ..RunOptions::default()
        };

        // 1. A burst of 20 immediate object_added events on cone 1 is throttled to 1 burst capture
        // instead of 20 back-to-back list_ships calls.
        let mut burst = ScanMock::new();
        burst.burst_count_on_cone_1 = 20;
        let report = run_mission(&mut burst, &steps, &opts).await.unwrap();
        assert_eq!(report.steps[0].detail["scans_completed"], 10);
        // Preflight + initial capture + 10 cones (each scan_finished + at most 2 burst captures).
        assert!(
            burst.list_ships_calls < 20,
            "expected burst throttling to keep list_ships calls bounded, got {}",
            burst.list_ships_calls
        );

        // 2. A timed-out cone (no scan_finished event) increments scans_failed, not scans_completed.
        let mut timed_out = ScanMock::new();
        timed_out.timeout_cone_1 = true;
        let report = run_mission(&mut timed_out, &steps, &opts).await.unwrap();
        assert_eq!(report.steps[0].detail["scans_completed"], 9);
        assert_eq!(report.steps[0].detail["scans_failed"], 1);

        // 3. Offline Gravity Sensor or offline Directional Scanner fails cleanly before scanning.
        let mut offline_sensor = ScanMock::new();
        offline_sensor.modules[1]["online"] = json!(false);
        let err = run_mission(&mut offline_sensor, &steps, &opts).await.unwrap_err();
        assert!(err.to_string().contains("Gravity Sensor") && err.to_string().contains("offline"), "{err:#}");
        assert!(offline_sensor.scans.is_empty());

        let mut offline_scanner = ScanMock::new();
        offline_scanner.modules[0]["online"] = json!(false);
        let err = run_mission(&mut offline_scanner, &steps, &opts).await.unwrap_err();
        assert!(err.to_string().contains("Directional Scanner") && err.to_string().contains("offline"), "{err:#}");
        assert!(offline_scanner.scans.is_empty());

        // 4. Unknown distance_m is omitted from JSON rather than serializing as null, and sorts last.
        let mut seen = BTreeMap::new();
        seen.insert(
            "a".to_owned(),
            ScannedShip {
                ball_id: "a".to_owned(),
                name: "UnknownDist".to_owned(),
                type_name: None,
                pilot_name: None,
                pilot_id: None,
                owner_name: None,
                owner_id: None,
                empty_hull: false,
                distance_m: None,
                direction: None,
                off_plane_deg: None,
            },
        );
        seen.insert(
            "b".to_owned(),
            ScannedShip {
                ball_id: "b".to_owned(),
                name: "Near".to_owned(),
                type_name: None,
                pilot_name: None,
                pilot_id: None,
                owner_name: None,
                owner_id: None,
                empty_hull: false,
                distance_m: Some(50_000.0),
                direction: None,
                off_plane_deg: None,
            },
        );
        let rep = build_report(None, None, 10, 10, 0, false, &seen);
        let ships = rep["ships"].as_array().unwrap();
        assert_eq!(ships[0]["ball_id"], "b");
        assert_eq!(ships[1]["ball_id"], "a");
        assert!(ships[1].get("distance_m").is_none());

        // 5. Cloaked refusal on cone 1 breaks gate cloak via set_throttle and retries cone 1 cleanly.
        let mut cloaked = ScanMock::new();
        cloaked.cloaked = true;
        let report = run_mission(&mut cloaked, &steps, &RunOptions::default()).await.unwrap();
        assert!(!cloaked.cloaked, "scan_around must break cloak when refused for cloaking interference");
        assert!(
            cloaked.throttle_calls.iter().any(|&f| f > 0.0),
            "expected non-zero throttle pulse to end cloak: {:?}",
            cloaked.throttle_calls
        );
        assert_eq!(report.steps[0].detail["scans_completed"], 10);
        assert_eq!(report.steps[0].detail["scans_failed"], 0);

        // 6. All cones failing without completing must fail loudly instead of returning an empty scan.
        let mut all_failed = ScanMock::new();
        all_failed.timeout_all = true;
        let err = run_mission(&mut all_failed, &steps, &opts).await.unwrap_err();
        assert!(err.to_string().contains("completed 0 of 10 cones"), "{err:#}");

        // 7. Ship-only (observe, ship) scan_around mission after a gate jump uncloaks under daemon authority.
        let mut jumped_game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        jumped_game.signals.note_cloaked();
        let ship_only_opts = RunOptions {
            signals: Some(Arc::clone(&jumped_game.signals)),
            allowed_scopes: vec!["observe".into(), "ship".into()],
            ..RunOptions::default()
        };
        let report = run_mission(&mut jumped_game, &steps, &ship_only_opts).await.unwrap();
        assert!(!jumped_game.signals.is_cloaked(), "daemon must uncloak before ship-only scan_around");
        assert_eq!(report.steps[0].detail["scans_completed"], 10);
    }

    #[tokio::test]
    async fn cast_quote_sends_target_id_for_system_and_distance_for_point() {
        let mut mock = gmind_client::MockClient::new();
        mock.set_default("get_ship_state", json!({"position": [1_000.0, 0.0, 0.0]}));
        mock.set_default(
            "get_cast_quote",
            json!({"arrival": 0.99, "landing_spread": 1200.0}),
        );
        let opts = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);

        let sys_detail = execute_cast_quote(&mut mock, Some(30_000_002), None, None, Some(3), &mut ctx)
            .await
            .unwrap();
        assert_eq!(sys_detail["ok"], true);
        assert_eq!(sys_detail["args"], json!({"target_id": 30_000_002, "lanterns": 3}));

        let pt_detail = execute_cast_quote(
            &mut mock,
            None,
            Some([1_000.0, 3_000.0, 4_000.0]),
            None,
            Some(3),
            &mut ctx,
        )
        .await
        .unwrap();
        assert_eq!(pt_detail["ok"], true);
        assert_eq!(pt_detail["args"]["target_id"], 0);
        assert_eq!(pt_detail["args"]["x"], 1_000.0);
        assert_eq!(pt_detail["args"]["y"], 3_000.0);
        assert_eq!(pt_detail["args"]["z"], 4_000.0);
        assert_eq!(pt_detail["args"]["distance"], 5_000.0);
        assert_eq!(pt_detail["args"]["lanterns"], 3);
    }

    #[tokio::test(start_paused = true)]
    async fn scan_one_cone_and_scan_around_wait_and_retry_when_scanner_is_busy() {
        let mut mock = gmind_client::MockClient::new();
        gmind_testgame::seed_safe_space(&mut mock);
        mock.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 5001, "type_name": "Gravity Sensor", "online": true},
                {"module_id": 5002, "type_name": "Directional Scanner", "online": true}
            ]}),
        );
        mock.set_default("get_flight_input", json!({"suppressed": false, "guided": {"flight": null}}));
        // First two directional_scan calls fail busy; third succeeds and target appears in list_ships.
        mock.push_error(
            "directional_scan",
            gmind_client::GameError::new(-32000, "game_error", "No fitted module can scan right now: module 5002 busy"),
        );
        mock.push_error(
            "directional_scan",
            gmind_client::GameError::new(-32000, "game_error", "No fitted module can scan right now: module 5002 busy"),
        );
        mock.set_default("directional_scan", json!({"ok": true}));
        // list_ships is empty during busy waits, then reveals pilot 77777 on the retried scan.
        mock.push_reply("list_ships", json!({"ships": []}));
        mock.push_reply("list_ships", json!({"ships": []}));
        mock.set_default(
            "list_ships",
            json!({"ships": [{"ball_id": "9001", "name": "Target", "pilot_id": 77777, "npc": false, "distance": 25000.0}]}),
        );

        let mut opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        opts.limits.player_clearance_m = 0.0;
        let mut ctx = ExecContext::new(0.0, &opts);
        let found = scan_until_target(&mut mock, &mut ctx, "pilot_preflight", |listed| {
            listed["ships"]
                .as_array()
                .into_iter()
                .flatten()
                .any(|s| s["pilot_id"].as_u64() == Some(77777))
        })
        .await
        .unwrap();
        assert!(found, "scan_until_target must wait and retry when scanner is busy");
        let scans = mock.history().iter().filter(|c| c.command == "directional_scan").count();
        assert_eq!(scans, 3, "expected 2 busy retries + 1 successful scan, got {scans}");

        // Also verify execute_scan_around retries a busy scanner instead of aborting.
        let mut mock2 = gmind_client::MockClient::new();
        gmind_testgame::seed_safe_space(&mut mock2);
        mock2.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 5001, "type_name": "Gravity Sensor", "online": true},
                {"module_id": 5002, "type_name": "Directional Scanner", "online": true}
            ]}),
        );
        mock2.set_default("get_flight_input", json!({"suppressed": false, "guided": {"flight": null}}));
        mock2.push_error(
            "directional_scan",
            gmind_client::GameError::new(-32000, "game_error", "No fitted module can scan right now: module 5002 busy"),
        );
        mock2.set_default("directional_scan", json!({"ok": true}));
        mock2.set_default("list_ships", json!({"ships": []}));
        for _ in 0..11 {
            mock2.push_wait("scan_finished", true);
        }
        let mut ctx2 = ExecContext::new(0.0, &opts);
        let rep = execute_scan_around(&mut mock2, None, None, None, None, &mut ctx2)
            .await
            .unwrap();
        assert_eq!(rep["scans_completed"], 10);
        assert_eq!(rep["scans_failed"], 0);
    }

    #[tokio::test]
    async fn inspect_runs_read_only_observe_commands_and_refuses_mutations() {
        for ok_cmd in ["list_exterior_spots", "get_merge_preview", "list_fit_spots", "list_nest", "get_character_sheet", "preview_recipe", "check_placement"] {
            assert!(is_read_only_observe_command(ok_cmd), "{ok_cmd} must be allowed");
        }
        for bad_cmd in [
            "answer_prompt",
            "dismiss_keeper_message",
            "skip_tutorial",
            "build_move_call",
            "read_dapp_page",
            "get_wallet",
            "get_wallet_overview",
            "list_wallet_transactions",
            "get_chain_account",
            "list_keys",
            "list_contacts",
            "list_notifications",
            "detach_section",
            "jettison",
            "self_destruct",
            "sign_dapp_transaction",
            "unknown_rpc",
        ] {
            assert!(!is_read_only_observe_command(bad_cmd), "{bad_cmd} must be refused");
        }

        let dir = tempfile::tempdir().unwrap();
        let log_path = dir.path().join("watch.ndjson");
        let opts = gmind_mission::runner::RunOptions {
            log: Some(gmind_mission::telemetry::LogSink::spawn(&log_path, "test").unwrap()),
            ..gmind_mission::runner::RunOptions::default()
        };
        let mut client = gmind_client::MockClient::new();
        client.set_default(
            "list_exterior_spots",
            json!({"spots": [{"section_id": 200, "x": 1, "y": 2, "facing": "y+"}]}),
        );
        let out = execute_inspect(&mut client, "list_exterior_spots", &json!({"item_id": 910}), &opts)
            .await
            .unwrap();
        assert_eq!(out["ok"], true);
        assert_eq!(out["result"]["spots"][0]["section_id"], 200);

        let err = execute_inspect(&mut client, "detach_section", &json!({}), &opts)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("only allows read-only observe commands"), "{err}");

        if let Some(sink) = opts.log.as_ref() {
            sink.flush();
        }
        drop(opts);
        let logged = std::fs::read_to_string(&log_path).unwrap();
        assert!(logged.contains("\"name\":\"inspect\"") && logged.contains("list_exterior_spots"), "{logged}");

        // Strict lint accepts inspect with read-only commands and rejects mutating commands.
        let good_steps = gmind_mission::step::parse_mission_str(
            r#"[{"do": "inspect", "command": "get_merge_preview", "arguments": {}}]"#,
        )
        .unwrap();
        let good = gmind_mission::lint::lint_steps(good_steps, gmind_mission::lint::LintOptions { strict: true });
        assert!(!good.has_errors(), "{:?}", good.diagnostics);
        let bad_steps = gmind_mission::step::parse_mission_str(
            r#"[{"do": "inspect", "command": "answer_prompt", "arguments": {}}]"#,
        )
        .unwrap();
        let bad = gmind_mission::lint::lint_steps(bad_steps, gmind_mission::lint::LintOptions { strict: true });
        assert!(bad.diagnostics.iter().any(|d| d.code == "inspect_not_read_only"));
    }

    #[tokio::test(start_paused = true)]
    async fn scan_around_with_point_fires_single_aimed_cone_at_requested_angle() {
        let mut mock = gmind_client::MockClient::new();
        gmind_testgame::seed_safe_space(&mut mock);
        mock.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 105, "type_name": "Directional Scanner", "online": true},
                {"module_id": 106, "type_name": "Gravity Sensor", "online": true},
            ]}),
        );
        mock.set_default("get_flight_input", json!({"suppressed": false, "guided": {"flight": null}}));
        mock.set_default(
            "get_ship_state",
            json!({"in_space": true, "solar_system_id": 1, "position": [0.0, 2_000_000.0, 0.0], "speed": 0.0}),
        );
        mock.set_default("list_ships", json!({"ships": []}));
        mock.set_default("directional_scan", json!({"ok": true}));
        mock.push_wait("scan_finished", true);
        let opts = gmind_mission::runner::RunOptions {
            poll_interval: Duration::ZERO,
            ..gmind_mission::runner::RunOptions::default()
        };
        let mut ctx = ExecContext::new(0.0, &opts);
        let rep = execute_scan_around(
            &mut mock,
            None,
            Some([0.0, 0.0, 0.0]),
            None,
            Some(30.0),
            &mut ctx,
        )
        .await
        .unwrap();
        assert_eq!(rep["cones"], 1);
        assert_eq!(rep["scans_completed"], 1);
        let scans: Vec<_> = mock
            .history()
            .iter()
            .filter(|c| c.command == "directional_scan")
            .collect();
        assert_eq!(scans.len(), 1, "aimed scan must fire exactly 1 cone, not 10");
        assert_eq!(scans[0].arguments["angle"], json!(30.0));
        assert!((scans[0].arguments["y"].as_f64().unwrap() - (-1.0)).abs() < 1e-6);
    }
}



mod shade_tests {
    use anyhow::{Result, bail};
    use ghost_world::safety_filter::{LiveOccluder, WorldState};
    use ghost_world::shapes::{Vec3, add, dot, norm, normalize, scale, sub};
    use gmind_client::{GhostClient, MockClient};
    use gmind_mission::exec::ExecContext;
    use gmind_mission::exec::escape::Interrupted;
    use gmind_mission::exec::nav::NoWay;
    use gmind_mission::runner::RunOptions;
    use gmind_mission::safety::{SafetyLimits, SafetySnapshot, SafetyVerdict, read_safety_snapshot};
    use gmind_mission::step::{MissionStep, Step, Target};
    use serde_json::{Value, json};
    use std::collections::{BTreeMap, HashSet};
    use std::sync::Arc;
    use std::time::Duration;
    use tokio::time::Instant;
    use gmind_mission::exec::shade::*;
    use gmind_testgame::leap_game::LeapGame;
    use gmind_mission::overlay::AvoidZone;
    use gmind_mission::runner::run_mission;
    use gmind_mission::step::parse_mission_str;
    use ghost_world::atlas::Atlas;

    const HERE: Vec3 = [500_000.0, 0.0, 0.0];

    /// A ship in the sun with a rock of 60 m at each of the places `off_m` to its side, which casts its shadow along x.
    fn beside_rocks(off_m: [f64; 2]) -> LeapGame {
        let mut game = LeapGame::with_small_rock();
        (game.rock, game.rock_hull, game.sunny_k) = (Some(([HERE[0], 0.0, off_m[0]], 60.0)), None, 200.0);
        game.others = vec![("rock-2", [HERE[0], 0.0, off_m[1]], 60.0)];
        game
    }

    /// Runs one `shade` step with these fields, and tells what it has found.
    async fn seek(game: &mut LeapGame, fields: &str, options: &RunOptions) -> Result<Value> {
        let steps = parse_mission_str(&format!(r#"[{{"do": "flight", "to": "shade"{fields}}}]"#))?;
        let report = Box::pin(run_mission(game, &steps, options)).await?;
        Ok(report.steps[0].detail.clone())
    }

    /// An atlas that remembers one shade, `off_m` to the side of the ship.
    fn atlas_with(game: &LeapGame, off_m: f64) -> Atlas {
        let shade = json!({"point": [HERE[0] + 120.0, 0.0, off_m], "external_k": 2.7, "verified_ms": 1});
        let mut atlas = Atlas::default();
        atlas.system_mut(game.system_id()).record_verified_shade(serde_json::from_value(shade).unwrap());
        atlas
    }

    fn zone_at(off_m: f64) -> RunOptions {
        let position = [HERE[0], 0.0, off_m];
        let zone = AvoidZone { name: "Ambush".into(), solar_system_id: None, position, radius_m: 1_000.0 };
        RunOptions::out_of(vec![zone])
    }

    fn kill_zone_at(system_id: u64, off_m: f64, radius_m: f64) -> RunOptions {
        let mut atlas = Atlas::default();
        atlas.system_mut(system_id).record_kill_zone(ghost_world::atlas::AtlasZone {
            label: "Ambush".into(),
            position: [HERE[0], 0.0, off_m],
            radius_m,
            recorded_ms: 1,
            notes: String::new(),
        });
        RunOptions { atlas: Some(atlas), ..RunOptions::default() }
    }

    #[test]
    fn a_ship_gets_into_shade_well_behind_the_body_nearest_to_where_it_comes_to_rest() {
        let rock = |id: &str, off_m: f64| LiveOccluder {
            ball_id: id.into(),
            name: id.into(),
            pos: [HERE[0], 0.0, off_m],
            radius_m: 200.0,
            despawnable: false,
            is_decor: false,
            exact_shade_point: None,
        };
        for (speed_mps, ends_m) in [(0.0, -20_000.0), (6_000.0, 40_000.0)] {
            let occluders = vec![rock("beside", -20_000.0), rock("ahead", 40_000.0)];
            let ws = WorldState { pos: HERE, vel: [0.0, 0.0, speed_mps], occluders, ..WorldState::default() };
            let ways = ways_into_shade(&ws);
            assert_eq!(ways.len(), 2, "{ways:?}");
            let [x, _, z] = ways[0];
            // (the place lies on the line from the star through the rock)
            assert!((z - ends_m).abs() < 0.02 * ends_m.abs() && x >= HERE[0] + 2_000.0, "{speed_mps} m/s: {ways:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn the_ship_goes_to_the_nearest_shade_that_is_open_to_it() {
        let beside = |name, y: f64| (name, [HERE[0] + 1_000.0, y, 20_000.0], [0.0; 3]);
        type Change = fn(&mut LeapGame);
        let as_it_is: Change = |_| {};
        let sys_id = beside_rocks([20_000.0, -30_000.0]).system_id();
        for (tag, off_m, change, options, flights, ends_m) in [
            ("nearest", [2_000.0, -4_000.0], as_it_is, RunOptions::default(), 1, 2_000.0),
            ("by Leap", [300_000.0, -600_000.0], as_it_is, RunOptions::default(), 1, 300_000.0),
            ("no way", [2_000.0, -4_000.0], |game| game.blocked = 1, RunOptions::default(), 2, -4_000.0),
            ("avoided", [2_000.0, -4_000.0], as_it_is, zone_at(2_000.0), 1, -4_000.0),
            ("clear of 1 km zone", [20_000.0, -30_000.0], as_it_is, zone_at(26_000.0), 1, 20_000.0),
            ("inside 10 km kill zone", [20_000.0, -30_000.0], as_it_is, kill_zone_at(sys_id, 26_000.0, 10_000.0), 1, -30_000.0),
        ] {
            let mut game = beside_rocks(off_m);
            change(&mut game);
            let found = seek(&mut game, "", &options).await.unwrap();
            assert_eq!((&found["flights"], &found["shaded"]), (&json!(flights), &json!(true)), "{tag}: {found}");
            assert!(game.shaded() && (game.position[2] - ends_m).abs() < 60.0, "{tag}: {:?}", game.position);
        }
        // Players beside the nearest.
        let mut game = beside_rocks([20_000.0, -30_000.0]);
        game.players = vec![beside("First", 1_500.0), beside("Second", -1_500.0)];
        seek(&mut game, "", &RunOptions::default()).await.unwrap();
        assert!(game.shaded() && game.position[2] < -29_000.0, "{:?}", game.position);
    }

    #[tokio::test(start_paused = true)]
    async fn a_place_that_is_in_the_sun_after_all_is_left_for_the_next_and_remembered() {
        let mut game = LeapGame::with_deceptive_rock();
        (game.sunny_k, game.others) = (200.0, vec![("rock-2", [HERE[0], 0.0, -4_000.0], 60.0)]);
        // Each game sees two flights or more, and some go by Leap, which asks for more than a flight on the engines.
        game.may_wait_s *= 2.0;
        let options = RunOptions::default();
        let found = seek(&mut game, "", &options).await.unwrap();
        assert_eq!((&found["flights"], game.shaded()), (&json!(2), true), "{found}");
        // The next search goes there at once.
        (game.position, game.velocity) = (HERE, [0.0; 3]);
        let found = seek(&mut game, "", &options).await.unwrap();
        assert_eq!((&found["flights"], game.shaded()), (&json!(1), true), "{found}");
        // The atlas remembers a place where no body stands any more.
        let mut game = beside_rocks([-6_000.0, 9e9]);
        game.may_wait_s *= 2.0;
        let options = RunOptions { atlas: Some(atlas_with(&game, 3_000.0)), ..RunOptions::default() };
        let found = seek(&mut game, "", &options).await.unwrap();
        assert_eq!((&found["flights"], game.shaded()), (&json!(2), true), "{found}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_that_still_coasts_into_shade_is_not_judged_before_it_is_there() {
        let mut game = LeapGame::with_small_rock();
        (game.sunny_k, game.arrives_mps) = (200.0, 27.0);
        let found = seek(&mut game, "", &RunOptions::default()).await.unwrap();
        assert_eq!((&found["flights"], game.shaded()), (&json!(1), true), "{found}");
    }

    #[tokio::test(start_paused = true)]
    async fn the_fields_of_the_step_say_how_far_it_looks_and_how_near_the_body_it_goes() {
        let options = RunOptions::default();
        let mut game = beside_rocks([5_000.0, -9_000.0]);
        let refused = seek(&mut game, r#", "radius": 4000"#, &options).await.unwrap_err();
        assert!(format!("{refused:#}").contains("knows of none"), "{refused:#}");
        assert!(game.flown_from.is_empty());
        for (fields, behind_m) in [("", 60.0), (r#", "radius": 6000, "clearance": 700"#, 700.0)] {
            let mut game = beside_rocks([5_000.0, -9_000.0]);
            seek(&mut game, fields, &options).await.unwrap();
            let off_m = norm(sub(game.position, [HERE[0] + 60.0 + behind_m, 0.0, 5_000.0]));
            assert!(off_m < 60.0, "{fields}: {:?}", game.position);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn without_shade_only_a_strong_sun_fails_the_step() {
        let nowhere = [9e9, -9e9];
        for (sun_k, ends_well) in [(560.0, false), (250.0, true)] {
            let mut game = beside_rocks(nowhere);
            game.sun_k = sun_k;
            // No flight reaches the shade that the atlas remembers here.
            let options = RunOptions { atlas: Some(atlas_with(&game, 3e9)), ..RunOptions::default() };
            let ended = seek(&mut game, "", &options).await;
            assert_eq!(ended.is_ok(), ends_well, "{sun_k} K: {ended:?}");
            assert!(game.flown_from.is_empty());
        }
        // Just after a landing the game does not list the bodies around the ship yet.
        let mut game = beside_rocks(nowhere);
        game.news = vec![(0.6, "object_added")];
        game.later = vec![(0.6, |game| game.others.push(("rock-3", [HERE[0], 0.0, 3_000.0], 60.0)))];
        let found = seek(&mut game, "", &RunOptions::default()).await.unwrap();
        assert_eq!((&found["flights"], game.shaded()), (&json!(1), true), "{found}");
    }

    #[tokio::test(start_paused = true)]
    async fn the_ship_goes_into_shade_that_only_the_atlas_knows() {
        // Also where the sun is too weak to heat the ship.
        for sun_k in [560.0, 250.0] {
            let mut game = beside_rocks([9e9, -9e9]);
            game.sun_k = sun_k;
            game.others.push(("hidden", [HERE[0], 0.0, 3_000.0], 60.0));
            let options = RunOptions { atlas: Some(atlas_with(&game, 3_000.0)), ..RunOptions::default() };
            let found = seek(&mut game, "", &options).await.unwrap();
            assert_eq!((&found["flights"], game.shaded()), (&json!(1), true), "{sun_k} K: {found}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_hot_ship_settles_in_binary_star_cooling_shade_without_flying_back_into_sun() {
        // Binary-star cooling shade: direct sun is 457.8 K, behind a rock external_k drops to
        // 178.2 K (< sunlit_k 300 K, still > 50 K). Must accept it on the first flight, never
        // blacklist it in no_shade, and stay put if `shade` runs again while already parked there.
        let mut game = beside_rocks([2_000.0, -4_000.0]);
        (game.sun_k, game.sunny_k, game.shade_k) = (457.8, 380.0, 178.2);
        let options = RunOptions::default();
        let found = seek(&mut game, "", &options).await.unwrap();
        assert_eq!((&found["flights"], &found["shaded"]), (&json!(1), &json!(true)), "{found}");
        assert!(game.shaded() && (game.position[2] - 2_000.0).abs() < 60.0, "{:?}", game.position);
        let mut ws = WorldState::default();
        options.no_shade.leave_out(game.system_id(), &mut ws);
        assert!(ws.no_shade.is_empty(), "binary-star shade must not be blacklisted: {:?}", ws.no_shade);

        // Running `shade` again while already stopped in that 178.2 K shade stays put (0 flights).
        let stayed = seek(&mut game, "", &options).await.unwrap();
        assert_eq!((&stayed["flights"], &stayed["shaded"]), (&json!(0), &json!(true)), "{stayed}");
        assert!(game.shaded() && (game.position[2] - 2_000.0).abs() < 60.0, "{:?}", game.position);
    }
}

mod wait_peer_tests {
    use anyhow::{Result, bail};
    use ghost_world::atlas::Atlas;
    use ghost_world::safety_filter::{LiveOccluder, WorldState};
    use ghost_world::shapes::{Vec3, add, dot, norm, normalize, scale, sub};
    use gmind_client::GhostClient;
    use gmind_mission::exec::ExecContext;
    use gmind_mission::exec::escape::Interrupted;
    use gmind_mission::exec::nav::NoWay;
    use gmind_mission::safety::{SafetyLimits, SafetySnapshot, SafetyVerdict, read_safety_snapshot};
    use gmind_mission::spar::{Message, PeerState};
    use gmind_mission::step::{MissionStep, Step, Target};
    use serde_json::{Value, json};
    use std::collections::{BTreeMap, HashSet};
    use std::time::Duration;
    use tokio::time::Instant;
    use gmind_mission::exec::wait_peer::*;
    use gmind_mission::lint::{LintOptions, Severity, lint_mission};
    use gmind_mission::mission::parse_mission_doc_str;
    use gmind_mission::runner::{RunOptions, run_steps};
    use gmind_mission::spar::{Answer, Messenger, Received, parse_peer_state_records};
    use gmind_mission::step::parse_mission_str;
    use gmind_client::MockClient;
    use std::collections::VecDeque;
    use std::sync::{Arc, Mutex};

    struct MockPeerMessenger {
        now_s: f64,
        states: Mutex<VecDeque<Option<PeerState>>>,
    }

    impl MockPeerMessenger {
        fn new(now_s: f64, states: Vec<Option<PeerState>>) -> Arc<Self> {
            Arc::new(Self { now_s, states: Mutex::new(states.into()) })
        }
    }

    impl Messenger for MockPeerMessenger {
        fn send<'a>(&'a self, _to: &'a str, _body: &'a str) -> Answer<'a, ()> {
            Box::pin(async { Ok(()) })
        }
        fn received<'a>(&'a self, _from: &'a str, _since_s: u64) -> Answer<'a, Vec<Received>> {
            Box::pin(async { Ok(Vec::new()) })
        }
        fn now_s(&self) -> f64 {
            self.now_s
        }
        fn peer_state<'a>(&'a self, _peer: &'a str) -> Answer<'a, Option<PeerState>> {
            let next = {
                let mut q = self.states.lock().unwrap();
                if q.len() > 1 { q.pop_front().flatten() } else { q.front().cloned().flatten() }
            };
            Box::pin(async move { Ok(next) })
        }
    }

    #[test]
    fn parse_peer_state_records_extracts_newest_ship_state_and_outcomes() {
        let ndjson = "\
{\"ts_ms\":1000,\"name\":\"get_ship_state\",\"result\":{\"solar_system_id\":30001,\"position\":[10.0,20.0,30.0],\"speed\":42.5,\"ship_name\":\"Wingman\"}}\n\
{\"ts_ms\":2000,\"name\":\"get_ship_state\",\"result\":{\"solar_system_id\":30002,\"position\":[100.0,0.0,0.0],\"speed\":0.0,\"ship_name\":\"Wingman\"}}\n\
{\"ts_ms\":2500,\"name\":\"mission_done\",\"payload\":{\"goal_id\":\"hop-1\"}}\n\
{\"ts_ms\":3000,\"name\":\"goal_failed\",\"payload\":{\"goal_id\":\"hop-2\",\"error\":\"blocked\"}}\n";
        let st = parse_peer_state_records(ndjson);
        assert_eq!(st.observed_ms, 3000);
        assert_eq!(st.solar_system_id, Some(30002));
        assert_eq!(st.position, Some([100.0, 0.0, 0.0]));
        assert_eq!(st.speed_mps, Some(0.0));
        assert_eq!(st.ship_name.as_deref(), Some("Wingman"));
        assert_eq!(st.outcomes.len(), 2);
        assert_eq!(st.outcomes[0], (2500, "hop-1".into(), true, None));
        assert_eq!(st.outcomes[1], (3000, "hop-2".into(), false, Some("blocked".into())));
    }

    #[tokio::test(start_paused = true)]
    async fn wait_peer_waits_for_at_rest_within_m_system_and_mission_outcomes() {
        // 1. Peer approaches and stops within 200 m (speed comes from comms when list_ships has speed: null).
        let mut client = MockClient::new();
        gmind_testgame::seed_safe_space(&mut client);
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "ball_id": "10", "solar_system_id": 30001, "position": [0.0, 0.0, 0.0], "speed": 0.0}),
        );
        client.set_default(
            "list_ships",
            json!({"ships": [{"ball_id": "20", "name": "Wingman", "pilot_name": "Wingman", "npc": false, "distance": 120.0, "speed": null}]}),
        );
        let moving = PeerState {
            observed_ms: 100_000,
            solar_system_id: Some(30001),
            position: Some([120.0, 0.0, 0.0]),
            speed_mps: Some(45.0),
            ..PeerState::default()
        };
        let stopped = PeerState { speed_mps: Some(0.0), ..moving.clone() };
        let messenger = MockPeerMessenger::new(100.0, vec![Some(moving), Some(stopped)]);
        let mut opts = RunOptions {
            poll_interval: Duration::ZERO,
            messenger: Some(messenger),
            ..RunOptions::default()
        };
        opts.limits.player_clearance_m = 0.0;

        let step = parse_mission_str(
            r#"[{"do": "wait_peer", "peer": "Wingman", "at_rest": true, "within_m": 200.0, "timeout_s": 30}]"#,
        )
        .unwrap();
        let report = run_steps(&mut client, &step, &opts).await.unwrap();
        assert_eq!(report.steps[0].detail["peer"], "Wingman");
        assert_eq!(report.steps[0].detail["speed_mps"], 0.0);
        assert_eq!(report.steps[0].detail["distance_m"], 120.0);

        // 2. Peer mission failure with fail_on_peer_error=true fails immediately even when an
        //    additional condition (system=30099) is not yet met.
        let failed = PeerState {
            observed_ms: 105_000,
            solar_system_id: Some(30001),
            speed_mps: Some(0.0),
            outcomes: vec![(104_000, "leg-1".into(), false, Some("star blocked".into()))],
            ..PeerState::default()
        };
        opts.messenger = Some(MockPeerMessenger::new(100.0, vec![Some(failed)]));
        let fail_step = parse_mission_str(
            r#"[{"do": "wait_peer", "peer": "Wingman", "mission": "leg-1", "fail_on_peer_error": true, "system": "30099", "timeout_s": 600}]"#,
        )
        .unwrap();
        let t0 = Instant::now();
        let err = run_steps(&mut client, &fail_step, &opts).await.unwrap_err().to_string();
        assert!(err.contains("star blocked"), "{err}");
        assert!(t0.elapsed() < Duration::from_secs(5), "must fail immediately without waiting for timeout");

        // 3. Stale (> 120 s old) relay NOW telemetry from an offline peer must not satisfy system/at_rest;
        //    fresh telemetry succeeds, and local list_ships overrides stale comms solar_system_id.
        let stale = PeerState {
            observed_ms: 10_000,
            solar_system_id: Some(30002),
            speed_mps: Some(0.0),
            ..PeerState::default()
        };
        client.set_default("list_ships", json!({"ships": []}));
        opts.messenger = Some(MockPeerMessenger::new(500.0, vec![Some(stale)]));
        let stale_step = parse_mission_str(
            r#"[{"do": "wait_peer", "peer": "Wingman", "system": "30002", "at_rest": true, "timeout_s": 3}]"#,
        )
        .unwrap();
        let err_stale = run_steps(&mut client, &stale_step, &opts).await.unwrap_err().to_string();
        assert!(err_stale.contains("timed out"), "stale telemetry must not satisfy wait_peer: {err_stale}");

        let arrived = PeerState {
            observed_ms: 110_000,
            solar_system_id: Some(30002),
            speed_mps: Some(0.0),
            ..PeerState::default()
        };
        opts.messenger = Some(MockPeerMessenger::new(120.0, vec![Some(arrived)]));
        let sys_step = parse_mission_str(
            r#"[{"do": "wait_peer", "peer": "Wingman", "system": "30002", "at_rest": true, "timeout_s": 10}]"#,
        )
        .unwrap();
        let rep2 = run_steps(&mut client, &sys_step, &opts).await.unwrap();
        assert_eq!(rep2.steps[0].detail["solar_system_id"], 30002);

        // Local grid presence takes precedence over stale comms solar_system_id.
        client.set_default(
            "list_ships",
            json!({"ships": [{"ball_id": "20", "name": "Wingman", "pilot_name": "Wingman", "npc": false, "distance": 50.0, "speed": 0.0}]}),
        );
        let wrong_sys_comms = PeerState {
            observed_ms: 120_000,
            solar_system_id: Some(30099),
            speed_mps: Some(0.0),
            ..PeerState::default()
        };
        opts.messenger = Some(MockPeerMessenger::new(120.0, vec![Some(wrong_sys_comms)]));
        let local_sys_step = parse_mission_str(
            r#"[{"do": "wait_peer", "peer": "Wingman", "system": "30001", "at_rest": true, "timeout_s": 5}]"#,
        )
        .unwrap();
        let rep3 = run_steps(&mut client, &local_sys_step, &opts).await.unwrap();
        assert_eq!(rep3.steps[0].detail["solar_system_id"], 30001);

        client.set_default("list_ships", json!({"ships": []}));
        opts.messenger = Some(MockPeerMessenger::new(100.0, vec![None]));
        let timeout_step = parse_mission_str(
            r#"[{"do": "wait_peer", "peer": "Wingman", "system": "30099", "timeout_s": 3}]"#,
        )
        .unwrap();
        let err_to = run_steps(&mut client, &timeout_step, &opts).await.unwrap_err().to_string();
        assert!(err_to.contains("timed out"), "{err_to}");
    }

    #[test]
    fn wait_peer_json_round_trips_and_passes_strict_lint() {
        let src = r#"{
            "name": "Follow Wingman",
            "steps": [
                {"do": "wait_peer", "peer": "Wingman", "at_rest": true, "within_m": 500.0, "timeout_s": 300},
                {"do": "wait_peer", "peer": "Wingman", "mission": "leg-1", "fail_on_peer_error": true, "system": "SYS-B", "timeout_s": 600}
            ]
        }"#;
        let doc = parse_mission_doc_str(src).unwrap();
        let report = lint_mission(&doc, LintOptions { strict: true });
        assert!(
            report.diagnostics.iter().all(|d| d.severity != Severity::Error),
            "{:?}",
            report.diagnostics
        );
        let reparsed = parse_mission_doc_str(&serde_json::to_string(&doc).unwrap()).unwrap();
        assert_eq!(doc.steps, reparsed.steps);
    }
}

mod weave_tests {
    use gmind_mission::spar::Message;
    use anyhow::{Result, bail};
    use ghost_world::atlas::Atlas;
    use ghost_world::safety_filter::{LiveOccluder, WorldState};
    use ghost_world::shapes::{Vec3, add, dot, norm, normalize, scale, sub};
    use gmind_client::{GhostClient, MockClient};
    use gmind_mission::exec::ExecContext;
    use gmind_mission::exec::escape::Interrupted;
    use gmind_mission::exec::nav::NoWay;
    use gmind_mission::safety::{SafetyLimits, SafetySnapshot, SafetyVerdict, read_safety_snapshot};
    use gmind_mission::step::{MissionStep, Step, Target, parse_mission_str};
    use serde_json::{Value, json};
    use std::collections::{BTreeMap, HashSet};
    use std::time::Duration;
    use tokio::time::Instant;
    use gmind_mission::exec::weave::*;
    use gmind_testgame::gun_game::{Gun, NPC_RADIUS_M, Npc};
    use gmind_testgame::leap_game::{LeapGame, RAILGUN_ID, SECOND_RAILGUN_ID};
    use gmind_mission::runner::{RunOptions, execute_step};
    use gmind_mission::spar::mailbox::{self, Post};
    use gmind_mission::telemetry::LogSink;
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;
    use std::sync::{Arc, Mutex};

    const SHOOTER: Vec3 = [500_000.0, 0.0, 0.0];
    /// The pilots, of whom the game lists the shooter's ship by name.
    const GUNNER: &str = "Gunner";
    const PARTNER: &str = "Partner";
    const PARTNER_SHIP: &str = "partner-ship";

    /// The shooter's game and the target's, `range_m` apart in the shade of one rock.
    fn games(range_m: f64) -> (LeapGame, LeapGame) {
        let rock = Some((sub(SHOOTER, [90_000.0, 0.0, 0.0]), 60_000.0));
        let target = add(SHOOTER, [0.0, range_m, 0.0]);
        let mut shooter = LeapGame::new(SHOOTER, [0.0; 3], 0.0);
        (shooter.rock, shooter.gun, shooter.ship.id) = (rock, Some(Gun::default()), GUNNER);
        let mut ship = Npc::new(PARTNER_SHIP, "Reflex", target);
        (ship.pilot, ship.hull, ship.seen_s) = (Some(PARTNER), 5_000.0, Some(-10.0));
        shooter.npcs = vec![ship];
        let mut partner = LeapGame::new(target, [0.0; 3], 0.0);
        // A gun of its own, which it leaves off, holds the game's messages.
        (partner.rock, partner.gun, partner.ship.id) = (rock, Some(Gun::default()), PARTNER_SHIP);
        partner.players = vec![(GUNNER, SHOOTER, [0.0; 3])];
        (shooter, partner)
    }

    /// Plays each ship in the other's game: where it is, and each slug of the shooter's that meets the target, which it
    /// tells from where the target is as the slug passes.
    struct Couple {
        shooter: Rc<RefCell<LeapGame>>,
        partner: Rc<RefCell<LeapGame>>,
        /// When each slug left the gun, where from, and how it flies.
        flying: Vec<(f64, Vec3, Vec3)>,
        fired: usize,
        last_s: f64,
    }

    impl Couple {
        fn step(&mut self) {
            let (mut a, mut b) = (self.shooter.borrow_mut(), self.partner.borrow_mut());
            a.catch_up();
            b.catch_up();
            let now_s = a.time_s;
            let (here, velocity) = (b.position, b.velocity);
            (a.npcs[0].from, a.npcs[0].velocity) = (sub(here, scale(velocity, now_s)), velocity);
            b.players[0] = (GUNNER, sub(a.position, scale(a.velocity, b.time_s)), a.velocity);
            let ship_velocity = a.velocity;
            let gun = a.gun.as_mut().unwrap();
            // As in the gun's own game, a slug leaves as long after the order as the gun's `launch_s` says, along the
            // last aim by then.
            let launch_s = gun.launch_s;
            let left = gun.shots[self.fired..].iter().take_while(|(at_s, ..)| at_s + launch_s <= now_s).count();
            for &(at_s, aim, from) in &gun.shots[self.fired..self.fired + left] {
                let muzzle = add(from, scale(ship_velocity, launch_s));
                self.flying.push((at_s + launch_s, muzzle, add(scale(aim, 8_000.0), ship_velocity)));
            }
            self.fired += left;
            gun.hits.retain(|(_, id)| *id != PARTNER_SHIP);
            let damage = gun.damage;
            let mut hits = Vec::new();
            self.flying.retain(|&(leaves_s, muzzle, slug)| {
                let from_s = self.last_s.max(leaves_s);
                if now_s <= from_s {
                    return true;
                }
                // Where the slug is from the target, which moves as it does now, over the time since the last step.
                let apart = sub(add(muzzle, scale(slug, from_s - leaves_s)), add(here, scale(velocity, from_s - now_s)));
                let closing = sub(slug, velocity);
                let nearest_s = (-dot(apart, closing) / dot(closing, closing)).clamp(0.0, now_s - from_s);
                if norm(add(apart, scale(closing, nearest_s))) <= NPC_RADIUS_M {
                    hits.push(from_s + nearest_s);
                    return false;
                }
                (now_s - leaves_s) * 8_000.0 < 45_000.0
            });
            for hit_s in hits {
                a.gun.as_mut().unwrap().told.push((hit_s + 0.2, format!("{damage} to Reflex - Railgun - Hits")));
                a.npcs[0].hull -= damage;
                b.ship.hull_damage += damage;
                let told = format!("{damage} from {GUNNER} [TAG] - Railgun - Hits");
                b.tell_of_hit(&told);
                b.gun.as_mut().unwrap().told.push((hit_s + 0.2, told));
            }
            self.last_s = now_s;
        }
    }

    /// What one side of a spar ended with, what it logged, what it sent with the times, and the progress that it kept.
    struct Side {
        out: Result<Value>,
        logged: Vec<Value>,
        sent: Vec<(f64, Message)>,
        progress: Value,
        /// How often the side's game was called with each command.
        calls: std::collections::HashMap<String, usize>,
    }

    impl Side {
        fn named(&self, name: &str) -> Vec<Value> {
            self.logged.iter().filter(|line| line["name"] == name).map(|line| line["payload"].clone()).collect()
        }

        fn ended(&self) -> String {
            self.out.as_ref().map_or_else(|err| format!("{err:#}"), |out| out["ended"].as_str().unwrap_or_default().into())
        }
    }

    type Lost = Option<fn(&Message) -> bool>;

    /// Runs both sides of a spar `range_m` apart, the drill with `drill` among its fields and the weave with `weave`,
    /// while the post loses what the shooter sends that `lost.0` says and what the target sends that `lost.1` says.
    async fn spar(range_m: f64, drill: Value, weave: Value, lost: (Lost, Lost)) -> (Side, Side) {
        spar_in(games(range_m), drill, weave, |ours, theirs| (ours.lost, theirs.lost) = lost).await
    }

    /// Runs both sides of a spar in these games, as [`spar`] does, with what `post` changes in the shooter's post and
    /// the target's.
    async fn spar_in(
        games: (LeapGame, LeapGame),
        drill: Value,
        weave: Value,
        post: impl FnOnce(&mut Post, &mut Post),
    ) -> (Side, Side) {
        let (mut shooter, mut partner) = games;
        let (ours, theirs) = mailbox::pair();
        post(&mut ours.out.lock().unwrap(), &mut theirs.out.lock().unwrap());
        let posts = (Arc::clone(&ours.out), Arc::clone(&theirs.out));
        let dir = tempfile::tempdir().unwrap();
        let paths = (dir.path().join("shooter.ndjson"), dir.path().join("partner.ndjson"));
        let sinks = (LogSink::spawn(&paths.0, "gmind-test").unwrap(), LogSink::spawn(&paths.1, "gmind-test").unwrap());
        let options = |sink: &LogSink, post: mailbox::Mailbox| RunOptions {
            log: Some(sink.clone()),
            messenger: Some(Arc::new(post)),
            ..RunOptions::default()
        };
        let options = (options(&sinks.0, ours), options(&sinks.1, theirs));
        let step = |kind: &str, with: &str, pilot: &str, more: Value| {
            let mut step = json!({"do": kind, "spar": {"with": with, "pilot": pilot, "min_hull": 1_000.0, "max_slug_damage": 600.0}});
            step.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
            serde_json::from_value::<gmind_mission::step::Step>(step).unwrap()
        };
        let steps = (step("kite_drill", "partner", PARTNER, drill), step("weave", "gunner", GUNNER, weave));
        let outs = shooter
            .share(async |mut a| {
                partner
                    .share(async |mut b| {
                        let ended = Cell::new(0);
                        let done = &ended;
                        let mut couple = Couple { shooter: a.game(), partner: b.game(), flying: Vec::new(), fired: 0, last_s: 0.0 };
                        let drills = async {
                            let out = Box::pin(execute_step(&mut a, &steps.0, 0.0, &options.0)).await;
                            done.set(done.get() + 1);
                            out
                        };
                        let weaves = async {
                            let out = Box::pin(execute_step(&mut b, &steps.1, 0.0, &options.1)).await;
                            done.set(done.get() + 1);
                            out
                        };
                        let coupled = async move {
                            while done.get() < 2 {
                                couple.step();
                                tokio::time::sleep(Duration::from_millis(50)).await;
                            }
                        };
                        let both = async { tokio::join!(drills, weaves, coupled) };
                        let (a_out, b_out, ()) = tokio::time::timeout(Duration::from_secs(3_600), both)
                            .await
                            .expect("a spar ends within an hour");
                        (a_out, b_out)
                    })
                    .await
            })
            .await;
        let side = |out, game: &LeapGame, sink: &LogSink, path: &std::path::Path, post: &Arc<Mutex<Post>>, options: &RunOptions| {
            sink.flush();
            let log = std::fs::read_to_string(path).unwrap();
            let logged = log.lines().map(|line| serde_json::from_str(line).unwrap()).collect();
            let sent = post.lock().unwrap().sent.iter().map(|(at_s, body)| (*at_s, Message::read(body).unwrap())).collect();
            Side { out, logged, sent, progress: options.progress.value(), calls: game.calls.clone() }
        };
        let shooter = side(outs.0, &shooter, &sinks.0, &paths.0, &posts.0, &options.0);
        (shooter, side(outs.1, &partner, &sinks.1, &paths.1, &posts.1, &options.1))
    }

    /// The slugs that a side's messages agree to or tell of, in order, with when.
    fn slugs(side: &Side, consents: bool) -> Vec<(f64, u32)> {
        let slug = |message: &Message| match message {
            Message::Consent { slug, .. } if consents => Some(*slug),
            Message::Shot { slug, .. } if !consents => Some(*slug),
            _ => None,
        };
        side.sent.iter().filter_map(|(at_s, message)| Some((*at_s, slug(message)?))).collect()
    }

    /// Each slug by its number, with whether it hit.
    type Slugs = Vec<(u64, bool)>;

    /// Each slug that the shooter logged, with whether it hit, and what the target told of the slugs that it knew of.
    fn hits(shooter: &Side, target: &Side) -> (Slugs, Slugs) {
        let hit = |record: &Value| (record["slug"].as_u64().unwrap(), record["hit"] == true);
        (shooter.named("drill_shot").iter().map(hit).collect(), target.named("weave_slug").iter().map(hit).collect())
    }

    #[tokio::test(start_paused = true)]
    async fn a_spar_fires_each_slug_only_after_the_target_agreed_to_it_and_ends_with_the_third_hit() {
        // Flying straight across, the target is hit by each slug once it flies as fast as it does.
        let (shooter, target) = spar(20_000.0, json!({"max_shots": 6}), json!({"weave_deg": 0}), (None, None)).await;
        let (agreed, fired) = (slugs(&target, true), slugs(&shooter, false));
        assert!(fired.len() >= 3, "{}", shooter.ended());
        for (at_s, slug) in &fired {
            let consent = agreed.iter().find(|consent| consent.1 == *slug).unwrap();
            assert!(consent.0 < *at_s, "slug {slug} at {at_s:.1} s, agreed at {:.1} s", consent.0);
            assert!(agreed.iter().filter(|consent| consent.0 < *at_s).all(|consent| consent.1 <= *slug));
        }
        // The target counts the hits as well, and may do so before the shooter's word to stop comes, as its legs end at
        // random.
        let ended = target.ended();
        assert_eq!(shooter.ended(), "3 hits");
        assert!(["3 hits", "gunner ended the spar: 3 hits"].contains(&ended.as_str()), "{ended}");
        // Each side keeps the other's ship in its progress, for the loop's first look after the step.
        let partners = (&shooter.progress["spars_with"], &target.progress["spars_with"]);
        assert_eq!(partners, (&json!(PARTNER_SHIP), &json!(GUNNER)));
        let (dealt, taken) = hits(&shooter, &target);
        assert_eq!(dealt, taken);
        assert_eq!(dealt.iter().filter(|(_, hit)| *hit).count(), 3);
        assert_eq!(dealt.last(), Some(&(fired.len() as u64, true)));
        // Each consent tells the hull points that the slugs before it left.
        let hulls = target.sent.iter().filter_map(|(_, message)| match message {
            Message::Consent { hull, .. } => Some(*hull),
            _ => None,
        });
        let left = taken.iter().scan(2_100.0, |hull, (_, hit)| Some(std::mem::replace(hull, *hull - if *hit { 142.0 } else { 0.0 })));
        assert!(hulls.eq(left), "{taken:?}");
        let shots = shooter.named("drill_shot");
        for shot in shots.iter().filter(|shot| shot["miss_m"].is_number()) {
            assert_eq!(shot["miss_m"].as_f64().unwrap() <= NPC_RADIUS_M, shot["hit"] == true, "{shot}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_spar_ends_for_good_when_a_message_between_two_slugs_is_lost() {
        let lost_consent: fn(&Message) -> bool = |message| matches!(message, Message::Consent { slug: 2, .. });
        let lost_shot: fn(&Message) -> bool = |message| matches!(message, Message::Shot { slug: 1, .. });
        let lost_hit: fn(&Message) -> bool = |message| matches!(message, Message::Shot { slug: 2, .. });
        let fields = (json!({"max_shots": 6}), json!({"weave_deg": 0, "consent_s": 20.0}));
        // The consent to the second slug does not come, so that the shooter fires one alone, and ends once what the
        // target told last runs out.
        let (shooter, target) = spar(20_000.0, fields.0.clone(), fields.1.clone(), (None, Some(lost_consent))).await;
        assert_eq!(hits(&shooter, &target).0.len(), 1);
        assert_eq!(shooter.ended(), "what partner told last is too old to trust");
        let first = slugs(&target, true)[0].0;
        let stop = shooter.sent.iter().find(|(_, message)| matches!(message, Message::Stop { .. })).unwrap().0;
        assert!((first + 20.0..first + 22.0).contains(&stop), "stopped {:.1} s after the consent", stop - first);
        assert_eq!(target.ended(), "gunner ended the spar: what partner told last is too old to trust");
        // The word of the first slug does not come. It misses, so that the target agrees to no other.
        let (shooter, target) = spar(20_000.0, fields.0.clone(), fields.1.clone(), (Some(lost_shot), None)).await;
        assert_eq!(hits(&shooter, &target), (vec![(1, false)], vec![]));
        assert_eq!(shooter.ended(), "what partner told last is too old to trust");
        // The word of the second does not come, but the game tells the target of its hit, and the spar goes on.
        let (shooter, target) = spar(20_000.0, fields.0, fields.1, (Some(lost_hit), None)).await;
        let (dealt, taken) = hits(&shooter, &target);
        assert_eq!((dealt.clone(), shooter.ended()), (taken, "3 hits".into()));
        assert_eq!(target.named("weave_slug")[1]["fired"], false);
    }

    #[tokio::test(start_paused = true)]
    async fn a_spar_ends_before_any_slug_where_another_player_is_in_view() {
        // Seen by both ships, and by the target alone.
        for both in [true, false] {
            let (mut shooter, mut partner) = games(20_000.0);
            let stranger = ("Stranger", add(SHOOTER, [0.0, 0.0, 30_000.0]), [0.0; 3]);
            if both {
                shooter.players.push(stranger);
            }
            partner.players.push(stranger);
            let (shooter, target) = spar_in((shooter, partner), json!({}), json!({}), |_, _| ()).await;
            assert!(target.ended().contains(": Stranger in view"), "{}", target.ended());
            // A target that ends before it hears the ask leaves the shooter waiting for a consent as long as it watches.
            let ended = if both { ": Stranger in view" } else { "partner did not agree" };
            assert!(shooter.ended().contains(ended), "{}", shooter.ended());
            assert_eq!(hits(&shooter, &target), (vec![], vec![]));
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_target_agrees_to_no_slug_from_a_ship_that_is_not_in_view() {
        let forged = |ours: &mut Post, _: &mut Post| {
            ours.forged = Some(|message| if let Message::Ask { shooter, .. } = message { *shooter = "elsewhere".into() });
        };
        let (shooter, target) = spar_in(games(20_000.0), json!({}), json!({}), forged).await;
        let why = "the ship that asked for the spar is not in view, for Gunner";
        assert!(target.ended().ends_with(why), "{}", target.ended());
        assert!(shooter.ended().ends_with(&format!("partner ended the spar: {why}")), "{}", shooter.ended());
        assert_eq!(shooter.named("drill_shot").len(), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn a_target_agrees_to_no_more_slugs_after_an_injury_or_a_second_hit_on_one_consent() {
        let injured: gmind_testgame::leap_game::Change = |game| {
            game.mock.set_default("get_shell_status", json!({"shell_points": 3.0, "shell_points_cap": 100.0}));
        };
        let twice: gmind_testgame::leap_game::Change = |game| {
            for _ in 0..2 {
                let (at_s, told) = (game.time_s, format!("142 from {GUNNER} [TAG] - Railgun - Hits"));
                game.ship.hull_damage += 142.0;
                game.tell_of_hit(&told);
                game.gun.as_mut().unwrap().told.push((at_s, told));
            }
        };
        let second = "aborted while weaving: shot at without a consent: 142 from Gunner [TAG] - Railgun - Hits";
        for (change, why) in [(injured, "injuries, 3 from 2"), (twice, second)] {
            let (shooter, mut partner) = games(20_000.0);
            partner.later.push((15.0, change));
            let (shooter, target) = spar_in((shooter, partner), json!({}), json!({"weave_deg": 0}), |_, _| ()).await;
            assert!(target.ended().ends_with(why), "{}", target.ended());
            assert!(shooter.ended().ends_with(&format!("partner ended the spar: {why}")), "{}", shooter.ended());
        }
    }

    #[tokio::test(start_paused = true)]
    async fn each_side_ends_the_spar_for_good_below_the_hull_points_that_it_wants_left() {
        let low = json!({"with": "partner", "pilot": PARTNER, "min_hull": 1_900.0, "max_slug_damage": 600.0});
        let (shooter, target) = spar(20_000.0, json!({"spar": low}), json!({"weave_deg": 0}), (None, None)).await;
        assert_eq!(shooter.ended(), "partner tells of 1816 hull points left");
        assert_eq!(target.ended(), "gunner ended the spar: partner tells of 1816 hull points left");
        let low = json!({"with": "gunner", "pilot": GUNNER, "min_hull": 1_900.0, "max_slug_damage": 600.0});
        let (shooter, target) = spar(20_000.0, json!({}), json!({"spar": low, "weave_deg": 0}), (None, None)).await;
        assert_eq!(target.ended(), "1816 hull points left");
        assert_eq!(shooter.ended(), "partner ended the spar: 1816 hull points left");
        assert_eq!(hits(&shooter, &target).1.iter().filter(|(_, hit)| *hit).count(), 2);
    }

    #[tokio::test(start_paused = true)]
    async fn each_side_ends_the_spar_for_good_after_a_slug_that_did_more_damage_than_one_may() {
        let spar = |with: &str, pilot: &str, most: f64| {
            json!({"with": with, "pilot": pilot, "min_hull": 1_000.0, "max_slug_damage": most})
        };
        // Each side in turn allows less than the slugs do, the other more.
        for strict in [0, 1] {
            let (mut shooter, partner) = games(20_000.0);
            shooter.gun.as_mut().unwrap().damage = 700.0;
            let most = |side: usize| if side == strict { 600.0 } else { 1_000.0 };
            let drill = json!({"max_shots": 6, "spar": spar("partner", PARTNER, most(0))});
            let weave = json!({"weave_deg": 0, "spar": spar("gunner", GUNNER, most(1))});
            let (shooter, target) = spar_in((shooter, partner), drill, weave, |_, _| ()).await;
            let (strict, other) = if strict == 0 { (&shooter, &target) } else { (&target, &shooter) };
            assert!(strict.ended().ends_with("a slug did 700 damage, more than 600"), "{}", strict.ended());
            assert!(other.ended().ends_with(&format!("ended the spar: {}", strict.ended())), "{}", other.ended());
            assert_eq!(hits(&shooter, &target).1.iter().filter(|(_, hit)| *hit).count(), 1);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_target_agrees_to_no_more_slugs_than_the_hits_that_it_takes_whatever_the_shooter_allows() {
        let more = json!({"with": "partner", "pilot": PARTNER, "min_hull": 1_000.0, "max_slug_damage": 600.0, "max_hits": 6});
        let (shooter, target) = spar(20_000.0, json!({"max_shots": 12, "spar": more}), json!({"weave_deg": 0}), (None, None)).await;
        assert_eq!(target.ended(), "3 hits");
        assert_eq!(shooter.ended(), "partner ended the spar: 3 hits");
    }

    #[tokio::test(start_paused = true)]
    async fn a_target_ends_the_spar_when_told_of_a_slug_that_it_did_not_agree_to() {
        let forged = |ours: &mut Post, _: &mut Post| {
            ours.forged = Some(|message| if let Message::Shot { slug, .. } = message { *slug += 1 });
        };
        let (shooter, target) = spar_in(games(20_000.0), json!({}), json!({"weave_deg": 0}), forged).await;
        let why = "gunner told of slug 2, which this ship did not agree to";
        assert_eq!(target.ended(), why);
        assert!(shooter.ended().ends_with(&format!("partner ended the spar: {why}")), "{}", shooter.ended());
    }

    #[tokio::test(start_paused = true)]
    async fn a_target_ends_the_spar_when_the_shooter_fires_no_slug_while_the_consent_holds() {
        // The target is beyond the drill's reach, and the shooter's word that it ends the spar is lost.
        let drill = json!({"max_range_m": 15_000.0});
        let lost: (Lost, Lost) = (Some(|message| matches!(message, Message::Stop { .. })), None);
        let (shooter, target) = spar(20_000.0, drill, json!({"weave_deg": 0, "consent_s": 20.0}), lost).await;
        assert_eq!(target.ended(), "gunner fired no slug while the consent held");
        assert!(shooter.ended().ends_with("what partner told last is too old to trust"), "{}", shooter.ended());
        assert_eq!(shooter.named("drill_shot").len(), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn a_spar_fires_no_slug_while_a_rock_stands_between_the_ships() {
        let (mut shooter, partner) = games(20_000.0);
        shooter.others = vec![("rock-2", add(SHOOTER, [0.0, 10_000.0, 0.0]), 5_000.0)];
        let weave = json!({"weave_deg": 0, "consent_s": 20.0});
        let (shooter, target) = spar_in((shooter, partner), json!({"max_shots": 6}), weave, |_, _| {}).await;
        assert!(shooter.ended().ends_with("what partner told last is too old to trust"), "{}", shooter.ended());
        assert!(target.ended().starts_with("gunner ended the spar"), "{}", target.ended());
        assert_eq!(shooter.named("drill_shot").len(), 0);
        let blocked = shooter.named("spar_line");
        assert!(blocked[0]["blocked_by"].as_str().is_some_and(|by| by.starts_with("Rock ")), "{blocked:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_target_that_somebody_else_hits_breaks_off_and_ends_the_spar() {
        let (shooter, mut partner) = games(20_000.0);
        partner.later.push((15.0, |game| {
            let (at_s, told) = (game.time_s, "50 from Stranger [X] - Cutting Laser - Hits");
            game.ship.hull_damage += 50.0;
            game.tell_of_hit(told);
            game.gun.as_mut().unwrap().told.push((at_s, told.into()));
        }));
        let (shooter, target) = spar_in((shooter, partner), json!({}), json!({"weave_deg": 0}), |_, _| ()).await;
        let why = target.ended();
        assert!(why.starts_with("aborted while weaving: hull damage increased from 0.0 to 50.0"), "{why}");
        assert!(why.ends_with("hit by someone other than the ship it spars with"), "{why}");
        assert_eq!(shooter.ended(), format!("partner ended the spar: {why}"));
    }

    #[tokio::test(start_paused = true)]
    async fn a_shooter_ends_the_spar_for_good_when_its_own_ship_is_hit_and_breaks_off_unless_the_target_hit_it() {
        let by_target: gmind_testgame::leap_game::Change = |game| {
            game.ship.hull_damage += 142.0;
            game.tell_of_hit(&format!("142 from {PARTNER} [TAG] - Railgun - Hits"));
        };
        let by_another: gmind_testgame::leap_game::Change = |game| {
            game.ship.hull_damage += 50.0;
            game.tell_of_hit("50 from Stranger [X] - Cutting Laser - Hits");
        };
        let broken_off = "aborted during kite_drill: hull damage increased from 0.0 to 50.0";
        for (hit, ends, is_break_off) in [(by_target, "this ship took 142 damage", false), (by_another, broken_off, true)] {
            let (mut shooter, partner) = games(20_000.0);
            shooter.later.push((12.0, hit));
            let drill = json!({"max_shots": 6});
            let (shooter, target) = spar_in((shooter, partner), drill, json!({"weave_deg": 0}), |_, _| ()).await;
            let ended = shooter.ended();
            assert!(if is_break_off { ended.starts_with(ends) } else { ended == ends }, "{ended}");
            assert_eq!(target.ended(), format!("gunner ended the spar: {ended}"));
            assert!(!slugs(&target, true).is_empty(), "the hit came before the first consent");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn an_unarmed_spar_goes_through_each_slug_with_every_message_and_leaves_its_gun_off_and_empty() {
        let (mut shooter, partner) = games(20_000.0);
        // The test's gun is offline until a drill switches it on.
        shooter.gun.as_mut().unwrap().loaded = 0;
        let drill = json!({"max_shots": 4, "unarmed": true});
        let (shooter, target) = spar_in((shooter, partner), drill, json!({"weave_deg": 0}), |_, _| ()).await;
        let ends = ("all shots fired".to_owned(), "gunner ended the spar: all shots fired".to_owned());
        assert_eq!((shooter.ended(), target.ended()), ends);
        for command in ["fire_weapon", "set_module_online", "load_charge"] {
            assert_eq!(shooter.calls.get(command), None, "{command}");
        }
        // Each slug as it would go armed: agreed to, told of, waited for and reported, and none hit.
        let (agreed, told) = (slugs(&target, true), slugs(&shooter, false));
        assert_eq!(told.iter().map(|(_, slug)| *slug).collect::<Vec<_>>(), [1, 2, 3, 4]);
        assert!(told.iter().all(|(at_s, slug)| agreed.iter().any(|consent| consent.1 == *slug && consent.0 < *at_s)));
        assert_eq!(hits(&shooter, &target), (vec![(1, false), (2, false), (3, false), (4, false)], vec![(1, false), (2, false), (3, false), (4, false)]));
        assert!(shooter.named("drill_shot").iter().all(|shot| shot["unarmed"] == true));
        assert_eq!(shooter.named("drill_summary")[0]["unarmed"], true);
        assert!(target.named("weave_slug").iter().all(|slug| slug["damage"] == 0.0 && slug["hull_left"] == 2_100.0));
    }

    #[tokio::test(start_paused = true)]
    async fn a_spar_fires_one_gun_also_where_two_of_its_name_are_online() {
        let (mut shooter, partner) = games(20_000.0);
        let online = |id| Some(Gun { id, online_s: 0.0, ..Gun::default() });
        (shooter.gun, shooter.second_gun) = (online(RAILGUN_ID), online(SECOND_RAILGUN_ID));
        let (shooter, _) = spar_in((shooter, partner), json!({"max_shots": 4}), json!({"weave_deg": 0}), |_, _| ()).await;
        let shots = shooter.named("drill_shot");
        assert!(shots.len() >= 3, "{}", shooter.ended());
        assert!(shots.iter().all(|shot| shot["module_id"] == RAILGUN_ID), "{shots:?}");
        assert_eq!(shooter.named("drill_summary")[0]["guns"], 1);
    }

    #[tokio::test(start_paused = true)]
    async fn a_spar_ends_with_the_third_hit_also_where_the_shooter_is_near_enough_to_be_a_danger() {
        let (shooter, target) = spar(10_000.0, json!({"max_shots": 6}), json!({"weave_deg": 0}), (None, None)).await;
        assert_eq!(shooter.ended(), "3 hits");
        // The target counts the hits as well, and whether it does so before the shooter's word to stop comes depends on
        // when its legs end, which they do at random.
        let ended = target.ended();
        assert!(["3 hits", "gunner ended the spar: 3 hits"].contains(&ended.as_str()), "{ended}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_spar_fires_on_no_consent_for_another_shooter_or_ship_and_ends_at_a_new_injury() {
        // How the post alters what the target sends, what the shooter then ends with, and how many slugs it fires.
        type Forgery = (fn(&mut Message), &'static str, usize);
        let forgeries: [Forgery; 3] = [
            (
                |message| if let Message::Consent { shooter, .. } = message { *shooter = "somebody".into() },
                "no slug on a consent for another shooter",
                0,
            ),
            (
                |message| if let Message::Consent { ship, .. } = message { *ship = "another-ship".into() },
                "partner agreed for another ship than the one that Partner flies",
                0,
            ),
            (
                |message| if let Message::Consent { slug: 2, injuries, .. } = message { *injuries += 1.0 },
                "partner tells of injuries, 3 from 2",
                1,
            ),
        ];
        for (forge, why, slugs) in forgeries {
            let forged = |_: &mut Post, theirs: &mut Post| theirs.forged = Some(forge);
            let (shooter, target) = spar_in(games(20_000.0), json!({}), json!({"weave_deg": 0}), forged).await;
            assert!(shooter.ended().ends_with(why), "{}", shooter.ended());
            assert_eq!(target.ended(), format!("gunner ended the spar: {why}"));
            assert_eq!(shooter.named("drill_shot").len(), slugs, "{why}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn neither_side_of_a_spar_fires_or_agrees_in_sunlight() {
        // A target in sunlight ends before it hears the ask, so the shooter waits for a consent as long as it watches.
        for (sunlit, other_ended) in [(0, "gunner ended the spar: the ship is in sunlight"), (1, "partner did not agree")] {
            let (mut shooter, mut partner) = games(20_000.0);
            // The rock is on the far side of the ship from the sun, which has not heated the ship up yet.
            let game = if sunlit == 0 { &mut shooter } else { &mut partner };
            (game.rock, game.sunny_k) = (Some((scale(SHOOTER, 2.0), 60_000.0)), 300.0);
            let (shooter, target) = spar_in((shooter, partner), json!({}), json!({"weave_deg": 0}), |_, _| ()).await;
            let (sunlit, other) = if sunlit == 0 { (&shooter, &target) } else { (&target, &shooter) };
            assert!(sunlit.ended().ends_with("the ship is in sunlight"), "{}", sunlit.ended());
            assert!(other.ended().ends_with(other_ended), "{}", other.ended());
            assert_eq!(shooter.named("drill_shot").len(), 0);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn neither_side_of_a_spar_goes_without_gmind_comms() {
        let (mut shooter, mut partner) = games(20_000.0);
        let spar = |with: &str, pilot: &str| json!({"with": with, "pilot": pilot, "min_hull": 1_000.0, "max_slug_damage": 600.0});
        for (game, step) in [
            (&mut shooter, json!({"do": "kite_drill", "spar": spar("partner", PARTNER)})),
            (&mut partner, json!({"do": "weave", "spar": spar("gunner", GUNNER)})),
        ] {
            let step = serde_json::from_value(step).unwrap();
            let err = execute_step(game, &step, 0.0, &RunOptions::default()).await.unwrap_err();
            assert_eq!(format!("{err:#}"), "a spar needs gmind comms");
        }
    }

    #[test]
    fn a_weave_turns_to_the_other_side_after_each_leg_as_long_as_chance_has_it() {
        let start = Instant::now();
        let (run, sight) = ([0.0, 0.0, -1.0], [0.0, 1.0, 0.0]);
        let mut weave = Weave::new(7, 30.0);
        let mut sides = Vec::new();
        let mut now = start;
        for _ in 0..40 {
            let point = weave.next_leg(now, [0.0; 3], run, sight, 4.0).unwrap();
            assert_eq!(weave.next_leg(now, [0.0; 3], run, sight, 4.0), None, "a leg goes on until it is over");
            let way = normalize(point).unwrap();
            // Each leg runs on at 30° to one side, square to the line from the shooter.
            assert!(dot(way, sight).abs() < 1e-9 && (dot(way, run) - 30f64.to_radians().cos()).abs() < 1e-9, "{way:?}");
            sides.push(way[0].signum());
            let (_, ends) = weave.leg.unwrap();
            let leg_s = (ends - now).as_secs_f64();
            assert!((4.0..=8.0).contains(&leg_s), "{leg_s}");
            now = ends;
        }
        assert!(sides.windows(2).all(|pair| pair[0] == -pair[1]), "{sides:?}");
        let straight = Weave::new(7, 0.0).next_leg(start, [0.0; 3], run, sight, 4.0).unwrap();
        assert_eq!(normalize(straight).unwrap(), run);
    }

    #[test]
    fn a_hit_is_the_shooters_only_where_the_game_names_them_as_the_one_who_fired() {
        for (text, theirs) in [
            ("142 from Gunner [TAG] - Railgun - Hits", true),
            ("142 from gunner - Railgun - Hits", true),
            ("Gunner [TAG] misses you", true),
            ("142 from Gunnery [TAG] - Railgun - Hits", false),
            ("41 from Frail Mycena - Penetrates", false),
            ("142 to Gunner [TAG] - Railgun - Hits", false),
        ] {
            assert_eq!(is_from(text, GUNNER), theirs, "{text}");
        }
    }
}

mod pickup_tests {
    use gmind_mission::exec::ExecContext;
    use gmind_mission::exec::pickup::*;
    use gmind_mission::runner::{run_mission, run_steps};
    use gmind_mission::step::parse_mission_str;
    use serde_json::{Value, json};
    use std::collections::BTreeMap;
    use std::time::Duration;
    
    use gmind_testgame::leap_game::{Corruption, LeapGame, REEL_S, STUCK, THEIRS};
    use gmind_mission::runner::RunOptions;
    use gmind_mission::telemetry::LogSink;
    use ghost_world::shapes::{Vec3, add, norm, parse_vec3, sub};
    use gmind_client::{GameError, MockClient};

    const HERE: Vec3 = [2.0e12, 0.0, 0.0];

    /// A ship at rest with loose pieces around it: id, units and distance.
    fn among(pieces: &[(&str, f64, f64)]) -> LeapGame {
        let mut game = LeapGame::new(HERE, [0.0; 3], 0.0);
        let place = |distance_m: f64| add(HERE, [0.0, 0.0, distance_m]);
        game.loose = pieces.iter().map(|&(id, units, at_m)| (id.to_owned(), units, place(at_m))).collect();
        game
    }

    async fn pick(game: &mut LeapGame) -> (Pickup, BTreeMap<String, String>) {
        let options = RunOptions::default();
        let mut missed = BTreeMap::new();
        let mut ctx = ExecContext::new(0.0, &options);
        let is_ore = |object: &Value| object["group_name"] == "Ore";
        let picked = pick_up(game, is_ore, &mut missed, &mut ctx).await.unwrap();
        (picked, missed)
    }

    #[tokio::test(start_paused = true)]
    async fn pieces_come_in_one_after_the_other_the_biggest_first() {
        let mut game = among(&[("small", 2.0, 100.0), ("big", 18.0, 900.0), ("far", 40.0, 3_600.0), ("mid", 12.0, 300.0)]);
        let (picked, missed) = pick(&mut game).await;
        assert_eq!(game.taken, ["big", "mid", "small", "far"]);
        assert_eq!((picked.pieces, picked.hold_full, missed.len()), (4, None, 0));
        assert_eq!((game.aboard, game.loose.len()), (72.0, 0));
        // The way to the far one takes some 20 s.
        assert!((4.0 * REEL_S..4.0 * REEL_S + 26.0).contains(&game.time_s), "{:.1} s", game.time_s);
        assert!((1.0..2.7).contains(&game.unread_s), "ships went unread for {:.1} s", game.unread_s);
    }

    #[tokio::test(start_paused = true)]
    async fn a_piece_that_the_ship_finds_no_way_to_is_left() {
        let mut game = among(&[("near", 5.0, 700.0), ("blocked", 40.0, 3_000.0), ("free", 5.0, -3_500.0)]);
        game.wall = |_, to| to[2] > HERE[2] + 300.0;
        game.wanders = true;
        let (picked, missed) = pick(&mut game).await;
        assert_eq!((picked.pieces, &game.taken), (2, &vec!["near".to_owned(), "free".to_owned()]));
        assert_eq!(missed["blocked"], "the approach did not end in time");
    }

    #[tokio::test(start_paused = true)]
    async fn a_piece_that_does_not_come_counts_for_nothing_and_is_left() {
        let mut game = among(&[(STUCK, 30.0, 700.0), (THEIRS, 20.0, 700.0), ("ours", 5.0, 700.0)]);
        let (picked, missed) = pick(&mut game).await;
        assert_eq!(game.taken, [STUCK, THEIRS, "ours"]);
        assert_eq!((picked.pieces, picked.hold_full, game.aboard), (1, None, 5.0));
        assert_eq!(missed[STUCK], "it did not come");
        assert_eq!(missed[THEIRS], "it was gone, and the hold had gained nothing");
        assert!(game.time_s < 30.0 + 2.0 * REEL_S + 3.0, "{:.1} s", game.time_s);
    }

    #[tokio::test(start_paused = true)]
    async fn a_piece_that_drifted_toward_players_is_left_to_them() {
        let mut game = among(&[("near", 5.0, 700.0), ("far", 40.0, 3_600.0)]);
        // Close enough to be too much danger at the far piece only.
        let place = |side: f64| add(HERE, [0.0, side, 16_000.0]);
        // (they move, as somebody who is seen to stay in place hardly counts)
        let moves = [10.0, 0.0, 0.0];
        game.players = vec![("First", place(200.0), moves), ("Second", place(-200.0), moves)];
        let (picked, missed) = pick(&mut game).await;
        assert_eq!((picked.pieces, &game.taken), (1, &vec!["near".to_owned()]));
        assert!(missed["far"].contains("other players are too close to it"), "{missed:?}");
        let step = r#"[{"do": "take_nearby", "type": "Silicate Ore"}]"#;
        let steps = gmind_mission::step::parse_mission_str(step).unwrap();
        let err = gmind_mission::runner::run_mission(&mut game, &steps, &RunOptions::default()).await.unwrap_err();
        assert!(format!("{err:#}").contains("took no \"Silicate Ore\": other players are too close"), "{err:#}");
        assert_eq!(game.position, HERE);
    }

    #[tokio::test(start_paused = true)]
    async fn a_full_hold_ends_the_pickup_and_says_so() {
        for (room, pieces, aboard, why) in [
            (18.0, 1, 18.0, "message:NotEnoughCargoSpace: 21.00 cargo units would be required"),
            (10.0, 1, 10.0, "not enough cargo room for the rest of it"),
            (0.0, 0, 0.0, "message:NotEnoughCargoSpace"),
        ] {
            let mut game = among(&[("big", 18.0, 900.0), ("mid", 12.0, 300.0), ("small", 2.0, 100.0)]);
            game.ore_room = room;
            let (picked, missed) = pick(&mut game).await;
            assert_eq!((picked.pieces, game.aboard, missed.len()), (pieces, aboard, 0), "{room}");
            assert!(picked.hold_full.as_deref().is_some_and(|full| full.contains(why)), "{:?}", picked.hold_full);
            assert!(!game.full_box, "left the box open");
        }
    }

    #[tokio::test]
    async fn a_piece_whose_cargo_updates_after_disappearing_from_space_still_counts() {
        let mut client = MockClient::new();
        client.set_default("take", json!({"issued": true}));
        // Initial before count (10), check right when No object arrives (10), first settle check (10),
        // second settle check (22 -> +12 arrived after inventory lag).
        client.push_reply("list_cargo", json!({"items": [{"type_name": "Pyroxenite", "quantity": 10.0}]}));
        client.push_reply("list_cargo", json!({"items": [{"type_name": "Pyroxenite", "quantity": 10.0}]}));
        client.push_reply("list_cargo", json!({"items": [{"type_name": "Pyroxenite", "quantity": 10.0}]}));
        client.set_default("list_cargo", json!({"items": [{"type_name": "Pyroxenite", "quantity": 22.0}]}));
        client.push_error("get_direction", GameError::new(-32000, "unknown_object", "No object piece-1 near your ship"));
        let options = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &options);
        let reeled = reel_in(&mut client, "piece-1", "Pyroxenite", &mut ctx).await.unwrap();
        assert_eq!(reeled, Reeled { units: 12.0, left: None });
    }

    #[tokio::test]
    async fn a_failed_look_does_not_mean_that_the_piece_is_gone() {
        let mut client = MockClient::new();
        client.set_default("list_cargo", json!({"items": []})).set_default("take", json!({"issued": true}));
        client.push_error("get_direction", GameError::new(-32002, "rate_limited", "slow down"));
        let options = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &options);
        let err = reel_in(&mut client, "piece-1", "Floe", &mut ctx).await.unwrap_err();
        assert!(err.to_string().contains("slow down"), "{err}");
    }

    /// What dead raiders left comes from another list of the game, behind everything else.
    #[test]
    fn a_loot_begins_with_the_nearest_and_leaves_out_what_is_emptied() {
        let object = |id: &str, group: &str, kind: &str, km: f64, emptied: Value| {
            json!({"ball_id": id, "group_name": group, "type_name": kind, "distance": km * 1_000.0, "emptied": emptied})
        };
        let objects = [
            object("rock", "Asteroid", "Silicate", 2.0, Value::Null),
            object("emptied", "Spawn Container", "Damaged Drifting Cache", 9.0, json!(true)),
            object("full", "Spawn Container", "Miner Wrecks", 29.0, json!(false)),
            object("kill-2", "Wreck", "Spilled Cargo", 28.0, Value::Null),
            object("kill-1", "Wreck", "Spilled Cargo", 25.0, Value::Null),
        ];
        for (kind, picked) in [
            (None, &["kill-1", "kill-2", "full"][..]),
            (Some("spilled cargo"), &["kill-1", "kill-2"]),
            (Some("Damaged Drifting Cache"), &[]),
        ] {
            let ids: Vec<String> = matching_loot_targets(&objects, kind).into_iter().map(|(id, _)| id).collect();
            assert_eq!(ids, picked, "{kind:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_loot_flies_on_and_ends_only_when_the_game_has_emptied_the_wreck() {
        let mut game = LeapGame::new(HERE, [0.0; 3], 0.0);
        let wreck = |id, m: f64| (id, "Wreck", add(HERE, [0.0, 0.0, m]));
        game.wrecks = vec![wreck("near", 2_000.0), wreck("far", 40_000.0)];
        game.emptied_s = 6.0;
        let away = json!({"do": "flight", "to": "point", "point": add(HERE, [100_000.0, 0.0, 0.0])});
        let steps = json!([{"do": "loot_nearby", "radius": 45_000}, away]).to_string();
        let steps = gmind_mission::step::parse_mission_str(&steps).unwrap();
        gmind_mission::runner::run_mission(&mut game, &steps, &RunOptions::default()).await.unwrap();
        assert_eq!(game.looted, ["near", "far"]);
    }

    #[tokio::test(start_paused = true)]
    async fn a_step_that_loots_throws_out_nothing_that_it_or_the_overlay_keeps() {
        let keep = json!({"Iron sulfide": 1.0e9});
        for step in [json!({"do": "loot_nearby"}), json!({"do": "wreck_round", "lookouts": []})] {
            for (by_step, by_overlay) in [(false, false), (true, false), (false, true)] {
                let mut game = LeapGame::new(HERE, [0.0; 3], 0.0);
                game.wrecks = vec![("wreck", "Wreck", add(HERE, [0.0, 1_000.0, 0.0]))];
                // Too little for the 24 m3 that a wreck brings.
                (game.room_m3, game.junk) = (Some(60.0), vec![1, 2]);
                let (mut step, mut options) = (step.clone(), RunOptions::default());
                if by_step {
                    step["keep"] = keep.clone();
                }
                if by_overlay {
                    std::sync::Arc::make_mut(&mut options.overlay).keep = serde_json::from_value(keep.clone()).unwrap();
                }
                let told = format!("{step}, overlay {by_overlay}");
                let steps = gmind_mission::step::parse_mission_str(&json!([step]).to_string()).unwrap();
                let out = gmind_mission::runner::run_steps(&mut game, &steps, &options).await;
                let kept = by_step || by_overlay;
                let expected = if kept { (0, 0) } else { (1, 1) };
                assert_eq!((game.looted.len(), game.cans.len()), expected, "{told}: {out:?}");
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_loot_leaves_what_lies_beside_a_raider_who_brings_corruption() {
        let mut game = LeapGame::new(HERE, [0.0; 3], 0.0);
        let at = |km: f64| add(HERE, [0.0, 0.0, 1_000.0 * km]);
        game.wrecks = vec![("beside it", "Wreck", at(30.0)), ("free", "Wreck", at(-35.0))];
        game.raiders = vec![("Armilla", at(33.0), [0.0; 3])];
        let steps = gmind_mission::step::parse_mission_str(r#"[{"do": "loot_nearby", "radius": 45000}]"#).unwrap();
        let report = gmind_mission::runner::run_mission(&mut game, &steps, &RunOptions::default()).await.unwrap();
        let detail = &report.steps[0].detail;
        assert_eq!((&detail["looted"], &game.looted), (&json!(1), &vec!["free"]));
        let why = "raiders are too close to it: estimate only (no hit): if every raider attacked now (\"Armilla\" 3.0 km), a hit would bring";
        assert!(detail["left"].as_str().unwrap().contains(why), "{detail}");
        // One that is within reach already stays closed as well, unless the pilot has taken an inoculation.
        game.wrecks = vec![("within reach", "Wreck", add(game.position, [0.0, 2_000.0, 0.0]))];
        game.raiders = vec![("Armilla", add(game.position, [0.0, 5_000.0, 0.0]), [0.0; 3])];
        game.corruption = Some(Corruption { inoculations: 1, ..Corruption::default() });
        for is_immune in [false, true] {
            let inoculation = json!({"do": "use", "type": "Psyche Inoculation"});
            let loot = json!({"do": "loot_nearby"});
            let steps = if is_immune { json!([inoculation, loot]) } else { json!([loot]) };
            let steps = gmind_mission::step::parse_mission_str(&steps.to_string()).unwrap();
            let report = gmind_mission::runner::run_mission(&mut game, &steps, &RunOptions::default()).await.unwrap();
            let looted: &[&str] = if is_immune { &["free", "within reach"] } else { &["free"] };
            assert_eq!(game.looted, looted, "{:?}", report.steps.last().unwrap().detail);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_loot_takes_what_dead_raiders_left_within_its_radius_and_logs_where_it_lay() {
        let mut game = LeapGame::new(HERE, [0.0; 3], 0.0);
        let left = add(HERE, [0.0, 0.0, 40_000.0]);
        game.wrecks = vec![("kill", "Wreck", left), ("beyond", "Wreck", add(HERE, [0.0, 0.0, -50_000.0]))];
        // One that the ship threw out, which the test game will not let it loot.
        game.cans = vec![("ours".to_owned(), add(HERE, [0.0, 2_000.0, 0.0]))];
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("watch.ndjson");
        let sink = LogSink::spawn(&path, "gmind-test").unwrap();
        let options = RunOptions { log: Some(sink.clone()), ..RunOptions::default() };
        let steps = gmind_mission::step::parse_mission_str(r#"[{"do": "loot_nearby", "radius": 45000}]"#).unwrap();
        let report = gmind_mission::runner::run_mission(&mut game, &steps, &options).await.unwrap();
        assert_eq!((&report.steps[0].detail["looted"], &game.looted), (&json!(1), &vec!["kill"]));
        sink.flush();
        let log = std::fs::read_to_string(&path).unwrap();
        let lines = log.lines().map(|line| serde_json::from_str::<Value>(line).unwrap());
        let looted: Vec<Value> = lines.filter(|line| line["name"] == "looted").map(|line| line["payload"].clone()).collect();
        assert_eq!(looted.len(), 1, "{looted:?}");
        let what = (&looted[0]["ball_id"], &looted[0]["type"], &looted[0]["group"]);
        assert_eq!(what, (&json!("kill"), &json!("Spilled Cargo"), &json!("Wreck")));
        let at = parse_vec3(&looted[0]["at"]).unwrap();
        assert!(norm(sub(at, left)) < 1.0, "{at:?}");
    }

    #[tokio::test]
    async fn lootable_within_finds_partner_and_own_cargo_containers() {
        // Partner's jettisoned fuel can 80 m away (category 2, only in list_overview) plus our own can.
        let mut client = MockClient::new();
        client.set_default("list_nearby", json!({"objects": []}));
        client.set_default(
            "list_overview",
            json!({"objects": [
                {"ball_id": "ally-can", "group_name": "Cargo Container", "type_name": "Cargo Container", "distance": 80.0, "lootable": true},
                {"ball_id": "our-can", "group_name": "Cargo Container", "type_name": "Cargo Container", "distance": 120.0, "lootable": true}
            ]}),
        );
        // First list_nearby (skip_category_ids: [2]) -> empty; second list_nearby (mine: true) -> our-can.
        client.push_reply("list_nearby", json!({"objects": []}));
        client.push_reply(
            "list_nearby",
            json!({"objects": [{"ball_id": "our-can", "group_name": "Cargo Container", "distance": 120.0}]}),
        );
        let untyped = lootable_within(&mut client, 5_000.0, false).await.unwrap();
        let ids: Vec<String> = matching_loot_targets(&untyped, None).into_iter().map(|(id, _)| id).collect();
        assert_eq!(ids, vec!["ally-can"], "untyped loot_nearby must see ally can and skip own thrown-out can");

        // Explicit Cargo Container finds both partner can and our own can.
        client.push_reply("list_nearby", json!({"objects": []}));
        client.push_reply(
            "list_nearby",
            json!({"objects": [{"ball_id": "our-can", "group_name": "Cargo Container", "distance": 120.0}]}),
        );
        let explicit = lootable_within(&mut client, 5_000.0, wants_cargo_container(Some("Cargo Container"))).await.unwrap();
        let ids: Vec<String> = matching_loot_targets(&explicit, Some("Cargo Container"))
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        assert_eq!(ids, vec!["ally-can", "our-can"], "explicit Cargo Container must include own can too");

        // Fallback when list_overview omits a freshly jettisoned partner can even while our own can is present,
        // and deduplication across string vs integer ball_id encodings.
        let mut fallback_client = MockClient::new();
        fallback_client.set_default("list_overview", json!({"objects": []}));
        fallback_client.push_reply("list_nearby", json!({"objects": []})); // skip_category_ids: [2]
        fallback_client.push_reply(
            "list_nearby",
            json!({"objects": [{"ball_id": 9001, "group_name": "Cargo Container", "type_name": "Cargo Container", "distance": 120.0}]}),
        ); // mine: true
        fallback_client.push_reply(
            "list_nearby",
            json!({"objects": [
                {"ball_id": "9001", "group_name": "Cargo Container", "type_name": "Cargo Container", "distance": 120.0},
                {"ball_id": "fresh-can", "group_name": "Cargo Container", "type_name": "Cargo Container", "distance": 80.0}
            ]}),
        );
        let fallback = lootable_within(&mut fallback_client, 5_000.0, true).await.unwrap();
        let ids: Vec<String> = matching_loot_targets(&fallback, Some("Cargo Container"))
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        assert_eq!(ids, vec!["fresh-can", "9001"]);
    }

    #[tokio::test(start_paused = true)]
    async fn flight_step_travel_honors_rock_path_turn_radii_around_solid_baffle_wall() {
        use ghost_world::shapes::OrientedBox;
        use gmind_mission::exec::nav::{DetourReply, WaypointDetourHook};
        use gmind_testgame::walls::WallWorld;

        let origin = [1.0e9, 0.0, 0.0];
        let goal = add(origin, [12_500.0, 0.0, 0.0]); // far enough for a Leap to pay, so runner enters travel_styled
        let wp0 = add(origin, [350.0, 340.0, 0.0]);
        let wp1 = add(origin, [450.0, 340.0, 0.0]);
        let waypoints = vec![wp0, wp1, goal];
        let tight_radii = vec![8.0, 8.0, 0.0];

        let wall = WallWorld::new(
            "baffle-wall",
            "Structure",
            vec![OrientedBox {
                center: add(origin, [400.0, 0.0, 0.0]),
                axes: [[10.0, 0.0, 0.0], [0.0, 300.0, 0.0], [0.0, 0.0, 120.0]],
            }],
        );

        let wps = waypoints.clone();
        let radii = tight_radii.clone();
        let hook = WaypointDetourHook::in_process(move |_| {
            Ok(DetourReply::RockPath {
                waypoints: wps.clone(),
                turn_radii_m: Some(radii.clone()),
            })
        });
        let opts = RunOptions {
            detour_hook: Some(hook),
            ..RunOptions::default()
        };

        let mut game = LeapGame::new(origin, goal, 0.0);
        game.wall_world = Some(wall);
        game.may_wait_s = f64::INFINITY;
        let mission = json!([{"do": "flight", "to": "point", "point": goal, "gap": 50.0}]);
        let steps = gmind_mission::step::parse_mission_str(&mission.to_string()).unwrap();
        gmind_mission::runner::run_steps(&mut game, &steps, &opts)
            .await
            .expect("flight step rounding baffle wall with tight turn_radii_m must succeed");
        assert_eq!(
            game.wall_hits, 0,
            "Step::Flight via travel_styled -> fly_rock_waypoints must have 0 wall hits (locs={:?}, min_clear={:.1} m)",
            game.wall_hit_locations,
            game.min_wall_clearance_m
        );
        assert!(
            norm(sub(game.position, goal)) <= 100.0,
            "ship must reach goal, ended {:.1} m away",
            norm(sub(game.position, goal))
        );
    }
}

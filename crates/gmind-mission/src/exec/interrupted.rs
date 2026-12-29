//! Puts the ship in danger after each request of a step in turn. The step then stops the ship and ends, the ship gets
//! away, and the step starts again. It has to end as it does without any danger, with nothing done twice.

use crate::exec::escape::Interrupted;
use crate::exec::leap_game::{GameLink, LeapGame};
use crate::runner::{RunOptions, execute_step};
use crate::step::{Step, parse_mission_str};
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
    let options = RunOptions { auto_escape: false, signals, ..RunOptions::default() };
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
        // A cut breaks off two to five pieces.
        end: |game, _| json!((12.0..17.0).contains(&game.aboard)),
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
        step: json!({"do": "travel", "point": GOAL}),
        begin: || in_mild_sunlight(GOAL, 90.0),
        away: AWAY,
        end: |game, _| json!(is_at(game, GOAL, 110.0)),
    })
    .await;
}

#[tokio::test(start_paused = true)]
async fn a_ship_interrupted_on_its_way_into_shade_ends_there() {
    interrupt_everywhere(Scene {
        step: json!({"do": "shade"}),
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

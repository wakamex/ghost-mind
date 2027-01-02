#![allow(clippy::disallowed_methods, unused_imports)]
mod combat_tests {
    use ghost_world::atlas::{Atlas, WreckVisit};
    use ghost_world::flight::DRAG_ASIDE;
    use gmind_mission::exec::ExecContext;
    use gmind_spec::ballistics::{COAST_TAU_S, aim_after, check_aim_and_line, coasted, coasted_s, way_after};
    use gmind_mission::exec::wreck_fields::Ahead;
    use gmind_mission::raid::Raid;
    use gmind_mission::step::{ClearFerals, ModuleTarget, WreckLookout};
    use gmind_mission::telemetry::LogSink;
    use gmind_spec::ballistics::SlugWay;
    use gmind_spec::fuel::BINGO_FUEL;
    use gmind_spec::helm::Helm;
    use gmind_spec::helm::FriendTracks;
    use gmind_spec::track::{Eyes, Passers, Sight, in_turn, pick_look_others};
    use anyhow::Result;
    use ghost_world::shapes::{Vec3, add, cross, dot, norm, normalize, scale, sub};
    use ghost_world::track::Course;
    use gmind_client::{GhostClient, MockClient};
    use gmind_mission::daemon::now_ms;
    use gmind_mission::resolve::{ResolvedModule, parse_vec3};
    use gmind_mission::safety::{NearbyShipSummary, SafetySnapshot, read_safety_snapshot};
    use gmind_mission::stack::StackFileEntry;
    use gmind_mission::step::{MissionStep, Step, parse_mission_str};
    use serde_json::{Value, json};
    use std::collections::{BTreeMap, HashSet};
    use std::path::PathBuf;
    use std::time::Duration;
    use tokio::time::Instant;
use gmind_mission::exec::combat::*;
use gmind_mission::daemon::write_stop_request;
use gmind_testgame::gun_game::{Gun, NPCS_LISTED_S, Npc};
use gmind_testgame::leap_game::{Change, LeapGame, OUR_PILOT, RAILGUN_ID, SECOND_RAILGUN_ID, pilot_id};
use gmind_mission::overlay::{AvoidZone, LocalOverlay};
use gmind_mission::raid::Target;
use gmind_mission::runner::{RunOptions, execute_step};
use gmind_mission::safety::SafetyLimits;
use std::sync::Arc;

const SHIP: Vec3 = [500_000.0, 0.0, 0.0];

#[test]
fn lead_point_intercepts_moving_target() {
    let muzzle = [0.0, 0.0, 0.0];
    let target = [40_000.0, 0.0, 0.0];
    let target_vel = [0.0, 100.0, 0.0];
    let (aim, t) = lead_point(muzzle, [0.0; 3], target, target_vel, 8_000.0).unwrap();
    let expected_target = add(target, scale(target_vel, t));
    assert!(norm(sub(aim, expected_target)) < 1e-3);
    assert!((t - 5.0).abs() < 0.02, "t={t}");
}

#[test]
fn only_npc_ships_of_the_allowed_types_are_targets() {
    let allowed = vec!["Frail Mycena".to_owned()];
    let ship = json!({
        "npc": true, "type_name": "Frail Mycena", "name": "", "pilot_name": null,
        "owner_id": 500_021, "owner_name": "Unknown"
    });
    assert!(is_allowed_drill_target(&ship, &allowed));
    for (field, value, allows) in [
        ("owner_name", json!(""), true),
        ("npc", json!(false), false),
        ("npc", json!(null), false),
        ("type_name", json!("Heavy Watcher"), false),
        ("pilot_name", json!("Pilot"), false),
        ("owner_id", json!(1_900_000_001), false),
        ("owner_id", json!(null), false),
    ] {
        let mut other = ship.clone();
        other[field] = value;
        assert_eq!(is_allowed_drill_target(&other, &allowed), allows, "{other}");
    }
}

#[test]
fn plan_leap_pulse_uses_oblique_heading_to_avoid_overshoot() {
    let plan = plan_leap_pulse(
        [39_000.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [80.0, 0.0, 0.0],
        38_500.0,
        43_000.0,
        4.0,
    )
    .expect("should plan pulse near min range");
    assert!(plan.angle_deg > 0.0, "expected oblique angle: {plan:?}");
}

/// A ship with a gun in the wide shadow of a rock, and Mycenas at these places as seen from it.
fn range(places: &[Vec3]) -> LeapGame {
    let mut game = LeapGame::new(SHIP, [0.0; 3], 0.0);
    game.rock = Some((sub(SHIP, [90_000.0, 0.0, 0.0]), 60_000.0));
    game.gun = Some(Gun::default());
    let npc = |(id, place): (_, &Vec3)| Npc::new(id, "Frail Mycena", add(SHIP, *place));
    game.npcs = ["npc-1", "npc-2", "npc-3", "npc-4", "npc-5"].into_iter().zip(places).map(npc).collect();
    game
}

/// Takes the step with these fields. Returns how it ended and the shots it logged.
async fn drill(game: &mut LeapGame, fields: Value, options: RunOptions) -> (Result<Value>, Vec<Value>) {
    let (out, shots, _) = drill_and_log(game, fields, options).await;
    (out, shots)
}

/// Takes the step with these fields. Returns how it ended, the shots it logged and all that it logged.
async fn drill_and_log(game: &mut LeapGame, fields: Value, options: RunOptions) -> (Result<Value>, Vec<Value>, Vec<Value>) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("watch.ndjson");
    let sink = LogSink::spawn(&path, "gmind-test").unwrap();
    let mut step = json!({"do": "kite_drill", "offline_after": true});
    step.as_object_mut().unwrap().extend(fields.as_object().unwrap().clone());
    let step = serde_json::from_value(step).unwrap();
    let signals = Some(game.signals.clone());
    let options = RunOptions { log: Some(sink.clone()), signals, ..options };
    let out = game.share(async |mut link| execute_step(&mut link, &step, 0.0, &options).await).await;
    sink.flush();
    let log = std::fs::read_to_string(&path).unwrap();
    let lines: Vec<Value> = log.lines().map(|line| serde_json::from_str(line).unwrap()).collect();
    let named = |name| lines.iter().filter(move |line| line["name"] == name);
    let ends: Vec<_> = named("drill_summary").collect();
    assert_eq!(ends.len(), 1);
    let shots: Vec<_> = named("drill_shot").map(|line| line["payload"].clone()).collect();
    assert_eq!(ends[0]["payload"]["shots_fired"], shots.len());
    let missed = shots.iter().filter(|shot| shot["hit"] == false).count();
    assert_eq!(ends[0]["payload"]["misses"], missed);
    let guns = [&game.gun, &game.second_gun].map(|gun| gun.as_ref().map_or(0, |gun| gun.shots.len()));
    if fields["unarmed"] == true {
        assert_eq!(guns.iter().sum::<usize>(), 0, "{out:?}");
    } else {
        assert_eq!(guns.iter().sum::<usize>(), shots.len(), "{out:?}");
        // A test with two guns sees for itself which the drill switched off.
        if game.second_gun.is_none() {
            assert!(game.gun.as_ref().unwrap().offline_s.is_finite(), "{out:?}");
        }
    }
    (out, shots, lines)
}

/// The payloads of the decisions named `name` in `log`.
fn decisions<'a>(log: &'a [Value], name: &str) -> Vec<&'a Value> {
    log.iter().filter(|line| line["name"] == name).map(|line| &line["payload"]).collect()
}

#[tokio::test(start_paused = true)]
async fn the_lead_meets_a_target_that_goes_round_where_its_circle_takes_it() {
    let course = Course { at_s: 0.0, place: [0.0, 14_000.0, 0.0], velocity: [400.0, 0.0, 0.0], turns: [0.0, 0.0, 0.1] };
    let (at, ship, bearing) = (Instant::now(), [0.0; 3], Default::default());
    let sight = Sight { at, ship, ship_velocity: [0.0; 3], ship_nose: None, engine_mps: 0.0, target: course.place, course: Some(course), bearing, target_radius_m: 0.0, solar_system_id: None, coast_tau_s: COAST_TAU_S, leaping: false, target_leap: None, recent_speed_mps: None };
    let aim = aim_after(&sight, 8_000.0, 0.05).unwrap();
    let closest_m = (500..40_000)
        .map(|step| f64::from(step) * 1e-4)
        .map(|s| norm(sub(scale(aim.to, 8_000.0 * (s - 0.05)), course.place_after(s))))
        .fold(f64::INFINITY, f64::min);
    assert!(closest_m < 3.0, "{closest_m:.1} m, {:?} in {:.2} s", aim.to, aim.lead_s);
    // Looks every 500 ms for 3 s, as the game shows them by its ticks of 10 ms.
    let looks: Vec<(f64, Vec3)> = (0..7).map(|step| f64::from(step) * 0.5 + 0.003 * f64::from(step % 3)).map(|s| ((s / 0.01).floor() * 0.01 + 0.0, course.place_after(s - 3.0))).collect();
    let seen = Course::through(&looks).unwrap();
    let off_m = norm(sub(seen.place_after(2.0), course.place_after(2.0)));
    assert!(off_m < 5.0, "{off_m:.1} m off, {seen:?}");
}

#[tokio::test(start_paused = true)]
async fn a_drill_hits_a_target_that_goes_round_by_the_turn_of_its_course() {
    // A feral 14 km away goes round at 400 m/s on a circle of 4 km. Led as if it flew straight on, a slug would pass
    // some 60 m beside it, where the game counts a hit within 25 m. This game takes 0.25 s for an order, so that the
    // slug leaves 0.3 s after it is sent.
    let mut game = range(&[[0.0, 14_000.0, 0.0]]);
    (game.npcs[0].velocity, game.npcs[0].turns, game.npcs[0].hull) = ([400.0, 0.0, 0.0], [0.0, 0.0, 0.1], 1e9);
    let (out, shots) = drill(&mut game, json!({"max_shots": 6, "launch_s": 0.3}), RunOptions::default()).await;
    let out = out.unwrap();
    assert_eq!((&out["shots_fired"], &out["hits"]), (&json!(6), &json!(6)), "{shots:?}");
    // It turns by 5.73 degrees a second, which four to seven looks tell within some 15%.
    let turns = |shot: &Value| shot["turn_deg_s"].as_f64().is_some_and(|deg_s| (deg_s - 5.73).abs() < 0.9);
    assert!(shots.iter().all(turns), "{shots:?}");
}

#[tokio::test(start_paused = true)]
async fn a_drill_looks_at_its_target_five_times_a_second_on_a_connection_of_its_own_or_twice_on_its_one_and_tells_how_far_off_its_course_was_4_s_on() {
    for (has_no_link, least) in [(false, 4.5), (true, 1.5)] {
        let mut game = range(&[[0.0, 14_000.0, 0.0]]);
        (game.npcs[0].velocity, game.npcs[0].hull) = ([40.0, 0.0, 0.0], 1e9);
        game.printer.borrow_mut().has_no_link = has_no_link;
        let (out, shots, log) = drill_and_log(&mut game, json!({"max_shots": 4}), RunOptions::default()).await;
        assert_eq!(out.unwrap()["shots_fired"], 4, "{has_no_link}");
        assert!(shots.iter().all(|shot| shot["hit"] == true), "{has_no_link}: {shots:?}");
        let looks = game.calls["get_direction"] as f64;
        assert!(looks / game.time_s >= least, "{has_no_link}: {looks} looks in {:.1} s", game.time_s);
        let summary = &decisions(&log, "drill_summary")[0];
        let checked = &summary["ahead_4s"]["Frail Mycena"];
        assert!(checked["checks"].as_u64() > Some(10) && checked["max_m"].as_f64() < Some(1.0), "{has_no_link}: {summary}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_drill_hits_a_moving_target_from_where_it_is_and_logs_each_shot() {
    let mut game = range(&[[14_000.0, 3_000.0, 0.0]]);
    game.npcs[0].velocity = [-20.0, 38.0, 0.0];
    // The target shoots back all the while.
    let missed = |at: u32| (f64::from(at) * 0.7, "Frail Mycena misses you completely".to_owned());
    game.gun.as_mut().unwrap().told = (0..100).map(missed).collect();
    let (out, shots) = drill(&mut game, json!({"max_shots": 6}), RunOptions::default()).await;
    let out = out.unwrap();
    assert_eq!((&out["hits"], &out["misses"], &out["damage"]), (&json!(6), &json!(0), &json!(852.0)));
    assert_eq!((&out["ended"], &out["kills"]), (&json!("all shots fired"), &json!(0)));
    assert!(game.engaged.is_empty(), "leapt without a distance to keep");
    // The drill counts the charges after each shot, before the first, for the load and before the first shot
    // after it.
    assert_eq!(game.calls["list_charges"], 9);
    let gun = game.gun.unwrap();
    assert_eq!(gun.loads, 1);
    // The game tells of a hit 0.2 s after it.
    let hits = gun.told.iter().filter(|(_, text)| text.ends_with("Railgun - Hits"));
    let hit_s: Vec<f64> = hits.map(|(at_s, _)| at_s - 0.2).collect();
    // Two looks tell the target's course, and the slug leaves 0.035 s after the order.
    let listed_s = game.npcs[0].seen_s.unwrap() + NPCS_LISTED_S;
    assert!(gun.shots[0].0 < listed_s + 3.0, "first shot after {} s", gun.shots[0].0);
    for (n, (shot, (at_s, aim, _))) in shots.iter().zip(&gun.shots).enumerate() {
        assert_eq!((&shot["shot"], &shot["hit"], &shot["damage"]), (&json!(n + 1), &json!(true), &json!(142.0)));
        assert_eq!((&shot["aim"], &shot["target_type"]), (&json!(aim), &json!("Frail Mycena")));
        assert_eq!(shot["text"], "142 to Frail Mycena - Railgun - Hits");
        // The four slugs that the gun loads once the fourth has left show nowhere until they are in.
        assert_eq!(shot["slugs_left"], if n == 3 { 42.0 } else { 49.0 - n as f64 });
        let place = add([14_000.0, 3_000.0, 0.0], scale(game.npcs[0].velocity, *at_s));
        let near = |field: &str, value: f64, by: f64| {
            let logged = shot[field].as_f64().unwrap();
            assert!((logged - value).abs() < by, "shot {}: {field} {logged}, not {value}", n + 1);
        };
        near("range_m", norm(place), 30.0);
        // Where the slug met the target, which is where a target that it destroys leaves its wreck.
        let met = add(game.npcs[0].from, scale(game.npcs[0].velocity, hit_s[n]));
        let meets_at = parse_vec3(&shot["meets_at"]).unwrap();
        assert!(norm(sub(meets_at, met)) < 5.0, "shot {}: meets at {meets_at:?}, not {met:?}", n + 1);
        near("target_mps", 42.94, 0.5);
        near("lead_s", LAUNCH_S + norm(place) / 8_000.0, 0.05);
        // The weapon cools down for 4 s, and loads for 5 s more after the fourth shot. The drill looks at it
        // often from when it was ready after the shot before, and waits for it no more after its last shot.
        match n {
            0 => near("ready_s", 4.2, 0.4),
            // The gun loads from the time that the last slug leaves, while it cools down.
            3 => near("ready_s", 11.2, 0.3),
            5 => assert!(shot["ready_s"].is_null(), "after the last shot: {}", shot["ready_s"]),
            _ => near("ready_s", 4.05, 0.05),
        }
        let ahead = shot["ahead_right_up"][0].as_f64().unwrap();
        assert!((ahead + dot(normalize(place).unwrap(), [1.0, 0.0, 0.0])).abs() < 0.01, "{ahead}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_drill_loads_once_the_gun_reads_empty_when_the_game_will_not_load_it_while_it_cools_down() {
    let mut game = range(&[[0.0, 14_000.0, 0.0]]);
    game.gun.as_mut().unwrap().no_loads_cooling = true;
    let (out, shots) = drill(&mut game, json!({"max_shots": 5}), RunOptions::default()).await;
    assert_eq!(out.unwrap()["ended"], "all shots fired");
    // The game refuses the order as the last slug leaves, and takes the one after the cooldown.
    assert_eq!((game.calls["load_charge"], game.gun.unwrap().loads), (2, 1));
    let ready_s = shots[3]["ready_s"].as_f64().unwrap();
    assert!((14.7..15.3).contains(&ready_s), "ready {ready_s} s after the fourth shot");
}

#[tokio::test(start_paused = true)]
async fn a_shot_that_misses_is_logged_as_a_miss() {
    let mut game = range(&[[0.0, 14_000.0, 0.0]]);
    game.npcs[0].swing = [400.0, 0.0, 0.0];
    let (out, shots) = drill(&mut game, json!({"max_shots": 8}), RunOptions::default()).await;
    let told = game.gun.unwrap().told.len();
    let out = out.unwrap();
    assert_eq!(out["hits"], told);
    assert_eq!(shots.iter().filter(|shot| shot["hit"] == true).count(), told);
    let misses = shots.iter().filter(|shot| shot["hit"] == false && shot["damage"] == 0.0);
    assert_eq!(misses.count(), 8 - told);
    assert!(told < 6, "{told} hits on a target that swings");
    // Its burst lists the damage of the hits alone.
    assert_eq!((&out["bursts"][0]["shots"], &out["bursts"][0]["damage"]), (&json!(8), &json!(vec![142.0; told])));
}

#[tokio::test(start_paused = true)]
async fn a_drill_turns_to_the_next_target_when_one_is_destroyed() {
    for (most, kills, shots_fired) in [(None, 2, 4), (Some(1), 1, 2)] {
        let mut game = range(&[[0.0, 14_000.0, 0.0], [0.0, 0.0, 16_000.0]]);
        for npc in &mut game.npcs {
            npc.hull = 250.0;
        }
        let (out, shots) = drill(&mut game, json!({"max_kills": most}), RunOptions::default()).await;
        let out = out.unwrap();
        assert_eq!((&out["kills"], &out["shots_fired"]), (&json!(kills), &json!(shots_fired)), "{out}");
        let killed: Vec<_> = shots.iter().map(|shot| shot["kill"] == true).collect();
        assert_eq!(killed, [false, true, false, true][..shots_fired]);
        // The shots at each target are a burst of their own.
        let bursts = out["bursts"].as_array().unwrap().iter().map(|burst| (&burst["target_ball_id"], &burst["shots"]));
        let each = [(json!("npc-1"), json!(2)), (json!("npc-2"), json!(2))];
        assert!(bursts.eq(each[..kills].iter().map(|(ball_id, shots)| (ball_id, shots))), "{out}");
    }
}

/// A range with a second Railgun of the same kind, which hits harder, and both guns online.
fn two_guns(places: &[Vec3]) -> LeapGame {
    let mut game = range(places);
    game.gun = Some(Gun { online_s: 0.0, ..Gun::default() });
    game.second_gun = Some(Gun { id: SECOND_RAILGUN_ID, online_s: 0.0, damage: 200.0, ..Gun::default() });
    game
}

/// When the slugs of `gun` left.
fn fired_s(gun: &Option<Gun>) -> Vec<f64> {
    gun.as_ref().unwrap().shots.iter().map(|shot| shot.0).collect()
}

#[tokio::test(start_paused = true)]
async fn a_drill_fires_each_online_gun_of_its_name_at_its_own_pace_while_the_slugs_of_the_others_fly() {
    // Two guns that cycle in 3.8 and 4.5 s, as two Railguns did, at a target so far away that the game tells of a
    // hit some 5.1 s after the order.
    let mut game = two_guns(&[[39_000.0, 0.0, 0.0]]);
    (game.npcs[0].hull, game.npcs[0].seen_s, game.order_s) = (100_000.0, Some(-10.0), 0.02);
    for (gun, cycle_s) in [(&mut game.gun, 3.8), (&mut game.second_gun, 4.5)] {
        let gun = gun.as_mut().unwrap();
        (gun.cycle_s, gun.loaded) = (cycle_s, 20);
    }
    // The second gun cools down after an earlier shot, and the first does not wait for it.
    game.second_gun.as_mut().unwrap().ready_s = 2.0;
    // As many slugs as the capacitor holds without a wait.
    let (out, shots) = drill(&mut game, json!({"max_shots": 7}), RunOptions::default()).await;
    let out = out.unwrap();
    assert_eq!((&out["guns"], &out["shots_fired"], &out["hits"]), (&json!(2), &json!(7), &json!(7)), "{out}");
    assert_eq!(out["bursts"].as_array().unwrap().len(), 1);
    // Each shot has the hit of its own gun.
    let damage = |shot: &Value| if shot["module_id"] == RAILGUN_ID { 142.0 } else { 200.0 };
    assert!(shots.iter().all(|shot| shot["damage"] == damage(shot)), "{shots:?}");
    let (first, second) = (fired_s(&game.gun), fired_s(&game.second_gun));
    assert!(first[0] < 2.0 && second[0] >= 2.0, "{first:?} {second:?}");
    // From its second cycle on each gun fires soon after it can, long before the game tells what its last slug did.
    for (fired, cycle_s) in [(&first, 3.8), (&second, 4.5)] {
        let gaps: Vec<f64> = fired.windows(2).map(|pair| pair[1] - pair[0]).collect();
        assert!(gaps[1..].iter().all(|gap| (cycle_s..cycle_s + 0.3).contains(gap)), "{gaps:?}");
    }
    for gun in [&game.gun, &game.second_gun] {
        assert!(gun.as_ref().unwrap().offline_s.is_finite());
    }
    // Slugs that get there within 1.5 s of each other say that their hits cannot be told apart.
    let fired_ms = |shot: &Value| shot["fired_ms"].as_u64().unwrap();
    let mixed = |shot: &Value, other: &Value| {
        shot["mixed_with"].as_array().is_some_and(|mixed| mixed.contains(&json!(fired_ms(other))))
    };
    let mut pairs = 0;
    for (i, shot) in shots.iter().enumerate() {
        for other in &shots[i + 1..] {
            let apart_ms = fired_ms(shot).abs_diff(fired_ms(other));
            assert!(apart_ms > 1_000 || (mixed(shot, other) && mixed(other, shot)), "{shot} {other}");
            assert!(apart_ms < 2_000 || !(mixed(shot, other) || mixed(other, shot)), "{shot} {other}");
            pairs += usize::from(apart_ms < 1_000);
        }
    }
    assert!(pairs > 0, "{shots:?}");
}

/// Three Frail Mycenas that three slugs destroy, at which two guns fire about every 2 s while a slug takes some 4 s
/// to tell what it did.
fn three_to_destroy() -> LeapGame {
    let mut game = two_guns(&[[29_000.0, 0.0, 0.0], [0.0, 30_000.0, 0.0], [0.0, 0.0, 31_000.0]]);
    let second = game.second_gun.as_mut().unwrap();
    (second.damage, second.ready_s) = (142.0, 2.0);
    for npc in &mut game.npcs {
        (npc.hull, npc.seen_s) = (300.0, Some(-10.0));
    }
    game
}

/// How many of `shots` went to `id`.
fn shots_at(shots: &[Value], id: &str) -> usize {
    shots.iter().filter(|shot| shot["target_ball_id"] == id).count()
}

#[tokio::test(start_paused = true)]
async fn a_drill_turns_to_the_next_target_once_the_slugs_on_their_way_should_destroy_this_one() {
    let mut game = three_to_destroy();
    let (out, shots) = drill(&mut game, json!({"max_shots": 20, "max_kills": 3}), RunOptions::default()).await;
    let out = out.unwrap();
    assert_eq!((&out["kills"], &out["ended"]), (&json!(3), &json!("enough targets destroyed")), "{out}");
    // The first kill shows what destroys one of the kind, and no slug more goes to the others.
    assert_eq!((shots_at(&shots, "npc-2"), shots_at(&shots, "npc-3")), (3, 3), "{shots:?}");
    // The first slug to the third left while the slug that destroyed the second was on its way.
    let mut second = shots.iter().filter(|shot| shot["target_ball_id"] == "npc-2");
    let killer = second.find(|shot| shot["kill"] == true).unwrap();
    let arrived_ms = killer["fired_ms"].as_f64().unwrap() + killer["lead_s"].as_f64().unwrap() * 1_000.0;
    let third = shots.iter().find(|shot| shot["target_ball_id"] == "npc-3").unwrap();
    assert!(third["fired_ms"].as_f64().unwrap() < arrived_ms, "{third} {killer}");
}

#[tokio::test(start_paused = true)]
async fn a_drill_fires_at_no_further_target_where_the_slugs_on_their_way_should_make_the_last_kill_that_it_wants() {
    let mut game = three_to_destroy();
    let fields = json!({"max_shots": 20, "kills_wanted": {"Frail Mycena": 2}});
    let (out, shots) = drill(&mut game, fields, RunOptions::default()).await;
    let out = out.unwrap();
    assert_eq!((&out["kills"], &out["ended"]), (&json!(2), &json!("enough targets destroyed")), "{out}");
    assert_eq!((shots_at(&shots, "npc-2"), shots_at(&shots, "npc-3")), (3, 0), "{shots:?}");
}

#[tokio::test(start_paused = true)]
async fn a_drill_fires_no_gun_of_its_name_that_is_offline_and_only_the_one_that_it_names_by_module_id() {
    for (weapon, fired) in [(json!("Railgun"), (5, 0)), (json!(SECOND_RAILGUN_ID), (0, 5))] {
        let mut game = two_guns(&[[14_000.0, 3_000.0, 0.0]]);
        if weapon == "Railgun" {
            game.second_gun.as_mut().unwrap().online_s = f64::INFINITY;
        }
        let other = |game: &LeapGame| {
            let gun = if fired.0 == 0 { &game.gun } else { &game.second_gun };
            gun.as_ref().map(|gun| (gun.online_s, gun.offline_s))
        };
        let was = other(&game);
        let (out, _) = drill(&mut game, json!({"weapon": weapon, "max_shots": 5}), RunOptions::default()).await;
        assert_eq!(out.unwrap()["guns"], 1, "{weapon}");
        assert_eq!((fired_s(&game.gun).len(), fired_s(&game.second_gun).len()), fired, "{weapon}");
        // The other gun stays as it was.
        assert_eq!(other(&game), was, "{weapon}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_drill_takes_in_a_gun_of_its_name_that_comes_online_after_it_started() {
    // A mission switched the second gun on just before the drill, and the game shows it online 3 s later.
    let mut game = two_guns(&[[14_000.0, 3_000.0, 0.0]]);
    game.second_gun.as_mut().unwrap().online_s = 3.0;
    let (out, _) = drill(&mut game, json!({"max_shots": 6}), RunOptions::default()).await;
    assert_eq!(out.unwrap()["guns"], 2);
    let (first, second) = (fired_s(&game.gun), fired_s(&game.second_gun));
    assert!(!first.is_empty() && second.first() > Some(&3.0), "{first:?} {second:?}");
}

#[tokio::test(start_paused = true)]
async fn a_drill_whose_second_gun_alone_is_online_fires_that_one_and_leaves_the_first_as_it_is() {
    let mut game = two_guns(&[[14_000.0, 3_000.0, 0.0]]);
    game.gun.as_mut().unwrap().online_s = f64::INFINITY;
    let (out, _) = drill(&mut game, json!({"max_shots": 5}), RunOptions::default()).await;
    assert_eq!(out.unwrap()["guns"], 1);
    assert_eq!((fired_s(&game.gun).len(), fired_s(&game.second_gun).len()), (0, 5));
    let first = game.gun.as_ref().unwrap();
    assert_eq!((first.online_s, first.offline_s), (f64::INFINITY, f64::INFINITY));
}

#[tokio::test(start_paused = true)]
async fn a_drill_whose_guns_are_all_offline_arms_and_fires_all_generator_safe_guns() {
    let mut game = two_guns(&[[14_000.0, 3_000.0, 0.0]]);
    game.gun.as_mut().unwrap().online_s = f64::INFINITY;
    game.second_gun.as_mut().unwrap().online_s = f64::INFINITY;
    let (out, _) = drill(&mut game, json!({"max_shots": 6}), RunOptions::default()).await;
    assert_eq!(out.unwrap()["guns"], 2);
    assert!(!fired_s(&game.gun).is_empty() && !fired_s(&game.second_gun).is_empty());
}

#[tokio::test(start_paused = true)]
async fn a_drill_fires_on_with_the_guns_that_still_hold_charges_once_one_has_none_left() {
    let mut game = two_guns(&[[14_000.0, 3_000.0, 0.0]]);
    (game.second_gun.as_mut().unwrap().loaded, game.second_gun.as_mut().unwrap().spare) = (1, 0);
    let (out, _) = drill(&mut game, json!({"max_shots": 5}), RunOptions::default()).await;
    assert_eq!(out.unwrap()["ended"], "all shots fired");
    assert_eq!((fired_s(&game.gun).len(), fired_s(&game.second_gun).len()), (4, 1));
}

#[tokio::test(start_paused = true)]
async fn a_drill_loads_the_gun_that_the_game_tells_is_empty() {
    let mut game = two_guns(&[[14_000.0, 3_000.0, 0.0]]);
    game.second_gun.as_mut().unwrap().loaded = 1;
    let (out, _) = drill(&mut game, json!({"max_shots": 4}), RunOptions::default()).await;
    assert_eq!(out.unwrap()["shots_fired"], 4);
    assert_eq!([&game.gun, &game.second_gun].map(|gun| gun.as_ref().unwrap().loads), [0, 1]);
}

#[tokio::test(start_paused = true)]
async fn a_drill_counts_the_hits_between_two_of_its_leaps_as_one_burst() {
    // The target comes on, and the drill leaps back from it between its shots.
    let mut game = range(&[[0.0, 20_000.0, 0.0]]);
    (game.npcs[0].velocity, game.npcs[0].hull) = ([0.0, -300.0, 0.0], 100_000.0);
    let (out, _) = drill(&mut game, json!({"max_shots": 6, "min_range_m": 15_000.0}), RunOptions::default()).await;
    let out = out.unwrap();
    let shots = fired_s(&game.gun);
    let between = game.engaged.iter().filter(|(at_s, _)| (shots[0]..shots[5]).contains(at_s)).count();
    let bursts = out["bursts"].as_array().unwrap();
    assert!(between > 0 && bursts.len() == between + 1, "{between} Leaps between shots: {out}");
    // Each burst ends where the next Leap begins.
    let fired_ms = |burst: &Value| burst["fired_ms"].as_u64().unwrap();
    let ends_ms = bursts.iter().map(|burst| fired_ms(burst) + (burst["span_s"].as_f64().unwrap() * 1e3) as u64);
    assert!(ends_ms.zip(&bursts[1..]).all(|(end, next)| end < fired_ms(next)), "{out}");
    let total = bursts.iter().map(|burst| (burst["shots"].as_u64().unwrap(), burst["damage"].as_array().unwrap().len()));
    assert_eq!(total.fold((0, 0), |sum, (shots, hits)| (sum.0 + shots, sum.1 + hits as u64)), (6, 6));
}

#[tokio::test(start_paused = true)]
async fn a_drill_ends_once_it_knows_that_its_last_target_is_destroyed() {
    let mut game = range(&[[0.0, 14_000.0, 0.0]]);
    game.npcs[0].hull = 250.0;
    // The shot that destroys the target is the last one loaded, so the weapon would cool down and load.
    game.gun.as_mut().unwrap().loaded = 2;
    let (out, shots) = drill(&mut game, json!({"max_kills": 1}), RunOptions::default()).await;
    let out = out.unwrap();
    assert_eq!((&out["ended"], &out["kills"]), (&json!("enough targets destroyed"), &json!(1)), "{out}");
    assert_eq!((&shots[1]["kill"], &shots[1]["ready_s"]), (&json!(true), &Value::Null));
    let gun = game.gun.unwrap();
    let told_s = gun.told.iter().rfind(|(_, text)| text.ends_with("Railgun - Hits")).unwrap().0;
    assert!(game.time_s < told_s + 1.0, "ended {:.2} s after the game told of the hit", game.time_s - told_s);
    // It orders the load as the last slug leaves, but waits for nothing of it.
    assert!(gun.loads == 1 && game.time_s < gun.loaded_s, "{} loads", gun.loads);
}

#[tokio::test(start_paused = true)]
async fn a_drill_in_the_daemon_leaves_no_lock_or_shot_of_its_targets_to_escape_from() {
    let mut game = range(&[[0.0, 14_000.0, 0.0]]);
    // The target locks the ship and fires at it, for no damage.
    game.hits = vec![(3.0, 0.0)];
    let options = RunOptions { auto_escape: false, ..RunOptions::default() };
    let (out, shots) = drill(&mut game, json!({"max_shots": 2}), options).await;
    assert_eq!((&out.unwrap()["ended"], shots.len()), (&json!("all shots fired"), 2));
    let tells = game.signals.tells_of_hit() || game.signals.tells_of_lock();
    assert!(!tells, "the daemon's loop would escape after the drill");
}

#[tokio::test(start_paused = true)]
async fn damage_since_its_start_ends_a_drill() {
    let mut game = range(&[[0.0, 14_000.0, 0.0]]);
    // The first is older than the drill.
    game.hits = vec![(0.0, 45.0), (13.0, 30.0)];
    game.npcs[0].locks_s = 0.0;
    let (out, shots) = drill(&mut game, json!({"max_shots": 20}), RunOptions::default()).await;
    let err = format!("{:#}", out.unwrap_err());
    assert!(err.contains("hull damage increased from 45.0 to 75.0"), "{err}");
    assert_eq!(shots.len(), 2, "{err}");
    assert_eq!(shots[0]["hit"], true, "{shots:?}");
}

#[tokio::test(start_paused = true)]
async fn a_lock_by_a_target_ends_a_drill_only_when_the_mission_says_so() {
    for (break_on_lock, ends) in [(false, false), (true, true)] {
        let mut game = range(&[[0.0, 14_000.0, 0.0]]);
        game.npcs[0].locks_s = 5.0;
        let fields = json!({"max_shots": 3, "break_on_lock": break_on_lock});
        let (out, _) = drill(&mut game, fields, RunOptions::default()).await;
        assert_eq!(out.is_err(), ends, "{out:?}");
    }
    let mut game = range(&[[0.0, 14_000.0, 0.0], [0.0, 20_000.0, 0.0]]);
    (game.npcs[1].kind, game.npcs[1].locks_s) = ("Heavy Watcher", 5.0);
    let (out, _) = drill(&mut game, json!({"max_shots": 3}), RunOptions::default()).await;
    assert!(format!("{:#}", out.unwrap_err()).contains("Heavy Watcher"), "locked by another ship");
}

#[tokio::test(start_paused = true)]
async fn a_drill_does_not_shoot_past_a_player() {
    for (place, shoots) in [
        ([300.0, 9_000.0, 0.0], false),
        ([0.0, 30_000.0, 400.0], false),
        ([9_000.0, 9_000.0, 0.0], true),
        ([0.0, -9_000.0, 0.0], true),
    ] {
        let mut game = range(&[[0.0, 14_000.0, 0.0]]);
        game.players = vec![("Bystander", add(SHIP, place), [0.0; 3])];
        let limits = SafetyLimits { parked_ok: true, parked_ok_limit: Some(12), ..SafetyLimits::default() };
        let options = RunOptions { limits, ..RunOptions::default() };
        let (out, _) = drill(&mut game, json!({"max_shots": 1}), options).await;
        assert_eq!(out.is_ok(), shoots, "{place:?}: {out:?}");
        if !shoots {
            let err = format!("{:#}", out.unwrap_err());
            assert!(err.contains("player ship is near the line of fire"), "{err}");
        }
    }
}

/// Puts the player `who` at `place` as seen from the ship, flying with `velocity`. Mate is a member of the ship's
/// tribe. Returns limits under which the drill goes on with a stranger in view.
fn among(game: &mut LeapGame, who: &'static str, place: Vec3, velocity: Vec3) -> RunOptions {
    game.players = vec![(who, add(SHIP, place), velocity)];
    game.tribe = Some(vec!["Mate"]);
    let limits = SafetyLimits { parked_ok: true, parked_ok_limit: Some(12), ..SafetyLimits::default() };
    RunOptions { limits, ..RunOptions::default() }
}

/// A drill that holds its fire for a friend, which it would do without end while the friend stayed in its line.
async fn held<T>(drill: impl Future<Output = T>) -> T {
    tokio::time::timeout(Duration::from_secs(600), drill).await.expect("the drill went on for 10 minutes")
}

/// How near the player `who` came to the line of any slug, at the time it was fired.
fn nearest_to_shots(game: &LeapGame, who: &str) -> f64 {
    let (_, start, velocity) = game.players.iter().find(|(name, ..)| *name == who).unwrap();
    let shots = game.gun.as_ref().unwrap().shots.iter();
    let off = shots.map(|(at_s, aim, from)| {
        let there = add(*start, scale(*velocity, *at_s));
        let along_m = dot(sub(there, *from), *aim).clamp(0.0, SLUG_REACH_M);
        norm(sub(there, add(*from, scale(*aim, along_m))))
    });
    off.fold(f64::INFINITY, f64::min)
}

#[tokio::test(start_paused = true)]
async fn only_a_friend_may_stand_within_abort_other_m_of_a_drill() {
    let locks: Change = |game| game.attackers = vec!["Mate"];
    for (who, then, ends) in [
        ("Mate", None, None),
        ("Pal", None, Some("Assembly within 60 km")),
        // One who locks the ship is no friend, and the ship gets away from them.
        ("Mate", Some(locks), Some("aborted during kite_drill: Mate (20.0 km) is attacking your ship")),
    ] {
        let mut game = range(&[[0.0, 14_000.0, 0.0]]);
        let options = among(&mut game, who, [20_000.0, 0.0, 0.0], [0.0; 3]);
        game.later = then.into_iter().map(|then| (0.0, then)).collect();
        let fields = json!({"max_shots": 2, "abort_other_m": 60_000.0});
        let (out, shots) = drill(&mut game, fields, options).await;
        assert_eq!(shots.len(), if ends.is_some() { 0 } else { 2 }, "{who}: {out:?}");
        if let Some(why) = ends {
            let err = format!("{:#}", out.unwrap_err());
            assert!(err.contains(why), "{who}: {err}");
        }
    }

    // An unpiloted Assembly Wreck (pilot_id: null, npc: false) within abort_other_m must NOT
    // end the drill, while an untyped ship (cannot be told apart from a manned ship) still must.
    let mut wreck_game = range(&[[0.0, 14_000.0, 0.0]]);
    let wreck_opts = among(&mut wreck_game, "Assembly Wreck #TEST", [20_000.0, 0.0, 0.0], [0.0; 3]);
    wreck_game.adrift = vec!["Assembly Wreck #TEST"];
    wreck_game.owned = vec![("Assembly Wreck #TEST", "Keeper")];
    let (wreck_out, wreck_shots) = drill(
        &mut wreck_game,
        json!({"max_shots": 2, "abort_other_m": 60_000.0}),
        wreck_opts,
    )
    .await;
    assert_eq!(wreck_shots.len(), 2, "unpiloted wreck must not abort drill: {wreck_out:?}");

    let mut untyped_game = range(&[[0.0, 14_000.0, 0.0]]);
    let untyped_opts = among(&mut untyped_game, "Unknown", [20_000.0, 0.0, 0.0], [0.0; 3]);
    untyped_game.untold = Some("Unknown");
    let (untyped_out, untyped_shots) = drill(
        &mut untyped_game,
        json!({"max_shots": 2, "abort_other_m": 60_000.0}),
        untyped_opts,
    )
    .await;
    assert_eq!(untyped_shots.len(), 0, "untyped ship must still abort drill: {untyped_out:?}");
}

#[tokio::test(start_paused = true)]
async fn a_friend_does_not_hold_up_a_drill_that_moves_up() {
    // The target is out of reach, and the other ship 6 km from where the drill would shoot from.
    for (who, moves) in [("Mate", true), ("Pal", false)] {
        let mut game = range(&[[49_000.0, 0.0, 0.0]]);
        game.npcs[0].seen_s = Some(-10.0);
        let options = among(&mut game, who, [30_000.0, 5_000.0, 0.0], [0.0; 3]);
        let fields = json!({"max_shots": 1, "max_range_m": 35_000.0, "hop_trigger_m": 9_000.0});
        let (out, shots) = drill(&mut game, fields, options).await;
        assert_eq!(shots.len(), usize::from(moves), "{who}: {out:?}");
        assert_eq!(norm(sub(game.position, SHIP)) > 10_000.0, moves, "{who}: {out:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_drill_shoots_past_no_friend_and_turns_to_a_target_clear_of_them() {
    // A member of the tribe stands in the line of fire to the nearest target.
    let mut game = range(&[[0.0, 14_000.0, 0.0], [0.0, -16_000.0, 0.0]]);
    let options = among(&mut game, "Mate", [300.0, 9_000.0, 0.0], [0.0; 3]);
    let (out, shots) = held(drill(&mut game, json!({"max_shots": 3}), options)).await;
    let out = out.unwrap();
    assert!(shots.len() == 3 && shots.iter().all(|shot| shot["target_ball_id"] == "npc-2"), "{shots:?}");
    assert!(out["held_for_friends"].as_u64() >= Some(1), "{out}");
    let off_m = nearest_to_shots(&game, "Mate");
    assert!(off_m > 8_000.0, "a slug passed {off_m:.0} m from the friend");
}

#[tokio::test(start_paused = true)]
async fn a_drill_fires_no_slug_where_a_friend_that_circles_across_its_line_of_fire_will_be_as_the_slug_passes() {
    // A friend circles 1.5 km round a point 5 km out on the line to the target at 2 km/s, across the line twice in
    // each 4.7 s, and flies 0.9 to 1.6 km while a slug gets to it, from each twelfth of its circle in turn.
    for twelfth in 0..12 {
        let (sin, cos) = (f64::from(twelfth) * std::f64::consts::PI / 6.0).sin_cos();
        let mut game = range(&[[0.0, 14_000.0, 0.0]]);
        let options = among(&mut game, "Mate", [0.0; 3], [0.0; 3]);
        // Orders reach the ship within 5 ms, so that a slug leaves some 0.08 s after its order, as in the game.
        (game.players, game.order_s) = (Vec::new(), 0.005);
        let mut mate = Npc::new("mate-1", "Assembly", add(SHIP, [1_500.0 * cos, 5_000.0 + 1_500.0 * sin, 0.0]));
        (mate.velocity, mate.turns) = ([-2_000.0 * sin, 2_000.0 * cos, 0.0], [0.0, 0.0, 2.0 / 1.5]);
        (mate.pilot, mate.hull) = (Some("Mate"), 1e9);
        game.npcs.push(mate);
        let (out, shots, _) = held(drill_and_log(&mut game, json!({"max_shots": 6}), options)).await;
        assert_eq!((out.unwrap()["ended"].clone(), shots.len()), (json!("all shots fired"), 6), "twelfth {twelfth}");
        let mate = game.npcs.iter().find(|npc| npc.id == "mate-1").unwrap();
        let passed_m = nearest_pass(&game, "mate-1");
        assert!(mate.hull == 1e9 && passed_m > 200.0, "twelfth {twelfth}: a slug passed {passed_m:.0} m from the friend");
    }
}

/// How near any slug came to the ship `id` of the game while it flew, as far as it reaches.
fn nearest_pass(game: &LeapGame, id: &str) -> f64 {
    let flights = &game.gun.as_ref().unwrap().flights;
    let passes = flights.iter().flat_map(|&(left_s, from, velocity)| {
        (0..=5_625).map(move |ms| {
            let flown_s = f64::from(ms) / 1_000.0;
            norm(sub(add(from, scale(velocity, flown_s)), game.ship_at(id, left_s + flown_s).unwrap()))
        })
    });
    passes.fold(f64::INFINITY, f64::min)
}

#[tokio::test(start_paused = true)]
async fn a_drill_aims_each_slug_by_a_look_taken_right_before_its_order_also_beside_friends() {
    // Four friends stand within the slugs' reach, far from the line, and each check of the line asks where they are.
    let mut game = range(&[[0.0, 14_000.0, 0.0]]);
    let options = among(&mut game, "Mate", [20_000.0, 0.0, 0.0], [0.0; 3]);
    let friends = ["Mate", "Mate 2", "Mate 3", "Mate 4"];
    let place = |n: f64| add(SHIP, [20_000.0, 0.0, 5_000.0 * n]);
    game.players = friends.iter().zip(1..).map(|(who, n)| (*who, place(f64::from(n)), [0.0; 3])).collect();
    game.tribe = Some(friends.to_vec());
    let (out, shots, _) = drill_and_log(&mut game, json!({"max_shots": 3}), options).await;
    out.unwrap();
    let ages: Vec<f64> = shots.iter().map(|shot| shot["look_age_s"].as_f64().unwrap()).collect();
    assert!(ages.len() == 3 && ages.iter().all(|age_s| *age_s < 0.04), "{ages:?}");
}

#[tokio::test(start_paused = true)]
async fn a_drill_fires_at_no_target_behind_a_rock_and_turns_to_one_with_a_clear_line() {
    let mut game = weak(range(&[[0.0, 14_000.0, 0.0], [0.0, 0.0, 16_000.0]]));
    game.others = vec![("rock-2", add(SHIP, [0.0, 7_000.0, 0.0]), 1_000.0)];
    let (out, shots, log) = drill_and_log(&mut game, json!({"max_kills": 1}), RunOptions::default()).await;
    assert_eq!(out.unwrap()["ended"], "enough targets destroyed");
    assert!(!shots.is_empty() && shots.iter().all(|shot| shot["target_ball_id"] == "npc-2"), "{shots:?}");
    let blocked = decisions(&log, "drill_line_blocked");
    assert_eq!((&blocked[0]["target_ball_id"], &blocked[0]["by"]), (&json!("npc-1"), &json!("Rock 6.0 km away")));
    assert!(decisions(&log, "drill_goes_round").is_empty());
}

/// The game with targets that two hits destroy.
fn weak(mut game: LeapGame) -> LeapGame {
    for npc in &mut game.npcs {
        npc.hull = 250.0;
    }
    game
}

/// How close to the centre of the rock `rock` the way of each slug of the game's gun at `target` passes.
fn shots_past(game: &LeapGame, rock: (Vec3, f64), target: Vec3) -> Vec<f64> {
    let shots = &game.gun.as_ref().unwrap().shots;
    let past = |from: Vec3| {
        let line = normalize(sub(target, from)).unwrap();
        let to = sub(rock.0, from);
        norm(sub(to, scale(line, dot(to, line))))
    };
    shots.iter().map(|shot| past(shot.2)).collect()
}

#[tokio::test(start_paused = true)]
async fn a_drill_leaps_round_its_target_at_the_same_distance_until_a_rock_no_longer_blocks_the_line() {
    // The rock is as wide as the ship stands from it, and the first place round it clears the line.
    let (target, rock) = (add(SHIP, [0.0, 14_000.0, 0.0]), (add(SHIP, [0.0, 7_000.0, 0.0]), 1_000.0));
    let mut game = weak(range(&[[0.0, 14_000.0, 0.0]]));
    game.others = vec![("rock-2", rock.0, rock.1)];
    let (out, shots, log) = drill_and_log(&mut game, json!({"max_kills": 1}), RunOptions::default()).await;
    assert_eq!(out.unwrap()["ended"], "enough targets destroyed");
    let round = decisions(&log, "drill_goes_round");
    assert_eq!(round.len(), 1, "{round:?}");
    let point = parse_vec3(&round[0]["point"]).unwrap();
    assert!((norm(sub(point, target)) - 14_000.0).abs() < 1.0, "{point:?}");
    assert!(!shots.is_empty());
    assert!(shots_past(&game, rock, target).iter().all(|past_m| *past_m > 1_800.0), "{:?}", shots_past(&game, rock, target));
}

#[tokio::test(start_paused = true)]
async fn a_drill_ends_once_the_line_to_its_target_stays_blocked_after_going_round_three_times() {
    // The target stands inside a rock, which is in the line from every place round it.
    let mut game = range(&[[0.0, 14_000.0, 0.0]]);
    let (rock, rock_m) = (add(SHIP, [0.0, 10_000.0, 0.0]), 5_000.0);
    game.others = vec![("rock-2", rock, rock_m)];
    let (out, shots, log) = drill_and_log(&mut game, json!({"max_kills": 1}), RunOptions::default()).await;
    let ended = format!("{:#}", out.unwrap_err());
    // How far the rock is along the line to the target from where the ship has come to after going round.
    let way = normalize(sub(add(SHIP, [0.0, 14_000.0, 0.0]), game.position)).unwrap();
    let (level, off) = (dot(sub(rock, game.position), way), norm(sub(rock, game.position)));
    let rock_km = (level - (rock_m * rock_m - off * off + level * level).sqrt()) / 1000.0;
    let km = ended.strip_prefix("kite_drill fired 0 shots: line blocked by Rock ").and_then(|rest| rest.strip_suffix(" km away"));
    assert!(km.and_then(|km| km.parse::<f64>().ok()).is_some_and(|km| (km - rock_km).abs() < 0.2), "{ended}, {rock_km:.1} km");
    // Each Leap round stops a little short, and the next goes on from there.
    let target = add(SHIP, [0.0, 14_000.0, 0.0]);
    let round_deg = dot(normalize(sub(SHIP, target)).unwrap(), normalize(sub(game.position, target)).unwrap()).acos().to_degrees();
    assert!(round_deg > 45.0, "{round_deg:.0} degrees round");
    assert!(shots.is_empty(), "{shots:?}");
    assert_eq!(decisions(&log, "drill_goes_round").len(), 3);
    let refused = decisions(&log, "drill_cannot_go_round");
    assert_eq!(refused[0]["why"], "it went round 3 times since a slug last hit");
}

#[tokio::test(start_paused = true)]
async fn a_drill_takes_two_slugs_that_should_have_met_the_target_and_hit_nothing_for_a_blocked_line() {
    // A wall that no look shows stands in the line to the nearer target.
    let mut game = weak(range(&[[0.0, 14_000.0, 0.0], [0.0, 0.0, 16_000.0]]));
    game.gun.as_mut().unwrap().walls = vec![(add(SHIP, [0.0, 7_000.0, 0.0]), 1_000.0)];
    let (out, shots, log) = drill_and_log(&mut game, json!({"max_kills": 1}), RunOptions::default()).await;
    assert_eq!(out.unwrap()["ended"], "enough targets destroyed");
    let to: Vec<_> = shots.iter().map(|shot| shot["target_ball_id"].as_str().unwrap()).collect();
    assert!(to.len() > 2 && to[..2] == ["npc-1", "npc-1"] && to[2..].iter().all(|id| *id == "npc-2"), "{to:?}");
    assert!(shots[..2].iter().all(|shot| shot["hit"] == false && shot["miss_m"].as_f64() < Some(MET_M)), "{shots:?}");
    let blocked = decisions(&log, "drill_line_blocked");
    assert_eq!((blocked.len(), &blocked[0]["target_ball_id"]), (1, &json!("npc-1")), "{blocked:?}");
    // The cast quote along the line saw nothing in the way either.
    let quoted = decisions(&log, "drill_line_quoted");
    assert_eq!((&quoted[0]["target_ball_id"], &quoted[0]["arrival"], &quoted[0]["in_doubt"]), (&json!("npc-1"), &json!(1.0), &json!(false)));
}

/// A game whose ship flies by the rules of flight that the helm of a drill that moves flies by, in manual flight.
fn by_rules(mut game: LeapGame) -> LeapGame {
    let stats = json!({"sections": [{"stats": [{"label": "Mass", "value": game.mass_kg}, {"label": "Inertia Modifier", "value": 2.1}]}]});
    game.flyer = helm::flyer(&stats, game.leap_mps);
    game
}

#[tokio::test(start_paused = true)]
async fn both_guns_hit_a_ship_that_crosses_close_by_while_the_drill_closes_in_on_it() {
    // Both Railguns, while the ship closes in from 20 km to 15 km by its moves, at a ship that crosses at 40 m/s, as a
    // Frail Mycena flies, or at 150 m/s.
    for crossing_mps in [40.0, 150.0] {
        let mut game = by_rules(two_guns(&[[0.0, 0.0, 20_000.0]]));
        let target = &mut game.npcs[0];
        (target.velocity, target.hull, target.seen_s) = ([crossing_mps, 0.0, 0.0], 100_000.0, Some(-10.0));
        game.order_s = 0.005;
        for gun in [&mut game.gun, &mut game.second_gun] {
            gun.as_mut().unwrap().loaded = 20;
        }
        let moves = json!(["when distance > 16 km: close to 15 km", "otherwise: hold"]);
        let fields = json!({"max_shots": 8, "max_range_m": 42_000.0, "moves": moves});
        let (out, shots, _) = drill_and_log(&mut game, fields, RunOptions::default()).await;
        assert_eq!(out.unwrap()["ended"], "all shots fired", "{crossing_mps} m/s");
        let mut guns: Vec<String> = shots.iter().map(|shot| shot["module_id"].to_string()).collect();
        guns.sort();
        guns.dedup();
        let how = |key: &str| shots.iter().map(|shot| shot[key].as_f64().unwrap_or(f64::NAN).round()).collect::<Vec<_>>();
        let (ranges, speeds, misses) = (how("range_m"), how("ship_mps"), how("miss_m"));
        assert_eq!(guns.len(), 2, "{crossing_mps} m/s: {guns:?}");
        assert!(shots.iter().all(|shot| shot["hit"] == true), "{crossing_mps} m/s: {ranges:?} {speeds:?} {misses:?}");
        // Some of them while the ship moves fast after a Leap.
        assert!(speeds.iter().any(|mps| *mps > 100.0), "{crossing_mps} m/s: {speeds:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_drill_moves_round_one_feral_and_hits_it_while_no_leap_is_on() {
    // The game panics at a slug fired during a Leap. The last is the rule that the simulator found best for a new ship.
    let circle = json!(["otherwise: keep 2 km, circle"]);
    let side = json!(["otherwise: keep 10 km, jump 0.25 s every 1 s"]);
    let closes = json!(["when distance > 4.5 km: close to 3 km, weave 20 degrees every 3 s", "otherwise: hold, jump 0.25 s every 1 s"]);
    for (moves, distances_m) in [(circle, 2_500.0..7_500.0), (side, 9_000.0..14_000.0), (closes, 4_000.0..8_000.0)] {
        // A slug leaves 0.035 s after the order is sent, as in the game, where the test game answers the order first.
        let mut game = by_rules(range(&[[0.0, 0.0, 10_000.0]]));
        game.order_s = 0.005;
        let (out, shots, log) = drill_and_log(&mut game, json!({"max_shots": 4, "moves": moves}), RunOptions::default()).await;
        let out = out.unwrap();
        assert_eq!(out["ended"], "all shots fired", "{moves}: {out}");
        let speeds: Vec<f64> = shots.iter().map(|shot| shot["ship_mps"].as_f64().unwrap()).collect();
        let misses: Vec<f64> = shots.iter().map(|shot| shot["miss_m"].as_f64().unwrap_or(-1.0)).collect();
        assert!(shots.len() == 4 && shots.iter().all(|shot| shot["hit"] == true), "{moves}: {speeds:.0?} {misses:.0?}");
        assert!(speeds.iter().any(|mps| *mps > 300.0), "{moves}: {speeds:.0?}");
        let moved = decisions(&log, "drill_moved");
        assert_eq!(moved.len(), 1, "{moves}");
        let median_m = moved[0]["distance_m"]["median"].as_f64().unwrap();
        assert!(distances_m.contains(&median_m) && moved[0]["leaps"].as_u64() > Some(2), "{moves}: {}", moved[0]);
        assert!(moved[0]["leap_share"].as_f64().is_some_and(|share| share > 0.05), "{moves}: {}", moved[0]);
        // Each line gave the order for a while, and the drill ends where the second holds.
        let lines = moves.as_array().unwrap().len();
        let rule_looks: Vec<u64> = moved[0]["rule_looks"].as_array().unwrap().iter().filter_map(Value::as_u64).collect();
        assert!(rule_looks.len() == lines + 1 && rule_looks[..lines].iter().all(|looks| *looks > 4), "{moves}: {rule_looks:?}");
        assert!(lines == 1 || moved[0]["distance_m"]["last"].as_f64() < Some(4_500.0), "{moves}: {}", moved[0]);
        // It has let go of the ship.
        assert!(game.assisted && (game.pitch, game.yaw) == (0.0, 0.0) && !game.leaping(), "{moves}");
        // Each look at the target is logged, four a second, with where the target and the ship were and how they moved.
        let looks = decisions(&log, "drill_look");
        let at_s = |look: &Value| look["at_ms"].as_f64().unwrap() / 1e3;
        let (first, last) = (looks[0], looks[looks.len() - 1]);
        let span_s = at_s(last) - at_s(first);
        assert!(span_s > 5.0 && looks.len() as f64 >= 3.0 * span_s, "{moves}: {} looks in {span_s:.1} s", looks.len());
        assert!(looks.windows(2).all(|pair| at_s(pair[0]) <= at_s(pair[1])), "{moves}");
        assert_eq!(first["distance_m"], 10_000.0, "{first}");
        let place = |look: &Value, key: &str| parse_vec3(&look[key]).unwrap();
        for look in &looks {
            assert_eq!((&look["target_ball_id"], &look["target"]), (&json!("npc-1"), &first["target"]), "{look}");
            let apart_m = norm(sub(place(look, "target"), place(look, "ship")));
            assert!((apart_m - look["distance_m"].as_f64().unwrap()).abs() <= 1.0, "{look}");
            // The feral stands still.
            assert!(look["target_mps"].as_f64().is_none_or(|mps| mps < 1.0), "{look}");
        }
        assert!(looks.iter().any(|look| look["target_mps"].is_f64()), "{moves}");
        assert!(looks.iter().any(|look| norm(place(look, "ship_velocity")) > 300.0), "{moves}");
        // And when the first slug went, and the first that hit.
        let summary = &decisions(&log, "drill_summary")[0];
        let fired = |hit: bool| shots.iter().filter(|shot| !hit || shot["hit"] == true).filter_map(|shot| shot["fired_ms"].as_u64()).min();
        assert_eq!((summary["first_shot_ms"].as_u64(), summary["first_hit_ms"].as_u64()), (fired(false), fired(true)), "{summary}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_drill_that_circles_keeps_more_than_1_km_from_a_friend_without_extra_list_ships_calls() {
    // Three live cases: a friend 200 m away sideways after arrival (opens first, then stays > 1 km apart), a friend
    // standing on the closing line to the target, and a friend flying through our start position at 2 km/s.
    let moves = json!(["otherwise: keep 2 km, circle"]);
    for (case, offset, vel) in [
        ("200 m apart at start", [0.0, 200.0, 0.0], [0.0; 3]),
        ("on closing line", [0.0, 0.0, 4_000.0], [0.0; 3]),
        ("crossing at 2 km/s", [0.0, 12_000.0, 0.0], [0.0, -2_000.0, 0.0]),
    ] {
        let mut game = by_rules(range(&[[0.0, 0.0, 10_000.0]]));
        game.npcs[0].seen_s = Some(-10.0);
        game.order_s = 0.005;
        let options = among(&mut game, "Mate", offset, vel);
        let sample: Change = |game| {
            let mate = game.players[0];
            let at = add(mate.1, scale(mate.2, game.time_s));
            game.beside_m.push(norm(sub(at, game.position)));
        };
        game.later = (1..=600).map(|n| (f64::from(n) * 0.1, sample)).collect();
        let (out, shots, _) = drill_and_log(&mut game, json!({"max_shots": 4, "moves": moves}), options).await;
        let out = out.unwrap();
        assert_eq!(out["ended"], "all shots fired", "{case}: {out}");
        assert_eq!(shots.len(), 4, "{case}: {shots:?}");
        // Once apart by > 1 km, it never comes back within 1 km of Mate.
        let opened = game.beside_m.iter().position(|d| *d > 1_000.0).expect("must open beyond 1 km");
        let after_open = &game.beside_m[opened..];
        let min_m = after_open.iter().copied().fold(f64::INFINITY, f64::min);
        assert!(min_m > 1_000.0, "{case}: came {min_m:.0} m from friend after opening (samples: {})", after_open.len());
        // list_ships is called only at the 1 Hz drill looks and shot judgements, not at 4 Hz by the eyes.
        let list_calls = game.calls.get("list_ships").copied().unwrap_or(0);
        let max_expected = (game.time_s.ceil() as usize) * 2 + 12;
        assert!(list_calls <= max_expected, "{case}: {list_calls} list_ships calls in {:.1} s", game.time_s);
    }
}

#[tokio::test(start_paused = true)]
async fn a_drill_whose_moves_say_to_leave_ends_at_the_first_look_at_which_that_holds_and_names_its_target() {
    // A feral 34 km away, within the 35 km in which this game shows NPCs, which the drill closes in on while it fires,
    // and which it leaves by distance or by time.
    let by_distance = json!(["when distance < 25 km: leave", "otherwise: close to 16 km"]);
    let by_time = json!(["when time > 6 s: leave", "when distance > 16 km: close to 16 km", "otherwise: hold"]);
    for (moves, distances_m) in [(by_distance, 23_000.0..25_000.0), (by_time, 15_000.0..34_000.0)] {
        let mut game = by_rules(range(&[[0.0, 0.0, 34_000.0]]));
        game.order_s = 0.005;
        let options = RunOptions::default();
        let progress = Arc::clone(&options.progress);
        let fields = json!({"max_shots": 20, "max_range_m": 42_000.0, "moves": moves});
        let (out, shots, log) = drill_and_log(&mut game, fields, options).await;
        let line = moves[0].as_str().unwrap();
        // Done, so that the daemon does not fly it again after the escape.
        let ended = out.unwrap()["ended"].as_str().unwrap().to_owned();
        assert_eq!(ended, format!("{BROKE_OFF} from npc-1 by its moves: {line}"));
        let broke = decisions(&log, "drill_break_off");
        assert_eq!(broke.len(), 1, "{moves}");
        assert_eq!((&broke[0]["line"], &broke[0]["target_ball_id"]), (&json!(line), &json!("npc-1")), "{}", broke[0]);
        let distance_m = broke[0]["distance_m"].as_f64().unwrap();
        assert!(distances_m.contains(&distance_m) && !shots.is_empty(), "{moves}: {}", broke[0]);
        // The daemon gets the ship away from the target that the progress names.
        assert_eq!(progress.value()["breaks_off_from"], "npc-1", "{moves}");
        assert!(game.assisted && (game.pitch, game.yaw) == (0.0, 0.0) && !game.leaping(), "{moves}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_drill_breaks_off_on_target_speed_or_consecutive_misses_in_moves() {
    // 1. Target speed > 500 m/s: a sitting target stays and gets shot; a fast or fast-weaving target breaks off immediately.
    let speed_moves = json!(["when target speed > 500 m/s: leave", "otherwise: hold"]);
    {
        let mut sitting = by_rules(range(&[[0.0, 0.0, 20_000.0]]));
        sitting.order_s = 0.005;
        let (out, shots, log) =
            drill_and_log(&mut sitting, json!({"max_shots": 2, "max_range_m": 42_000.0, "moves": &speed_moves}), RunOptions::default())
                .await;
        let out = out.unwrap();
        assert_eq!(out["shots_fired"], 2, "sitting target must be shot: {out}");
        assert!(decisions(&log, "drill_break_off").is_empty(), "sitting target must not break off: {log:?}");
        assert_eq!(shots.len(), 2);
    }
    for (case, velocity, swing) in [
        ("leaping", [900.0, 0.0, 0.0], [0.0; 3]),
        ("fast_weave", [0.0; 3], [1_200.0, 0.0, 0.0]),
    ] {
        let mut game = by_rules(range(&[[0.0, 0.0, 20_000.0]]));
        game.order_s = 0.005;
        game.npcs[0].velocity = velocity;
        game.npcs[0].swing = swing;
        let options = RunOptions::default();
        let progress = Arc::clone(&options.progress);
        let (out, _, log) =
            drill_and_log(&mut game, json!({"max_shots": 10, "max_range_m": 42_000.0, "moves": &speed_moves}), options).await;
        let out = out.unwrap();
        let ended = out["ended"].as_str().unwrap_or("");
        assert_eq!(
            ended,
            format!("{BROKE_OFF} from npc-1 by its moves: when target speed > 500 m/s: leave"),
            "{case}: {out}"
        );
        let broke = decisions(&log, "drill_break_off");
        assert_eq!(broke.len(), 1, "{case}: {broke:?}");
        assert_eq!(progress.value()["breaks_off_from"], "npc-1", "{case}");
    }

    // 2. Consecutive misses >= 2: at 14 km (flight + miss-grace < 4 s reload), a target whose weave makes slugs miss
    // breaks off right after the 2nd resolved miss without firing a 3rd slug, and logs drill_break_off with breaks_off_from set.
    let miss_moves = json!(["when misses >= 2: leave", "otherwise: hold"]);
    {
        let mut game = by_rules(range(&[[0.0, 0.0, 14_000.0]]));
        game.order_s = 0.005;
        game.npcs[0].hull = 5_000.0;
        game.npcs[0].swing = [300.0, 0.0, 0.0];
        let options = RunOptions::default();
        let progress = Arc::clone(&options.progress);
        let (out, _, log) =
            drill_and_log(&mut game, json!({"max_shots": 10, "max_range_m": 42_000.0, "moves": &miss_moves}), options).await;
        let out = out.unwrap();
        let ended = out["ended"].as_str().unwrap_or("");
        assert_eq!(
            ended,
            format!("{BROKE_OFF} from npc-1 by its moves: when misses >= 2: leave"),
            "expected break-off after 2 consecutive misses: {out}"
        );
        assert_eq!(out["misses"], 2, "must break off right after 2nd miss: {out}");
        assert_eq!(out["shots_fired"], 2, "must not fire a 3rd slug after 2nd miss resolves: {out}");
        assert_eq!(progress.value()["breaks_off_from"], "npc-1");
        assert_eq!(decisions(&log, "drill_break_off").len(), 1);
    }

    // 3. A hit resets the consecutive-miss streak in Helm/Eyes (1 miss -> hit -> 1 miss does not trigger >= 2).
    {
        let strat = helm::drill_strategy(&["when misses >= 2: leave".to_owned(), "otherwise: hold".to_owned()]).unwrap();
        let flyer = ghost_world::flight::Flyer {
            leap_mps: 7_000.0,
            engine_mps: 78.0,
            tau_s: 4.6,
            drag_aside: 1.5,
            turns_rad_s: 1.6,
            turn_lag_s: 2.3,
        };
        let mut h = helm::Helm::new(strat, 45_000.0, json!(99), flyer);
        let look = helm::Look {
            asked: Instant::now(),
            ship_ball_id: Some("self-1".to_owned()),
            ship: [0.0; 3],
            velocity: [0.0; 3],
            nose: [1.0, 0.0, 0.0],
            up: ghost_world::flight::UP,
            to_target: [20_000.0, 0.0, 0.0],
            friends: Vec::new(),
            shows_leap: false,
            assisted: false,
        };
        h.steer(&json!("npc-1"), &look, 5.0, None);
        assert!(h.check_leave_now(&json!("npc-1"), Some(0.0), 1).is_none());
        assert!(h.check_leave_now(&json!("npc-1"), Some(0.0), 0).is_none());
        assert!(h.check_leave_now(&json!("npc-1"), Some(0.0), 1).is_none());
        let left = h.check_leave_now(&json!("npc-1"), Some(0.0), 2).expect("2 consecutive misses must leave");
        assert_eq!(left.0, "when misses >= 2: leave");
    }
}

#[tokio::test(start_paused = true)]
async fn a_drill_that_has_just_fired_and_holds_45_mj_keeps_its_leap_on() {
    // After one 30 MJ slug from 75 MJ the ship holds ~45 MJ: below SHOT_MIN_CAP_MJ (70 MJ), where the next slug
    // must wait, but above ESCAPE_LEAP_MIN_CAP_MJ (40 MJ), where the helm keeps circling by Leap.
    let moves = json!(["when time > 6 s: leave", "otherwise: keep 2 km, circle"]);
    let mut game = by_rules(range(&[[0.0, 0.0, 10_000.0]]));
    (game.order_s, game.capacitor_mj) = (0.005, SHOT_MIN_CAP_MJ + 5.0);
    let (out, shots, log) = drill_and_log(&mut game, json!({"max_shots": 5, "moves": moves}), RunOptions::default()).await;
    assert!(out.is_ok() && !shots.is_empty(), "{out:?}: {shots:?}");
    let fired = &game.gun.as_ref().unwrap().shots;
    let (first_s, second_s) = (fired[0].0, fired.get(1).map_or(f64::INFINITY, |shot| shot.0));
    // After the first shot the capacitor stays below SHOT_MIN_CAP_MJ (70 MJ) until any second shot; after the
    // helm's 1 s vitals poll has seen the ~45 MJ left by the shot, it still engages its Leap while circling.
    let between = game.engaged.iter().filter(|(at_s, _)| *at_s > first_s + 1.5 && *at_s < second_s).count();
    assert!(
        between > 0,
        "expected Leaps while below {SHOT_MIN_CAP_MJ} MJ after {first_s:.2} s (before {second_s:.2} s); engaged: {:?}, moved: {:?}",
        game.engaged,
        decisions(&log, "drill_moved"),
    );
}

#[tokio::test(start_paused = true)]
async fn a_drill_breaks_off_while_settling_and_fires_and_loots_nothing_more() {
    // 1. Leave holds while waiting on weapon cooldown after the first slug: ends right at that look with no second slug.
    let moves = json!(["when time > 2.5 s: leave", "otherwise: hold"]);
    let mut game = by_rules(range(&[[0.0, 0.0, 15_000.0]]));
    game.npcs[0].seen_s = Some(-10.0);
    game.order_s = 0.005;
    let options = RunOptions::default();
    let progress = Arc::clone(&options.progress);
    let (out, shots, log) = drill_and_log(&mut game, json!({"max_shots": 6, "moves": moves}), options).await;
    let ended = out.unwrap()["ended"].as_str().unwrap().to_owned();
    assert_eq!(ended, format!("{BROKE_OFF} from npc-1 by its moves: when time > 2.5 s: leave"));
    assert_eq!(shots.len(), 1, "fired another slug after leave held: {shots:?}");
    assert!(game.time_s < 4.0, "waited out cooldown before breaking off: {:.2} s", game.time_s);
    assert_eq!(progress.value()["breaks_off_from"], "npc-1");
    assert_eq!(decisions(&log, "drill_break_off").len(), 1);

    // 2. Leave holds while waiting for the last slug on its way, with loot_kills: ends without looting and names the target.
    let mut game = by_rules(range(&[[0.0, 0.0, 15_000.0]]));
    game.npcs[0].seen_s = Some(-10.0);
    game.npcs[0].hull = 100.0;
    game.order_s = 0.005;
    let options = RunOptions::default();
    let progress = Arc::clone(&options.progress);
    let fields = json!({"max_shots": 1, "loot_kills": true, "moves": moves});
    let (out, _, _) = drill_and_log(&mut game, fields, options).await;
    let out = out.unwrap();
    assert_eq!(out["ended"], format!("{BROKE_OFF} from npc-1 by its moves: when time > 2.5 s: leave"));
    assert_eq!(out["looted"], 0, "looted after leave held: {out}");
    assert_eq!(progress.value()["breaks_off_from"], "npc-1");

    // 3. Leave holds while short of capacitor with 0 shots fired: ends cleanly at that look and names the target.
    let mut game = by_rules(range(&[[0.0, 0.0, 15_000.0]]));
    game.npcs[0].seen_s = Some(-10.0);
    game.capacitor_mj = 10.0;
    game.order_s = 0.005;
    let options = RunOptions::default();
    let progress = Arc::clone(&options.progress);
    let fast = json!(["when time > 0.5 s: leave", "otherwise: hold"]);
    let (out, shots, _) = drill_and_log(&mut game, json!({"max_shots": 6, "moves": fast}), options).await;
    let ended = out.unwrap()["ended"].as_str().unwrap().to_owned();
    assert_eq!(ended, format!("{BROKE_OFF} from npc-1 by its moves: when time > 0.5 s: leave"));
    assert!(shots.is_empty(), "{shots:?}");
    assert!(game.time_s < 2.0, "waited out short-of-capacitor settle: {:.2} s", game.time_s);
    assert_eq!(progress.value()["breaks_off_from"], "npc-1");

    // 4. Leave holds while without an aim (ship moving faster than max_ship_mps): ends cleanly at that look.
    let mut game = by_rules(range(&[[0.0, 0.0, 15_000.0]]));
    game.npcs[0].seen_s = Some(-10.0);
    game.velocity = [0.0, 200.0, 0.0];
    game.order_s = 0.005;
    let options = RunOptions::default();
    let progress = Arc::clone(&options.progress);
    let fields = json!({"max_shots": 6, "max_ship_mps": 5.0, "moves": fast});
    let (out, shots, _) = drill_and_log(&mut game, fields, options).await;
    let ended = out.unwrap()["ended"].as_str().unwrap().to_owned();
    assert_eq!(ended, format!("{BROKE_OFF} from npc-1 by its moves: when time > 0.5 s: leave"));
    assert!(shots.is_empty(), "{shots:?}");
    assert!(game.time_s < 2.0, "waited out no-aim settle: {:.2} s", game.time_s);
    assert_eq!(progress.value()["breaks_off_from"], "npc-1");
}

#[tokio::test(start_paused = true)]
async fn an_empty_target_ball_id_marks_nothing_on_break_off() {
    let mut game = by_rules(range(&[[0.0, 0.0, 15_000.0]]));
    game.npcs[0].id = "";
    game.order_s = 0.005;
    let options = RunOptions::default();
    let progress = Arc::clone(&options.progress);
    let moves = json!(["when time > 0.5 s: leave", "otherwise: hold"]);
    let (out, _, _) = drill_and_log(&mut game, json!({"max_shots": 6, "moves": moves}), options).await;
    assert!(out.is_ok(), "{out:?}");
    assert!(progress.value()["breaks_off_from"].is_null(), "{}", progress.value());
}

#[tokio::test(start_paused = true)]
async fn a_drill_fires_no_slug_through_a_slug_blocker_of_the_overlay_while_it_holds() {
    // It stands in the line to the nearer target.
    let wall = (add(SHIP, [0.0, 7_000.0, 0.0]), 1_000.0);
    for (until_s, first) in [(None, "npc-2"), (Some(1), "npc-1")] {
        let mut game = weak(range(&[[0.0, 14_000.0, 0.0], [0.0, 0.0, 16_000.0]]));
        let blocker = AvoidZone { name: "Wall".into(), solar_system_id: None, position: wall.0, radius_m: wall.1 };
        let overlay = LocalOverlay { slug_blockers: vec![blocker], slug_blockers_until_s: until_s, ..LocalOverlay::default() };
        let (out, shots, log) = drill_and_log(&mut game, json!({"max_kills": 1}), RunOptions::by(overlay)).await;
        assert_eq!(out.unwrap()["ended"], "enough targets destroyed");
        assert_eq!((&shots[0]["target_ball_id"], &shots[0]["hit"]), (&json!(first), &json!(true)), "{until_s:?}: {shots:?}");
        let blocked = decisions(&log, "drill_line_blocked");
        let by: Vec<_> = blocked.iter().map(|left| (left["target_ball_id"].clone(), left["by"].clone())).collect();
        let wanted = if until_s.is_none() { vec![(json!("npc-1"), json!("\"Wall\", which stops slugs"))] } else { vec![] };
        assert_eq!(by, wanted, "{until_s:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_drill_fires_one_slug_along_a_line_that_a_cast_quote_doubts_and_leaves_the_targets_within_15_km_when_it_hits_nothing() {
    // A wall that no look shows, but a cast quote does, stands in the line to the nearest target. The next stands
    // 5 km from that one with a clear line, and the third 24 km.
    let mut game = weak(range(&[[0.0, 14_000.0, 0.0], [5_000.0, 14_000.0, 0.0], [0.0, 0.0, -20_000.0]]));
    game.gun.as_mut().unwrap().walls = vec![(add(SHIP, [0.0, 7_000.0, 0.0]), 1_000.0)];
    game.quotes_walls = true;
    let (out, shots, log) = drill_and_log(&mut game, json!({"max_kills": 1}), RunOptions::default()).await;
    assert_eq!(out.unwrap()["ended"], "enough targets destroyed");
    let to: Vec<_> = shots.iter().map(|shot| shot["target_ball_id"].as_str().unwrap()).collect();
    assert!(to.len() > 1 && to[0] == "npc-1" && to[1..].iter().all(|id| *id == "npc-3"), "{to:?}");
    assert!(shots[0]["hit"] == false && shots[0]["miss_m"].as_f64() < Some(MET_M), "{shots:?}");
    let quoted = decisions(&log, "drill_line_quoted");
    let doubts: Vec<_> = quoted.iter().map(|quote| (quote["target_ball_id"].clone(), quote["in_doubt"].clone())).collect();
    assert_eq!(doubts, [(json!("npc-1"), json!(true)), (json!("npc-3"), json!(false))], "{quoted:?}");
    let blocked: Vec<_> = decisions(&log, "drill_line_blocked").iter().map(|left| left["by"].clone()).collect();
    let by = ["what no look shows: a slug that should have met the target hit nothing", "what kept a slug from the Frail Mycena 5000 m away"];
    assert_eq!(blocked, by.map(|by| json!(by)));
}

#[tokio::test(start_paused = true)]
async fn a_drill_leaves_the_targets_beside_one_that_its_slugs_could_not_meet_and_goes_round_them_three_times_at_most() {
    // Five targets stand within 1 km of each other inside a wall that no look shows, which no slug gets through from
    // anywhere.
    let mut game = range(&[
        [0.0, 14_000.0, 0.0],
        [300.0, 14_200.0, 0.0],
        [-400.0, 13_800.0, 200.0],
        [200.0, 14_100.0, -500.0],
        [-100.0, 14_300.0, 300.0],
    ]);
    game.gun.as_mut().unwrap().walls = vec![(add(SHIP, [0.0, 14_000.0, 0.0]), 800.0)];
    let (out, _, log) = drill_and_log(&mut game, json!({"max_shots": 40}), RunOptions::default()).await;
    let out = out.unwrap();
    // Two slugs from where the ship stood to confirm the unseen wall, then one probe slug from each of three places
    // round, after which it goes round no more: smooth coasting drag puts even the first post-Leap slug on target
    // within MET_M.
    assert!(
        (5..=6).contains(&out["shots_fired"].as_u64().unwrap_or(0)) && out["hits"] == json!(0),
        "{out}"
    );
    assert_eq!(out["ended"], "line blocked by what no look shows: a slug that should have met the target hit nothing");
    let blocked = decisions(&log, "drill_line_blocked");
    let beside = blocked.iter().filter(|left| left["by"].as_str().unwrap().starts_with("what kept "));
    assert_eq!((blocked.len(), beside.count()), (4 * 5, 4 * 4), "{blocked:?}");
    assert_eq!(decisions(&log, "drill_goes_round").len(), 3);
    let refused = decisions(&log, "drill_cannot_go_round");
    assert_eq!(refused[0]["why"], "it went round 3 times since a slug last hit");
}

#[tokio::test(start_paused = true)]
async fn a_drill_ends_at_its_next_look_once_another_mission_that_needs_the_ship_is_put_on_the_stack() {
    use gmind_mission::mission::declared;
    use gmind_mission::stack::{StackFile, save_stack_file};
    let dir = tempfile::tempdir().unwrap();
    let stack = dir.path().join("stack.toml");
    let missions = [
        ("drill", r#"{"do": "kite_drill"}"#),
        ("print", r#"{"do": "craft", "module": "Emergency Printer", "recipe_id": 68, "runs": 2}"#),
        ("next", r#"{"do": "flight", "to": "point", "point": [20000, 0, 0]}"#),
    ];
    for (id, step) in missions {
        std::fs::write(dir.path().join(format!("{id}.json")), declared(&format!("[{step}]"))).unwrap();
    }
    let entry = |id: &str| StackFileEntry { assignment_id: None, id: id.into(), priority: 1, path: format!("{id}.json"), params: BTreeMap::new() };
    let save = |ids: &[&str]| save_stack_file(&stack, &StackFile { format: 1, missions: ids.iter().map(|id| entry(id)).collect() });
    save(&["drill"]).unwrap();
    let options = RunOptions { stack_file: Some(stack.clone()), active_goal_id: Some("drill".into()), ..RunOptions::default() };
    // A mission that only works the machines comes at 20 s, and one that flies at 40 s.
    let stacks = async {
        tokio::time::sleep(Duration::from_secs(20)).await;
        save(&["drill", "print"]).unwrap();
        tokio::time::sleep(Duration::from_secs(20)).await;
        save(&["drill", "print", "next"]).unwrap();
    };
    let mut game = range(&[[0.0, 14_000.0, 0.0]]);
    let ((out, _), ()) = tokio::join!(drill(&mut game, json!({"max_shots": 40}), options), stacks);
    assert_eq!(out.unwrap()["ended"], "mission \"next\" was put on the stack");
    let fired_s: Vec<f64> = game.gun.unwrap().shots.iter().map(|shot| shot.0).collect();
    assert!(fired_s.iter().any(|at_s| *at_s > 30.0) && fired_s.iter().all(|at_s| *at_s < 41.5), "{fired_s:?}");
}

#[tokio::test(start_paused = true)]
async fn a_rock_behind_the_target_holds_no_slug_of_a_drill() {
    let mut game = weak(range(&[[0.0, 14_000.0, 0.0]]));
    game.others = vec![("rock-2", add(SHIP, [0.0, 20_000.0, 0.0]), 3_000.0)];
    let (out, _, log) = drill_and_log(&mut game, json!({"max_kills": 1}), RunOptions::default()).await;
    assert_eq!(out.unwrap()["ended"], "enough targets destroyed");
    assert!(decisions(&log, "drill_line_blocked").is_empty());
}

#[tokio::test(start_paused = true)]
async fn a_drill_holds_its_fire_while_a_friend_stands_in_the_line_to_its_only_target() {
    // The friend flies out of the line at 10 m/s, and is clear of it by the margin for a ship at cruise speed
    // after some 50 s.
    let mut game = range(&[[0.0, 14_000.0, 0.0]]);
    let options = among(&mut game, "Mate", [0.0, 9_000.0, 0.0], [10.0, 0.0, 0.0]);
    let (out, shots) = held(drill(&mut game, json!({"max_shots": 2}), options)).await;
    let out = out.unwrap();
    let first_s = game.gun.as_ref().unwrap().shots.first().map(|shot| shot.0);
    assert!(shots.len() == 2 && first_s > Some(50.0), "first shot at {first_s:?} s: {out}");
    assert!(out["held_for_friends"].as_u64() > Some(10), "{out}");
    let off_m = nearest_to_shots(&game, "Mate");
    assert!(off_m > 500.0, "a slug passed {off_m:.0} m from the friend");
}

#[tokio::test(start_paused = true)]
async fn a_drill_leaps_away_from_a_target_only_to_keep_the_distance_the_mission_gives() {
    for (fields, leaps) in [
        (json!({"min_range_m": 20_000.0}), true),
        (json!({"min_range_m": 38_500.0, "hop_trigger_m": 20_000.0}), true),
        (json!({"min_range_m": 20_000.0, "leap_backoff": false}), false),
        (json!({"min_range_m": 8_000.0}), false),
    ] {
        let mut game = range(&[[0.0, 14_000.0, 0.0]]);
        let (out, shots) = drill(&mut game, fields.clone(), RunOptions::default()).await;
        let out = out.unwrap();
        assert_eq!((&out["shots_fired"], &out["hits"]), (&json!(5), &json!(5)), "{fields}: {shots:?}");
        assert_eq!((game.engaged.len(), &out["leap_pulses"]), (usize::from(leaps), &json!(usize::from(leaps))));
        let ranges = shots.iter().map(|shot| shot["range_m"].as_f64().unwrap());
        let within = if leaps { 21_500.0..30_000.0 } else { 13_900.0..14_100.0 };
        assert!(ranges.clone().all(|m| within.contains(&m)), "{fields}: {:?}", ranges.collect::<Vec<_>>());
        assert!(shots.iter().all(|shot| shot["ship_mps"].as_f64().unwrap() < CRUISE_MPS));
    }
}

#[tokio::test(start_paused = true)]
async fn a_drill_moves_up_to_a_target_that_the_game_lists_out_of_reach() {
    // Another ship 40 km away stays 44 km from where the drill shoots from.
    let mut game = range(&[[49_000.0, 0.0, 0.0], [0.0, 0.0, 40_000.0]]);
    game.npcs[1].kind = "Heavy Watcher";
    // The game listed them when they were nearer, before the drill.
    for npc in &mut game.npcs {
        npc.seen_s = Some(-10.0);
    }
    let fields = json!({"max_shots": 1, "hop_trigger_m": 9_000.0, "max_range_m": 35_000.0});
    let (out, shots) = drill(&mut game, fields, RunOptions::default()).await;
    let out = out.unwrap();
    assert_eq!((shots.len(), &shots[0]["hit"]), (1, &json!(true)), "{out}");
    let from_m = out["moved_up_from_m"].as_f64().unwrap();
    assert!((from_m - 49_000.0).abs() < 100.0, "moved up from {from_m:.0} m");
    // It shoots from the far edge of its reach of 35 km.
    let range_m = shots[0]["range_m"].as_f64().unwrap();
    assert!((29_000.0..35_000.0).contains(&range_m), "shot from {range_m:.0} m");
}

/// A drill that sets out for a target 80 km away some 9 s after it began, and leaps from 14 s on, while another ship
/// `comes` into view at 9.5 s, which the game lists 4.8 s later. Returns how it ended, its shots and log, and how
/// far from the target it came to rest.
async fn moves_up_as_one(comes: Change) -> (Value, Vec<Value>, Vec<Value>, f64) {
    let mut game = range(&[[80_000.0, 0.0, 0.0]]);
    (game.npcs[0].seen_s, game.later) = (Some(-10.0), vec![(9.5, comes)]);
    let fields = json!({"max_shots": 1, "hop_trigger_m": 9_000.0});
    let (out, shots, log) = drill_and_log(&mut game, fields, RunOptions::default()).await;
    let from_m = norm(sub(add(SHIP, [80_000.0, 0.0, 0.0]), game.position));
    (out.unwrap(), shots, log, from_m)
}

#[tokio::test(start_paused = true)]
async fn a_drill_that_moves_up_goes_on_where_the_game_lists_another_ship_of_the_kinds_that_it_shoots_at() {
    let comes: Change = |game| game.npcs.push(Npc::new("npc-8", "Frail Mycena", add(SHIP, [15_000.0, 25_000.0, 0.0])));
    let (out, shots, log, from_m) = moves_up_as_one(comes).await;
    assert!(decisions(&log, "travel_stopped_short").is_empty(), "{out}");
    assert!(from_m < 45_000.0 && shots.len() == 1, "came to rest {from_m:.0} m from the target it moved up to");
}

#[tokio::test(start_paused = true)]
async fn a_drill_stops_short_where_the_game_lists_a_ship_of_another_kind_on_the_way_and_then_moves_up_anew() {
    // 48 km from where the drill shoots from.
    let comes: Change = |game| game.npcs.push(Npc::new("npc-8", "Heavy Watcher", add(SHIP, [0.0, -25_000.0, 0.0])));
    let (out, shots, log, from_m) = moves_up_as_one(comes).await;
    let (stops, moves) = (decisions(&log, "travel_stopped_short"), decisions(&log, "drill_moves_up"));
    assert_eq!((stops.len(), moves.len()), (1, 2), "{out}");
    assert_eq!(shots[0]["target_ball_id"], json!("npc-1"));
    assert!(from_m < 45_000.0, "came to rest {from_m:.0} m from the target it moved up to");
}

#[tokio::test(start_paused = true)]
async fn a_drill_that_finds_no_place_to_move_up_to_says_why() {
    // It wants a Frail Mycena 49 km away, and of the Ostler beside where it would shoot from no kill.
    let mut game = range(&[[49_000.0, 0.0, 0.0], [30_000.0, 5_000.0, 0.0]]);
    game.npcs[1].kind = "Ostler";
    for npc in &mut game.npcs {
        npc.seen_s = Some(-10.0);
    }
    let fields = json!({"kills_wanted": {"Frail Mycena": 1}, "max_range_m": 35_000.0, "hop_trigger_m": 9_000.0});
    let (out, _, log) = drill_and_log(&mut game, fields, RunOptions::default()).await;
    assert!(format!("{:#}", out.unwrap_err()).contains(NO_TARGET));
    let why = json!("Ostler stands 13.0 km from where it would shoot from");
    let refused = json!({"target_ball_id": "npc-1", "type_name": "Frail Mycena", "from_m": 49_000.0, "why": why});
    assert_eq!(decisions(&log, "drill_cannot_move_up"), [&json!({"targets": [refused]})]);
}

#[tokio::test(start_paused = true)]
async fn a_drill_that_does_not_leap_back_says_once_that_it_does_not_move_up_either() {
    // Two that it wants 53 km away, which it watches for 60 s.
    let mut game = range(&[[53_000.0, 0.0, 0.0], [53_000.0, 2_000.0, 0.0]]);
    for npc in &mut game.npcs {
        npc.seen_s = Some(-10.0);
    }
    let fields = json!({"max_shots": 1, "move_up_m": 90_000.0, "watch_s": 60.0});
    let (out, shots, log) = drill_and_log(&mut game, fields, RunOptions::default()).await;
    assert!(shots.is_empty() && format!("{:#}", out.unwrap_err()).contains(NO_TARGET));
    let why = "it moves up only where it leaps back from a close target, as hop_trigger_m or min_range_m asks unless \
               leap_backoff is false";
    assert_eq!(decisions(&log, "drill_cannot_move_up"), [&json!({"why": why, "targets": 2})]);
}

/// Two targets some 14 km away, which one slug destroys each and the game lists for `dying_s` after that slug.
fn dying(game: &mut LeapGame, dying_s: f64) {
    for npc in &mut game.npcs {
        (npc.hull, npc.dying_s) = (100.0, dying_s);
    }
}

#[tokio::test(start_paused = true)]
async fn a_drill_fires_no_slug_at_a_target_that_the_game_stopped_listing_during_its_leap_across() {
    // The first flies on at 25 m/s for 2 s after the slug that destroys it, as a Frail Mycena did, and the game then
    // answers a look at it with where it was last. The drill leaps across the line meanwhile, and the second gun is
    // ready when the Leap is over, but the drill has not read the list since it aimed the first slug.
    let mut game = two_guns(&[[0.0, 14_000.0, 0.0], [2_000.0, 14_000.0, 0.0]]);
    dying(&mut game, 0.5);
    (game.npcs[0].velocity, game.npcs[0].dying_s) = ([25.0, 0.0, 0.0], 2.0);
    // The game takes an order as fast as an order to fire, so that the slug leaves as soon after the aim as in the
    // game.
    game.order_s = 0.02;
    let fields = json!({"max_shots": 3, "max_kills": 2, "cross_mps": 1_250.0, "max_ship_mps": 1_500.0});
    let (out, shots) = drill(&mut game, fields, RunOptions::default()).await;
    let out = out.unwrap();
    let targets: Vec<_> = shots.iter().map(|shot| (shot["target_ball_id"].clone(), shot["kill"].clone())).collect();
    assert_eq!(targets, [(json!("npc-1"), json!(true)), (json!("npc-2"), json!(true))], "{out}");
}

#[tokio::test(start_paused = true)]
async fn a_drill_counts_a_kill_that_the_game_shows_only_after_the_drill_has_judged_the_slug() {
    // The game tells of each hit 0.2 s after it and lists the target for 1 s more, which is all before the gun is ready.
    let mut game = range(&[[0.0, 14_000.0, 0.0], [2_000.0, 14_000.0, 0.0]]);
    dying(&mut game, 1.0);
    let (out, shots, log) = drill_and_log(&mut game, json!({"max_shots": 4, "max_kills": 2}), RunOptions::default()).await;
    let out = out.unwrap();
    assert_eq!((&out["kills"], &out["shots_fired"]), (&json!(2), &json!(2)), "{out}");
    assert!(shots.iter().all(|shot| shot["kill"] == true), "{shots:?}");
    assert!(decisions(&log, "drill_kill").is_empty());
    // Listed until after the drill has logged the slug, the target may take another, and the kill goes to the one
    // that hit.
    let mut game = range(&[[0.0, 14_000.0, 0.0]]);
    dying(&mut game, 3.0);
    let (out, shots, log) = drill_and_log(&mut game, json!({"max_shots": 4, "max_kills": 1}), RunOptions::default()).await;
    let out = out.unwrap();
    assert_eq!((&out["kills"], &shots[0]["hit"], &shots[0]["kill"]), (&json!(1), &json!(true), &json!(false)), "{out}");
    assert!(shots[1..].iter().all(|shot| shot["kill"] != true), "{shots:?}");
    let kill = json!({"target_ball_id": "npc-1", "target_type": "Frail Mycena", "fired_ms": shots[0]["fired_ms"]});
    assert_eq!(decisions(&log, "drill_kill"), [&kill]);
}

#[tokio::test(start_paused = true)]
async fn a_drill_moves_up_as_far_as_the_mission_says() {
    // The target is 150 km away in the shadow of the rock, beyond twice the reach of 43 km.
    for (fields, moves) in [
        (json!({"max_shots": 1, "hop_trigger_m": 9_000.0}), false),
        (json!({"max_shots": 1, "hop_trigger_m": 9_000.0, "move_up_m": 200_000.0}), true),
    ] {
        let mut game = range(&[[150_000.0, 0.0, 0.0]]);
        game.npcs[0].seen_s = Some(-10.0);
        let (out, shots) = drill(&mut game, fields.clone(), RunOptions::default()).await;
        assert_eq!(shots.len(), usize::from(moves), "{fields}: {out:?}");
        if moves {
            let range_m = shots[0]["range_m"].as_f64().unwrap();
            assert!((37_000.0..43_000.0).contains(&range_m), "shot from {range_m:.0} m");
        }
    }
}

#[tokio::test(start_paused = true)]
async fn a_drill_moves_up_to_the_target_that_stands_apart() {
    // The nearer target out of reach has another ship behind it: one that the drill does not shoot at, or a
    // target farther than the drill moves up to. The farther one stands alone.
    for (behind, kind) in [([70_000.0, 0.0, 0.0], "Heavy Watcher"), ([95_000.0, 0.0, 0.0], "Frail Mycena")] {
        let mut game = range(&[[60_000.0, 0.0, 0.0], behind, [0.0, 75_000.0, 0.0]]);
        game.npcs[1].kind = kind;
        for npc in &mut game.npcs {
            npc.seen_s = Some(-10.0);
        }
        let fields = json!({"max_shots": 1, "hop_trigger_m": 9_000.0});
        let out = drill(&mut game, fields, RunOptions::default()).await;
        let (out, shots) = (out.0.unwrap(), out.1);
        assert_eq!((&shots[0]["target_ball_id"], &out["moved_up_from_m"]), (&json!("npc-3"), &json!(75_000.0)), "{kind}: {out}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_drill_does_not_move_up_near_another_ship_or_to_a_target_twice_its_reach_away() {
    // Another ship 6 km from where the drill would shoot from, and 30 km from the ship.
    let mut beside = range(&[[49_000.0, 0.0, 0.0], [30_000.0, 5_000.0, 0.0]]);
    beside.npcs[1].kind = "Heavy Watcher";
    let mut far = range(&[[71_000.0, 0.0, 0.0]]);
    let mut still = range(&[[49_000.0, 0.0, 0.0]]);
    for (game, fields) in [
        (&mut beside, json!({"max_range_m": 35_000.0, "hop_trigger_m": 9_000.0})),
        (&mut far, json!({"max_range_m": 35_000.0, "hop_trigger_m": 9_000.0})),
        (&mut still, json!({"max_range_m": 35_000.0})),
    ] {
        for npc in &mut game.npcs {
            npc.seen_s = Some(-10.0);
        }
        let (out, shots) = drill(game, fields, RunOptions::default()).await;
        let err = format!("{:#}", out.unwrap_err());
        assert!(err.contains(NO_TARGET) && shots.is_empty(), "{err}");
        assert!(norm(sub(game.position, SHIP)) < 1_000.0, "the ship moved: {err}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_drill_that_watches_reads_where_ships_stand_once_for_each_target_out_of_reach() {
    // Another ship stands 6 km from where the drill would shoot from, so it does not move up while it watches.
    let mut game = range(&[[49_000.0, 0.0, 0.0], [30_000.0, 5_000.0, 0.0]]);
    game.npcs[1].kind = "Heavy Watcher";
    for npc in &mut game.npcs {
        npc.seen_s = Some(-10.0);
    }
    let fields = json!({"max_range_m": 35_000.0, "hop_trigger_m": 9_000.0, "watch_s": 60.0});
    let (out, shots) = drill(&mut game, fields, RunOptions::default()).await;
    let err = format!("{:#}", out.unwrap_err());
    assert!(err.contains(NO_TARGET) && shots.is_empty(), "{err}");
    assert_eq!(game.calls.get("get_direction"), Some(&2), "{:?}", game.calls);
}

#[tokio::test(start_paused = true)]
async fn a_drill_shoots_only_at_kinds_of_which_kills_are_still_wanted_and_ends_when_none_is() {
    // The nearest ship is an Ostler, and the others are Frail Mycenas, of which the drill shoots only those that
    // the mission wants. Without `types` it shoots at the kinds that `kills_wanted` names.
    for (types, wanted, kills, kind) in [
        (json!(["Ostler", "Frail Mycena"]), json!({"Ostler": 0, "Frail Mycena": 2}), 2, "Frail Mycena"),
        (json!([]), json!({"Ostler": 1}), 1, "Ostler"),
    ] {
        let mut game = range(&[[0.0, 14_000.0, 0.0], [0.0, 0.0, 16_000.0], [0.0, 0.0, -18_000.0]]);
        game.npcs[0].kind = "Ostler";
        for npc in &mut game.npcs {
            npc.hull = 250.0;
        }
        let fields = json!({"max_shots": 10, "types": types, "kills_wanted": wanted});
        let (out, shots) = drill(&mut game, fields, RunOptions::default()).await;
        let out = out.unwrap();
        let left = json!(wanted.as_object().unwrap().keys().map(|kind| (kind.clone(), 0)).collect::<BTreeMap<_, _>>());
        let ended = (&out["ended"], &out["kills"], &out["kills_wanted"]);
        assert_eq!(ended, (&json!("enough targets destroyed"), &json!(kills), &left), "{out}");
        assert!(shots.iter().all(|shot| shot["target_type"] == kind), "{shots:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_drill_loots_what_its_kills_left_once_it_has_shot_all_targets_in_reach() {
    let mut game = range(&[[0.0, 14_000.0, 0.0], [0.0, 0.0, 16_000.0]]);
    for npc in &mut game.npcs {
        npc.hull = 250.0;
    }
    let fields = json!({"max_kills": 2, "loot_kills": true});
    let (out, shots, log) = drill_and_log(&mut game, fields, RunOptions::default()).await;
    let out = out.unwrap();
    assert_eq!((&out["kills"], &out["looted"]), (&json!(2), &json!(2)), "{out}");
    assert_eq!(game.looted, ["wreck-of-npc-1", "wreck-of-npc-2"]);
    // The ship stayed where it was until both were destroyed.
    let ranges: Vec<_> = shots.iter().map(|shot| shot["range_m"].as_f64().unwrap().round()).collect();
    assert_eq!(ranges, [14_000.0, 14_000.0, 16_000.0, 16_000.0]);
    let looted = decisions(&log, "looted");
    let what = |loot: &&Value| (loot["kill"]["ball_id"].clone(), loot["kill"]["type_name"].clone(), loot["contents"].clone());
    let feral = json!([{"type_name": "Feral Data", "quantity": 1}]);
    let kills = [(json!("npc-1"), json!("Frail Mycena"), feral.clone()), (json!("npc-2"), json!("Frail Mycena"), feral)];
    assert_eq!(looted.iter().map(what).collect::<Vec<_>>(), kills);
}

#[tokio::test(start_paused = true)]
async fn a_drill_loots_the_kill_of_its_last_slug_which_its_last_look_still_listed_as_a_target() {
    // One gun or two fire two slugs, and the last destroys the target.
    for game in [range(&[[0.0, 14_000.0, 0.0]]), two_guns(&[[0.0, 14_000.0, 0.0]])] {
        let mut game = game;
        game.npcs[0].hull = 250.0;
        let fields = json!({"max_shots": 2, "loot_kills": true, "hop_trigger_m": 9_000.0});
        let (out, shots, log) = drill_and_log(&mut game, fields, RunOptions::default()).await;
        let out = out.unwrap();
        let left = decisions(&log, "kill_not_looted");
        assert_eq!((&out["kills"], &out["looted"]), (&json!(1), &json!(1)), "{out} {left:?}");
        assert_eq!(game.looted, ["wreck-of-npc-1"]);
        assert_eq!(shots.iter().filter(|shot| shot["kill"] == true).count(), 1, "{shots:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_drill_that_goes_by_the_kills_wanted_loots_each_kill_and_moves_up_to_the_next_target() {
    let mut game = range(&[[0.0, 0.0, 14_000.0], [60_000.0, 0.0, 0.0]]);
    for npc in &mut game.npcs {
        (npc.hull, npc.seen_s) = (250.0, Some(-10.0));
    }
    let fields = json!({"max_shots": 10, "kills_wanted": {"Frail Mycena": 2}, "loot_kills": true, "hop_trigger_m": 9_000.0});
    let (out, _, log) = drill_and_log(&mut game, fields, RunOptions::default()).await;
    let out = out.unwrap();
    assert_eq!((&out["kills"], &out["looted"], &out["ended"]), (&json!(2), &json!(2), &json!("enough targets destroyed")), "{out}");
    assert_eq!(game.looted, ["wreck-of-npc-1", "wreck-of-npc-2"]);
    // It looted the first kill before it moved up to the second target.
    let first_loot = log.iter().position(|line| line["name"] == "looted").unwrap();
    let moved_up = log.iter().position(|line| line["name"] == "drill_moves_up").unwrap();
    assert!(first_loot < moved_up, "{first_loot} {moved_up}");
}

#[tokio::test(start_paused = true)]
async fn a_drill_fights_a_target_that_keeps_it_from_a_kill_unless_it_has_made_its_kills_and_says_what_it_left() {
    // An Ostler, of which no kills are wanted, stands 6 km beyond the target and out of the drill's reach. Without
    // `max_kills` the drill moves up to it and loots both kills, and with one kill at most it leaves the first.
    let why = "Ostler stands 6.0 km from it";
    for (max_kills, looted) in [(None, vec!["wreck-of-npc-1", "wreck-of-npc-2"]), (Some(1), vec![])] {
        let mut game = range(&[[0.0, 40_000.0, 0.0], [0.0, 46_000.0, 0.0]]);
        game.npcs[1].kind = "Ostler";
        for npc in &mut game.npcs {
            (npc.hull, npc.seen_s) = (250.0, Some(-10.0));
        }
        let types = json!(["Ostler", "Frail Mycena"]);
        // The first kill of each kind may take a slug more, which leaves before the drill knows what destroys one.
        let mut fields = json!({
            "types": types, "kills_wanted": {"Frail Mycena": 1}, "loot_kills": true, "hop_trigger_m": 9_000.0, "max_shots": 8
        });
        if let Some(most) = max_kills {
            fields["max_kills"] = json!(most);
        }
        let (out, _, log) = drill_and_log(&mut game, fields, RunOptions::default()).await;
        let out = out.unwrap();
        let kills = if max_kills.is_some() { 1 } else { 2 };
        let ended = (&out["kills"], &out["looted"], &out["ended"]);
        assert_eq!(ended, (&json!(kills), &json!(looted.len()), &json!("enough targets destroyed")), "{out}");
        assert_eq!(game.looted, looted);
        let tried: Vec<_> = decisions(&log, "kill_not_looted").iter().map(|left| left["why"].clone()).collect();
        assert_eq!(tried, [json!(why)]);
        let left = out["left"].as_array().unwrap();
        match max_kills {
            Some(_) => {
                assert_eq!((&left[0]["ball_id"], &left[0]["type_name"], &left[0]["why"]), (&json!("npc-1"), &json!("Frail Mycena"), &json!(why)));
                let at = parse_vec3(&left[0]["at"]).unwrap();
                assert!(norm(sub(at, add(SHIP, [0.0, 40_000.0, 0.0]))) < 100.0, "{at:?}");
            }
            None => assert!(left.is_empty(), "{left:?}"),
        }
    }
}

/// A ship that drills at a Frail Mycena 35 km away, and a Caird 12 km from it that the game lists only once the
/// drill has begun, as drones come after a landing.
fn caird_comes_close() -> LeapGame {
    let mut game = range(&[[35_000.0, 0.0, 0.0], [0.0, 0.0, 12_000.0]]);
    game.npcs[1].kind = "Caird";
    (game.npcs[0].hull, game.npcs[0].seen_s, game.npcs[1].seen_s) = (250.0, Some(-10.0), Some(0.0));
    game
}

const CAIRD_COMES_CLOSE: &str = r#"{"types": ["Frail Mycena", "Caird"], "max_kills": 1, "hop_trigger_m": 30000.0}"#;

#[tokio::test(start_paused = true)]
async fn a_drill_leaps_away_from_a_raider_that_comes_close_and_shoots_on() {
    let mut game = caird_comes_close();
    let fields = serde_json::from_str(CAIRD_COMES_CLOSE).unwrap();
    let (out, _, log) = drill_and_log(&mut game, fields, RunOptions::default()).await;
    assert_eq!(out.unwrap()["kills"], json!(1));
    let leaps = decisions(&log, "drill_leaps_out");
    assert_eq!(leaps.len(), 1, "{leaps:?}");
    assert_eq!(leaps[0]["close"][0]["type_name"], json!("Caird"), "{leaps:?}");
    // It leapt to where the Caird is beyond the distance that the drill leaps back from, and the target in reach.
    let (left_s, there) = *game.released.last().unwrap();
    let from = |npc: usize| norm(sub(game.npcs[npc].from, there));
    assert!(from(1) > 30_000.0 && (29_000.0..=43_000.0).contains(&from(0)), "{:.0} {:.0}", from(0), from(1));
    let gun = game.gun.as_ref().unwrap();
    assert!(gun.shots.iter().any(|(at_s, ..)| *at_s > left_s), "no shot after the Leap: {:?}", gun.shots);
    assert!(decisions(&log, "drill_moves_up").is_empty());
    // Away from the Caird.
    assert!(there[2] < 0.0, "{there:?}");
}

#[tokio::test(start_paused = true)]
async fn a_drill_that_leaps_away_from_a_raider_keeps_away_from_one_that_hits_from_farther_too() {
    // A Wright 80 km away on the far side of the ship from the Caird.
    let mut game = caird_comes_close();
    let mut wright = Npc::new("npc-3", "Wright", add(SHIP, [0.0, 0.0, -80_000.0]));
    wright.seen_s = Some(-10.0);
    game.npcs.push(wright);
    let fields = serde_json::from_str(CAIRD_COMES_CLOSE).unwrap();
    let (out, _, log) = drill_and_log(&mut game, fields, RunOptions::default()).await;
    assert_eq!(out.unwrap()["kills"], json!(1));
    assert_eq!(decisions(&log, "drill_leaps_out").len(), 1);
    let (_, there) = *game.released.last().unwrap();
    assert!(there[2] > 0.0 && norm(sub(game.npcs[1].from, there)) > 30_000.0, "{there:?}");
}

#[tokio::test(start_paused = true)]
async fn a_drill_breaks_off_for_a_cast_when_it_cannot_leap_away_from_a_raider_that_comes_close() {
    let mut game = caird_comes_close();
    game.most_leaps = 0;
    let fields = serde_json::from_str(CAIRD_COMES_CLOSE).unwrap();
    let (out, _, _) = drill_and_log(&mut game, fields, RunOptions::default()).await;
    let error = out.unwrap_err();
    let why = format!("{error:#}");
    assert!(error.is::<gmind_mission::exec::escape::Interrupted>(), "{why}");
    assert!(why.contains("Caird 12.0 km within 30 km, and the Leap away did not engage"), "{why}");
}

#[tokio::test(start_paused = true)]
async fn a_drill_leaps_away_from_no_ship_that_could_not_hurt_the_ship_or_stands_beyond_where_it_leaps_back() {
    // A Silphid leaves the ship alone, and the Caird stands 31 km away.
    let mut game = range(&[[35_000.0, 0.0, 0.0], [0.0, 0.0, 12_000.0], [0.0, 0.0, -31_000.0]]);
    (game.npcs[1].kind, game.npcs[2].kind) = ("Silphid", "Caird");
    for npc in &mut game.npcs {
        npc.seen_s = Some(-10.0);
    }
    game.npcs[0].hull = 250.0;
    let fields = json!({"max_kills": 1, "hop_trigger_m": 30_000.0});
    let (out, _, log) = drill_and_log(&mut game, fields, RunOptions::default()).await;
    assert_eq!(out.unwrap()["kills"], json!(1));
    assert!(decisions(&log, "drill_leaps_out").is_empty());
    assert!(game.released.is_empty(), "{:?}", game.released);
}

/// Watches for a minute with no target in reach, and with a local avoid zone that takes in all that a Leap could
/// reach, beside Cairds at these places. Returns how often it read where a ship stood, and how often it stayed.
async fn stays_beside(cairds: Vec<Npc>) -> (usize, usize) {
    let mut game = range(&[]);
    game.npcs = cairds;
    let zone = AvoidZone { name: "Ambush".into(), solar_system_id: None, position: SHIP, radius_m: 50_000.0 };
    let overlay = Arc::new(LocalOverlay { avoid_zones: vec![zone], ..LocalOverlay::default() });
    let fields = json!({"hop_trigger_m": 30_000.0, "watch_s": 60.0});
    let (out, _, log) = drill_and_log(&mut game, fields, RunOptions { overlay, ..RunOptions::default() }).await;
    assert!(format!("{:#}", out.unwrap_err()).contains(NO_TARGET));
    assert!(decisions(&log, "drill_leaps_out").is_empty());
    (game.calls.get("get_direction").copied().unwrap_or(0), decisions(&log, "drill_stays").len())
}

fn caird(id: &'static str, place: Vec3, seen_s: f64) -> Npc {
    Npc { seen_s: Some(seen_s), ..Npc::new(id, "Caird", add(SHIP, place)) }
}

#[tokio::test(start_paused = true)]
async fn a_drill_that_finds_no_better_place_than_where_it_is_judges_again_only_when_a_raider_comes_or_goes() {
    let still = caird("npc-1", [0.0, 0.0, 12_000.0], -10.0);
    assert_eq!(stays_beside(vec![still]).await, (1, 1));
    // Another that the game lists later: both are read again.
    let (still, later) = (caird("npc-1", [0.0, 0.0, 12_000.0], -10.0), caird("npc-2", [0.0, 12_000.0, 0.0], 20.0));
    assert_eq!(stays_beside(vec![still, later]).await, (3, 2));
    // One that swings in and out of the distance that the drill leaps back from, every 6.3 s.
    let swings = Npc { swing: [0.0, 0.0, 1_500.0], ..caird("npc-1", [0.0, 0.0, 30_500.0], -10.0) };
    let (read, stayed) = stays_beside(vec![swings]).await;
    assert!(read == stayed && stayed > 3, "{read} {stayed}");
}

#[test]
fn a_place_to_leap_to_is_judged_by_whether_the_ship_would_leave_then_by_raiders_close_then_by_the_target() {
    let ship = Target { hull_left: 2_100.0, hull: 2_100.0, ..Target::default() };
    let raid_by = |raiders: Vec<NearbyShipSummary>| Raid::new(raiders.into_iter(), ship);
    let ship = |kind: &str, n: usize| NearbyShipSummary { ball_id: format!("{kind}-{n}"), type_name: kind.into(), npc: true, ..NearbyShipSummary::default() };
    let at = |places: &[(NearbyShipSummary, Vec3)], target, x: f64| Worth::at([x, 0.0, 0.0], places, target, (30_000.0, 43_000.0), &raid_by);
    // Five Shamblers beside a place, of which a ship with 2,100 hull points stays beside four.
    let shamblers: Vec<_> = (0..5).map(|n| (ship("Shambler", n), [0.0; 3])).collect();
    assert!(at(&shamblers, None, 0.0).must_leave && !at(&shamblers, None, 200_000.0).must_leave);
    let caird = [(ship("Caird", 0), [0.0; 3])];
    let [near, far] = [20_000.0, 31_000.0].map(|x| at(&caird, None, x));
    assert!(near.is_close && !near.must_leave && !far.is_close && far.damage < near.damage, "{near:?} {far:?}");
    // Neither a Silphid that leaves the ship alone, nor a target too close or out of reach.
    assert!(!at(&[(ship("Silphid", 0), [0.0; 3])], None, 1_000.0).is_close);
    let target = Some([0.0; 3]);
    assert_eq!([29_000.0, 35_000.0, 44_000.0].map(|x| at(&[], target, x).loses_target), [true, false, true]);
    let worth = |must_leave, is_close, loses_target, damage| Worth { must_leave, is_close, loses_target, damage };
    assert!(worth(false, true, true, 900.0) < worth(true, false, false, 0.0));
    assert!(worth(false, false, true, 900.0) < worth(false, true, false, 0.0));
    assert!(worth(false, false, false, 900.0) < worth(false, false, true, 0.0));
}

#[tokio::test(start_paused = true)]
async fn a_drill_backs_off_from_a_target_that_stands_close_by_itself_without_leaping_out() {
    let mut game = range(&[]);
    game.npcs = vec![caird("npc-1", [20_000.0, 0.0, 0.0], -10.0)];
    let fields = json!({"types": ["Caird"], "max_shots": 3, "hop_trigger_m": 30_000.0});
    let (out, _, log) = drill_and_log(&mut game, fields, RunOptions::default()).await;
    assert!(out.unwrap()["leap_pulses"].as_u64() > Some(0));
    assert!(decisions(&log, "drill_leaps_out").is_empty() && decisions(&log, "drill_stays").is_empty());
}

#[tokio::test(start_paused = true)]
async fn a_drill_takes_no_other_wreck_for_what_its_kill_left() {
    // What the target leaves does not show, but an older wreck lies 3 km from where it was.
    let mut game = range(&[[0.0, 14_000.0, 0.0]]);
    game.npcs[0].hull = 250.0;
    game.veiled = vec!["wreck-of-npc-1"];
    game.wrecks = vec![("old", "Wreck", add(SHIP, [0.0, 14_000.0, 3_000.0]))];
    let fields = json!({"max_kills": 1, "loot_kills": true});
    let (out, _, log) = drill_and_log(&mut game, fields, RunOptions::default()).await;
    assert_eq!(out.unwrap()["looted"], json!(0));
    let left: Vec<_> = decisions(&log, "kill_not_looted").iter().map(|left| left["why"].clone()).collect();
    assert_eq!(left, [json!("nothing lies where it was destroyed")]);
    assert!(game.looted.is_empty(), "{:?}", game.looted);
    let summary = &decisions(&log, "drill_summary")[0];
    assert_eq!(summary["left"][0]["why"], json!("nothing lies where it was destroyed"));
}

#[tokio::test(start_paused = true)]
async fn a_drill_moves_up_again_after_each_kill() {
    // Both targets stand out of reach and within twice the reach, so that the drill tries to move up to each, and the
    // second stands 63 km from where it shoots at the first.
    for (wanted, kills) in [(json!({"max_kills": 2}), 2), (json!({"kills_wanted": {"Frail Mycena": 2}}), 2)] {
        let mut game = range(&[[60_000.0, 0.0, 0.0], [60_000.0, 0.0, 50_000.0]]);
        for npc in &mut game.npcs {
            (npc.hull, npc.seen_s) = (250.0, Some(-10.0));
        }
        let mut fields = json!({"max_shots": 10, "hop_trigger_m": 9_000.0});
        fields.as_object_mut().unwrap().extend(wanted.as_object().unwrap().clone());
        let (out, _) = drill(&mut game, fields, RunOptions::default()).await;
        let out = out.unwrap();
        assert_eq!(out["kills"], json!(kills), "{wanted}: {out}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_drill_ends_when_it_has_nothing_to_shoot_at_or_with() {
    let mut far = range(&[[0.0, 34_000.0, 0.0]]);
    let mut other = range(&[[0.0, 14_000.0, 0.0]]);
    other.npcs[0].kind = "Heavy Watcher";
    let mut company = range(&[[0.0, 14_000.0, 0.0], [0.0, 30_000.0, 0.0]]);
    company.npcs[1].kind = "Heavy Watcher";
    let mut empty = range(&[[0.0, 14_000.0, 0.0]]);
    let gun = empty.gun.as_mut().unwrap();
    (gun.loaded, gun.spare) = (2, 0);
    for (game, fields, shots_fired, why) in [
        (&mut far, json!({"max_range_m": 30_000.0}), 0, "no ROE-allowed NPC [\"Frail Mycena\"] within 30 km"),
        (&mut other, json!({}), 0, "no ROE-allowed NPC"),
        (&mut company, json!({"abort_other_m": 32_000.0}), 0, "Heavy Watcher within 32 km"),
        (&mut empty, json!({}), 2, "the Railgun stays \"out of charges\""),
    ] {
        let (out, shots) = drill(game, fields, RunOptions::default()).await;
        assert_eq!(shots.len(), shots_fired, "{why}");
        let ended = out.map_or_else(|err| format!("{err:#}"), |out| out["ended"].to_string());
        assert!(ended.replace('\\', "").contains(why), "{ended}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_drill_waits_for_the_game_to_list_the_ships_where_a_leap_brings_it() {
    // The ship coasts in after a Leap, and comes within 35 km of the Mycena 8.6 s later.
    let mut game = range(&[[40_000.0, 0.0, 0.0]]);
    game.velocity = [1_500.0, 0.0, 0.0];
    let (out, shots) = drill(&mut game, json!({"max_shots": 1}), RunOptions::default()).await;
    assert_eq!(shots.len(), 1, "{out:?}");
    assert!(shots[0]["ship_mps"].as_f64().unwrap() <= CRUISE_MPS, "{shots:?}");
}

#[tokio::test(start_paused = true)]
async fn a_drill_brings_the_gun_back_online_when_the_drill_before_has_just_switched_it_off() {
    let mut game = range(&[[20_000.0, 0.0, 0.0], [20_000.0, 2_000.0, 0.0]]);
    for _ in 0..2 {
        let (out, shots) = drill(&mut game, json!({"max_shots": 1}), RunOptions::default()).await;
        assert_eq!(shots.len(), 1, "{out:?}");
        game.gun.as_mut().unwrap().shots.clear();
    }
}

#[tokio::test(start_paused = true)]
async fn a_drill_fires_only_with_the_capacitor_for_a_shot_and_a_leap_away() {
    // The game model charges 2 MJ a second, and the game's time goes on with the test's, so each game
    // starts right before its drill.
    let mut weak = range(&[[0.0, 14_000.0, 0.0]]);
    weak.capacitor_mj = 1.0;
    let (out, shots) = drill(&mut weak, json!({}), RunOptions::default()).await;
    let ended = format!("{:#}", out.unwrap_err());
    assert!(shots.is_empty() && ended.contains("short of capacitor"), "{ended}");
    let mut low = range(&[[0.0, 14_000.0, 0.0]]);
    low.capacitor_mj = 50.0;
    let (out, shots) = drill(&mut low, json!({}), RunOptions::default()).await;
    assert_eq!((out.unwrap()["shots_fired"].clone(), shots.len()), (json!(5), 5));
    let charged_s = (SHOT_MIN_CAP_MJ - 50.0) / 2.0;
    let first_s = low.gun.as_ref().unwrap().shots[0].0;
    assert!(first_s >= charged_s, "first shot at {first_s:.1} s, before {charged_s:.1} s");
    // With two guns, each slug waits until the capacitor holds it and the Leap.
    let mut two = two_guns(&[[0.0, 14_000.0, 0.0]]);
    two.capacitor_mj = 50.0;
    let (out, _) = drill(&mut two, json!({}), RunOptions::default()).await;
    assert_eq!(out.unwrap()["shots_fired"], 5);
    let mut fired = [fired_s(&two.gun), fired_s(&two.second_gun)].concat();
    fired.sort_by(f64::total_cmp);
    assert!(fired.windows(2).all(|two| two[1] - two[0] >= SLUG_MJ / 2.0 - 1.0), "{fired:?}");
}

#[tokio::test(start_paused = true)]
async fn an_order_that_fires_nothing_is_no_shot() {
    for (jams, refusals, shots_fired, why) in [
        (1, 1, 3, "all shots fired"),
        (9, 0, 0, "no slug left it"),
        (0, 9, 0, "The game refused it"),
    ] {
        let mut game = range(&[[0.0, 14_000.0, 0.0]]);
        let gun = game.gun.as_mut().unwrap();
        (gun.jams, gun.refusals) = (jams, refusals);
        let (out, shots) = drill(&mut game, json!({"max_shots": 3}), RunOptions::default()).await;
        assert_eq!(shots.len(), shots_fired, "{out:?}");
        let ended = out.map_or_else(|err| format!("{err:#}"), |out| out["ended"].to_string());
        assert!(ended.contains(why), "{ended}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_drill_waits_for_the_ships_around_after_a_landing() {
    let mut game = range(&[[0.0, 14_000.0, 0.0]]);
    game.landed_s = 0.0;
    let (out, _) = drill(&mut game, json!({"max_shots": 1}), RunOptions::default()).await;
    assert_eq!(out.unwrap()["hits"], 1);

    let mut game = range(&[]);
    game.landed_s = 0.0;
    let (out, _) = drill(&mut game, json!({}), RunOptions::default()).await;
    assert!(format!("{:#}", out.unwrap_err()).contains("no ROE-allowed NPC"));
    assert!((9.0..11.0).contains(&game.time_s), "gave up after {} s", game.time_s);
}

#[tokio::test(start_paused = true)]
async fn a_drill_watches_for_a_target_as_long_as_the_mission_says() {
    // A Mycena comes 300 s after the landing.
    let comes: Change = |game| game.npcs.push(Npc::new("npc-9", "Frail Mycena", add(SHIP, [0.0, 20_000.0, 0.0])));
    for (fields, shoots, ends_s) in [
        (json!({"max_shots": 1}), false, 9.0..11.0),
        (json!({"max_shots": 1, "watch_s": 200.0}), false, 200.0..203.0),
        (json!({"max_shots": 1, "watch_s": 400.0}), true, 300.0..330.0),
    ] {
        let mut game = range(&[]);
        (game.landed_s, game.later) = (0.0, vec![(300.0, comes)]);
        let (out, shots) = drill(&mut game, fields.clone(), RunOptions::default()).await;
        assert_eq!(shots.len(), usize::from(shoots), "{fields}: {out:?}");
        assert!(ends_s.contains(&game.time_s), "{fields}: ended after {:.1} s", game.time_s);
    }
}

#[tokio::test(start_paused = true)]
async fn a_drill_that_watches_moves_up_to_the_next_target_when_another_ship_is_near_the_first() {
    // Another ship stands 6 km from where the drill would shoot at the nearer target out of reach from.
    let mut game = range(&[[49_000.0, 0.0, 0.0], [30_000.0, 5_000.0, 0.0], [0.0, -52_000.0, 0.0]]);
    game.npcs[1].kind = "Heavy Watcher";
    for npc in &mut game.npcs {
        npc.seen_s = Some(-10.0);
    }
    let fields = json!({"max_shots": 1, "max_range_m": 35_000.0, "hop_trigger_m": 9_000.0, "watch_s": 60.0});
    let (out, shots) = drill(&mut game, fields, RunOptions::default()).await;
    let out = out.unwrap();
    assert_eq!((shots.len(), &shots[0]["target_ball_id"]), (1, &json!("npc-3")), "{out}");
    let from_m = out["moved_up_from_m"].as_f64().unwrap();
    assert!((from_m - 52_000.0).abs() < 100.0, "moved up from {from_m:.0} m");
}

#[tokio::test(start_paused = true)]
async fn a_drill_watches_anew_once_its_last_target_has_left() {
    // A Mycena flies out of reach after some 97 s, and another comes at 190 s, which one hit destroys.
    let comes: Change = |game| {
        let mut npc = Npc::new("npc-9", "Frail Mycena", add(SHIP, [0.0, -20_000.0, 0.0]));
        npc.hull = 100.0;
        game.npcs.push(npc);
    };
    let mut game = range(&[[0.0, 14_000.0, 0.0]]);
    (game.npcs[0].velocity, game.npcs[0].hull, game.later) = ([0.0, 300.0, 0.0], 1e9, vec![(190.0, comes)]);
    let fields = json!({"max_shots": 100, "max_kills": 1, "watch_s": 150.0});
    let (out, shots) = drill(&mut game, fields, RunOptions::default()).await;
    let out = out.unwrap();
    assert_eq!((&out["kills"], &shots.last().unwrap()["target_ball_id"]), (&json!(1), &json!("npc-9")), "{out}");
    assert!(shots.iter().any(|shot| shot["target_ball_id"] == "npc-1"), "{shots:?}");
}

#[tokio::test(start_paused = true)]
async fn a_shot_still_on_its_way_when_a_drill_stops_is_neither_a_hit_nor_a_miss() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("control.json");
    let options = RunOptions { control_file: Some(file.clone()), ..RunOptions::default() };
    let mut game = range(&[[0.0, 34_000.0, 0.0]]);
    // The daemon is asked to stop while the first slug is on its way.
    game.then = Some((8.0, Box::new(move || write_stop_request(&file, "test").unwrap())));
    let (out, shots) = drill(&mut game, json!({"max_shots": 3}), options).await;
    assert!(out.is_err() && shots.len() == 1, "{out:?}");
    let outcome = (&shots[0]["hit"], &shots[0]["damage"], &shots[0]["kill"]);
    assert_eq!(outcome, (&Value::Null, &Value::Null, &Value::Null), "{}", shots[0]);
}

#[tokio::test(start_paused = true)]
async fn a_stop_request_ends_a_drill() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("control.json");
    let options = RunOptions { control_file: Some(file.clone()), ..RunOptions::default() };
    let mut game = range(&[[0.0, 14_000.0, 0.0]]);
    game.then = Some((12.0, Box::new(move || write_stop_request(&file, "test").unwrap())));
    let (out, shots) = drill(&mut game, json!({"max_shots": 20}), options).await;
    let err = format!("{:#}", out.unwrap_err());
    assert!(err.contains("stopped cleanly"), "{err}");
    assert_eq!((shots.len(), game.stops), (2, 1));
    assert!(game.time_s < 13.6, "stopped at {} s", game.time_s);
}

#[tokio::test(start_paused = true)]
async fn a_drill_leaps_across_the_line_before_each_slug_to_the_speed_that_it_names_and_back_the_other_way() {
    let mut game = range(&[[20_000.0, 0.0, 0.0]]);
    let fields = json!({"max_shots": 6, "cross_mps": 1_250.0, "max_ship_mps": 1_500.0, "alternate_follow_lead": true});
    let (out, shots) = held(drill(&mut game, fields, RunOptions::default())).await;
    assert_eq!(out.as_ref().unwrap()["shots_fired"], 6, "{out:?}");
    assert_eq!((game.engaged.len(), game.released.len()), (6, 6), "{out:?}");
    // Each Leap goes square to the line to the target, which stands still, to the other side than the one before, and
    // the gun fires right after it.
    let (target, mut side) = (add(SHIP, [20_000.0, 0.0, 0.0]), 0.0);
    for ((engaged, released), fired_s) in game.engaged.iter().zip(&game.released).zip(fired_s(&game.gun)) {
        let (pushed, line) = (sub(released.1, engaged.1), normalize(sub(target, engaged.1)).unwrap());
        assert!(dot(pushed, line).abs() < 0.2 * norm(pushed) && pushed[1] * side <= 0.0, "{pushed:?} after {side}");
        side = pushed[1];
        assert!(fired_s > released.0 && fired_s - released.0 < 1.0, "fired at {fired_s} s, let go at {} s", released.0);
    }
    // The ship stays where it is, and so does the range.
    assert!(game.released.iter().all(|(_, at)| norm(sub(*at, SHIP)) < 10_000.0), "{:?}", game.released);
    let ranges: Vec<f64> = shots.iter().map(|shot| shot["range_m"].as_f64().unwrap()).collect();
    assert!(ranges.iter().all(|range_m| (range_m - ranges[0]).abs() < 1_200.0), "{ranges:?}");
    // At each look by which the gun fires, the ship is as fast as the mission names, from the second Leap on, which
    // goes by what the first gave.
    let mps: Vec<f64> = shots.iter().map(|shot| shot["ship_mps"].as_f64().unwrap()).collect();
    assert!(mps[1..].iter().all(|mps| (mps - 1_250.0).abs() < 125.0), "{mps:?}");
    let turns: Vec<_> = shots.iter().map(|shot| shot["follow_lead"].as_bool().unwrap()).collect();
    assert_eq!(turns, [false, true, false, true, false, true]);
    // How far the target was from each slug, along the slug's own way, which the ship's speed takes 3 km beside the
    // line of its aim.
    assert!(shots.iter().all(|shot| shot["miss_m"].as_f64().unwrap() < 150.0), "{shots:?}");
}

/// A drill that leaps across the line before each slug leads a target that moves at 40 m/s, as a Frail Mycena did in
/// the game. The target's course comes from looks before the turn and the Leap across, which the game took 5 to 9 s
/// for. The lead slows the ship from the look on, as it coasts out of the Leap. Where the game goes on showing the
/// ship as if the Leap went on for 0.3 s after it ended, the drill fires by a look once the game shows the ship as it
/// moves. Every slug hits.
#[tokio::test(start_paused = true)]
async fn a_drill_that_leaps_across_the_line_leads_a_moving_target_by_where_the_ship_really_is() {
    for pushes_on_s in [0.0, 0.3] {
        let mut game = range(&[[20_000.0, 0.0, 0.0]]);
        game.npcs[0].velocity = [0.0, 0.0, 40.0];
        // The game takes an order as fast as it does an order to fire, so that the slug leaves as soon after the aim
        // as in the game.
        (game.order_s, game.pushes_on_s) = (0.02, pushes_on_s);
        let fields = json!({"max_shots": 4, "cross_mps": 1_250.0, "max_ship_mps": 1_500.0});
        let (out, shots) = held(drill(&mut game, fields, RunOptions::default())).await;
        let out = out.unwrap();
        assert_eq!(out["shots_fired"], 4, "{pushes_on_s}: {out:?}");
        let target_mps: Vec<f64> = shots.iter().map(|shot| shot["target_mps"].as_f64().unwrap()).collect();
        assert!(target_mps.iter().all(|mps| (mps - 40.0).abs() < 2.0), "{pushes_on_s}: {target_mps:?}");
        let ship_mps: Vec<f64> = shots.iter().map(|shot| shot["ship_mps"].as_f64().unwrap()).collect();
        assert_eq!(out["hits"], 4, "{pushes_on_s}: ship at {ship_mps:?}, {shots:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_drill_that_cannot_leap_across_the_line_ends_without_a_shot() {
    let mut game = range(&[[20_000.0, 0.0, 0.0]]);
    game.most_leaps = 0;
    let fields = json!({"max_shots": 2, "cross_mps": 1_250.0, "max_ship_mps": 1_500.0});
    let (out, shots) = held(drill(&mut game, fields, RunOptions::default())).await;
    let why = format!("{:#}", out.unwrap_err());
    assert!(why.contains("the Leap across the line to the target did not engage"), "{why}");
    assert!(shots.is_empty() && game.gun.unwrap().shots.is_empty());
}

#[tokio::test(start_paused = true)]
async fn a_drill_leaps_across_the_line_only_to_a_place_that_the_overlay_allows() {
    let mut game = range(&[[20_000.0, 0.0, 0.0]]);
    // Where the first Leap would take the ship otherwise.
    let zone = AvoidZone { name: "Ambush".into(), solar_system_id: None, position: add(SHIP, [0.0, -5_500.0, 0.0]), radius_m: 3_000.0 };
    let overlay = Arc::new(LocalOverlay { avoid_zones: vec![zone], ..LocalOverlay::default() });
    let fields = json!({"max_shots": 2, "cross_mps": 1_250.0, "max_ship_mps": 1_500.0});
    let (out, _) = held(drill(&mut game, fields, RunOptions { overlay, ..RunOptions::default() })).await;
    assert_eq!(out.as_ref().unwrap()["shots_fired"], 2, "{out:?}");
    let pushed: Vec<f64> = game.engaged.iter().zip(&game.released).map(|(from, to)| to.1[1] - from.1[1]).collect();
    assert!(pushed.len() == 2 && pushed[0] > 0.0 && pushed[1] < 0.0, "{pushed:?}");
}

#[tokio::test(start_paused = true)]
async fn a_drill_that_alternates_its_aim_turns_it_for_every_second_slug_and_says_which_in_each_shot() {
    for follow_lead in [false, true] {
        let mut game = range(&[[14_000.0, 3_000.0, 0.0]]);
        let fields = json!({"max_shots": 4, "follow_lead": follow_lead, "alternate_follow_lead": true});
        let (out, shots) = drill(&mut game, fields, RunOptions::default()).await;
        let gun = game.gun.unwrap();
        let turned = |at_s: f64| gun.aims.iter().any(|(aimed_s, _)| *aimed_s > at_s && *aimed_s < at_s + 0.5);
        let told: Vec<_> = shots.iter().map(|shot| (shot["follow_lead"].clone(), shot["follows"].is_object())).collect();
        let did: Vec<_> = gun.shots.iter().map(|(at_s, ..)| turned(*at_s)).collect();
        let wanted: Vec<bool> = (0..4).map(|slug| (slug % 2 == 1) != follow_lead).collect();
        assert_eq!(told, wanted.iter().map(|turns| (json!(turns), *turns)).collect::<Vec<_>>(), "{out:?}");
        assert_eq!(did, wanted, "{:?}", gun.aims);
    }
    // Of two guns, each slug takes the other aim than the one before, by a look of its own, which sees the target
    // farther on.
    let mut game = two_guns(&[[14_000.0, 3_000.0, 0.0]]);
    game.npcs[0].velocity = [-20.0, 38.0, 0.0];
    let (out, shots) = drill(&mut game, json!({"max_shots": 4, "alternate_follow_lead": true}), RunOptions::default()).await;
    let seen: Vec<_> = shots.iter().map(|shot| (shot["follow_lead"].clone(), shot["range_m"].as_f64())).collect();
    assert_eq!(seen.iter().map(|seen| &seen.0).collect::<Vec<_>>(), [false, true, false, true].map(|turns| json!(turns)).each_ref());
    assert!(seen.windows(2).all(|pair| pair[0].1 != pair[1].1), "{out:?}");
}

/// One slug of a drill at a Mycena 4 km away, from a ship that flies across the line to it at 1 km/s under thrust
/// from 0.2 s on, which the drill's lead takes for a ship that coasts and slows down, with these fields and what
/// `prepare` adds. The gun's slug leaves as long after the order as the drill's `launch_s` says. The ship stands
/// still at the first look, which tells it its tribe.
async fn across(fields: Value, prepare: impl FnOnce(&mut LeapGame)) -> (LeapGame, Value) {
    let mut game = range(&[[0.0, 4_000.0, 0.0]]);
    game.npcs[0].seen_s = Some(-10.0);
    (game.nose, game.cruise_mps) = ([0.0, 0.0, 1.0], 1_000.0);
    game.gun.as_mut().unwrap().launch_s = fields["launch_s"].as_f64().unwrap_or(LAUNCH_S);
    prepare(&mut game);
    game.later.push((0.2, |game| (game.velocity, game.throttle) = ([0.0, 0.0, 1_000.0], 1.0)));
    let mut fields = fields;
    (fields["max_shots"], fields["max_ship_mps"]) = (json!(1), json!(1_500.0));
    let (out, shots) = drill(&mut game, fields, RunOptions::default()).await;
    assert_eq!(shots.len(), 1, "{out:?}");
    (game, shots[0].clone())
}

#[tokio::test(start_paused = true)]
async fn a_drill_that_follows_the_lead_turns_its_aim_until_the_slug_has_left_and_hits_where_its_first_aim_misses() {
    // A gun whose slug leaves 0.5 s after the order, which the turning can reach.
    let (game, shot) = across(json!({"launch_s": 0.5}), |_| ()).await;
    assert_eq!((&shot["hit"], &shot["follows"]), (&json!(false), &Value::Null), "{shot}");
    assert!(shot["ship_mps"].as_f64().unwrap() > 900.0, "{shot}");
    assert!(game.gun.unwrap().aims.is_empty());
    let (game, shot) = across(json!({"follow_lead": true, "launch_s": 0.5}), |_| ()).await;
    let gun = game.gun.unwrap();
    let (follows, (fired_s, aim, _)) = (&shot["follows"], gun.shots[0]);
    assert_eq!(shot["hit"], true, "{shot}");
    // A new aim from each look, 0.1 s and the calls apart, from the order until the slug left 0.5 s after it, which
    // went along the last of them.
    assert_eq!((&follows["refused"], &follows["ended"]), (&json!(0), &json!("cooldown")), "{follows}");
    assert!(gun.aims.len() >= 3 && gun.aims.windows(2).all(|two| two[1].0 - two[0].0 >= 0.1), "{:?}", gun.aims);
    assert!(gun.aims.iter().all(|(at_s, _)| *at_s > fired_s && *at_s < fired_s + 0.5), "{:?}", gun.aims);
    let taken_s = follows["aims_s"].as_array().unwrap();
    assert_eq!((taken_s.len(), gun.aims.last().unwrap().1, &shot["aim"]), (gun.aims.len(), aim, &json!(aim)));
    assert!(follows["turned_deg"].as_f64().unwrap() > 0.1, "{follows}");
    // Where the game takes no new aim, the slug leaves along the first.
    let (game, shot) = across(json!({"follow_lead": true, "launch_s": 0.5}), |game| game.gun.as_mut().unwrap().refuses_aims = true).await;
    let follows = &shot["follows"];
    assert_eq!((&shot["hit"], &follows["aims_s"], &follows["ended"]), (&json!(false), &json!([]), &json!("cooldown")));
    assert!(follows["refused"].as_u64().unwrap() >= 3, "{follows}");
    assert!(follows["refusal"].as_str().unwrap().contains("refused"), "{follows}");
    assert!(game.gun.unwrap().aims.is_empty());
    // A slug that leaves 0.035 s after the order, as the Railgun's does, leaves before the first new aim, and the shot
    // says that it went along the aim of the order.
    let (game, shot) = across(json!({"follow_lead": true}), |_| ()).await;
    let gun = game.gun.unwrap();
    assert!(!gun.aims.is_empty() && shot["follows"]["turned_deg"].as_f64().unwrap() < 1e-6, "{shot}");
    assert_eq!((&shot["aim"], &shot["launch_s"]), (&json!(gun.shots[0].1), &json!(LAUNCH_S)), "{shot}");
}

#[tokio::test(start_paused = true)]
async fn a_drill_turns_its_aim_no_nearer_a_players_ship_than_it_may_fire() {
    // A friend's ship comes onto the way of the slug just after the order, some 5 km past the target.
    let onto_the_way: Change = |game| {
        let Some(&(fired_s, aim, _)) = game.gun.as_ref().unwrap().shots.last() else { return };
        if game.time_s > fired_s && game.time_s < fired_s + 0.1 {
            let muzzle = add(game.position, scale(game.velocity, fired_s + 0.5 - game.time_s));
            let way = normalize(add(scale(aim, 8_000.0), game.velocity)).unwrap();
            game.players[0].1 = add(muzzle, scale(way, 9_000.0));
        }
    };
    let (game, shot) = across(json!({"follow_lead": true, "launch_s": 0.5}), |game| {
        (game.players, game.tribe) = (vec![("Mate", add(SHIP, [0.0, -40_000.0, 0.0]), [0.0; 3])], Some(vec!["Mate"]));
        game.later = (0..1_000).map(|n| (f64::from(n) * 0.02, onto_the_way)).collect();
    })
    .await;
    let follows = &shot["follows"];
    assert_eq!((&follows["aims_s"], &follows["ended"]), (&json!([]), &json!("a player ship was near the new line of fire")));
    let gun = game.gun.unwrap();
    assert!(gun.aims.is_empty(), "{:?}", gun.aims);
    assert_eq!(shot["aim"], json!(gun.shots[0].1));
}

#[tokio::test(start_paused = true)]
async fn a_drill_that_follows_the_lead_fires_its_next_gun_only_where_that_slug_would_pass_near_no_player() {
    // For 10 s from the first slug on, a friend's ship stands 5 km past the target, on the way of every slug after
    // it, and then far away.
    let behind: Change = |game| {
        let Some(&(first_s, ..)) = game.gun.as_ref().unwrap().shots.first() else { return };
        let target = game.npc_ball("npc-1").unwrap().0;
        let past = add(target, scale(normalize(sub(target, game.position)).unwrap(), 5_000.0));
        game.players[0].1 = if game.time_s < first_s + 10.0 { past } else { add(SHIP, [0.0, -40_000.0, 0.0]) };
    };
    let mut game = two_guns(&[[0.0, 14_000.0, 0.0]]);
    (game.players, game.tribe) = (vec![("Mate", add(SHIP, [0.0, -40_000.0, 0.0]), [0.0; 3])], Some(vec!["Mate"]));
    game.later = (0..5_000).map(|n| (f64::from(n) * 0.02, behind)).collect();
    let (out, _) = held(drill(&mut game, json!({"follow_lead": true, "max_shots": 2}), RunOptions::default())).await;
    // The second slug waits for the friend to leave, and comes from the first gun, which is ready again by then.
    let first = fired_s(&game.gun);
    assert_eq!((first.len(), fired_s(&game.second_gun).len()), (2, 0), "{out:?}");
    assert!(first[1] - first[0] >= 10.0, "{first:?}");
}

#[tokio::test(start_paused = true)]
async fn a_fast_drill_holds_its_fire_for_a_ship_on_the_way_of_its_slug_and_not_for_one_on_the_line_of_its_aim() {
    /// Puts a friend's ship 20 km out on the way that a slug would fly from the ship now, with the ship's velocity
    /// on top of its own, or on the line of the aim for that, until 8 s, and far behind the ship after.
    fn place(game: &mut LeapGame, on_the_way: bool) {
        let muzzle = add(game.position, scale(game.velocity, 0.5));
        let to = normalize(sub(game.npcs[0].from, muzzle)).unwrap();
        let (along, ship_mps) = (dot(to, game.velocity), norm(game.velocity));
        let slug_mps = along + (along * along - ship_mps * ship_mps + 8_000.0_f64.powi(2)).sqrt();
        let aim = scale(sub(scale(to, slug_mps), game.velocity), 1.0 / 8_000.0);
        let (from, way) = if on_the_way { (muzzle, to) } else { (game.position, aim) };
        let behind = add(SHIP, [0.0, -40_000.0, 0.0]);
        game.players[0].1 = if game.time_s < 8.0 { add(from, scale(way, 20_000.0)) } else { behind };
    }
    let on_the_way: Change = |game| place(game, true);
    let on_the_aim: Change = |game| place(game, false);
    for (change, holds) in [(on_the_way, true), (on_the_aim, false)] {
        let (game, _) = across(json!({"launch_s": 0.5}), |game| {
            (game.players, game.tribe) = (vec![("Mate", add(SHIP, [0.0, -40_000.0, 0.0]), [0.0; 3])], Some(vec!["Mate"]));
            game.later = (0..1_000).map(|n| (f64::from(n) * 0.02, change)).collect();
        })
        .await;
        let fired_s = game.gun.unwrap().shots[0].0;
        assert_eq!(fired_s >= 8.0, holds, "fired at {fired_s:.2} s");
    }
}

#[tokio::test(start_paused = true)]
async fn a_drill_aims_for_a_slug_that_leaves_as_long_after_the_order_as_launch_s_says() {
    // The gun's slug leaves 0.035 s after the order, as the Railgun's does, and the game answers at once. Aimed by
    // 0.5 s, it passes some 450 m from the target, as the ship flies at 1 km/s.
    for (launch_s, hits) in [(None, true), (Some(0.5), false)] {
        let fields = launch_s.map_or_else(|| json!({}), |launch_s| json!({"launch_s": launch_s}));
        let (_, shot) = across(fields, |game| (game.gun.as_mut().unwrap().launch_s, game.order_s) = (LAUNCH_S, 0.005)).await;
        let aimed_by = (&shot["hit"], &shot["launch_s"]);
        assert_eq!(aimed_by, (&json!(hits), &json!(launch_s.unwrap_or(LAUNCH_S))), "{shot}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_drill_that_alternates_its_launch_time_aims_by_each_for_two_slugs_in_turn_and_says_which_in_each_shot() {
    // With one gun or two, each two slugs in turn aim by one time.
    let times = vec![LAUNCH_S, LAUNCH_S, 0.5, 0.5, LAUNCH_S, LAUNCH_S];
    let one_gun = (range as fn(&[Vec3]) -> LeapGame, 6, times.clone());
    for (game, shots, times) in [one_gun, (two_guns, 6, times)] {
        let mut game = game(&[[0.0, 14_000.0, 0.0]]);
        game.npcs[0].hull = 10_000.0;
        let fields = json!({"max_shots": shots, "alternate_launch_s": 0.5});
        let (out, shots) = drill(&mut game, fields, RunOptions::default()).await;
        let aimed_by: Vec<_> = shots.iter().map(|shot| shot["launch_s"].as_f64().unwrap()).collect();
        assert_eq!(aimed_by, times, "{out:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_drill_that_alternates_its_launch_time_fires_only_where_its_slug_would_pass_near_no_player_by_either() {
    // Until 8 s, a friend's ship stands 8 km out on the way that the first slug, aimed for leaving
    // 0.05 s after the order, would take by the drill's lead if it left 1.5 s after, and far behind the ship after.
    let on_the_late_way: Change = |game| {
        let (ship, ship_velocity, target) = (game.position, game.velocity, game.npcs[0].from);
        let (at, bearing, coast_tau_s) = (Instant::now(), Default::default(), COAST_TAU_S);
        let course = Some(Course { at_s: 0.0, place: target, velocity: [0.0; 3], turns: [0.0; 3] });
        let sight = Sight { at, ship, ship_velocity, ship_nose: Some(game.nose), engine_mps: 0.0, target, course, bearing, target_radius_m: 0.0, solar_system_id: None, coast_tau_s, leaping: false, target_leap: None, recent_speed_mps: None };
        let way = way_after(&sight, aim_after(&sight, 8_000.0, 0.05).unwrap().to, 8_000.0, 1.5);
        let out = add(way.from, scale(normalize(way.velocity).unwrap(), 8_000.0));
        game.players[0].1 = if game.time_s < 8.0 { out } else { add(SHIP, [0.0, -40_000.0, 0.0]) };
    };
    for (alternate_launch_s, holds) in [(None, false), (Some(1.5), true)] {
        let fields = json!({"launch_s": 0.05, "alternate_launch_s": alternate_launch_s});
        let (game, _) = across(fields, |game| {
            (game.players, game.tribe) = (vec![("Mate", add(SHIP, [0.0, -40_000.0, 0.0]), [0.0; 3])], Some(vec!["Mate"]));
            game.later = (0..1_000).map(|n| (f64::from(n) * 0.02, on_the_late_way)).collect();
        })
        .await;
        let fired_s = game.gun.unwrap().shots[0].0;
        assert_eq!(fired_s >= 8.0, holds, "fired at {fired_s:.2} s");
    }
}

/// A policy that knows the ship "TargetPilot" (the game of these tests names a ship after its pilot) with `pilot_name` aboard, and one way to attack it, which lost `dies` of its
/// fights against the best pilot.
fn pilot_policy(pilot_name: &str, dies: f64, holds_s: i64) -> Arc<gmind_mission::duel::DuelPolicy> {
    let until_s = (now_ms() / 1_000).saturating_add_signed(holds_s);
    let way = json!({"way": "in to 12 km", "retreat_hp_frac": 0.8, "kills": [1.0, 0.98, 0.95], "dies": [0.0, 0.0, dies]});
    let raw = json!({
        "schema": "ghost.duel_policy.v1",
        "valid_until_utc": format!("unix:{until_s}"),
        "strategies": {"in to 12 km": ["when distance > 13 km: close to 12 km", "otherwise: hold"]},
        "openings": {"TargetPilot": {"pilot": pilot_name, "opens": [{"max_range_m": 45_000.0, "ways": [way]}]}},
    });
    Arc::new(gmind_mission::duel::DuelPolicy::from_json_str(&raw.to_string()).unwrap())
}

fn pilot_options(never_attack: Option<Vec<u64>>, policy: Option<Arc<gmind_mission::duel::DuelPolicy>>) -> RunOptions {
    let overlay = LocalOverlay { never_attack, ..LocalOverlay::default() };
    let options = RunOptions::by(overlay);
    let self_character_id = Some(OUR_PILOT);
    RunOptions { limits: SafetyLimits { duel_policy: policy, self_character_id, ..options.limits }, ..options }
}

#[tokio::test(start_paused = true)]
async fn a_pilot_drill_hits_only_the_named_pilot_by_number_and_stands_their_lock() {
    let mut game = range(&[]);
    let mut target = Npc::player("p-target", "TargetPilot", 42001, add(SHIP, [0.0, 14_000.0, 0.0]));
    target.locks_s = 0.0;
    // Another player with the exact same pilot_name (different pilot_id) and a closer NPC beside them: neither is hit.
    let namesake = Npc::player("p-other", "TargetPilot", 42002, add(SHIP, [0.0, -14_000.0, 0.0]));
    let mut raider = Npc::new("npc-1", "Frail Mycena", add(SHIP, [10_000.0, 0.0, 0.0]));
    raider.seen_s = Some(-10.0);
    game.npcs = vec![target, namesake, raider];
    let options = pilot_options(Some(vec![]), Some(pilot_policy("TargetPilot", 0.0, 3_600)));
    let (out, shots) = drill(&mut game, json!({"pilot": 42001, "max_shots": 3}), options.clone()).await;
    let out = out.unwrap();
    assert_eq!((&out["shots_fired"], &out["hits"]), (&json!(3), &json!(3)), "{out}");
    assert!(shots.iter().all(|shot| shot["target_ball_id"] == "p-target"), "{shots:?}");
    assert_eq!(game.npcs[1].hull, 1_000.0, "namesake player ship must not be hit");
    assert_eq!(game.npcs[2].hull, 1_000.0, "NPC ship beside target must not be hit");
    // After ending with the target still alive and in view, progress drops spars_with and marks breaks_off_from.
    let progress = options.progress.value();
    assert_eq!(progress.get("spars_with"), None, "{progress}");
    assert_eq!(progress["breaks_off_from"], "p-target", "{progress}");
}

#[tokio::test(start_paused = true)]
async fn a_pilot_drill_opens_fire_with_advisory_warnings_when_policy_or_lists_object_or_are_absent() {
    let good_policy = pilot_policy("TargetPilot", 0.0, 3_600);
    let bad_odds_policy = pilot_policy("TargetPilot", 0.50, 3_600);
    let unknown_pilot_policy = pilot_policy("SomeoneElse", 0.05, 3_600);
    let expired_policy = pilot_policy("TargetPilot", 0.0, -60);
    let friend_profile = gmind_mission::overlay::PilotProfile {
        name: "TargetPilot".into(),
        tier: gmind_mission::overlay::PilotThreatTier::Friend,
        cast_ability: Default::default(),
        parked_radius_m: None,
        hours_played: None,
        notes: String::new(),
    };
    let tribe_id = pilot_id("TargetPilot");
    let allowed = || pilot_options(Some(vec![]), Some(good_policy.clone()));
    let with_friend = || {
        let mut options = allowed();
        options.limits.pilot_profiles = vec![friend_profile];
        options
    };
    let nameless = || {
        let mut options = allowed();
        options.limits.self_character_id = None;
        options
    };
    let alone: Change = |_| {};
    let in_tribe: Change = |game| game.tribe = Some(vec!["TargetPilot"]);
    let without_us: Change = |game| (game.tribe, game.leaves_us_out) = (Some(vec!["Mate"]), true);
    let no_sheet: Change = |game| game.laid.unread = "get_character_sheet";

    // Advisory-only non-tribe cases still fire and log pilot_attack_advisory.
    let cases: Vec<(&str, u64, RunOptions, Change, &str, bool)> = vec![
        ("absent_never_attack", 42001, pilot_options(None, Some(good_policy.clone())), alone, "never_attack", false),
        ("listed", 42001, pilot_options(Some(vec![42001]), Some(good_policy.clone())), alone, "is on never_attack", false),
        ("friend_profile", 42001, with_friend(), alone, "friend", false),
        ("no_policy", 42001, pilot_options(Some(vec![]), None), alone, "no duel policy", true),
        ("unknown_in_policy", 42001, pilot_options(Some(vec![]), Some(unknown_pilot_policy)), alone, "aboard, not", false),
        ("bad_odds", 42001, pilot_options(Some(vec![]), Some(bad_odds_policy)), alone, "passes the policy gate", false),
        ("expired_policy", 42001, pilot_options(Some(vec![]), Some(expired_policy)), alone, "expired", false),
    ];

    for (case, pid, mut options, change, expected, expect_default_moves) in cases {
        let dir = tempfile::tempdir().unwrap();
        let log_path = dir.path().join("pilot.ndjson");
        let sink = gmind_mission::telemetry::LogSink::spawn(&log_path, "test").unwrap();
        options.log = Some(sink.clone());

        let mut game = range(&[]);
        game.npcs = vec![Npc::player("p-target", "TargetPilot", pid, add(SHIP, [0.0, 14_000.0, 0.0]))];
        change(&mut game);
        let step: gmind_mission::step::Step = serde_json::from_value(json!({"do": "kite_drill", "pilot": pid, "max_shots": 1})).unwrap();
        let out = game
            .share(async |mut link| execute_step(&mut link, &step, 0.0, &options).await)
            .await
            .unwrap_or_else(|err| panic!("{case}: ordered pilot attack must not refuse: {err:#}"));
        sink.flush();
        assert_eq!(out["shots_fired"], 1, "{case}: expected shot fired: {out}");

        let records: Vec<Value> = std::fs::read_to_string(&log_path)
            .unwrap()
            .lines()
            .filter_map(|line| serde_json::from_str(line).ok())
            .collect();
        let advisory = records
            .iter()
            .find(|r| r["name"] == "pilot_attack_advisory")
            .unwrap_or_else(|| panic!("{case}: missing pilot_attack_advisory in {records:?}"));
        let warnings_str = advisory["payload"]["warnings"].to_string();
        assert!(warnings_str.contains(expected), "{case}: got {warnings_str}, wanted {expected:?}");
        let opens = records
            .iter()
            .find(|r| r["name"] == "drill_opens")
            .unwrap_or_else(|| panic!("{case}: missing drill_opens in {records:?}"));
        assert_eq!(
            opens["payload"]["default_moves"],
            json!(expect_default_moves),
            "{case}: unexpected default_moves in {opens}"
        );
        if expect_default_moves {
            let moves_str = opens["payload"]["moves"].to_string();
            assert!(moves_str.contains("when hull < 40%: leave"), "{case}: {moves_str}");
        }
    }

    // Hard-refused live tribe protection cases: never fire on a live tribe member (with zero local
    // files) and fail closed when own character_id or list_tribe_members cannot be verified.
    for (case, pid, options, change, expected) in [
        ("tribe_member_no_local_file", tribe_id, RunOptions::default(), in_tribe, "member of our tribe"),
        ("tribe_without_us", 42001, allowed(), without_us, "leaves out the ship's own pilot"),
        ("own_pilot_unknown", 42001, nameless(), no_sheet, "own pilot is not known"),
    ] {
        let mut game = range(&[]);
        game.npcs = vec![Npc::player("p-target", "TargetPilot", pid, add(SHIP, [0.0, 14_000.0, 0.0]))];
        change(&mut game);
        let step: gmind_mission::step::Step = serde_json::from_value(json!({"do": "kite_drill", "pilot": pid, "max_shots": 1})).unwrap();
        let err = game
            .share(async |mut link| execute_step(&mut link, &step, 0.0, &options).await)
            .await
            .unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains(expected), "{case}: got {msg}, wanted {expected:?}");
        assert!(game.gun.as_ref().unwrap().shots.is_empty(), "{case}: must fire zero shots");
    }
}

#[tokio::test(start_paused = true)]
async fn a_pilot_who_changes_ship_or_is_replaced_gets_no_further_slug() {
    let change_ship: Change = |game| {
        if !game.gun.as_ref().unwrap().shots.is_empty() && game.npcs.len() == 1 {
            (game.npcs[0].pilot, game.npcs[0].pilot_id) = (None, None);
            game.npcs.push(Npc::player("p-new", "TargetPilot", 42001, add(SHIP, [0.0, 15_000.0, 0.0])));
        }
    };
    let replaced_in_seat: Change = |game| {
        if !game.gun.as_ref().unwrap().shots.is_empty() {
            (game.npcs[0].pilot, game.npcs[0].pilot_id) = (Some("Bystander"), Some(99999));
        }
    };
    for (case, change, expected) in [
        ("changed_ship", change_ship, "changed ship"),
        ("replaced_in_seat", replaced_in_seat, "no longer flown by pilot 42001"),
    ] {
        let mut game = range(&[]);
        game.gun.as_mut().unwrap().online_s = 0.0;
        game.npcs = vec![Npc::player("p-target", "TargetPilot", 42001, add(SHIP, [0.0, 14_000.0, 0.0]))];
        game.later = (1..200).map(|step| (f64::from(step) * 0.2, change)).collect();
        let options = pilot_options(Some(vec![]), Some(pilot_policy("TargetPilot", 0.0, 3_600)));
        let (out, shots) = drill(&mut game, json!({"pilot": 42001, "max_shots": 5}), options).await;
        let out = out.unwrap();
        assert_eq!((shots.len(), game.gun.as_ref().unwrap().shots.len()), (1, 1), "{case}: {out}");
        assert!(out["ended"].as_str().unwrap().contains(expected), "{case}: {out}");
    }
}

#[tokio::test(start_paused = true)]
async fn an_unarmed_pilot_drill_with_a_friend_flies_moves_and_break_off_without_touching_any_gun() {
    let friend_id = gmind_testgame::leap_game::pilot_id("Mate");
    let stats = json!({"sections": [{"stats": [{"label": "Mass", "value": 1_750_000.0}, {"label": "Inertia Modifier", "value": 2.1}]}]});
    // No never_attack, no duel_policy, target is in our tribe and a friend profile, gun is offline and empty.
    let friend_profile = gmind_mission::overlay::PilotProfile {
        name: "Mate".into(),
        tier: gmind_mission::overlay::PilotThreatTier::Friend,
        cast_ability: Default::default(),
        parked_radius_m: None,
        hours_played: None,
        notes: String::new(),
    };
    for (case, fields, expects_break_off) in [
        ("shots", json!({"pilot": friend_id, "unarmed": true, "max_shots": 2}), false),
        (
            "break_off",
            json!({"pilot": friend_id, "unarmed": true, "max_shots": 6, "moves": ["when time > 3 s: leave", "otherwise: hold"]}),
            true,
        ),
    ] {
        let mut game = range(&[]);
        game.gun.as_mut().unwrap().loaded = 0;
        game.tribe = Some(vec!["Mate"]);
        game.flyer = gmind_mission::exec::combat::helm::flyer(&stats, game.leap_mps);
        game.npcs = vec![Npc::player("p-mate", "Mate", friend_id, add(SHIP, [0.0, 14_000.0, 0.0]))];
        let options = RunOptions::by(LocalOverlay { pilot_profiles: vec![friend_profile.clone()], ..Default::default() });
        let mut step = json!({"do": "kite_drill", "offline_after": true});
        step.as_object_mut().unwrap().extend(fields.as_object().unwrap().clone());
        let step: gmind_mission::step::Step = serde_json::from_value(step).unwrap();
        let out = game.share(async |mut link| execute_step(&mut link, &step, 0.0, &options).await).await.unwrap();
        assert_eq!(out["unarmed"], true, "{case}: {out}");
        assert_eq!(game.npcs[0].hull, 1_000.0, "{case}: friend took damage");
        for cmd in ["fire_weapon", "set_module_online", "load_charge", "aim_weapon"] {
            assert_eq!(game.calls.get(cmd), None, "{case}: called {cmd}");
        }
        let progress = options.progress.value();
        assert_eq!(progress.get("spars_with"), None, "{case}: {progress}");
        if expects_break_off {
            assert_eq!(progress["breaks_off_from"], "p-mate", "{case}: {progress}");
            assert!(out["ended"].as_str().unwrap().starts_with(BROKE_OFF), "{case}: {out}");
        }
    }
}

#[tokio::test(start_paused = true)]
async fn an_unarmed_pilot_drill_is_flown_against_nobody_but_friends_and_the_tribe() {
    // A stranger beside the ship or one who comes later, and one of the tribe while the game tells nothing of it.
    fn beside(name: &'static str, pilot_id: u64) -> Npc {
        Npc::player("p-1", name, pilot_id, add(SHIP, [0.0, 14_000.0, 0.0]))
    }
    let comes: Change = |game| game.npcs = vec![beside("Stranger", 42001)];
    let mate = beside("Mate", pilot_id("Mate"));
    for (case, npcs, later, leaves_us_out) in [
        ("beside", vec![beside("Stranger", 42001)], vec![], false),
        ("later", vec![], vec![(3.0, comes)], false),
        ("untold tribe", vec![mate], vec![], true),
    ] {
        let mut game = range(&[]);
        let target = npcs.first().map_or(42001, |npc: &Npc| npc.pilot_id.unwrap());
        (game.npcs, game.later, game.tribe, game.leaves_us_out) = (npcs, later, Some(vec!["Mate"]), leaves_us_out);
        let step: gmind_mission::step::Step = serde_json::from_value(json!({
            "do": "kite_drill", "pilot": target, "unarmed": true, "max_shots": 2, "watch_s": 10
        }))
        .unwrap();
        let options = pilot_options(None, None);
        let out = game.share(async |mut link| execute_step(&mut link, &step, 0.0, &options).await).await;
        let why = out.map_or_else(|err| format!("{err:#}"), |out| out["ended"].as_str().unwrap().to_owned());
        assert!(why.contains("is not known as a friend or member of our tribe"), "{case}: {why}");
        assert_eq!(options.progress.value().get("spars_with"), None, "{case}");
        assert_eq!(game.calls.get("set_flight_input"), None, "{case}");
    }
}

#[tokio::test(start_paused = true)]
async fn shoot_back_refuses_a_pilot_on_never_attack() {
    let mut game = range(&[]);
    game.gun.as_mut().unwrap().online_s = 0.0;
    game.npcs = vec![Npc::player("p-1", "Protected", 42001, add(SHIP, [0.0, 14_000.0, 0.0]))];
    let options = RunOptions::by(LocalOverlay { never_attack: Some(vec![42001]), ..Default::default() });
    let err = shoot_back(&mut game, &json!(RAILGUN_ID), "p-1", None, 250.0, &options).await.unwrap_err().to_string();
    assert!(err.contains("never_attack"), "{err}");
    assert!(game.gun.unwrap().shots.is_empty());
    assert_eq!(game.calls.get("fire_weapon"), None);
    assert_eq!(game.calls.get("load_charge"), None);
}

#[tokio::test(start_paused = true)]
async fn a_pilot_drill_refuses_on_tribe_list_error_and_protects_live_tribe_members_across_paths() {
    let tribe_id = gmind_testgame::leap_game::pilot_id("TargetPilot");

    let mut game = range(&[]);
    game.tribe = Some(vec!["TargetPilot"]);
    game.npcs = vec![Npc::player("p-target", "TargetPilot", tribe_id, add(SHIP, [0.0, 14_000.0, 0.0]))];
    let mut options = pilot_options(Some(vec![]), Some(pilot_policy("TargetPilot", 0.0, 3_600)));
    options.limits.avoid_pilots = vec!["TargetPilot".into()];
    options.limits.pilot_profiles = vec![gmind_mission::overlay::PilotProfile {
        name: "TargetPilot".into(),
        tier: gmind_mission::overlay::PilotThreatTier::Hunter,
        cast_ability: Default::default(),
        parked_radius_m: None,
        hours_played: None,
        notes: String::new(),
    }];

    // A transient list_tribe_members failure must not cache an empty tribe, and ordered attacks fail closed.
    game.laid.unread = "list_tribe_members";
    let _ = gmind_mission::safety::read_safety_snapshot(&mut game, &options.limits).await.unwrap();
    assert!(game.kept().unwrap().tribe.is_none(), "failed list_tribe_members must not be cached as empty");
    let step: gmind_mission::step::Step = serde_json::from_value(json!({"do": "kite_drill", "pilot": tribe_id, "max_shots": 1})).unwrap();
    let err = game.share(async |mut link| execute_step(&mut link, &step, 0.0, &options).await).await.unwrap_err();
    assert!(format!("{err:#}").contains("could not list tribe members"), "{err:#}");
    assert!(game.kept().unwrap().tribe.is_none(), "failed list_tribe_members in preflight must not be cached as empty");

    // Once list_tribe_members works again, the live tribe member is hard-refused even when avoid_pilots and a hunter profile name them.
    game.laid.unread = "";
    let err = game.share(async |mut link| execute_step(&mut link, &step, 0.0, &options).await).await.unwrap_err();
    assert!(format!("{err:#}").contains("member of our tribe"), "{err:#}");
    assert!(game.gun.as_ref().unwrap().shots.is_empty(), "must never fire on a live tribe member");

    // A newly joined tribe member added after an earlier cached list_tribe_members is immediately protected
    // across ordered pilot attack, hunt_players, and shoot_back with zero local overlay or never_attack entries.
    let newcomer_id = pilot_id("NewMember");
    let mut game_join = range(&[]);
    game_join.tribe = Some(vec!["ExistingMate"]);
    let mut newbie = Npc::player("p-newbie", "NewMember", newcomer_id, add(SHIP, [0.0, 14_000.0, 0.0]));
    newbie.velocity = [40.0, 0.0, 0.0];
    game_join.npcs = vec![newbie];
    let bare_opts = RunOptions::by(LocalOverlay { never_attack: Some(vec![]), ..LocalOverlay::default() });
    let _ = gmind_mission::safety::read_safety_snapshot(&mut game_join, &bare_opts.limits).await.unwrap();
    // NewMember now joins the tribe while the earlier cache is still fresh (< 60 s old).
    game_join.tribe = Some(vec!["ExistingMate", "NewMember"]);
    let ordered_newbie: gmind_mission::step::Step = serde_json::from_value(json!({"do": "kite_drill", "pilot": newcomer_id, "max_shots": 1})).unwrap();
    let err = game_join.share(async |mut link| execute_step(&mut link, &ordered_newbie, 0.0, &bare_opts).await).await.unwrap_err();
    assert!(format!("{err:#}").contains("member of our tribe"), "ordered attack must refresh tribe and refuse newcomer: {err:#}");

    let hunt_newbie: gmind_mission::step::Step = serde_json::from_value(json!({"do": "kite_drill", "hunt_players": true, "watch_s": 5.0, "max_shots": 1})).unwrap();
    let out = game_join.share(async |mut link| execute_step(&mut link, &hunt_newbie, 0.0, &bare_opts).await).await.unwrap();
    assert_eq!(out["shots_fired"], json!(0), "hunt_players must refresh tribe and skip newcomer: {out}");

    // Aimed fire-back (shoot_back) also refreshes once stale (> 60 s) and refuses a live tribe member with no local never_attack.
    game_join.pass(61.0).await;
    game_join.gun.as_mut().unwrap().online_s = 0.0;
    let err = shoot_back(&mut game_join, &json!(RAILGUN_ID), "p-newbie", None, 250.0, &bare_opts).await.unwrap_err();
    assert!(format!("{err:#}").contains("member of our tribe"), "shoot_back must refuse live tribe member: {err:#}");
    assert!(game_join.gun.as_ref().unwrap().shots.is_empty());
}

#[tokio::test(start_paused = true)]
async fn a_hunt_loots_its_kill_as_the_setting_says_unless_its_step_says_otherwise() {
    use gmind_spec::kills::LootKills;
    let on = LootKills::default();
    for (case, set, asks, looted, why) in [
        ("by default", on, None, true, ""),
        ("setting off", LootKills { on: false, ..on }, None, false, ""),
        ("too far", LootKills { within_m: 5_000.0, ..on }, None, false, "beyond the 5 km of `loot_kills`"),
        ("the step asks", LootKills { on: false, ..on }, Some(true), true, ""),
    ] {
        let mut step = json!({
            "do": "kite_drill", "hunt_players": true, "watch_s": 5.0, "max_shots": 6, "max_kills": 1, "hunt": {"pilot_hours": {"42001": 35.0}}
        });
        if let Some(asks) = asks {
            step["loot_kills"] = json!(asks);
        }
        let step: gmind_mission::step::Step = serde_json::from_value(step).unwrap();
        let mut game = range(&[]);
        let mut target = Npc::player("p-1", "TargetPilot", 42001, add(SHIP, [0.0, 14_000.0, 0.0]));
        (target.velocity, target.hull) = ([40.0, 0.0, 0.0], 250.0);
        game.npcs = vec![target];
        let options = RunOptions::by(LocalOverlay { loot_kills: set, never_attack: Some(vec![]), ..LocalOverlay::default() });
        let out = game.share(async |mut link| execute_step(&mut link, &step, 0.0, &options).await).await.unwrap();
        assert_eq!(out["kills"], 1, "{case}: {out}");
        assert_eq!(game.looted, if looted { vec!["wreck-of-p-1"] } else { vec![] }, "{case}: {out}");
        let left = out["left"][0]["why"].as_str().unwrap_or_default();
        assert!(left.contains(why), "{case}: {out}");
    }
}

#[tokio::test(start_paused = true)]
async fn hunt_players_enforces_standing_rule_and_engages_flying_solo_target_with_or_without_duel_table() {
    use gmind_mission::lint::{LintOptions, Severity, lint_mission};
    use gmind_mission::mission::parse_mission_doc_str;

    // 1. JSON round-trip, strict lint, and attack_player warning check.
    let src = r#"{"name": "Auto Hunt", "steps": [{"do": "kite_drill", "hunt_players": true, "min_hours": 20.0, "watch_s": 15.0, "max_shots": 1}]}"#;
    let doc = parse_mission_doc_str(src).unwrap();
    let lint = lint_mission(&doc, LintOptions { strict: true });
    assert!(lint.diagnostics.iter().all(|d| d.severity != Severity::Error), "{:?}", lint.diagnostics);
    assert!(lint.diagnostics.iter().any(|d| d.code == "elevated_action"));
    let reparsed = parse_mission_doc_str(&serde_json::to_string(&doc).unwrap()).unwrap();
    assert_eq!(doc.steps, reparsed.steps);

    let step: gmind_mission::step::Step = serde_json::from_value(json!({
        "do": "kite_drill",
        "hunt_players": true,
        "min_hours": 20.0,
        "watch_s": 5.0,
        "max_shots": 1
    }))
    .unwrap();

    let flying_target_at = |id: &'static str, name: &'static str, pid: u64, dist_m: f64| {
        let mut npc = Npc::player(id, name, pid, add(SHIP, [0.0, dist_m, 0.0]));
        npc.velocity = [40.0, 0.0, 0.0];
        npc
    };
    let flying_target = |id: &'static str, name: &'static str, pid: u64| flying_target_at(id, name, pid, 14_000.0);
    let make_opts = |hours: Option<f64>, never: Option<Vec<u64>>, policy: Option<Arc<gmind_mission::duel::DuelPolicy>>, avoid_sys: Vec<u64>| {
        let mut overlay = LocalOverlay {
            never_attack: never,
            avoid_systems: avoid_sys,
            ..LocalOverlay::default()
        };
        if let Some(h) = hours {
            overlay.pilot_hours.insert("42001".into(), h);
        }
        let mut opts = RunOptions::by(overlay);
        opts.limits.duel_policy = policy;
        opts.limits.self_character_id = Some(OUR_PILOT);
        opts
    };
    let good_policy = pilot_policy("TargetPilot", 0.0, 3_600);
    let bad_policy = pilot_policy("TargetPilot", 0.50, 3_600);

    // 2. Skip cases: < 20 h, unknown hours, missing never_attack, on never_attack, avoid_systems, not alone, parked, out of reach, bad odds.
    let skip_cases: Vec<(&str, Vec<Npc>, RunOptions)> = vec![
        ("under_20h", vec![flying_target("p-1", "TargetPilot", 42001)], make_opts(Some(19.5), Some(vec![]), None, vec![])),
        ("unknown_hours", vec![flying_target("p-1", "TargetPilot", 42001)], make_opts(None, Some(vec![]), None, vec![])),
        ("missing_never_attack", vec![flying_target("p-1", "TargetPilot", 42001)], make_opts(Some(40.0), None, None, vec![])),
        ("never_attack", vec![flying_target("p-1", "TargetPilot", 42001)], make_opts(Some(40.0), Some(vec![42001]), None, vec![])),
        ("avoid_system", vec![flying_target("p-1", "TargetPilot", 42001)], make_opts(Some(40.0), Some(vec![]), None, vec![30_000_001])),
        (
            "not_alone",
            vec![
                flying_target_at("p-1", "TargetPilot", 42001, 60_000.0),
                flying_target_at("p-2", "Wingman", 42002, 65_000.0),
            ],
            make_opts(Some(40.0), Some(vec![]), None, vec![]),
        ),
        (
            "parked",
            vec![Npc::player("p-1", "TargetPilot", 42001, add(SHIP, [0.0, 14_000.0, 0.0]))],
            make_opts(Some(40.0), Some(vec![]), None, vec![]),
        ),
        (
            "out_of_reach",
            vec![flying_target_at("p-1", "TargetPilot", 42001, 200_000.0)],
            make_opts(Some(40.0), Some(vec![]), None, vec![]),
        ),
        (
            "bad_odds",
            vec![flying_target_at("p-1", "TargetPilot", 42001, 60_000.0)],
            make_opts(Some(40.0), Some(vec![]), Some(bad_policy), vec![]),
        ),
    ];
    for (case, npcs, opts) in skip_cases {
        let mut game = range(&[]);
        game.npcs = npcs;
        let out = game.share(async |mut link| execute_step(&mut link, &step, 0.0, &opts).await).await.unwrap();
        assert_eq!(out["shots_fired"], 0, "{case}: must not shoot: {out}");
        assert!(out["picked"].is_null(), "{case}: must not pick: {out}");
        assert!(
            out["why"].as_str().is_some_and(|w| !w.trim().is_empty()),
            "{case}: must explain why nobody was picked: {out}"
        );
        assert!(
            out["skips"].as_array().is_some_and(|s| !s.is_empty()),
            "{case}: must list skip reasons: {out}"
        );
    }

    // 2d. Order carrying hunt { pilot_hours, creche_systems, never_attack } works with an empty local overlay
    // (zero setup on the target PC), still unions with the owner's local overlay never_attack, and honors
    // order-carried creche_systems.
    {
        let order_step: gmind_mission::step::Step = serde_json::from_value(json!({
            "do": "kite_drill",
            "hunt_players": true,
            "min_hours": 20.0,
            "watch_s": 5.0,
            "max_shots": 1,
            "hunt": {
                "pilot_hours": {"42001": 35.0},
                "creche_systems": [30_000_099],
                "never_attack": [42009]
            }
        }))
        .unwrap();

        // Empty overlay + no duel table -> order-carried roster lets it open fire immediately.
        let mut game = range(&[]);
        game.npcs = vec![flying_target("p-1", "TargetPilot", 42001)];
        let empty_opts = RunOptions::by(LocalOverlay::default());
        let out = game.share(async |mut link| execute_step(&mut link, &order_step, 0.0, &empty_opts).await).await.unwrap();
        assert_eq!(out["shots_fired"], 1, "zero-setup order must fire: {out}");

        // Owner's own overlay never_attack still protects even when the order's hunt.never_attack does not list them.
        let mut game = range(&[]);
        game.npcs = vec![flying_target("p-1", "TargetPilot", 42001)];
        let owner_protects = make_opts(None, Some(vec![42001]), None, vec![]);
        let out = game.share(async |mut link| execute_step(&mut link, &order_step, 0.0, &owner_protects).await).await.unwrap();
        assert_eq!(out["shots_fired"], 0, "owner never_attack must still protect: {out}");
        assert!(out["why"].as_str().unwrap_or("").contains("never_attack"), "{out}");

        // Legacy creche_systems in both overlay.toml and hunt.creche_systems are accepted for
        // backward compatibility and ignored (no system-wide or nearby-Creche exclusion), while
        // baby protection (never_attack, min_hours, parked) still applies in that system.
        let creche_order: gmind_mission::step::Step = serde_json::from_value(json!({
            "do": "kite_drill",
            "hunt_players": true,
            "min_hours": 20.0,
            "watch_s": 5.0,
            "max_shots": 1,
            "hunt": {
                "pilot_hours": {"42001": 35.0, "42002": 1.0},
                "creche_systems": [30_000_001],
                "never_attack": [42003]
            }
        }))
        .unwrap();
        let creche_overlay = LocalOverlay {
            creche_systems: vec![30_000_001],
            ..LocalOverlay::default()
        };
        let creche_opts = RunOptions::by(creche_overlay);

        // Veteran in a Creche system: engages without running a nearby-Creche list_nearby gate.
        let mut game = range(&[]);
        game.npcs = vec![flying_target("p-1", "TargetPilot", 42001)];
        let out = game.share(async |mut link| execute_step(&mut link, &creche_order, 0.0, &creche_opts).await).await.unwrap();
        assert_eq!(out["shots_fired"], 1, "creche_systems must not exclude a qualifying veteran: {out}");
        assert!(
            !game.calls.contains_key("list_nearby"),
            "hunt_players must not block on nearby Creche structures: {:?}",
            game.calls
        );

        // New player (< min_hours) and protected pilot (never_attack) remain protected in that same Creche system.
        let mut game = range(&[]);
        game.npcs = vec![flying_target("p-new", "NewPilot", 42002)];
        let out = game.share(async |mut link| execute_step(&mut link, &creche_order, 0.0, &creche_opts).await).await.unwrap();
        assert_eq!(out["shots_fired"], 0, "new player under min_hours must stay protected in Creche system: {out}");

        let mut game = range(&[]);
        game.npcs = vec![flying_target("p-prot", "ProtectedPilot", 42003)];
        let out = game.share(async |mut link| execute_step(&mut link, &creche_order, 0.0, &creche_opts).await).await.unwrap();
        assert_eq!(out["shots_fired"], 0, "never_attack pilot must stay protected in Creche system: {out}");
    }

    // 2b. Damaged ship (hull_frac <= 0.40) without a duel policy must skip rather than arming and retreating.
    {
        let mut game = range(&[]);
        game.ship.hull_damage = 1_400.0;
        game.npcs = vec![flying_target_at("p-1", "TargetPilot", 42001, 40_000.0)];
        let opts = make_opts(Some(40.0), Some(vec![]), None, vec![]);
        let out = game.share(async |mut link| execute_step(&mut link, &step, 1_400.0, &opts).await).await.unwrap();
        assert_eq!(out["shots_fired"], 0, "low_hull: must not shoot: {out}");
        assert!(out["picked"].is_null(), "low_hull: must not pick: {out}");
    }

    // 2c. Standalone run with self_character_id = None still fetches character_id and protects tribe members.
    {
        let mut game = range(&[]);
        game.tribe = Some(vec!["Ally"]);
        let mut ally = Npc::player("p-ally", "Ally", pilot_id("Ally"), add(SHIP, [0.0, 14_000.0, 0.0]));
        ally.velocity = [40.0, 0.0, 0.0];
        game.npcs = vec![ally];
        let mut opts = make_opts(Some(40.0), Some(vec![]), None, vec![]);
        Arc::make_mut(&mut opts.overlay).pilot_hours.insert(pilot_id("Ally").to_string(), 40.0);
        opts.limits.self_character_id = None;
        let out = game.share(async |mut link| execute_step(&mut link, &step, 0.0, &opts).await).await.unwrap();
        assert_eq!(out["shots_fired"], 0, "tribe_with_unset_self_id: must not shoot tribe member: {out}");
        assert!(out["picked"].is_null(), "tribe_with_unset_self_id: must not pick tribe member: {out}");
    }

    // 3. Qualifying flying solo target (>= 20 h, alone even beside our tribe wingman): fires WITH good table AND WITHOUT any table.
    for (case, policy) in [("with_table", Some(good_policy)), ("without_table", None)] {
        let mut game = range(&[]);
        game.tribe = Some(vec!["Ally"]);
        let ally = Npc::player("p-ally", "Ally", pilot_id("Ally"), add(SHIP, [0.0, -5_000.0, 0.0]));
        game.npcs = vec![flying_target("p-1", "TargetPilot", 42001), ally];
        let opts = make_opts(Some(25.0), Some(vec![]), policy, vec![]);
        let out = game.share(async |mut link| execute_step(&mut link, &step, 0.0, &opts).await).await.unwrap();
        assert_eq!(out["shots_fired"], 1, "{case}: expected shot fired: {out}");
    }

    // 4. Default min_hours is 0 (off): omitting min_hours fires on a flying pilot even with unknown hours.
    {
        let no_hour_step: gmind_mission::step::Step = serde_json::from_value(json!({
            "do": "kite_drill",
            "hunt_players": true,
            "watch_s": 5.0,
            "max_shots": 1
        }))
        .unwrap();
        let mut game = range(&[]);
        game.npcs = vec![flying_target("p-1", "TargetPilot", 42001)];
        let opts = make_opts(None, Some(vec![]), None, vec![]);
        let out = game.share(async |mut link| execute_step(&mut link, &no_hour_step, 0.0, &opts).await).await.unwrap();
        assert_eq!(out["shots_fired"], 1, "default min_hours=0 must not skip unknown hours: {out}");
    }
}

#[tokio::test(start_paused = true)]
async fn kite_drill_max_death_chance_raises_group_fire_limit_up_to_one_and_rejects_above() {
    use gmind_mission::lint::{LintOptions, Severity, lint_mission};
    use gmind_mission::mission::parse_mission_doc_str;

    // 1. JSON round-trip and lint validation (accepts <= 1.0, rejects > 1.0 and < 0.0).
    let src = r#"{"name": "Risk Drill", "steps": [{"do": "kite_drill", "max_death_chance": 1.0, "max_shots": 1}]}"#;
    let doc = parse_mission_doc_str(src).unwrap();
    let report = lint_mission(&doc, LintOptions { strict: true });
    assert!(report.diagnostics.iter().all(|d| d.severity != Severity::Error), "{:?}", report.diagnostics);
    let reparsed = parse_mission_doc_str(&serde_json::to_string(&doc).unwrap()).unwrap();
    assert_eq!(doc.steps, reparsed.steps);

    let bad_doc = parse_mission_doc_str(
        r#"{"name": "Too Risky", "steps": [{"do": "kite_drill", "max_death_chance": 1.1, "max_shots": 1}]}"#,
    )
    .unwrap();
    let bad_lint = lint_mission(&bad_doc, LintOptions { strict: false });
    assert!(
        bad_lint.diagnostics.iter().any(|d| d.severity == Severity::Error && d.code == "kite_drill_risk"),
        "{:?}",
        bad_lint.diagnostics
    );

    // 2. Overlay and step max_death_chance = 1.0 turn off group_fire and stronger leaves; > 1.0 refused.
    let ov: LocalOverlay = toml::from_str("max_death_chance = 1.0\n").unwrap();
    assert_eq!(ov.tighten_limits(SafetyLimits::default()).max_death_chance, 1.0);
    let bad_step: gmind_mission::step::Step = serde_json::from_value(json!({
        "do": "kite_drill",
        "max_death_chance": 1.1,
        "max_shots": 1
    }))
    .unwrap();
    let mut dummy = range(&[]);
    let err = execute_step(&mut dummy, &bad_step, 0.0, &RunOptions::default()).await.unwrap_err();
    assert!(err.to_string().contains("max_death_chance"), "{err:#}");

    let mut arms = gmind_mission::group_fire::Arms::default();
    let probe_dist_m = [8_000.0, 6_000.0, 4_000.0, 2_000.0]
        .into_iter()
        .find(|&d| {
            let bystander = gmind_mission::safety::NearbyShipSummary {
                ball_id: "p-bystander".into(),
                name: "Bystander".into(),
                type_name: "Maul".into(),
                distance_m: d,
                npc: false,
                ..Default::default()
            };
            let exp = gmind_mission::group_fire::Exposure::new(&[bystander], &arms, 1_500.0, 4_000.0);
            exp.death_chance > 0.10
        })
        .unwrap_or_else(|| {
            arms = serde_json::from_str(
                r#"{"Cutting Laser": {"reach_m": 12000, "shots": 1, "damage": 400, "every_s": 1.0, "ramp": 1.0}}"#,
            )
            .unwrap_or_default();
            6_000.0
        });
    let bystander = gmind_mission::safety::NearbyShipSummary {
        ball_id: "p-bystander".into(),
        name: "Bystander".into(),
        type_name: "Maul".into(),
        distance_m: probe_dist_m,
        npc: false,
        ..Default::default()
    };
    let default_exp = gmind_mission::group_fire::Exposure::new(std::slice::from_ref(&bystander), &arms, 1_500.0, 4_000.0);
    let disabled_exp = default_exp.clone().with_max_death_chance(1.0);
    assert!(default_exp.must_leave(), "default 0.10 limit must leave");
    assert!(!disabled_exp.must_leave(), "max_death_chance=1.0 must disable group_fire leave");

    // Stronger::among is also silenced when max_death_chance = 1.0.
    let stronger_policy = Arc::new(
        gmind_mission::duel::DuelPolicy::from_json_str(
            &json!({
                "schema": "ghost.duel_policy.v1",
                "valid_until_utc": format!("unix:{}", (now_ms() / 1_000) + 3_600),
                "ships": {"Assembly": {"pilot": "Bystander", "loss_as_flown": 0.50}}
            })
            .to_string(),
        )
        .unwrap(),
    );
    let mut stronger_limits = SafetyLimits {
        duel_policy: Some(stronger_policy),
        ..SafetyLimits::default()
    };
    let mut named_bystander = bystander.clone();
    named_bystander.ship_name = "Assembly".into();
    assert!(!gmind_mission::group_fire::Stronger::among(&[named_bystander.clone()], &stronger_limits).is_empty());
    stronger_limits.max_death_chance = 1.0;
    assert!(gmind_mission::group_fire::Stronger::among(&[named_bystander], &stronger_limits).is_empty());

    // 3. End-to-end kite_drill with bystander: default limit aborts, max_death_chance=1.0 fires.
    let mut base_opts = RunOptions::default();
    base_opts.limits.arms = Arc::new(arms);
    let make_bystander = || Npc::player("p-bystander", "Bystander", 42099, add(SHIP, [0.0, -probe_dist_m, 0.0]));

    let default_step: gmind_mission::step::Step = serde_json::from_value(json!({
        "do": "kite_drill",
        "max_shots": 1
    }))
    .unwrap();
    let mut game_default = range(&[[0.0, 14_000.0, 0.0]]);
    game_default.ship.hull_damage = 600.0;
    game_default.npcs.push(make_bystander());
    let err = game_default
        .share(async |mut link| execute_step(&mut link, &default_step, 600.0, &base_opts).await)
        .await
        .unwrap_err();
    assert!(err.to_string().contains("aborted"), "default 0.10 limit should abort: {err:#}");

    let raised_step: gmind_mission::step::Step = serde_json::from_value(json!({
        "do": "kite_drill",
        "max_death_chance": 1.0,
        "max_shots": 1
    }))
    .unwrap();
    let mut game_raised = range(&[[0.0, 14_000.0, 0.0]]);
    game_raised.ship.hull_damage = 600.0;
    game_raised.npcs.push(make_bystander());
    let out = game_raised
        .share(async |mut link| execute_step(&mut link, &raised_step, 600.0, &base_opts).await)
        .await
        .unwrap();
    assert_eq!(out["shots_fired"], 1, "max_death_chance=1.0 must let the drill fire: {out}");

    // 4. Pilot drill ending normally (max_shots) with max_death_chance=1.0 or when_attacked=fight
    // must NOT synthesize breaks_off_from (which otherwise triggers a fake Hit escape).
    for (case, step_mdc, when_attacked) in [
        ("max_death_chance_one", Some(1.0), gmind_mission::duel::WhenAttacked::Leave),
        ("when_attacked_fight", None, gmind_mission::duel::WhenAttacked::Fight),
    ] {
        let mut game = range(&[]);
        game.npcs = vec![Npc::player("p-target", "TargetPilot", 42001, add(SHIP, [0.0, 14_000.0, 0.0]))];
        let mut opts = pilot_options(Some(vec![]), Some(pilot_policy("TargetPilot", 0.0, 3_600)));
        Arc::make_mut(&mut opts.overlay).when_attacked = when_attacked;
        let mut fields = json!({"pilot": 42001, "max_shots": 1});
        if let Some(mdc) = step_mdc {
            fields["max_death_chance"] = json!(mdc);
        }
        let (out, _) = drill(&mut game, fields, opts.clone()).await;
        assert_eq!(out.unwrap()["shots_fired"], 1, "{case}");
        assert!(
            opts.progress.value().get("breaks_off_from").is_none(),
            "{case}: must not synthesize fake breaks_off_from Hit escape: {}",
            opts.progress.value()
        );
    }
}

#[tokio::test(start_paused = true)]
async fn a_pilot_drill_that_fails_after_preflight_does_not_leak_spars_with() {
    for (case, fields, shared) in [
        ("missing_weapon", json!({"pilot": 42001, "weapon": "Plasma Lance", "max_shots": 2}), true),
        ("no_helm_link", json!({"pilot": 42001, "moves": ["otherwise: hold"], "max_shots": 2}), false),
    ] {
        let mut game = range(&[]);
        game.npcs = vec![Npc::player("p-target", "TargetPilot", 42001, add(SHIP, [0.0, 14_000.0, 0.0]))];
        let options = pilot_options(Some(vec![]), Some(pilot_policy("TargetPilot", 0.0, 3_600)));
        let mut step = json!({"do": "kite_drill"});
        step.as_object_mut().unwrap().extend(fields.as_object().unwrap().clone());
        let step: gmind_mission::step::Step = serde_json::from_value(step).unwrap();
        let err = if shared {
            game.share(async |mut link| execute_step(&mut link, &step, 0.0, &options).await).await
        } else {
            execute_step(&mut game, &step, 0.0, &options).await
        };
        assert!(err.is_err(), "{case}: expected early error");
        assert_eq!(options.progress.value().get("spars_with"), None, "{case}: leaked spars_with: {}", options.progress.value());
    }
}

#[tokio::test(start_paused = true)]
async fn a_pilot_drill_leaves_the_new_ship_on_ship_change_and_leaves_the_ship_when_exit_list_fails() {
    // Case A: pilot changes from p-target to p-new and p-target despawns; breaks_off_from must name p-new.
    let swap_and_despawn: Change = |game| {
        if !game.gun.as_ref().unwrap().shots.is_empty() && game.npcs.iter().any(|n| n.id == "p-target") {
            game.npcs.clear();
            game.npcs.push(Npc::player("p-new", "TargetPilot", 42001, add(SHIP, [0.0, 15_000.0, 0.0])));
        }
    };
    let mut game = range(&[]);
    game.gun.as_mut().unwrap().online_s = 0.0;
    game.npcs = vec![Npc::player("p-target", "TargetPilot", 42001, add(SHIP, [0.0, 14_000.0, 0.0]))];
    game.later = (1..200).map(|step| (f64::from(step) * 0.2, swap_and_despawn)).collect();
    let options = pilot_options(Some(vec![]), Some(pilot_policy("TargetPilot", 0.0, 3_600)));
    let (out, _) = drill(&mut game, json!({"pilot": 42001, "max_shots": 5}), options.clone()).await;
    assert!(out.unwrap()["ended"].as_str().unwrap().contains("changed ship"));
    assert_eq!(options.progress.value()["breaks_off_from"], "p-new", "{}", options.progress.value());

    // Case B: list_ships fails on the exit check; breaks_off_from must still be set.
    let fail_exit_list: Change = |game| {
        if !game.gun.as_ref().unwrap().shots.is_empty()
            && game.time_s >= game.gun.as_ref().unwrap().shots[0].0 + 2.5
        {
            game.laid.unread = "list_ships";
        }
    };
    let mut game = range(&[]);
    game.gun.as_mut().unwrap().online_s = 0.0;
    game.npcs = vec![Npc::player("p-target", "TargetPilot", 42001, add(SHIP, [0.0, 14_000.0, 0.0]))];
    game.later = (1..200).map(|step| (f64::from(step) * 0.2, fail_exit_list)).collect();
    let options = pilot_options(Some(vec![]), Some(pilot_policy("TargetPilot", 0.0, 3_600)));
    let (out, _) = drill(&mut game, json!({"pilot": 42001, "max_shots": 1}), options.clone()).await;
    assert!(out.is_ok(), "{out:?}");
    assert_eq!(game.laid.unread, "list_ships", "exit list_ships error should have fired");
    assert_eq!(options.progress.value()["breaks_off_from"], "p-target", "{}", options.progress.value());
}

#[tokio::test(start_paused = true)]
async fn a_pilot_drill_holds_fire_on_a_brief_missing_target_or_pilot_id_and_ends_after_5_s() {
    // Case 1: target briefly drops pilot_id (untold) for 1.5 s after shot 1, then returns; holds fire and finishes.
    let brief_untold: Change = |game| {
        let Some(&(first_s, ..)) = game.gun.as_ref().unwrap().shots.first() else { return };
        game.untold = (game.time_s >= first_s + 0.1 && game.time_s < first_s + 1.6).then_some("p-target");
    };
    let mut game = range(&[]);
    game.gun.as_mut().unwrap().online_s = 0.0;
    game.npcs = vec![Npc::player("p-target", "TargetPilot", 42001, add(SHIP, [0.0, 14_000.0, 0.0]))];
    game.later = (1..400).map(|step| (f64::from(step) * 0.1, brief_untold)).collect();
    let options = pilot_options(Some(vec![]), Some(pilot_policy("TargetPilot", 0.0, 3_600)));
    let (out, _) = drill(&mut game, json!({"pilot": 42001, "max_shots": 2}), options).await;
    let out = out.unwrap();
    let fired = fired_s(&game.gun);
    assert_eq!((&out["shots_fired"], &out["hits"]), (&json!(2), &json!(2)), "{out}");
    assert!(fired[1] >= fired[0] + 1.6, "must not fire while pilot_id is untold: {fired:?}");

    // Case 2: target briefly leaves list_ships for 1.5 s after shot 1, then returns; holds fire and finishes.
    let brief_missing: Change = |game| {
        let Some(&(first_s, ..)) = game.gun.as_ref().unwrap().shots.first() else { return };
        let absent = game.time_s >= first_s + 0.1 && game.time_s < first_s + 1.6;
        if absent {
            game.npcs.clear();
        } else if game.npcs.is_empty() {
            game.npcs.push(Npc::player("p-target", "TargetPilot", 42001, add(SHIP, [0.0, 14_000.0, 0.0])));
        }
    };
    let mut game = range(&[]);
    game.gun.as_mut().unwrap().online_s = 0.0;
    game.npcs = vec![Npc::player("p-target", "TargetPilot", 42001, add(SHIP, [0.0, 14_000.0, 0.0]))];
    game.later = (1..400).map(|step| (f64::from(step) * 0.1, brief_missing)).collect();
    let options = pilot_options(Some(vec![]), Some(pilot_policy("TargetPilot", 0.0, 3_600)));
    let (out, _) = drill(&mut game, json!({"pilot": 42001, "max_shots": 2}), options).await;
    let out = out.unwrap();
    let fired = fired_s(&game.gun);
    assert_eq!((&out["shots_fired"], &out["hits"]), (&json!(2), &json!(2)), "{out}");
    assert!(fired[1] >= fired[0] + 1.6, "must not fire while target is missing: {fired:?}");

    // Case 3 and 4: target loses pilot_id or disappears permanently after shot 1; holds fire and ends after ~5 s.
    let stays_untold: Change = |game| {
        if !game.gun.as_ref().unwrap().shots.is_empty() {
            game.untold = Some("p-target");
        }
    };
    let stays_gone: Change = |game| {
        if !game.gun.as_ref().unwrap().shots.is_empty() {
            game.npcs.clear();
        }
    };
    for (case, change) in [("stays_untold", stays_untold), ("stays_gone", stays_gone)] {
        let mut game = range(&[]);
        game.gun.as_mut().unwrap().online_s = 0.0;
        game.npcs = vec![Npc::player("p-target", "TargetPilot", 42001, add(SHIP, [0.0, 14_000.0, 0.0]))];
        game.later = (1..400).map(|step| (f64::from(step) * 0.1, change)).collect();
        let options = pilot_options(Some(vec![]), Some(pilot_policy("TargetPilot", 0.0, 3_600)));
        let (out, _) = drill(&mut game, json!({"pilot": 42001, "max_shots": 5}), options).await;
        let out = out.unwrap();
        let fired = fired_s(&game.gun);
        assert_eq!(fired.len(), 1, "{case}: must not fire while missing/untold: {fired:?}");
        let waited_s = game.time_s - fired[0];
        assert!((4.5..9.0).contains(&waited_s), "{case}: expected ~5 s grace, waited {waited_s:.2} s ({out})");
    }
}

#[tokio::test(start_paused = true)]
async fn shoot_back_holds_fire_on_missing_pilot_id_with_never_attack_and_on_empty_hull() {
    // Case A: pilot_id untold while never_attack holds someone -> refuses without loading or firing.
    let mut game = range(&[]);
    game.gun.as_mut().unwrap().online_s = 0.0;
    game.gun.as_mut().unwrap().loaded = 0;
    game.npcs = vec![Npc::player("p-1", "Protected", 42001, add(SHIP, [0.0, 14_000.0, 0.0]))];
    game.untold = Some("p-1");
    let options = RunOptions::by(LocalOverlay { never_attack: Some(vec![42001]), ..Default::default() });
    let err = shoot_back(&mut game, &json!(RAILGUN_ID), "p-1", None, 250.0, &options).await.unwrap_err().to_string();
    assert!(err.contains("pilot_id is not told"), "{err}");
    assert_eq!(game.calls.get("fire_weapon"), None);
    assert_eq!(game.calls.get("load_charge"), None);

    // Case B: empty hull (pilot_id: null on told non-NPC hull) -> refuses even when never_attack is absent.
    let mut game = range(&[]);
    game.gun.as_mut().unwrap().online_s = 0.0;
    game.gun.as_mut().unwrap().loaded = 0;
    game.players = vec![("Adrift", add(SHIP, [0.0, 14_000.0, 0.0]), [0.0; 3])];
    game.adrift = vec!["Adrift"];
    let options = RunOptions::default();
    let err = shoot_back(&mut game, &json!(RAILGUN_ID), "Adrift", None, 250.0, &options).await.unwrap_err().to_string();
    assert!(err.contains("empty hull"), "{err}");
    assert_eq!(game.calls.get("fire_weapon"), None);
    assert_eq!(game.calls.get("load_charge"), None);
}


/// A ship in shade beside an empty resting hull `"Bench"` owned by `owner` at `offset` moving at `velocity`.
fn bench_game(owner: &'static str, offset: Vec3, velocity: Vec3) -> LeapGame {
    let mut game = by_rules(LeapGame::new(SHIP, [0.0; 3], 0.0));
    game.rock = Some((sub(SHIP, [90_000.0, 0.0, 0.0]), 60_000.0));
    game.order_s = 0.005;
    game.players = vec![("hull-1", add(SHIP, offset), velocity)];
    game.called = vec![("hull-1", "Bench")];
    game.owned = vec![("hull-1", owner)];
    game.adrift = vec!["hull-1"];
    game
}

fn friend_options(name: &str) -> RunOptions {
    let overlay: LocalOverlay = toml::from_str(&format!("[[pilot_profiles]]\nname = \"{name}\"\ntier = \"friend\"\n")).unwrap();
    RunOptions::by(overlay)
}

#[tokio::test(start_paused = true)]
async fn an_unarmed_drill_circles_a_resting_friend_or_own_ship_for_60_s_without_weapon_orders() {
    use gmind_testgame::leap_game::pilot_id;
    for (label, owner, options, with_gun) in [
        ("friend", "Pal", friend_options("Pal"), true),
        (
            "own",
            "SelfPilot",
            RunOptions {
                limits: SafetyLimits { self_character_id: Some(pilot_id("SelfPilot")), ..SafetyLimits::default() },
                ..RunOptions::default()
            },
            false,
        ),
    ] {
        let mut game = bench_game(owner, [0.0, 0.0, 4_000.0], [0.0; 3]);
        if with_gun {
            game.gun = Some(Gun::default());
        }
        let fields = json!({
            "unarmed": true,
            "ship": "Bench",
            "max_shots": 30,
            "moves": ["otherwise: keep 4 km, circle"],
        });
        let (out, shots, log) = drill_and_log(&mut game, fields, options).await;
        let out = out.unwrap_or_else(|err| panic!("{label}: {err:#}"));
        assert_eq!(out["ended"], "all shots fired", "{label}: {out}");
        assert_eq!((&out["unarmed"], &out["ship"], &out["guns"], shots.len()), (&json!(true), &json!("Bench"), &json!(0), 30), "{label}: {out}");
        let moved = decisions(&log, "drill_moved");
        assert_eq!(moved.len(), 1, "{label}");
        let flown_s = moved[0]["flown_s"].as_f64().unwrap();
        assert!(flown_s >= 60.0, "{label}: only flew {flown_s:.1} s");
        let min_m = out["min_distance_m"].as_f64().unwrap();
        let max_m = out["max_distance_m"].as_f64().unwrap();
        let cross_mps = out["mean_cross_mps"].as_f64().unwrap();
        let within_s = out["within_20pct_s"].as_f64().unwrap();
        assert!(min_m >= NAMED_SHIP_MIN_M && max_m < 8_000.0, "{label}: {min_m:.0}..{max_m:.0} m");
        assert!(cross_mps > 500.0 && within_s > 0.0, "{label}: cross={cross_mps:.0} m/s within={within_s:.1} s");
        for cmd in ["fire_weapon", "aim_weapon", "load_charge", "list_charges", "set_module_online"] {
            assert_eq!(game.calls.get(cmd), None, "{label}: unexpected weapon call {cmd}");
        }
        assert!(game.assisted && (game.pitch, game.yaw) == (0.0, 0.0) && !game.leaping(), "{label}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_named_ship_drill_never_comes_nearer_than_1_km_and_leave_sets_no_breaks_off_from() {
    // Even with moves that try to close straight into the hull, the 1 km guard holds.
    let mut game = bench_game("Pal", [0.0, 0.0, 4_000.0], [0.0; 3]);
    let fields = json!({
        "unarmed": true,
        "ship": "Bench",
        "max_shots": 12,
        "moves": ["otherwise: close to 0 km"],
    });
    let (out, _, _) = drill_and_log(&mut game, fields, friend_options("Pal")).await;
    let out = out.unwrap();
    let min_m = out["min_distance_m"].as_f64().unwrap();
    assert!(min_m >= NAMED_SHIP_MIN_M, "came within {min_m:.0} m");

    // A leave rule ends the drill cleanly without setting breaks_off_from.
    let mut game = bench_game("Pal", [0.0, 0.0, 4_000.0], [0.0; 3]);
    let options = friend_options("Pal");
    let progress = Arc::clone(&options.progress);
    let fields = json!({
        "unarmed": true,
        "ship": "Bench",
        "max_shots": 30,
        "moves": ["when time > 5 s: leave", "otherwise: keep 4 km, circle"],
    });
    let (out, _, _) = drill_and_log(&mut game, fields, options).await;
    assert!(out.unwrap()["ended"].as_str().unwrap().starts_with(BROKE_OFF));
    assert!(progress.value().get("breaks_off_from").is_none(), "{}", progress.value());
}

#[tokio::test(start_paused = true)]
async fn a_named_ship_drill_refuses_armed_stranger_piloted_moving_duplicate_and_missing_ships() {
    // Runner refuses an armed step even when constructed directly in Rust.
    let mut armed: gmind_mission::step::MissionStep = serde_json::from_str(r#"{"do": "kite_drill", "unarmed": true, "ship": "Bench"}"#).unwrap();
    if let gmind_mission::step::Step::KiteDrill { unarmed, .. } = &mut armed.step {
        *unarmed = None;
    }
    let mut game = bench_game("Pal", [0.0, 0.0, 4_000.0], [0.0; 3]);
    game.gun = Some(Gun::default());
    let options = friend_options("Pal");
    let err = game.share(async |mut link| execute_step(&mut link, &armed.step, 0.0, &options).await).await.unwrap_err();
    assert!(format!("{err:#}").contains("unarmed: true"), "{err:#}");
    for cmd in ["fire_weapon", "aim_weapon", "load_charge", "list_charges", "set_module_online"] {
        assert_eq!(game.calls.get(cmd), None, "armed refusal sent {cmd}");
    }

    let base_fields = json!({
        "unarmed": true,
        "ship": "Bench",
        "max_shots": 4,
        "moves": ["otherwise: keep 4 km, circle"],
    });

    // Stranger's empty resting ship.
    let mut stranger = bench_game("Stranger", [0.0, 0.0, 4_000.0], [0.0; 3]);
    let (out, shots) = drill(&mut stranger, base_fields.clone(), friend_options("Pal")).await;
    let err = format!("{:#}", out.unwrap_err());
    assert!(shots.is_empty() && err.contains("stranger"), "{err}");

    // Friend's ship with a pilot aboard.
    let mut piloted = bench_game("Pal", [0.0, 0.0, 4_000.0], [0.0; 3]);
    piloted.adrift.clear();
    let (out, shots) = drill(&mut piloted, base_fields.clone(), friend_options("Pal")).await;
    let err = format!("{:#}", out.unwrap_err());
    assert!(shots.is_empty() && err.contains("pilot aboard"), "{err}");

    // Friend's empty ship that moves.
    let mut moving = bench_game("Pal", [0.0, 0.0, 4_000.0], [20.0, 0.0, 0.0]);
    let (out, shots) = drill(&mut moving, base_fields.clone(), friend_options("Pal")).await;
    let err = format!("{:#}", out.unwrap_err());
    assert!(shots.is_empty() && err.contains("is moving") && moving.engaged.is_empty(), "{err}");

    // Two empty resting friend ships of the same name.
    let mut dup = bench_game("Pal", [0.0, 0.0, 4_000.0], [0.0; 3]);
    dup.players.push(("hull-2", add(SHIP, [0.0, 4_000.0, 0.0]), [0.0; 3]));
    dup.called.push(("hull-2", "Bench"));
    dup.owned.push(("hull-2", "Pal"));
    dup.adrift.push("hull-2");
    let (out, shots) = drill(&mut dup, base_fields.clone(), friend_options("Pal")).await;
    let err = format!("{:#}", out.unwrap_err());
    assert!(shots.is_empty() && err.contains("2 ships named \"Bench\""), "{err}");

    // None in view.
    let mut none = bench_game("Pal", [0.0, 0.0, 4_000.0], [0.0; 3]);
    none.players.clear();
    let (out, shots) = drill(&mut none, base_fields, friend_options("Pal")).await;
    let err = format!("{:#}", out.unwrap_err());
    assert!(shots.is_empty() && err.contains(NO_SHIP), "{err}");
}

#[tokio::test(start_paused = true)]
async fn shoot_back_keeps_loading_state_across_leaping_and_cooldown_ticks() {
    let mut game = range(&[]);
    game.gun.as_mut().unwrap().online_s = 0.0;
    game.gun.as_mut().unwrap().loaded = 0;
    game.gun.as_mut().unwrap().spare = 8;
    game.npcs = vec![Npc::player("p-1", "Raider", 42001, add(SHIP, [0.0, 14_000.0, 0.0]))];
    let options = RunOptions::default();

    // Tick 1 (t = 0.0 s): empty gun starts loading.
    let r1 = shoot_back(&mut game, &json!(RAILGUN_ID), "p-1", None, 250.0, &options).await.unwrap();
    assert_eq!(r1["guns"][0]["why"], "loading", "{r1}");
    assert_eq!(game.calls.get("load_charge"), Some(&1));

    // Tick 2 (t = 0.5 s): still loading (2nd look for course).
    tokio::time::advance(Duration::from_millis(500)).await;
    let r2 = shoot_back(&mut game, &json!(RAILGUN_ID), "p-1", None, 250.0, &options).await.unwrap();
    assert_eq!(r2["guns"][0]["why"], "loading", "{r2}");
    assert_eq!(game.calls.get("load_charge"), Some(&1));

    // Tick 3 (t = 1.0 s, 3rd look so course is known): leaping tick with moves active must not clear loading.
    tokio::time::advance(Duration::from_millis(500)).await;
    game.engaged.push((0.0, [1.0, 0.0, 0.0]));
    game.time_s = 2.0;
    let moves = Some(FightMoves { name: None, lines: vec!["otherwise: keep 14 km".into()], reach_m: 43_000.0 });
    let r3 = shoot_back(&mut game, &json!(RAILGUN_ID), "p-1", moves, 250.0, &options).await.unwrap();
    assert_eq!(r3["guns"][0]["why"], "leaping", "{r3}");
    game.engaged.clear();

    // Tick 4 (t = 1.5 s): gun still reports empty while loading; must not send a second load_charge.
    tokio::time::advance(Duration::from_millis(500)).await;
    let r4 = shoot_back(&mut game, &json!(RAILGUN_ID), "p-1", None, 250.0, &options).await.unwrap();
    assert_eq!(r4["guns"][0]["why"], "loading", "{r4}");
    assert_eq!(game.calls.get("load_charge"), Some(&1));
}

#[tokio::test(start_paused = true)]
async fn told_after_credits_two_simultaneous_hits_sharing_a_timestamp() {
    let mut game = range(&[]);
    game.time_s = 2.0;
    let gun = game.gun.as_mut().unwrap();
    gun.told.push((1.0, "420 to Frail Mycena - Railgun - Hits".into()));
    gun.told.push((1.0, "415 to Frail Mycena - Railgun - Hits".into()));
    let mut claimed = Vec::new();
    let first = told_after(&mut game, Some(0.0), &mut claimed).await.expect("first hit claimed");
    let second = told_after(&mut game, Some(0.0), &mut claimed).await.expect("second simultaneous hit claimed");
    let third = told_after(&mut game, Some(0.0), &mut claimed).await;
    assert_eq!(first["damage"].as_f64(), Some(420.0));
    assert_eq!(second["damage"].as_f64(), Some(415.0));
    assert!(third.is_none());
}

#[tokio::test(start_paused = true)]
async fn aim_after_converges_accurately_on_fast_turning_target_at_long_range() {
    // Target 36 km away circling at 7 km/s on a 10 km radius circle (turns ~160 deg during slug flight).
    let radius_m = 10_000.0;
    let speed_mps = 7_000.0;
    let rate = speed_mps / radius_m;
    let course = Course {
        at_s: 0.0,
        place: [36_000.0 + radius_m, 0.0, 0.0],
        velocity: [0.0, speed_mps, 0.0],
        turns: [0.0, 0.0, rate],
    };
    let sight = Sight {
        at: Instant::now(),
        ship: [0.0; 3],
        ship_velocity: [0.0, -1_200.0, 400.0],
        ship_nose: None,
        engine_mps: 0.0,
        target: course.place,
        course: Some(course),
        bearing: [json!(1.0), json!(0.0), json!(0.0)],
        target_radius_m: 10.0,
        solar_system_id: Some(1),
        coast_tau_s: 4.6,
        leaping: false,
        target_leap: None,
        recent_speed_mps: None,
    };
    for delay_s in [0.0, LAUNCH_S, 0.075, 0.5] {
        let aim = aim_after(&sight, DEFAULT_SLUG_SPEED_MPS, delay_s).expect("converged intercept");
        let flight_s = aim.lead_s - delay_s;
        let (muzzle, ship_vel) = coasted(&sight, delay_s);
        let slug_at = add(muzzle, scale(add(scale(aim.to, DEFAULT_SLUG_SPEED_MPS), ship_vel), flight_s));
        let target_at = course.place_after(delay_s + flight_s);
        let miss_m = norm(sub(slug_at, target_at));
        assert!(miss_m < 0.2, "expected < 0.2 m miss at delay {delay_s} s, got {miss_m:.2} m");
    }
}

#[tokio::test(start_paused = true)]
async fn shoot_back_two_guns_caches_blocker_check_per_tick() {
    let mut game = two_guns(&[]);
    game.gun.as_mut().unwrap().online_s = 0.0;
    game.second_gun.as_mut().unwrap().online_s = 0.0;
    game.npcs = vec![Npc::player("p-1", "Raider", 42001, add(SHIP, [0.0, 14_000.0, 0.0]))];
    let options = RunOptions::default();
    // Prime 2 looks (at 0.0 s and 0.5 s); neither fires yet because Track needs 3 looks over >= 0.8 s.
    for _ in 0..2 {
        let out = shoot_back(&mut game, &json!(RAILGUN_ID), "p-1", None, 250.0, &options).await.unwrap();
        assert_eq!(out["fired"], false, "{out}");
        tokio::time::advance(Duration::from_millis(500)).await;
    }
    game.calls.remove("look_around");
    game.calls.remove("fire_weapon");
    // 3rd look at t = 1.0 s completes the course and fires both guns in one tick.
    let out = shoot_back(&mut game, &json!(RAILGUN_ID), "p-1", None, 250.0, &options).await.unwrap();
    assert_eq!(out["fired"], true, "{out}");
    assert_eq!(game.calls.get("fire_weapon"), Some(&2), "{out}");
    assert_eq!(game.calls.get("look_around"), Some(&1), "two-gun volley should only call look_around once per tick");
}

#[tokio::test(start_paused = true)]
async fn a_two_gun_drill_fires_both_ready_guns_in_one_salvo_sharing_pre_fire_checks() {
    let mut game = two_guns(&[[14_000.0, 0.0, 0.0]]);
    game.npcs[0].hull = 100_000.0;
    game.npcs[0].seen_s = Some(-10.0);
    game.order_s = 0.02;
    let (out, shots) = drill(&mut game, json!({"max_shots": 2}), RunOptions::default()).await;
    assert_eq!(out.unwrap()["ended"], "all shots fired");
    assert_eq!(shots.len(), 2);
    let t0 = game.gun.as_ref().unwrap().shots[0].0;
    let t1 = game.second_gun.as_ref().unwrap().shots[0].0;
    assert!((t1 - t0).abs() < 0.25, "expected simultaneous salvo, got gap {:.3} s", (t1 - t0).abs());
    assert_eq!(game.calls.get("look_around"), Some(&1), "two-gun salvo should only call look_around once");
}

#[tokio::test(start_paused = true)]
async fn in_turn_keeps_multiple_passers_fresh_within_course_fresh_at_helm_cadence() {
    assert!(in_turn(&[], 0).is_empty());
    let p = |i: usize| json!({"ball_id": format!("p-{i}"), "npc": false, "distance": 10_000.0});
    let one = [p(0)];
    assert_eq!(in_turn(&one, 0).len(), 1);
    assert!(in_turn(&one, 1).is_empty());

    // With 3 moving players at helm::LOOK (250 ms), round-robin 1-per-look visits each every 750 ms (< COURSE_FRESH)
    // while staying at <= 16 req/s (< 20 req/s wire limit).
    let three: Vec<Value> = (0..3).map(p).collect();
    let mut passers = Passers::default();
    let way = SlugWay { from: [0.0; 3], velocity: [0.0, DEFAULT_SLUG_SPEED_MPS, 0.0], leaves_in_s: 0.0, flight_s: 5.0 };
    let ship_state = json!({"position": [0.0, 0.0, 0.0], "velocity": [0.0, 0.0, 0.0]});
    for tick in 0..14 {
        let asked = Instant::now();
        let batch = in_turn(&three, tick);
        assert_eq!(batch.len(), 1, "tick {tick}: expected 1 player per look under wire rate limit");
        let t = tick as f64 * 0.25;
        let found: Vec<Option<Value>> = batch
            .iter()
            .map(|ship| {
                let idx = ship["ball_id"].as_str().unwrap()[2..].parse::<f64>().unwrap();
                let pos = [15_000.0 + idx * 1_000.0, t * 200.0, 0.0];
                let dist = norm(pos);
                let dir = scale(pos, 1.0 / dist);
                Some(json!({"direction": dir, "centre_distance": dist, "distance": dist - 10.0}))
            })
            .collect();
        passers.saw_all(&batch, asked, Some(&ship_state), &found);
        // After 9 ticks (2.25 s), every one of the 3 players has >= 3 looks and age <= 0.50 s < COURSE_FRESH.
        if tick >= 8 {
            assert_eq!(passers.clear_of(&[way], &three), Some(true), "tick {tick}: expected all 3 players fresh");
        }
        tokio::time::advance(helm::LOOK).await;
    }
}

fn test_drill_params(kills_wanted: &BTreeMap<String, u32>) -> KiteDrillParams<'_> {
    KiteDrillParams {
        weapon: ModuleTarget::ByName("Railgun".into()),
        allowed_types: &[],
        ship: None,
        target_ball_id: None,
        max_shots: 5,
        max_kills: None,
        kills_wanted,
        loot_kills: false,
        loot_limits: None,
        leaves_kills: false,
        room_m3: 0.0,
        min_range_m: None,
        max_range_m: 35_000.0,
        move_up_m: 0.0,
        watch: Duration::from_secs(1),
        slug_speed_mps: DEFAULT_SLUG_SPEED_MPS,
        abort_other_m: None,
        break_on_lock: false,
        follow_lead: false,
        alternate_follow_lead: false,
        launch_s: LAUNCH_S,
        alternate_launch_s: None,
        unarmed: false,
        max_ship_mps: CRUISE_MPS,
        cross_mps: None,
        moves: None,
        offline_after: false,
        pilot: None,
        hunt_players: false,
        min_hours: None,
        hunt: None,
        lookouts: None,
        pack: None,
        repeat: false,
        between_wrecks: false,
        opportunistic: false,
        spar: None,
    }
}

fn test_drill<'a>(params: &'a KiteDrillParams<'a>, eyes: &'a Eyes) -> Drill<'a> {
    let weapon = ResolvedModule {
        module_id: json!(RAILGUN_ID),
        type_name: "Railgun".into(),
        group_name: "Railgun".into(),
        online: true,
    };
    Drill {
        params,
        allowed_types: &[],
        weapon: "Railgun".into(),
        weapons: vec![Weapon::new(weapon)],
        is_beam: false,
        beam_after: None,
        idle: Vec::new(),
        arm_all_offline: false,
        capacitor_mj: 250.0,
        snapshot: None,
        spar_ship: None,
        pilot_ship: None,
        pilot_ended: None,
        judged_close: Vec::new(),
        ship_mps: 0.0,
        sighted: None,
        last_sight: None,
        eyes,
        ahead: BTreeMap::new(),
        slow_since: None,
        target: None,
        track: Track::default(),
        friends: Vec::new(),
        others: Vec::new(),
        passers: Passers::default(),
        passed: Vec::new(),
        held_for_friends: 0,
        held_for_shield: None,
        shield_held_since: None,
        shield_hold_logged: false,
        blocked: Vec::new(),
        rounds: 0,
        round_way: None,
        unmet: None,
        spot: 0,
        spot_proved: false,
        unmet_blocked: false,
        spot_unmet_blocks: 0,
        quoted: Vec::new(),
        doubted: None,
        stacked: Vec::new(),
        yields_to: None,
        raiders: Vec::new(),
        tried_moving_up: Vec::new(),
        moved_up_from_m: None,
        still_wanted: BTreeMap::new(),
        unlooted: Vec::new(),
        looted: 0,
        guarded: Vec::new(),
        guards: Vec::new(),
        left: Vec::new(),
        watch_from: Instant::now(),
        scan_cone: 0,
        scan_order: None,
        scanner_id: None,
        scan_in_flight: None,
        scan_retry_at: None,
        scan_cloak_broken: false,
        scan_unavailable: false,
        last_scan: None,
        leaps: true,
        leap_pulses: 0,
        crossed: None,
        cross_gain: 1.0,
        slugs_fired: 0,
        first_shot_ms: None,
        first_hit_ms: None,
        looks: Vec::new(),
        misfires: Vec::new(),
        claimed: Vec::new(),
        on_way: Vec::new(),
        doomed: Vec::new(),
        destroyed_by: BTreeMap::new(),
        bursts: Vec::new(),
        shots: 0,
        hits: 0,
        misses: 0,
        miss_streak: None,
        kills: 0,
        killed: Vec::new(),
        last_hits: Vec::new(),
        listed_at: None,
        dropped: Vec::new(),
        damage: 0.0,
        hardest: 0.0,
        has_helm: false,
        ship_at_rest: false,
        ship_refused: None,
        pilot_move_ups: 0,
        ship_flight: ShipFlight::default(),
    }
}

#[tokio::test(start_paused = true)]
async fn judge_skips_list_ships_on_miss_and_explicit_kill_and_calls_it_on_unreported_hit_kill() {
    let mut game = range(&[[0.0, 14_000.0, 0.0]]);
    let eyes = Eyes::default();
    let wanted = BTreeMap::new();
    let params = test_drill_params(&wanted);
    let mut drill = test_drill(&params, &eyes);
    let shot_at = Instant::now();
    tokio::time::advance(Duration::from_secs(10)).await;
    let make_shot = |told: Option<Value>| Shot {
        at: shot_at,
        at_ms: 1,
        target: json!({"ball_id": "npc-1", "type_name": "Frail Mycena"}),
        sight: Sight {
            at: shot_at,
            ship: SHIP,
            ship_velocity: [0.0; 3],
            ship_nose: None,
            engine_mps: 0.0,
            target: add(SHIP, [0.0, 14_000.0, 0.0]),
            course: None,
            bearing: [json!(1.0), json!(0.0), json!(0.0)],
            target_radius_m: 10.0,
            solar_system_id: Some(1),
            coast_tau_s: COAST_TAU_S,
            leaping: false,
            target_leap: None,
            recent_speed_mps: None,
        },
        aim: [0.0, 1.0, 0.0],
        flight_s: 1.75,
        seen: None,
        after: Some(0.0),
        slugs: Some(10.0),
        told,
        ready_s: None,
        outcome: None,
        slug: None,
        follow_lead: false,
        follows: None,
        gun: 0,
        leaps: 0,
        spot: 0,
        launch_s: LAUNCH_S,
        look_age_s: 0.0,
        mixed_with: Vec::new(),
    };
    // 1. Miss: no list_ships needed.
    game.gun.as_mut().unwrap().spare = 0;
    game.gun.as_mut().unwrap().loaded = 9;
    game.calls.remove("list_ships");
    let mut miss = make_shot(None);
    assert!(drill.judge(&mut game, &mut miss, true).await);
    assert_eq!(game.calls.get("list_ships").copied().unwrap_or(0), 0);

    // 2. Explicit kill message: no list_ships needed.
    game.gun.as_mut().unwrap().loaded = 8;
    let mut explicit_kill = make_shot(Some(json!({"hit": true, "damage": 400.0, "kill": true, "text": "destroyed"})));
    assert!(drill.judge(&mut game, &mut explicit_kill, true).await);
    assert_eq!(game.calls.get("list_ships").copied().unwrap_or(0), 0);
    assert_eq!(drill.kills, 1);

    // 3. Hit on a different target without explicit kill flag: calls list_ships to check whether gone.
    drill.killed.clear();
    game.npcs.clear();
    game.gun.as_mut().unwrap().loaded = 7;
    let mut hit_gone = make_shot(Some(json!({"hit": true, "damage": 400.0, "kill": false, "text": "hit"})));
    assert!(drill.judge(&mut game, &mut hit_gone, true).await);
    assert_eq!(game.calls.get("list_ships").copied().unwrap_or(0), 1);
    assert_eq!(drill.kills, 2);
}

#[tokio::test(start_paused = true)]
async fn fire_volley_aborts_on_fresh_sight_stranger_and_passes_over_fresh_sight_friend() {
    let options = RunOptions::default();
    let ctx = ExecContext::new(0.0, &options);
    for (is_friend, expect_err) in [(false, true), (true, false)] {
        let mut game = range(&[[0.0, 14_000.0, 0.0]]);
        game.gun.as_mut().unwrap().online_s = 0.0;
        game.npcs[0].hull = 100_000.0;
        let passer_id = if is_friend { "friend-1" } else { "stranger-1" };
        let passer = json!({"ball_id": passer_id, "npc": false, "distance": 7_000.0});
        game.players = vec![(passer_id, add(SHIP, [0.0, 7_000.0, 0.0]), [0.0; 3])];
        let eyes = Eyes::default();
        let wanted = BTreeMap::new();
        let params = test_drill_params(&wanted);
        let mut drill = test_drill(&params, &eyes);
        drill.target = Some(json!({"ball_id": "npc-1", "type_name": "Frail Mycena"}));
        if is_friend {
            drill.friends.push(passer);
        } else {
            drill.others.push(passer);
        }
        // Prime target course so drill.ways(&sight) succeeds inside fire_volley.
        for _ in 0..3 {
            assert!(drill.sight(&mut game).await.is_some());
            tokio::time::advance(Duration::from_millis(500)).await;
        }
        eyes.fires.set(true);
        let mut pending = Vec::new();
        let res = drill.fire_volley(&mut game, &mut pending, &ctx).await;
        if expect_err {
            assert!(res.is_err(), "expected stranger error, got {res:?}");
            assert_eq!(drill.held_for_friends, 0);
        } else {
            assert_eq!(res, Ok(0));
            assert_eq!(drill.held_for_friends, 1);
            assert!(drill.target.is_none());
            assert!(!eyes.fires.get());
        }
        assert!(pending.is_empty());
    }
}

#[tokio::test(start_paused = true)]
async fn coasted_matches_flyer_asymmetric_drag_and_smooth_sublight_cruise() {
    use ghost_world::flight::{Flyer, Held, Moving};

    let flyer = Flyer {
        leap_mps: 7_000.0,
        engine_mps: 78.0,
        tau_s: 4.6,
        drag_aside: DRAG_ASIDE,
        turns_rad_s: 1.6,
        turn_lag_s: 2.3,
    };
    let nose = normalize([1.0, 0.0, 0.0]).unwrap();
    let make_sight = |ship_velocity: Vec3, engine_mps: f64| Sight {
        at: Instant::now(),
        ship: [1_000.0, 2_000.0, 3_000.0],
        ship_velocity,
        ship_nose: Some(nose),
        engine_mps,
        target: [20_000.0, 0.0, 0.0],
        course: None,
        bearing: [json!(1.0), json!(0.0), json!(0.0)],
        target_radius_m: 10.0,
        solar_system_id: Some(1),
        coast_tau_s: flyer.tau_s,
        leaping: false,
        target_leap: None,
        recent_speed_mps: None,
    };

    // 1. Pure sideways post-Leap coast at 1,200 m/s across the nose over 0.25 s.
    let sideways = make_sight([0.0, 1_200.0, 0.0], 0.0);
    let (pos, vel) = coasted(&sideways, 0.25);
    let expected = flyer.flies(
        &Moving { at: sideways.ship, velocity: sideways.ship_velocity, nose, up: ghost_world::flight::UP, turns: [0.0; 2] },
        &Held::default(),
        0.25,
    );
    assert!(norm(sub(pos, expected.at)) < 0.05, "sideways pos diff {:.3} m", norm(sub(pos, expected.at)));
    assert!(norm(sub(vel, expected.velocity)) < 0.05, "sideways vel diff {:.3} m/s", norm(sub(vel, expected.velocity)));
    // Confirm asymmetric drag decays significantly faster than isotropic drag (30+ m/s faster at 1,200 m/s over 0.25 s).
    let iso_vel_y = 1_200.0 * (-0.25_f64 / flyer.tau_s).exp();
    assert!(iso_vel_y - vel[1] > 25.0, "expected > 25 m/s cross-nose drag difference, got {:.2}", iso_vel_y - vel[1]);

    // 2. Oblique post-Leap coast with engines on (throttle = 1.0, 78 m/s).
    let oblique = make_sight([800.0, -900.0, 300.0], flyer.engine_mps);
    let (pos, vel) = coasted(&oblique, 0.30);
    let expected = flyer.flies(
        &Moving { at: oblique.ship, velocity: oblique.ship_velocity, nose, up: ghost_world::flight::UP, turns: [0.0; 2] },
        &Held { engines: true, ..Held::default() },
        0.30,
    );
    assert!(norm(sub(pos, expected.at)) < 0.05, "oblique pos diff {:.3} m", norm(sub(pos, expected.at)));
    assert!(norm(sub(vel, expected.velocity)) < 0.05, "oblique vel diff {:.3} m/s", norm(sub(vel, expected.velocity)));

    // 3. Steady sublight cruise at 78 m/s along nose stays constant, and crossing 90 m/s has no jump discontinuity.
    let cruise = make_sight([78.0, 0.0, 0.0], 78.0);
    let (pos, vel) = coasted(&cruise, 0.5);
    assert!(norm(sub(vel, [78.0, 0.0, 0.0])) < 1e-9, "{vel:?}");
    assert!(norm(sub(pos, [1_039.0, 2_000.0, 3_000.0])) < 1e-9, "{pos:?}");
    let (_, v_below) = coasted(&make_sight([89.9, 0.0, 0.0], 0.0), 0.25);
    let (_, v_above) = coasted(&make_sight([90.1, 0.0, 0.0], 0.0), 0.25);
    assert!((v_above[0] - v_below[0]).abs() < 0.3, "discontinuity across 90 m/s: {v_below:?} vs {v_above:?}");
}

#[test]
fn coasted_s_accepts_sideways_post_leap_coast_and_rejects_pushes_on() {
    let tau = 4.6;
    let dt = 0.4;
    // Pure sideways coast: velocity decays by exp(-dt * DRAG_ASIDE / tau).
    let v0 = [0.0, 1_200.0, 0.0];
    let k = (-dt * DRAG_ASIDE / tau).exp();
    let v1 = scale(v0, k);
    let p0 = [0.0; 3];
    let p1 = scale(v0, (tau / DRAG_ASIDE) * (1.0 - k));
    let measured = coasted_s((p0, v0), (p1, v1), tau);
    assert!(measured.is_some_and(|s| (s - dt).abs() < 0.05), "expected sideways coast accepted, got {measured:?}");

    // Post-Leap pushes-on glitch: speed grows instead of decaying -> must still be rejected.
    let v_fast = [0.0, 1_350.0, 0.0];
    assert!(coasted_s((p0, v0), (p1, v_fast), tau).is_none());
}

#[tokio::test(start_paused = true)]
async fn shoot_back_populates_real_hull_tau_s_and_sight_reads_nose_and_engine_mps() {
    let mut game = range(&[[0.0, 14_000.0, 0.0]]);
    game.gun.as_mut().unwrap().online_s = 0.0;
    game.inertia_times = 1.5;
    let expected_tau = game.mass_kg * 2.1 * game.inertia_times * 1e-6;
    assert!((expected_tau - COAST_TAU_S).abs() > 1.0);
    game.nose = [0.0, 1.0, 0.0];
    game.velocity = [0.0, 50.0, 0.0];
    game.throttle = 1.0;
    game.cruise_mps = 78.0;
    game.npcs = vec![Npc::player("p-1", "Raider", 42001, add(SHIP, [0.0, 14_000.0, 0.0]))];
    let options = RunOptions::default();
    let _ = shoot_back(&mut game, &json!(RAILGUN_ID), "p-1", None, 250.0, &options).await.unwrap();
    let tau = options.fight_track.track.lock().unwrap().coast_tau_s.expect("coast_tau_s populated");
    assert!((tau - expected_tau).abs() < 0.05, "expected hull tau_s ~{expected_tau:.3} s, got {tau:.3}");

    // Drill::sight fetches nose and sublight engine_mps in the same batch when moving.
    let eyes = Eyes::default();
    let wanted = BTreeMap::new();
    let params = test_drill_params(&wanted);
    let mut drill = test_drill(&params, &eyes);
    drill.ship_mps = 50.0;
    drill.track.coast_tau_s = Some(tau);
    drill.target = Some(json!({"ball_id": "p-1", "type_name": "Raider"}));
    let sight = drill.sight(&mut game).await.expect("sight");
    assert_eq!(sight.ship_nose, Some([0.0, 1.0, 0.0]));
    assert!((sight.engine_mps - 78.0).abs() < 0.1, "expected 78 m/s engine drive, got {}", sight.engine_mps);
    assert!((sight.coast_tau_s - expected_tau).abs() < 0.05);
}

#[tokio::test(start_paused = true)]
async fn eyes_notify_wakes_hold_leaps_and_let_go_first_immediately() {
    let eyes = Eyes::default();
    eyes.leaps.set(true);
    eyes.holds.set(true);

    let start = Instant::now();
    let ((held, _), ()) = tokio::join!(eyes.hold_leaps(), async {
        eyes.helm_wake.notified().await;
        assert!(eyes.fires());
        eyes.leaps.set(false);
        eyes.helm_done.notify_waiters();
    });
    assert!(held);
    assert!(start.elapsed() < Duration::from_millis(5), "hold_leaps waited {:?}", start.elapsed());

    let start = Instant::now();
    let ((), ()) = tokio::join!(eyes.let_go_first(), async {
        tokio::task::yield_now().await;
        eyes.holds.set(false);
        eyes.helm_done.notify_waiters();
    });
    assert!(start.elapsed() < Duration::from_millis(5), "let_go_first waited {:?}", start.elapsed());
}

#[tokio::test(start_paused = true)]
async fn eyes_updates_target_velocity_directly_from_its_own_looks() {
    let mut game = range(&[[0.0, 14_000.0, 0.0]]);
    game.npcs[0].velocity = [0.0, 0.0, 200.0];
    let eyes = Eyes::default();
    eyes.watch(Some(&json!({"ball_id": "npc-1"})));
    // Run Eyes::look_during for 1.5 s without ever calling Drill::take_in().
    eyes.look_during(Some(game), None::<&mut (Helm, LeapGame)>, tokio::time::sleep(Duration::from_millis(1_500))).await;
    let vel = eyes.target_velocity.get();
    assert!(norm(sub(vel, [0.0, 0.0, 200.0])) < 5.0, "expected direct target_velocity ~[0, 0, 200], got {vel:?}");
}

#[tokio::test(start_paused = true)]
async fn track_invalidates_cached_coast_tau_s_when_ship_item_id_changes() {
    let mut game = range(&[[0.0, 14_000.0, 0.0]]);
    game.gun.as_mut().unwrap().online_s = 0.0;
    game.velocity = [0.0, 0.0, 50.0];
    game.npcs = vec![Npc::player("p-1", "Raider", 42001, add(SHIP, [0.0, 14_000.0, 0.0]))];
    game.inertia_times = 1.0;
    let tau1_expected = game.mass_kg * 2.1 * 1.0 * 1e-6;
    let options = RunOptions::default();

    let _ = shoot_back(&mut game, &json!(RAILGUN_ID), "p-1", None, 250.0, &options).await.unwrap();
    let tau1 = options.fight_track.track.lock().unwrap().coast_tau_s.expect("tau1");
    assert!((tau1 - tau1_expected).abs() < 0.05, "{tau1:.3} vs {tau1_expected:.3}");

    // Simulate boarding a different hull mid-session (different ship_item_id and heavier inertia).
    tokio::time::advance(Duration::from_millis(500)).await;
    game.ship.item_id += 1;
    game.inertia_times = 2.0;
    let tau2_expected = game.mass_kg * 2.1 * 2.0 * 1e-6;
    let _ = shoot_back(&mut game, &json!(RAILGUN_ID), "p-1", None, 250.0, &options).await.unwrap();
    let tau2 = options.fight_track.track.lock().unwrap().coast_tau_s.expect("tau2");
    assert!((tau2 - tau2_expected).abs() < 0.05, "expected refreshed tau ~{tau2_expected:.3}, got {tau2:.3}");
}

#[test]
fn should_switch_hunt_target_prefers_friendly_focus_and_clearly_better_odds() {
    assert!(should_switch_hunt_target(0.20, 0.70, false, 0.20, 0.70, true));
    assert!(!should_switch_hunt_target(0.20, 0.70, true, 0.20, 0.70, false));
    assert!(should_switch_hunt_target(0.30, 0.70, false, 0.10, 0.70, false));
    assert!(should_switch_hunt_target(0.10, 0.60, false, 0.12, 0.85, false));
    assert!(!should_switch_hunt_target(0.10, 0.70, false, 0.10, 0.75, false));
}

#[tokio::test(start_paused = true)]
async fn check_aim_and_line_rejects_unreachable_and_blocked_shots_and_pick_look_others_unifies_cadence() {
    let options = RunOptions::default();
    let far_course = Course { at_s: 0.0, place: [0.0, 50_000.0, 0.0], velocity: [0.0; 3], turns: [0.0; 3] };
    let far_sight = Sight {
        at: Instant::now(),
        ship: [0.0; 3],
        ship_velocity: [0.0; 3],
        ship_nose: None,
        engine_mps: 0.0,
        target: far_course.place,
        course: Some(far_course),
        bearing: [json!(1.0), json!(0.0), json!(0.0)],
        target_radius_m: 10.0,
        solar_system_id: Some(1),
        coast_tau_s: COAST_TAU_S,
        leaping: false,
        target_leap: None,
        recent_speed_mps: None,
    };
    let err = check_aim_and_line(&far_sight, DEFAULT_SLUG_SPEED_MPS, LAUNCH_S, &options).err().unwrap();
    assert!(err.contains("beyond the reach"), "{err}");

    let zone = AvoidZone { name: "Shielded".into(), solar_system_id: Some(1), position: [0.0, 7_000.0, 0.0], radius_m: 1_000.0 };
    let blocked_opts = RunOptions {
        overlay: Arc::new(LocalOverlay { slug_blockers: vec![zone], ..LocalOverlay::default() }),
        ..RunOptions::default()
    };
    let near_course = Course { at_s: 0.0, place: [0.0, 14_000.0, 0.0], velocity: [0.0; 3], turns: [0.0; 3] };
    let near_sight = Sight { target: near_course.place, course: Some(near_course), ..far_sight };
    let err = check_aim_and_line(&near_sight, DEFAULT_SLUG_SPEED_MPS, LAUNCH_S, &blocked_opts).err().unwrap();
    assert!(err.contains("line blocked by"), "{err}");
    assert!(check_aim_and_line(&near_sight, DEFAULT_SLUG_SPEED_MPS, LAUNCH_S, &options).is_ok());

    // pick_look_others falls back to FriendTracks on odd look with 1 passer and with_nose = true.
    let mut friends = FriendTracks::default();
    let now = Instant::now();
    friends.set_listed(&[json!({"ball_id": "mate-1", "distance": 5_000.0})], now);
    let one = [json!({"ball_id": "p-0"})];
    assert_eq!(pick_look_others(&one, 0, true, &mut friends, now)[0]["ball_id"], "p-0");
    assert_eq!(pick_look_others(&one, 1, true, &mut friends, now)[0]["ball_id"], "mate-1");
}

#[tokio::test(start_paused = true)]
async fn kite_drill_self_scans_for_npc_pilot_and_hunt_targets_before_giving_up() {
    // 1. NPC kite_drill: Frail Mycena only appears in list_ships once directional_scan runs.
    let spawn_mycena_on_scan: Change = |game| {
        if !game.scans.is_empty() && game.npcs.is_empty() {
            let mut npc = Npc::new("npc-scanned", "Frail Mycena", add(SHIP, [0.0, 14_000.0, 0.0]));
            npc.seen_s = Some(-10.0);
            game.npcs.push(npc);
        }
    };
    let mut npc_game = range(&[]);
    npc_game.later = (1..200).map(|i| (f64::from(i) * 0.5, spawn_mycena_on_scan)).collect();
    let (out, shots) = drill(&mut npc_game, json!({"max_shots": 1, "watch_s": 30.0}), RunOptions::default()).await;
    assert_eq!(out.unwrap()["shots_fired"], 1);
    assert_eq!(shots.len(), 1);
    assert!(!npc_game.scans.is_empty(), "expected NPC kite_drill to run directional_scan");

    // 2. Pilot kite_drill: target pilot only appears once preflight_pilot runs directional_scan.
    let spawn_pilot_on_scan: Change = |game| {
        if !game.scans.is_empty() && game.npcs.is_empty() {
            game.npcs.push(Npc::player("p-scanned", "TargetPilot", 42001, add(SHIP, [0.0, 14_000.0, 0.0])));
        }
    };
    let mut pilot_game = range(&[]);
    pilot_game.later = (1..200).map(|i| (f64::from(i) * 0.5, spawn_pilot_on_scan)).collect();
    let opts = pilot_options(Some(vec![]), Some(pilot_policy("TargetPilot", 0.0, 3_600)));
    let (out, _) = drill(&mut pilot_game, json!({"pilot": 42001, "max_shots": 1}), opts).await;
    assert_eq!(out.unwrap()["shots_fired"], 1);
    assert!(!pilot_game.scans.is_empty(), "expected pilot preflight to run directional_scan");

    // 3. hunt_players: flying solo target only appears after directional_scan.
    let spawn_hunt_on_scan: Change = |game| {
        if !game.scans.is_empty() && game.npcs.is_empty() {
            let mut npc = Npc::player("p-hunt", "TargetPilot", 42001, add(SHIP, [0.0, 14_000.0, 0.0]));
            npc.velocity = [40.0, 0.0, 0.0];
            game.npcs.push(npc);
        }
    };
    let mut hunt_game = range(&[]);
    hunt_game.later = (1..200).map(|i| (f64::from(i) * 0.5, spawn_hunt_on_scan)).collect();
    let mut hunt_overlay = LocalOverlay { never_attack: Some(vec![]), ..LocalOverlay::default() };
    hunt_overlay.pilot_hours.insert("42001".into(), 30.0);
    let mut hunt_opts = RunOptions::by(hunt_overlay);
    hunt_opts.limits.self_character_id = Some(OUR_PILOT);
    let hunt_step: gmind_mission::step::Step = serde_json::from_value(json!({
        "do": "kite_drill",
        "hunt_players": true,
        "watch_s": 30.0,
        "max_shots": 1
    }))
    .unwrap();
    let out = hunt_game
        .share(async |mut link| execute_step(&mut link, &hunt_step, 0.0, &hunt_opts).await)
        .await
        .unwrap();
    assert_eq!(out["shots_fired"], 1, "expected hunt_players to scan and shoot: {out}");
    assert!(!hunt_game.scans.is_empty(), "expected hunt_players to run directional_scan");

    // 4. Ship without Directional Scanner completes cleanly without failing on scan.
    let mut no_scan_game = range(&[]);
    no_scan_game.scans_refused = Some("no scanner");
    let (out, _) = drill(&mut no_scan_game, json!({"max_shots": 1, "watch_s": 10.0}), RunOptions::default()).await;
    assert!(format!("{:#}", out.unwrap_err()).contains(NO_TARGET));

    // 5. Persistent cloak refusal on Drill inline scan breaks cloak at most once instead of spinning.
    let mut cloak_stuck = range(&[]);
    cloak_stuck.scans_refused = Some(
        "Interference from the cloaking you are doing is preventing your systems from functioning at this time.",
    );
    let (out, _) = drill(&mut cloak_stuck, json!({"max_shots": 1, "watch_s": 12.0}), RunOptions::default()).await;
    assert!(format!("{:#}", out.unwrap_err()).contains(NO_TARGET));
    assert!(
        cloak_stuck.calls.get("directional_scan").copied().unwrap_or(0) <= 2,
        "Drill must break cloak at most once instead of spinning on persistent cloak refusal, got {:?}",
        cloak_stuck.calls
    );
    assert!(
        cloak_stuck.calls.get("set_throttle").copied().unwrap_or(0) <= 2,
        "Drill must issue at most one cloak-break pulse, got {:?}",
        cloak_stuck.calls
    );
}

#[tokio::test(start_paused = true)]
async fn target_shield_feed_holds_opening_fire_on_raised_shield_and_allows_lowered_or_unknown() {
    use gmind_mission::shields::{ShieldFeed, ShieldState};

    let dir = tempfile::tempdir().unwrap();
    let shields_path = dir.path().join("shields.json");
    let write_shield = |state: &str, age_ms: u64| {
        let now = now_ms();
        let doc = json!({
            "schema": "ghost.shields.v1",
            "written_ms": now,
            "ships": [{
                "pilot_id": 42001,
                "ship": "TargetPilot",
                "item_id": null,
                "shield": state,
                "read_ms": now.saturating_sub(age_ms),
                "power_until_ms": now + 7_200_000
            }]
        });
        std::fs::write(&shields_path, doc.to_string()).unwrap();
    };

    // 1. Pilot kite_drill with watch_s = 0 holds fire cleanly on a raised shield with no breaks_off_from.
    write_shield("raised", 1_500);
    let mut g1 = range(&[]);
    g1.npcs.push(Npc::player("p-shield", "TargetPilot", 42001, add(SHIP, [0.0, 14_000.0, 0.0])));
    let mut opts = pilot_options(Some(vec![]), Some(pilot_policy("TargetPilot", 0.0, 3_600)));
    opts.limits.shield_feed = Some(Arc::new(ShieldFeed::new(shields_path.clone())));
    // Snapshot also exposes target_shield on every visible player.
    let snap = gmind_mission::safety::read_safety_snapshot(&mut g1, &opts.limits).await.unwrap();
    assert_eq!(snap.all_players.len(), 1);
    assert_eq!(
        snap.all_players[0].target_shield.as_ref().map(|r| r.state),
        Some(ShieldState::Raised)
    );
    let (out, shots) = drill(&mut g1, json!({"pilot": 42001, "max_shots": 1, "watch_s": 0.0}), opts.clone()).await;
    let out = out.expect("holding fire for raised shield should finish cleanly");
    assert_eq!(out["shots_fired"], 0);
    assert_eq!(out["held_for_shield"]["state"], "raised");
    assert!(shots.is_empty());
    assert!(opts.progress.value().get("breaks_off_from").is_none(), "holding fire must not trigger breaks_off_from");

    // 2. Stale reading (> 30 s) resolves to unknown and does NOT stop an attack.
    write_shield("raised", 35_000);
    let mut g2 = range(&[]);
    g2.npcs.push(Npc::player("p-stale", "TargetPilot", 42001, add(SHIP, [0.0, 14_000.0, 0.0])));
    let (out, shots) = drill(&mut g2, json!({"pilot": 42001, "max_shots": 1}), opts.clone()).await;
    assert_eq!(out.unwrap()["shots_fired"], 1);
    assert_eq!(shots.len(), 1);

    // 3. Lowered reading allows opening fire immediately.
    write_shield("lowered", 1_000);
    let mut g3 = range(&[]);
    g3.npcs.push(Npc::player("p-low", "TargetPilot", 42001, add(SHIP, [0.0, 14_000.0, 0.0])));
    let (out, shots) = drill(&mut g3, json!({"pilot": 42001, "max_shots": 1}), opts.clone()).await;
    assert_eq!(out.unwrap()["shots_fired"], 1);
    assert_eq!(shots.len(), 1);

    // 4. hunt_players skips a flying solo target whose shield is raised.
    write_shield("raised", 1_000);
    let mut g4 = range(&[]);
    let mut flyer = Npc::player("p-hunt-shield", "TargetPilot", 42001, add(SHIP, [0.0, 14_000.0, 0.0]));
    flyer.velocity = [40.0, 0.0, 0.0];
    g4.npcs.push(flyer);
    let mut hunt_opts = RunOptions::by(LocalOverlay { never_attack: Some(vec![]), ..LocalOverlay::default() });
    hunt_opts.limits.self_character_id = Some(OUR_PILOT);
    hunt_opts.limits.shield_feed = Some(Arc::new(ShieldFeed::new(shields_path.clone())));
    let hunt_step: gmind_mission::step::Step = serde_json::from_value(json!({
        "do": "kite_drill",
        "hunt_players": true,
        "watch_s": 2.0,
        "max_shots": 1
    }))
    .unwrap();
    let hunt_out = g4
        .share(async |mut link| execute_step(&mut link, &hunt_step, 0.0, &hunt_opts).await)
        .await
        .unwrap();
    assert_eq!(hunt_out["shots_fired"], 0);
    assert!(
        hunt_out["why"].as_str().unwrap_or("").contains("target shield is raised"),
        "expected raised-shield skip reason, got {hunt_out}"
    );

    // 5. shoot_back holds fire on a raised shield and fires once the reading lowers.
    write_shield("raised", 1_000);
    let mut g5 = range(&[]);
    g5.gun.as_mut().unwrap().online_s = 0.0;
    g5.npcs.push(Npc::player("p-back", "TargetPilot", 42001, add(SHIP, [0.0, 14_000.0, 0.0])));
    let fb_opts = opts.clone();
    for _ in 0..4 {
        let _ = shoot_back(&mut g5, &json!(RAILGUN_ID), "p-back", None, 200.0, &fb_opts).await.unwrap();
        tokio::time::advance(Duration::from_millis(350)).await;
        g5.time_s += 0.35;
    }
    let held = shoot_back(&mut g5, &json!(RAILGUN_ID), "p-back", None, 200.0, &fb_opts).await.unwrap();
    assert_eq!(held["fired"], false);
    assert_eq!(held["why"], "target_shield_raised");

    write_shield("lowered", 1_000);
    tokio::time::advance(Duration::from_millis(350)).await;
    g5.time_s += 0.35;
    let fired = shoot_back(&mut g5, &json!(RAILGUN_ID), "p-back", None, 200.0, &fb_opts).await.unwrap();
    assert_eq!(fired["fired"], true, "expected shoot_back to fire once shield lowered: {fired}");
}

#[tokio::test(start_paused = true)]
async fn pilot_drill_with_moves_closes_from_beyond_max_range_and_respects_other_threats() {
    let mut opts = RunOptions::by(LocalOverlay { never_attack: Some(vec![]), ..LocalOverlay::default() });
    opts.limits.self_character_id = Some(OUR_PILOT);

    // 1. Target pilot listed at 55 km (beyond default 45 km max_range_m) with moves (so min_range_m is None):
    // drill moves up to the moves standoff distance and fires without needing max_range_m or move_up_m edits.
    let mut g1 = by_rules(range(&[]));
    g1.npcs.push(Npc::player("p-far", "FarTarget", 42001, add(SHIP, [0.0, 55_000.0, 0.0])));
    let fields = json!({
        "pilot": 42001,
        "max_range_m": 45_000.0,
        "max_shots": 1,
        "moves": ["when hull < 40%: leave", "otherwise: keep 20 km, circle"],
    });
    let (out, shots, log) = drill_and_log(&mut g1, fields.clone(), opts.clone()).await;
    let out = out.unwrap_or_else(|e| panic!("far pilot drill should close and fire: {e:#}"));
    assert_eq!(out["shots_fired"], 1, "expected 1 shot after closing from 55 km: {out}");
    assert_eq!(shots.len(), 1);
    let moved_up = decisions(&log, "drill_moves_up");
    assert!(!moved_up.is_empty(), "expected drill_moves_up decision when closing from 55 km");
    assert!(moved_up[0]["from_m"].as_f64().unwrap_or(0.0) >= 50_000.0, "{moved_up:?}");
    assert!((moved_up[0]["standoff_m"].as_f64().unwrap_or(0.0) - 20_000.0).abs() < 1_000.0, "{moved_up:?}");

    // 2. Same target at 55 km, but surrounded by a dangerous pack of non-target players near the approach point:
    // safety check on others around refuses to move up into them.
    let mut g2 = by_rules(range(&[]));
    g2.npcs.push(Npc::player("p-far", "FarTarget", 42001, add(SHIP, [0.0, 55_000.0, 0.0])));
    for i in 0..4 {
        g2.npcs.push(Npc::player(
            Box::leak(format!("guard-{i}").into_boxed_str()),
            Box::leak(format!("Guard{i}").into_boxed_str()),
            50_000 + i as u64,
            add(SHIP, [1_000.0 * i as f64, 35_000.0, 0.0]),
        ));
    }
    let fields_safe = json!({
        "pilot": 42001,
        "max_range_m": 45_000.0,
        "max_shots": 1,
        "watch_s": 0.5,
        "moves": ["when hull < 40%: leave", "otherwise: keep 20 km, circle"],
    });
    let (out2, shots2, log2) = drill_and_log(&mut g2, fields_safe.clone(), opts.clone()).await;
    assert!(out2.is_err() || out2.as_ref().is_ok_and(|v| v["shots_fired"] == 0), "must not fire into trap: {out2:?}");
    assert!(shots2.is_empty());
    assert!(
        !decisions(&log2, "drill_cannot_move_up").is_empty(),
        "expected drill_cannot_move_up when dangerous non-target players guard the approach point"
    );

    // 3. When snap.danger is None (keep_distance = true), still enforce player_clearance_m against
    // non-target players near the approach point instead of skipping the check.
    let mut g3 = by_rules(range(&[]));
    g3.npcs.push(Npc::player("p-far", "FarTarget", 42001, add(SHIP, [0.0, 55_000.0, 0.0])));
    g3.npcs.push(Npc::player("guard-0", "Guard0", 50_000, add(SHIP, [0.0, 35_000.0, 0.0])));
    let mut keep_dist_opts = opts.clone();
    keep_dist_opts.limits.keep_distance = true;
    keep_dist_opts.limits.player_clearance_m = 25_000.0;
    let (out3, shots3, log3) = drill_and_log(&mut g3, fields_safe, keep_dist_opts).await;
    assert!(out3.is_err() || out3.as_ref().is_ok_and(|v| v["shots_fired"] == 0), "must refuse without Leap model: {out3:?}");
    assert!(shots3.is_empty());
    assert!(
        !decisions(&log3, "drill_cannot_move_up").is_empty(),
        "expected drill_cannot_move_up when keep_distance leaves snap.danger None and a player guards approach point"
    );

    // 4. Target listed beyond TRAVEL_MAX_M (2,000 km) steps in <= TRAVEL_MAX_M legs instead of crashing fly_point.
    let mut g4 = by_rules(range(&[]));
    g4.sun_k = 100.0;
    g4.sunny_k = 100.0;
    g4.npcs.push(Npc::player("p-very-far", "VeryFarTarget", 42001, add(SHIP, [0.0, 2_200_000.0, 0.0])));
    let (out4, shots4, log4) = drill_and_log(&mut g4, fields, opts).await;
    let out4 = out4.unwrap_or_else(|e| panic!("pilot drill beyond TRAVEL_MAX_M should close in legs without crashing: {e:#}"));
    assert_eq!(out4["shots_fired"], 1, "expected 1 shot after multi-leg close-in: {out4}");
    assert_eq!(shots4.len(), 1);
    assert!(decisions(&log4, "drill_moves_up").len() >= 2, "expected >= 2 move-up legs for 2,200 km");
}

#[tokio::test(start_paused = true)]
async fn kite_drill_caps_firing_at_weapon_slug_reach_and_logs_summary_on_early_exits() {
    // 1. Early preflight/setup error (missing weapon) still logs drill_summary with reason.
    let mut g2 = range(&[]);
    g2.npcs = vec![Npc::player("p-target", "TargetPilot", 42001, add(SHIP, [0.0, 14_000.0, 0.0]))];
    let dir2 = tempfile::tempdir().unwrap();
    let log_path2 = dir2.path().join("watch.ndjson");
    let sink2 = LogSink::spawn(&log_path2, "gmind-test").unwrap();
    let mut opts2 = pilot_options(Some(vec![]), Some(pilot_policy("TargetPilot", 0.0, 3_600)));
    opts2.log = Some(sink2.clone());
    let step2: gmind_mission::step::Step =
        serde_json::from_value(json!({"do": "kite_drill", "pilot": 42001, "weapon": "Plasma Lance", "max_shots": 1}))
            .unwrap();
    let res2 = g2.share(async |mut link| execute_step(&mut link, &step2, 0.0, &opts2).await).await;
    sink2.flush();
    assert!(res2.is_err(), "expected missing weapon error");
    let log2: Vec<Value> = std::fs::read_to_string(&log_path2)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let summaries2 = decisions(&log2, "drill_summary");
    assert_eq!(summaries2.len(), 1, "early error must still log drill_summary: {summaries2:?}");
    assert_eq!(summaries2[0]["shots_fired"], 0);
    assert!(
        summaries2[0]["ended"].as_str().unwrap_or("").contains("weapon not fitted"),
        "{}",
        summaries2[0]
    );

    // 2. hunt_players with no valid target logs drill_summary with skip reason.
    let mut g3 = range(&[]);
    let dir3 = tempfile::tempdir().unwrap();
    let log_path3 = dir3.path().join("watch.ndjson");
    let sink3 = LogSink::spawn(&log_path3, "gmind-test").unwrap();
    let mut opts3 = pilot_options(Some(vec![]), Some(pilot_policy("TargetPilot", 0.0, 3_600)));
    opts3.log = Some(sink3.clone());
    let step3: gmind_mission::step::Step =
        serde_json::from_value(json!({"do": "kite_drill", "hunt_players": true, "max_shots": 1})).unwrap();
    let res3 = g3.share(async |mut link| execute_step(&mut link, &step3, 0.0, &opts3).await).await;
    sink3.flush();
    assert!(res3.is_ok(), "{res3:?}");
    let log3: Vec<Value> = std::fs::read_to_string(&log_path3)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let summaries3 = decisions(&log3, "drill_summary");
    assert_eq!(summaries3.len(), 1, "hunt_players none must log drill_summary: {summaries3:?}");
    assert_eq!(summaries3[0]["shots_fired"], 0);

    // 3. Even when max_range_m is set to 200 km (beyond Railgun 45 km slug reach), the drill never fires
    //    past 45 km: it moves up inside slug reach first and fires from there.
    let mut g4 = by_rules(range(&[]));
    g4.npcs.push(Npc::player("p-wide", "WideRangeTarget", 42001, add(SHIP, [0.0, 55_000.0, 0.0])));
    let mut opts4 = RunOptions::by(LocalOverlay { never_attack: Some(vec![]), ..LocalOverlay::default() });
    opts4.limits.self_character_id = Some(OUR_PILOT);
    let (out4, shots4, log4) = drill_and_log(
        &mut g4,
        json!({
            "pilot": 42001,
            "max_range_m": 200_000.0,
            "max_shots": 1,
            "moves": ["when distance > 17 km: close to 16 km", "otherwise: hold"],
        }),
        opts4,
    )
    .await;
    let out4 = out4.unwrap_or_else(|e| panic!("wide max_range_m drill should move up inside slug reach and fire: {e:#}"));
    assert_eq!(out4["shots_fired"], 1, "{out4}");
    assert_eq!(shots4.len(), 1);
    assert!(
        shots4[0]["range_m"].as_f64().unwrap_or(999_999.0) <= 45_000.0,
        "must never fire Railgun beyond 45 km slug reach: {}",
        shots4[0]
    );
    assert!(
        !decisions(&log4, "drill_moves_up").is_empty(),
        "expected drill_moves_up before firing when target is 55 km away despite max_range_m=200 km"
    );
}

#[tokio::test(start_paused = true)]
async fn two_guns_stop_wasting_slugs_on_an_unseen_enclosing_sphere_and_resume_when_a_round_clears() {
    // Case 1: Two Railguns firing from ~37 km at three stationary targets spread > 15 km apart inside an unseen
    // enclosing bounding sphere (radius 44.8 km centered at [0, 56 km, 0]; ship is at [0, 0, 0] outside the sphere).
    // Even though both guns cycle faster than flight_s + TOLD_WITHIN_S, the unproved-spot cap holds Spot 0 Target 1
    // to 2 slugs, probes Spot 0 Target 2 (> 15 km away) with 1 slug, blocks Target 3 from that spot without firing,
    // and then probes each of the 3 go_round angles with 1 slug apiece (6 slugs total instead of 11+).
    let mut game = two_guns(&[
        [0.0, 36_000.0, 0.0],
        [18_000.0, 36_000.0, 0.0],
        [-18_000.0, 36_000.0, 0.0],
    ]);
    for npc in &mut game.npcs {
        npc.seen_s = Some(-10.0);
    }
    let sphere_center = add(SHIP, [0.0, 56_000.0, 0.0]);
    for gun in [&mut game.gun, &mut game.second_gun] {
        let g = gun.as_mut().unwrap();
        g.loaded = 20;
        g.cycle_s = 4.5;
        g.walls = vec![(sphere_center, 44_800.0)];
    }
    let (out, _, log) = drill_and_log(&mut game, json!({"max_shots": 40, "max_range_m": 43_000.0}), RunOptions::default()).await;
    let out = out.unwrap();
    assert_eq!((&out["shots_fired"], &out["hits"]), (&json!(6), &json!(0)), "{out}");
    assert_eq!(decisions(&log, "drill_goes_round").len(), 3);
    assert!(
        out["ended"]
            .as_str()
            .is_some_and(|s| s.starts_with("line blocked by what no look shows:")),
        "{out}"
    );

    // Case 2: A smaller unseen wall only blocks the initial line from Spot 0; after go_round #1 clears it, the single
    // probe slug hits, clears the unseen-blocker latch, and both guns resume full multi-gun firing to kill the target.
    let mut clear_game = two_guns(&[[0.0, 20_000.0, 0.0]]);
    clear_game.npcs[0].hull = 2_000.0;
    let wall_center = add(SHIP, [0.0, 10_000.0, 0.0]);
    for gun in [&mut clear_game.gun, &mut clear_game.second_gun] {
        let g = gun.as_mut().unwrap();
        g.loaded = 20;
        g.cycle_s = 4.5;
        g.walls = vec![(wall_center, 1_500.0)];
    }
    let (out2, shots2, log2) =
        drill_and_log(&mut clear_game, json!({"max_kills": 1, "max_shots": 20}), RunOptions::default()).await;
    let out2 = out2.unwrap();
    assert_eq!(out2["ended"], "enough targets destroyed", "{out2}");
    assert_eq!(decisions(&log2, "drill_goes_round").len(), 1);
    let missed: Vec<_> = shots2.iter().filter(|s| s["hit"] == false).collect();
    assert_eq!(missed.len(), 2, "only the 2 initial probe slugs at Spot 0 should miss: {shots2:?}");
    let hit_guns: std::collections::HashSet<_> = shots2
        .iter()
        .filter(|s| s["hit"] == true)
        .map(|s| s["module_id"].to_string())
        .collect();
    assert_eq!(hit_guns.len(), 2, "both guns must resume firing once the post-round probe hits: {shots2:?}");
}

#[tokio::test(start_paused = true)]
async fn stale_in_flight_slugs_do_not_corrupt_spot_blocks_and_proved_spot_probes_after_block() {
    // 1. Proved spot (kills Target A on +X in 2 shots, leaving cap for 4 shots), then two guns fire >= 3 slugs
    //    into blocked Target B on +Y at 40 km before Shots 1 and 2 time out as unmet, while Target C on +Z
    //    (> 15 km from B) has a clear line. Stale Shots 3+ toward B resolving after block_beside(B) must neither
    //    duplicate drill_line_blocked(B) nor bump spot_unmet_blocks to wipe out open Target C.
    let mut g1 = two_guns(&[
        [12_000.0, 0.0, 0.0],   // npc-1: Target A (clear on +X, proves Spot 0 without putting its wreck on +Y)
        [0.0, 40_000.0, 0.0],   // npc-2: Target B (behind unseen wall at 40 km)
        [0.0, 0.0, 41_000.0],   // npc-3: Target C (clear, > 15 km from B)
    ]);
    g1.npcs[0].kind = "Caird";
    for npc in &mut g1.npcs {
        npc.seen_s = Some(-10.0);
        npc.hull = 300.0;
    }
    for gun in [&mut g1.gun, &mut g1.second_gun] {
        let g = gun.as_mut().unwrap();
        g.loaded = 20;
        g.cycle_s = 3.5;
        g.walls = vec![(add(SHIP, [0.0, 24_000.0, 0.0]), 1_500.0)];
    }
    let (out1, shots1, log1) = drill_and_log(
        &mut g1,
        json!({"types": ["Caird", "Frail Mycena"], "max_kills": 2, "max_shots": 30, "max_range_m": 43_000.0}),
        RunOptions::default(),
    )
    .await;
    let out1 = out1.unwrap();
    assert_eq!(out1["ended"], "enough targets destroyed", "{out1}");
    assert_eq!(out1["kills"], 2, "{out1}");
    let shots_b: Vec<_> = shots1.iter().filter(|s| s["target_ball_id"] == "npc-2").collect();
    assert!(shots_b.len() >= 3, "expected >= 3 in-flight shots on proved spot before B blocks: {shots_b:?}");
    let blocked_b: Vec<_> = decisions(&log1, "drill_line_blocked")
        .into_iter()
        .filter(|d| d["target_ball_id"] == "npc-2")
        .collect();
    assert_eq!(blocked_b.len(), 1, "stale slugs must not duplicate drill_line_blocked(npc-2): {blocked_b:?}");
    let blocked_c: Vec<_> = decisions(&log1, "drill_line_blocked")
        .into_iter()
        .filter(|d| d["target_ball_id"] == "npc-3")
        .collect();
    assert!(blocked_c.is_empty(), "open Target C must not be falsely blocked by stale B slugs: {blocked_c:?}");
    assert!(
        shots1.iter().any(|s| s["target_ball_id"] == "npc-3" && s["hit"] == true),
        "Target C must be engaged and hit: {shots1:?}"
    );

    // 2. Proved spot (kills Target A on +X), then Target B blocks (setting unmet_blocked = true while spot_proved
    //    is still true), and Target C (> 15 km away) is ALSO behind an unseen wall. Probing Target C must
    //    fire only 1 slug (probe_limit checks unmet_blocked before spot_proved), NOT an unrestricted volley.
    let mut g2 = two_guns(&[
        [12_000.0, 0.0, 0.0],   // npc-1: Target A (clear on +X, proves Spot 0)
        [0.0, 40_000.0, 0.0],   // npc-2: Target B (behind unseen wall #1)
        [0.0, 0.0, 41_000.0],   // npc-3: Target C (behind unseen wall #2, > 15 km from B)
    ]);
    g2.npcs[0].kind = "Caird";
    for npc in &mut g2.npcs {
        npc.seen_s = Some(-10.0);
        npc.hull = 300.0;
    }
    for gun in [&mut g2.gun, &mut g2.second_gun] {
        let g = gun.as_mut().unwrap();
        g.loaded = 20;
        g.cycle_s = 3.5;
        g.walls = vec![
            (add(SHIP, [0.0, 24_000.0, 0.0]), 1_500.0),
            (add(SHIP, [0.0, 0.0, 24_000.0]), 1_500.0),
        ];
    }
    let (out2, shots2, log2) = drill_and_log(
        &mut g2,
        json!({"types": ["Caird", "Frail Mycena"], "max_kills": 3, "max_shots": 30, "max_range_m": 43_000.0}),
        RunOptions::default(),
    )
    .await;
    let out2 = out2.unwrap();
    // Before go_round, Target C should take only 1 probe slug (not a multi-slug volley) before blocking.
    let first_round_ms = decisions(&log2, "drill_goes_round")
        .first()
        .and_then(|d| d["ts_ms"].as_u64());
    let c_before_round: Vec<_> = shots2
        .iter()
        .filter(|s| {
            s["target_ball_id"] == "npc-3"
                && s["hit"] == false
                && first_round_ms.is_none_or(|t| s["fired_ms"].as_u64().unwrap_or(u64::MAX) <= t)
        })
        .collect();
    assert_eq!(
        c_before_round.len(),
        1,
        "proved spot after blocked B must probe C with exactly 1 slug: {c_before_round:?} ({out2})"
    );

    // 3. Stale Spot-0 in-flight slug resolving after go_round must not burn Spot 1 before Spot 1 fires.
    let mut g3 = two_guns(&[
        [12_000.0, 0.0, 0.0],   // npc-1: Target A (clear on +X, proves Spot 0)
        [0.0, 40_000.0, 0.0],   // npc-2: Target B (behind small wall from Spot 0, clear after 1 go_round)
    ]);
    g3.npcs[0].kind = "Caird";
    for npc in &mut g3.npcs {
        npc.seen_s = Some(-10.0);
        npc.hull = 300.0;
    }
    for gun in [&mut g3.gun, &mut g3.second_gun] {
        let g = gun.as_mut().unwrap();
        g.loaded = 20;
        g.cycle_s = 3.5;
        g.walls = vec![(add(SHIP, [0.0, 20_000.0, 0.0]), 1_500.0)];
    }
    let (out3, shots3, log3) = drill_and_log(
        &mut g3,
        json!({"types": ["Caird", "Frail Mycena"], "max_kills": 2, "max_shots": 30, "max_range_m": 43_000.0}),
        RunOptions::default(),
    )
    .await;
    let out3 = out3.unwrap();
    assert_eq!(out3["ended"], "enough targets destroyed", "{out3}");
    assert!(
        shots3.iter().filter(|s| s["target_ball_id"] == "npc-2" && s["hit"] == false).count() >= 3,
        "expected >= 3 stale Spot-0 misses on B before go_round: {shots3:?}"
    );
    assert_eq!(
        decisions(&log3, "drill_goes_round").len(),
        1,
        "stale Spot-0 slugs must not burn Spot 1 into a second go_round"
    );
}

#[tokio::test(start_paused = true)]
async fn opportunistic_pilot_drill_switches_only_to_verified_good_odds_unshielded_solo_target() {
    use gmind_mission::shields::ShieldFeed;

    let flying_bystander = |id: &'static str, name: &'static str, pid: u64| {
        let mut npc = Npc::player(id, name, pid, add(SHIP, [0.0, 18_000.0, 0.0]));
        npc.velocity = [35.0, 0.0, 0.0];
        npc
    };
    let good_policy = pilot_policy("TargetPilot", 0.0, 3_600);
    let make_opts = |never: Option<Vec<u64>>, policy: Option<Arc<gmind_mission::duel::DuelPolicy>>, shield_feed: Option<Arc<ShieldFeed>>| {
        let mut overlay = LocalOverlay { never_attack: never, ..LocalOverlay::default() };
        overlay.pilot_hours.insert("42002".into(), 50.0);
        let mut opts = RunOptions::by(overlay);
        opts.limits.duel_policy = policy;
        opts.limits.shield_feed = shield_feed;
        opts.limits.self_character_id = Some(OUR_PILOT);
        opts
    };

    let step_json = json!({
        "weapon": "Railgun",
        "pilot": 42001,
        "opportunistic": true,
        "min_hours": 20.0,
        "max_shots": 1,
        "max_range_m": 45_000.0
    });

    // 1. Primary pilot 42001 is gone, TargetPilot (42002) is flying solo, unshielded, with good duel policy -> switches and fires!
    let mut g1 = range(&[]);
    g1.npcs = vec![flying_bystander("p-2", "TargetPilot", 42002)];
    let (out1, shots1, log1) = drill_and_log(&mut g1, step_json.clone(), make_opts(Some(vec![]), Some(good_policy.clone()), None)).await;
    let out1 = out1.expect("opportunistic drill should engage qualifying bystander");
    assert_eq!(shots1.len(), 1, "should fire 1 shot at switched target: {out1}");
    assert_eq!(shots1[0]["target_ball_id"], "p-2");
    let switches = decisions(&log1, "target_switch");
    assert_eq!(switches.len(), 1, "expected target_switch decision: {log1:?}");
    assert_eq!(switches[0]["original_pilot"], 42001);
    assert_eq!(switches[0]["new_pilot"], 42002);

    let fail_step: gmind_mission::step::Step = serde_json::from_value(json!({
        "do": "kite_drill",
        "weapon": "Railgun",
        "pilot": 42001,
        "opportunistic": true,
        "min_hours": 20.0,
        "max_shots": 1,
        "max_range_m": 45_000.0
    }))
    .unwrap();

    // 2. Without a duel policy, opportunistic switch does not fire and ends cleanly as target_absent.
    let mut g2 = range(&[]);
    g2.npcs = vec![flying_bystander("p-2", "TargetPilot", 42002)];
    let opts2 = make_opts(Some(vec![]), None, None);
    let out2 = g2.share(async |mut link| execute_step(&mut link, &fail_step, 0.0, &opts2).await).await.unwrap();
    let why2 = out2["why"].as_str().unwrap_or("");
    assert!(
        g2.gun.as_ref().unwrap().shots.is_empty() && out2["ended"] == "target_absent" && why2.contains("duel policy"),
        "{out2}"
    );

    // 3. Shielded bystander is refused (even when flying, as soon as the fresh shield feed says raised).
    let dir = tempfile::tempdir().unwrap();
    let shields_path = dir.path().join("shields.json");
    // Account for simulated scan_until_target time before opportunistic fallback checks the feed.
    let fresh_ms = gmind_mission::daemon::now_ms() + 120_000;
    std::fs::write(
        &shields_path,
        json!({
            "schema": "ghost.shields.v1",
            "written_ms": fresh_ms,
            "ships": [{
                "pilot_id": 42002,
                "ship": "TargetPilot",
                "shield": "raised",
                "read_ms": fresh_ms,
                "power_until_ms": fresh_ms + 300_000
            }]
        })
        .to_string(),
    )
    .unwrap();
    let feed = Arc::new(ShieldFeed::new(shields_path));
    let mut g3 = range(&[]);
    g3.npcs = vec![flying_bystander("p-2", "TargetPilot", 42002)];
    let opts3 = make_opts(Some(vec![]), Some(good_policy.clone()), Some(feed));
    let out3 = g3.share(async |mut link| execute_step(&mut link, &fail_step, 0.0, &opts3).await).await.unwrap();
    let why3 = out3["why"].as_str().unwrap_or("");
    assert!(
        g3.gun.as_ref().unwrap().shots.is_empty() && out3["ended"] == "target_absent" && why3.contains("shield"),
        "{out3}"
    );

    // 4. Bystander on never_attack is refused.
    let mut g4 = range(&[]);
    g4.npcs = vec![flying_bystander("p-2", "TargetPilot", 42002)];
    let opts4 = make_opts(Some(vec![42002]), Some(good_policy), None);
    let out4 = g4.share(async |mut link| execute_step(&mut link, &fail_step, 0.0, &opts4).await).await.unwrap();
    let why4 = out4["why"].as_str().unwrap_or("");
    assert!(
        g4.gun.as_ref().unwrap().shots.is_empty() && out4["ended"] == "target_absent" && why4.contains("never_attack"),
        "{out4}"
    );
}

#[tokio::test(start_paused = true)]
async fn dynamic_hunt_picks_fairest_duel_odds_skips_protected_and_continues_to_next_look() {
    let until_s = (now_ms() / 1_000).saturating_add(3_600);
    let duel_policy = Arc::new(
        gmind_mission::duel::DuelPolicy::from_json_str(
            &json!({
                "schema": "ghost.duel_policy.v1",
                "valid_until_utc": format!("unix:{until_s}"),
                "gate": {"min_p10_win": 0.50, "max_p90_lose": 0.25},
                "strategies": {
                    "safe_kite": ["otherwise: keep 14 km"],
                    "risky_kite": ["otherwise: keep 14 km"]
                },
                "openings": {
                    "ToughPilot": {
                        "pilot": "ToughPilot",
                        "opens": [{"max_range_m": 45_000.0, "ways": [
                            {"way": "risky_kite", "kills": [0.65], "dies": [0.18], "retreat_hp_frac": 0.40}
                        ]}]
                    },
                    "FairPilot": {
                        "pilot": "FairPilot",
                        "opens": [{"max_range_m": 45_000.0, "ways": [
                            {"way": "safe_kite", "kills": [0.95], "dies": [0.02], "retreat_hp_frac": 0.40}
                        ]}]
                    },
                    "BadOddsPilot": {
                        "pilot": "BadOddsPilot",
                        "opens": [{"max_range_m": 45_000.0, "ways": [
                            {"way": "risky_kite", "kills": [0.20], "dies": [0.70], "retreat_hp_frac": 0.40}
                        ]}]
                    }
                }
            })
            .to_string(),
        )
        .unwrap(),
    );

    let flying_at = |id: &'static str, pilot: &'static str, pid: u64, offset: Vec3| {
        let mut npc = Npc::player(id, pilot, pid, add(SHIP, offset));
        npc.velocity = [0.0, 0.0, 40.0];
        npc.hull = 200.0;
        npc
    };

    // 1. Multiple strangers in view: 1 on sibling never-attack.json, 1 baby (< 20h), 1 tougher odds
    //    (18% loss), and 1 fairest odds (2% loss, farther away than ToughPilot).
    //    Hunt must skip protected and baby, pick FairPilot first despite being farther, kill it,
    //    and go on to the next look to engage ToughPilot.
    let mut overlay = LocalOverlay {
        sibling_never_attack: vec![42010],
        ..LocalOverlay::default()
    };
    overlay.pilot_hours.insert("42011".into(), 5.0);
    overlay.pilot_hours.insert("42012".into(), 50.0);
    overlay.pilot_hours.insert("42013".into(), 50.0);
    let mut opts = RunOptions::by(overlay);
    opts.limits.duel_policy = Some(duel_policy.clone());
    opts.limits.self_character_id = Some(OUR_PILOT);

    let hunt_step: gmind_mission::step::Step = serde_json::from_value(json!({
        "do": "kite_drill",
        "hunt_players": true,
        "min_hours": 20.0,
        "watch_s": 5.0,
        "max_shots": 12,
        "max_kills": 2,
        "loot_kills": false
    }))
    .unwrap();

    let mut game = range(&[]);
    game.npcs = vec![
        flying_at("p-protected", "FairPilot", 42010, [-12_000.0, 0.0, 0.0]),
        flying_at("p-baby", "FairPilot", 42011, [0.0, -12_500.0, 0.0]),
        flying_at("p-tough", "ToughPilot", 42012, [13_000.0, 0.0, 0.0]),
        flying_at("p-fair", "FairPilot", 42013, [0.0, 18_000.0, 0.0]),
    ];
    let out = game
        .share(async |mut link| execute_step(&mut link, &hunt_step, 0.0, &opts).await)
        .await
        .unwrap();
    let engagements = out["engagements"]
        .as_array()
        .unwrap_or_else(|| panic!("expected multiple engagements, got: {out}"));
    assert_eq!(engagements.len(), 2, "expected hunt to kill fairest then continue to second target: {out}");
    assert_eq!(engagements[0]["pilot"], json!(42013), "fairest odds target (2% loss) must be picked first: {out}");
    assert_eq!(engagements[1]["pilot"], json!(42012), "second look must engage remaining qualifying target: {out}");
    assert_eq!(out["kills"], json!(2), "{out}");

    // 2. Ordered attack (explicit pilot) on never_attack + bad duel odds advises without blocking.
    let mut ordered_overlay = LocalOverlay {
        never_attack: Some(vec![42014]),
        ..LocalOverlay::default()
    };
    ordered_overlay.pilot_hours.insert("42014".into(), 1.0);
    let mut ordered_opts = RunOptions::by(ordered_overlay);
    ordered_opts.limits.duel_policy = Some(duel_policy);
    ordered_opts.limits.self_character_id = Some(OUR_PILOT);
    let ordered_step: gmind_mission::step::Step = serde_json::from_value(json!({
        "do": "kite_drill",
        "pilot": 42014,
        "watch_s": 5.0,
        "max_shots": 1
    }))
    .unwrap();
    let mut game2 = range(&[]);
    game2.npcs = vec![flying_at("p-ordered", "BadOddsPilot", 42014, [0.0, 14_000.0, 0.0])];
    let out2 = game2
        .share(async |mut link| execute_step(&mut link, &ordered_step, 0.0, &ordered_opts).await)
        .await
        .unwrap();
    assert_eq!(out2["shots_fired"], json!(1), "ordered attack must not be blocked by never_attack or duel odds: {out2}");

    // 3. Parked fairer candidate (seen immediately) must not starve a staggered flying second
    //    candidate (seen 1.5 s later) when the parked candidate resets its sampling window.
    let mut parked_fair = flying_at("p-parked-fair", "FairPilot", 42015, [0.0, 14_000.0, 0.0]);
    parked_fair.velocity = [0.0, 0.0, 0.0];
    let mut staggered_flying = flying_at("p-flying-tough", "ToughPilot", 42016, [15_000.0, 0.0, 0.0]);
    staggered_flying.seen_s = Some(1.5);
    let mut parked_overlay = LocalOverlay {
        never_attack: Some(vec![]),
        ..LocalOverlay::default()
    };
    parked_overlay.pilot_hours.insert("42015".into(), 50.0);
    parked_overlay.pilot_hours.insert("42016".into(), 50.0);
    let mut parked_opts = RunOptions::by(parked_overlay);
    parked_opts.limits.duel_policy = Some(opts.limits.duel_policy.clone().unwrap());
    parked_opts.limits.self_character_id = Some(OUR_PILOT);
    let staggered_step: gmind_mission::step::Step = serde_json::from_value(json!({
        "do": "kite_drill",
        "hunt_players": true,
        "min_hours": 20.0,
        "watch_s": 8.0,
        "max_shots": 1,
        "loot_kills": false
    }))
    .unwrap();
    let mut game3 = range(&[]);
    game3.npcs = vec![parked_fair, staggered_flying];
    let out3 = game3
        .share(async |mut link| execute_step(&mut link, &staggered_step, 0.0, &parked_opts).await)
        .await
        .unwrap();
    assert_eq!(out3["pilot"], json!(42016), "parked fairer target must not starve staggered flying target: {out3}");
    assert_eq!(out3["shots_fired"], json!(1), "{out3}");
}

#[tokio::test(start_paused = true)]
async fn kite_drill_hunt_default_skips_babies_and_creche_new_spawns_without_hour_floors() {
    let way = json!({"way": "hold", "retreat_hp_frac": 0.4, "kills": [1.0, 1.0, 1.0], "dies": [0.0, 0.0, 0.0]});
    let duel_policy = Arc::new(
        gmind_mission::duel::DuelPolicy::from_json_str(
            &json!({
                "schema": gmind_mission::duel::DUEL_POLICY_SCHEMA,
                "valid_until_utc": "unix:9999999999",
                "strategies": {"hold": ["otherwise: hold"]},
                "openings": {
                    "BabyPilot": {"pilot": "BabyPilot", "baby": true, "opens": [{"max_range_m": 45_000.0, "ways": [way]}]},
                    "NewSpawn": {"pilot": "NewSpawn", "new_spawn": true, "opens": [{"max_range_m": 45_000.0, "ways": [way]}]},
                    "Veteran": {"pilot": "Veteran", "opens": [{"max_range_m": 45_000.0, "ways": [way]}]}
                }
            })
            .to_string(),
        )
        .unwrap(),
    );

    let flying_at = |id: &'static str, name: &'static str, pid: u64, off: Vec3| {
        let mut npc = Npc::player(id, name, pid, add(SHIP, off));
        npc.velocity = [40.0, 0.0, 0.0];
        npc
    };
    let make_opts = || {
        // No pilot_hours populated and no min_hours on the step: hours played protect nobody by default.
        let overlay = LocalOverlay { never_attack: Some(vec![]), ..LocalOverlay::default() };
        let mut opts = RunOptions::by(overlay);
        opts.limits.duel_policy = Some(duel_policy.clone());
        opts.limits.self_character_id = Some(OUR_PILOT);
        opts
    };
    let hunt_step: gmind_mission::step::Step = serde_json::from_value(json!({
        "do": "kite_drill",
        "hunt_players": true,
        "watch_s": 5.0,
        "max_shots": 1,
        "loot_kills": false
    }))
    .unwrap();

    // 1. Baby (openings.baby = true) and brand-new spawn (absent from openings) are skipped even
    //    with default min_hours = 0 and unknown hours, while Veteran (0 recorded hours) is engaged.
    let mut game1 = range(&[]);
    game1.npcs = vec![
        flying_at("p-baby", "BabyPilot", 42020, [-12_000.0, 0.0, 0.0]),
        flying_at("p-unseen", "JustSpawned", 42021, [0.0, -13_000.0, 0.0]),
        flying_at("p-vet", "Veteran", 42022, [0.0, 16_000.0, 0.0]),
    ];
    let out1 = game1
        .share(async |mut link| execute_step(&mut link, &hunt_step, 0.0, &make_opts()).await)
        .await
        .unwrap();
    assert_eq!(out1["pilot"], json!(42022), "must skip baby and unseen spawn and pick Veteran: {out1}");
    assert_eq!(out1["shots_fired"], json!(1), "{out1}");
    assert!(
        !game1.calls.contains_key("list_nearby"),
        "baby/veteran grid must not call list_nearby: {:?}",
        game1.calls
    );

    // 2. new_spawn near a Creche structure is skipped; the same new_spawn away from any Creche is engaged.
    let creche_obj = json!({"ball_id": "creche-1", "name": "Creche 01", "type_name": "Creche 01", "distance": 45_000.0});
    let mut game2_at_creche = range(&[]);
    game2_at_creche.extra_nearby.push(creche_obj.clone());
    game2_at_creche.npcs = vec![flying_at("p-new", "NewSpawn", 42023, [0.0, 14_000.0, 0.0])];
    let out2a = game2_at_creche
        .share(async |mut link| execute_step(&mut link, &hunt_step, 0.0, &make_opts()).await)
        .await
        .unwrap();
    assert_eq!(out2a["shots_fired"], json!(0), "new_spawn near Creche must be skipped: {out2a}");
    assert!(out2a["why"].as_str().unwrap_or("").contains("Creche"), "{out2a}");

    let mut game2_open_space = range(&[]);
    game2_open_space.npcs = vec![flying_at("p-new", "NewSpawn", 42023, [0.0, 14_000.0, 0.0])];
    let out2b = game2_open_space
        .share(async |mut link| execute_step(&mut link, &hunt_step, 0.0, &make_opts()).await)
        .await
        .unwrap();
    assert_eq!(out2b["shots_fired"], json!(1), "new_spawn away from Creche must be engaged: {out2b}");
    assert_eq!(out2b["pilot"], json!(42023), "{out2b}");

    // 3. Veteran / Creche camper right beside a Creche structure is still engaged with zero list_nearby calls.
    let mut game3_camper = range(&[]);
    game3_camper.extra_nearby.push(creche_obj);
    game3_camper.npcs = vec![flying_at("p-vet", "Veteran", 42022, [0.0, 14_000.0, 0.0])];
    let out3 = game3_camper
        .share(async |mut link| execute_step(&mut link, &hunt_step, 0.0, &make_opts()).await)
        .await
        .unwrap();
    assert_eq!(out3["shots_fired"], json!(1), "Creche structure must not protect a non-new_spawn target: {out3}");
    assert!(
        !game3_camper.calls.contains_key("list_nearby"),
        "non-new_spawn target must not trigger list_nearby: {:?}",
        game3_camper.calls
    );

    // 4. Ordered attack (explicit pilot) on a baby still fires and logs pilot_attack_advisory.
    let mut game4 = range(&[]);
    game4.npcs = vec![flying_at("p-baby", "BabyPilot", 42020, [0.0, 14_000.0, 0.0])];
    let (out4, _shots, log4) = drill_and_log(
        &mut game4,
        json!({"pilot": 42020, "watch_s": 5.0, "max_shots": 1}),
        make_opts(),
    )
    .await;
    let out4 = out4.unwrap();
    assert_eq!(out4["shots_fired"], json!(1), "ordered attack must advise, not block, on baby: {out4}");
    let adv = decisions(&log4, "pilot_attack_advisory");
    assert!(
        adv.iter().any(|p| p.to_string().contains("baby")),
        "expected baby advisory warning, got: {adv:?}"
    );
}

fn laser_game(count: usize) -> LeapGame {
    let mut game = LeapGame::new(SHIP, [0.0; 3], 0.0);
    game.gear.retain(|(_, name)| *name != "Cutting Laser");
    game.rock = Some((sub(SHIP, [90_000.0, 0.0, 0.0]), 60_000.0));
    game.capacitor_mj = 250.0;
    let mut lasers: Vec<Gun> = (0..count).map(|i| Gun::cutting_laser(200 + i as u64)).collect();
    if !lasers.is_empty() {
        game.gun = Some(lasers.remove(0));
    }
    if !lasers.is_empty() {
        game.second_gun = Some(lasers.remove(0));
    }
    game.extra_guns = lasers;
    game
}

#[tokio::test(start_paused = true)]
async fn cutting_laser_pilot_drill_fires_all_lasers_tracks_moving_target_and_stops_on_kill() {
    // 3 Cutting Lasers (2 online + 1 offline with loaded lens) vs a moving pilot 6 km ahead. How often the beams hit
    // depends on where the ship has to circle, so the pilot stands where that is easy: gunnery is not tested here.
    // The target moves 60 m/s tangentially (~120 m over 2 s, > 25 m hit radius), so continuous
    // `aim_weapon` updates are required to keep hitting and finish the kill.
    let mut game = laser_game(3);
    game.extra_guns[0].online_s = f64::INFINITY;
    let mut target = Npc::player("p-target", "TargetPilot", 42100, add(SHIP, [6_000.0, 0.0, 0.0]));
    target.velocity = [0.0, 60.0, 0.0];
    target.hull = 600.0;
    game.npcs = vec![target];

    let overlay = LocalOverlay { never_attack: Some(vec![]), ..LocalOverlay::default() };
    let mut opts = RunOptions::by(overlay);
    opts.limits.self_character_id = Some(OUR_PILOT);

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("watch.ndjson");
    let sink = LogSink::spawn(&path, "gmind-test").unwrap();
    opts.log = Some(sink.clone());
    opts.signals = Some(game.signals.clone());

    let step: gmind_mission::step::Step = serde_json::from_value(json!({
        "do": "kite_drill",
        "pilot": 42100,
        "weapon": "Cutting Laser",
        "max_kills": 1,
        "watch_s": 10.0,
        "loot_kills": false,
        "offline_after": false
    }))
    .unwrap();

    let out = game
        .share(async |mut link| execute_step(&mut link, &step, 0.0, &opts).await)
        .await
        .unwrap();
    sink.flush();

    assert_eq!(out["kills"], json!(1), "expected kill: {out}");
    assert!(out["hits"].as_u64().unwrap_or(0) >= 15, "expected beam hits: {out}");
    assert!(out["damage"].as_f64().unwrap_or(0.0) >= 600.0, "expected >= 600 dmg: {out}");
    assert!(out["shots_fired"].as_u64().unwrap_or(0) >= 2, "expected multiple lasers fired: {out}");

    let all_guns: Vec<&Gun> = game
        .gun
        .iter()
        .chain(game.second_gun.iter())
        .chain(game.extra_guns.iter())
        .collect();
    assert_eq!(all_guns.len(), 3);
    // At least the 2 initially online lasers fired, updated aim across target movement, and stopped cleanly.
    // The 3rd (offline) laser also gets armed by arm_drill_weapons.
    assert!(all_guns[0].online_s.is_finite() && all_guns[1].online_s.is_finite() && all_guns[2].online_s.is_finite());
    for (idx, g) in all_guns.iter().enumerate() {
        assert!(!g.beam_firing, "laser {idx} must be stopped via stop_weapon on drill end");
        if !g.shots.is_empty() {
            assert!(!g.stops.is_empty(), "laser {idx} fired but never called stop_weapon");
            assert!(g.aims.len() >= 2, "laser {idx} must track moving target with aim_weapon, got {:?}", g.aims);
            let first_aim = g.aims.first().unwrap().1;
            let last_aim = g.aims.last().unwrap().1;
            assert!(
                norm(sub(last_aim, first_aim)) > 1e-3,
                "laser {idx} aim_weapon must follow moving target: first={first_aim:?} last={last_aim:?}"
            );
        }
    }
    assert!(!all_guns[0].shots.is_empty() && !all_guns[1].shots.is_empty(), "both online lasers must fire together");
}

#[tokio::test(start_paused = true)]
async fn cutting_laser_drill_keeps_firing_when_extra_lasers_hit_concurrent_cap() {
    // 5 online Cutting Lasers with a 2-beam concurrent cap (matching 2 Handling Rooms / 0 FCU):
    // refusals on lasers 3..5 must not abort the drill on misfires; lasers 1..2 finish the kill and stop cleanly.
    let mut game = laser_game(5);
    game.max_concurrent_beams = Some(2);
    let mut target = Npc::player("p-cap", "CapTarget", 42101, add(SHIP, [0.0, 7_000.0, 0.0]));
    target.velocity = [30.0, 0.0, 0.0];
    target.hull = 320.0;
    game.npcs = vec![target];

    let overlay = LocalOverlay { never_attack: Some(vec![]), ..LocalOverlay::default() };
    let mut opts = RunOptions::by(overlay);
    opts.limits.self_character_id = Some(OUR_PILOT);

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("watch.ndjson");
    let sink = LogSink::spawn(&path, "gmind-test").unwrap();
    opts.log = Some(sink.clone());
    opts.signals = Some(game.signals.clone());

    let step: gmind_mission::step::Step = serde_json::from_value(json!({
        "do": "kite_drill",
        "pilot": 42101,
        "weapon": "Cutting Laser",
        "max_kills": 1,
        "watch_s": 10.0,
        "loot_kills": false,
        "offline_after": false
    }))
    .unwrap();

    let out = game
        .share(async |mut link| execute_step(&mut link, &step, 0.0, &opts).await)
        .await
        .unwrap();
    sink.flush();
    let log: Vec<Value> = std::fs::read_to_string(&path)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();

    assert_eq!(out["kills"], json!(1), "2 active lasers must finish kill despite extra refusals: {out}");
    assert!(
        decisions(&log, "drill_beam_skipped").len() >= 3,
        "expected drill_beam_skipped for capped lasers 3..5"
    );
    let g0 = game.gun.as_ref().unwrap();
    let g1 = game.second_gun.as_ref().unwrap();
    assert!(!g0.shots.is_empty() && !g1.shots.is_empty(), "first 2 lasers must fire");
    assert!(!g0.stops.is_empty() && !g1.stops.is_empty(), "first 2 lasers must call stop_weapon");
    assert!(!g0.beam_firing && !g1.beam_firing);
    for g in &game.extra_guns {
        assert!(g.shots.is_empty(), "capped laser {} should not have fired", g.id);
        assert!(!g.beam_firing);
    }
}

#[tokio::test(start_paused = true)]
async fn cutting_laser_drill_stops_beams_on_shield_hold_and_friend_in_line() {
    // 1. Target shield raised -> beams hold fire and call stop_weapon immediately; once shield clears,
    //    beams resume and finish the kill.
    let mut game = laser_game(2);
    let mut target = Npc::player("p-shield", "ShieldedTarget", 42102, add(SHIP, [0.0, 6_000.0, 0.0]));
    target.hull = 10_000.0;
    game.npcs = vec![target];

    let dir = tempfile::tempdir().unwrap();
    let shields_path = dir.path().join("shields.json");
    let now = now_ms();
    let doc = json!({
        "schema": "ghost.shields.v1",
        "written_ms": now,
        "ships": [{
            "pilot_id": 42102,
            "ship": "ShieldedTarget",
            "item_id": null,
            "shield": "raised",
            "read_ms": now.saturating_sub(1_000),
            "power_until_ms": now + 60_000
        }]
    });
    std::fs::write(&shields_path, doc.to_string()).unwrap();
    let feed = Arc::new(gmind_mission::shields::ShieldFeed::new(shields_path));
    let overlay = LocalOverlay { never_attack: Some(vec![]), ..LocalOverlay::default() };
    let mut opts = RunOptions::by(overlay.clone());
    opts.limits.self_character_id = Some(OUR_PILOT);
    opts.limits.shield_feed = Some(feed);
    opts.signals = Some(game.signals.clone());

    let step: gmind_mission::step::Step = serde_json::from_value(json!({
        "do": "kite_drill",
        "pilot": 42102,
        "weapon": "Cutting Laser",
        "max_kills": 1,
        "watch_s": 2.0,
        "loot_kills": false,
        "offline_after": false
    }))
    .unwrap();

    let out = game
        .share(async |mut link| execute_step(&mut link, &step, 0.0, &opts).await)
        .await
        .unwrap();
    assert_eq!(out["shots_fired"], json!(0), "raised shield must hold opening beam fire: {out}");
    assert_eq!(out["held_for_shield"]["state"], json!("raised"), "expected raised held_for_shield: {out}");
    assert!(game.gun.as_ref().unwrap().shots.is_empty());

    // 2. Mid-fight player crosses the line of fire / helm breaks off -> active beams call stop_weapon immediately.
    let mut game2 = laser_game(2);
    let mut target2 = Npc::player("p-mid", "MidTarget", 42103, add(SHIP, [0.0, 7_000.0, 0.0]));
    target2.hull = 10_000.0;
    game2.npcs = vec![target2];
    game2.later.push((1.2, |g| {
        // Place a ship directly on the beam ray at 3 km.
        g.players = vec![("Mate", add(SHIP, [0.0, 3_000.0, 0.0]), [0.0; 3])];
    }));
    let mut opts2 = RunOptions::by(overlay);
    opts2.limits.self_character_id = Some(OUR_PILOT);
    opts2.limits.avoid_pilots = vec!["Mate".to_owned()];
    opts2.signals = Some(game2.signals.clone());
    let step2: gmind_mission::step::Step = serde_json::from_value(json!({
        "do": "kite_drill",
        "pilot": 42103,
        "weapon": "Cutting Laser",
        "moves": ["when time >= 2s: leave", "otherwise: keep 7 km"],
        "watch_s": 3.0,
        "loot_kills": false,
        "offline_after": false
    }))
    .unwrap();
    let _out2 = game2
        .share(async |mut link| execute_step(&mut link, &step2, 0.0, &opts2).await)
        .await
        .unwrap();
    let g0 = game2.gun.as_ref().unwrap();
    let g1 = game2.second_gun.as_ref().unwrap();
    assert!(!g0.shots.is_empty() && !g1.shots.is_empty(), "both lasers must open fire before hold/break-off");
    assert!(!g0.stops.is_empty() && !g1.stops.is_empty(), "both lasers must call stop_weapon on hold/break-off");
    assert!(!g0.beam_firing && !g1.beam_firing, "no beam may remain firing after drill ends");
}

#[tokio::test(start_paused = true)]
async fn cutting_laser_hunt_players_uses_laser_reach_closes_and_tracks_with_aim_weapon() {
    // Verify Step::drill_reach_m / drill_standoff_m use 12 km for Cutting Laser, not 43 km.
    let step: gmind_mission::step::Step = serde_json::from_value(json!({
        "do": "kite_drill",
        "hunt_players": true,
        "weapon": "Cutting Laser",
        "moves": ["otherwise: keep my reach - 3 km, circle"],
        "max_kills": 1,
        "watch_s": 6.0,
        "loot_kills": false,
        "offline_after": false
    }))
    .unwrap();
    assert_eq!(step.drill_reach_m(), Some(ghost_world::cast::LASER_KILL_RANGE_M));
    assert_eq!(step.drill_standoff_m(), Some(9_000.0));

    // Hunt a flying player 25 km away (outside 12 km Cutting Laser reach, inside default 86 km move-up).
    let mut game = laser_game(2);
    let mut quarry = Npc::player("p-hunt", "HuntQuarry", 42104, add(SHIP, [0.0, 25_000.0, 0.0]));
    quarry.velocity = [35.0, 0.0, 0.0];
    quarry.hull = 320.0;
    game.npcs = vec![quarry];

    let overlay = LocalOverlay { never_attack: Some(vec![]), ..LocalOverlay::default() };
    let mut opts = RunOptions::by(overlay);
    opts.limits.self_character_id = Some(OUR_PILOT);
    opts.signals = Some(game.signals.clone());

    let out = game
        .share(async |mut link| execute_step(&mut link, &step, 0.0, &opts).await)
        .await
        .unwrap();
    assert_eq!(out["hunt_players"], json!(true), "{out}");
    assert_eq!(out["pilot"], json!(42104), "{out}");
    assert_eq!(out["kills"], json!(1), "hunt_players with Cutting Laser must close and kill: {out}");
    assert!(out["hits"].as_u64().unwrap_or(0) >= 8, "{out}");
    let g0 = game.gun.as_ref().unwrap();
    let g1 = game.second_gun.as_ref().unwrap();
    assert!(!g0.shots.is_empty() && !g1.shots.is_empty(), "both lasers must fire");
    assert!(!g0.aims.is_empty() && !g1.aims.is_empty(), "both lasers must track with aim_weapon");
    assert!(!g0.stops.is_empty() && !g1.stops.is_empty(), "both lasers must call stop_weapon");
    assert!(!g0.beam_firing && !g1.beam_firing);
}

#[tokio::test(start_paused = true)]
async fn pack_hunt_splits_scans_handles_loss_target_callout_late_far_and_danger_reflex() {
    use gmind_mission::hunt_pack::{PackMessage, test_hub::PackHub};
    use gmind_mission::exec::scan::{all_around_directions, nearest_cone_index};
    use std::collections::BTreeSet;

    fn pack_ship(name: &str, pos: Vec3) -> LeapGame {
        let mut g = range(&[]);
        g.position = pos;
        g.sun_k = 100.0;
        g.sunny_k = 100.0;
        g.names.push((0.0, name.to_owned()));
        g
    }

    fn pack_opts(hub: &PackHub, name: &str) -> RunOptions {
        let mut overlay = LocalOverlay { never_attack: Some(vec![]), ..LocalOverlay::default() };
        overlay.pilot_hours.insert("42001".into(), 30.0);
        let mut opts = RunOptions::by(overlay);
        opts.limits.self_character_id = Some(OUR_PILOT);
        opts.messenger = Some(hub.member(name));
        opts
    }

    fn scanned_cones(game: &LeapGame) -> BTreeSet<usize> {
        game.scans.iter().map(|(_, aim)| nearest_cone_index(*aim)).collect()
    }

    fn make_pack_step(job_id: &str) -> gmind_mission::step::Step {
        serde_json::from_value(json!({
            "do": "kite_drill",
            "hunt_players": true,
            "pack": {
                "members": ["Alpha", "Bravo", "Charlie"],
                "job_id": job_id
            },
            "watch_s": 120.0,
            "max_shots": 1,
            "loot_kills": false
        }))
        .unwrap()
    }

    // 1. Three ships land together: the whole 10-cone sky is covered in clearly fewer rounds than
    //    one ship needs (each ship scans at most 4 cones instead of 10), using the exact same step.
    {
        let hub = PackHub::new();
        let step = make_pack_step("pack-together");
        let mut alpha = pack_ship("Alpha", SHIP);
        let mut bravo = pack_ship("Bravo", add(SHIP, [3_000.0, 0.0, 0.0]));
        let mut charlie = pack_ship("Charlie", add(SHIP, [0.0, 3_000.0, 0.0]));
        let (oa, ob, oc) = (
            pack_opts(&hub, "Alpha"),
            pack_opts(&hub, "Bravo"),
            pack_opts(&hub, "Charlie"),
        );
        let (ra, rb, rc) = tokio::join!(
            alpha.share(async |mut link| execute_step(&mut link, &step, 0.0, &oa).await),
            bravo.share(async |mut link| execute_step(&mut link, &step, 0.0, &ob).await),
            charlie.share(async |mut link| execute_step(&mut link, &step, 0.0, &oc).await),
        );
        let (ra, rb, rc) = (ra.unwrap(), rb.unwrap(), rc.unwrap());
        let union: BTreeSet<usize> = scanned_cones(&alpha)
            .into_iter()
            .chain(scanned_cones(&bravo))
            .chain(scanned_cones(&charlie))
            .collect();
        assert_eq!(union.len(), 10, "all 10 cones must be covered: {union:?}");
        for (name, g, out) in [("Alpha", &alpha, &ra), ("Bravo", &bravo, &rb), ("Charlie", &charlie, &rc)] {
            assert!(
                g.scans.len() <= 5,
                "{name} should scan clearly fewer than 10 cones when splitting in a 3-ship pack, scanned {} ({out})",
                g.scans.len()
            );
            assert_eq!(out["pack_cones_covered"], json!(10), "{name}: {out}");
        }
    }

    // 2. One ship (Bravo) is lost mid-scan: Alpha and Charlie keep wrapping around and still cover
    //    all 10 cones of the sky with zero gaps.
    {
        let hub = PackHub::new();
        let step = make_pack_step("pack-lost-ship");
        let mut alpha = pack_ship("Alpha", SHIP);
        let mut bravo = pack_ship("Bravo", add(SHIP, [2_000.0, 0.0, 0.0]));
        let mut charlie = pack_ship("Charlie", add(SHIP, [0.0, 2_000.0, 0.0]));
        let (oa, ob, oc) = (
            pack_opts(&hub, "Alpha"),
            pack_opts(&hub, "Bravo"),
            pack_opts(&hub, "Charlie"),
        );
        let (ra, _rb, rc) = tokio::join!(
            alpha.share(async |mut link| execute_step(&mut link, &step, 0.0, &oa).await),
            tokio::time::timeout(
                Duration::from_secs(1),
                bravo.share(async |mut link| execute_step(&mut link, &step, 0.0, &ob).await),
            ),
            charlie.share(async |mut link| execute_step(&mut link, &step, 0.0, &oc).await),
        );
        let (ra, rc) = (ra.unwrap(), rc.unwrap());
        let union: BTreeSet<usize> = scanned_cones(&alpha)
            .into_iter()
            .chain(scanned_cones(&bravo))
            .chain(scanned_cones(&charlie))
            .collect();
        assert_eq!(union.len(), 10, "whole sky must still be covered after Bravo is lost: {union:?}");
        assert_eq!(ra["pack_cones_covered"], json!(10), "Alpha: {ra}");
        assert_eq!(rc["pack_cones_covered"], json!(10), "Charlie: {rc}");
    }

    // 3. One ship finds a hidden target in cone 6: it broadcasts TargetFound immediately, and the
    //    other two break off scanning and turn on the exact same target.
    {
        let hub = PackHub::new();
        let step = make_pack_step("pack-target-callout");
        let spawn_when_cone6_scanned: Change = |game| {
            let hit_cone6 = game.scans.iter().any(|(_, aim)| nearest_cone_index(*aim) == 6);
            if hit_cone6 && game.npcs.is_empty() {
                let d6 = all_around_directions()[6];
                let pos = add(SHIP, [d6[0] * 14_000.0, d6[1] * 14_000.0, d6[2] * 14_000.0]);
                let mut quarry = Npc::player("p-pack-target", "PackTarget", 42001, pos);
                quarry.velocity = [40.0, 0.0, 0.0];
                game.npcs.push(quarry);
            }
        };
        let mut alpha = pack_ship("Alpha", SHIP);
        let mut bravo = pack_ship("Bravo", add(SHIP, [1_500.0, 0.0, 0.0]));
        let mut charlie = pack_ship("Charlie", add(SHIP, [0.0, 1_500.0, 0.0]));
        for g in [&mut alpha, &mut bravo, &mut charlie] {
            g.later = (1..300)
                .map(|i| (f64::from(i) * 0.5, spawn_when_cone6_scanned))
                .collect();
        }
        let (oa, ob, oc) = (
            pack_opts(&hub, "Alpha"),
            pack_opts(&hub, "Bravo"),
            pack_opts(&hub, "Charlie"),
        );
        let (ra, rb, rc) = tokio::join!(
            alpha.share(async |mut link| execute_step(&mut link, &step, 0.0, &oa).await),
            bravo.share(async |mut link| execute_step(&mut link, &step, 0.0, &ob).await),
            charlie.share(async |mut link| execute_step(&mut link, &step, 0.0, &oc).await),
        );
        let (ra, rb, rc) = (ra.unwrap(), rb.unwrap(), rc.unwrap());
        for (name, g, out) in [("Alpha", &alpha, &ra), ("Bravo", &bravo, &rb), ("Charlie", &charlie, &rc)] {
            assert_eq!(out["pilot"], json!(42001), "{name} must turn on the same target: {out}");
            assert_eq!(out["shots_fired"], json!(1), "{name} must engage the called target: {out}");
            assert!(
                g.scans.len() <= 5,
                "{name} must break off full-sky scanning upon callout (ran {} scans)",
                g.scans.len()
            );
        }
        let any_callout = ["Alpha", "Bravo", "Charlie"]
            .into_iter()
            .flat_map(|name| hub.messages_from(name))
            .any(|(_, msg)| matches!(msg, PackMessage::TargetFound { pilot_id: 42001, .. }));
        assert!(any_callout, "expected at least one fast TargetFound pack callout");
    }

    // 4a. One ship (Charlie) lands late: Alpha and Bravo start first, Charlie joins late, skips
    //     cones already cleared, and the whole 10-cone sky is covered with zero gaps.
    {
        let hub = PackHub::new();
        let step = make_pack_step("pack-late-ship");
        let mut alpha = pack_ship("Alpha", SHIP);
        let mut bravo = pack_ship("Bravo", add(SHIP, [2_000.0, 0.0, 0.0]));
        let mut charlie = pack_ship("Charlie", add(SHIP, [0.0, 2_000.0, 0.0]));
        let (oa, ob, oc) = (
            pack_opts(&hub, "Alpha"),
            pack_opts(&hub, "Bravo"),
            pack_opts(&hub, "Charlie"),
        );
        let (ra, rb, rc) = tokio::join!(
            alpha.share(async |mut link| execute_step(&mut link, &step, 0.0, &oa).await),
            bravo.share(async |mut link| execute_step(&mut link, &step, 0.0, &ob).await),
            async {
                tokio::time::sleep(Duration::from_secs(12)).await;
                charlie
                    .share(async |mut link| execute_step(&mut link, &step, 0.0, &oc).await)
                    .await
            }
        );
        let (ra, rb, rc) = (ra.unwrap(), rb.unwrap(), rc.unwrap());
        let union: BTreeSet<usize> = scanned_cones(&alpha)
            .into_iter()
            .chain(scanned_cones(&bravo))
            .chain(scanned_cones(&charlie))
            .collect();
        assert_eq!(union.len(), 10, "late arrival must still leave zero missed sky: {union:?}");
        assert!(
            charlie.scans.len() < 10,
            "late ship should skip cones already cleared by packmates (ran {} scans)",
            charlie.scans.len()
        );
        assert_eq!(ra["pack_cones_covered"], json!(10));
        assert_eq!(rb["pack_cones_covered"], json!(10));
        assert_eq!(rc["pack_cones_covered"], json!(10));
    }

    // 4b. Ships land far apart (500 km > PACK_COLOCATED_M): each ship sweeps all 10 cones of its
    //     own sky so no part of any ship's sky is missed.
    {
        let hub = PackHub::new();
        let step = make_pack_step("pack-far-apart");
        let mut alpha = pack_ship("Alpha", SHIP);
        let mut bravo = pack_ship("Bravo", add(SHIP, [500_000.0, 0.0, 0.0]));
        let mut charlie = pack_ship("Charlie", add(SHIP, [0.0, 500_000.0, 0.0]));
        let (oa, ob, oc) = (
            pack_opts(&hub, "Alpha"),
            pack_opts(&hub, "Bravo"),
            pack_opts(&hub, "Charlie"),
        );
        let (ra, rb, rc) = tokio::join!(
            alpha.share(async |mut link| execute_step(&mut link, &step, 0.0, &oa).await),
            bravo.share(async |mut link| execute_step(&mut link, &step, 0.0, &ob).await),
            charlie.share(async |mut link| execute_step(&mut link, &step, 0.0, &oc).await),
        );
        let _ = (ra.unwrap(), rb.unwrap(), rc.unwrap());
        for (name, g) in [("Alpha", &alpha), ("Bravo", &bravo), ("Charlie", &charlie)] {
            assert_eq!(
                scanned_cones(g).len(),
                10,
                "{name} landed far apart and must cover all 10 cones of its own sky, got {:?}",
                scanned_cones(g)
            );
        }
    }

    // 5. Danger reflexes interrupt pack scanning: when a lethal threat appears beside Alpha
    //    mid-scan, Alpha immediately aborts with escape::Interrupted while Bravo and Charlie still
    //    finish covering all 10 cones of the sky.
    {
        let hub = PackHub::new();
        let step = make_pack_step("pack-danger-reflex");
        let mut alpha = pack_ship("Alpha", SHIP);
        let spawn_lethal_pack: Change = |game| {
            game.raiders = vec![("Shambler", add(game.position, [0.0, 5_000.0, 0.0]), [0.0; 3]); 15];
            game.attackers = vec!["Shambler"];
            game.tell_of_attack("Shambler");
            game.ship.hull_damage += 150.0;
            game.tell_of_hit("150 from Shambler - Hits");
        };
        alpha.later = vec![(1.0, spawn_lethal_pack)];
        let mut bravo = pack_ship("Bravo", add(SHIP, [2_000.0, 0.0, 0.0]));
        let mut charlie = pack_ship("Charlie", add(SHIP, [0.0, 2_000.0, 0.0]));
        let (oa, ob, oc) = (
            pack_opts(&hub, "Alpha"),
            pack_opts(&hub, "Bravo"),
            pack_opts(&hub, "Charlie"),
        );
        let (ra, rb, rc) = tokio::join!(
            alpha.share(async |mut link| execute_step(&mut link, &step, 0.0, &oa).await),
            bravo.share(async |mut link| execute_step(&mut link, &step, 0.0, &ob).await),
            charlie.share(async |mut link| execute_step(&mut link, &step, 0.0, &oc).await),
        );
        let err = ra.expect_err("Alpha must abort on lethal danger during pack scan");
        assert!(
            err.is::<gmind_mission::exec::escape::Interrupted>(),
            "expected escape::Interrupted on lethal threat, got: {err:#}"
        );
        assert!(
            alpha.scans.len() <= 2,
            "Alpha must break off immediately on danger, ran {} scans",
            alpha.scans.len()
        );
        let (rb, rc) = (rb.unwrap(), rc.unwrap());
        let union: BTreeSet<usize> = scanned_cones(&alpha)
            .into_iter()
            .chain(scanned_cones(&bravo))
            .chain(scanned_cones(&charlie))
            .collect();
        assert_eq!(
            union.len(),
            10,
            "Bravo and Charlie must still cover all 10 cones after Alpha escapes danger: {union:?}"
        );
        assert_eq!(rb["pack_cones_covered"], json!(10));
        assert_eq!(rc["pack_cones_covered"], json!(10));
    }
}

#[tokio::test(start_paused = true)]
async fn scan_ranking_finds_likely_target_in_round_one_leaves_poles_last_and_logs_direction() {
    use gmind_mission::exec::scan::{all_around_directions, nearest_cone_index};
    use gmind_mission::hunt_pack::test_hub::PackHub;
    use std::collections::BTreeSet;

    fn hunt_ship(name: &str, pos: Vec3) -> LeapGame {
        let mut g = range(&[]);
        g.position = pos;
        g.sun_k = 100.0;
        g.sunny_k = 100.0;
        g.names.push((0.0, name.to_owned()));
        g
    }

    fn scanned_cones(game: &LeapGame) -> Vec<usize> {
        game.scans.iter().map(|(_, aim)| nearest_cone_index(*aim)).collect()
    }

    // 1. With nothing known, solo hunt_players scans all 8 X-Z plane cones first and +Y/-Y last.
    {
        let mut solo = hunt_ship("Solo", SHIP);
        let overlay = LocalOverlay { never_attack: Some(vec![]), ..LocalOverlay::default() };
        let mut opts = RunOptions::by(overlay);
        opts.limits.self_character_id = Some(OUR_PILOT);
        let step: gmind_mission::step::Step = serde_json::from_value(json!({
            "do": "kite_drill",
            "hunt_players": true,
            "watch_s": 90.0,
            "max_shots": 1,
            "loot_kills": false
        }))
        .unwrap();
        let _ = solo
            .share(async |mut link| execute_step(&mut link, &step, 0.0, &opts).await)
            .await
            .unwrap();
        let order = scanned_cones(&solo);
        assert_eq!(order.len(), 10, "expected full 10-cone solo sweep: {order:?}");
        assert_eq!(
            &order[8..],
            &[8, 9],
            "with nothing known, +Y (8) and -Y (9) must be scanned last: {order:?}"
        );
    }

    // 2. Target in the likeliest cone (hinted by an in-reach signature in cone 5, while a far
    //    5,000 km landmark straight up in +Y is ignored) is found on the very first scan (Round 1),
    //    and drill_scan logs the found ship's unit direction and off_plane_deg.
    {
        let d5 = all_around_directions()[5];
        let target_pos = add(SHIP, [d5[0] * 14_000.0, d5[1] * 14_000.0, d5[2] * 14_000.0]);
        let sig_pos = add(SHIP, [d5[0] * 120_000.0, d5[1] * 120_000.0, d5[2] * 120_000.0]);

        let dir = tempfile::tempdir().unwrap();
        let log_path = dir.path().join("watch.ndjson");
        let mut atlas = ghost_world::atlas::Atlas::default();
        let sys = atlas.system_mut(30_000_001);
        sys.landmarks.push(ghost_world::atlas::AtlasLandmark {
            kind: "planet".into(),
            name: "Far Up Planet".into(),
            position: add(SHIP, [0.0, 5_000_000.0, 0.0]),
            to_system_id: None,
            to_system_name: None,
            radius_m: None,
            frostline_m: None,
            sun_frostline_m: None,
        });

        let mut overlay = LocalOverlay { never_attack: Some(vec![]), ..LocalOverlay::default() };
        overlay.pilot_hours.insert("42002".into(), 30.0);
        let mut opts = RunOptions::by(overlay);
        opts.limits.self_character_id = Some(OUR_PILOT);
        opts.atlas = Some(atlas);
        opts.log = Some(gmind_mission::telemetry::LogSink::spawn(&log_path, "Solo").unwrap());

        let mut solo = hunt_ship("Solo", SHIP);
        solo.signatures.push(("Unidentified Signature", sig_pos, 10_000.0));
        let spawn_on_cone5: Change = |game| {
            let hit_cone5 = game.scans.iter().any(|(_, aim)| nearest_cone_index(*aim) == 5);
            if hit_cone5 && game.npcs.is_empty() {
                let d5 = all_around_directions()[5];
                let pos = add(SHIP, [d5[0] * 14_000.0, d5[1] * 14_000.0, d5[2] * 14_000.0]);
                let mut quarry = Npc::player("p-ranked-target", "RankedQuarry", 42002, pos);
                quarry.velocity = [40.0, 0.0, 0.0];
                game.npcs.push(quarry);
            }
        };
        solo.later = (1..200).map(|i| (f64::from(i) * 0.5, spawn_on_cone5)).collect();

        let step: gmind_mission::step::Step = serde_json::from_value(json!({
            "do": "kite_drill",
            "hunt_players": true,
            "watch_s": 90.0,
            "max_shots": 1,
            "loot_kills": false
        }))
        .unwrap();
        let out = solo
            .share(async |mut link| execute_step(&mut link, &step, 0.0, &opts).await)
            .await
            .unwrap();
        assert_eq!(out["pilot"], json!(42002));
        assert_eq!(
            scanned_cones(&solo),
            vec![5],
            "target in the likeliest cone must be found in Round 1 (first scan)"
        );

        if let Some(sink) = opts.log.as_ref() {
            sink.flush();
        }
        drop(opts);
        let log_text = std::fs::read_to_string(&log_path).unwrap();
        let hit_record: Value = log_text
            .lines()
            .filter_map(|line| serde_json::from_str::<Value>(line).ok())
            .find(|rec| rec["name"] == "drill_scan" && rec["payload"]["found"] == true)
            .expect("expected drill_scan found decision in watch.ndjson");
        let ships = hit_record["payload"]["ships"].as_array().expect("ships array on drill_scan hit");
        let found = ships
            .iter()
            .find(|s| s["ball_id"] == "p-ranked-target")
            .expect("expected found player ship logged with direction");
        let logged_dir = found["direction"].as_array().expect("direction array on found ship");
        assert_eq!(logged_dir.len(), 3);
        let expected_unit = normalize(sub(target_pos, SHIP)).unwrap();
        for i in 0..3 {
            let got = logged_dir[i].as_f64().unwrap();
            assert!((got - expected_unit[i]).abs() < 0.05, "dir[{i}]: got {got}, expected {}", expected_unit[i]);
        }
        assert!(
            found["off_plane_deg"].as_f64().is_some_and(|d| (d - 25.0).abs() < 2.0),
            "expected off_plane_deg near 25 deg, got {found}"
        );
    }

    // 3. In a 3-ship pack, a target in the likeliest cone (cone 6, hinted by an in-reach signature)
    //    is found in Round 1 by the ship dealt rank 0 (1 scan), and all 3 ships engage it.
    {
        let hub = PackHub::new();
        let d6 = all_around_directions()[6];
        let sig_pos = add(SHIP, [d6[0] * 150_000.0, d6[1] * 150_000.0, d6[2] * 150_000.0]);
        let spawn_on_cone6: Change = |game| {
            let hit_cone6 = game.scans.iter().any(|(_, aim)| nearest_cone_index(*aim) == 6);
            if hit_cone6 && game.npcs.is_empty() {
                let d6 = all_around_directions()[6];
                let pos = add(SHIP, [d6[0] * 14_000.0, d6[1] * 14_000.0, d6[2] * 14_000.0]);
                let mut quarry = Npc::player("p-pack-r1", "PackR1", 42003, pos);
                quarry.velocity = [40.0, 0.0, 0.0];
                game.npcs.push(quarry);
            }
        };
        let mut alpha = hunt_ship("Alpha", SHIP);
        let mut bravo = hunt_ship("Bravo", add(SHIP, [1_500.0, 0.0, 0.0]));
        let mut charlie = hunt_ship("Charlie", add(SHIP, [0.0, 1_500.0, 0.0]));
        for g in [&mut alpha, &mut bravo, &mut charlie] {
            g.signatures.push(("Sig", sig_pos, 10_000.0));
            g.later = (1..200).map(|i| (f64::from(i) * 0.5, spawn_on_cone6)).collect();
        }
        let mk_opts = |name: &str| {
            let mut overlay = LocalOverlay { never_attack: Some(vec![]), ..LocalOverlay::default() };
            overlay.pilot_hours.insert("42003".into(), 30.0);
            let mut opts = RunOptions::by(overlay);
            opts.limits.self_character_id = Some(OUR_PILOT);
            opts.messenger = Some(hub.member(name));
            opts
        };
        let (oa, ob, oc) = (mk_opts("Alpha"), mk_opts("Bravo"), mk_opts("Charlie"));
        let step: gmind_mission::step::Step = serde_json::from_value(json!({
            "do": "kite_drill",
            "hunt_players": true,
            "pack": {"members": ["Alpha", "Bravo", "Charlie"], "job_id": "pack-r1"},
            "watch_s": 120.0,
            "max_shots": 1,
            "loot_kills": false
        }))
        .unwrap();
        let (ra, rb, rc) = tokio::join!(
            alpha.share(async |mut link| execute_step(&mut link, &step, 0.0, &oa).await),
            bravo.share(async |mut link| execute_step(&mut link, &step, 0.0, &ob).await),
            charlie.share(async |mut link| execute_step(&mut link, &step, 0.0, &oc).await),
        );
        let (ra, rb, rc) = (ra.unwrap(), rb.unwrap(), rc.unwrap());
        assert_eq!(ra["pilot"], json!(42003));
        assert_eq!(rb["pilot"], json!(42003));
        assert_eq!(rc["pilot"], json!(42003));
        let min_scans = [alpha.scans.len(), bravo.scans.len(), charlie.scans.len()]
            .into_iter()
            .min()
            .unwrap();
        assert_eq!(
            min_scans, 1,
            "finder must hit the likeliest cone on Round 1 (1 scan): a={:?}, b={:?}, c={:?}",
            scanned_cones(&alpha),
            scanned_cones(&bravo),
            scanned_cones(&charlie)
        );
    }

    // 4. Two pack members with different local knowledge (different signatures and atlases ->
    //    different ranked lists) still cover all 10 cones with zero gaps via ConeClear.
    {
        let hub = PackHub::new();
        let dirs = all_around_directions();
        let mut alpha = hunt_ship("Alpha", SHIP);
        let mut bravo = hunt_ship("Bravo", add(SHIP, [2_000.0, 0.0, 0.0]));
        // Alpha sees a signature in cone 5; Bravo sees a signature in cone 2.
        alpha.signatures.push((
            "AlphaSig",
            add(SHIP, [dirs[5][0] * 140_000.0, dirs[5][1] * 140_000.0, dirs[5][2] * 140_000.0]),
            10_000.0,
        ));
        bravo.signatures.push((
            "BravoSig",
            add(SHIP, [dirs[2][0] * 140_000.0, dirs[2][1] * 140_000.0, dirs[2][2] * 140_000.0]),
            10_000.0,
        ));
        // Alpha also has an in-reach Atlas landmark in cone 7; Bravo has an empty Atlas.
        let mut alpha_atlas = ghost_world::atlas::Atlas::default();
        alpha_atlas
            .system_mut(30_000_001)
            .landmarks
            .push(ghost_world::atlas::AtlasLandmark {
                kind: "station".into(),
                name: "Near Station".into(),
                position: add(
                    SHIP,
                    [dirs[7][0] * 200_000.0, dirs[7][1] * 200_000.0, dirs[7][2] * 200_000.0],
                ),
                to_system_id: None,
                to_system_name: None,
                radius_m: None,
                frostline_m: None,
                sun_frostline_m: None,
            });
        let mk_opts = |name: &str, atlas: Option<ghost_world::atlas::Atlas>| {
            let overlay = LocalOverlay { never_attack: Some(vec![]), ..LocalOverlay::default() };
            let mut opts = RunOptions::by(overlay);
            opts.limits.self_character_id = Some(OUR_PILOT);
            opts.messenger = Some(hub.member(name));
            opts.atlas = atlas;
            opts
        };
        let oa = mk_opts("Alpha", Some(alpha_atlas));
        let ob = mk_opts("Bravo", None);
        let step: gmind_mission::step::Step = serde_json::from_value(json!({
            "do": "kite_drill",
            "hunt_players": true,
            "pack": {"members": ["Alpha", "Bravo"], "job_id": "pack-diff-knowledge"},
            "watch_s": 120.0,
            "max_shots": 1,
            "loot_kills": false
        }))
        .unwrap();
        let (ra, rb) = tokio::join!(
            alpha.share(async |mut link| execute_step(&mut link, &step, 0.0, &oa).await),
            bravo.share(async |mut link| execute_step(&mut link, &step, 0.0, &ob).await),
        );
        let (ra, rb) = (ra.unwrap(), rb.unwrap());
        let union: BTreeSet<usize> = scanned_cones(&alpha)
            .into_iter()
            .chain(scanned_cones(&bravo))
            .collect();
        assert_eq!(
            union.len(),
            10,
            "packmates with different local knowledge must still cover all 10 cones with zero gaps: a={:?} b={:?}",
            scanned_cones(&alpha),
            scanned_cones(&bravo)
        );
        assert_eq!(ra["pack_cones_covered"], json!(10));
        assert_eq!(rb["pack_cones_covered"], json!(10));
    }
}

}

mod wreck_tests {
    use ghost_world::atlas::{Atlas, WreckVisit};
    use gmind_mission::exec::ExecContext;
    use gmind_mission::exec::wreck_fields::Ahead;
    use gmind_mission::raid::Raid;
    use gmind_mission::step::{ClearFerals, ModuleTarget, WreckLookout};
    use gmind_mission::telemetry::LogSink;
    use gmind_spec::ballistics::SlugWay;
    use gmind_spec::fuel::BINGO_FUEL;
    use gmind_spec::track::{Eyes, Passers, Sight, in_turn, pick_look_others};
    use anyhow::Result;
    use ghost_world::shapes::{Vec3, add, dot, norm, normalize, scale, sub};
    use gmind_client::{GhostClient, MockClient};
    use gmind_mission::daemon::now_ms;
    use gmind_mission::resolve::parse_vec3;
    use gmind_mission::runner::RunOptions;
    use gmind_mission::safety::{NearbyShipSummary, SafetyLimits, SafetySnapshot, read_safety_snapshot};
    use gmind_mission::stack::StackFileEntry;
    use gmind_mission::step::{MissionStep, Step};
    use serde_json::{Value, json};
    use std::collections::{BTreeMap, HashSet};
    use std::path::PathBuf;
    use std::time::Duration;
    use tokio::time::Instant;
    use gmind_mission::exec::wreck::*;
    use gmind_testgame::leap_game::{Change, LeapGame, MERGES_PER_S, SCANNER_ID, SCAN_S, SYS_A, SYS_B};
    use gmind_mission::exec::nav::raid_at;
    use gmind_mission::exec::wreck_clock::WreckClock;
    use gmind_mission::overlay::{AvoidZone, LocalOverlay};
    use gmind_mission::runner::run_mission;
    use gmind_mission::step::parse_mission_str;
    use ghost_world::atlas::WreckField;
    use std::sync::Arc;

    async fn round(game: &mut LeapGame, lookouts: &[Vec3], home: Vec3) -> Value {
        round_with(game, lookouts, home, RunOptions::default()).await
    }

    #[tokio::test(start_paused = true)]
    async fn a_raider_near_a_wreck_counts_when_the_game_no_longer_tells_what_it_is() {
        let here = [500_000.0, 0.0, 0.0];
        let mut game = LeapGame::new(here, [0.0; 3], 0.0);
        for (kind, npc) in [("Frail Mycena", true), ("", false)] {
            let ship = json!({"ball_id": "1", "type_name": kind, "npc": npc, "pilot_id": null, "distance": 3_000.0});
            game.mock.set_default("list_ships", json!({"ships": [ship]}));
            let options = RunOptions::default();
            let mut ctx = ExecContext::new(0.0, &options);
            let snap = ctx.look(&mut game, "looking").await.unwrap();
            assert_eq!(raid_at(&mut game, &snap, here, here, &mut ctx).await.raiders.len(), 1, "{kind:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_round_without_clear_skips_stops_with_listed_ferals_and_loots_free_ones() {
        let beside = |km: f64| add(HERE, [0.0, 1_000.0 * km, 0.0]);
        const ALL: [&str; 3] = ["guarded", "beside it", "free"];
        // Without a clearing drill, any armed non-peaceful feral pack guarding a wreck skips both "guarded" (0 km)
        // and "beside it" (3 km), while "free" (61 km away on the other side) is still looted.
        for (shamblers, hit) in [(3, 0.0), (5, 0.0), (2, 1_000.0), (2, 1_200.0)] {
            let mut game = LeapGame::new(HERE, [0.0; 3], 0.0);
            let places = ALL.into_iter().zip([30.0, 33.0, -31.0]);
            game.wrecks = places.map(|(id, km)| (id, "Spawn Container", beside(km))).collect();
            game.raiders = vec![("Shambler", beside(30.0), [0.0; 3]); shamblers];
            game.hits = vec![(0.0, hit)];
            game.pass(1.0).await;
            let out = round(&mut game, &[], HERE).await;
            assert_eq!((&game.looted[..], &out["raider_skipped"]), (&ALL[2..], &json!(2)), "{shamblers}, {hit}: {out}");
            assert_eq!((&out["visited"], &out["new_wrecks"]), (&json!(["free"]), &json!(1)), "{out}");
            let left_out = out["left_out"].as_array().unwrap();
            assert_eq!(left_out.len(), 2, "{out}");
            let was_there = game.flown_from.iter().any(|(_, at)| norm(sub(*at, beside(30.0))) < 5_000.0);
            assert!(!was_there, "must not fly into un-cleared ferals: {shamblers}, {hit}");
        }
    }

    /// Flies a round past two wrecks: one 30 km from the ship, beside which raiders are or come to, and one 100 km away
    /// on the other side. When the ship is hit, the round is interrupted, and then goes on.
    async fn round_past_raiders(
        raiders: &[(&'static str, Vec3, Vec3)],
        later: &[(f64, Change)],
        lookouts: &[Vec3],
        hit_s: Option<f64>,
    ) -> Value {
        let mut game = LeapGame::new(HERE, [0.0; 3], 0.0);
        game.wrecks = [("guarded", 30.0), ("free", -100.0)]
            .map(|(id, km)| (id, "Spawn Container", add(HERE, [0.0, 1_000.0 * km, 0.0])))
            .into();
        (game.raiders, game.later) = (raiders.into(), later.into());
        game.hits = hit_s.map(|at_s| (at_s, 26.0)).into_iter().collect();
        let options = RunOptions::default();
        let mut out = try_round(&mut game, lookouts, HERE, &options).await;
        assert_eq!(out.is_err(), hit_s.is_some(), "{out:?}");
        if out.is_err() {
            out = try_round(&mut game, lookouts, HERE, &options).await;
        }
        let out = out.unwrap();
        assert_eq!(out["visited"].as_array().unwrap().len(), out["new_wrecks"], "{out}");
        json!([game.looted, out["visited"], out["raider_skipped"]])
    }

    const HERE: Vec3 = [500_000.0, 0.0, 0.0];
    const PACK: [(&str, Vec3, Vec3); 5] = [("Shambler", [500_000.0, 30_000.0, 0.0], [0.0; 3]); 5];

    #[tokio::test(start_paused = true)]
    async fn a_wreck_left_to_raiders_is_looted_once_they_have_moved_on() {
        // While the ship is on its way to the free one.
        let gone: (f64, Change) = (20.0, |game| game.raiders.clear());
        let both = json!([["free", "guarded"], ["free", "guarded"], 0]);
        assert_eq!(round_past_raiders(&PACK, &[gone], &[], None).await, both);
        // While it is on its way to the guarded one, which it turns away from early on approach, then loots once clear.
        let come: (f64, Change) = (4.0, |game| game.raiders = PACK.into());
        assert_eq!(round_past_raiders(&[], &[come, (45.0, gone.1)], &[], None).await, both);
    }

    #[tokio::test(start_paused = true)]
    async fn wreck_round_skips_45_cairds_without_clear_and_with_clear_when_unsurvivable() {
        let field = add(HERE, [0.0, 288_000.0, 0.0]);
        let safe_wreck = add(HERE, [0.0, -40_000.0, 0.0]);
        for with_clear in [false, true] {
            let mut game = LeapGame::new(HERE, [0.0; 3], 0.0);
            if with_clear {
                game.gun = Some(gmind_testgame::gun_game::Gun {
                    online_s: 0.0,
                    ..gmind_testgame::gun_game::Gun::default()
                });
            }
            game.wrecks = vec![
                ("caird-wreck", "Spawn Container", field),
                ("safe-wreck", "Spawn Container", safe_wreck),
            ];
            game.raiders = vec![("Caird", field, [0.0; 3]); 45];
            let opts = RunOptions::default();
            let mut ctx = ExecContext::new(0.0, &opts);
            let clear = with_clear.then(ClearFerals::default);
            let params = WreckRoundParams {
                lookouts: Some(&[]),
                return_to: Some(HERE),
                room: None,
                standoff_m: None,
                refuel: Some(false),
                fuel_floor_kg: None,
                min_fd_per_min: None,
                cast_over_m: None,
                nearby_m: Some(300_000.0),
                scanner_id: None,
                clear: clear.as_ref(),
            };
            let out = execute_wreck_round(&mut game, &params, &mut ctx).await.unwrap();
            assert_eq!(game.looted, vec!["safe-wreck"], "with_clear={with_clear}: {out}");
            assert_eq!(out["raider_skipped"], json!(1), "with_clear={with_clear}: {out}");
            let approached_field = game.flown_from.iter().any(|(_, at)| norm(sub(*at, field)) < 100_000.0);
            assert!(!approached_field, "must never fly into 45 Cairds (with_clear={with_clear})");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn wreck_round_turns_away_mid_approach_when_feral_pack_appears_without_clear() {
        let pack_wreck = add(HERE, [0.0, 120_000.0, 0.0]);
        let safe_wreck = add(HERE, [0.0, -150_000.0, 0.0]);
        let mut game = LeapGame::new(HERE, [0.0; 3], 0.0);
        game.wrecks = vec![
            ("guarded", "Spawn Container", pack_wreck),
            ("safe", "Spawn Container", safe_wreck),
        ];
        // Pack is not listed at t=0; it appears mid-approach at t=3 s while the ship is still > 70 km out.
        game.later = vec![(3.0, |game| {
            let at = add(HERE, [0.0, 120_000.0, 0.0]);
            game.raiders = vec![("Caird", at, [0.0; 3]); 10];
        })];
        let out = round(&mut game, &[], HERE).await;
        assert_eq!(game.looted, vec!["safe"], "{out}");
        assert_eq!(out["raider_skipped"], json!(1), "{out}");
        // Ship must have turned away well before entering the 50 km guard radius of pack_wreck.
        let closest_m = game
            .flown_from
            .iter()
            .map(|(_, at)| norm(sub(*at, pack_wreck)))
            .fold(f64::INFINITY, f64::min);
        assert!(closest_m > 50_000.0, "ship approached to {closest_m:.0} m instead of turning away early");
    }

    #[tokio::test(start_paused = true)]
    async fn wreck_round_with_clear_clears_survivable_feral_pack_then_loots() {
        let wreck_at = add(HERE, [0.0, 30_000.0, 0.0]);
        let mut game = LeapGame::new(HERE, [0.0; 3], 0.0);
        game.gun = Some(gmind_testgame::gun_game::Gun {
            online_s: 0.0,
            damage: 1_500.0,
            ..gmind_testgame::gun_game::Gun::default()
        });
        game.wrecks = vec![("guarded", "Spawn Container", wreck_at)];
        let mut n1 = gmind_testgame::gun_game::Npc::new("caird-1", "Caird", add(wreck_at, [-1_000.0, 0.0, 0.0]));
        let mut n2 = gmind_testgame::gun_game::Npc::new("caird-2", "Caird", add(wreck_at, [1_000.0, 0.0, 0.0]));
        n1.seen_s = Some(0.0);
        n2.seen_s = Some(0.0);
        game.npcs = vec![n1, n2];
        game.pass(5.0).await;

        let dir = tempfile::tempdir().unwrap();
        let log_path = dir.path().join("clear.ndjson");
        let opts = RunOptions {
            log: Some(gmind_mission::telemetry::LogSink::spawn(&log_path, "test").unwrap()),
            ..RunOptions::default()
        };
        let mut ctx = ExecContext::new(0.0, &opts);
        let clear = ClearFerals::default();
        let params = WreckRoundParams {
            lookouts: Some(&[]),
            return_to: Some(HERE),
            room: None,
            standoff_m: None,
            refuel: Some(false),
            fuel_floor_kg: None,
            min_fd_per_min: None,
            cast_over_m: None,
            nearby_m: Some(160_000.0),
            scanner_id: None,
            clear: Some(&clear),
        };
        let out = execute_wreck_round(&mut game, &params, &mut ctx).await.unwrap();
        let drills_after = ctx.drills;
        drop(ctx);
        drop(opts);
        let log = std::fs::read_to_string(&log_path).unwrap_or_default();
        assert_eq!(out["ferals_cleared"], json!(2), "expected both Cairds cleared: {out}\n{log}");
        assert_eq!(out["raider_skipped"], json!(0), "{out}");
        assert!(game.looted.contains(&"guarded"), "wreck must be looted after clearing: {out}");
        assert!(!drills_after, "ctx.drills must be reset after clearing drill ends");
    }

    #[tokio::test(start_paused = true)]
    async fn wreck_round_without_clear_auto_clears_frail_mycena_and_skips_when_power_or_slugs_fail() {
        let wreck_at = add(HERE, [0.0, 20_000.0, 0.0]);
        let free_at = add(HERE, [0.0, -35_000.0, 0.0]);

        // 1. Default wreck_round (clear: None) with offline Railgun, adequate power, and enough slugs
        //    auto-clears 3 Frail Mycenas and loots the wreck instead of running away.
        let mut game = LeapGame::new(HERE, [0.0; 3], 0.0);
        game.gun = Some(gmind_testgame::gun_game::Gun {
            online_s: f64::INFINITY,
            damage: 1_500.0,
            loaded: 4,
            spare: 36,
            ..gmind_testgame::gun_game::Gun::default()
        });
        game.mock.set_default("list_cargo", json!({"items": [{"type_name": "Railgun Slug", "quantity": 36}]}));
        game.wrecks = vec![("guarded", "Spawn Container", wreck_at)];
        let offsets = [[-1_000.0, 0.0, 0.0], [1_000.0, 0.0, 0.0], [0.0, 0.0, 1_000.0]];
        game.npcs = ["fm-1", "fm-2", "fm-3"]
            .into_iter()
            .zip(offsets)
            .map(|(id, off)| {
                let mut npc = gmind_testgame::gun_game::Npc::new(id, "Frail Mycena", add(wreck_at, off));
                npc.seen_s = Some(0.0);
                npc
            })
            .collect();
        game.pass(5.0).await;
        let opts = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);
        let params = WreckRoundParams {
            lookouts: Some(&[]),
            return_to: Some(HERE),
            room: None,
            standoff_m: None,
            refuel: Some(false),
            fuel_floor_kg: None,
            min_fd_per_min: None,
            cast_over_m: None,
            nearby_m: Some(160_000.0),
            scanner_id: None,
            clear: None,
        };
        let out = execute_wreck_round(&mut game, &params, &mut ctx).await.unwrap();
        assert_eq!(out["ferals_cleared"], json!(3), "expected all 3 Frail Mycenas cleared: {out}");
        assert_eq!(out["raider_skipped"], json!(0), "{out}");
        assert!(game.looted.contains(&"guarded"), "wreck must be looted after auto-clearing: {out}");

        // 2. Insufficient generator power (< 2.61 MW for offline Railgun) or too few slugs skips guarded
        //    wreck and loots the free wreck (for both clear: None and explicit clear: Some).
        for (case, with_clear, generator_mw, loaded, spare) in [
            ("auto_no_power", false, 1.0, 4, 36),
            ("auto_low_slugs", false, 16.6, 2, 4),
            ("explicit_no_power", true, 1.0, 4, 36),
        ] {
            let mut g = LeapGame::new(HERE, [0.0; 3], 0.0);
            g.generator_mw = generator_mw;
            g.gun = Some(gmind_testgame::gun_game::Gun {
                online_s: f64::INFINITY,
                damage: 1_500.0,
                loaded,
                spare,
                ..gmind_testgame::gun_game::Gun::default()
            });
            g.mock.set_default("list_cargo", json!({"items": [{"type_name": "Railgun Slug", "quantity": spare}]}));
            g.wrecks = vec![
                ("guarded", "Spawn Container", wreck_at),
                ("free", "Spawn Container", free_at),
            ];
            g.raiders = vec![("Frail Mycena", wreck_at, [0.0; 3]); 3];
            let opts = RunOptions::default();
            let mut ctx = ExecContext::new(0.0, &opts);
            let clear = with_clear.then(ClearFerals::default);
            let params = WreckRoundParams {
                lookouts: Some(&[]),
                return_to: Some(HERE),
                room: None,
                standoff_m: None,
                refuel: Some(false),
                fuel_floor_kg: None,
                min_fd_per_min: None,
                cast_over_m: None,
                nearby_m: Some(160_000.0),
                scanner_id: None,
                clear: clear.as_ref(),
            };
            let out = execute_wreck_round(&mut g, &params, &mut ctx).await.unwrap();
            assert_eq!(g.looted, vec!["free"], "{case}: {out}");
            assert_eq!(out["raider_skipped"], json!(1), "{case}: {out}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn wreck_round_with_clear_skips_when_unarmed_or_out_of_ammo() {
        let wreck_at = add(HERE, [0.0, 30_000.0, 0.0]);
        let free_at = add(HERE, [0.0, -35_000.0, 0.0]);
        for (case, has_gun, loaded, spare) in [("unarmed", false, 0, 0), ("low_ammo", true, 1, 0)] {
            let mut game = LeapGame::new(HERE, [0.0; 3], 0.0);
            if has_gun {
                game.gun = Some(gmind_testgame::gun_game::Gun {
                    online_s: 0.0,
                    loaded,
                    spare,
                    ..gmind_testgame::gun_game::Gun::default()
                });
            }
            game.wrecks = vec![
                ("guarded", "Spawn Container", wreck_at),
                ("free", "Spawn Container", free_at),
            ];
            game.raiders = vec![("Caird", wreck_at, [0.0; 3]); 3];
            let opts = RunOptions::default();
            let mut ctx = ExecContext::new(0.0, &opts);
            let clear = ClearFerals::default();
            let params = WreckRoundParams {
                lookouts: Some(&[]),
                return_to: Some(HERE),
                room: None,
                standoff_m: None,
                refuel: Some(false),
                fuel_floor_kg: None,
                min_fd_per_min: None,
                cast_over_m: None,
                nearby_m: Some(160_000.0),
                scanner_id: None,
                clear: Some(&clear),
            };
            let out = execute_wreck_round(&mut game, &params, &mut ctx).await.unwrap();
            assert_eq!(game.looted, vec!["free"], "{case}: {out}");
            assert_eq!(out["raider_skipped"], json!(1), "{case}: {out}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn wreck_round_and_mission_avoid_zones_exclude_self_picked_fields() {
        let bad_field = [128.0e9, 0.0, 0.0];
        let good_field = [40.0e9, 0.0, 0.0];
        let mut atlas = Atlas::default();
        let mut sys = ghost_world::atlas::SystemAtlas::default();
        sys.solar_system_id = SYS_A;
        sys.wreck_fields = vec![
            WreckField {
                name: "Bad Field".into(),
                places: vec![bad_field],
                wrecks: 20.0,
                exchanges: 1.0,
                emptied_ms: 0,
            },
            WreckField {
                name: "Good Field".into(),
                places: vec![good_field],
                wrecks: 5.0,
                exchanges: 1.0,
                emptied_ms: 0,
            },
        ];
        atlas.systems.insert(SYS_A, sys);
        let zone = json!({
            "name": "Bad Field",
            "solar_system_id": SYS_A,
            "position": bad_field,
            "radius_m": 500_000.0
        });
        // Test both step-level avoid_zones and mission-level avoid_zones.
        let step_mission = json!({
            "format": 1,
            "name": "Step Avoid Bad Field",
            "steps": [{"do": "wreck_round", "refuel": false, "return_to": HERE, "avoid_zones": [zone]}]
        })
        .to_string();
        let header_mission = json!({
            "format": 1,
            "name": "Avoid Bad Field",
            "avoid_zones": [zone],
            "steps": [{"do": "wreck_round", "refuel": false, "return_to": HERE}]
        })
        .to_string();

        for (tag, raw) in [("step", step_mission), ("mission", header_mission)] {
            let mut game = LeapGame::new(HERE, good_field, 72.0);
            game.fuel_kg = 5_000.0;
            game.wrecks = vec![
                ("bad-w", "Spawn Container", bad_field),
                ("good-w", "Spawn Container", good_field),
            ];
            let opts = RunOptions { atlas: Some(atlas.clone()), ..RunOptions::default() };
            let m = gmind_mission::mission::parse_mission_doc_str(&raw).unwrap();
            let sm = gmind_mission::stack::StackedMission { assignment_id: None, id: tag.into(), priority: 1, source: None, mission: m };
            let report = gmind_mission::runner::run_missions(&mut game, &[sm], None, &opts).await.unwrap();
            assert!(report.failed.is_empty(), "{tag}: {:?}", report.failed);
            assert_eq!(game.looted, vec!["good-w"], "{tag}: must skip avoided field and loot good field");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_wreck_is_given_up_when_raiders_who_could_kill_the_ship_stay() {
        // From there a scan shows it again. The ship is hit on its way.
        let lookout = add(HERE, [0.0, -220_000.0, 0.0]);
        // The ship would survive an Armilla, but its first hit would end the round there with Corruption. It is not that
        // close to where the round ends.
        let armilla = [("Armilla", add(HERE, [0.0, 36_000.0, 0.0]), [0.0; 3])];
        for (raiders, lookouts, hit_s) in [
            (&PACK[..], &[][..], None),
            (&PACK, &[lookout], None),
            (&PACK, &[lookout], Some(90.0)),
            (&armilla, &[], None),
        ] {
            let out = round_past_raiders(raiders, &[], lookouts, hit_s).await;
            assert_eq!(out, json!([["free"], ["free"], 1]), "{raiders:?}, {lookouts:?}, {hit_s:?}");
        }
    }

    async fn round_with(
        game: &mut LeapGame,
        lookouts: &[Vec3],
        home: Vec3,
        mut opts: RunOptions,
    ) -> Value {
        Arc::make_mut(&mut opts.overlay).fuel.bingo_enforce = Some(true);
        try_round(game, lookouts, home, &opts).await.unwrap()
    }

    async fn try_round(
        game: &mut LeapGame,
        lookouts: &[Vec3],
        home: Vec3,
        opts: &RunOptions,
    ) -> Result<Value> {
        try_round_with(game, lookouts, home, opts, None).await
    }

    async fn try_round_with(
        game: &mut LeapGame,
        lookouts: &[Vec3],
        home: Vec3,
        opts: &RunOptions,
        refuel: Option<bool>,
    ) -> Result<Value> {
        // The last one shares the scan toward the first.
        let beacons = |point| [[0.0, 9e4, 0.0], [0.0, -9e4, 0.0], [2e4, 9e4, 0.0]].map(|to| add(point, to)).to_vec();
        let lookouts: Vec<_> =
            lookouts.iter().map(|&point| WreckLookout { name: None, point, beacons: beacons(point) }).collect();
        fly_round(game, Some(&lookouts), home, opts, refuel).await
    }

    async fn fly_round(
        game: &mut LeapGame,
        lookouts: Option<&[WreckLookout]>,
        home: Vec3,
        opts: &RunOptions,
        refuel: Option<bool>,
    ) -> Result<Value> {
        let hull_damage = game.hits.iter().filter(|(at_s, _)| *at_s < game.time_s).map(|hit| hit.1).sum();
        let mut ctx = ExecContext::new(hull_damage, opts);
        let params = WreckRoundParams {
            lookouts,
            return_to: Some(home),
            room: None,
            standoff_m: None,
            refuel,
            fuel_floor_kg: None,
            min_fd_per_min: None,
            cast_over_m: None,
            nearby_m: None,
            scanner_id: None,
            clear: None,
        };
        execute_wreck_round(game, &params, &mut ctx).await
    }

    #[tokio::test(start_paused = true)]
    async fn wreck_round_casts_to_far_lookouts_and_wrecks_and_home_below_the_fuel_floor() {
        let home = [500_000.0, 0.0, 0.0];
        let garden = [128.0e9, 0.0, 0.0];
        let second = add(garden, [0.0, 0.0, 836_000.0]);
        let mut game = LeapGame::new(home, garden, 72.0);
        game.wrecks = vec![
            ("near", "Spawn Container", add(garden, [0.0, 0.0, 200_000.0])),
            ("far", "Spawn Container", add(garden, [0.0, 0.0, -250_000.0])),
        ];
        // Three casts leave 605 kg, and the floor (530 kg) would stop a fourth unless it goes home.
        (game.fuel_kg, game.tank_kg, game.hold_kg) = (900.0, 999.0, 200.0);
        let out = round(&mut game, &[garden, second], home).await;
        assert_eq!((&out["total_looted"], &out["returned"]), (&json!(2), &json!(true)), "{out}");
        assert_eq!(game.casts.len(), 4, "{:?}", game.casts);
        assert_eq!([game.casts[0], game.casts[2], game.casts[3]], [garden, second, home]);
        let beside_m = norm(sub(game.casts[1], game.wrecks[1].2));
        assert!((beside_m - 1_680.0).abs() < 1.0, "cast to {beside_m:.0} m from the wreck");
        assert!(game.longest_flight_m <= DEFAULT_CAST_OVER_M, "{} m flown", game.longest_flight_m);
        assert_eq!(game.calls["refuel"], 2, "once as it sets out and once after the first cast");
    }

    #[tokio::test(start_paused = true)]
    async fn a_round_flies_from_field_to_field_and_names_those_that_the_fuel_does_not_cover() {
        let home = [500_000.0, 0.0, 0.0];
        let fields = [128.0e9, 160.0e9, 200.0e9].map(|x| [x, 0.0, 0.0]);
        let names = ["first", "second", "third"];
        // A cast takes 165 kg.
        for (fuel_kg, hold_kg, refuel, flown, missed_kg) in [
            (900.0, 0.0, None, 3, None),
            (849.0, 0.0, None, 2, Some(519)),
            (600.0, 0.0, None, 1, Some(435)),
            (510.0, 0.0, None, 0, Some(510)),
            // What the hold has counts if the ship refuels before each cast.
            (600.0, 300.0, None, 3, None),
            (600.0, 300.0, Some(false), 1, Some(435)),
        ] {
            let options = RunOptions::default();
            let mut game = LeapGame::new(home, fields[0], 72.0);
            (game.fuel_kg, game.tank_kg, game.hold_kg) = (fuel_kg, fuel_kg, hold_kg);
            game.wrecks = names.into_iter().zip(fields).map(|(id, at)| (id, "Spawn Container", at)).collect();
            let out = try_round_with(&mut game, &fields, home, &options, refuel).await.unwrap();
            assert_eq!(game.looted, names[..flown], "{fuel_kg} kg: {out}");
            let missed = (flown + 1..=3).map(|number| {
                let aboard_kg = missed_kg.unwrap();
                format!("lookout {number}: the fuel does not cover it: {aboard_kg} kg aboard, 520 kg needed")
            });
            assert_eq!(out["left_out"], json!(missed.collect::<Vec<_>>()), "{fuel_kg} kg");
            assert_eq!((&out["low_fuel_abort"], &out["returned"]), (&json!(flown < 3), &json!(true)));
            // Home only after the last field.
            let casts = if flown > 0 { flown + 1 } else { 0 };
            assert_eq!(game.casts.len(), casts, "{fuel_kg} kg: {:?}", game.casts);
        }
    }

    #[test]
    fn beacons_near_each_other_share_a_scan_that_is_aimed_between_them() {
        const HERE: Vec3 = [5.0e11, 0.0, 0.0];
        for (beacons, aims) in [
            (vec![], vec![]),
            (vec![10], vec![10.0]),
            (vec![0, 180], vec![0.0, 180.0]),
            (vec![0, 29], vec![14.5]),
            (vec![0, 31], vec![0.0, 31.0]),
            (vec![0, 47, 45, 4, 61], vec![2.0, 51.0]),
        ] {
            let at = |deg: &i32| {
                let (sin, cos) = f64::from(*deg).to_radians().sin_cos();
                add(HERE, scale([cos, sin, 0.0], 2.0e5))
            };
            let aimed = scan_aims(HERE, &beacons.iter().map(at).collect::<Vec<_>>());
            assert!(aimed.iter().all(|aim| (norm(*aim) - 1.0).abs() < 1e-9), "{aimed:?}");
            let aimed: Vec<f64> = aimed.iter().map(|aim| aim[1].atan2(aim[0]).to_degrees()).collect();
            let is_right = aimed.len() == aims.len() && aimed.iter().zip(&aims).all(|(a, b)| (a - b).abs() < 0.2);
            assert!(is_right, "toward {beacons:?}: {aimed:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_lookout_that_the_leap_reaches_needs_no_fuel_for_a_cast() {
        let (home, first) = ([500_000.0, 0.0, 0.0], [128.0e9, 0.0, 0.0]);
        let mut game = LeapGame::new(home, first, 72.0);
        game.fuel_kg = 600.0;
        let out = try_round(&mut game, &[first, add(first, [0.0, 0.0, 300_000.0])], home, &RunOptions::default()).await;
        let out = out.unwrap();
        assert_eq!((&out["left_out"], game.scans.len(), game.casts.len()), (&json!([]), 4, 2), "{out}");
    }

    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn a_leap_to_a_lookout_ends_there_and_one_to_a_wreck_brakes_beside_it() {
        let (home, first) = ([500_000.0, 0.0, 0.0], [128.0e9, 0.0, 0.0]);
        let clear = r#"echo {"kind":"clear"}"#;
        let detour_hook = Some(gmind_mission::exec::nav::WaypointDetourHook::parse_spec(clear).unwrap());
        let mut game = LeapGame::new(home, first, 72.0);
        let options = RunOptions { detour_hook, ..RunOptions::default() };
        let out = round_with(&mut game, &[first, add(first, [0.0, 0.0, 300_000.0])], home, options.clone()).await;
        let (scans, flights, leaps) = (game.scans.len(), game.flown_from.len(), game.engaged.len());
        assert_eq!((scans, flights, leaps), (4, 1, 1), "flew the rest at sublight speed: {out}");
        let mut game = LeapGame::new(home, [0.0; 3], 0.0);
        game.wrecks = vec![("far", "Spawn Container", add(home, [0.0, 150_000.0, 0.0]))];
        let out = round_with(&mut game, &[], home, options).await;
        assert_eq!((&game.looted[..], game.engaged.len()), (&["far"][..], 3), "one there, one back and one home: {out}");
    }

    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn a_round_loots_while_the_ship_coasts_in_and_tries_again_when_the_game_refuses() {
        let home = [500_000.0, 0.0, 0.0];
        let wreck = |id, km: f64| (id, "Spawn Container", add(home, [0.0, 1_000.0 * km, 0.0]));
        // The game takes loots at any speed, or only slow ones. Or it takes 0.9 s for an order, and the ship runs past both
        // wrecks so fast that it would be out of reach again before the game had emptied them.
        let any = f64::INFINITY;
        for (loot_mps, order_s, first_km, orders, is_fast) in
            [(any, 0.11, 50.0, 2, true), (200.0, 0.11, 50.0, 4, false), (any, 0.9, 4.1, 2, false)]
        {
            let clear = r#"echo {"kind":"clear"}"#;
            let detour_hook = Some(gmind_mission::exec::nav::WaypointDetourHook::parse_spec(clear).unwrap());
            let mut game = LeapGame::new(home, [0.0; 3], 0.0);
            game.wrecks = vec![wreck("first", first_km), wreck("second", 60.0)];
            (game.loot_mps, game.order_s) = (loot_mps, order_s);
            let options = RunOptions { detour_hook, ..RunOptions::default() };
            let out = round_with(&mut game, &[], home, options).await;
            let case = format!("up to {loot_mps} m/s, {order_s} s: looted at {:?} m/s", game.looted_mps);
            assert_eq!((&game.looted[..], game.calls["loot"]), (&["first", "second"][..], orders), "{case}: {out}");
            assert!(game.looted_mps.iter().all(|mps| (*mps > 300.0) == is_fast), "{case}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_round_leaves_a_wreck_only_when_the_game_has_emptied_it() {
        let home = [500_000.0, 0.0, 0.0];
        let wreck = |id, km: f64| (id, "Spawn Container", add(home, [0.0, 1_000.0 * km, 0.0]));
        let mut left_s = Vec::new();
        // The game takes this long, or forever. Something in two of the wrecks may not fit into the hold.
        let bulky = vec!["in reach too", "far"];
        for (emptied_s, bulky) in [(0.0, vec![]), (3.0, vec![]), (3.0, bulky), (7.0, vec![]), (f64::INFINITY, vec![])] {
            let mut game = LeapGame::new(home, [0.0; 3], 0.0);
            game.wrecks = vec![wreck("beside", 1.0), wreck("in reach too", 2.0), wreck("far", 60.0)];
            (game.emptied_s, game.bulky) = (emptied_s, bulky);
            let out = round_with(&mut game, &[], home, RunOptions::default()).await;
            let looted = if emptied_s.is_infinite() { &[][..] } else { &["beside", "in reach too", "far"] };
            assert_eq!((&game.looted[..], &out["total_looted"]), (looted, &json!(3)), "{emptied_s} s: {out}");
            // It counts until the Leap away from the last wreck: the last few km home may go by Leap or on the engines.
            let from_far = |(_, at): &&(f64, Vec3)| norm(sub(*at, game.wrecks[2].2)) < 5_000.0;
            left_s.push(game.engaged.iter().find(from_far).expect("no Leap away from the last wreck").0);
        }
        let longer_s: Vec<f64> = left_s.iter().map(|s| s - left_s[0]).collect();
        // It leaves the reach of one twice, and each time it takes 3 s to turn. It gives up after 30 s or when it is out
        // of reach.
        let most_s = [0.1, 1.0, 8.0, 8.0, 40.0];
        assert!(longer_s.iter().zip(most_s).all(|(longer_s, most_s)| *longer_s < most_s), "{longer_s:?} s longer");
    }

    #[tokio::test(start_paused = true)]
    async fn the_ship_is_ready_to_leap_when_the_goods_are_aboard() {
        let home = [500_000.0, 0.0, 0.0];
        let wreck = |id, km: f64| (id, "Spawn Container", add(home, [0.0, 1_000.0 * km, 0.0]));
        // The game answers the loot after 3.8 s, or 5 s when it takes longer for each look. The turn takes 3 s.
        for (emptied_s, gap_s, most_s) in [(3.0, 0.0, 7.2), (3.0, 0.1, 8.2), (7.0, 0.0, 11.0)] {
            let mut game = LeapGame::new(home, [0.0; 3], 0.0);
            // The first one does not stand in the way to the second.
            let beside = ("beside", "Spawn Container", add(home, [0.0, 0.0, 1_000.0]));
            game.wrecks = vec![beside, wreck("far", 60.0)];
            (game.emptied_s, game.reply_gap_s) = (emptied_s, gap_s);
            let out = round_with(&mut game, &[], home, RunOptions::default()).await;
            assert_eq!(game.looted, ["beside", "far"], "{emptied_s} s: {out}");
            let leaped_s = game.engaged[0].0;
            assert!(leaped_s < most_s, "goods after {emptied_s} s, answers {gap_s} s apart: on after {leaped_s:.2} s");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn the_ship_has_turned_for_a_cast_when_the_goods_are_aboard() {
        let (here, field) = ([500_000.0, 0.0, 0.0], [128.0e9, 0.0, 0.0]);
        let home = add(field, [0.0, 0.0, 100_000.0]);
        let mut game = LeapGame::new(here, field, 72.0);
        game.wrecks = vec![("beside", "Spawn Container", add(here, [0.0, 1_000.0, 0.0]))];
        let out = round_with(&mut game, &[field], home, RunOptions::default()).await;
        assert_eq!((&game.looted[..], &game.casts[..]), (&["beside"][..], &[field][..]), "{out}");
        // The game answers the loot after 3.8 s and empties the wreck 3 s later. The turn takes 3 s.
        assert!(game.set_out_s < 8.0, "set out after {:.2} s", game.set_out_s);
        let (_, landed) = game.flown_from.iter().find(|(at_s, _)| *at_s > game.landed_s).unwrap();
        let off_m = norm(sub(*landed, field));
        assert!(off_m < 100.0, "landed {off_m:.0} m off");
        let far_m = game.longest_flight_m;
        assert!(far_m < 200_000.0, "a flight to a point {far_m:.0} m away, which the game may not take");
    }

    #[tokio::test(start_paused = true)]
    async fn a_round_goes_home_when_a_cast_would_leave_too_little_fuel_for_the_way_home() {
        let home = [500_000.0, 0.0, 0.0];
        let fields = [128.0e9, 160.0e9].map(|x| [x, 0.0, 0.0]);
        // The policy keeps 530 kg after each cast, and the round only 350 kg.
        for (fields, missed) in [(&fields[..], "lookout 2"), (&fields[..1], "Miner Wreck")] {
            let mut game = LeapGame::new(home, fields[0], 72.0);
            game.fuel_kg = 850.0;
            let far = add(fields[0], [0.0, 900_000.0, 0.0]);
            game.wrecks = vec![("first", "Spawn Container", fields[0]), ("far", "Miner Wreck", far)];
            game.hidden = vec!["far"];
            let out = round(&mut game, fields, home).await;
            assert_eq!((&game.looted[..], &out["returned"]), (&["first"][..], &json!(true)), "{missed}: {out}");
            let left_out = out["left_out"].as_array().unwrap();
            let is_told = left_out.len() == 1 && left_out[0].as_str().unwrap().starts_with(&format!("{missed}: {BINGO_FUEL}"));
            assert!(is_told && out["low_fuel_abort"] == true, "{missed}: {out}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn an_interrupted_way_home_does_not_forget_the_lookout_that_the_fuel_did_not_cover() {
        let home = [500_000.0, 0.0, 0.0];
        let fields = [128.0e9, 160.0e9].map(|x| [x, 0.0, 0.0]);
        // The round's own floor refuses the second lookout, or the fuel policy.
        for (fuel_kg, bingo_enforce, why) in [(650.0, None, "the fuel does not"), (850.0, Some(true), BINGO_FUEL)] {
            let mut landed_s = None;
            for tries in [1, 2] {
                let mut game = LeapGame::new(home, fields[0], 72.0);
                game.fuel_kg = fuel_kg;
                game.hits = landed_s.map(|at_s| (at_s - 1.0, 26.0)).into_iter().collect();
                let mut options = RunOptions::default();
                Arc::make_mut(&mut options.overlay).fuel.bingo_enforce = bingo_enforce;
                let mut outs = Vec::new();
                while outs.last().is_none_or(Result::is_err) {
                    outs.push(try_round(&mut game, &fields, home, &options).await);
                }
                landed_s = Some(game.time_s);
                let out = outs.last().unwrap().as_ref().unwrap();
                let left_out = out["left_out"].as_array().unwrap();
                let is_named = left_out[0].as_str().unwrap().starts_with(&format!("lookout 2: {why}"));
                assert_eq!((outs.len(), left_out.len(), is_named), (tries, 1, true), "{out}");
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_far_wreck_goes_before_the_next_field_only_if_the_fuel_covers_both() {
        let home = [500_000.0, 0.0, 0.0];
        let fields = [128.0e9, 160.0e9].map(|x| [x, 0.0, 0.0]);
        let missed = "Miner Wreck: the fuel does not cover it: 470 kg aboard, 520 kg needed";
        for (fuel_kg, looted, left_out) in [
            (900.0, &["near", "far", "next"][..], &[][..]),
            (850.0, &["near", "next", "far"], &[]),
            (800.0, &["near", "next"], &[missed]),
        ] {
            let mut game = LeapGame::new(home, fields[0], 72.0);
            game.fuel_kg = fuel_kg;
            game.wrecks = vec![
                ("near", "Spawn Container", fields[0]),
                ("far", "Spawn Container", add(fields[0], [0.0, 900_000.0, 0.0])),
                ("next", "Spawn Container", fields[1]),
            ];
            game.hidden = vec!["far"];
            let out = try_round(&mut game, &fields, home, &RunOptions::default()).await.unwrap();
            assert_eq!((&game.looted[..], &out["left_out"]), (looted, &json!(left_out)), "{fuel_kg} kg: {out}");
            assert_eq!(out["low_fuel_abort"], !left_out.is_empty(), "{fuel_kg} kg: {out}");
            assert_eq!(game.casts.len(), looted.len() + 1, "{:?}", game.casts);
        }
    }

    fn new_wreck(kind: &str, position: Vec3) -> Wreck {
        Wreck { kind: kind.into(), position, dead_raider: false, spawned: true, put_off: false, shut: None }
    }

    #[test]
    fn a_round_that_leaves_a_lookout_gives_up_the_wrecks_nearest_to_it() {
        let place = |km: f64| [1_000.0 * km, 0.0, 0.0];
        let lookout = |name: Option<&str>, km| {
            WreckLookout { name: name.map(str::to_owned), point: place(km), beacons: Vec::new() }
        };
        let lookouts = [lookout(Some("North"), 0.0), lookout(None, 800.0), lookout(Some("South"), 9e6)];
        let set_out_for = vec![lookouts[0].clone()];
        let mut so_far = SoFar { set_out_for, stage: Stage::Scanned(7), ..SoFar::default() };
        so_far.seen = vec![place(300.0), place(500.0), place(20.0)];
        so_far.finds.visited = vec!["first".into()];
        for (id, km) in [("west", -900.0), ("between", 300.0), ("east", 500.0)] {
            so_far.to_visit.insert(id.into(), new_wreck("Miner Wreck", place(km)));
        }
        let (mut progress, mut chosen) = (json!(so_far), json!(so_far));
        assert_eq!(leave_lookout(&mut progress, Some(&lookouts), "attacked").as_deref(), Some("North"));
        let after: SoFar = serde_json::from_value(progress.clone()).unwrap();
        assert_eq!((&after.set_out_for[..], after.stage), (&lookouts[..2], Stage::SetOut));
        assert_eq!(after.finds.visited, ["first"]);
        assert_eq!(json!([after.given_up, after.to_visit.keys().collect::<Vec<_>>()]), json!([["between", "west"], ["east"]]));
        assert_eq!(leave_lookout(&mut progress, Some(&lookouts), "no way").as_deref(), Some("lookout 2"));
        // There is nothing after the last one, and nothing to leave before the first.
        let last = progress.clone();
        assert_eq!(leave_lookout(&mut progress, Some(&lookouts), "attacked"), None);
        assert_eq!(progress, last);
        assert_eq!(found_by_then(progress.clone())["left_out"], json!(["North: attacked", "lookout 2: no way"]));
        assert_eq!(leave_lookout(&mut Value::Null, Some(&lookouts), "attacked"), None);
        // The atlas learns where the wrecks stood at the first but for those given up, and has nothing from the second,
        // where the ship has not looked.
        let visits = visits_by_then(&progress);
        assert_eq!(visits[0], WreckVisit { at: place(0.0), at_ms: 7, wrecks: Some(vec![place(500.0), place(20.0)]) });
        assert_eq!((visits.len(), visits[1].at, &visits[1].wrecks), (2, place(800.0), &None));
        assert!(visits[1].at_ms > 1_700_000_000_000 && visits_by_then(&Value::Null).is_empty());

        // A round that chooses its lookouts leaves each once, and looks for the next when it goes on.
        assert_eq!(leave_lookout(&mut chosen, None, "attacked").as_deref(), Some("North"));
        let after: SoFar = serde_json::from_value(chosen.clone()).unwrap();
        assert_eq!((after.set_out_for.len(), after.stage, after.to_visit.len()), (1, Stage::Left, 0));
        assert_eq!(leave_lookout(&mut chosen, None, "attacked"), None);
        assert_eq!(leave_lookout(&mut Value::Null, None, "attacked"), None);
    }

    /// A field that is `x_gm` from the star, with places 20 km from each other and a wreck at each of them. The names of
    /// the wrecks begin with the letter of their field.
    fn field(x_gm: f64, names: &[&'static str]) -> (WreckField, Vec<(&'static str, &'static str, Vec3)>) {
        let place = |n: usize| [x_gm * 1e9, 0.0, 20_000.0 * n as f64];
        let wrecks: Vec<_> = names.iter().enumerate().map(|(n, &name)| (name, "Spawn Container", place(n))).collect();
        let places = wrecks.iter().map(|wreck| wreck.2).collect();
        (WreckField { places, wrecks: names.len() as f64, exchanges: 1.0, ..WreckField::default() }, wrecks)
    }

    /// Lets a round choose from these fields of the atlas, and tells which wrecks of which field it has looted in turn,
    /// and how often it has cast.
    async fn round_through(
        game: &mut LeapGame,
        fields: &[WreckField],
        mut options: RunOptions,
    ) -> (String, usize, Value) {
        let mut atlas = Atlas::default();
        atlas.system_mut(SYS_A).wreck_fields = fields.to_vec();
        options.atlas = Some(atlas);
        (game.fuel_kg, game.sunny_k) = (9_000.0, 200.0);
        let out = fly_round(game, None, HERE, &options, Some(false)).await.unwrap();
        (game.looted.iter().map(|name| &name[..1]).collect(), game.casts.len(), out)
    }

    #[tokio::test(start_paused = true)]
    async fn a_round_without_lookouts_goes_through_the_known_fields_the_best_first() {
        let (few, some) = field(128.0, &["f1", "f2"]);
        let (many, others) = field(40.0, &["m1", "m2", "m3", "m4"]);
        let begin = || {
            let mut game = LeapGame::new(HERE, [128e9, 0.0, 0.0], 72.0);
            game.wrecks = [&some[..], &others].concat();
            game
        };
        let mut game = begin();
        let (looted, casts, out) = round_through(&mut game, &[few.clone(), many.clone()], RunOptions::default()).await;
        assert_eq!((&looted[..], casts, &out["returned"], &out["lookouts"]), ("mmmmff", 3, &json!(true), &json!(2)));
        let landed_m = many.places.iter().map(|&place| norm(sub(game.casts[0], place))).fold(f64::MAX, f64::min);
        assert!((landed_m - 1_680.0).abs() < 1.0, "{landed_m} m from the nearest wreck");

        // One that a ship has emptied waits for new wrecks, which come within 73 minutes, or when the clock tells.
        let ago = |min: u64| now_ms() - min * 60_000;
        for (what, emptied_min, clock, expected) in [
            ("the wrecks are probably the same", 25, None, "ff"),
            ("half of them have others", 36, None, "ffmmmm"),
            ("others have probably come", 60, None, "mmmmff"),
            ("others have just come", 25, Some((SYS_A, 24, None)), "mmmmff"),
            ("others came before", 25, Some((SYS_A, 26, None)), "ff"),
            ("others must have come", 25, Some((SYS_A, 90, Some(66))), "mmmmff"),
            ("others have come in another system", 25, Some((SYS_B, 24, None)), "ff"),
        ] {
            let emptied = WreckField { emptied_ms: ago(emptied_min), ..many.clone() };
            let wreck_clock = clock.map(|(solar_system_id, last_min, every_min): (_, _, Option<u64>)| {
                let every_ms = every_min.map(|min| min * 60_000);
                WreckClock { solar_system_id, server_run: 5, last_ms: ago(last_min), every_ms }
            });
            let options = RunOptions { wreck_clock, ..RunOptions::default() };
            let (looted, ..) = round_through(&mut begin(), &[few.clone(), emptied], options).await;
            assert_eq!(looted, expected, "{what}");
        }

        // The events may tell of an exchange that the loop has not looked at yet.
        let mut game = begin();
        let mut number = 5_000_000_010_u64;
        for (event, ids, then_s) in [
            ("object_added", ["x1", "x2"], 1.0),
            ("object_removed", ["x1", "x2"], 5.0),
            ("object_added", ["y1", "y2"], 30.0),
        ] {
            for id in ids {
                number += 1;
                let what = json!({"ball_id": id, "item_id": number, "group_name": "Spawn Container"});
                game.signals.ingest(&json!({"event": event, "payload": what}), None);
            }
            game.pass(then_s).await;
        }
        let emptied = WreckField { emptied_ms: ago(25), ..many };
        let options = RunOptions { signals: Some(Arc::clone(&game.signals)), ..RunOptions::default() };
        assert_eq!(round_through(&mut game, &[few, emptied], options).await.0, "mmmmff");
    }

    #[tokio::test(start_paused = true)]
    async fn a_round_without_lookouts_chooses_no_field_twice_and_ends_in_time() {
        let (near, some) = field(40.0, &["n1", "n2"]);
        let (far, others) = field(128.0, &["far"]);
        let begin = || {
            let mut game = LeapGame::new(HERE, [128e9, 0.0, 0.0], 72.0);
            game.wrecks = [&some[..], &others].concat();
            game
        };
        let fields = [near.clone(), far.clone()];
        let after_min = |min: u64| {
            let options = RunOptions::default();
            options.progress.set(&SoFar { began_ms: now_ms() - min * 60_000, ..SoFar::default() });
            options
        };
        // It sets out for the last one shortly before the hour is over.
        for (min, expected) in [(0, "nnf"), (62, "nn"), (64, "")] {
            let (looted, _, out) = round_through(&mut begin(), &fields, after_min(min)).await;
            assert_eq!((&looted[..], &out["returned"]), (expected, &json!(true)), "after {min} minutes");
        }
        // Fields that nobody has seen a wreck at, that are to be avoided, or that bring too little.
        let nothing = field(40.0, &[]).0;
        assert_eq!(round_through(&mut begin(), &[nothing, far.clone()], RunOptions::default()).await.0, "f");
        let mut options = RunOptions::default();
        let (position, radius_m) = (near.places[0], 5e6);
        let zone = AvoidZone { name: "camp".into(), solar_system_id: Some(SYS_A), position, radius_m };
        Arc::make_mut(&mut options.overlay).avoid_zones.push(zone);
        assert_eq!(round_through(&mut begin(), &fields, options).await.0, "f");

        // When there is no way to a field, the round goes on to the next.
        let mut game = begin();
        game.reach_m = 100e9;
        game.cover = Some(([90e9, 0.0, 0.0], 20e9));
        let (looted, _, out) = round_through(&mut game, &fields, RunOptions::default()).await;
        assert_eq!((&looted[..], out["left_out"].as_array().unwrap().len()), ("nn", 1), "{out}");
    }

    #[tokio::test(start_paused = true)]
    async fn the_fields_ahead_are_those_worth_it_that_the_round_gets_to_in_time() {
        let field = |name: &str, x_gm: f64, wrecks| {
            let places = vec![add(HERE, [x_gm * 1e9, 0.0, 0.0])];
            WreckField { name: name.into(), places, wrecks, exchanges: 1.0, emptied_ms: 0 }
        };
        let mut atlas = Atlas::default();
        // Each takes a cast and six scans, 106 s in all, and 6 s for each wreck.
        atlas.system_mut(SYS_A).wreck_fields =
            vec![field("one", 1.0, 1.0), field("two", 2.0, 2.0), field("ten", 3.0, 10.0), field("camp", 4.0, 30.0)];
        let mut options = RunOptions { atlas: Some(atlas), ..RunOptions::default() };
        let (position, radius_m) = ([4e9, 0.0, 0.0], 5e6);
        let camp = AvoidZone { name: "camp".into(), solar_system_id: Some(SYS_A), position, radius_m };
        Arc::make_mut(&mut options.overlay).avoid_zones.push(camp);
        let names = |ahead: &[Ahead]| {
            let names: Vec<_> = ahead.iter().map(|ahead| ahead.lookout.name.as_deref().unwrap()).collect();
            names.join(" ")
        };
        // Where the ship is, how long the round has been under way, the least Feral Data a minute, and the fields.
        let far = [9e9, 0.0, 0.0];
        for (place, stage, after_min, min_fd_per_min, expected) in [
            (far, Stage::Left, 0.0, 0.0, "ten two one"),
            // A minute brings 1.4 times 0.54, 1.02 and 3.6 wrecks.
            (far, Stage::Left, 0.0, 1.2, "ten two"),
            (far, Stage::Left, 0.0, 2.0, "ten"),
            // The best takes 2.8 minutes, and the next 2.0.
            (far, Stage::Left, 58.0, 0.0, "ten two one"),
            (far, Stage::Left, 59.0, 0.0, "ten two"),
            (far, Stage::Left, 62.0, 0.0, "ten"),
            (far, Stage::Left, 63.0, 0.0, ""),
            // The one that the round is at is not ahead of it, whether it has scanned there or not.
            ([2e9, 0.0, 0.0], Stage::Left, 0.0, 0.0, "ten two one"),
            ([2e9, 0.0, 0.0], Stage::SetOut, 0.0, 0.0, "ten one"),
            ([2e9, 0.0, 0.0], Stage::Scanned(7), 0.0, 0.0, "ten one"),
        ] {
            let place = add(HERE, place);
            let mut game = LeapGame::new(place, HERE, 72.0);
            let set_out_for = vec![WreckLookout { name: None, point: place, beacons: Vec::new() }];
            let began_ms = now_ms() - (after_min * 60e3) as u64;
            let mut round = begun(SoFar { began_ms, set_out_for, stage, ..SoFar::default() });
            round.min_fd_per_min = min_fd_per_min;
            let mut ctx = ExecContext::new(0.0, &options);
            let ahead = round.ahead(&mut game, None, &mut ctx).await.unwrap();
            let what = format!("{stage:?} at {place:?} after {after_min} min, {min_fd_per_min} a minute");
            assert_eq!(names(&ahead), expected, "{what}");
        }

        // What the round has emptied itself, 45 minutes ago, waits until others have come for sure.
        let ago = |min: u64| now_ms() - min * 60_000;
        for (exchange_min, expected) in [(None, "two one"), (Some(46), "two one"), (Some(40), "ten two one")] {
            let mut game = LeapGame::new(HERE, [9e9, 0.0, 0.0], 72.0);
            let visit = WreckVisit { at: add(HERE, [3e9, 0.0, 0.0]), at_ms: ago(45), wrecks: Some(Vec::new()) };
            let round = begun(SoFar { began_ms: ago(50), visits: vec![visit], ..SoFar::default() });
            options.wreck_clock = exchange_min.map(|min| {
                WreckClock { solar_system_id: SYS_A, server_run: 5, last_ms: ago(min), every_ms: None }
            });
            let ahead = round.ahead(&mut game, None, &mut ExecContext::new(0.0, &options)).await.unwrap();
            assert_eq!(names(&ahead), expected, "others came {exchange_min:?} min ago");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_round_that_knows_no_field_looks_around_where_it_is_and_learns_what_it_finds() {
        let at = |km: f64| add(HERE, [0.0, 0.0, 1_000.0 * km]);
        for (wrecks, looted) in [(vec![("a", 200.0), ("b", 230.0), ("c", 700.0)], "rabc"), (vec![], "r")] {
            let mut game = LeapGame::new(HERE, at(1.0), 72.0);
            game.wrecks = wrecks.iter().map(|&(id, km)| (id, "Spawn Container", at(km))).collect();
            game.wrecks.push(("raider", "Wreck", at(30.0)));
            game.hidden = vec!["a", "b", "c"];
            let (options, start_ms) = (RunOptions::default(), now_ms());
            let found = round_through(&mut game, &[], options.clone()).await;
            let first_scan_ms = start_ms + (1_000.0 * game.scans[0].0) as u64;
            let (told, scans) = (&found.2["lookouts"], game.scans.len().min(6));
            assert_eq!((&found.0[..], scans, told), (looted, 6, &json!(1)), "{}", found.2);
            let visits = visits_by_then(&options.progress.value());
            // It looks around beside the dead raider. The scans take 44 s, and the wrecks may be exchanged meanwhile.
            assert!(visits.len() == 1 && norm(sub(visits[0].at, at(30.0))) < 2_500.0, "{visits:?}");
            assert!((0..500).contains(&(first_scan_ms - visits[0].at_ms)), "{visits:?}, first scan at {first_scan_ms}");
            assert_eq!(visits[0].wrecks.as_ref().map(Vec::len), Some(wrecks.len()), "the dead raider is none of them");
        }
        // Without a scanner it finds nothing, and says so.
        let mut game = LeapGame::new(HERE, at(1.0), 72.0);
        game.strip();
        let refused = fly_round(&mut game, None, HERE, &RunOptions::default(), None).await.unwrap_err();
        assert!(refused.to_string().contains("Directional Scanner"), "{refused}");
    }

    #[tokio::test(start_paused = true)]
    async fn wreck_round_loots_what_each_lookout_shows_before_going_on() {
        let home = [500_000.0, 0.0, 0.0];
        let first = [128.0e9, 0.0, 0.0];
        let second = add(first, [0.0, 0.0, 400_000.0]);
        let mut game = LeapGame::new(home, first, 72.0);
        game.fuel_kg = 5_000.0;
        let south = add(first, [0.0, 0.0, -100_000.0]);
        game.wrecks = vec![
            ("beyond", "Spawn Container", add(second, [0.0, 0.0, 100_000.0])),
            ("between", "Spawn Container", add(first, [0.0, 0.0, 200_000.0])),
            ("raider aside", "Wreck", add(first, [100_000.0, 0.0, 0.0])),
            ("raider close", "Wreck", add(south, [0.0, 8_000.0, 0.0])),
            ("south", "Spawn Container", south),
        ];
        // Only a scan shows these from afar.
        game.hidden = vec!["south", "raider close", "beyond"];
        let out = round(&mut game, &[first, second], home).await;
        assert_eq!(game.looted, ["south", "raider close", "between", "beyond"], "{out}");
        assert_eq!((&out["total_looted"], &out["visited"]), (&json!(4), &json!(game.looted)));
        assert_eq!(out["feral_data"], 4, "one in each");
        assert_eq!(out["new_wrecks"], 3, "a dead raider does not tell of new wrecks");
        assert_eq!(game.too_early, 0, "orders while the game still had the ship");
        let late_s = game.commit_delays_s.iter().copied().fold(0.0, f64::max);
        assert!(late_s < 0.6, "cast {late_s:.1} s after it was lined up");
        assert!((1.0..2.1).contains(&game.unread_s), "scanned {:.1} s without a look", game.unread_s);
    }

    #[tokio::test(start_paused = true)]
    async fn wreck_round_visits_what_a_scan_shows_for_a_moment_and_at_any_distance() {
        let home = [500_000.0, 0.0, 0.0];
        let first = [128.0e9, 0.0, 0.0];
        let second = add(first, [0.0, 0.0, 836_000.0]);
        let mut game = LeapGame::new(home, first, 72.0);
        game.fuel_kg = 5_000.0;
        // Seen from the first lookout, of which only the first is within Leap reach. The second lookout
        // is 339 km from the next.
        game.wrecks = vec![
            ("gone before the scan ends", "Spawn Container", add(first, [0.0, 0.0, -286_000.0])),
            ("far from both", "Spawn Container", add(first, [0.0, -900_000.0, 0.0])),
            ("near the second", "Spawn Container", add(second, [339_000.0, 0.0, 0.0])),
        ];
        game.hidden = game.wrecks.iter().map(|wreck| wreck.0).collect();
        game.fleeting = game.hidden.clone();
        let out = round(&mut game, &[first, second], home).await;
        assert_eq!(game.looted, game.hidden, "{out}");
        // Both lookouts, the wreck far from both, and home.
        assert_eq!(game.casts.len(), 4, "{:?}", game.casts);
        assert_eq!((game.casts[0], game.casts[2], game.casts[3]), (first, second, home));
    }

    #[tokio::test(start_paused = true)]
    async fn a_round_goes_on_from_where_a_cast_broke_near_its_goal() {
        let garden = [128.0e9, 0.0, 0.0];
        // How far short of the lookout and of home the casts break, and how often the ship Leaps before its first scan.
        for (breaks_short_m, leaps) in [([282_000.0, 0.0], 1), ([40_000.0, 0.0], 0), ([0.0, 282_000.0], 0)] {
            let mut game = LeapGame::new(HERE, garden, 72.0);
            (game.fuel_kg, game.breaks_short_m) = (5_000.0, breaks_short_m.into());
            game.wrecks = vec![("only", "Spawn Container", add(garden, [0.0, 30_000.0, 0.0]))];
            let out = round(&mut game, &[garden], HERE).await;
            assert_eq!((&game.looted[..], &out["returned"]), (&["only"][..], &json!(true)), "{breaks_short_m:?}: {out}");
            let (first_scan_s, _) = game.scans[0];
            let before = game.engaged.iter().filter(|(at_s, _)| *at_s < first_scan_s).count();
            assert_eq!((before, game.casts.len()), (leaps, 2), "{breaks_short_m:?}");
            let home_m = norm(sub(game.position, HERE));
            assert!(home_m < 700.0, "{breaks_short_m:?}: {home_m:.0} m from home");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_round_whose_ship_cannot_scan_says_why() {
        const SHIELD: &str = "Not possible while the Mass Displacement Shield is active.";
        let garden = [128.0e9, 0.0, 0.0];
        for (lacks, refused, casts, why) in [
            ("Directional Scanner", None, 0, "mission requirement not met: missing module \"Directional Scanner\", "),
            ("Gravity Sensor", None, 0, "mission requirement not met: missing module \"Gravity Sensor\", "),
            ("nothing", Some(SHIELD), 1, "the scan failed: REFUSED: Not possible while the Mass Displacement Shield"),
        ] {
            let mut game = LeapGame::new(HERE, garden, 72.0);
            (game.fuel_kg, game.scans_refused) = (5_000.0, refused);
            game.wrecks = vec![("near", "Spawn Container", add(HERE, [0.0, 300.0, 0.0]))];
            let mut modules = game.fitted();
            modules.retain(|module| module["type_name"] != lacks);
            game.mock.set_default("list_modules", json!({"modules": modules}));
            let told = try_round(&mut game, &[garden], HERE, &RunOptions::default()).await.unwrap_err();
            assert!(told.to_string().starts_with(why), "{told:#}");
            assert_eq!((game.casts.len(), game.looted.len()), (casts, casts), "{lacks}");
            // What is in view takes no scan.
            game.looted.clear();
            let _ = round(&mut game, &[], HERE).await;
            assert_eq!(game.looted.len(), 1 - casts, "{lacks}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_round_scans_with_the_scanner_that_its_mission_names() {
        // Only a scan shows the wreck from the lookout.
        let garden = [128.0e9, 0.0, 0.0];
        let there = add(garden, [0.0, 90_000.0, 0.0]);
        for (named, looted) in [(None, 0), (Some(SCANNER_ID), 1)] {
            let mut game = LeapGame::new(HERE, garden, 72.0);
            (game.fuel_kg, game.hidden) = (5_000.0, vec!["only"]);
            game.wrecks = vec![("only", "Spawn Container", there)];
            // The game refuses the first one.
            let mut modules = game.fitted();
            modules.insert(0, json!({"module_id": 7, "type_name": "Directional Scanner"}));
            game.mock.set_default("list_modules", json!({"modules": modules}));
            let lookout = json!({"point": garden, "beacons": [there]});
            let steps = json!([{"do": "wreck_round", "lookouts": [lookout], "scanner_id": named}]);
            let steps = parse_mission_str(&steps.to_string()).unwrap();
            run_mission(&mut game, &steps, &RunOptions::default()).await.unwrap();
            assert_eq!(game.looted.len(), looted, "{named:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn wreck_round_looks_again_before_it_casts_to_a_wreck() {
        let garden = [128.0e9, 0.0, 0.0];
        let wreck = |id, km: f64| (id, "Spawn Container", add(garden, [0.0, 0.0, 1_000.0 * km]));
        // When the round scans at the lookout, and when it is on its way to the near wreck.
        const SCANNING_S: f64 = 49.0;
        const LATER_S: f64 = 75.0;
        const NEVER_S: f64 = f64::INFINITY;
        for (what, near_km, exchanges, scans_fail_from_s, looks, looted, left_out) in [
            ("it is still there", 200.0, vec![], NEVER_S, 1, ["near", "far"], json!([])),
            (
                "another has taken its place",
                200.0,
                vec![(LATER_S, vec![wreck("near", 200.0), wreck("new", 880.0)])],
                NEVER_S,
                2,
                ["near", "new"],
                json!(["a scan no longer shows the Miner Wreck"]),
            ),
            ("the scan fails", 200.0, vec![], LATER_S, 1, ["near", "far"], json!([])),
            ("it is too far away for a scan to tell", -200.0, vec![], NEVER_S, 0, ["near", "far"], json!([])),
        ] {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], garden, 72.0);
            game.fuel_kg = 5_000.0;
            game.wrecks = vec![wreck("near", near_km), wreck("far", 900.0)];
            (game.exchanges, game.scans_fail_from_s) = (exchanges, scans_fail_from_s);
            game.hidden = vec!["far", "new"];
            game.fleeting = game.hidden.clone();
            game.scan_reach_m = 950_000.0;
            // An order to a printer could keep the answers back until the wreck is out of view again.
            let signals = Arc::clone(&game.signals);
            game.then = Some((SCANNING_S, Box::new(move || assert!(signals.needs_answers()))));
            let options = RunOptions { signals: Some(Arc::clone(&game.signals)), ..RunOptions::default() };
            // Home is so near the far wreck that the last cast goes to that.
            let home = add(garden, [0.0, 0.0, 930_000.0]);
            let out = round_with(&mut game, &[garden], home, options).await;
            assert_eq!((&game.looted[..], &out["left_out"]), (&looted[..], &left_out), "{what}: {out}");
            let toward_it: Vec<_> = game.scans.iter().filter(|(_, aim)| aim[2] > 0.99).collect();
            assert_eq!((toward_it.len(), game.casts.len()), (looks, 2), "{what}: {:?}", game.scans);
            assert_eq!(game.calls["directional_scan"], game.scans.len(), "{what}: ordered while another scan ran");
            if let Some((since_s, _)) = toward_it.last() {
                let set_out_s = game.set_out_s - since_s;
                assert!(set_out_s < SCAN_S, "{what}: set out {set_out_s:.1} s after the scan began");
            }
            assert!(!game.signals.needs_answers(), "{what}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_wreck_that_only_a_scan_shows_is_looted_while_it_does() {
        let garden = [128.0e9, 0.0, 0.0];
        // Two scans at the lookout, one before the ship sets out for it, and one beside it when it is out of view again.
        for (what, beside_m, room_m3, scans, loots, cans) in [
            ("beside one that is always in view", 120.0, None, 3, 2, 0),
            ("beside one whose loot has filled the hold", 120.0, Some(40.0), 4, 3, 1),
            ("far from any other", -150_000.0, None, 4, 3, 0),
        ] {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], garden, 72.0);
            let wreck = |id, m: f64| (id, "Spawn Container", add(garden, [m, 0.0, 200_000.0]));
            game.wrecks = vec![wreck("listed", 0.0), wreck("veiled", beside_m)];
            // The goods are aboard with the answer, so that the hold is full when the next loot is due.
            (game.veiled, game.room_m3, game.emptied_s) = (vec!["veiled"], room_m3, 0.0);
            // An order to a printer could hold the loot back until the wreck is out of view again.
            let signals = Arc::clone(&game.signals);
            game.on_loot = Some(Box::new(move || assert!(signals.needs_answers())));
            let options = RunOptions { signals: Some(Arc::clone(&game.signals)), ..RunOptions::default() };
            let out = round_with(&mut game, &[garden], garden, options).await;
            assert_eq!((&game.looted[..], &out["left_out"]), (&["listed", "veiled"][..], &json!([])), "{what}: {out}");
            assert_eq!((game.scans.len(), game.calls["loot"], game.cans.len()), (scans, loots, cans), "{what}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_round_sets_out_for_no_wreck_that_has_been_exchanged() {
        let garden = [128.0e9, 0.0, 0.0];
        let wreck = |id, km: f64| (id, "Spawn Container", add(garden, [0.0, 0.0, 1_000.0 * km]));
        for (what, was_in_view, exchanged_s, visited) in [
            ("on the way to the first", false, 60.0, &["first"][..]),
            ("on the way to the first, while the second was in view", true, 60.0, &["first"]),
            ("on the way to the second", false, 135.0, &["first", "second"]),
        ] {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], garden, 72.0);
            game.wrecks = vec![wreck("first", 100.0), wreck("second", 250.0)];
            game.exchanges = vec![(exchanged_s, vec![wreck("first", 100.0)])];
            game.hidden = vec!["second"];
            game.fleeting = if was_in_view { vec![] } else { vec!["second"] };
            let out = round(&mut game, &[garden], garden).await;
            assert_eq!((&game.looted[..], &out["visited"]), (&["first"][..], &json!(visited)), "{what}: {out}");
            assert_eq!(out["left_out"], json!(["a scan no longer shows the Miner Wreck"]), "{what}");
            // Two scans at the lookout, one before the ship sets out for the second, and one where that has been.
            assert_eq!((game.scans.len(), game.calls["loot"]), (2 + visited.len(), visited.len()), "{what}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_round_also_loots_what_comes_into_view_only_beside_another_wreck() {
        let garden = [128.0e9, 0.0, 0.0];
        let wreck = |id, km: f64| (id, "Spawn Container", add(garden, [0.0, 0.0, 1_000.0 * km]));
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], garden, 72.0);
        game.wrecks = vec![wreck("first", 200.0), wreck("too far for a scan", 250.0)];
        (game.hidden, game.scan_reach_m) = (vec!["too far for a scan"], 220_000.0);
        let out = round(&mut game, &[garden], garden).await;
        assert_eq!(game.looted, ["first", "too far for a scan"], "{out}");
    }

    #[tokio::test(start_paused = true)]
    async fn wreck_round_visits_each_wreck_once_and_none_of_the_cans_it_threw_out() {
        let here = [500_000.0, 0.0, 0.0];
        let beside = |km: f64| add(here, [0.0, 1_000.0 * km, 0.0]);
        // Each one looted takes up 24 m3. The hold has room for one of them, for two, or for three, but is full of junk.
        for (room_m3, junk, cans) in [(40.0, 0, 3), (66.0, 0, 1), (82.0, 3, 2)] {
            let mut game = LeapGame::new(here, [0.0; 3], 0.0);
            game.wrecks = vec![
                ("first", "Spawn Container", beside(0.3)),
                ("sealed", "Spawn Container", beside(0.6)),
                ("someone's can", "Cargo Container", beside(0.9)),
                ("third", "Spawn Container", beside(12.0)),
                ("fourth", "Spawn Container", beside(24.0)),
            ];
            game.sealed = vec!["sealed"];
            (game.room_m3, game.junk) = (Some(room_m3), (1_000..1_000 + junk).collect());
            let out = round(&mut game, &[], here).await;
            assert_eq!(game.looted, ["first", "someone's can", "third", "fourth"], "{out}");
            assert_eq!((&out["total_looted"], game.cans.len()), (&json!(4), cans), "{:?}", game.cans);
            // Shade on the way is no reason to end the way home.
            let left_m = norm(sub(here, game.position));
            assert!(left_m < 600.0, "ended {left_m:.0} m from home");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_round_waits_to_throw_something_out_until_the_game_takes_it() {
        let here = [500_000.0, 0.0, 0.0];
        let ids = ["1", "2", "3", "4", "5", "6", "7", "8"];
        let beside = |(n, id): (u8, &'static str)| (id, "Spawn Container", add(here, [0.0, 300.0 * f64::from(n), 0.0]));
        let mut game = LeapGame::new(here, [0.0; 3], 0.0);
        game.wrecks = (1..).zip(ids).map(beside).collect();
        // There is room for the junk of one, so the ship has to throw it out again and again.
        game.room_m3 = Some(40.0);
        let out = round(&mut game, &[], here).await;
        assert_eq!((&game.looted[..], game.cans.len()), (&ids[..], 6), "{out}");
        assert_eq!(game.calls["jettison"], 6, "the game refused some");
        assert!((300.0..350.0).contains(&game.time_s), "it takes five in 5 minutes: {:.0} s", game.time_s);
    }

    #[tokio::test(start_paused = true)]
    async fn a_round_that_brings_loot_ends_when_the_stacks_in_the_hold_have_merged() {
        let (home, field) = ([500_000.0, 0.0, 0.0], [500_000.0, 0.0, 30_000.0]);
        for (looted, aboard) in [(0, 300), (1, 0), (1, 300), (2, 300)] {
            let mut game = LeapGame::new(home, [0.0; 3], 0.0);
            let beside = |id, m: f64| (id, "Spawn Container", add(field, [0.0, m, 0.0]));
            game.wrecks = [beside("first", 300.0), beside("second", 600.0)][..looted].to_vec();
            (game.room_m3, game.junk) = (Some(1.0e6), (1_000..1_000 + aboard).collect());
            let out = round(&mut game, &[], home).await;
            assert_eq!(game.looted.len(), looted);
            let stacks = (looted > 0).then_some(1);
            assert_eq!((&out["stacks"], game.merges.len()), (&json!(stacks), stacks.unwrap_or(0)), "{out}");
            if let Some((since_s, at, before)) = game.merges.pop() {
                assert_eq!(before, aboard as usize + looted);
                assert!(norm(sub(home, at)) < 600.0, "merged on the way, at {at:?}");
                let late_s = game.time_s - since_s - before as f64 / MERGES_PER_S;
                assert!((0.0..4.5).contains(&late_s), "ended {late_s:.1} s after the last merge");
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn wreck_round_leaves_out_what_a_round_before_it_has_been_to() {
        let here = [500_000.0, 0.0, 0.0];
        let mut game = LeapGame::new(here, [0.0; 3], 0.0);
        let beside = |id, m: f64| (id, "Spawn Container", add(here, [0.0, m, 0.0]));
        game.wrecks = vec![beside("known", 300.0), beside("new", 600.0)];
        let options = RunOptions { known_wrecks: vec!["known".into()], ..RunOptions::default() };
        let out = round_with(&mut game, &[], here, options).await;
        assert_eq!((&game.looted[..], &out["visited"]), (&["new"][..], &json!(["new"])));
    }

    #[test]
    fn the_next_round_comes_when_the_system_should_have_new_wrecks() {
        const MIN: u64 = 60_000;
        for (what, last_due, started, new_wrecks, due, known) in [
            ("the first one", None, 10, 2, 73, vec!["a"]),
            ("on time", Some(73), 73, 2, 136, vec!["a"]),
            ("held up by another mission", Some(73), 95, 2, 136, vec!["a"]),
            ("held up for so long that the next would come too soon", Some(73), 97, 2, 199, vec!["a"]),
            ("held up for hours", Some(73), 300, 2, 388, vec!["a"]),
            ("too early", Some(73), 75, 0, 115, vec!["a", "old"]),
            ("too early, the first one", None, 10, 0, 50, vec!["a"]),
        ] {
            let last = last_due.map(|due| NextRound {
                due_ms: due * MIN,
                solar_system_id: 7,
                known: vec!["old".into()],
                ..NextRound::default()
            });
            let found = json!({"new_wrecks": new_wrecks, "visited": ["a"]});
            let next = NextRound::after(&found, started * MIN, 7, last.clone(), None);
            assert_eq!((next.due_ms / MIN, next.known.iter().map(String::as_str).collect()), (due, known), "{what}");
            assert!(next.is_due(due * MIN, 7) && !next.is_due(due * MIN - 1, 7) && !next.is_due(due * MIN, 8));
            let by_clock = NextRound::after(&found, started * MIN, 7, last, Some(9));
            assert_eq!(by_clock, NextRound { due_ms: 9, ..next }, "{what}");
        }
    }

    #[test]
    fn rounds_that_repeat_miss_few_of_the_new_wrecks() {
        // The times between two exchanges on four days. Each brings 8 wrecks, and a round visits one a minute.
        for (apart_s, late_s, by_clock, percent) in [3_789, 3_831, 3_972, 4_242].into_iter().flat_map(|apart_s| {
            [(apart_s, 0, false, 100), (apart_s, 1_200, false, 93), (apart_s, 1_200, true, 100)]
        }) {
            let clock = WreckClock { solar_system_id: 7, server_run: 5, last_ms: 0, every_ms: Some(apart_s * 1_000) };
            let (mut next_s, mut out, mut left, mut looted, mut last) = (0, 0, 0, 0, None);
            for round in 0..1_000 {
                let due_s = last.as_ref().map_or(0, |next: &NextRound| next.due_ms / 1_000);
                // Every fifth round has to wait for the ship.
                let started_s = due_s + round % 5 / 4 * late_s;
                let mut new_wrecks = 0;
                for minute in 0..8 {
                    while next_s <= started_s + 60 * minute {
                        (next_s, out, left) = (next_s + apart_s, out + 8, 8);
                    }
                    let found = 1.min(left);
                    (left, new_wrecks) = (left - found, new_wrecks + found);
                }
                looted += new_wrecks;
                let found = json!({"new_wrecks": new_wrecks, "visited": []});
                let due_ms = clock.next_for(started_s * 1_000, (started_s + 480) * 1_000).filter(|_| by_clock);
                last = Some(NextRound::after(&found, started_s * 1_000, 7, last, due_ms));
            }
            assert!(
                looted * 100 >= out * percent,
                "{looted} of {out} when {apart_s} s apart and {late_s} s late, by the clock: {by_clock}"
            );
        }
    }

    #[tokio::test(start_paused = true)]
    async fn wreck_round_goes_on_after_a_wreck_it_does_not_get_to() {
        let here = [500_000.0, 0.0, 0.0];
        let beside = |km: f64| add(here, [0.0, 1_000.0 * km, 0.0]);
        // (they move, as somebody who is seen to stay in place hardly counts)
        let players = vec![("First", beside(31.0), [10.0, 0.0, 0.0]), ("Second", beside(32.0), [10.0, 0.0, 0.0])];
        // It goes back to the first once it sees the way there free. How many of its first flights end where they began.
        for (km, players, blocked, looted, why) in [
            (30.0, players, 0, &["free"][..], Some("Miner Wreck: other players are too close to it")),
            (5.0, vec![], 1, &["free", "first"], None),
        ] {
            let mut game = LeapGame::new(here, [0.0; 3], 0.0);
            game.wrecks = vec![("first", "Spawn Container", beside(km)), ("free", "Spawn Container", beside(-35.0))];
            (game.players, game.blocked) = (players, blocked);
            let out = round(&mut game, &[], here).await;
            assert_eq!((&game.looted[..], &out["visited"], &out["returned"]), (looted, &json!(looted), &json!(true)));
            let left_out: Vec<&str> = out["left_out"].as_array().unwrap().iter().filter_map(Value::as_str).collect();
            assert_eq!(left_out.len(), usize::from(why.is_some()), "{out}");
            assert!(left_out.iter().all(|told| told.starts_with(why.unwrap())), "{out}");
        }
    }

    /// Rocks all round this place, so that nothing gets nearer to it than 16.5 km.
    fn rocks_round(place: Vec3) -> Vec<(Vec3, f64)> {
        let golden = (1.0 + 5_f64.sqrt()) / 2.0;
        let sides = [-1.0, 1.0].into_iter().flat_map(|a| [-golden, golden].map(|b| (a, b)));
        let ways = sides.flat_map(|(a, b)| [[0.0, a, b], [a, b, 0.0], [b, 0.0, a]]);
        ways.map(|way| (add(place, scale(normalize(way).unwrap(), 10_000.0)), 6_500.0)).collect()
    }

    /// Two places of a live round, where rocks lay all round a wreck. It flew aside of them for 3 and 7 minutes before
    /// it went on to the next one.
    #[tokio::test(start_paused = true)]
    async fn a_round_turns_to_another_wreck_when_the_way_to_this_one_stays_shut() {
        // How far away the wreck among the rocks is, and how far from it the other one.
        for (far_km, other_km) in [(76.7, 21.6), (112.0, 21.1)] {
            let shut_in = add(HERE, [0.0, 1_000.0 * far_km, 0.0]);
            let other = ("other", "Spawn Container", add(shut_in, [1_000.0 * other_km, 0.0, 0.0]));
            let fly = async |wrecks, clears_s: Option<f64>| {
                let mut game = LeapGame::new(HERE, shut_in, 40.0);
                (game.sunny_k, game.rubble, game.wrecks) = (200.0, rocks_round(shut_in), wrecks);
                game.later = clears_s.map(|at_s| (at_s, (|game| game.rubble.clear()) as Change)).into_iter().collect();
                let out = round(&mut game, &[], HERE).await;
                (game, out)
            };
            let both = vec![("shut in", "Spawn Container", shut_in), other];
            let (free, _) = fly(vec![other], None).await;
            let (game, out) = fly(both.clone(), None).await;
            assert_eq!((&game.looted[..], &out["new_wrecks"]), (&["other"][..], &json!(1)), "{out}");
            let lost_s = game.time_s - free.time_s;
            assert!(lost_s < 90.0, "{far_km} km: {lost_s:.0} s for a wreck that it does not get to");
            let left_out = out["left_out"].as_array().unwrap();
            let why = left_out[0].as_str().unwrap();
            assert!(why.starts_with("Miner Wreck: travel ended ") && why.ends_with(": Rock is in the way"), "{out}");
            assert_eq!(left_out.len(), 1, "{out}");

            // It goes back there when the way is free by then.
            let (game, out) = fly(both, Some(game.time_s / 2.0)).await;
            assert_eq!((&game.looted[..], &out["new_wrecks"]), (&["other", "shut in"][..], &json!(2)), "{out}");
            assert_eq!(out["left_out"], json!([]));
        }
    }

    #[test]
    fn what_a_round_of_an_older_version_has_found_still_counts() {
        let finds = json!({"visited": ["a"], "new_wrecks": 1, "total_looted": 1, "raider_skipped": 0, "left_out": []});
        assert_eq!(found_by_then(json!({"finds": finds}))["total_looted"], 1);
    }

    #[tokio::test(start_paused = true)]
    async fn a_round_does_not_turn_away_from_a_wreck_while_there_is_nothing_else() {
        let shut_in = add(HERE, [0.0, 60_000.0, 0.0]);
        let mut game = LeapGame::new(HERE, shut_in, 40.0);
        (game.sunny_k, game.rubble) = (200.0, rocks_round(shut_in));
        game.wrecks = vec![("shut in", "Spawn Container", shut_in)];
        let out = round(&mut game, &[], HERE).await;
        assert!(game.flown_from.len() > 8 && game.looted.is_empty(), "{:?}", game.flown_from);
        let why = out["left_out"][0].as_str().unwrap();
        assert!(why.contains(" km short after 8 legs: Rock is in the way"), "{out}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_wreck_with_something_in_the_way_waits_for_free_ones_up_to_235_km_farther_off() {
        let beside = |km: f64| add(HERE, [0.0, 1_000.0 * km, 0.0]);
        for (free_km, order) in [(-40.0, ["free", "behind it"]), (-265.0, ["behind it", "free"])] {
            let mut game = LeapGame::new(HERE, [0.0; 3], 0.0);
            game.wrecks =
                vec![("behind it", "Spawn Container", beside(20.0)), ("free", "Spawn Container", beside(free_km))];
            (game.sunny_k, game.rubble) = (200.0, vec![(beside(10.0), 500.0)]);
            let opts = RunOptions::default();
            let mut ctx = ExecContext::new(0.0, &opts);
            let params = WreckRoundParams {
                lookouts: Some(&[]),
                return_to: Some(HERE),
                room: None,
                standoff_m: None,
                refuel: Some(false),
                fuel_floor_kg: None,
                min_fd_per_min: None,
                cast_over_m: None,
                nearby_m: Some(300_000.0),
                scanner_id: None,
                clear: None,
            };
            let out = execute_wreck_round(&mut game, &params, &mut ctx).await.unwrap();
            assert_eq!((&game.looted[..], &out["left_out"]), (&order[..], &json!([])), "{free_km} km: {out}");
        }
    }

    #[test]
    fn another_wreck_costs_what_the_leg_there_takes_or_the_next_in_a_field_without_time_for_all() {
        let place = |km: f64| add(HERE, [0.0, 1_000.0 * km, 0.0]);
        let wrecks = [("this", 0.0), ("near", 30.0), ("far", 100.0), ("off", 900.0)];
        let field = |wrecks: f64, per_min: f64| {
            let lookout = WreckLookout { name: None, point: place(9e6), beacons: Vec::new() };
            Ahead { lookout, wrecks, per_min }
        };
        let options = RunOptions::default();
        let other_s = |shut: &[&str], without: &[&str], ahead: &[Ahead]| {
            let left = wrecks.iter().filter(|(id, _)| !without.contains(id));
            let to_visit = left.map(|(id, km)| (id.to_string(), new_wreck("Miner Wreck", place(*km)))).collect();
            // Half an hour is left.
            let began_ms = now_ms() - EXCHANGE_MS + 30 * 60_000;
            let round = begun(SoFar { to_visit, began_ms, ..SoFar::default() });
            let shut: HashSet<String> = shut.iter().map(|id| id.to_string()).collect();
            round.other_s("this", place(0.0), ahead, &shut, &ExecContext::new(0.0, &options)).round()
        };
        assert_eq!(other_s(&[], &[], &[]), 29.0, "30 km");
        assert_eq!(other_s(&["near"], &[], &[]), 41.0, "100 km, or 30 km past something");
        assert_eq!(other_s(&["near", "far"], &[], &[]), 69.0);
        assert_eq!(other_s(&[], &["near", "far"], &[]), f64::INFINITY, "a cast away");
        // 20 minutes for the first field, and 40 for both.
        let ahead = [field(20.0, 1.0), field(16.0, 0.8)];
        assert_eq!(other_s(&[], &["near", "far"], &ahead[..1]), f64::INFINITY, "there is time for all");
        assert_eq!(other_s(&[], &["near", "far"], &ahead), 69.0, "75 s a wreck, of which its loot takes 6");
        assert_eq!(other_s(&[], &[], &ahead), 29.0);
        // Named lookouts (wrecks = 0, per_min = 0) never produce NaN or division by zero.
        let named = [field(0.0, 0.0)];
        assert_eq!(other_s(&[], &["near", "far"], &named), f64::INFINITY);

        // A shut wreck is retried only when look_around actually checked it and saw the way free.
        let mut shut_wreck = new_wreck("Miner Wreck", place(30.0));
        shut_wreck.shut = Some("Rock is in the way".to_owned());
        let round = begun(SoFar {
            to_visit: BTreeMap::from([("shut".to_owned(), shut_wreck)]),
            ..SoFar::default()
        });
        let ctx = ExecContext::new(0.0, &options);
        let empty = HashSet::new();
        let checked = HashSet::from(["shut".to_owned()]);
        assert_eq!(round.next(place(0.0), &[], &empty, &empty, &ctx), None, "unchecked shut wreck stays skipped");
        assert_eq!(round.next(place(0.0), &[], &checked, &checked, &ctx), None, "still shut wreck stays skipped");
        assert!(round.next(place(0.0), &[], &checked, &empty, &ctx).is_some(), "checked-clear shut wreck retries");
    }

    #[tokio::test(start_paused = true)]
    async fn a_round_tried_again_goes_on_with_what_the_first_try_has_found() {
        let here = [500_000.0, 0.0, 0.0];
        let mut game = LeapGame::new(here, [0.0; 3], 0.0);
        let beside = |km: f64| add(here, [0.0, 1_000.0 * km, 0.0]);
        game.wrecks = vec![("first", "Spawn Container", here), ("second", "Spawn Container", beside(30.0))];
        // It cannot be looted, so it stays in view.
        game.sealed = vec!["first"];
        game.hits = vec![(8.0, 300.0)];
        let options = RunOptions::default();
        try_round(&mut game, &[], here, &options).await.unwrap_err();
        assert_eq!(found_by_then(options.progress.value())["visited"], json!(["first", "second"]));
        game.pass(60.0).await;
        let out = try_round(&mut game, &[], here, &options).await.unwrap();
        assert_eq!((&out["visited"], &out["new_wrecks"]), (&json!(["first", "second"]), &json!(2)), "{out}");
        assert_eq!(found_by_then(Value::Null)["new_wrecks"], 0, "one that found nothing yet");
    }

    #[tokio::test(start_paused = true)]
    async fn a_round_that_has_left_a_lookout_loots_nothing_more_around_it() {
        let field = [128.0e9, 0.0, 0.0];
        // The ship got away from the first lookout, and the second is still in sight of it.
        let (here, second) = (add(field, [0.0, 60_000.0, 0.0]), add(field, [0.0, 400_000.0, 0.0]));
        let mut game = LeapGame::new(here, [0.0; 3], 0.0);
        game.fuel_kg = 5_000.0;
        let wreck = |id, km: f64| (id, "Spawn Container", add(field, [0.0, 1_000.0 * km, 0.0]));
        game.wrecks = vec![wreck("given up", 200.0), wreck("where it was", 20.0), wreck("new", 420.0)];
        let options = RunOptions::default();
        let given_up = vec!["given up".to_owned()];
        let lookout = |point| WreckLookout { name: None, point, beacons: vec![add(field, [0.0, 800_000.0, 0.0])] };
        let set_out_for = [field, second].map(lookout).to_vec();
        options.progress.set(&SoFar { set_out_for, stage: Stage::SetOut, given_up, ..SoFar::default() });
        let out = try_round(&mut game, &[field, second], second, &options).await.unwrap();
        assert_eq!(game.looted, ["new"], "{out}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_round_in_danger_from_the_start_comes_no_farther() {
        let here = [500_000.0, 0.0, 0.0];
        let mut game = LeapGame::new(here, [0.0; 3], 90.0);
        game.wrecks = vec![("near", "Spawn Container", add(here, [0.0, 0.0, 20_000.0]))];
        // The pilot is hurt, and wants no flight above 30 injuries.
        game.danger = Some((0, false));
        let careful = LocalOverlay { max_shell_injuries: Some(30.0), ..LocalOverlay::default() };
        let options = RunOptions { auto_escape: false, ..RunOptions::by(careful) };
        for _ in 0..2 {
            try_round(&mut game, &[], here, &options).await.unwrap_err();
            assert_eq!(options.progress.value(), Value::Null);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn wreck_round_leaves_out_the_places_that_no_cast_reaches() {
        let home = [500_000.0, 0.0, 0.0];
        let garden = [128.0e9, 0.0, 0.0];
        let shut = add(garden, [0.0, 0.0, 900_000.0]);
        let mut game = LeapGame::new(home, garden, 72.0);
        (game.fuel_kg, game.cover) = (5_000.0, Some((shut, 100_000.0)));
        game.wrecks = vec![
            ("shut in", "Spawn Container", add(shut, [0.0, 10_000.0, 0.0])),
            ("far", "Spawn Container", add(garden, [0.0, -500_000.0, 0.0])),
            ("near", "Spawn Container", add(garden, [0.0, 0.0, -100_000.0])),
        ];
        game.hidden = vec!["shut in", "far"];
        let out = round(&mut game, &[garden, shut], home).await;
        assert_eq!((&game.looted[..], &out["returned"]), (&["near", "far"][..], &json!(true)), "{out}");
        let left_out: Vec<_> = out["left_out"].as_array().unwrap().iter().map(|why| why.as_str().unwrap()).collect();
        assert!(left_out.iter().all(|why| why.contains("unreachable")), "{out}");
        let left_out: Vec<_> = left_out.iter().map(|why| why.split(':').next().unwrap()).collect();
        assert_eq!(left_out, ["lookout 2", "Miner Wreck"], "{out}");
        assert_eq!((game.casts.len(), game.casts[0], game.casts[2]), (3, garden, home), "{:?}", game.casts);
    }

    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn a_round_scans_from_where_a_blocked_cast_lands_and_leaps_from_there_to_a_wreck() {
        let (home, garden) = ([500_000.0, 0.0, 0.0], [128.0e9, 0.0, 0.0]);
        let far = add(garden, [0.0, 0.0, 900_000.0]);
        let mut took_s = Vec::new();
        // Something stands 10 km before the lookout or the wreck, and the ship lands 20 km beside it.
        for (place, landed_m) in [
            (None, [0.0, 1_680.0]),
            (Some(add(garden, [-10_000.0, 0.0, 0.0])), [20_000.0, 1_680.0]),
            (Some(add(far, [0.0, 0.0, -10_000.0])), [0.0, 20_070.0]),
        ] {
            let clear = r#"echo {"kind":"clear"}"#;
            let detour_hook = Some(gmind_mission::exec::nav::WaypointDetourHook::parse_spec(clear).unwrap());
            let options = RunOptions { detour_hook, ..RunOptions::default() };
            let mut game = LeapGame::new(home, garden, 72.0);
            (game.fuel_kg, game.cover) = (5_000.0, place.map(|place| (place, 5_000.0)));
            (game.wrecks, game.hidden) = (vec![("far", "Spawn Container", far)], vec!["far"]);
            game.scan_reach_m = 950_000.0;
            let out = round_with(&mut game, &[garden], home, options).await;
            let done = (&game.looted[..], game.casts.len(), game.calls["loot"]);
            assert_eq!(done, (&["far"][..], 3, 1), "{place:?}: {out}");
            for ((cast, goal), beside_m) in game.casts.iter().zip([garden, far]).zip(landed_m) {
                assert!((norm(sub(*cast, goal)) - beside_m).abs() < 5.0, "{place:?}: cast to {:?}", game.casts);
            }
            took_s.push(game.time_s);
        }
        let longer_s: Vec<f64> = took_s.iter().map(|s| s - took_s[0]).collect();
        assert!(longer_s[1] < 2.0 && longer_s[2] < 29.0, "{longer_s:?} s longer");

        // Before the first scan it looks who is where it has landed.
        let mut game = LeapGame::new(home, garden, 72.0);
        game.fuel_kg = 5_000.0;
        game.players = (0..4).map(|_| ("Stranger", add(garden, [0.0, 2_000.0, 0.0]), [0.0; 3])).collect();
        try_round(&mut game, &[garden], home, &RunOptions::default()).await.unwrap_err();
        assert_eq!((game.casts.len(), game.scans.len()), (1, 0));
    }

    #[tokio::test(start_paused = true)]
    async fn wreck_round_leaves_out_the_wrecks_in_an_avoid_zone_but_goes_home_into_one() {
        let here = [500_000.0, 0.0, 0.0];
        let den = add(here, [0.0, 90_000.0, 0.0]);
        let mut game = LeapGame::new(here, [0.0; 3], 0.0);
        game.wrecks = vec![
            ("in the den", "Spawn Container", add(den, [0.0, 0.0, 9_000.0])),
            ("beside it", "Spawn Container", add(den, [0.0, 0.0, 11_000.0])),
        ];
        let zone = gmind_mission::overlay::AvoidZone {
            name: "Den".into(),
            solar_system_id: Some(30_000_001),
            position: den,
            radius_m: 10_000.0,
        };
        let out = round_with(&mut game, &[], den, RunOptions::out_of(vec![zone])).await;
        assert_eq!((&game.looted[..], &out["returned"]), (&["beside it"][..], &json!(true)));
        let left_m = norm(sub(den, game.position));
        assert!(left_m < 600.0, "{left_m:.0} m from home");
    }

    fn begun(so_far: SoFar) -> Round {
        Round {
            room_m3: 60.0,
            standoff_m: DEFAULT_LOOT_STANDOFF_M,
            refuel: true,
            fuel_floor_kg: DEFAULT_FUEL_FLOOR_KG,
            min_fd_per_min: 0.0,
            cast_over_m: DEFAULT_CAST_OVER_M,
            nearby_m: DEFAULT_NEARBY_WRECK_SWEEP_M,
            clear: None,
            scanner: None,
            in_view: HashSet::new(),
            so_far,
            low_fuel: None,
        }
    }

    #[test]
    fn each_wreck_counts_once_and_in_its_own_field() {
        let lookouts = [HERE, [9e9, 0.0, 0.0]];
        let beside = |n: usize, km: f64| add(lookouts[n], [0.0, 1_000.0 * km, 0.0]);
        let mut so_far = SoFar { seen: vec![beside(0, 5.0), beside(1, 900.0), beside(1, 7.0)], ..SoFar::default() };
        for (field, at_ms) in [(1, 10), (0, 20), (1, 30)] {
            so_far.set_out_for.push(WreckLookout { name: None, point: lookouts[field], beacons: Vec::new() });
            so_far.stage = Stage::Scanned(at_ms);
            so_far.leave();
        }
        let told = |visit: WreckVisit| (visit.at, visit.at_ms, visit.wrecks.unwrap());
        assert_eq!(so_far.visits.into_iter().map(told).collect::<Vec<_>>(), [
            (lookouts[1], 10, vec![beside(1, 900.0), beside(1, 7.0)]),
            (lookouts[0], 20, vec![beside(0, 5.0)]),
            (lookouts[1], 30, vec![]),
        ]);
    }

    #[test]
    fn a_wreck_that_takes_a_cast_waits_for_the_lookouts_nearer_to_it_and_for_a_better_field() {
        let wreck = |km: f64| new_wreck("Miner Wreck", [km * 1_000.0, 0.0, 0.0]);
        let options = RunOptions::default();
        let ctx = ExecContext::new(0.0, &options);
        let to_visit = BTreeMap::from([
            ("alone".into(), wreck(400.0)),
            ("one of two".into(), wreck(1_100.0)),
            ("the other".into(), wreck(1_200.0)),
            ("within reach".into(), wreck(339.0)),
            ("put off".into(), Wreck { put_off: true, ..wreck(100.0) }),
        ]);
        let mut round = begun(SoFar { to_visit, ..SoFar::default() });
        let lookout = |km: f64, per_min: f64| {
            let lookout = WreckLookout { name: None, point: [km * 1_000.0, 0.0, 0.0], beacons: Vec::new() };
            Ahead { lookout, wrecks: 0.0, per_min }
        };
        let mut order = Vec::new();
        // The first of these lookouts is nearer to the two than the ship is, and the others are not. A cast to one wreck
        // brings 0.88 a minute, and one to two of them 1.04.
        let far = 9_000_000.0;
        for ahead in [&[lookout(1_500.0, 0.0), lookout(far, 0.0), lookout(far, 0.0)][..],
            &[lookout(far, 0.99), lookout(far, 0.0)], &[lookout(far, 0.9)], &[]] {
            while let Some((id, _)) = round.next([0.0; 3], ahead, &HashSet::new(), &HashSet::new(), &ctx) {
                round.so_far.to_visit.remove(&id);
                order.push((ahead.len(), id));
            }
        }
        let order: Vec<_> = order.iter().map(|(ahead, id)| (*ahead, id.as_str())).collect();
        assert_eq!(order, [(3, "within reach"), (3, "put off"), (3, "alone"), (2, "one of two"), (0, "the other")]);
    }
}

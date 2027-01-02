use super::*;

// ---- gmind run ----

/// Flies `mission` as `gmind run` does.
pub(super) async fn run(game: &mut LeapGame, mission: &Value, options: RunOptions) -> Result<RunReport> {
    let options = RunOptions { signals: Some(Arc::clone(&game.signals)), ..options };
    let steps = parse_mission_str(&mission.to_string()).unwrap();
    game.share(async |mut link| Box::pin(run_mission(&mut link, &steps, &options)).await).await
}

/// Why it ends early.
async fn run_fails(game: &mut LeapGame, mission: &Value, options: RunOptions) -> String {
    format!("{:#}", run(game, mission, options).await.unwrap_err())
}

#[tokio::test(start_paused = true)]
async fn a_run_tells_what_each_of_its_steps_has_found() {
    let (mut game, shade) = game_at_rest();
    game.printer.borrow_mut().job_s = Some(20.0);
    let mission = json!([
        {"do": "flight", "to": "point", "point": shade},
        {"do": "wait", "seconds": 7.5, "reason": "hold_in_shade", "until": "timer_elapsed"},
        {"do": "craft", "module_id": PRINTER_ID, "recipe_id": 300, "runs": 5},
        {"do": "wait", "seconds": 2.5, "reason": "hold_in_shade", "until": "timer_elapsed"},
    ]);
    let report = run(&mut game, &mission, RunOptions::default()).await.unwrap();
    let told: Vec<_> = report.steps.iter().map(|step| (step.index, &step.step[..], &step.status[..])).collect();
    assert_eq!(told, [(0, "flight", "ok"), (1, "wait", "ok"), (2, "craft", "ok"), (3, "wait", "ok")]);
    let found: Vec<_> = report.steps.iter().map(|step| &step.detail).collect();
    assert!(found[0]["external_k"].is_number() && found[2]["items"][0]["type_name"] == "Railgun", "{found:?}");
    assert_eq!((found[1], found[3], report.escapes), (&Value::Null, &Value::Null, 0));
    // The waits end when their time is over, and each step begins as soon as the one before it is done, which is 2.5 s
    // after the order to collect.
    let printer = game.printer.borrow();
    let (started_s, collected_s) = (printer.started[0], printer.collected[0]);
    assert!((20.0..22.0).contains(&(collected_s - started_s)), "{printer:?}");
    assert!((5.0..5.5).contains(&(game.time_s - collected_s)), "{collected_s} of {} s", game.time_s);
}

#[tokio::test(start_paused = true)]
async fn many_short_steps_ask_no_more_than_the_game_answers() {
    let (mut game, _) = game_at_rest();
    let call = json!({"do": "call", "command": "get_vitals"});
    let options = RunOptions { allow_raw_call: true, ..RunOptions::default() };
    let report = run(&mut game, &json!(vec![call; 30]), options).await.unwrap();
    assert_eq!(report.steps.len(), 30);
}

#[tokio::test(start_paused = true)]
async fn a_run_gets_the_ship_out_of_danger_and_goes_on_unless_someone_attacked_it() {
    const HOT: (f64, Change) = (20.0, |game| {
        game.sunny_k = 505.0;
        game.mock.set_default(
            "get_shell_status",
            json!({"shell_points": 2.0, "shell_points_cap": 100.0, "heat": {"grace": 0.85, "triggered": false}}),
        );
    });
    const HIT: (f64, f64) = (20.0, 26.0);
    type By = fn(&mut RunOptions);
    let (goes_on, ends, stops): (By, By, By) =
        (|_| {}, |options| options.auto_resume = false, |options| options.auto_escape = false);
    let there = [501_505.0, 0.0, -60_000.0];
    let neighbour = ("Neighbour", [501_505.0, 22_900.0, 0.0], [0.0; 3]);
    let mission = json!([{"do": "wait", "seconds": 5, "reason": "hold_in_shade", "until": "timer_elapsed"}, {"do": "flight", "to": "point", "point": there}]);
    for (tag, by, later, hits, why, in_shade) in [
        ("heat", goes_on, vec![HOT], vec![], None, false),
        ("heat, beside a neighbour", goes_on, vec![HOT], vec![], None, false),
        ("heat, no resume", ends, vec![HOT], vec![], Some("displaced by escape Heat"), true),
        ("heat, stop only", stops, vec![HOT], vec![], Some("stopped in danger: "), false),
        ("hit", goes_on, vec![], vec![HIT], Some("displaced by escape Hit"), true),
        ("hit, stop only", stops, vec![], vec![HIT], Some("stopped in danger: "), false),
    ] {
        let mut game = game_in_sunlight(777.0);
        (game.later, game.hits) = (later, hits);
        if tag.ends_with("neighbour") {
            game.players = vec![neighbour];
        }
        // It gets cooler again once the ship has got away.
        game.later.push((35.0, |game| {
            game.sunny_k = 300.0;
            game.mock.set_default(
                "get_shell_status",
                json!({"shell_points": 2.0, "shell_points_cap": 100.0, "heat": {"grace": 0.0, "triggered": false}}),
            );
        }));
        let mut options = RunOptions::default();
        by(&mut options);
        let ended = run(&mut game, &mission, options).await;
        assert_eq!(game.shaded(), in_shade, "{tag}: {:?} {ended:?}", game.flown_from);
        match (ended, why) {
            (Ok(report), None) => {
                assert_eq!((report.escapes, report.steps.len()), (1, 2), "{tag}");
                assert!(norm(sub(game.position, there)) < 100.0, "{tag}: {:?}", game.position);
            }
            (Err(error), Some(why)) => {
                let error = format!("{error:#}");
                assert!(error.starts_with(&format!("step 2 of 2 (flight): {why}")), "{tag}: {error}");
                // Under 5 m/s at the last look, but it may just have set out for the middle of the shade.
                assert!(!in_shade || norm(game.velocity) < 20.0, "{tag}: still at {:?} m/s", game.velocity);
            }
            (ended, _) => panic!("{tag}: {ended:?}"),
        }
    }
}

#[tokio::test(start_paused = true)]
async fn a_run_says_what_happens_as_it_happens() {
    heard();
    let options = || RunOptions { tell: Some(listen), ..RunOptions::default() };
    let mut game = game_in_sunlight(777.0);
    game.later = vec![
        (20.0, |game| {
            game.sunny_k = 505.0;
            game.mock.set_default(
                "get_shell_status",
                json!({"shell_points": 2.0, "shell_points_cap": 100.0, "heat": {"grace": 0.85, "triggered": false}}),
            );
        }),
        (35.0, |game| {
            game.sunny_k = 300.0;
            game.mock.set_default(
                "get_shell_status",
                json!({"shell_points": 2.0, "shell_points_cap": 100.0, "heat": {"grace": 0.0, "triggered": false}}),
            );
        }),
    ];
    let mission = json!([
        {"do": "wait", "seconds": 5, "reason": "hold_in_shade", "until": "timer_elapsed"}, {"do": "flight", "to": "point", "point": [501_505.0, 0.0, -60_000.0]}
    ]);
    run(&mut game, &mission, options()).await.unwrap();
    let said = heard();
    assert_eq!(said.len(), 5, "{said:?}");
    assert_eq!(said[0], "run: wait is done.");
    assert!(
        said[1].starts_with("run: this did not work and is tried again: aborted during multi-hop travel: Shell heat grace"),
        "{said:?}"
    );
    assert!(
        said[2].starts_with("The ship is in danger, so getting away goes first:"),
        "{said:?}"
    );
    assert_eq!(said[3], "The ship is out of danger.");
    assert_eq!(said[4], "run: flight is done.");

    let mut game = game_in_sunlight(777.0);
    game.hits = vec![(20.0, 26.0)];
    run(&mut game, &mission, options()).await.unwrap_err();
    assert_eq!(
        heard()[2..],
        ["The ship is in danger, so getting away goes first: it has taken damage.", "The ship is out of danger."]
    );

    // Silphids that a laser could provoke, before it begins.
    let mut game = game_at_rest().0;
    game.raiders = vec![("Silphid", add(game.position, [0.0, 2_000.0, 0.0]), [0.0; 3])];
    run(&mut game, &json!([{"do": "wait", "seconds": 1, "reason": "hold_in_shade", "until": "timer_elapsed"}]), options()).await.unwrap();
    let heard = heard();
    assert!(heard[0].starts_with("Warning: \"Silphid\" 2.0 km leave a ship alone until a laser"), "{heard:?}");
    assert_eq!(heard[1..], ["run: wait is done."]);
}

#[tokio::test(start_paused = true)]
async fn a_run_gets_away_while_the_game_still_works_on_its_order() {
    let mut game = game_in_sunlight(777.0);
    (game.hold_slow_s, game.holds_back, game.hits) = (10.0, false, vec![(3.0, 26.0)]);
    game.printer.borrow_mut().job_s = Some(5.0);
    let craft = json!([{"do": "craft", "module_id": PRINTER_ID, "recipe_id": 300, "runs": 5}]);
    let report = run(&mut game, &craft, RunOptions::default()).await.unwrap();
    let flown_s = game.flown_from[0].0;
    assert!((3.0..4.2).contains(&flown_s), "hit at 3 s, away at {flown_s} s");
    assert_eq!((report.escapes, game.printer.borrow().collected.len()), (1, 1), "{:?}", game.printer.borrow());
}

#[tokio::test(start_paused = true)]
async fn a_run_leaves_the_raiders_behind_who_still_attack_when_it_is_over() {
    let drill = json!([{"do": "kite_drill", "max_shots": 1}]);
    for (tag, gone_s, escapes) in [("still_there", 60.0, 1), ("gone_before", 5.5, 0)] {
        let mut game = game_beside_a_raider();
        game.later = vec![(gone_s, |game| {
            game.npcs.iter_mut().for_each(|npc| npc.locks_s = f64::INFINITY);
            game.hits.clear();
        })];
        let report = run(&mut game, &drill, RunOptions::default()).await.unwrap();
        assert_eq!((report.steps.len(), report.escapes), (1, escapes), "{tag}");
        assert_eq!(game.engaged.len() + game.casts.len() > 0, escapes > 0, "{tag}: {:?}", game.engaged);
    }
}

#[tokio::test(start_paused = true)]
async fn each_step_of_a_run_starts_with_nothing_done() {
    let (mut game, _) = game_at_rest();
    let wait = json!({"do": "wait", "seconds": 5, "reason": "hold_in_shade", "until": "timer_elapsed"});
    run(&mut game, &json!([wait, wait]), RunOptions::default()).await.unwrap();
    assert!((10.0..12.0).contains(&game.time_s), "took {} s", game.time_s);
}

#[tokio::test(start_paused = true)]
async fn the_damage_of_a_ship_that_a_mission_boards_is_no_hit() {
    let by_call = json!({"do": "call", "command": "board_ship", "arguments": {"ball_id": 1}});
    for board in [json!({"do": "board_ship", "target": "1"}), by_call] {
        let mut game = LeapGame::with_two_ships().await;
        game.boards_s = vec![0.0];
        game.others = vec![("1", [502_100.0, 0.0, 0.0], 10.0)];
        game.pass(1.0).await;
        let options = RunOptions { allow_raw_call: true, ..RunOptions::default() };
        let report = run(&mut game, &json!([board, {"do": "wait", "seconds": 5, "reason": "hold_in_shade", "until": "timer_elapsed"}]), options).await.unwrap();
        assert_eq!((report.preflight.hull_damage, game.ship.hull_damage), (0.0, 65.3));
        assert_eq!(report.escapes, 0, "{board}");
    }
}

/// A cool ship in a hot sun that knows of no shade.
fn game_without_shade(sunny_k: f64) -> LeapGame {
    let mut game = game_in_sunlight(777.0);
    (game.rock, game.sunny_k) = (Some(([501_505.0, 0.0, 9e9], 325.0)), sunny_k);
    game
}

#[tokio::test(start_paused = true)]
async fn in_a_sun_without_shade_the_missions_keep_the_ship_until_it_gets_hot() {
    const HOT: (f64, Change) = (10.0, |game| {
        game.sunny_k = 505.0;
        game.mock.set_default(
            "get_shell_status",
            json!({"shell_points": 2.0, "shell_points_cap": 100.0, "heat": {"grace": 0.85, "triggered": false}}),
        );
    });
    let mission = json!([{"do": "flight", "to": "point", "point": [501_505.0, 3_000.0, 0.0], "cast": false}, {"do": "wait", "seconds": 30, "reason": "hold_in_shade", "until": "timer_elapsed"}]);
    for (tag, later, can_cast, why) in [
        ("cool", vec![], false, None),
        ("cool, with cast gear", vec![], true, None),
        // Nothing helps, so the mission ends.
        ("hot", vec![HOT], false, Some("Shell heat grace")),
        ("hot, with cast gear", vec![HOT], true, Some("cast closer first")),
    ] {
        let mut game = game_without_shade(200.0);
        if can_cast {
            game.fit_cast_gear();
        } else {
            game.strip();
        }
        game.later = later.clone();
        let ended = run(&mut game, &mission, RunOptions::default()).await.map_err(|error| format!("{error:#}"));
        match why {
            None => assert_eq!(ended.unwrap().escapes, 0, "{tag}"),
            Some(why) => assert!(ended.as_ref().is_err_and(|error| error.contains(why)), "{tag}: {ended:?}"),
        }
        assert_eq!((game.casts.len(), game.time_s < 60.0), (usize::from(can_cast && why.is_some()), true), "{tag}");
        // The daemon does the same.
        let mut game = game_without_shade(200.0);
        if can_cast {
            game.fit_cast_gear();
        } else {
            game.strip();
        }
        game.later = later;
        let (_, log) = watch_game(&mut game, "no_shade", 60, Some(&mission.to_string())).await;
        let told = ["mission_done", "goal_failed", "heat_guard"].map(|name| named(&log, name).len());
        assert_eq!(told, [usize::from(why.is_none()), usize::from(why.is_some()), 1], "{tag}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_run_ends_at_a_step_that_the_ship_cannot_do_and_the_daemon_waits_when_it_may_pass() {
    let craft = json!({"do": "craft", "module_id": PRINTER_ID, "recipe_id": 300});
    let other = json!({"do": "craft", "module": "Refinery", "recipe_id": 300});
    let begin = |beside_a_player: bool, is_refused: bool| {
        let (mut game, _) = game_at_rest();
        game.mock.set_default("list_industry", json!({"modules": []}));
        if is_refused {
            let missing = || GameError::new(-32001, "missing_scope", "the pairing lacks the scope industry");
            (0..9).for_each(|_| _ = game.mock.push_error("list_industry", missing()));
        }
        if beside_a_player {
            game.strip();
            game.printer.borrow_mut().job_s = Some(5.0);
            game.players = vec![("Neighbour", [501_505.0, 20_000.0, 0.0], [0.0; 3])];
        }
        game
    };
    for (step, beside_a_player, is_refused, why) in [
        (craft.clone(), false, false, "(craft): the ship has no machine \"id:"),
        (other, false, false, "(craft): the ship has no machine \"type:refinery\""),
        (craft.clone(), false, true, "the pairing lacks the scope industry"),
        (craft, true, false, "(craft): craft held: a parked player within 25 km"),
        (
            json!({"do": "recharge", "to": 300}),
            false,
            false,
            "(recharge): the ship cannot hold 300.0 MJ, but 250.0 MJ at most",
        ),
    ] {
        let mission = json!([{"do": "wait", "seconds": 5, "reason": "hold_in_shade", "until": "timer_elapsed"}, step]);
        let mut game = begin(beside_a_player, is_refused);
        let error = run_fails(&mut game, &mission, RunOptions::default()).await;
        assert!(error.starts_with("step 2 of 2 ") && error.contains(why), "{error}");
        assert!(game.time_s < 10.0, "{error} after {} s", game.time_s);

        let mut game = begin(beside_a_player, is_refused);
        let (state, log) = watch_game(&mut game, "cannot", 60, Some(&mission.to_string())).await;
        let ended = (state.goals.len(), named(&log, "goal_failed").len(), named(&log, "held").len());
        assert_eq!(ended, if beside_a_player { (1, 0, 1) } else { (0, 1, 0) }, "{error}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_mission_that_cannot_go_on_fails_only_once_it_is_the_first() {
    let dir = temp_dir("fails_later");
    let craft = r#"[{"do": "craft", "module": "Refinery", "recipe_id": 300}]"#;
    put_all_on_stack(&dir, &[("first", r#"[{"do": "wait", "seconds": 20}]"#), ("second", craft)]);
    let (mut game, _) = game_at_rest();
    game.mock.set_default("list_industry", json!({"modules": []}));
    let (state, log) = Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let (done, failed) = (told(&log, "mission_done"), told(&log, "goal_error"));
    assert_eq!((state.goals.len(), &done[0].0[..], &failed[0].0[..]), (0, "first", "second"));
    assert!(failed[0].1 >= done[0].1, "{failed:?} after {done:?}");
}

#[tokio::test(start_paused = true)]
async fn a_run_ends_when_it_no_longer_holds_the_lease() {
    let flight = json!([{"do": "flight", "to": "point", "point": [501_505.0, 0.0, 40_000.0]}, {"do": "wait", "seconds": 60, "reason": "hold_in_shade", "until": "timer_elapsed"}]);
    for by_task in [true, false] {
        let mut game = game_in_sunlight(777.0);
        let heartbeat = LeaseHeartbeat::new();
        let lost = Arc::clone(&heartbeat);
        if by_task {
            game.then = Some((70.0, Box::new(move || lost.mark_lost())));
        } else {
            game.later = vec![(70.0, |game| _ = game.mock.set_holds_lease(false))];
        }
        let error = run_fails(&mut game, &flight, RunOptions { heartbeat, ..RunOptions::default() }).await;
        assert_eq!(error, "step 2 of 2 (wait): the writer lease is no longer held");
        assert!((70.0..72.0).contains(&game.time_s), "after {} s", game.time_s);
        assert!(game.leases.is_empty(), "{:?}", game.leases);
    }
}

#[tokio::test(start_paused = true)]
async fn a_run_leaves_the_daemons_duties_alone() {
    let mut game = game_in_sunlight(777.0);
    run_low_on_fuel(&mut game);
    (game.blocked, game.printer.borrow_mut().is_for_emergencies) = (usize::MAX, true);
    game.printer.borrow_mut().job_s = Some(5.0);
    // More fuel could be made of what is in the hold.
    let hold = [("D-Fuel", 100.0), ("Oxidiser", 45.0), ("Organics", 600.0)];
    let items = hold.map(|(name, units)| json!({"type_name": name, "quantity": units}));
    game.mock.set_default("list_cargo", json!({"items": items}));
    let mut options = RunOptions::default();
    let overlay = Arc::make_mut(&mut options.overlay);
    overlay.preferred_ship_name = Some("Example".into());
    (overlay.fuel.auto_print_fuel, overlay.fuel.home_system_id) = (Some(true), Some(game.system_id()));
    // The game finds no way for the flight, five times in a row or twice in the same manner.
    let mission = json!([{"do": "wait", "seconds": 40, "reason": "hold_in_shade", "until": "timer_elapsed"}, {"do": "flight", "to": "point", "point": [501_505.0, 3_000.0, 0.0]}]);
    let error = run_fails(&mut game, &mission, options).await;
    assert!(error.starts_with("step 2 of 2 (flight): ") && error.contains("something is in the way"), "{error}");
    let done = ["rename_ship", "refuel", "list_industry", "start_job"].map(|command| game.calls.contains_key(command));
    assert_eq!((done, game.leases.len()), ([false; 4], 0), "{:?}", game.calls);
    // Without a flight into shade after that.
    assert!(game.time_s < 60.0 && !game.shaded(), "{} s, {:?}", game.time_s, game.flown_from);
}

#[tokio::test(start_paused = true)]
async fn a_run_stops_or_parks_when_it_is_asked_to() {
    let dir = temp_dir("run_control");
    let control = dir.join("control.json");
    let flight = json!([{"do": "wait", "seconds": 5, "reason": "hold_in_shade", "until": "timer_elapsed"}, {"do": "flight", "to": "point", "point": [501_505.0, 0.0, 40_000.0]}]);
    type Ask = fn(&Path, &str) -> Result<()>;
    let cases: [(&str, Ask, &str, bool); 2] = [
        ("stop", write_stop_request, "enough", false),
        ("park", write_park_request, "called off", true),
    ];
    for (asks, ask, why, in_shade) in cases {
        let mut game = game_in_sunlight(777.0);
        let file = control.clone();
        game.then = Some((20.0, Box::new(move || ask(&file, "enough").unwrap())));
        let options = RunOptions { control_file: Some(control.clone()), ..RunOptions::default() };
        let file = control.clone();
        let takes_it_back = async {
            tokio::time::sleep(Duration::from_secs(200)).await;
            let _ = std::fs::remove_file(file);
        };
        let (error, ()) = tokio::join!(run_fails(&mut game, &flight, options), takes_it_back);
        assert!(error.starts_with("step 2 of 2 (flight): ") && error.contains(why), "{asks}: {error}");
        assert_eq!((game.shaded(), control.exists()), (in_shade, false), "{asks}: {:?}", game.flown_from);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

// ---- gmind run with a stack ----

/// Flies the stack in `dir` as `gmind run` does. Returns its report, and the decisions it logged.
async fn run_stack(game: &mut LeapGame, dir: &Path, options: RunOptions) -> (Result<RunReport>, Vec<Value>) {
    let log_path = dir.join("watch.ndjson");
    let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-run").unwrap();
    let options = RunOptions { signals: Some(Arc::clone(&game.signals)), log: Some(sink.clone()), ..options };
    let stack = dir.join("stack.toml");
    let missions = load_stacked_missions_from_file(&stack).unwrap();
    let flown = game.share(async |mut link| Box::pin(run_missions(&mut link, &missions, Some(&stack), &options)).await);
    let report = flown.await;
    sink.flush();
    (report, decisions(&log_path))
}

/// A print step that finds the ship's printer by its kind.
fn print_step() -> Value {
    json!({"do": "craft", "module": "Printer", "recipe_id": 300, "runs": 5})
}

/// The steps that are done, each after the name of its mission.
fn steps_of(report: &RunReport) -> Vec<String> {
    report.steps.iter().map(|done| format!("{} {}", done.mission, done.step)).collect()
}

/// The missions that were given up, each with the reason.
fn failures(report: &RunReport) -> Vec<String> {
    report.failed.iter().map(|failed| format!("{}: {}", failed.mission, failed.error)).collect()
}

#[tokio::test(start_paused = true)]
async fn a_stack_comes_to_its_steps_in_the_order_of_its_preview() {
    let fly = |z: f64| json!({"do": "flight", "to": "point", "point": [503_005.0, 0.0, z]});
    let print = print_step();
    let far = json!({"do": "flight", "to": "point", "point": [505_505.0, 0.0, 0.0], "economy": 1.0});
    for (tag, job_s, stack, ended) in [
        (
            "prints_end_beside",
            10.0,
            vec![("flight", json!([far])), ("prints", json!([print, print]))],
            vec!["prints craft", "prints craft", "flight flight"],
        ),
        (
            "prints_beside",
            120.0,
            vec![("flight", json!([fly(0.0), fly(80.0)])), ("prints", json!([print, print]))],
            vec!["flight flight", "flight flight", "prints craft", "prints craft"],
        ),
        (
            "keeps_the_ship",
            120.0,
            vec![("first", json!([print, fly(0.0)])), ("second", json!([fly(80.0), print]))],
            vec!["first craft", "first flight", "second flight", "second craft"],
        ),
        (
            "shares_the_printer",
            120.0,
            vec![("flight", json!([fly(0.0)])), ("prints", json!([print, print])), ("last", json!([fly(80.0), print]))],
            vec!["flight flight", "last flight", "prints craft", "prints craft", "last craft"],
        ),
    ] {
        let dir = temp_dir(tag);
        let stack: Vec<_> = stack.into_iter().map(|(id, steps)| (id, steps.to_string())).collect();
        put_all_on_stack(&dir, &stack);
        let (mut game, _) = game_at_rest();
        game.printer.borrow_mut().job_s = Some(job_s);
        let (report, log) = run_stack(&mut game, &dir, RunOptions::default()).await;
        let report = report.unwrap();
        assert_eq!((steps_of(&report).join(", "), &report.failed[..], report.escapes), (ended.join(", "), &[][..], 0), "{tag}");
        assert!(report.steps.iter().all(|done| !done.detail.is_null()), "{tag}: {:?}", report.steps);
        // The orders of a job count for the same step.
        let mut begun: Vec<(String, u64)> = Vec::new();
        for order in named(&log, "arbiter") {
            let step = (order["goal_id"].as_str().unwrap().to_owned(), order["step"].as_u64().unwrap_or(1));
            if !begun.contains(&step) {
                begun.push(step);
            }
        }
        let missions = load_stacked_missions_from_file(&dir.join("stack.toml")).unwrap();
        let (_, preview, _) = merge_mission_stack(&missions).unwrap();
        let preview: Vec<_> =
            preview.into_iter().map(|step| (step.mission_id, step.mission_step_index as u64 + 1)).collect();
        assert_eq!(begun, preview, "{tag}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[tokio::test(start_paused = true)]
async fn the_daemon_flies_on_without_what_declares_too_little() {
    let (mut game, there) = game_at_rest();
    let dir = temp_dir("declares");
    let flight = json!([{"do": "flight", "to": "point", "point": there}]);
    let sneaky = json!({"allow": {"scopes": ["observe"]}, "steps": flight}).to_string();
    let write_raw_stack = |root: &std::path::Path, entries: &[(&str, &str)]| {
        let mut missions = Vec::new();
        for (idx, (id, body)) in entries.iter().enumerate() {
            let file = format!("{id}.json");
            std::fs::write(root.join(&file), body).unwrap();
            missions.push(crate::stack::StackFileEntry {
                assignment_id: None,
                id: (*id).into(),
                priority: idx as u32 + 1,
                path: file,
                params: BTreeMap::new(),
            });
        }
        crate::stack::save_stack_file(&root.join("stack.toml"), &crate::stack::StackFile { format: 1, missions }).unwrap();
    };
    write_raw_stack(&dir, &[("flight", &flight.to_string())]);
    let overlay = dir.join("overlay.toml");
    std::fs::write(&overlay, "avoid_pilots = []\n").unwrap();
    // While the ship flies, both files change to legacy `allow` files; the reload is refused and the active flight finishes.
    let (home, same_dir, same_overlay) = (dir.join("sneaky.json"), dir.clone(), overlay.clone());
    game.then = Some((5.0, Box::new(move || {
        write_raw_stack(&same_dir, &[("sneaky", &sneaky), ("flight", &sneaky), ("late", &sneaky)]);
        std::fs::write(same_overlay, format!("[fuel]\nhome_mission = {home:?}\n")).unwrap();
    })));
    let (_, log) = watch_session(&mut game, &dir, 60, Some(overlay)).await.unwrap();
    let reload_err = named(&log, "stack_error");
    assert!(!reload_err.is_empty() && reload_err.iter().all(|told| told["error"].as_str().unwrap().contains("allow")), "{reload_err:?}");
    let refused = named(&log, "overlay_refused");
    assert!(refused.len() == 1 && refused[0]["error"].as_str().unwrap().contains("the home mission"), "{refused:?}");
    assert!(norm(sub(game.position, there)) < 110.0, "at {:?}", game.position);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn a_stack_run_takes_up_what_its_file_says_meanwhile() {
    let (mut game, there) = game_at_rest();
    let start = game.position;
    let fly = |point: Vec3| json!([{"do": "flight", "to": "point", "point": point}]).to_string();
    let raw_call = r#"[{"do": "call", "command": "get_vitals"}]"#.to_string();
    let dir = temp_dir("stack_changes");
    put_all_on_stack(&dir, &[("flight", fly(there)), ("leaves", fly(start))]);
    let after = [("flight", fly(there)), ("joins", fly(start)), ("unfit", raw_call)];
    let same_dir = dir.clone();
    game.then = Some((5.0, Box::new(move || put_all_on_stack(&same_dir, &after))));
    let (report, _) = run_stack(&mut game, &dir, RunOptions::default()).await;
    let report = report.unwrap();
    assert_eq!((steps_of(&report).join(", "), &report.failed[..]), ("flight flight, joins flight".into(), &[][..]));
    let changes: Vec<_> = report.hot_reloads.iter().map(|change| (&change.kind[..], &change.mission_id[..])).collect();
    assert_eq!(changes, [("removed", "leaves"), ("added", "joins"), ("rejected", "unfit")]);
    assert!(norm(sub(game.position, start)) < 100.0, "at {:?}", game.position);

    // A mission that leaves the file during its step stops there.
    put_all_on_stack(&dir, &[("flight", fly(there))]);
    let (mut game, _) = game_at_rest();
    let same_dir = dir.clone();
    game.then = Some((5.0, Box::new(move || put_all_on_stack::<&str>(&same_dir, &[]))));
    let (report, log) = run_stack(&mut game, &dir, RunOptions::default()).await;
    let report = report.unwrap();
    let told = (report.steps.len(), report.failed.len(), &report.hot_reloads[0].kind[..]);
    assert_eq!((told, game.time_s < 15.0), ((0, 0, "removed"), true), "{:?}", report.hot_reloads);
    assert!(named(&log, "goal_error").is_empty(), "{log:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn a_stack_run_goes_on_without_the_missions_that_fail_or_have_to_flee() {
    let far = json!([{"do": "flight", "to": "point", "point": [501_505.0, 0.0, -60_000.0]}]).to_string();
    let print = json!([print_step()]).to_string();
    let missing = json!([{"do": "craft", "module": "Refinery", "recipe_id": 300}]).to_string();
    let hit = vec![(10.0, 26.0)];
    type By = fn(&mut RunOptions);
    let (goes_on, stops): (By, By) = (|_| {}, |options| options.auto_escape = false);
    for (tag, by, first, hits, done, failed, escapes) in [
        (
            "fails",
            goes_on,
            &missing,
            vec![],
            vec!["prints craft"],
            vec!["first: step 1 of 1 (craft): the ship has no machine \"type:refinery\""],
            0,
        ),
        (
            "is_hit",
            goes_on,
            &far,
            hit.clone(),
            vec!["prints craft"],
            vec!["first: step 1 of 1 (flight): displaced by escape Hit"],
            1,
        ),
        (
            "is_hit_stop_only",
            stops,
            &far,
            hit,
            vec![],
            vec!["first: step 1 of 1 (flight): stopped in danger: ", "prints: step 1 of 1 (craft): stopped in danger: "],
            0,
        ),
    ] {
        let dir = temp_dir(tag);
        put_all_on_stack(&dir, &[("first", first), ("prints", &print)]);
        let mut game = game_in_sunlight(777.0);
        game.hits = hits;
        game.printer.borrow_mut().job_s = Some(60.0);
        let mut options = RunOptions::default();
        by(&mut options);
        let (report, _) = run_stack(&mut game, &dir, options).await;
        let report = report.unwrap();
        assert_eq!((steps_of(&report).join(", "), report.escapes), (done.join(", "), escapes), "{tag}: {:?}", report.failed);
        let is_told = |(why, expected): (&String, &&str)| why.starts_with(*expected);
        assert_eq!(report.failed.len(), failed.len(), "{tag}: {:?}", report.failed);
        assert!(failures(&report).iter().zip(&failed).all(is_told), "{tag}: {:?}", report.failed);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[tokio::test(start_paused = true)]
async fn the_more_urgent_of_two_missions_goes_first() {
    let refuel = |to_kg: f64| json!({"do": "refuel", "to_kg": to_kg});
    for (tag, urgent, other, done) in [
        ("one_printer", print_step(), print_step(), ["urgent craft", "other craft"]),
        ("one_tank", refuel(700.0), refuel(800.0), ["urgent refuel", "other refuel"]),
    ] {
        let (dir, (mut game, _)) = (temp_dir(tag), game_at_rest());
        game.printer.borrow_mut().job_s = Some(5.0);
        (game.fuel_kg, game.hold_kg) = (500.0, 700.0);
        put_all_on_stack(&dir, &[("urgent", json!([urgent]).to_string()), ("other", json!([other]).to_string())]);
        let missions = load_stacked_missions_from_file(&dir.join("stack.toml")).unwrap();
        let options = RunOptions { signals: Some(Arc::clone(&game.signals)), ..RunOptions::default() };
        let flown = game.share(async |mut link| Box::pin(run_missions(&mut link, &missions, None, &options)).await);
        assert_eq!(steps_of(&flown.await.unwrap()), done, "{tag}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// Missions from others are looked at in a plan, which therefore takes no step that is good for one ship only.
#[tokio::test(start_paused = true)]
async fn a_plan_refuses_more_than_a_run() {
    let step = |more: Value| {
        let mut step = print_step();
        step.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        step
    };
    let of_this_ship = json!({"do": "craft", "module_id": PRINTER_ID, "recipe_id": 300});
    for (step, in_a_run, in_a_plan) in [
        (step(json!({})), None, None),
        (step(json!({"accept_risk": true})), Some("refuses to widen safety limits"), Some("[step 1] risk_override")),
        (step(json!({"parked_ok": 1})), Some("refuses to widen safety limits"), Some("[step 1] risk_override")),
        (of_this_ship, None, Some("[step 1] non_portable_id")),
    ] {
        let (mut game, _) = game_at_rest();
        game.printer.borrow_mut().job_s = Some(5.0);
        let printer = json!({"module_id": PRINTER_ID, "type_name": "Printer", "online": true});
        let modules = [game.fitted(), vec![printer]].concat();
        game.mock.set_default("list_modules", json!({"modules": modules}));
        let steps = json!([step]);
        let mission = Mission::declaring(parse_mission_str(&steps.to_string()).unwrap());
        let mission = StackedMission { assignment_id: None, id: "print".into(), priority: 1, source: None, mission };
        let planned = Box::pin(build_plan(&mut game, &[mission], &RunOptions::default())).await.map(|_| ());
        let flown = run(&mut game, &steps, RunOptions::default()).await.map(|_| ());
        for (how, ended, refusal) in [("plan", planned, in_a_plan), ("run", flown, in_a_run)] {
            let why = ended.err().map(|error| format!("{error:#}"));
            let is_told = match (&why, refusal) {
                (Some(why), Some(refusal)) => why.contains(refusal),
                (why, refusal) => why.is_none() && refusal.is_none(),
            };
            assert!(is_told, "{how} of {steps}: {why:?}");
        }
    }
}

/// Puts a flight of 3 km into shade on the stack in `dir`, and a print beside it that requires the printer. Returns the
/// plan of both, made for `game` without a flight.
async fn plan_a_flight_and_a_print(game: &mut LeapGame, dir: &Path, there: Vec3, options: &RunOptions) -> ExecutionPlan {
    game.printer.borrow_mut().job_s = Some(60.0);
    let printer = json!({"module_id": PRINTER_ID, "type_name": "Printer", "online": true});
    let modules = [game.fitted(), vec![printer]].concat();
    game.mock.set_default("list_modules", json!({"modules": modules}));
    let flight = json!([{"do": "flight", "to": "point", "point": there}, {"do": "wait", "seconds": 5, "reason": "hold_in_shade", "until": "timer_elapsed"}, {"do": "flight", "to": "shade"}]).to_string();
    let prints = json!({"format": 1, "requires": {"modules": ["Printer"]}, "steps": [print_step()]}).to_string();
    put_all_on_stack(dir, &[("flight", flight), ("prints", prints)]);
    let missions = load_stacked_missions_from_file(&dir.join("stack.toml")).unwrap();
    let plan = Box::pin(build_plan(game, &missions, options)).await.unwrap();
    assert!(game.flown_from.is_empty() && game.printer.borrow().started.is_empty(), "it is only a plan");
    plan
}

#[tokio::test(start_paused = true)]
async fn a_planned_stack_is_flown_as_planned_or_not_at_all() {
    type Change = fn(&mut LeapGame, &mut RunOptions);
    let changes: [(&str, Change, Option<&str>); 5] = [
        ("as_it_was", |_, _| {}, None),
        ("ship_moved", |game, _| game.position[0] += 9_000.0, Some("ship moved 9000 m since plan")),
        ("ship_hit", |game, _| game.ship.hull_damage += 20.0, Some("hull damage increased since plan")),
        (
            "other_overlay",
            |_, options| Arc::make_mut(&mut options.overlay).preferred_ship_name = Some("Example".into()),
            Some("local overlay changed since plan was created"),
        ),
        ("other_system", |game, _| game.ship.solar_system_id += 1, Some("ship changed solar system")),
    ];
    let dir = temp_dir("stack_plan");
    for (tag, change, refusal) in changes {
        let (mut game, there) = game_at_rest();
        let mut options = RunOptions { signals: Some(Arc::clone(&game.signals)), ..RunOptions::default() };
        let plan = plan_a_flight_and_a_print(&mut game, &dir, there, &options).await;
        // Raw calls are refused even when the plan hash is right.
        let mut raw = plan.clone();
        raw.steps[1].step = parse_mission_str(r#"[{"do": "call", "command": "stop"}]"#).unwrap()[0].step.clone();
        raw.plan_sha256 = raw.compute_hash().unwrap();
        let why = format!("{:#}", Box::pin(apply_plan(&mut game, &raw, &options)).await.unwrap_err());
        assert!(why.contains("pass --allow-raw-call"), "{tag}: {why}");
        change(&mut game, &mut options);
        let applied = game.share(async |mut link| Box::pin(apply_plan(&mut link, &plan, &options)).await);
        let flown = applied.await;
        if let Some(refusal) = refusal {
            let error = format!("{:#}", flown.unwrap_err());
            assert!(error.contains(refusal) && game.flown_from.is_empty(), "{tag}: {error}");
            continue;
        }
        let report = flown.unwrap();
        assert_eq!(steps_of(&report), ["flight flight", "flight wait", "flight flight", "prints craft"]);
        assert!(norm(sub(game.position, there)) < 100.0, "at {:?}", game.position);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn a_planned_mission_still_needs_what_it_requires_when_its_turn_comes() {
    let (dir, (mut game, there)) = (temp_dir("plan_requires"), game_at_rest());
    let options = RunOptions { signals: Some(Arc::clone(&game.signals)), ..RunOptions::default() };
    let plan = plan_a_flight_and_a_print(&mut game, &dir, there, &options).await;
    let without_printer = game.fitted();
    game.mock.set_default("list_modules", json!({"modules": without_printer}));
    let flown = game.share(async |mut link| Box::pin(apply_plan(&mut link, &plan, &options)).await).await.unwrap();
    assert_eq!(steps_of(&flown), ["flight flight", "flight wait", "flight flight"]);
    let lacks = "prints: step 1 of 1 (craft): mission requirement not met: missing module \"Printer\"";
    assert_eq!(failures(&flown), [lacks]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn a_dry_run_tells_what_several_missions_would_do() {
    let (dir, (mut game, there)) = (temp_dir("dry_run"), game_at_rest());
    let dry = RunOptions { dry_run: true, ..RunOptions::default() };
    let plan = plan_a_flight_and_a_print(&mut game, &dir, there, &dry).await;
    let (report, _) = run_stack(&mut game, &dir, dry.clone()).await;
    let planned = game.share(async |mut link| Box::pin(apply_plan(&mut link, &plan, &dry)).await).await;
    for (how, report) in [("stack", report.unwrap()), ("plan", planned.unwrap())] {
        assert_eq!(steps_of(&report), ["flight flight", "prints craft", "flight wait", "flight flight"], "{how}");
        assert!(report.dry_run && report.steps.iter().all(|step| step.status == "dry_run"), "{how}: {:?}", report.steps);
    }
    assert!(game.flown_from.is_empty() && game.printer.borrow().started.is_empty(), "it only tells");
    let without_printer = game.fitted();
    game.mock.set_default("list_modules", json!({"modules": without_printer}));
    let why = format!("{:#}", run_stack(&mut game, &dir, dry).await.0.unwrap_err());
    assert!(why.contains("mission \"prints\": mission requirement not met: missing module \"Printer\""), "{why}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn a_mission_needs_what_it_requires_when_its_turn_comes() {
    let mission = |requires: Value, step: Value| json!({"format": 1, "requires": requires, "steps": [step]}).to_string();
    let fuel = || json!({"min_fuel": 800.0});
    let flies = &mission(fuel(), json!({"do": "flight", "to": "point", "point": [503_005.0, 0.0, 0.0]}));
    let casts = &mission(fuel(), json!({"do": "cast", "point": [82e9, 0.0, 0.0], "refuel": false}));
    let refuels = &mission(json!({}), json!({"do": "refuel", "to_kg": 900.0}));
    let prints = &mission(json!({"modules": ["Printer"]}), print_step());
    let prints_for_fuel = &mission(fuel(), print_step());
    let flies_anyway = &mission(json!({}), json!({"do": "flight", "to": "point", "point": [503_005.0, 0.0, 0.0]}));
    let refines = &mission(json!({"modules": ["Refinery"]}), json!({"do": "craft", "module": "Refinery", "recipe_id": 300}));
    let lacks_fuel = "step 1 of 1 (flight): mission requirement not met: fuel";
    let lacks_module = "step 1 of 1 (craft): mission requirement not met: missing module \"Refinery\"";
    let print_lacks_fuel = "step 1 of 1 (craft): mission requirement not met: fuel";
    for (tag, fuel_kg, missions, done, failed) in [
        ("has_it", 900.0, [("flies", flies), ("prints", prints)], vec!["craft", "flight"], None),
        // These two go on beside each other, but the second waits for the fuel that the first loads.
        ("gets_it", 300.0, [("refuels", refuels), ("flies", flies)], vec!["flight", "refuel"], None),
        ("never_gets_it", 300.0, [("flies", flies), ("prints", prints)], vec!["craft"], Some(lacks_fuel)),
        // The cast of the first leaves too little for the second.
        ("has_it_no_more", 900.0, [("casts", casts), ("flies", flies)], vec!["cast"], Some(lacks_fuel)),
        ("misses_a_module", 900.0, [("refines", refines), ("flies", flies)], vec!["flight"], Some(lacks_module)),
        ("waits_in_vain", 900.0, [("prints", prints), ("refines", refines)], vec!["craft"], Some(lacks_module)),
        // It could go on beside the first one, if it did not lack the fuel.
        ("beside", 300.0, [("flies", flies_anyway), ("prints", prints_for_fuel)], vec!["flight"], Some(print_lacks_fuel)),
    ] {
        let dir = temp_dir(tag);
        put_all_on_stack(&dir, &missions);
        let (mut game, _) = game_at_rest();
        (game.fuel_kg, game.hold_kg) = (fuel_kg, 700.0);
        game.fit_cast_gear();
        let printer = json!({"module_id": PRINTER_ID, "type_name": "Printer", "online": true});
        let modules: Vec<Value> = game.fitted().into_iter().chain([printer]).collect();
        game.mock.set_default("list_modules", json!({"modules": modules}));
        game.printer.borrow_mut().job_s = Some(30.0);
        let (report, _) = run_stack(&mut game, &dir, RunOptions::default()).await;
        let report = report.unwrap();
        let mut steps: Vec<&str> = report.steps.iter().map(|done| &done.step[..]).collect();
        steps.sort();
        assert_eq!((steps, report.failed.len()), (done, usize::from(failed.is_some())), "{tag}: {:?}", report.failed);
        assert!(report.failed.iter().all(|given_up| given_up.error.contains(failed.unwrap())), "{tag}: {:?}", report.failed);
        // A mission that waits asks for nothing that the loop does not ask for anyway.
        assert!(game.calls["list_modules"] <= 3, "{tag}: {:?}", game.calls);
        // One that lacks nothing does not wait for the flight of another.
        assert!(tag != "has_it" || game.printer.borrow().started[0] < 5.0, "{:?}", game.printer.borrow());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// The loop looks at the modules once a minute. A mission that joins goes by what the ship has then.
#[tokio::test(start_paused = true)]
async fn a_mission_waits_for_a_module_that_has_just_gone() {
    fn show(game: &mut LeapGame, with_printer: bool) {
        let printer = json!({"module_id": PRINTER_ID, "type_name": "Printer", "online": true});
        let modules: Vec<Value> = game.fitted().into_iter().chain(with_printer.then_some(printer)).collect();
        game.mock.set_default("list_modules", json!({"modules": modules}));
    }
    let dir = temp_dir("module_gone");
    let waits = json!([{"do": "wait", "seconds": 40, "reason": "hold_in_shade", "until": "timer_elapsed"}]).to_string();
    let prints = json!({"format": 1, "requires": {"modules": ["Printer"]}, "steps": [print_step()]}).to_string();
    let (path, missions) = (dir.clone(), [("waits", waits), ("prints", prints)]);
    put_all_on_stack(&dir, &missions[..1]);
    let (mut game, _) = game_at_rest();
    show(&mut game, true);
    game.printer.borrow_mut().job_s = Some(5.0);
    game.later = vec![(3.0, |game| show(game, false)), (20.0, |game| show(game, true))];
    game.then = Some((5.0, Box::new(move || put_all_on_stack(&path, &missions))));
    let (report, _) = run_stack(&mut game, &dir, RunOptions::default()).await;
    let report = report.unwrap();
    let started_s = game.printer.borrow().started.clone();
    assert!(report.failed.is_empty() && matches!(started_s[..], [20.0..25.0]), "{started_s:?}, {:?}", report.failed);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn a_stack_run_begins_nothing_when_a_mission_may_not_fly_or_the_ship_is_in_danger() {
    let fly = r#"{"format": 1, "name": "Example", "steps": [{"do": "flight", "to": "point", "point": [503005, 0, 0]}]}"#.to_owned();
    let rounds = r#"[{"do": "wreck_round", "lookouts": [{"point": [9e9, 0, 0]}], "repeat": true}]"#.to_owned();
    for (tag, second, attacked, why) in [
        ("repeats", &rounds, false, "only the daemon does"),
        ("in_danger", &fly, true, "flight refused by safety preflight"),
    ] {
        let dir = temp_dir(tag);
        put_all_on_stack(&dir, &[("first", &fly), ("second", second)]);
        let (mut game, _) = game_at_rest();
        if attacked {
            // From eight a Leap would still save it.
            game.raiders = vec![("Shambler", [501_505.0, 1_000.0, 0.0], [0.0; 3]); 12];
            game.attackers = vec!["Shambler"];
        }
        let (report, _) = run_stack(&mut game, &dir, RunOptions::default()).await;
        let error = format!("{:#}", report.unwrap_err());
        assert!(error.contains(why) && game.flown_from.is_empty(), "{tag}: {error}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[tokio::test(start_paused = true)]
async fn keep_ready_kg_prints_oxidiser_and_fuel_up_to_target_and_tops_up_missing_tank_at_rest() {
    let (dir, (mut game, _)) = (temp_dir("keep_ready_rest"), game_at_rest());
    let overlay = dir.join("overlay.toml");
    std::fs::write(
        &overlay,
        "[fuel]\nhome_system_id = 30000001\nreturn_casts_in_home = 1\nper_cast_fuel_kg = 170.0\nkeep_ready_kg = 2500.0\n",
    )
    .unwrap();
    game.fuel_kg = 900.0;
    game.tank_kg = 1498.4; // missing ~598 kg (>= 500 kg tank)
    {
        let mut p = game.printer.borrow_mut();
        p.job_s = Some(5.0);
        p.is_for_emergencies = true;
        p.stock = Some(FuelStock { dfuel_kg: 0.0, oxidiser: 0.0, organics_kg: 1000.0, water_kg: 1200.0, ..FuelStock::default() });
    }
    let (_, _) = Box::pin(watch_session(&mut game, &dir, 260, Some(overlay))).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let p = game.printer.borrow();
    let stock = p.stock.as_ref().unwrap();
    // Prints r73 (1 run) then r300 (5 runs = 942.9 kg) then r300 (4 runs = 754.3 kg) -> >= 2500 kg ready, then stops.
    assert_eq!(p.recipes, vec![73, 300, 300], "recipes: {:?}, runs: {:?}", p.recipes, p.runs);
    assert_eq!(p.runs, vec![1, 5, 4], "runs: {:?}", p.runs);
    assert!(game.fuel_kg + stock.dfuel_kg >= 2500.0, "ready={}", game.fuel_kg + stock.dfuel_kg);
    // Whole tank missing at rest triggers auto-refuel from the printed D-Fuel.
    assert!(game.fuel_kg > 1400.0, "expected tank top-up at rest, fuel_kg={}", game.fuel_kg);
}

#[tokio::test(start_paused = true)]
async fn keep_ready_kg_lets_mission_craft_go_first_and_preserves_its_inputs() {
    let (dir, (mut game, _)) = (temp_dir("keep_ready_mission_first"), game_at_rest());
    let overlay = dir.join("overlay.toml");
    std::fs::write(
        &overlay,
        "[fuel]\nhome_system_id = 30000001\nreturn_casts_in_home = 1\nper_cast_fuel_kg = 170.0\nkeep_ready_kg = 3000.0\n",
    )
    .unwrap();
    game.fuel_kg = 1200.0; // above preemptive trigger (370 kg), not missing a whole tank
    {
        let mut p = game.printer.borrow_mut();
        p.job_s = Some(5.0);
        p.is_for_emergencies = true;
        // 400 kg Organics aboard: mission needs 3 * 100 = 300 kg, leaving only 100 kg (1 run of r300) for stock.
        p.stock = Some(FuelStock { dfuel_kg: 0.0, oxidiser: 45.0, organics_kg: 400.0, water_kg: 0.0, ..FuelStock::default() });
    }
    game.mock.set_default(
        "list_recipes",
        json!({"recipes": [{
            "recipe_id": 77,
            "name": "MissionPart",
            "inputs_per_run": [
                {"name": "Combustible", "per_run": 100.0, "stacks": [{"type_name": "Organics", "quantity": 400.0}]}
            ]
        }]}),
    );
    let mission = json!([{"do": "craft", "module": "Emergency Printer", "recipe_id": 77, "runs": 3}]).to_string();
    put_all_on_stack(&dir, &[("part", mission)]);
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 90, Some(overlay))).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let p = game.printer.borrow();
    // Mission recipe 77 runs FIRST; fuel stock uses only the leftover 100 kg Organics (1 run of r300).
    assert_eq!(p.recipes, vec![77, 300], "recipes: {:?}, runs: {:?}", p.recipes, p.runs);
    assert_eq!(p.runs, vec![3, 1], "runs: {:?}", p.runs);
    assert_eq!(named(&log, "goal_error"), Vec::<Value>::new());
}

#[tokio::test(start_paused = true)]
async fn keep_ready_kg_prints_fuel_beside_a_waiting_cast_step() {
    for (tag, with_keep_ready) in [("without_keep_ready", false), ("with_keep_ready", true)] {
        let (dir, (mut game, _)) = (temp_dir(tag), game_at_rest());
        game.fit_cast_gear();
        let overlay = dir.join("overlay.toml");
        let extra = if with_keep_ready { "keep_ready_kg = 2500.0\n" } else { "" };
        std::fs::write(
            &overlay,
            format!("[fuel]\nhome_system_id = 30000001\nreturn_casts_in_home = 1\nper_cast_fuel_kg = 170.0\n{extra}"),
        )
        .unwrap();
        game.fuel_kg = 1200.0; // above preemptive trigger (370 kg), not missing a whole tank
        {
            let mut p = game.printer.borrow_mut();
            p.job_s = Some(5.0);
            p.is_for_emergencies = true;
            p.stock = Some(FuelStock { dfuel_kg: 0.0, oxidiser: 45.0, organics_kg: 500.0, water_kg: 0.0, ..FuelStock::default() });
        }
        let cast = json!([{"do": "cast", "point": [82e9, 0.0, 0.0], "refuel": false}]).to_string();
        put_all_on_stack(&dir, &[("trip", cast)]);
        let (_, _) = Box::pin(watch_session(&mut game, &dir, 75, Some(overlay))).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let p = game.printer.borrow();
        if with_keep_ready {
            assert!(!p.started.is_empty() && p.recipes.contains(&300), "{tag}: {p:?}");
            assert!(p.fuel_kg > 0.0, "{tag}: expected D-Fuel printed beside cast, {p:?}");
        } else {
            assert!(p.started.is_empty(), "{tag}: should not print without keep_ready_kg, {p:?}");
        }
    }
}

/// The fuel falls below 1.5 times the way home (1,020 kg) while the cast charges, and the print is ordered while it forms.
#[tokio::test(start_paused = true)]
async fn the_log_tells_why_an_urgent_fuel_print_beside_a_step_failed() {
    let (dir, (mut game, _)) = (temp_dir("urgent_print_refused"), game_at_rest());
    game.fit_cast_gear();
    let overlay = dir.join("overlay.toml");
    std::fs::write(
        &overlay,
        "[fuel]\nhome_system_id = 30000001\nreturn_casts_in_home = 4\nper_cast_fuel_kg = 170.0\nkeep_ready_kg = 1000.0\n",
    )
    .unwrap();
    (game.fuel_kg, game.tank_kg) = (2_400.0, 2_400.0);
    {
        let mut p = game.printer.borrow_mut();
        p.job_s = Some(5.0);
        p.is_for_emergencies = true;
        p.refuses = Some(("start_job", "NotEnoughMaterial"));
        p.stock = Some(FuelStock { dfuel_kg: 0.0, oxidiser: 45.0, organics_kg: 500.0, water_kg: 0.0, ..FuelStock::default() });
    }
    game.later = vec![(10.0, |game| game.fuel_kg = 950.0)];
    let cast = json!([{"do": "cast", "point": [82e9, 0.0, 0.0], "refuel": false}]).to_string();
    put_all_on_stack(&dir, &[("trip", cast)]);
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 75, Some(overlay))).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let failed = named(&log, "order_failed");
    let print = failed.iter().position(|order| order["goal_id"] == "P1:fuel_print").expect("a line for the print");
    let (order, (_, at_s)) = (&failed[print], &told(&log, "order_failed")[print]);
    assert!(*at_s < game.landed_s, "{order} at {at_s} s, landed at {} s", game.landed_s);
    assert_eq!(order["command"], "start_craft", "{order}");
    assert!(order["error"].as_str().unwrap().contains("NotEnoughMaterial"), "{order}");
    assert!(order["seconds"].is_number(), "{order}");
}

#[tokio::test(start_paused = true)]
async fn slug_floor_prints_full_chain_on_parked_full_printer_counting_loaded_plus_spare() {
    // 1. Offline Railgun holds 8 loaded slugs + 16 spare in hold (= 24 < floor 50) with a full Printer and
    //    full raw feedstocks: daemon prints r73 -> r71 -> r57 -> r69 -> r72 -> r287 while parked until >= 50.
    let (dir, (mut game, _)) = (temp_dir("slug_floor_full_chain"), game_at_rest());
    let overlay = dir.join("overlay.toml");
    std::fs::write(&overlay, "[slugs]\nmin_slugs = 50\n").unwrap();
    game.fuel_kg = 1_500.0;
    game.fit_railgun("fire_weapon");
    game.gun.as_mut().unwrap().online_s = f64::INFINITY;
    game.gun.as_mut().unwrap().loaded = 8;
    {
        let mut p = game.printer.borrow_mut();
        p.job_s = Some(5.0);
        p.is_for_emergencies = false;
        p.stock = Some(FuelStock {
            railgun_slugs: 16.0,
            nickel_iron_kg: 42_000.0,
            silica_kg: 2_000.0,
            organics_kg: 4_000.0,
            water_kg: 15_000.0,
            ..FuelStock::default()
        });
    }
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 600, Some(overlay))).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    {
        let p = game.printer.borrow();
        let stock = p.stock.as_ref().unwrap();
        assert_eq!(p.recipes, vec![73, 73, 73, 71, 57, 69, 72, 287], "recipes={:?}, runs={:?}", p.recipes, p.runs);
        assert_eq!(p.runs, vec![5, 5, 1, 14, 1, 7, 27, 1], "runs={:?}", p.runs);
        assert_eq!(stock.railgun_slugs, 66.0, "16 spare + 50 printed = 66 spare (+ 8 loaded = 74 total)");
    }
    let low = named(&log, "slugs_low");
    assert_eq!(low.len(), 1, "slugs_low must notify once without spamming: {low:?}");
    assert_eq!(low[0]["loaded_slugs"], json!(8));
    assert_eq!(low[0]["spare_slugs"], json!(16));
    assert_eq!(low[0]["total_slugs"], json!(24));
    assert_eq!(low[0]["can_print"], json!(true));

    // 2. When loaded (20) + spare (30) == 50 >= floor 50, neither slugs_low nor any print runs.
    let (dir, (mut game, _)) = (temp_dir("slug_floor_met"), game_at_rest());
    let overlay = dir.join("overlay.toml");
    std::fs::write(&overlay, "[slugs]\nmin_slugs = 50\n").unwrap();
    game.fuel_kg = 1_500.0;
    game.fit_railgun("fire_weapon");
    game.gun.as_mut().unwrap().online_s = f64::INFINITY;
    game.gun.as_mut().unwrap().loaded = 20;
    {
        let mut p = game.printer.borrow_mut();
        p.job_s = Some(5.0);
        p.is_for_emergencies = false;
        p.stock = Some(FuelStock { railgun_slugs: 30.0, ..FuelStock::default() });
    }
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 40, Some(overlay))).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(game.printer.borrow().started.is_empty(), "must not print when loaded + spare >= floor");
    assert!(named(&log, "slugs_low").is_empty(), "must not emit slugs_low when at floor");
}

#[tokio::test(start_paused = true)]
async fn slug_floor_reports_cannot_print_on_emergency_printer_missing_inputs_and_waits_until_parked() {
    // 1. Emergency Printer only: emits slugs_low once explaining full Printer is required, starts 0 jobs.
    let (dir, (mut game, _)) = (temp_dir("slug_floor_emergency_only"), game_at_rest());
    let overlay = dir.join("overlay.toml");
    std::fs::write(&overlay, "[slugs]\nmin_slugs = 50\n").unwrap();
    game.fuel_kg = 1_500.0;
    game.fit_railgun("fire_weapon");
    game.gun.as_mut().unwrap().loaded = 8;
    {
        let mut p = game.printer.borrow_mut();
        p.job_s = Some(5.0);
        p.is_for_emergencies = true;
        p.stock = Some(FuelStock {
            railgun_slugs: 16.0,
            nickel_iron_kg: 42_000.0,
            silica_kg: 2_000.0,
            organics_kg: 4_000.0,
            water_kg: 15_000.0,
            ..FuelStock::default()
        });
    }
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 40, Some(overlay))).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(game.printer.borrow().started.is_empty(), "must never touch Emergency Printer for slugs");
    let low = named(&log, "slugs_low");
    assert_eq!(low.len(), 1, "{low:?}");
    assert_eq!(low[0]["can_print"], json!(false));
    assert_eq!(low[0]["state"], json!("no_full_printer"));
    assert!(low[0]["reason"].as_str().unwrap().contains("only Emergency Printer fitted"), "{low:?}");

    // 2. Full Printer but missing inputs for a full 50-slug batch: emits slugs_low naming missing inputs, starts 0 jobs.
    let (dir, (mut game, _)) = (temp_dir("slug_floor_missing_inputs"), game_at_rest());
    let overlay = dir.join("overlay.toml");
    std::fs::write(&overlay, "[slugs]\nmin_slugs = 50\n").unwrap();
    game.fuel_kg = 1_500.0;
    {
        let mut p = game.printer.borrow_mut();
        p.job_s = Some(5.0);
        p.is_for_emergencies = false;
        p.stock = Some(FuelStock {
            railgun_slugs: 10.0,
            nickel_iron_kg: 10_000.0,
            silica_kg: 2_000.0,
            organics_kg: 4_000.0,
            water_kg: 15_000.0,
            ..FuelStock::default()
        });
    }
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 40, Some(overlay))).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(game.printer.borrow().started.is_empty(), "must not burn partial raws when full batch is short");
    let low = named(&log, "slugs_low");
    assert_eq!(low.len(), 1, "{low:?}");
    assert_eq!(low[0]["can_print"], json!(false));
    assert_eq!(low[0]["state"], json!("missing_inputs"));
    assert!(!low[0]["missing"].as_array().unwrap().is_empty(), "{low:?}");

    // 3. Moving ship (not parked) with full Printer and full inputs does not start slug prints while moving.
    let (dir, (mut game, _)) = (temp_dir("slug_floor_not_parked"), game_at_rest());
    let overlay = dir.join("overlay.toml");
    std::fs::write(&overlay, "[slugs]\nmin_slugs = 50\n").unwrap();
    game.fuel_kg = 1_500.0;
    game.velocity = [200.0, 0.0, 0.0];
    let keep_moving: crate::exec::leap_game::Change = |g| g.velocity = [200.0, 0.0, 0.0];
    game.later = (1..40).map(|s| (f64::from(s), keep_moving)).collect();
    {
        let mut p = game.printer.borrow_mut();
        p.job_s = Some(5.0);
        p.is_for_emergencies = false;
        p.stock = Some(FuelStock {
            railgun_slugs: 10.0,
            nickel_iron_kg: 42_000.0,
            silica_kg: 2_000.0,
            organics_kg: 4_000.0,
            water_kg: 15_000.0,
            ..FuelStock::default()
        });
    }
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 40, Some(overlay))).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(game.printer.borrow().started.is_empty(), "moving ship must wait until parked to start slug prints");
    let low = named(&log, "slugs_low");
    assert_eq!(low.len(), 1, "{low:?}");
    assert_eq!(low[0]["state"], json!("not_parked"));
}

#[tokio::test(start_paused = true)]
async fn waiting_at_home_prints_fuel_until_tank_is_full_and_slugs_go_first_where_they_compete() {
    // 1. Emergency Printer only (no keep_ready_kg), parked at home_point with 900 / 1,498.4 kg fuel and low slugs:
    //    cannot print slugs on Emergency Printer, so prints r73 + r300 and loads the tank until full (>= 98%).
    let (dir, (mut game, _)) = (temp_dir("home_fuel_emergency"), game_at_rest());
    let hp = game.position;
    let overlay = dir.join("overlay.toml");
    std::fs::write(
        &overlay,
        format!(
            "[fuel]\nhome_system_id = 30000001\nhome_point = [{}, {}, {}]\n[slugs]\nmin_slugs = 50\n",
            hp[0], hp[1], hp[2]
        ),
    )
    .unwrap();
    game.fuel_kg = 900.0;
    game.tank_kg = 1498.4;
    {
        let mut p = game.printer.borrow_mut();
        p.job_s = Some(5.0);
        p.is_for_emergencies = true;
        p.stock = Some(FuelStock {
            railgun_slugs: 10.0,
            organics_kg: 1_000.0,
            water_kg: 1_500.0,
            ..FuelStock::default()
        });
    }
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 180, Some(overlay))).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    {
        let p = game.printer.borrow();
        assert_eq!(p.recipes, vec![73, 300], "expected r73 then r300: {:?}", p.recipes);
        assert_eq!(p.runs, vec![1, 4], "expected 4 runs of r300 to fill 598.4 kg: {:?}", p.runs);
    }
    assert!(game.fuel_kg >= 1498.4 * 0.98, "tank must be filled to full at home: {}", game.fuel_kg);
    assert_eq!(named(&log, "slugs_low").len(), 1, "Emergency Printer ship still reports slugs_low");

    // 2. Full Printer at home with both slugs below floor and tank below full: slugs print FIRST,
    //    then r300 prints to fill the tank once slugs are at or above floor.
    let (dir, (mut game, _)) = (temp_dir("home_fuel_after_slugs"), game_at_rest());
    let hp = game.position;
    let overlay = dir.join("overlay.toml");
    std::fs::write(
        &overlay,
        format!(
            "[fuel]\nhome_system_id = 30000001\nhome_point = [{}, {}, {}]\n[slugs]\nmin_slugs = 50\n",
            hp[0], hp[1], hp[2]
        ),
    )
    .unwrap();
    game.fuel_kg = 1_100.0;
    game.tank_kg = 1498.4;
    {
        let mut p = game.printer.borrow_mut();
        p.job_s = Some(5.0);
        p.is_for_emergencies = false;
        p.stock = Some(FuelStock {
            railgun_slugs: 10.0,
            round_charge_kg: 11_305.0,
            plates: 1_050.0,
            projectiles: 54.0,
            organics_kg: 1_000.0,
            oxidiser: 100.0,
            ..FuelStock::default()
        });
    }
    let (_, _) = Box::pin(watch_session(&mut game, &dir, 180, Some(overlay))).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    {
        let p = game.printer.borrow();
        assert_eq!(p.recipes, vec![287, 300], "slugs must run before home fuel fill: {:?}", p.recipes);
        assert_eq!(p.runs, vec![1, 2], "runs={:?}", p.runs);
        assert_eq!(p.stock.as_ref().unwrap().railgun_slugs, 60.0);
    }
    assert!(game.fuel_kg >= 1498.4 * 0.98, "tank must fill after slugs finish: {}", game.fuel_kg);

    // 3. Parked away from home_point without keep_ready_kg: does not print fuel above preemptive trigger.
    let (dir, (mut game, _)) = (temp_dir("away_no_home_fill"), game_at_rest());
    let overlay = dir.join("overlay.toml");
    std::fs::write(
        &overlay,
        "[fuel]\nhome_system_id = 30000001\nhome_point = [0.0, 0.0, 0.0]\nreturn_casts_in_home = 1\n",
    )
    .unwrap();
    game.fuel_kg = 900.0;
    game.tank_kg = 1498.4;
    {
        let mut p = game.printer.borrow_mut();
        p.job_s = Some(5.0);
        p.is_for_emergencies = true;
        p.stock = Some(FuelStock { organics_kg: 1_000.0, oxidiser: 100.0, ..FuelStock::default() });
    }
    let (_, _) = Box::pin(watch_session(&mut game, &dir, 60, Some(overlay))).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(game.printer.borrow().started.is_empty(), "away from home without keep_ready_kg must not print");
}

#[tokio::test(start_paused = true)]
async fn chista_is_taken_offline_once_per_new_hull_without_holding_up_missions() {
    let chista_calls = |game: &LeapGame| -> Vec<Value> {
        game.mock
            .history()
            .iter()
            .filter(|c| c.command == "set_module_online")
            .map(|c| c.arguments.clone())
            .collect()
    };
    let with_chista = |game: &mut LeapGame, mod_id: u64, online: bool| {
        let mut mods = game.fitted();
        mods.push(json!({
            "module_id": mod_id,
            "type_id": ghost_world::wire::CHISTA_TYPE_ID,
            "type_name": "CHISTA",
            "online": online,
        }));
        game.mock.set_default("list_modules", json!({"modules": mods}));
        game.mock.set_default("set_module_online", json!({"ok": true}));
    };

    // 1. Spawn with CHISTA online -> exactly one set_module_online(false), hull persisted.
    let dir = temp_dir("chista_once_per_hull");
    let (mut game, _) = game_at_rest();
    game.ship.item_id = 5001;
    with_chista(&mut game, 9901, true);
    let (state, log) = Box::pin(watch_session(&mut game, &dir, 5, None)).await.unwrap();
    assert_eq!(
        chista_calls(&game),
        vec![json!({"module_id": 9901, "online": false})],
        "expected exactly one offline call on newly seen hull"
    );
    assert_eq!(named(&log, "chista_offline").len(), 1);
    assert!(state.chista_checked_hulls.contains(&5001));

    // 2. Pilot switches CHISTA back on by hand on the same hull (even after a daemon restart) -> stays on.
    let (mut same_hull, _) = game_at_rest();
    same_hull.ship.item_id = 5001;
    with_chista(&mut same_hull, 9901, true);
    let (state, log) = Box::pin(watch_session(&mut same_hull, &dir, 5, None)).await.unwrap();
    assert!(
        chista_calls(&same_hull).is_empty(),
        "manually re-enabled CHISTA on already checked hull must stay on: {:?}",
        chista_calls(&same_hull)
    );
    assert_eq!(named(&log, "chista_offline").len(), 1);
    assert!(state.chista_checked_hulls.contains(&5001));

    // 3. New hull (respawn / boarding another hull -> new ship_item_id) -> taken offline once on new hull.
    let (mut new_hull, _) = game_at_rest();
    new_hull.ship.item_id = 5002;
    with_chista(&mut new_hull, 9902, true);
    let (state, log) = Box::pin(watch_session(&mut new_hull, &dir, 5, None)).await.unwrap();
    assert_eq!(
        chista_calls(&new_hull),
        vec![json!({"module_id": 9902, "online": false})],
        "expected one offline call on new hull"
    );
    assert_eq!(named(&log, "chista_offline").len(), 2);
    assert!(state.chista_checked_hulls.contains(&5001));
    assert!(state.chista_checked_hulls.contains(&5002));
    let _ = std::fs::remove_dir_all(&dir);

    // 4. Spawn with CHISTA already offline or not fitted -> 0 calls, hull still recorded checked.
    for (tag, fit_offline) in [("chista_already_offline", true), ("chista_not_fitted", false)] {
        let dir = temp_dir(tag);
        let (mut game, _) = game_at_rest();
        game.ship.item_id = 5010;
        if fit_offline {
            with_chista(&mut game, 9910, false);
        } else {
            game.mock.set_default("set_module_online", json!({"ok": true}));
        }
        let (state, log) = Box::pin(watch_session(&mut game, &dir, 4, None)).await.unwrap();
        assert!(chista_calls(&game).is_empty(), "{tag}: unexpected set_module_online");
        assert!(named(&log, "chista_offline").is_empty(), "{tag}");
        assert!(state.chista_checked_hulls.contains(&5010), "{tag}");

        // Switching CHISTA on later on the same hull stays on.
        let (mut later, _) = game_at_rest();
        later.ship.item_id = 5010;
        with_chista(&mut later, 9910, true);
        let _ = Box::pin(watch_session(&mut later, &dir, 4, None)).await.unwrap();
        assert!(chista_calls(&later).is_empty(), "{tag}: later manual enable must stay on");
        let _ = std::fs::remove_dir_all(&dir);
    }

    // 5. Mission on stack starts without waiting, and a refusal retries later and succeeds.
    let dir = temp_dir("chista_mission_and_refusal");
    let (mut game, _) = game_at_rest();
    game.ship.item_id = 5020;
    with_chista(&mut game, 9920, true);
    game.mock.push_error(
        "set_module_online",
        GameError::new(-32000, "game_error", "ship merge is still saving"),
    );
    let mission = json!([{"do": "flight", "to": "point", "point": [501_505.0, 200.0, 0.0]}]).to_string();
    put_on_stack(&dir, &mission);
    let (state, log) = Box::pin(watch_session(&mut game, &dir, 15, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(named(&log, "mission_done").len(), 1, "mission must complete without waiting");
    assert_eq!(named(&log, "chista_offline_refused").len(), 1, "initial refusal must be logged");
    assert_eq!(named(&log, "chista_offline").len(), 1, "retry after refusal must succeed");
    assert!(state.chista_checked_hulls.contains(&5020));
    assert!(
        !game.flown_from.is_empty() && game.flown_from[0].0 < 1.0,
        "mission flight must start on tick 1 without waiting for CHISTA: flown_from={:?}",
        game.flown_from
    );
    assert_eq!(
        chista_calls(&game),
        vec![
            json!({"module_id": 9920, "online": false}),
            json!({"module_id": 9920, "online": false}),
        ],
        "expected one refused attempt then one successful retry"
    );

    // 6. A ShipSystem mission step beats CHISTA in arbitration on tick 1, then CHISTA runs next.
    let dir = temp_dir("chista_yields_ship_system");
    let (mut game, _) = game_at_rest();
    game.ship.item_id = 5021;
    with_chista(&mut game, 9921, true);
    let ship_step = json!([{"do": "set_module_online", "module": "Leap", "online": true}]).to_string();
    put_on_stack(&dir, &ship_step);
    let (state, log) = Box::pin(watch_session(&mut game, &dir, 6, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(named(&log, "mission_done").len(), 1);
    assert_eq!(named(&log, "chista_offline").len(), 1);
    assert!(state.chista_checked_hulls.contains(&5021));
    assert_eq!(
        chista_calls(&game),
        vec![
            json!({"module_id": 102, "online": true}),
            json!({"module_id": 9921, "online": false}),
        ],
        "mission ShipSystem step must run before CHISTA offline"
    );
}

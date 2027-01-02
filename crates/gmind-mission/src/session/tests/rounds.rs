use super::*;

#[tokio::test(start_paused = true)]
async fn a_long_chain_of_loots_does_not_look_dead() {
    let here = [500_000.0, 0.0, 0.0];
    let names = ["a", "b", "c", "d", "e", "f"];
    let mut game = LeapGame::new(here, [0.0; 3], 0.0);
    let beside = |(name, i)| (name, "Spawn Container", add(here, [0.0, 300.0 * i, 0.0]));
    game.wrecks = names.into_iter().zip([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).map(beside).collect();
    game.room_m3 = Some(70.0);
    let round = r#"[{"do": "wreck_round", "lookouts": [], "refuel": false}]"#;
    let (_, log) = watch_game(&mut game, "chain_of_loots", 40, Some(round)).await;
    assert_eq!((named(&log, "mission_done").len(), &game.looted[..]), (1, &names[..]));
    assert_eq!(game.flown_from.len(), 0, "a chain without a flight in it");
    let goal = &named(&log, "mission_done")[0]["goal_id"];
    let so_far = |n| json!({"goal_id": goal, "wrecks": n, "feral_data": n});
    assert_eq!(named(&log, "wrecks_opened"), [1, 2, 3, 4, 5, 6].map(so_far));
}

pub(super) const ROUNDS: &str = r#"[{"do": "wreck_round", "lookouts": [], "refuel": false, "repeat": true}]"#;

#[tokio::test(start_paused = true)]
async fn a_round_that_repeats_leaves_the_ship_to_others_until_new_wrecks_are_due() {
    let here = [500_000.0, 0.0, 0.0];
    let wreck = |id, km: f64| (id, "Spawn Container", add(here, [0.0, 1_000.0 * km, 0.0]));
    let mut game = LeapGame::new(here, [0.0; 3], 0.0);
    (game.wrecks, game.sealed) = (vec![wreck("first", 0.3), wreck("sealed", 0.6)], vec!["sealed"]);
    game.exchanges = vec![(100.0 * 60.0, vec![wreck("second", 0.3)])];
    let dir = temp_dir("rounds");
    put_on_stack(&dir, ROUNDS);
    let (state_path, copy) = (dir.join("daemon_state.json"), dir.join("after_the_round.json"));
    game.then = Some((15.0, Box::new(move || drop(std::fs::copy(state_path, copy)))));
    Box::pin(watch_session(&mut game, &dir, 20, None)).await.unwrap();
    assert!(matches!(game.leases[..], [(_, true), (_, false)]), "{:?}", game.leases);
    let saved = std::fs::read_to_string(dir.join("after_the_round.json")).unwrap();
    assert!(saved.contains("due_ms"), "a crash would bring the next round forward: {saved}");

    // Another mission flies meanwhile, and a restart does not bring the next round forward.
    let flight = r#"[{"do": "flight", "to": "point", "point": [503000, 0, 0], "gap": 100}]"#;
    put_all_on_stack(&dir, &[("flight", ROUNDS), ("trip", flight)]);
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap();
    assert_eq!(named(&log, "mission_done"), [json!({"goal_id": "trip"})], "{:?}", named(&log, "goal_error"));
    assert_eq!((named(&log, "round_done").len(), &game.looted[..]), (1, &["first"][..]));

    // It finds only what it knows after 63 minutes, and what is new 40 minutes later.
    for (until_min, looted) in [(62.5, vec!["first"]), (101.0, vec!["first"]), (102.5, vec!["first", "second"])] {
        game.pass(until_min * 60.0 - game.time_s).await;
        Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap();
        assert_eq!(game.looted, looted, "after {until_min} min");
    }
    put_all_on_stack(&dir, &[("trip", flight)]);
    let (state, log) = Box::pin(watch_session(&mut game, &dir, 5, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let rounds = named(&log, "round_done");
    assert_eq!(rounds.len(), 3, "{rounds:?}");
    for (round, (new_wrecks, pace_s)) in rounds.iter().zip([(2, 63.0 * 60.0), (0, 40.0 * 60.0), (1, 63.0 * 60.0)]) {
        // The time goes by the start of a round, and each took some seconds.
        let took_s = pace_s - round["next_in_s"].as_f64().unwrap();
        assert_eq!((&round["found"]["new_wrecks"], (1.0..30.0).contains(&took_s)), (&json!(new_wrecks), true), "{round}");
    }
    assert_eq!((named(&log, "goal_removed").len(), state.goals), (1, vec![]));
}

/// The wrecks beside the ship go, and the events tell of it.
fn wrecks_go(game: &mut LeapGame) {
    for (id, ..) in std::mem::take(&mut game.wrecks) {
        game.signals.ingest(&json!({"event": "object_removed", "payload": {"ball_id": id}}), None);
    }
}

/// The wrecks of the first, second or third hour come, and the events tell of it.
fn new_wrecks_come(game: &mut LeapGame) {
    let hour = (game.time_s / 3_600.0) as usize;
    for (at, id) in [["a1", "a2"], ["b1", "b2"], ["c1", "c2"]][hour].into_iter().enumerate() {
        game.wrecks.push((id, "Spawn Container", add(game.position, [0.0, 300.0, 300.0 * at as f64])));
        let what = json!({"ball_id": id, "item_id": 5_000_000_010 + 10 * hour + at, "group_name": "Spawn Container"});
        game.signals.ingest(&json!({"event": "object_added", "payload": what}), None);
    }
}

#[tokio::test(start_paused = true)]
async fn rounds_that_repeat_go_when_the_wrecks_are_exchanged() {
    const MIN: f64 = 60.0;
    let here = [500_000.0, 0.0, 0.0];
    let mut game = LeapGame::new(here, [0.0; 3], 0.0);
    // The game exchanges the wrecks every 66 minutes, and no event tells of the last time.
    let come_and_go = [(0.0, 60.0), (60.1, 126.0), (126.1, 1_000.0)];
    let changes = come_and_go.map(|(come, go)| [(come * MIN, new_wrecks_come as _), (go * MIN, wrecks_go as _)]);
    game.later = changes.concat();
    game.exchanges = vec![(192.0 * MIN, vec![("d1", "Spawn Container", add(here, [0.0, 300.0, 0.0]))])];
    let dir = temp_dir("exchanges");
    put_on_stack(&dir, ROUNDS);
    for (until_min, looted) in [
        (0.0, "a1 a2"),
        (59.0, "a1 a2"),
        // The next round would be due at 63 and at 123 minutes, but the wrecks have gone already.
        (60.5, "a1 a2 b1 b2"),
        (126.5, "a1 a2 b1 b2 c1 c2"),
        (191.0, "a1 a2 b1 b2 c1 c2"),
        (192.1, "a1 a2 b1 b2 c1 c2 d1"),
    ] {
        game.pass(until_min * MIN - game.time_s).await;
        Box::pin(watch_session(&mut game, &dir, 45, None)).await.unwrap();
        assert_eq!(game.looted.join(" "), looted, "after {until_min} min");
    }
    let (state, log) = Box::pin(watch_session(&mut game, &dir, 2, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let told = named(&log, "wreck_exchange");
    assert_eq!(told.iter().map(|told| &told["every_s"]).collect::<Vec<_>>(), [&json!(null), &json!(3_960)]);
    let clock = state.wreck_clock.as_ref().unwrap();
    assert_eq!(json!([clock.last_ms, clock.solar_system_id]), json!([told[1]["at_ms"], told[1]["solar_system_id"]]));
    let next = state.goals[0].next_round().unwrap();
    assert_eq!(next.due_ms, clock.last_ms + 2 * clock.every_ms.unwrap());
}

/// The atlas remembers the wreck fields for all rounds, and which of them the ship has emptied.
#[tokio::test(start_paused = true)]
async fn a_round_without_lookouts_learns_where_the_wrecks_are_and_waits_for_new_ones() {
    const MIN: f64 = 60.0;
    let (here, north, south) = ([500_000.0, 0.0, 0.0], [40.0e9, 0.0, 0.0], [128.0e9, 0.0, 0.0]);
    let mut game = LeapGame::new(here, north, 72.0);
    (game.sunny_k, game.fuel_kg) = (200.0, 5_000.0);
    let changes: [(f64, Change); 3] = [(0.0, new_wrecks_come), (60.0 * MIN, wrecks_go), (60.1 * MIN, new_wrecks_come)];
    game.later = changes.to_vec();
    game.exchanges = vec![(69.0 * MIN, vec![("north", "Spawn Container", north), ("south", "Spawn Container", south)])];
    let dir = temp_dir("learned_fields");
    // What others have seen: one field that is full, one that they have just emptied, and one that they emptied before
    // the last exchange.
    let start_ms = now_ms();
    let field = |name: &str, place, emptied_min: u64| {
        let emptied_ms = if emptied_min == 0 { 0 } else { start_ms + emptied_min * 60_000 };
        WreckField { name: name.into(), places: vec![place], wrecks: 3.0, exchanges: 1.0, emptied_ms }
    };
    let table = |fields: &[WreckField]| {
        let mut table = Atlas::default();
        table.system_mut(SYS_A).wreck_fields = fields.to_vec();
        table.save(&dir.join("wreck-fields.json")).unwrap();
    };
    // Another mission each time, so that its round goes at once, but for the first one, whose next round waits for the
    // exchange. All wrecks here stand at one place: so many after so many exchanges.
    for (room, until_min, looted, wrecks, exchanges, visits) in [
        (20, 0.0, "a1 a2", 2.0, 1.0, 1),
        (21, 10.0, "a1 a2", 2.0, 1.0, 1),
        (20, 59.9, "a1 a2 b1 b2", 4.0, 2.0, 2),
        (22, 70.0, "a1 a2 b1 b2 north", 4.0, 2.0, 3),
        (23, 76.0, "a1 a2 b1 b2 north", 4.0, 2.0, 3),
        (24, 80.0, "a1 a2 b1 b2 north south", 4.0, 2.0, 4),
    ] {
        match room {
            22 => table(&[field("North", north, 0), field("South", south, 69)]),
            24 => {
                table(&[field("South", south, 55)]);
                // The daemon has started again, and knows of that exchange only by what it has saved.
                game.signals = Arc::default();
            }
            _ => {}
        }
        game.pass(until_min * MIN - game.time_s).await;
        let round = json!([{"do": "wreck_round", "room": room, "refuel": false, "return_to": here, "repeat": true}]);
        put_all_on_stack(&dir, &[(&format!("round_{room}"), round.to_string())]);
        let (_, log) = Box::pin(watch_session(&mut game, &dir, 150, None)).await.unwrap();
        assert_eq!(game.looted.join(" "), looted, "after {until_min} min: {:?}", named(&log, "goal_error"));
        let atlas = Atlas::load(&dir.join("atlas.json")).unwrap();
        let known = &atlas.system(SYS_A).unwrap().wreck_fields;
        let (own, chosen) = (&known[0], named(&log, "wreck_field").len());
        assert_eq!((own.places.len(), own.wrecks, own.exchanges), (1, wrecks, exchanges), "after {until_min} min");
        assert_eq!((chosen, known.len()), (visits, visits.max(2) - 1), "after {until_min} min");
        assert!(norm(sub(game.position, here)) < 700.0, "at {:?}", game.position);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// What a round has seen after an exchange that came on its way is new to the atlas.
#[tokio::test(start_paused = true)]
async fn the_atlas_counts_an_exchange_that_came_during_a_round() {
    let (dir, mut config) = in_folder("exchange_on_the_way");
    config.atlas_path = Some(dir.join("atlas.json"));
    let here = [500_000.0, 0.0, 0.0];
    let mut game = LeapGame::new(here, [0.0; 3], 0.0);
    let visit = |wrecks| WreckVisit { at: here, at_ms: now_ms(), wrecks: Some(wrecks) };
    new_wrecks_come(&mut game);
    game.pass(3_000.0).await;
    let first = visit(vec![here]);
    game.pass(595.0).await;
    let nothing_new = visit(vec![]);
    game.pass(1.0).await;
    wrecks_go(&mut game);
    game.pass(5.0).await;
    new_wrecks_come(&mut game);
    game.pass(60.0).await;
    let mut session = begin(&mut game, &config, &LocalOverlay::default()).await;
    session.record_wrecks(&[first, nothing_new, visit(vec![here])], SYS_A);
    let known = || {
        let atlas = Atlas::load(&dir.join("atlas.json")).unwrap();
        let fields = &atlas.system(SYS_A).unwrap().wreck_fields;
        fields.iter().map(|field| (field.wrecks, field.exchanges)).collect::<Vec<_>>()
    };
    assert_eq!(known(), [(2.0, 2.0)]);

    // Where no clock is known, every third visit after 20 minutes finds others. That of another system tells nothing.
    session.state.wreck_clock.as_mut().unwrap().solar_system_id = SYS_B;
    session.record_wrecks(&[WreckVisit { at_ms: now_ms() + 20 * 60_000, ..visit(vec![here]) }], SYS_A);
    let known = known();
    assert!(known.len() == 1 && (known[0].1 - 2.3).abs() < 0.02, "{known:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// The next round belongs to what the mission says, and not to its name on the stack.
#[tokio::test(start_paused = true)]
async fn a_mission_that_comes_back_to_the_stack_waits_until_its_next_round_is_due() {
    let after_a_wait = &ROUNDS.replacen('[', r#"[{"do": "wait", "seconds": 2}, "#, 1);
    let with_more_room = &ROUNDS.replace(r#""repeat""#, r#""room": 41, "repeat""#);
    // The mission, what comes back and under which name, whether the stack was empty in between, how many minutes later that
    // is, and the rounds by then.
    for (tag, mission, back, id, was_empty, after_min, rounds) in [
        ("same_name", ROUNDS, ROUNDS, "flight", true, 5.0, 1),
        ("another_name", after_a_wait, after_a_wait, "again", true, 5.0, 1),
        ("another_name_at_once", ROUNDS, ROUNDS, "again", false, 5.0, 1),
        ("when_due", ROUNDS, ROUNDS, "again", true, 63.0, 2),
        ("another_mission", ROUNDS, with_more_room, "again", true, 5.0, 2),
        ("another_system", ROUNDS, ROUNDS, "again", true, 5.0, 2),
    ] {
        let here = [500_000.0, 0.0, 0.0];
        let mut game = LeapGame::new(here, [0.0; 3], 0.0);
        game.wrecks = vec![("first", "Spawn Container", add(here, [0.0, 300.0, 0.0]))];
        let dir = temp_dir(tag);
        put_on_stack(&dir, mission);
        Box::pin(watch_session(&mut game, &dir, 20, None)).await.unwrap();
        if was_empty {
            put_all_on_stack::<&str>(&dir, &[]);
            Box::pin(watch_session(&mut game, &dir, 3, None)).await.unwrap();
        }
        game.pass(after_min * 60.0).await;
        if tag == "another_system" {
            game.ship.solar_system_id += 1;
        }
        put_all_on_stack(&dir, &[(id, back)]);
        let (state, log) = Box::pin(watch_session(&mut game, &dir, 20, None)).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(named(&log, "round_done").len(), rounds, "{tag}: {log:#?}");
        assert_eq!((state.goals.len(), state.goals[0].next_round().is_some()), (1, true), "{tag}: {state:?}");
        // The memory of a round is of no use once the next one is due.
        assert_eq!(state.next_rounds.len(), usize::from(after_min < 60.0), "{tag}: {state:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_round_that_fails_brings_the_ship_home_and_flies_again_when_the_next_is_due() {
    let home = [500_000.0, 0.0, 0.0];
    let garden = [128.0e9, 0.0, 0.0];
    let lookout = json!({"point": garden, "beacons": [add(garden, [0.0, 90_000.0, 0.0])]});
    let round = json!([{
        "do": "wreck_round", "refuel": false, "repeat": true, "return_to": home, "lookouts": [lookout]
    }]);
    let wreck = |id, km: f64| (id, "Spawn Container", add(garden, [0.0, 0.0, 1_000.0 * km]));
    let attack = || vec![(130.0, 300.0)];
    let pursuit = vec![(130.0, 300.0), (132.5, 100.0), (135.0, 100.0), (137.5, 100.0)];
    for (tag, hits, is_home_shut, visited, errors) in [
        ("attacked", attack(), false, &["first", "second"][..], &["displaced by escape"][..]),
        // Again and again, also while it turns for its cast home.
        ("pursued", pursuit, false, &["first", "second"], &["displaced by escape"]),
        ("home_shut", attack(), true, &["first", "second"], &["displaced by escape", "unreachable"]),
        ("no_scanner", vec![], false, &[], &["missing module \"Directional Scanner\""]),
    ] {
        let mut game = LeapGame::new(home, garden, 72.0);
        (game.fuel_kg, game.hits, game.later) = (5_000.0, hits, strong_raiders_come(129.0));
        game.wrecks = vec![wreck("first", 100.0), wreck("second", 200.0), wreck("third", 300.0)];
        game.cover = is_home_shut.then_some((home, 80_000.0));
        if visited.is_empty() {
            game.strip();
        }
        let dir = temp_dir(&format!("rounds_{tag}"));
        let hooked = dir.join("hooked");
        #[cfg(unix)]
        std::fs::write(dir.join("hook"), format!("not_home=tee -a {}", hooked.display())).unwrap();
        put_on_stack(&dir, &round.to_string());
        let start_ms = now_ms();
        let (state, log) = Box::pin(watch_session(&mut game, &dir, 150, None)).await.unwrap();
        let done = named(&log, "round_done");
        let [done] = &done[..] else { panic!("{tag}: {done:?} {:?}", named(&log, "arbiter")) };
        let found = &done["found"];
        assert_eq!((&found["visited"], &found["returned"]), (&json!(visited), &json!(!is_home_shut)), "{tag}: {done}");
        let told: Vec<_> = found["errors"].as_array().unwrap().iter().map(|why| why.as_str().unwrap()).collect();
        let are_told = told.iter().zip(errors).all(|(told, why)| told.contains(why));
        assert!(told.len() == errors.len() && are_told, "{tag}: {told:?}");
        assert_eq!(norm(sub(game.position, home)) < 700.0, !is_home_shut, "{tag}: at {:?}", game.position);
        assert_eq!((state.goals.len(), named(&log, "goal_failed").len()), (1, 0), "{tag}");
        let status = crate::daemon::read_daemon_status(&dir.join("daemon.status.json")).unwrap().unwrap();
        let not_home = named(&log, "not_home");
        let far_off = |what: &Value| (what["distance_m"].as_f64().unwrap() - norm(sub(game.position, home))).abs();
        assert_eq!(not_home.len(), usize::from(is_home_shut), "{tag}: {not_home:?}");
        assert!(not_home.iter().all(|what| far_off(what) < 1_000.0), "{tag}: {not_home:?}");
        assert_eq!(status.last_event.unwrap().starts_with("not_home: "), is_home_shut, "{tag}");
        assert_eq!(hooked.exists(), is_home_shut && cfg!(unix), "{tag}");
        // The next comes at its time, or sooner after one that met no new wrecks.
        let pace_min = if visited.is_empty() { 40.0 } else { 63.0 };
        let due_s = (state.goals[0].next_round().unwrap().due_ms - start_ms) as f64 / 1_000.0;
        assert!((0.0..10.0).contains(&(due_s - pace_min * 60.0)), "{tag}: due after {due_s} s");

        game.cover = None;
        game.fit_cast_gear();
        game.pass((pace_min + 1.0) * 60.0 - game.time_s).await;
        let (_, log) = Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!((named(&log, "round_done").len(), game.looted.last()), (2, Some(&"third")), "{tag}");
        assert!(norm(sub(game.position, home)) < 700.0, "{tag}: at {:?}", game.position);
    }
}

#[tokio::test(start_paused = true)]
async fn a_round_for_which_the_ship_lacks_a_module_does_not_try_every_lookout() {
    let here = [500_000.0, 0.0, 0.0];
    let mut game = LeapGame::new(here, [0.0; 3], 0.0);
    let mut modules = game.fitted();
    modules.retain(|module| module["type_name"] != "Gravity Sensor");
    game.mock.set_default("list_modules", json!({"modules": modules}));
    let lookouts = [128.0e9, 40.0e9].map(|x| json!({"point": [x, 0.0, 0.0]}));
    let round = json!([{"do": "wreck_round", "return_to": here, "lookouts": lookouts}]).to_string();
    let (state, log) = watch_game(&mut game, "no_sensor", 20, Some(&round)).await;
    let failed = named(&log, "goal_failed");
    assert!(failed.len() == 1 && failed[0].to_string().contains("missing module"), "{failed:?}");
    assert_eq!((named(&log, "lookout_left").len(), state.goals.len(), game.casts.len()), (0, 0, 0));
}

#[tokio::test(start_paused = true)]
async fn a_round_that_cannot_go_on_at_one_lookout_flies_to_the_next() {
    let home = [500_000.0, 0.0, 0.0];
    let (north, south) = ([128.0e9, 0.0, 0.0], [40.0e9, 0.0, 0.0]);
    let field = |name, at| json!({"name": name, "point": at, "beacons": [add(at, [0.0, 90_000.0, 0.0])]});
    let named_fields = json!([field("North", north), field("South", south)]);
    // The fields for a round that chooses, the first with the most wrecks.
    let known = |name: &str, places: Vec<Vec3>| {
        WreckField { name: name.into(), wrecks: places.len() as f64, places, exchanges: 1.0, emptied_ms: 0 }
    };
    let mut atlas = Atlas::default();
    let in_north = [100.0, 200.0, 300.0].map(|km: f64| add(north, [0.0, 0.0, 1_000.0 * km]));
    atlas.system_mut(SYS_A).wreck_fields = vec![known("South", vec![south]), known("North", in_north.to_vec())];
    let (attack, attacked, refused) = (|| vec![(124.0, 300.0)], "displaced by escape", "cast split refused");
    for (tag, lookouts, repeats, hits, reach_m, looted, why) in [
        // On its way to another wreck.
        ("attacked", &named_fields, true, attack(), 1.7e16, &["first", "next"][..], attacked),
        ("attacked_once", &named_fields, false, attack(), 1.7e16, &["first", "next"], attacked),
        ("attacked_in_a_choice", &Value::Null, true, attack(), 1.7e16, &["third", "next"], attacked),
        // Half way to the first field is too far as well.
        ("out_of_reach", &named_fields, true, vec![], 60.0e9, &["next"], refused),
        ("choice_out_of_reach", &Value::Null, true, vec![], 60.0e9, &["next"], refused),
    ] {
        let begin = || {
            let mut game = LeapGame::new(home, north, 72.0);
            (game.fuel_kg, game.hits, game.reach_m) = (5_000.0, hits.clone(), reach_m);
            game.later = strong_raiders_come(123.0);
            let wreck = |id, km: f64| (id, "Spawn Container", add(north, [0.0, 0.0, 1_000.0 * km]));
            game.wrecks = vec![wreck("first", 100.0), wreck("second", 200.0), wreck("third", 300.0)];
            game.wrecks.push(("next", "Spawn Container", south));
            game
        };
        let mut game = begin();
        let mut round = json!([{"do": "wreck_round", "refuel": false, "repeat": repeats, "return_to": home}]);
        if !lookouts.is_null() {
            round[0]["lookouts"] = lookouts.clone();
        }
        let dir = temp_dir(tag);
        atlas.save(&dir.join("atlas.json")).unwrap();
        put_on_stack(&dir, &round.to_string());
        let (state, log) = Box::pin(watch_session(&mut game, &dir, 400, None)).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(game.looted, looted, "{tag}: {:?}", named(&log, "goal_error"));
        let left = named(&log, "lookout_left");
        let is_told = left.len() == 1 && left[0]["reason"].as_str().unwrap().contains(why);
        assert!(is_told && left[0]["lookout"] == "North", "{tag}: {left:?}");
        assert!(norm(sub(game.position, home)) < 700.0, "{tag}: at {:?}", game.position);
        // A round that repeats stays on the stack, and one that does not is done.
        let ended = ["round_done", "mission_done", "goal_failed"].map(|name| named(&log, name).len());
        let expected = if repeats { ([1, 0, 0], 1) } else { ([0, 1, 0], 0) };
        assert_eq!((ended, state.goals.len()), expected, "{tag}");
        for done in named(&log, "round_done") {
            let found = &done["found"];
            let left_out = found["left_out"][0].as_str().unwrap();
            assert!(left_out.starts_with("North: ") && left_out.contains(why), "{tag}: {found}");
            assert_eq!((&found["returned"], &found["errors"]), (&json!(true), &Value::Null), "{tag}");
        }
        if !repeats {
            let mut game = begin();
            let report = run(&mut game, &round, RunOptions::default()).await.unwrap();
            let left_out = report.steps[0].detail["left_out"][0].as_str().unwrap();
            assert!(left_out.starts_with("North: ") && left_out.contains(why), "{left_out}");
            assert_eq!((&game.looted[..], report.escapes), (looted, 1));
        }
    }
}

#[tokio::test(start_paused = true)]
async fn a_round_loots_on_while_raiders_shoot_who_could_not_kill_the_ship() {
    let here = [500_000.0, 0.0, 0.0];
    let at = |km: f64| add(here, [0.0, 0.0, 1_000.0 * km]);
    let four_mycenas: Change = |game| game.raiders = vec![("Frail Mycena", game.position, [0.0; 3]); 4];
    let an_armilla: Change = |game| {
        game.raiders = vec![("Armilla", add(game.position, [0.0, 2_000.0, 0.0]), [0.0; 3])];
        game.corruption = Some(Corruption::default());
    };
    let round = r#"[{"do": "wreck_round", "lookouts": [], "refuel": false}]"#;
    for (tag, later, looted) in [
        // Without a clearing drill, weak Frail Mycenas still skip guarded wrecks ("beside", "farther") once listed,
        // while not forcing an emergency escape.
        ("weak_raiders", vec![(1.0, four_mycenas)], &["first"][..]),
        ("strong_raiders", strong_raiders_come(1.0), &["first"]),
        ("armilla", vec![(3.0, an_armilla)], &["first"]),
    ] {
        let mut game = LeapGame::new(here, at(1.0), 0.0);
        game.sunny_k = 200.0;
        let wrecks = [("first", 1.0), ("beside", 2.2), ("farther", 34.0)];
        game.wrecks = wrecks.map(|(id, km)| (id, "Spawn Container", at(km))).into();
        (game.hits, game.later) = ((1..30).map(|n| (3.0 * f64::from(n), 26.0)).collect(), later);
        let (_, log) = watch_game(&mut game, tag, 100, Some(round)).await;
        assert_eq!(game.looted, looted, "{tag}: {:?}", named(&log, "goal_error"));
        // Lethal raiders and Armilla force an escape from 3 s on; harmless Frail Mycenas do not, even at rest after the round.
        let left_s: Vec<f64> = escapes(&log).iter().map(|span| span.start).collect();
        if tag == "weak_raiders" {
            assert_eq!(told(&log, "mission_done").len(), 1, "{tag}: did not finish");
            assert!(left_s.is_empty(), "{tag}: unexpected escape at {left_s:?}");
        } else {
            assert!(left_s.len() == 1 && (3.0..7.0).contains(&left_s[0]), "{tag}: {left_s:?}, not from 3 s");
        }
    }
}

/// When the unit that repairs the hull began each run.
fn repairs(game: &LeapGame) -> &[f64] {
    &game.repair_unit.as_ref().unwrap().runs
}

#[tokio::test(start_paused = true)]
async fn a_ship_at_rest_repairs_its_hull_and_gives_the_lease_back_after_each_run() {
    let (mut game, _) = game_at_rest();
    (game.repair_unit, game.ship.hull_damage) = (Some(RepairUnit::default()), 500.0);
    let (_, log) = watch_game(&mut game, "worn", 60, None).await;
    assert_eq!((repairs(&game).len(), game.hull_damage()), (2, 0.0), "{:?}", repairs(&game));
    let ordered = named(&log, "arbiter").iter().filter(|order| order["goal_id"] == "P1:repair").count();
    let held: Vec<bool> = game.leases.iter().map(|lease| lease.1).collect();
    assert_eq!((ordered, held), (2, vec![true, false, true, false]));

    // A ship at a dock does nothing about it, and `gmind run` does as much as the daemon.
    let (mut game, _) = game_at_rest();
    (game.repair_unit, game.ship.hull_damage) = (Some(RepairUnit::default()), 500.0);
    game.mock.set_default("get_dock_status", json!({"docked": true, "docking_mode": false}));
    watch_game(&mut game, "worn_docked", 60, None).await;
    assert!(repairs(&game).is_empty());

    let (mut game, _) = game_at_rest();
    (game.repair_unit, game.ship.hull_damage) = (Some(RepairUnit::default()), 500.0);
    run(&mut game, &json!([{"do": "wait", "seconds": 60, "reason": "hold_in_shade", "until": "timer_elapsed"}]), RunOptions::default()).await.unwrap();
    assert_eq!((repairs(&game).len(), game.hull_damage()), (2, 0.0));
}

/// Every run takes charge and fuel, also with a whole hull.
#[tokio::test(start_paused = true)]
async fn a_repair_unit_that_was_left_on_is_stopped_once_the_hull_is_whole() {
    for (tag, hull_damage, most_runs) in [("left_on", 0.0, 2), ("left_on_worn", 800.0, 4)] {
        let (mut game, _) = game_at_rest();
        (game.repair_unit, game.ship.hull_damage) = (Some(RepairUnit::left_on()), hull_damage);
        watch_game(&mut game, tag, 90, None).await;
        assert!(repairs(&game).len() <= most_runs && game.hull_damage() == 0.0, "{tag}: {:?}", repairs(&game));
        assert_eq!(game.calls["deactivate_module"], 1, "{tag}");
    }
    // A unit that has just ended its last run is none of these, whenever that is. The ship has the charge for it after so long.
    for charged_s in 1..=16 {
        let (mut game, _) = game_at_rest();
        (game.repair_unit, game.ship.hull_damage) = (Some(RepairUnit::default()), 100.0);
        game.capacitor_mj = 225.0 - 2.0 * f64::from(charged_s);
        let (_, log) = watch_game(&mut game, &format!("charged_after_{charged_s}"), 40, None).await;
        let orders = named(&log, "arbiter").iter().filter(|order| order["goal_id"] == "P1:repair").count();
        assert_eq!((orders, game.hull_damage()), (1, 0.0), "charged after {charged_s} s: {:?}", repairs(&game));
    }
}

/// The client would hold the order back until that one is answered, and the daemon would not look meanwhile.
#[tokio::test(start_paused = true)]
async fn a_repair_waits_for_the_answer_of_a_machine_and_of_a_refuelling() {
    let printer: fn(&mut LeapGame) = |game| game.printer.borrow_mut().job_s = Some(60.0);
    let print = prints(1);
    // The ship gets the charge for a run while the printer keeps the client busy. It has it from the start when it refuels,
    // which has the hull repaired by itself before it begins.
    for (tag, prepare, mission, charge_mj, from_s) in [
        ("worn_prints", printer, Some(&print[..]), 215.0, 11.0),
        ("worn_refuels", run_low_on_fuel, None, 250.0, 0.0),
    ] {
        let (mut game, _) = game_at_rest();
        (game.repair_unit, game.ship.hull_damage) = (Some(RepairUnit::default()), 100.0);
        (game.hold_slow_s, game.capacitor_mj) = (10.0, charge_mj);
        prepare(&mut game);
        watch_game(&mut game, tag, 20, mission).await;
        assert!(repairs(&game).len() == 1 && repairs(&game)[0] > from_s, "{tag}: {:?}", repairs(&game));
        assert!(game.time_s < 21.0, "{tag}: 20 ticks took {:.1} s", game.time_s);
    }

    // So does the order to stop a unit that was left on, which is due after 16 s.
    let (mut game, _) = game_at_rest();
    (game.repair_unit, game.hold_slow_s) = (Some(RepairUnit::left_on()), 18.0);
    printer(&mut game);
    watch_game(&mut game, "left_on_prints", 20, Some(&print)).await;
    assert!(game.time_s < 21.0, "20 ticks took {:.1} s", game.time_s);
}

/// Behind its shield the game shows the repair unit as usable, but nothing comes of the order until the shield is down.
#[tokio::test(start_paused = true)]
async fn a_worn_ship_behind_its_shield_leaves_the_lease_free_and_is_repaired_once_the_shield_is_down() {
    let (mut game, _) = game_at_rest();
    (game.repair_unit, game.ship.hull_damage) = (Some(RepairUnit::default()), 41.0);
    game.shield = Some(Shield::up());
    game.later = vec![(60.0, LeapGame::lower_shield)];
    let (_, log) = watch_game(&mut game, "worn_shielded", 120, None).await;
    let [began_s] = repairs(&game)[..] else { panic!("{:?}", repairs(&game)) };
    assert!((71.0..80.0).contains(&began_s) && game.hull_damage() == 0.0, "at {began_s} s");
    let ordered = named(&log, "arbiter").len();
    let is_short = |held: &[(f64, bool); 2]| held[1].0 - held[0].0 < 2.5;
    assert!(ordered <= 7 && game.leases.as_chunks::<2>().0.iter().all(is_short), "{ordered} orders, {:?}", game.leases);
    assert!(game.leases[0].0 > 60.0, "{:?}", game.leases);
}

#[tokio::test(start_paused = true)]
async fn an_order_of_the_daemons_own_that_the_game_refuses_goes_out_ever_more_rarely() {
    let dark: Change = |game| (game.is_dark, game.refuses) = (true, &["set_ship_power"]);
    let dry: Change = |game| {
        run_low_on_fuel(game);
        game.refuses = &["refuel"];
    };
    let spent: Change = |game| {
        (game.printer.borrow_mut().job_s, game.printer.borrow_mut().is_for_emergencies) = (Some(10.0), true);
        (game.fuel_kg, game.refuses) = (350.0, &["start_job"]);
        game.mock.set_default("list_cargo", json!({"items": [
            {"type_name": "Oxidiser", "type_id": 98215, "quantity": 45.0},
            {"type_name": "Organics", "type_id": 96697, "quantity": 600.0},
        ]}));
    };
    let worn: Change = |game| {
        (game.repair_unit, game.ship.hull_damage) = (Some(RepairUnit::default()), 500.0);
        game.refuses = &["activate_module"];
    };
    for (goal_id, prepare) in [
        ("P1:power", dark),
        ("P1:fuel_guard", dry),
        ("P1:fuel_print", spent),
        ("P1:repair", worn),
    ] {
        let (dir, (mut game, _)) = (temp_dir(&goal_id[3..]), game_at_rest());
        let overlay = dir.join("overlay.toml");
        let policy = "home_system_id = 30000009\nreturn_casts_from_away = 1\nper_cast_fuel_kg = 170.0\n";
        std::fs::write(&overlay, format!("[fuel]\n{policy}")).unwrap();
        prepare(&mut game);
        game.later = vec![(130.0, |game| game.refuses = &[])];
        let (_, log) = Box::pin(watch_session(&mut game, &dir, 200, Some(overlay))).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let ordered = told(&log, "arbiter");
        assert!(ordered.iter().all(|order| order.0 == goal_id), "{ordered:?}");
        let (refused, taken): (Vec<f64>, Vec<f64>) = ordered.iter().map(|order| order.1).partition(|at| *at < 130.0);
        // The answer to a refuelling takes 3 s, so its second order goes out after 3 s and not after one.
        assert!((6..=9).contains(&refused.len()), "{goal_id}: {refused:?}");
        assert!(!taken.is_empty() && taken[0] - refused[refused.len() - 1] < 65.0, "{goal_id}: {refused:?}, {taken:?}");
        // Others can act on the ship in between. Only the second order follows the first at once.
        let held = game.leases.as_chunks::<2>().0.iter().filter(|held| held[0].0 < 130.0);
        let held_s: Vec<f64> = held.map(|held| held[1].0 - held[0].0).collect();
        let is_free = held_s.iter().sum::<f64>() < 30.0;
        assert!(is_free && held_s.len() + 1 >= refused.len(), "{goal_id}: {held_s:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_finished_print_or_refining_run_waits_for_hold_room_without_pausing_a_mission() {
    let cargo = |free: f64| json!({
        "containers": [{"container_id": 1, "capacity": 350.0, "free": free, "dedicated": false}],
        "items": [
            {"type_name": "Oxidiser", "type_id": 98215, "quantity": 45.0},
            {"type_name": "Organics", "type_id": 96697, "quantity": 600.0},
        ],
    });
    const FULL: (&str, &str) = ("collect_output", "DestinationFull: free 2, required 14.3");

    let (dir, (mut game, _)) = (temp_dir("print_full_hold"), game_at_rest());
    let overlay = dir.join("overlay.toml");
    let policy = "home_system_id = 30000009\nreturn_casts_from_away = 1\nper_cast_fuel_kg = 170.0\n";
    std::fs::write(&overlay, format!("[fuel]\n{policy}")).unwrap();
    (game.printer.borrow_mut().job_s, game.printer.borrow_mut().is_for_emergencies) = (Some(5.0), true);
    game.printer.borrow_mut().refuses = Some(FULL);
    (game.fuel_kg, game.hold_slow_s) = (350.0, 10.0);
    game.mock.set_default("list_cargo", cargo(2.0));
    let [out, back] = [25.0, 7.0].map(flight_for);
    put_on_stack(&dir, &json!([out, back, out, back, out]).to_string());
    let some_room: Change = |game| {
        game.mock.set_default("list_cargo", json!({
            "containers": [{"container_id": 1, "capacity": 350.0, "free": 10.0, "dedicated": false}],
            "items": [
                {"type_name": "Oxidiser", "type_id": 98215, "quantity": 45.0},
                {"type_name": "Organics", "type_id": 96697, "quantity": 600.0},
            ],
        }));
    };
    let enough_room: Change = |game| {
        game.printer.borrow_mut().refuses = None;
        game.mock.set_default("list_cargo", json!({
            "containers": [{"container_id": 1, "capacity": 350.0, "free": 20.0, "dedicated": false}],
            "items": [
                {"type_name": "Oxidiser", "type_id": 98215, "quantity": 45.0},
                {"type_name": "Organics", "type_id": 96697, "quantity": 600.0},
            ],
        }));
    };
    game.later = vec![(170.0, some_room), (200.0, enough_room)];
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 240, Some(overlay))).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let print_orders: Vec<f64> = told(&log, "arbiter").into_iter().filter(|order| order.0 == "P1:fuel_print").map(|o| o.1).collect();
    let [(_, done_s)] = told(&log, "mission_done")[..] else { panic!("{:?}", named(&log, "goal_error")) };
    let collected = game.printer.borrow().collected.clone();
    // One start, one refused collect, then nothing while the mission flies and while only 10 m3 are free, then one collect.
    assert_eq!((print_orders.len(), game.calls["collect_output"], collected.len()), (3, 2, 1), "{print_orders:?}, {collected:?}");
    assert!((200.0..216.0).contains(&collected[0]), "collected at {collected:?}");
    // Five flights (~125 s) plus start + one refused collect (~22 s) finish well before 175 s with no pauses in between.
    assert!(done_s < 175.0, "mission paused: done at {done_s} s, print orders {print_orders:?}");

    // A finished refining run also waits until `list_cargo` shows enough room, not after 30 s.
    let (mut game, _) = game_at_rest();
    game.refiner = Some(Refiner { debris: 20, refuses: Some(FULL), ..Refiner::default() });
    game.mock.set_default("list_cargo", json!({
        "containers": [{"container_id": 1, "capacity": 350.0, "free": 2.0, "dedicated": false}],
        "items": [],
    }));
    let free_for_refine: Change = |game| {
        game.refiner.as_mut().unwrap().refuses = None;
        game.mock.set_default("list_cargo", json!({
            "containers": [{"container_id": 1, "capacity": 350.0, "free": 14.3, "dedicated": false}],
            "items": [],
        }));
    };
    game.later = vec![(110.0, free_for_refine)];
    let (_, _) = watch_game(&mut game, "refine_full_hold", 150, Some(ROUNDS)).await;
    let refiner = game.refiner.as_ref().unwrap();
    let collects: Vec<f64> = refiner.orders.iter().filter(|order| order.2 == 0).map(|order| order.0).collect();
    assert_eq!((refiner.made, collects.len()), (2, 2), "{:?}", refiner.orders);
    assert!((110.0..126.0).contains(&collects[1]), "{collects:?}");
}

#[tokio::test(start_paused = true)]
async fn power_that_another_program_cuts_comes_back_soon_each_time() {
    let (mut game, _) = game_at_rest();
    let cut: Change = |game| game.is_dark = true;
    game.later = vec![(5.0, cut), (40.0, cut)];
    let (_, log) = watch_game(&mut game, "cut_power", 60, None).await;
    let ordered_s: Vec<f64> = told(&log, "arbiter").iter().map(|order| order.1).collect();
    let soon = [5.0, 40.0].iter().zip(&ordered_s).all(|(cut_s, at)| (*cut_s..cut_s + 7.0).contains(at));
    assert!(soon && ordered_s.len() == 2, "{:?}", told(&log, "arbiter"));
}

/// Waits for fuel with the power off.
const DARK_WAIT: &str = r#"[{"do": "wait", "seconds": 172800, "reason": "fuel", "until": "fuel_arrives", "power_off": true}]"#;

#[tokio::test(start_paused = true)]
async fn power_that_a_mission_wants_off_stays_off_also_over_a_restart_until_the_mission_is_gone() {
    let (dir, (mut game, _)) = (temp_dir("rests_dark"), game_at_rest());
    // So little that the daemon would not bring back power that went off by itself.
    game.fuel_kg = 4.9;
    put_on_stack(&dir, DARK_WAIT);
    for session in 1..=2 {
        let (state, log) = Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap();
        assert!(game.is_dark && state.power_off, "session {session}");
        assert_eq!(game.calls["set_ship_power"], 1, "session {session}: {:?}", told(&log, "arbiter"));
        // Each session tells it, for a log that has begun anew.
        assert_eq!(named(&log, "power_off"), vec![json!({"on_purpose": true}); session]);
    }
    put_all_on_stack::<&str>(&dir, &[]);
    let (state, log) = Box::pin(watch_session(&mut game, &dir, 20, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(!game.is_dark && !state.power_off, "{:?}", told(&log, "arbiter"));
    assert_eq!(named(&log, "power_off").last(), Some(&json!({"on_purpose": false})));
}

#[tokio::test(start_paused = true)]
async fn a_mission_that_flies_has_the_power_back_first() {
    // The flight comes after the wait, or is a mission of its own beside it. One that has to Leap is checked for its Leap
    // and its charge before it begins, and the ship shows neither without power.
    let wait = json!({"do": "wait", "seconds": 20, "reason": "fuel", "until": "fuel_arrives", "power_off": true});
    let leap = json!({"do": "flight", "to": "point", "point": [521_505.0, 0.0, 0.0], "leap": true});
    for (tag, flight, leaps) in [("flies", flight_for(25.0), false), ("leaps", leap, true)] {
        let (mut game, _) = game_at_rest();
        let mission = json!([wait, flight]).to_string();
        let (_, log) = watch_game(&mut game, &format!("dark_then_{tag}"), 90, Some(&mission)).await;
        let orders: Vec<String> = told(&log, "arbiter").into_iter().map(|order| order.0).collect();
        assert_eq!(orders, ["P1:power", "P1:power", "flight"], "{tag}: {:?}", named(&log, "goal_failed"));
        assert_eq!((named(&log, "mission_done").len(), game.is_dark), (1, false), "{tag}");
        assert_eq!(!game.engaged.is_empty(), leaps, "{tag}");

        let (dir, (mut game, _)) = (temp_dir(&format!("dark_beside_{tag}")), game_at_rest());
        put_on_stack(&dir, DARK_WAIT);
        let (stack, flight) = (dir.clone(), json!([flight]).to_string());
        let both = move || put_all_on_stack(&stack, &[("trip", flight.as_str()), ("flight", DARK_WAIT)]);
        game.then = Some((20.0, Box::new(both)));
        let (_, log) = Box::pin(watch_session(&mut game, &dir, 90, None)).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let orders: Vec<String> = told(&log, "arbiter").into_iter().map(|order| order.0).collect();
        assert_eq!(orders, ["P1:power", "P1:power", "trip", "P1:power"], "{tag}: {:?}", named(&log, "goal_failed"));
        assert!(game.is_dark, "{tag}: it rests without power again after the flight");
    }
}

#[tokio::test(start_paused = true)]
async fn a_ship_with_no_capacitor_has_its_next_mission_go_on_after_a_rest_without_power() {
    let dir = temp_dir("dark_no_capacitor");
    let wait = json!([{"do": "wait", "seconds": 20, "reason": "fuel", "until": "fuel_arrives", "power_off": true}]);
    let (wait, flight) = (wait.to_string(), json!([flight_for(25.0)]).to_string());
    put_all_on_stack(&dir, &[("rest", wait.as_str())]);
    let (mut game, _) = game_at_rest();
    (game.capacitor_mj, game.capacitor_capacity_mj) = (0.0, 0.0);
    // Nor does any module show as online, so only the generator tells that the power is back.
    for command in ["list_abilities", "list_modules"] {
        game.mock.set_default(command, json!({"ship_powered": true, "modules": []}));
    }
    Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap();
    // The next mission comes once the rest has ended. The log holds both sessions.
    put_all_on_stack(&dir, &[("trip", flight.as_str())]);
    let (state, log) = Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let orders: Vec<String> = told(&log, "arbiter").into_iter().map(|order| order.0).collect();
    assert_eq!(orders, ["P1:power", "P1:power", "trip"], "{:?}", named(&log, "goal_failed"));
    assert!(!game.is_dark && !state.power_off);
}

#[tokio::test(start_paused = true)]
async fn a_ship_in_sunlight_flies_into_shade_before_it_rests_without_power() {
    let dir = temp_dir("dark_in_shade");
    let fails = r#"[{"do": "call", "command": "jump", "arguments": {}}]"#;
    put_all_on_stack(&dir, &[("fails", fails), ("waits", DARK_WAIT)]);
    let mut game = game_in_sunlight(777.0);
    game.gate = Some(([0.0; 3], 18_000.0));
    // Later the resting ship loses its shade.
    let loses_it: Change = |game| {
        assert!(game.is_dark && game.shaded(), "at {:?}", game.position);
        game.position[1] += 1_000.0;
    };
    game.later = vec![(200.0, loses_it)];
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 300, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let mut orders: Vec<String> = told(&log, "arbiter").into_iter().map(|order| order.0).collect();
    orders.dedup();
    assert!(game.time_s > 200.0 && game.is_dark && game.shaded(), "at {:?}: {orders:?}", game.position);
    orders.truncate(3);
    assert_eq!(orders, ["fails", "P1:park", "P1:power"], "{:?}", told(&log, "arbiter"));
}

#[tokio::test(start_paused = true)]
async fn what_a_mission_requires_is_checked_with_the_power_on_before_it_waits_without() {
    let (dir, (mut game, _)) = (temp_dir("dark_requires"), game_at_rest());
    game.fuel_kg = 900.0;
    put_on_stack(&dir, DARK_WAIT);
    let steps: Value = serde_json::from_str(DARK_WAIT).unwrap();
    let requires = json!({"format": 1, "requires": {"min_fuel": 100.0}, "steps": steps}).to_string();
    let stack = dir.clone();
    game.then = Some((20.0, Box::new(move || put_all_on_stack(&stack, &[("requires", requires.as_str())]))));
    let (state, log) = Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let orders: Vec<String> = told(&log, "arbiter").into_iter().map(|order| order.0).collect();
    assert_eq!(orders, ["P1:power"; 3], "off, on for the check, and off again");
    let [goal] = &state.goals[..] else { panic!("{:?}", named(&log, "goal_failed")) };
    assert!(goal.id == "requires" && goal.requires.is_empty() && game.is_dark);
}

#[tokio::test(start_paused = true)]
async fn a_trip_after_a_wait_without_power_has_its_fuel_printed_once_the_wait_ends() {
    let (dir, (mut game, _)) = (temp_dir("dark_then_prints"), game_at_rest());
    let overlay = dir.join("overlay.toml");
    let policy = "home_system_id = 30000009\nreturn_casts_from_away = 1\nper_cast_fuel_kg = 170.0\n";
    std::fs::write(&overlay, format!("[fuel]\n{policy}")).unwrap();
    game.fit_cast_gear();
    // Enough to rest with, but not for a cast, the way home and the reserve (540 kg).
    game.fuel_kg = 450.0;
    {
        let mut printer = game.printer.borrow_mut();
        (printer.job_s, printer.is_for_emergencies) = (Some(5.0), true);
        printer.stock = Some(FuelStock { oxidiser: 45.0, organics_kg: 600.0, ..FuelStock::default() });
    }
    let wait = json!({"do": "wait", "seconds": 20, "reason": "fuel", "until": "fuel_arrives", "power_off": true});
    let cast = json!({"do": "cast", "point": [82e9, 0.0, 0.0], "refuel": false});
    put_on_stack(&dir, &json!([wait, cast]).to_string());
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 200, Some(overlay))).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let mut orders: Vec<String> = told(&log, "arbiter").into_iter().map(|order| order.0).collect();
    orders.dedup();
    orders.truncate(4);
    assert_eq!(orders, ["P1:power", "P1:fuel_print", "P1:fuel_guard", "flight"], "{:?}", told(&log, "arbiter"));
    assert_eq!((game.casts.len(), game.is_dark), (1, false), "{:?}", named(&log, "goal_failed"));
}

#[tokio::test(start_paused = true)]
async fn a_ship_that_rests_without_power_leaves_a_stronger_one_on_sight() {
    let beside = temp_dir("dark_odds");
    let (policy, overlay) = (beside.join("policy.json"), beside.join("overlay.toml"));
    let mut odds: Value = serde_json::from_str(&fight_policy(0.05, 3_600)).unwrap();
    odds["us_hull_hp"] = json!(2_100.0);
    odds["ships"] = json!({"Hammer": {"pilot": "Raider", "loss_as_flown": 0.4}});
    std::fs::write(&policy, odds.to_string()).unwrap();
    std::fs::write(&overlay, format!("duel_policy_path = {policy:?}\n")).unwrap();
    let mut game = LeapGame::new([501_505.0, 0.0, 0.0], [0.0; 3], 0.0);
    game.fit_cast_gear();
    // Raider only comes into view, and attacks nobody.
    let comes: Change = |game| {
        assert!(game.is_dark, "it does not rest without power");
        game.players = vec![("Raider", add(game.position, [0.0, 0.0, 900_000.0]), [0.0; 3])];
    };
    (game.called, game.later) = (vec![("Raider", "Hammer")], vec![(20.0, comes)]);
    let (_, log) = watch_game_with(&mut game, "dark_stronger", 75, Some(DARK_WAIT), Some(overlay)).await;
    let _ = std::fs::remove_dir_all(&beside);
    let orders = told(&log, "arbiter");
    let escape = orders.iter().find(|order| order.0.starts_with("P0:"));
    assert!(escape.is_some_and(|order| order.0 == "P0:power" && order.1 < 25.0), "{orders:?}");
    assert_eq!(game.casts.len(), 1, "{orders:?}");
}

#[tokio::test(start_paused = true)]
async fn a_ship_that_rests_without_power_has_it_back_before_it_flees() {
    let mut game = LeapGame::new([501_505.0, 0.0, 0.0], [0.0; 3], 0.0);
    game.fit_cast_gear();
    let attacks: Change = |game| {
        assert!(game.is_dark, "it does not rest without power");
        game.players = vec![("Raider", add(game.position, [0.0, 0.0, 30_000.0]), [0.0; 3])];
        game.attackers = vec!["Raider"];
    };
    game.later = vec![(20.0, attacks)];
    let (_, log) = watch_game(&mut game, "dark_attacked", 60, Some(DARK_WAIT)).await;
    let orders = told(&log, "arbiter");
    let escape: Vec<&(String, f64)> = orders.iter().filter(|order| order.0.starts_with("P0:")).collect();
    assert!(escape.len() > 1 && escape[0].0 == "P0:power" && escape[0].1 < 25.0, "{orders:?}");
    let left_s = game.flown_from.first().map_or(game.set_out_s, |flight| flight.0);
    assert!((20.0..35.0).contains(&left_s), "{left_s} s: {orders:?}");
}

/// As when the generator is offline: the game gives the ship no power, so it can neither fly nor cast away.
#[tokio::test(start_paused = true)]
async fn a_ship_that_gets_no_power_leaves_the_lease_free_in_danger_and_flees_once_it_has_some() {
    let mut game = game_in_sunlight(77.7);
    game.fit_cast_gear();
    let attacks: Change = |game| {
        game.players = vec![("Raider", add(game.position, [0.0, 0.0, 30_000.0]), [0.0; 3])];
        game.attackers = vec!["Raider"];
    };
    (game.is_dark, game.refuses) = (true, &["set_ship_power"]);
    game.later = vec![(10.0, attacks), (90.0, |game| game.refuses = &[])];
    let (_, log) = watch_game(&mut game, "no_power", 110, None).await;
    let [danger] = &escapes(&log)[..] else { panic!("{:?}", escapes(&log)) };
    let orders = told(&log, "arbiter");
    let asked: Vec<f64> = orders.iter().filter(|order| order.0 == "P0:power").map(|order| order.1).collect();
    let gaps: Vec<f64> = asked.windows(2).map(|two| two[1] - two[0]).collect();
    assert!(danger.start < 15.0 && gaps.iter().all(|gap| *gap < 6.5) && asked.len() < 25, "{danger:?}, {asked:?}");
    let in_the_dark = game.leases.as_chunks::<2>().0.iter().filter(|held| held[0].0 < 90.0);
    let held_s: f64 = in_the_dark.map(|held| held[1].0 - held[0].0).sum();
    assert!(held_s < 25.0, "{held_s} s: {:?}", game.leases);
    let left_s = game.flown_from.first().map_or(game.set_out_s, |flight| flight.0);
    assert!((90.0..100.0).contains(&left_s) && game.refused_flights <= 1, "{left_s} s, {}", game.refused_flights);
}

#[tokio::test(start_paused = true)]
async fn a_cast_behind_the_shield_fails_once_and_tells_why() {
    let (mut game, _) = game_at_rest();
    game.fit_cast_gear();
    game.shield = Some(Shield::up());
    let cast = r#"[{"do": "cast", "point": [82e9, 0.0, 0.0], "refuel": false}]"#;
    let (_, log) = watch_game(&mut game, "cast_shielded", 60, Some(cast)).await;
    let [failed] = &named(&log, "goal_failed")[..] else { panic!("{log:#?}") };
    let why = failed["error"].as_str().unwrap();
    assert!(game.calls["cast_plot"] == 1 && why.contains("a `shield down` step lowers it"), "{failed}");
}

#[tokio::test(start_paused = true)]
async fn a_mission_lowers_the_shield_for_its_cast_and_raises_it_again_at_the_other_end() {
    let (mut game, _) = game_at_rest();
    game.fit_cast_gear();
    game.shield = Some(Shield::up());
    let there = json!({"do": "cast", "point": [82e9, 0.0, 0.0], "refuel": false});
    let trip = json!([{"do": "shield", "up": false}, there, {"do": "shield", "up": true}]).to_string();
    let (_, log) = watch_game(&mut game, "shield_trip", 200, Some(&trip)).await;
    let done_records = named(&log, "mission_done");
    let done = told(&log, "mission_done");
    let [(_, done_s)] = done[..] else { panic!("{:?}", named(&log, "goal_error")) };
    assert!(game.casts.len() == 1 && game.is_shielded(), "done at {done_s} s, cast to {:?}", game.casts);
    // The trailing shield raise hands off to the daemon during cooldown so the mission finishes right
    // after the cast lands, and the daemon raises the shield as soon as cooldown expires.
    assert!(
        done_s < 60.0 && done_records[0]["shield_pending_raise"] == true,
        "done at {done_s} s: {:?}",
        done_records
    );
    assert!(
        game.leases
            .last()
            .is_some_and(|(at_s, is_held)| !is_held && (78.0..88.0).contains(at_s)),
        "leases: {:?}",
        game.leases
    );
}

#[tokio::test(start_paused = true)]
async fn the_shield_comes_down_for_a_mission_once_nobody_around_could_harm_the_ship() {
    // They are there from the start and leave after 40 s.
    let far: Change = |game| game.players = vec![("Raider", add(game.position, [0.0, 0.0, 900_000.0]), [0.0; 3])];
    let locks: Change = |game| {
        game.players = vec![("Raider", add(game.position, [0.0, 0.0, 60_000.0]), [0.0; 3])];
        game.attackers = vec!["Raider"];
    };
    let close: Change = |game| {
        let beside = add(game.position, [0.0, 0.0, 5_000.0]);
        game.players = ["Raider", "Second", "Third"].map(|name| (name, beside, [0.0; 3])).into();
    };
    let weak: Change = |game| {
        game.raiders = vec![("Frail Mycena", add(game.position, [0.0, 0.0, 9_000.0]), [0.0; 3])];
        game.attackers = vec!["Frail Mycena"];
    };
    let strong: Change = |game| game.raiders = vec![("Shambler", game.position, [0.0; 3]); 12];
    let gone: Change = |game| {
        (game.players, game.raiders, game.attackers) = Default::default();
    };
    let mut odds: Value = serde_json::from_str(&fight_policy(0.05, 3_600)).unwrap();
    odds["us_hull_hp"] = json!(2_100.0);
    odds["ships"] = json!({"Hammer": {"pilot": "Raider", "loss_as_flown": 0.4}, "Feather": {"loss_as_flown": 0.02}});
    for (tag, ship, comes, why) in [
        ("shield_weaker", "Feather", far, None),
        ("shield_stronger", "Hammer", far, Some("would win a fight against the ship")),
        ("shield_locked", "Feather", locks, Some("Raider attacks or locks the ship")),
        ("shield_players", "Feather", close, Some("the ship could not leave for 11.1 s")),
        ("shield_weak_raider", "Feather", weak, None),
        ("shield_raiders", "Feather", strong, Some("the raiders in view could do the ship great harm")),
    ] {
        let (mut game, _) = game_at_rest();
        (game.shield, game.called) = (Some(Shield::up()), vec![("Raider", ship)]);
        game.later = vec![(0.0, comes), (40.0, gone)];
        let lowers = json!([{"do": "shield", "up": false}]).to_string();
        let log = watch_by_policy(&mut game, tag, "defend", &odds.to_string(), 80, Some(&lowers)).await;
        let held: Vec<Value> = named(&log, "held").iter().flat_map(|held| held["goals"].as_array().unwrap().clone()).collect();
        let done = told(&log, "mission_done");
        let [(_, done_s)] = done[..] else { panic!("{tag}: {held:?}, {:?}", named(&log, "goal_error")) };
        let begins_s = if why.is_some() { 40.0 } else { 0.0 };
        assert!((begins_s + 11.0..begins_s + 16.0).contains(&done_s), "{tag}: down at {done_s} s, {held:?}");
        let is_told = |why| held.iter().any(|held| held.as_str().unwrap().contains(why));
        assert!(why.is_none_or(is_told) && held.is_empty() == why.is_none(), "{tag}: {held:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_shield_step_already_in_requested_state_completes_without_blocking_on_lowering_danger() {
    let close: Change = |game| {
        let beside = add(game.position, [0.0, 0.0, 22_000.0]);
        game.players = ["Raider", "Second", "Third"]
            .map(|name| (name, beside, [10.0, 0.0, 0.0]))
            .into();
    };
    let gone: Change = |game| {
        game.players.clear();
    };
    let mut odds: Value = serde_json::from_str(&fight_policy(0.05, 3_600)).unwrap();
    odds["us_hull_hp"] = json!(2_100.0);
    odds["ships"] = json!({"Feather": {"loss_as_flown": 0.02}});

    // 1. Shield already down with nearby armed ships that would exceed max_death_chance during an
    //    11.1 s drop -> Step::Shield { up: false } completes immediately without blocking.
    {
        let (mut game, _) = game_at_rest();
        (game.shield, game.called) = (Some(Shield::down()), vec![("Raider", "Feather")]);
        game.later = vec![(0.0, close)];
        let lowers = json!([{"do": "shield", "up": false}]).to_string();
        let log = watch_by_policy(&mut game, "shield_already_down", "defend", &odds.to_string(), 30, Some(&lowers)).await;
        let held: Vec<Value> = named(&log, "held")
            .iter()
            .flat_map(|h| h["goals"].as_array().unwrap().clone())
            .collect();
        let done = told(&log, "mission_done");
        let [(_, done_s)] = done[..] else {
            let names: Vec<_> = log.iter().filter_map(|r| r["name"].as_str()).collect();
            panic!("already-down shield must finish at once: held={held:?}, errs={:?}, log={names:?}", named(&log, "goal_error"));
        };
        assert!(done_s < 5.0, "expected immediate completion, took {done_s} s (held={held:?})");
        assert!(held.is_empty(), "already-down shield must not be held by lowering danger: {held:?}");
        assert_eq!(game.calls.get("deactivate_module").copied().unwrap_or(0), 0);
    }

    // 2. Shield actually up under the same threat -> lowering-danger check still holds it up until
    //    the threat leaves at 40 s.
    {
        let (mut game, _) = game_at_rest();
        (game.shield, game.called) = (Some(Shield::up()), vec![("Raider", "Feather")]);
        game.later = vec![(0.0, close), (40.0, gone)];
        let lowers = json!([{"do": "shield", "up": false}]).to_string();
        let log = watch_by_policy(&mut game, "shield_up_still_held", "defend", &odds.to_string(), 80, Some(&lowers)).await;
        let held: Vec<Value> = named(&log, "held")
            .iter()
            .flat_map(|h| h["goals"].as_array().unwrap().clone())
            .collect();
        let done = told(&log, "mission_done");
        let [(_, done_s)] = done[..] else {
            panic!("raised shield should finish once threat leaves: held={held:?}");
        };
        assert!((51.0..56.0).contains(&done_s), "expected hold until 40 s + 11.1 s drop, got {done_s} s");
        assert!(
            held.iter().any(|h| h.as_str().is_some_and(|s| s.contains("the ship could not leave for 11.1 s"))),
            "expected lowering-danger hold when shield is up: {held:?}"
        );
    }

    // 3. Shield already up -> Step::Shield { up: true } also completes immediately with 0 calls.
    {
        let (mut game, _) = game_at_rest();
        (game.shield, game.called) = (Some(Shield::up()), vec![("Raider", "Feather")]);
        game.later = vec![(0.0, close)];
        let raises = json!([{"do": "shield", "up": true}]).to_string();
        let log = watch_by_policy(&mut game, "shield_already_up", "defend", &odds.to_string(), 30, Some(&raises)).await;
        let done = told(&log, "mission_done");
        let [(_, done_s)] = done[..] else {
            panic!("already-up shield must finish at once: errs={:?}", named(&log, "goal_error"));
        };
        assert!(done_s < 5.0, "expected immediate completion, took {done_s} s");
        assert_eq!(game.calls.get("activate_module").copied().unwrap_or(0), 0);
    }

    // 4. Genuine safety_intervention hold with shield up and nearby armed threat across more than
    //    3 Timer 1 check-ins must report wait_reason="safety_intervention" without tripping stuck,
    //    and complete cleanly once the threat leaves (whereas an unblocked stalled step still trips stuck).
    {
        let (mut game, _) = game_at_rest();
        (game.shield, game.called) = (Some(Shield::up()), vec![("Raider", "Feather")]);
        game.later = vec![(0.0, close), (55.0, gone)];
        let lowers = json!({
            "format": 1,
            "name": "Leave Home Held",
            "check_in_every_s": 10.0,
            "stuck_after_check_ins": 3,
            "steps": [{"do": "shield", "up": false}]
        })
        .to_string();
        let log = watch_by_policy(
            &mut game,
            "shield_safety_hold_not_stuck",
            "defend",
            &odds.to_string(),
            90,
            Some(&lowers),
        )
        .await;
        let check_ins = named(&log, "mission_check_in");
        let safety_check_ins: Vec<&Value> = check_ins
            .iter()
            .filter(|c| c["wait_reason"] == "safety_intervention")
            .collect();
        assert!(
            safety_check_ins.len() >= 4,
            "expected >=4 safety_intervention check-ins across 55 s hold, got {check_ins:?}"
        );
        assert!(
            safety_check_ins.iter().all(|c| c["flat_check_ins"] == 0 && c.get("stuck").is_none()),
            "safety_intervention check-ins must not increment flat_check_ins or trip stuck: {safety_check_ins:?}"
        );
        assert!(
            named(&log, "goal_failed").is_empty(),
            "genuine safety_intervention hold must not fail as stuck: {:?}",
            named(&log, "goal_failed")
        );
        let done = told(&log, "mission_done");
        let [(_, done_s)] = done[..] else {
            panic!("mission should finish cleanly once threat leaves at 55 s: {check_ins:?}");
        };
        assert!((66.0..74.0).contains(&done_s), "expected finish after 55 s hold + 11.1 s drop, got {done_s} s");
    }
}

#[tokio::test(start_paused = true)]
async fn daemon_never_shields_when_idle_and_missions_control_their_own_shield() {
    // 1. Idle ship (even when a legacy overlay still sets deprecated `shield_at_rest = true`):
    //    the daemon never raises the shield on its own.
    for (tag, overlay_toml) in [("idle_default", ""), ("idle_legacy_overlay", "shield_at_rest = true\n")] {
        let (mut game, _) = game_at_rest();
        game.shield = Some(Shield::down());
        let dir = temp_dir(tag);
        let overlay_path = dir.join("overlay.toml");
        std::fs::write(&overlay_path, overlay_toml).unwrap();
        let (_, _) = Box::pin(watch_session(&mut game, &dir, 25, Some(overlay_path))).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(!game.is_shielded(), "{tag}: daemon must not raise shield when idle");
        assert_eq!(game.calls.get("activate_module").copied().unwrap_or(0), 0, "{tag}");
    }

    // 2. Mission that says nothing about its shield ends with no shield order from gmind.
    {
        let (mut game, there) = game_at_rest();
        game.shield = Some(Shield::down());
        let dir = temp_dir("mission_no_shield_end");
        let overlay_path = dir.join("overlay.toml");
        std::fs::write(&overlay_path, "shield_at_rest = true\n").unwrap();
        put_on_stack(&dir, &json!([{"do": "flight", "to": "point", "point": there, "gap": 100}]).to_string());
        let (_, log) = Box::pin(watch_session(&mut game, &dir, 60, Some(overlay_path))).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(named(&log, "mission_done").len(), 1);
        assert!(!game.is_shielded(), "mission without shield step must end with shield down");
        assert_eq!(game.calls.get("activate_module").copied().unwrap_or(0), 0);
    }

    // 3. Mission that asks for the shield at its end gets it raised.
    {
        let (mut game, there) = game_at_rest();
        game.shield = Some(Shield::down());
        let dir = temp_dir("mission_explicit_shield_end");
        put_on_stack(
            &dir,
            &json!([
                {"do": "flight", "to": "point", "point": there, "gap": 100},
                {"do": "shield", "up": true}
            ])
            .to_string(),
        );
        let (_, log) = Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(named(&log, "mission_done").len(), 1);
        assert!(game.is_shielded(), "mission with trailing shield up step must raise the shield");
    }
}

#[tokio::test(start_paused = true)]
async fn trailing_shield_up_on_cooldown_hands_off_to_daemon_and_middle_shield_up_waits() {
    // 1. Trailing `shield up` while on cooldown finishes immediately with shield_pending_raise: true,
    //    then the daemon raises the shield automatically once cooldown ends.
    let (mut game, _) = game_at_rest();
    game.shield = Some(Shield::up());
    let mission = json!([{"do": "shield", "up": false}, {"do": "shield", "up": true}]).to_string();
    let (_, log) = watch_game(&mut game, "trailing_shield_handoff", 100, Some(&mission)).await;
    let done_events = named(&log, "mission_done");
    assert_eq!(done_events.len(), 1, "expected mission_done: {done_events:?}");
    assert_eq!(
        done_events[0]["shield_pending_raise"], true,
        "mission_done must report shield_pending_raise: true: {done_events:?}"
    );
    let [(_, done_s)] = told(&log, "mission_done")[..] else { panic!("expected mission_done timing") };
    assert!(
        done_s < 30.0,
        "trailing shield up must not block mission for the ~66 s cooldown, finished at {done_s} s"
    );
    assert!(
        game.is_shielded(),
        "daemon must raise the pending shield once cooldown expires"
    );

    // 2. When a new mission arrives during cooldown, the pending shield raise is cancelled and the
    //    new mission starts without raising/lowering the shield.
    let (mut game, there) = game_at_rest();
    game.shield = Some(Shield::up());
    let dir = temp_dir("trailing_shield_cancelled_by_next");
    put_on_stack(
        &dir,
        &json!([{"do": "shield", "up": false}, {"do": "shield", "up": true}]).to_string(),
    );
    let stack_dir = dir.clone();
    let second = json!([{"do": "flight", "to": "point", "point": there, "gap": 100}]).to_string();
    game.then = Some((25.0, Box::new(move || put_all_on_stack(&stack_dir, &[("next_flight", &second)]))));
    let (_, log2) = Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let done2 = named(&log2, "mission_done");
    assert_eq!(done2.len(), 2, "expected both missions to complete: {done2:?}");
    assert_eq!(done2[0]["shield_pending_raise"], true);
    assert_eq!(
        game.calls.get("activate_module").copied().unwrap_or(0),
        0,
        "pending shield raise must be dropped when a new mission starts during cooldown"
    );

    // 3. `shield up` in the MIDDLE of a mission (not last step) still waits out the cooldown before
    //    advancing to the following step.
    let (mut game, _) = game_at_rest();
    game.shield = Some(Shield::up());
    let mid_mission = json!([
        {"do": "shield", "up": false},
        {"do": "shield", "up": true},
        {"do": "inspect", "command": "get_vitals"}
    ])
    .to_string();
    let (_, log3) = watch_game(&mut game, "middle_shield_waits_cooldown", 120, Some(&mid_mission)).await;
    let done3 = named(&log3, "mission_done");
    assert_eq!(done3.len(), 1, "expected middle-shield mission_done: {done3:?}");
    assert!(
        done3[0].get("shield_pending_raise").is_none(),
        "middle shield up must wait out cooldown, not hand off: {done3:?}"
    );
    let [(_, done3_s)] = told(&log3, "mission_done")[..] else { panic!("expected mission_done timing") };
    assert!(
        done3_s >= 65.0,
        "middle shield up must wait out the ~66 s cooldown before inspect, finished at {done3_s} s"
    );
    assert!(game.is_shielded(), "shield must be up after middle shield step");
}

#[tokio::test(start_paused = true)]
async fn a_mission_is_not_done_while_the_shield_that_it_raised_was_stopped_by_the_game() {
    let stops: Change = |game| game.stop_shield();
    let stops_for_good: Change = |game| {
        game.stop_shield();
        game.refuses = &["activate_module"];
    };
    let shield = json!({"do": "shield", "up": true});
    let switch = json!({"do": "set_module_online", "module": "Leap", "online": true});
    let wait = json!({"do": "wait", "seconds": 10});
    // The module is switched within the first 2 s or so, and the game stops the shield some 5 s after that.
    for (tag, steps, change, comes_up) in [
        ("shield_stopped_before_its_step", json!([switch, wait, shield]), stops, true),
        ("shield_stopped_after_its_step", json!([switch, shield]), stops, true),
        ("shield_stopped_after_a_switch", json!([shield, switch]), stops, true),
        ("shield_stopped_for_good", json!([switch, shield]), stops_for_good, false),
    ] {
        let (mut game, _) = game_at_rest();
        game.shield = Some(Shield::up());
        game.mock.set_default("set_module_online", json!({"ok": true}));
        game.later = vec![(7.0, change)];
        let (_, log) = watch_game(&mut game, tag, 120, Some(&steps.to_string())).await;
        let dropped = named(&log, "shield_dropped");
        assert_eq!(dropped.len(), 1, "{tag}: {dropped:?}");
        assert_eq!(
            dropped[0]["text"], "Activation stopped - Insufficient PowerGrid: Displacement Shield",
            "{tag}"
        );
        assert_eq!(game.is_shielded(), comes_up, "{tag}");
        let (done, failed) = (told(&log, "mission_done"), named(&log, "goal_failed"));
        if comes_up {
            // It can go up again 66 s after it was stopped.
            let [(_, done_s)] = done[..] else { panic!("{tag}: {done:?}, {failed:?}") };
            assert!(done_s > 73.0 && failed.is_empty(), "{tag}: done at {done_s} s, {failed:?}");
            assert_eq!(game.calls["activate_module"], 1, "{tag}");
        } else {
            assert!(done.is_empty() && failed.len() == 1, "{tag}: {done:?}, {failed:?}");
            assert!(failed[0]["error"].as_str().unwrap().contains("No generator"), "{tag}: {failed:?}");
        }
    }
}

#[tokio::test(start_paused = true)]
async fn a_mission_does_not_raise_the_shield_again_that_another_one_has_lowered() {
    let (mut game, _) = game_at_rest();
    game.shield = Some(Shield::up());
    game.printer.borrow_mut().job_s = Some(40.0);
    // The first mission leaves the ship to the second while it prints, which ends in the middle of the flight.
    let mut stays: Vec<Value> = serde_json::from_str(&prints(1)).unwrap();
    stays.insert(0, json!({"do": "shield", "up": true}));
    let leaves = json!([{"do": "shield", "up": false}, flight_for(60.0)]).to_string();
    let dir = temp_dir("shield_lowered_by_another");
    put_all_on_stack(&dir, &[("stays", json!(stays).to_string()), ("leaves", leaves)]);
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 140, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(game.printer.borrow().collected.len(), 1);
    assert!(named(&log, "goal_error").is_empty(), "{:?}", named(&log, "goal_error"));
    assert_eq!(named(&log, "mission_done").len(), 2);
    assert!(!game.is_shielded(), "the shield was raised again");
}

#[tokio::test(start_paused = true)]
async fn a_round_repairs_the_hull_under_fire_on_its_way() {
    let here = [500_000.0, 0.0, 0.0];
    let at = |km: f64| add(here, [0.0, 0.0, 1_000.0 * km]);
    let mut game = LeapGame::new(here, at(1.0), 0.0);
    (game.sunny_k, game.repair_unit, game.ship.hull_damage) = (200.0, Some(RepairUnit::default()), 600.0);
    // Wrecks lie beyond 50 km of the weak Frail Mycenas so the round flies to them while taking hits on its way.
    game.wrecks = [("first", 55.0), ("beside", 58.0), ("farther", 90.0)]
        .map(|(id, km)| (id, "Spawn Container", at(km)))
        .into();
    game.later = vec![(1.0, |game| game.raiders = vec![("Frail Mycena", game.position, [0.0; 3]); 4])];
    game.hits = (1..15).map(|n| (3.0 * f64::from(n), 26.0)).collect();
    let round = r#"[{"do": "wreck_round", "lookouts": [], "refuel": false}]"#;
    let (_, log) = watch_game(&mut game, "worn_round", 100, Some(round)).await;
    let ends_s = told(&log, "mission_done")[0].1;
    let on_the_way = repairs(&game).iter().filter(|at| (2.0..ends_s).contains(*at)).count();
    assert!(game.looted.len() == 3 && on_the_way >= 2, "{:?} looted until {ends_s} s, {:?}", game.looted, repairs(&game));
}

/// With 1,600 hull points left, four Wrights would destroy the ship with a chance of 52%, and hardly ever when a run of
/// the unit gives points back meanwhile. A Leap would leave it longer in their reach. A `wreck_round` without `clear`
/// skips feral-guarded wrecks regardless of a repair unit.
#[tokio::test(start_paused = true)]
async fn a_ship_with_a_repair_unit_stays_beside_raiders_who_could_destroy_one_without() {
    let here = [500_000.0, 0.0, 0.0];
    for (step, casts_away, loots_with_unit) in [("loot_nearby", 1, 1), ("wreck_round", 0, 0)] {
        for has_unit in [true, false] {
            let tag = format!("{step}_{has_unit}");
            // Out of reach, so that the ship has to fly there.
            let wreck = add(here, [0.0, 0.0, 3_300.0]);
            let mut game = LeapGame::new(here, wreck, 0.0);
            (game.sunny_k, game.ship.hull_damage) = (200.0, 500.0);
            game.repair_unit = has_unit.then(RepairUnit::default);
            game.fit_cast_gear();
            game.wrecks = vec![("wreck", "Wreck", wreck)];
            game.raiders = vec![("Wright", add(here, [0.0, 1_000.0, 0.0]), [0.0; 3]); 4];
            let (_, log) = watch_game(&mut game, &tag, 60, Some(&json!([{"do": step}]).to_string())).await;
            let found = (game.looted.len(), game.casts.len());
            let expected = if has_unit { (loots_with_unit, 0) } else { (0, casts_away) };
            assert_eq!(found, expected, "{tag}: {:?}", named(&log, "goal_failed"));
        }
    }
}

/// An escape keeps other orders to the ship back, but not this one, which is answered at once.
#[tokio::test(start_paused = true)]
async fn an_escape_repairs_the_hull_but_for_its_leap() {
    let fled = async |tag: &str, hits: Vec<(f64, f64)>, prepare: fn(&mut LeapGame)| {
        let (mut game, _) = game_at_rest();
        (game.repair_unit, game.hits) = (Some(RepairUnit::default()), hits);
        game.raiders = vec![("Wright", add(game.position, [0.0, -20_000.0, 0.0]), [0.0; 3]); 10];
        prepare(&mut game);
        let (_, log) = watch_game(&mut game, tag, 90, None).await;
        (game, escapes(&log).remove(0))
    };
    // The hit that hurts it comes as soon as it Leaps.
    fn hurt(game: &mut LeapGame) {
        match game.leaping() {
            true => game.ship.hull_damage += 100.0,
            false => game.later.push((game.time_s + 0.1, hurt)),
        }
    }
    let (game, _) = fled("worn_leaps", vec![(5.0, 0.4)], |game| game.later = vec![(5.0, hurt)]).await;
    assert!(repairs(&game).len() == 1 && repairs(&game)[0] > game.released[0].0, "{:?}", repairs(&game));

    // Without a Leap it is shot at until the end.
    let shots = (0..45).map(|n| (5.0 + 2.0 * f64::from(n), 20.0)).collect();
    let (game, escape) = fled("worn_flies", shots, LeapGame::strip).await;
    let meanwhile = repairs(&game).iter().filter(|at| escape.contains(at)).count();
    assert!(meanwhile > 2, "{:?} in {escape:?}", repairs(&game));
}

#[tokio::test(start_paused = true)]
async fn a_round_goes_on_where_it_was_after_players_came_by_who_did_nothing() {
    let home = [500_000.0, 0.0, 0.0];
    let (north, south) = ([128.0e9, 0.0, 0.0], [40.0e9, 0.0, 0.0]);
    let place = |km: f64| add(north, [0.0, 0.0, 1_000.0 * km]);
    let mut game = LeapGame::new(home, north, 72.0);
    game.fuel_kg = 5_000.0;
    // Wherever the ship gets away to, the way to one of the last two does not lead past the players.
    let wrecks = [("first", 100.0), ("second", 200.0), ("third", 300.0), ("fourth", -150.0)];
    game.wrecks = wrecks.map(|(id, km)| (id, "Spawn Container", place(km))).into();
    game.wrecks.push(("next", "Spawn Container", south));
    // They pass the second wreck after 120 s.
    let coming = add(place(200.0), [3_000.0, 0.0, 500.0 * 120.0]);
    game.players = ["One", "Two", "Three"].map(|name| (name, coming, [0.0, 0.0, -500.0])).into();
    let lookouts = [north, south].map(|at| json!({"point": at, "beacons": [add(at, [0.0, 90_000.0, 0.0])]}));
    let round = json!([
        {"do": "wreck_round", "refuel": false, "repeat": true, "return_to": home, "lookouts": lookouts}
    ]);
    let (_, log) = watch_game(&mut game, "came_by", 400, Some(&round.to_string())).await;
    let is_interrupted = !named(&log, "goal_error").is_empty() && !escapes(&log).is_empty();
    assert!(is_interrupted, "{:?}", named(&log, "goal_error"));
    let done = named(&log, "round_done");
    let ended = [done.len(), named(&log, "goal_failed").len(), named(&log, "lookout_left").len()];
    let went_on = game.looted.len() > 2 && game.looted.last() == Some(&"next");
    assert!(went_on && ended == [1, 0, 0], "{:?}, {ended:?}: {done:?}", game.looted);
}

/// A ship with a processor, and a round through three fields. Each has two wrecks a Leap apart, with so much Debris each.
fn round_with_debris(a_wreck: u64) -> (LeapGame, Value) {
    let home = [500_000.0, 0.0, 0.0];
    let fields = [128.0e9, 40.0e9, 200.0e9].map(|x| [x, 0.0, 0.0]);
    let mut game = LeapGame::new(home, fields[0], 72.0);
    game.fuel_kg = 5_000.0;
    let ids = [["a1", "a2"], ["b1", "b2"], ["c1", "c2"]];
    let wrecks = fields.iter().zip(ids).flat_map(|(at, ids)| {
        ids.into_iter().zip([1.0e3, 60.0e3]).map(|(id, m)| (id, "Spawn Container", add(*at, [0.0, 0.0, m])))
    });
    game.wrecks = wrecks.collect();
    game.refiner = Some(Refiner { a_wreck, ..Refiner::default() });
    let lookouts = fields.map(|at| json!({"point": at, "beacons": [add(at, [0.0, 90_000.0, 0.0])]}));
    (game, json!([{"do": "wreck_round", "refuel": false, "return_to": home, "lookouts": lookouts}]))
}

/// What a ship did whenever its processor got an order, and the runs of each job, or 0 for one taken out.
fn refined(game: &LeapGame) -> Vec<(&'static str, u64)> {
    game.refiner.as_ref().unwrap().orders.iter().map(|&(_, does, runs)| (does, runs)).collect()
}

/// Whether it was given all orders at a time when nothing hurried.
fn refined_in_peace(game: &LeapGame) -> bool {
    refined(game).iter().all(|(does, _)| ["formation", "transit", "rest"].contains(does))
}

#[tokio::test(start_paused = true)]
async fn a_round_refines_its_debris_while_casts_take_the_ship_along_and_at_rest() {
    // Two wrecks bring 28 pieces, so a job is done within the cast that it begins in. Of 120 it takes a hundred.
    for (tag, aboard, a_wreck, jobs, left) in [
        ("some_debris", 0, 14, &[2, 3, 3][..], 4),
        ("much_debris", 0, 60, &[10, 10, 10, 6], 0),
        ("debris_aboard", 57, 0, &[5], 7),
    ] {
        let (mut game, mut round) = round_with_debris(a_wreck);
        game.refiner.as_mut().unwrap().debris = aboard;
        round[0]["repeat"] = json!(true);
        let (_, log) = watch_game(&mut game, tag, 160, Some(&round.to_string())).await;
        let orders = refined(&game);
        let refiner = game.refiner.as_ref().unwrap();
        assert_eq!((game.looted.len(), named(&log, "round_done").len()), (6, 1), "{tag}");
        let started: Vec<u64> = orders.iter().map(|order| order.1).filter(|runs| *runs > 0).collect();
        assert_eq!((&started[..], refiner.debris, refiner.job), (jobs, left, None), "{tag}: {orders:?}");
        assert_eq!(refiner.made, jobs.iter().sum::<u64>(), "{tag}: {orders:?}");
        assert!(orders[0].0 == "formation" && refined_in_peace(&game), "{tag}: {:?}", refiner.orders);
        let at_rest = orders.iter().filter(|order| order.0 == "rest").count();
        assert_eq!(at_rest > 0, a_wreck == 60, "{tag}: {orders:?}");
        // The log says whose orders these are.
        let own = named(&log, "arbiter").iter().filter(|order| order["goal_id"] == "P1:refine").count();
        assert_eq!((own, named(&log, "craft_refused").len()), (orders.len(), 0), "{tag}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_round_refines_nothing_after_an_attack_until_a_cast_has_taken_the_ship_away() {
    let (mut game, round) = round_with_debris(14);
    watch_game(&mut game, "unharmed", 60, Some(&round.to_string())).await;
    let first_s = game.refiner.as_ref().unwrap().orders[0].0;
    let (mut game, round) = round_with_debris(14);
    // One listed in the first field beyond the 50 km stop guard radius so both wrecks are still looted while the hit counts as a raider's.
    game.raiders = vec![("Frail Mycena", add(game.wrecks[1].2, [0.0, 55_000.0, 0.0]), [0.0; 3])];
    game.hits = vec![(first_s - 40.0, 20.0)];
    let (_, log) = watch_game(&mut game, "harmed", 60, Some(&round.to_string())).await;
    assert_eq!((game.looted.len(), escapes(&log).len()), (6, 0), "{:?}", named(&log, "goal_error"));
    // The job that would have gone out as the next cast formed goes out right after its landing, while the game still has
    // the ship.
    let orders = &game.refiner.as_ref().unwrap().orders;
    assert!(orders[0].0 > first_s + 18.0 && refined_in_peace(&game), "not at {first_s} s: {orders:?}");
    let jobs: Vec<u64> = orders.iter().map(|order| order.2).filter(|runs| *runs > 0).collect();
    assert_eq!((orders[0].1, &jobs[..]), ("rest", &[2, 3, 3][..]), "{orders:?}");
}

#[tokio::test(start_paused = true)]
async fn a_ship_refines_while_it_recharges_for_a_leap_and_not_while_it_leaps() {
    let here = [500_000.0, 0.0, 0.0];
    for (capacitor_mj, jobs) in [(10.0, 1), (250.0, 0)] {
        let wreck = add(here, [0.0, 0.0, 60_000.0]);
        let mut game = LeapGame::new(here, wreck, 0.0);
        (game.capacitor_mj, game.wrecks) = (capacitor_mj, vec![("wreck", "Wreck", wreck)]);
        game.refiner = Some(Refiner { debris: 10, ..Refiner::default() });
        let steps = json!([{"do": "loot_nearby", "radius": 100_000}]);
        run(&mut game, &steps, RunOptions::default()).await.unwrap();
        let orders = refined(&game);
        assert_eq!((game.looted.len(), game.refiner.as_ref().unwrap().made), (1, jobs), "{capacitor_mj} MJ: {orders:?}");
        assert!(orders.iter().all(|order| order.0 == "flight"), "{capacitor_mj} MJ: {orders:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_ship_refines_nothing_while_it_escapes() {
    let (mut game, _) = game_at_rest();
    game.refiner = Some(Refiner { debris: 5_000, ..Refiner::default() });
    (game.hits, game.later) = (vec![(100.0, 300.0)], strong_raiders_come(99.0));
    let (_, log) = watch_game(&mut game, "refines_and_escapes", 400, Some(ROUNDS)).await;
    let (escape, orders) = (escapes(&log).remove(0), &game.refiner.as_ref().unwrap().orders);
    // The look that ends it can order the next job.
    let over_s = escape.end - 1.0;
    let [before, meanwhile, after] = [0.0..escape.start, escape.start..over_s, over_s..f64::INFINITY]
        .map(|span| orders.iter().filter(|order| span.contains(&order.0)).count());
    assert!(before > 2 && meanwhile == 0 && after > 2, "{before}, {meanwhile}, {after} of {orders:?} in {escape:?}");
}

#[tokio::test(start_paused = true)]
async fn a_run_ends_with_what_its_ship_has_refined_aboard() {
    const NO_ROOM: (&str, &str) = ("collect_output", "DestinationFull: free 2, required 14.3");
    for refuses in [None, Some(NO_ROOM)] {
        let (mut game, round) = round_with_debris(60);
        game.refiner.as_mut().unwrap().refuses = refuses;
        run(&mut game, &round, RunOptions::default()).await.unwrap();
        let refiner = game.refiner.as_ref().unwrap();
        // A job of ten runs takes longer than the cast home.
        let taken_out = refiner.orders.iter().filter(|order| order.2 == 0).count();
        let expected = if refuses.is_none() { (true, 30, 3) } else { (false, 0, 1) };
        assert_eq!((refiner.job.is_none(), refiner.made, taken_out), expected, "{:?}", refiner.orders);
        assert!(refined_in_peace(&game), "{refuses:?}: {:?}", refiner.orders);
    }
}

#[tokio::test(start_paused = true)]
async fn a_ship_that_may_not_refine_tries_it_ever_more_rarely() {
    const NOT_ALLOWED: &str = "This program is not allowed 'industry' (allowed: observe, nav, cargo, ship)";
    let (mut game, _) = game_at_rest();
    game.refiner = Some(Refiner { debris: 57, refuses: Some(("start_job", NOT_ALLOWED)), ..Refiner::default() });
    let (_, log) = watch_game(&mut game, "not_allowed", 600, Some(ROUNDS)).await;
    let tried_s: Vec<f64> = game.refiner.as_ref().unwrap().orders.iter().map(|order| order.0).collect();
    assert!((5..=6).contains(&tried_s.len()), "{tried_s:?}");
    let refused = named(&log, "craft_refused");
    assert!(refused.len() == tried_s.len() && refused[0]["error"].to_string().contains("not allowed"), "{refused:?}");
    // Others may act on the ship meanwhile.
    let held: Vec<bool> = game.leases.iter().map(|lease| lease.1).collect();
    assert_eq!((held.last(), held.len() >= 2 * tried_s.len()), (Some(&false), true), "{held:?}");
}

#[tokio::test(start_paused = true)]
async fn a_round_that_fails_in_the_sun_ends_in_shade_unless_it_has_a_way_home() {
    let here = [500_000.0, 0.0, 3_000.0];
    for (tag, home) in [("stranded", None), ("homeward", Some([500_000.0, 0.0, 9_000.0]))] {
        let mut game = LeapGame::new(here, [0.0; 3], 0.0);
        // A sun that heats the ship too little for an escape.
        (game.rock, game.sun_k, game.sunny_k) = (Some(([500_000.0, 0.0, 0.0], 1_000.0)), 350.0, 200.0);
        game.strip();
        let round = json!([{
            "do": "wreck_round", "refuel": false, "repeat": true, "return_to": home,
            "lookouts": [{"point": here, "beacons": [add(here, [0.0, 0.0, 90_000.0])]}]
        }]);
        let (state, log) = watch_game(&mut game, tag, 90, Some(&round.to_string())).await;
        let found = &named(&log, "round_done")[0]["found"];
        assert_eq!((state.goals.len(), &found["returned"]), (1, &json!(home.is_some())), "{tag}: {found}");
        assert_eq!(found["errors"].as_array().unwrap().len(), 1, "{tag}: {found}");
        let at = game.position;
        assert!(home.map_or(game.shaded(), |home| norm(sub(at, home)) < 700.0), "{tag}: at {at:?}");
        let sought_shade = named(&log, "arbiter").iter().any(|won| won["goal_id"] == "P1:park");
        assert_eq!(sought_shade, home.is_none(), "{tag}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_round_that_rests_stays_on_the_stack_when_the_ship_has_to_escape() {
    let here = [500_000.0, 0.0, 0.0];
    for (away_m, hits, modes) in [
        (0.0, vec![(60.0, 300.0)], &["Rest", "Mission", "Rest", "Escape", "Rest"][..]),
        // The first hit interrupts the round.
        (5_000.0, vec![(10.0, 300.0), (200.0, 300.0)], &["Rest", "Mission", "Escape", "Rest", "Escape", "Rest"]),
    ] {
        let mut game = LeapGame::new(here, [0.0; 3], 0.0);
        (game.wrecks, game.hits) = (vec![("first", "Spawn Container", add(here, [0.0, away_m, 0.0]))], hits);
        game.later = strong_raiders_come(9.0);
        let dir = temp_dir("rounds_escape");
        put_on_stack(&dir, ROUNDS);
        let (state, log) = Box::pin(watch_session(&mut game, &dir, 300, None)).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let entered: Vec<_> = named(&log, "mode").iter().map(|mode| mode["to"].clone()).collect();
        assert_eq!(entered, modes);
        let rounds = named(&log, "round_done");
        assert_eq!((rounds.len(), named(&log, "goal_failed").len(), state.goals.len()), (1, 0, 1), "{rounds:?}");
        assert_eq!(rounds[0]["found"]["errors"].is_array(), away_m > 0.0, "{rounds:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_round_that_repeats_does_not_take_the_ship_from_a_mission_that_waits() {
    let here = [500_000.0, 0.0, 0.0];
    let mut game = LeapGame::new(here, [0.0; 3], 0.0);
    (game.printer.borrow_mut().job_s, game.wrecks) = (Some(30.0), vec![("first", "Spawn Container", here)]);
    let print = json!({"do": "craft", "module_id": PRINTER_ID, "recipe_id": 300, "runs": 5});
    let mission = json!([print, {"do": "flight", "to": "point", "point": [503000, 0, 0], "gap": 100}]).to_string();
    let dir = temp_dir("rounds_wait");
    put_all_on_stack(&dir, &[("trip", mission.as_str()), ("rounds", ROUNDS)]);
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 120, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let order: Vec<_> = log.iter().filter_map(|r| r["name"].as_str().filter(|n| n.ends_with("_done"))).collect();
    assert_eq!(order, ["mission_done", "round_done"], "{:?}", named(&log, "arbiter"));
}

#[tokio::test(start_paused = true)]
async fn a_round_that_repeats_waits_while_the_ship_is_in_another_system() {
    let gate = [500_000.0, 0.0, 0.0];
    let mut game = LeapGame::new([520_000.0, 0.0, 0.0], gate, 0.0);
    game.gate = Some((gate, 18_200.0));
    game.wrecks = vec![("first", "Spawn Container", [520_000.0, 0.0, 300.0])];
    let dir = temp_dir("rounds_elsewhere");
    put_all_on_stack(&dir, &[("rounds", ROUNDS), ("trip", r#"[{"do": "jump", "gate_to": "SYS-B"}]"#)]);
    Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap();
    assert_eq!((&game.looted[..], game.jump_stage()), (&["first"][..], 4));
    game.pass(70.0 * 60.0).await;
    let (state, log) = Box::pin(watch_session(&mut game, &dir, 10, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!((named(&log, "round_done").len(), state.goals.len()), (1, 1), "{:?}", named(&log, "arbiter"));
}

#[tokio::test(start_paused = true)]
async fn the_daemon_casts_to_the_far_gate_of_a_jump() {
    let gate = [500_000.0, 0.0, 0.0];
    let mut game = LeapGame::new([500_000.0, 0.0, 2.0e9], gate, 140.0);
    game.gate = Some((gate, 18_200.0));
    let (_, log) = watch_game(&mut game, "far_jump", 150, Some(r#"[{"do": "jump", "gate_to": "SYS-B"}]"#)).await;
    let told = ["mission_done", "goal_failed", "goal_error"].map(|name| named(&log, name).len());
    assert_eq!((told, game.casts.len(), game.jump_stage()), ([1, 0, 0], 1, 4), "{:?}", named(&log, "arbiter"));
}

#[tokio::test(start_paused = true)]
async fn a_call_that_stays_open_is_named_and_one_without_an_answer_ends_the_session() {
    let gate = [500_000.0, 0.0, 0.0];
    let mission = r#"[{"do": "jump", "gate_to": "SYS-B"}]"#;
    for (tag, mute_s) in [("held_jump", f64::INFINITY), ("no_answer", 20.0)] {
        let mut game = LeapGame::new([520_000.0, 0.0, 0.0], gate, 0.0);
        game.gate = Some((gate, 18_200.0));
        game.gate_loads_s = [30.0].into();
        game.mute_s = mute_s;
        let dir = temp_dir(tag);
        put_on_stack(&dir, mission);
        let ended = Box::pin(watch_session(&mut game, &dir, 60, None)).await;
        let log = decisions(&dir.join("watch.ndjson"));
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(named(&log, "slow_answer")[1], json!({"calls": ["jump"], "waited_s": 4}), "{tag}");
        match ended {
            Ok(_) => assert_eq!((tag, named(&log, "mission_done").len()), ("held_jump", 1)),
            Err(err) => {
                assert_eq!((tag, format!("{err:#}").contains("no answer")), ("no_answer", true), "{err:#}");
                assert!(game.time_s < 20.0 + 45.0 + 15.0, "ended after {:.0} s", game.time_s);
            }
        }
    }
}

#[tokio::test(start_paused = true)]
async fn a_jump_neither_ends_the_session_nor_counts_as_strain_to_escape() {
    let gate = [500_000.0, 0.0, 0.0];
    // The game has also been seen to hang for minutes while it loads a system.
    for (hangs_s, ticks) in [(0.0, 25), (60.0, 85)] {
        let mut game = LeapGame::new([520_000.0, 0.0, 0.0], gate, 0.0);
        game.gate = Some((gate, 18_200.0));
        game.call("jump", json!({"ball_id": "7001"})).await.unwrap();
        game.jump_times.iter_mut().skip(2).for_each(|at| *at += hangs_s);
        let dir = temp_dir("jump_by_hand");
        let (_, log) = Box::pin(watch_session(&mut game, &dir, ticks, None)).await.unwrap();
        let atlas = ghost_world::atlas::Atlas::load(&dir.join("atlas.json")).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(game.jump_stage(), 4, "the ticks did not cover the whole jump");
        let route = atlas.shortest_gate_route(30_000_001, 30_000_002).expect("the atlas knows the gate");
        assert_eq!(route, [(30_000_002, "SYS-B".to_owned())]);
        let named = |name: &str| log.iter().filter(|r| r["name"] == name).count();
        assert_eq!((named("gate_jump"), named("arbiter"), game.plots.len()), (1, 0, 0), "{log:#?}");
    }
}

#[tokio::test(start_paused = true)]
async fn daemon_route_flies_one_leap_while_its_goal_repeats_the_order_every_tick() {
    let start = [500_000.0, 0.0, 0.0];
    let target = [500_000.0, 0.0, 100_000.0];
    let route = r#"[{"do": "flight", "to": "point", "point": [500000.0, 0.0, 100000.0], "gap": 1500.0}]"#;
    // With an empty capacitor the way begins at sublight speed.
    for (tag, capacitor_mj, flights) in [("route_leap", 250.0, 1), ("route_leap_later", 5.0, 2)] {
        let mut game = LeapGame::new(start, target, 147.0);
        game.capacitor_mj = capacitor_mj;
        let (_, log) = watch_game(&mut game, tag, 160, Some(route)).await;
        assert_eq!((game.engaged.len(), game.refused_flights), (1, 0), "{tag}");
        let left = norm(sub(target, game.position));
        assert!(left < 1_600.0, "{tag}: ended {left:.0} m from the point");
        assert!(game.flown_from.len() >= flights, "{tag}: {:?}", game.flown_from);
        assert_eq!(named(&log, "mission_done"), [json!({"goal_id": "flight"})], "{tag}");
    }
}

#[tokio::test(start_paused = true)]
async fn each_flight_is_ordered_once_also_when_the_ship_looks_round_before_it_sets_off() {
    let start = [500_000.0, 0.0, 0.0];
    let stops = [[500_000.0, 0.0, 800.0], [500_000.0, 600.0, 800.0]];
    let to = |point: Vec3| json!({"do": "flight", "to": "point", "point": point, "gap": 100.0});
    let route = json!([to(stops[0]), to(stops[1])]);
    for (looks_round_s, blocked) in [(0.0, 0), (4.0, 0), (4.0, 1)] {
        let mut game = LeapGame::new(start, stops[0], 90.0);
        (game.looks_round_s, game.blocked) = (looks_round_s, blocked);
        let tag = format!("looks_round_{looks_round_s}_{blocked}");
        let (_, log) = watch_game(&mut game, &tag, 100, Some(&route.to_string())).await;
        let flights = game.flown_from.len();
        assert_eq!((named(&log, "mission_done").len(), flights), (1, 2 + blocked), "{tag}");
        // Another flight is still under way when the ship should go back to the last stop.
        let away = json!({"x": 540_000.0, "y": 0.0, "z": 0.0, "distance": 50.0});
        game.call("fly_to", away).await.unwrap();
        tokio::time::sleep(Duration::from_secs(9)).await;
        let options = RunOptions::default();
        let mut ctx = crate::exec::ExecContext::new(0.0, &options);
        crate::exec::nav::fly_point(&mut game, stops[1], 100.0, &mut ctx).await.unwrap();
        assert_eq!(game.flown_from.len(), flights + 2, "{tag}");
        let ends = [game.flown_from[1 + blocked].1, game.position];
        let left = [0, 1].map(|i| norm(sub(stops[i], ends[i])));
        assert!(left.iter().all(|m| *m < 151.0), "{tag}: ended {left:.0?} m from the stops");
    }
}

#[tokio::test(start_paused = true)]
async fn a_goal_whose_flight_is_blocked_again_ends_with_the_reason() {
    let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [500_000.0, 0.0, 800.0], 90.0);
    game.blocked = usize::MAX;
    let fly = r#"[{"do": "flight", "to": "point", "point": [500000.0, 0.0, 800.0]}]"#;
    let (state, log) = watch_game(&mut game, "blocked_flight", 40, Some(fly)).await;
    let failed = named(&log, "goal_failed");
    assert_eq!((failed.len(), state.goals.len(), game.flown_from.len()), (1, 0, 2), "{log:#?}");
    assert_eq!(failed[0]["error"], "the flight ended short: blocked: something is in the way");
}

#[tokio::test(start_paused = true)]
async fn a_mission_goes_on_after_the_client_loses_the_server_during_a_cast() {
    let start = [500_000.0, 0.0, 0.0];
    let stops = [[500_000.0, 0.0, 5.0e10], [500_000.0, 3.0e10, 5.0e10]];
    let casts = stops.map(|point| json!({"do": "cast", "point": point, "refuel": false}));
    for (tag, landed) in [("lost_and_landed", true), ("lost_and_broken", false)] {
        let dir = temp_dir(tag);
        put_on_stack(&dir, &json!(casts).to_string());
        let mut game = LeapGame::new(start, stops[0], 0.0);
        game.lost_s = 20.0;
        let lost = Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap_err();
        assert!(format!("{lost:#}").contains("No character is in session"), "{lost:#}");
        game.pass(20.0).await;
        game.lost_s = f64::INFINITY;
        assert_eq!((&game.casts[..], game.cast_phase()), (&stops[..1], Some(("formation", 0.0))));
        if !landed {
            game.position = start;
        }
        let (state, log) = Box::pin(watch_session(&mut game, &dir, 120, None)).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let flown = if landed { vec![stops[0], stops[1]] } else { vec![stops[0], stops[0], stops[1]] };
        assert_eq!((&game.casts, game.position), (&flown, stops[1]), "{tag}: {log:#?}");
        assert_eq!(named(&log, "cast_already_there").len(), usize::from(landed), "{tag}");
        assert_eq!(named(&log, "mission_done").len(), 1, "{tag}: {:?}", state.goals);
    }
}

#[tokio::test(start_paused = true)]
async fn a_jump_is_flown_once_also_when_the_client_loses_the_server_during_it() {
    let gate = [500_000.0, 0.0, 0.0];
    let dir = temp_dir("lost_jump");
    put_on_stack(&dir, r#"[{"do": "jump", "gate_to": "SYS-B"}]"#);
    let mut game = LeapGame::new([520_000.0, 0.0, 0.0], gate, 0.0);
    (game.gate, game.lost_s) = (Some((gate, 18_200.0)), 10.0);
    // What a daemon would find that begins after this one was killed during the jump.
    let (state, kept) = (dir.join("daemon_state.json"), dir.join("during_the_jump.json"));
    let found = kept.clone();
    game.then = Some((9.0, Box::new(move || drop(std::fs::copy(state, kept)))));
    Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap_err();
    assert!((1..4).contains(&game.jump_stage()), "lost at stage {}", game.jump_stage());
    let goal = &ArbiterState::load(&found).unwrap().goals[0].goal;
    let knows_origin = matches!(goal, GoalKind::DelegatedStep { progress, .. } if *progress == 30_000_001);
    assert!(knows_origin, "{goal:?}");
    game.pass(60.0).await;
    game.lost_s = f64::INFINITY;
    let (state, log) = Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!((game.calls["jump"], named(&log, "mission_done").len()), (1, 1), "{:?}", state.goals);
}

#[tokio::test(start_paused = true)]
async fn daemon_drops_a_route_out_of_reach_without_moving_the_ship() {
    let start = [500_000.0, 0.0, 0.0];
    let mut game = LeapGame::new(start, [128.0e9, 0.0, 0.0], 0.0);
    let route = r#"[{"do": "flight", "to": "point", "point": [128000000000.0, 0.0, 0.0]}]"#;
    let (state, _) = watch_game(&mut game, "far_route", 12, Some(route)).await;
    assert!(state.goals.is_empty(), "{:?}", state.goals);
    assert_eq!((game.position, game.engaged.len()), (start, 0));
}

#[tokio::test(start_paused = true)]
async fn daemon_tries_a_failed_goal_again_only_when_that_can_help() {
    const MINE: &str = r#"[{"do": "harvest", "kind": "Grist", "stock": 1, "yields": {"Grist": 1}}]"#;
    const SHOOT: &str = r#"[{"do": "kite_drill", "types": ["Frail Mycena"]}]"#;
    const SWITCH: &str = r#"[{"do": "set_module_online", "module": "Leap", "online": false}]"#;
    for (tag, mission, refusal, attempts) in [
        ("nothing_to_mine", MINE, "", 1),
        ("nothing_to_shoot", SHOOT, "", 1),
        ("no_such_module", SWITCH, "no such module", 2),
        ("module_busy", SWITCH, "module busy", 5),
    ] {
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        if mission == SHOOT {
            game.fit_railgun("fire_weapon");
        }
        for _ in 0..10 {
            let refusal = GameError::new(-32000, "game_error", refusal);
            game.mock.push_error("set_module_online", refusal);
        }
        let (state, log) = watch_game(&mut game, tag, 12, Some(mission)).await;
        assert!(state.goals.is_empty(), "{tag}: {:?}", state.goals);
        let named = |name: &str| {
            let named = log.iter().filter(|r| r["name"] == name);
            named.map(|r| r["payload"].clone()).collect::<Vec<_>>()
        };
        let (tries, failed) = (named("goal_error"), named("goal_failed"));
        assert_eq!((tries.len(), failed.len()), (attempts, 1), "{tag}: {tries:#?}");
        assert_eq!(failed[0]["attempts"], attempts, "{tag}");
        assert_eq!(named("mission_done").len(), 0, "{tag}");
    }
}

#[tokio::test(start_paused = true)]
async fn the_log_of_a_harvest_tells_a_watch_what_it_brings_and_when_it_ends() {
    use crate::when::{Condition, When};
    let (dir, rock) = (temp_dir("watched"), [500_000.0, 0.0, 0.0]);
    let mut game = LeapGame::new([501_505.0, 0.0, 0.0], rock, 0.0);
    game.rock = Some((rock, 325.0));
    let until = |stock: u32| json!({"do": "harvest", "kind": "Silicate", "stock": stock, "yields": {"Silicate Ore": 1}});
    put_on_stack(&dir, &json!([until(1), until(6)]).to_string());
    let (_, decisions) = Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap();
    let log = std::fs::read_to_string(dir.join("watch.ndjson")).unwrap();
    for (condition, text) in [
        (Condition::FirstCut, " pieces cut so far"),
        (Condition::Hold { item: "Silicate Ore".into(), amount: 6.0 }, "the hold has 6 Silicate Ore"),
        (Condition::NothingCutFor { minutes: 0.0 }, "nothing cut for 0 min"),
        (Condition::MissionDone, "mission flight is done"),
        (Condition::RaiderWithin { km: 45.0 }, "last step of flight: execute delegated step harvest (2 of 2)"),
    ] {
        let mut when = When::new(vec![condition], false, None);
        when.begin();
        let news = log.lines().find_map(|line| when.read(line)).map(|news| news.text);
        assert!(news.as_ref().is_some_and(|news| news.contains(text)), "{news:?}, not {text}: {decisions:#?}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn the_daemon_stops_a_client_from_drawing_as_soon_as_the_ship_has_loaded() {
    // What the client does before and after, and how many orders it gets.
    for (before, after, orders) in [("on", "off", 1), ("off", "off", 0), ("always", "always", 1), ("", "", 0)] {
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        (game.drawing, game.jumped_s) = (before, Some(-6.2)); // the ship is nowhere until 2.2 s
        let stop = r#"[{"do": "call", "command": "stop"}]"#;
        let (_, log) = watch_game(&mut game, &format!("drawing_{before}"), 40, Some(stop)).await;
        assert_eq!((game.drawing, game.calls.get("set_render_off").map_or(0, |n| *n)), (after, orders));
        assert_eq!(game.calls.contains_key("get_render_off"), !before.is_empty());
        assert_eq!(named(&log, "mission_done").len(), 1, "{before}: {log:#?}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_picture_that_somebody_turns_on_stays_on_until_the_client_starts_again() {
    let dir = temp_dir("picture");
    put_on_stack(&dir, "[]");
    let files = ["daemon_state.json", "in_between.json"].map(|file| dir.join(file));
    let (mut game, _) = game_at_rest();
    // The client, whether it draws when the daemon starts beside it and afterwards, and all orders so far.
    for (client, before, after, orders) in [
        ("client-1", "on", "off", 1),
        ("client-1", "on", "on", 1),
        ("client-2", "always", "always", 2),
        ("client-2", "on", "off", 3),
        ("client-3", "off", "off", 3),
        ("client-3", "on", "on", 3),
    ] {
        std::fs::write(dir.join("client"), client).unwrap();
        game.drawing = before;
        // Each daemon is killed, so the next one knows only what it had saved by then.
        let [state, copy] = files.clone();
        game.then = Some((game.time_s + 1.5, Box::new(move || drop(std::fs::copy(state, copy)))));
        Box::pin(watch_session(&mut game, &dir, 3, None)).await.unwrap();
        std::fs::rename(&files[1], &files[0]).unwrap();
        let found = (game.drawing, game.calls.get("set_render_off").map_or(0, |n| *n));
        assert_eq!(found, (after, orders), "{client}, which was {before}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn daemon_that_starts_in_the_middle_of_a_leap_lets_it_go() {
    let (mut game, _) = game_with_far_shade();
    game.call("activate_module", json!({"module_id": 102})).await.unwrap();
    game.advance(5.0);
    watch_game(&mut game, "orphan_leap", 3, None).await;
    assert_eq!(game.released.len(), 1);
    assert_eq!(game.refused_flights, 0);
}

/// Scripted game that aligns every plot at once and lands every committed cast at `home`.
struct CastingGame {
    mock: MockClient,
    home: Value,
}

impl GhostClient for CastingGame {
    type Beside = MockClient;

    async fn beside(&self) -> Result<MockClient> {
        self.mock.beside().await
    }

    async fn call(&mut self, command: &str, arguments: Value) -> Result<Value> {
        match command {
            "cast_plot" => {
                self.mock.set_default(
                    "get_cast_status",
                    json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": true, "off_rad": 0.0001}}),
                );
            }
            "cast_commit" => {
                self.mock.set_default(
                    "get_cast_status",
                    json!({"arrival": {"outcome": "arrived"}, "charging": false, "phase": null, "plot": null}),
                );
                self.mock.set_default("get_ship_state", self.home.clone());
            }
            _ => {}
        }
        self.mock.call(command, arguments).await
    }

    fn kept(&mut self) -> Option<gmind_client::KeptGuard<'_>> {
        None
    }

    fn since_landing(&self) -> Option<Duration> {
        None
    }

    fn recent_events(&self, _name: &str, _within: Duration) -> Option<Vec<Value>> {
        None
    }

    fn set_harmless(&self, _ships: HashSet<String>) {}

    fn is_in_front(&self) -> Option<bool> {
        None
    }

    fn holds_lease(&self) -> bool {
        self.mock.holds_lease()
    }

    async fn try_claim(&mut self, controller_id: &str, ttl_seconds: u32) -> Result<Value> {
        self.mock.try_claim(controller_id, ttl_seconds).await
    }

    async fn release(&mut self) -> Result<()> {
        self.mock.release().await
    }

    async fn wait_event(&mut self, names: &[&str], timeout: Duration) -> Result<Option<Value>> {
        self.mock.wait_event(names, timeout).await
    }
}

#[tokio::test]
async fn queued_bingo_home_casts_home_while_the_stack_file_lists_only_other_missions() {
    let dir = temp_dir("bingo_home_cast");
    let survey_path = dir.join("survey.json");
    let home_path = dir.join("home.json");
    std::fs::write(&survey_path, declared(r#"[{"do": "cast", "target_id": 600001}]"#)).unwrap();
    std::fs::write(&home_path, declared(r#"[{"do": "cast", "target_id": 600002}]"#)).unwrap();
    // One that was written before there was a `flight`.
    let old_path = dir.join("old-home.json");
    std::fs::write(&old_path, r#"[{"do": "go_home"}]"#).unwrap();

    let file = |path: &std::path::Path| path.display().to_string();
    for (form, home_mission) in [("route", "route".to_owned()), ("file", file(&home_path)), ("old", file(&old_path))] {
        let run_dir = dir.join(form);
        std::fs::create_dir_all(&run_dir).unwrap();
        let log_path = run_dir.join("watch.ndjson");
        let stack_path = run_dir.join("stack.toml");
        crate::stack::save_stack_file(
            &stack_path,
            &crate::stack::StackFile {
                format: 1,
                missions: vec![crate::stack::StackFileEntry {
                    assignment_id: None,
                    id: "survey-1".into(),
                    priority: 2,
                    path: survey_path.display().to_string(),
                    params: BTreeMap::new(),
                }],
            },
        )
        .unwrap();

        let ship_at = |x: f64| {
            json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 30_000_001, "position": [x, 0.0, 0.0], "speed": 0.0})
        };
        let mut mock = MockClient::new();
        mock.set_default("get_ship_state", ship_at(500_000.0));
        mock.set_default(
            "get_temperature",
            json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
        );
        mock.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
        // 500 kg minus a 170 kg cast is under the 370 kg floor (one 170 kg cast home + 200 kg).
        mock.set_default(
            "get_vitals",
            json!({"hull_hp": 2100.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 257.0, "fuel": 500.0}),
        );
        mock.set_default("list_ships", json!({"ships": []}));
        mock.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
        mock.set_default("get_flight_input", json!({"guided": {"flight": null}}));
        mock.set_default("get_cast_status", json!({"plotted": false}));
        mock.set_default("list_abilities", json!({"ship_powered": true, "modules": []}));
        mock.set_default("list_modules", json!({"modules": []}));
        mock.set_default("list_cargo", json!({"items": []}));
        mock.set_default("list_overview", json!({"objects": []}));
        mock.set_default("list_landmarks", json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}));
        mock.set_default("list_nearby", json!({"objects": []}));
        mock.set_default(
            "get_cast_quote",
            json!({"castable": true, "arrival": 1.0, "fuel_kg": 170.0, "landing_spread": 50.0, "external_k": 2.7}),
        );
        for command in ["cast_plot", "cast_commit", "cast_abort", "stop"] {
            mock.set_default(command, json!({"ok": true}));
        }
        let mut game = CastingGame { mock, home: ship_at(10_000.0) };

        let mut overlay = LocalOverlay::default();
        overlay.fuel.home_system_id = Some(30_000_001);
        overlay.fuel.home_point = Some([10_000.0, 0.0, 0.0]);
        overlay.fuel.home_mission = Some(home_mission);

        let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-daemon").unwrap();
        let cfg = DaemonConfig {
            stack_file: stack_path,
            control_file: run_dir.join("daemon.control.json"),
            status_file: run_dir.join("daemon.status.json"),
            atlas_path: Some(run_dir.join("atlas.json")),
            overlay_path: None,
            duel_policy_path: None,
            shields_path: None,
            auto_update_fetcher: None,
                hooks: Vec::new(),
            detour_hook: None,
            render_off: false,
            tick_interval: Duration::ZERO,
            max_ticks: 4,
        };
        run_arbiter_daemon_session(
            &mut game,
            &cfg,
            &RunOptions {
                poll_interval: Duration::ZERO,
                log: Some(sink.clone()),
                ..RunOptions::by(overlay)
            },
            0,
            EventSignals::new(),
            LeaseHeartbeat::new(),
        )
        .await
        .unwrap();
        sink.flush();
        drop(sink);

        let body = std::fs::read_to_string(&log_path).unwrap();
        let decisions: Vec<String> = body
            .lines()
            .filter_map(|l| serde_json::from_str::<Value>(l).ok())
            .filter(|r| r["kind"] == "decision")
            .map(|r| format!("{} {}", r["name"].as_str().unwrap_or(""), r["payload"]))
            .collect();
        let logged = |name: &str| decisions.iter().any(|d| d.starts_with(name));
        assert!(logged("bingo_home_queued"), "{form}: {decisions:#?}");
        assert!(!logged("goal_removed"), "{form}: {decisions:#?}");
        let status = crate::daemon::read_daemon_status(&cfg.status_file).unwrap().unwrap();
        assert_eq!(
            status.last_event.as_deref(),
            Some("goal_done: bingo-home"),
            "{form}: {decisions:#?}"
        );
        let calls = |command: &str| {
            game.mock.history().iter().filter(|c| c.command == command).count()
        };
        assert_eq!(calls("cast_commit"), 1, "{form}: only the trip home may cast");
        assert_eq!(calls("cast_abort"), 0, "{form}");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// A cool ship in the sun, 1.5 km from a rock that it can mine.
pub(super) fn game_beside_a_rock() -> LeapGame {
    let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [502_000.0, 0.0, 0.0], 0.0);
    (game.rock, game.sunny_k) = (Some(([502_000.0, 0.0, 0.0], 500.0)), 200.0);
    game
}

#[tokio::test(start_paused = true)]
async fn a_harvest_goes_on_with_what_it_has_after_an_escape_and_after_a_restart() {
    let yields = json!({"Silicate Ore": 1});
    let mine = json!([{"do": "harvest", "kind": "Silicate", "stock": 12, "yields": yields, "max_cuts": 9}]);
    for restarts in [false, true] {
        let dir = temp_dir("mines_on");
        put_on_stack(&dir, &mine.to_string());
        let mut game = game_beside_a_rock();
        // By then it has begun cutting and brought ore aboard.
        let has_begun: Change = |game| assert!((1.0..12.0).contains(&game.aboard), "{} aboard", game.aboard);
        game.later = vec![(110.0, has_begun)];
        if restarts {
            let control = dir.join("daemon.control.json");
            let ask = move || crate::daemon::write_swap_request(&control, "test").unwrap();
            game.then = Some((110.0, Box::new(ask)));
            Box::pin(watch_session(&mut game, &dir, 400, None)).await.unwrap();
            let status = crate::daemon::read_daemon_status(&dir.join("daemon.status.json")).unwrap().unwrap();
            assert_eq!(status.state, "ready_for_swap");
        } else {
            game.later.extend([
                (110.0, (|game| {
                    game.sunny_k = 505.0;
                    game.mock.set_default(
                        "get_shell_status",
                        json!({"shell_points": 2.0, "shell_points_cap": 100.0, "heat": {"grace": 0.85, "triggered": false}}),
                    );
                }) as Change),
                (140.0, |game| {
                    game.sunny_k = 200.0;
                    game.mock.set_default(
                        "get_shell_status",
                        json!({"shell_points": 2.0, "shell_points_cap": 100.0, "heat": {"grace": 0.0, "triggered": false}}),
                    );
                }),
            ]);
        }
        let (state, log) = Box::pin(watch_session(&mut game, &dir, 500, None)).await.unwrap();
        let why = (named(&log, "goal_error"), escapes(&log));
        assert_eq!((named(&log, "mission_done").len(), state.goals.len()), (1, 0), "{why:?}");
        assert_eq!(why.1.len(), usize::from(!restarts), "{why:?}");
        assert!((12.0..17.0).contains(&game.aboard), "{} aboard after {:?}", game.aboard, game.cuts_s);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[tokio::test(start_paused = true)]
async fn a_step_that_comes_farther_between_its_failures_is_not_given_up() {
    fn hurt(game: &mut LeapGame, injuries: f64) {
        let shell = json!({"shell_points": injuries, "shell_points_cap": 100.0});
        game.mock.set_default("get_shell_status", shell);
    }
    let mut game = game_beside_a_rock();
    let beside = add(game.position, [0.0, 0.0, 800.0]);
    game.loose = (0..20).map(|n| (format!("piece-{n}"), 3.0, beside)).collect();
    let pulse = |n: u32| {
        let at_s = 15.0 * f64::from(n);
        [(at_s, (|game| hurt(game, 65.0)) as Change), (at_s + 1.5, |game| hurt(game, 2.0))]
    };
    game.later = (1..=8).flat_map(pulse).collect();
    let take = r#"[{"do": "take_nearby", "type": "Silicate Ore", "count": 12}]"#;
    let dir = temp_dir("careful_pilot");
    let careful = dir.join("overlay.toml");
    std::fs::write(&careful, "max_shell_injuries = 30.0").unwrap();
    let (_, log) = watch_game_with(&mut game, "comes_farther", 300, Some(take), Some(careful)).await;
    let _ = std::fs::remove_dir_all(&dir);
    let count = |name| named(&log, name).len();
    assert!(count("goal_error") > 5, "{:?}", named(&log, "goal_error"));
    assert_eq!((count("goal_failed"), count("mission_done"), game.aboard), (0, 1, 36.0));
}

#[tokio::test(start_paused = true)]
async fn a_wreck_round_with_drop_leaves_behind_looted_and_refined_spare_goods() {
    let (mut game, mut round) = round_with_debris(0);
    game.refiner.as_mut().unwrap().debris = 20;
    round[0]["drop"] = json!(["Feldspar", "Carbon", "Silica"]);
    game.mock.set_default(
        "list_cargo",
        json!({
            "containers": [{"container_id": 1, "capacity": 500.0, "free": 300.0, "dedicated": false}],
            "items": [
                {"item_id": 101, "container_id": 1, "type_name": "Feldspar", "quantity": 500.0, "volume": 5.0},
                {"item_id": 102, "container_id": 1, "type_name": "Carbon", "quantity": 3_000.0, "volume": 10.0},
                {"item_id": 103, "container_id": 1, "type_name": "Silica", "quantity": 830.0, "volume": 4.0},
                {"item_id": 104, "container_id": 1, "type_name": "Nickel-iron", "quantity": 5_000.0, "volume": 5.0},
                {"item_id": 105, "container_id": 1, "type_name": "Feral Data", "quantity": 6.0, "volume": 0.6}
            ]
        }),
    );
    game.mock.set_default("jettison", json!({"issued": true}));
    let (_, log) = watch_game(&mut game, "wreck_drop", 120, Some(&round.to_string())).await;
    let drops = named(&log, "dropped_goods");
    assert!(!drops.is_empty(), "expected dropped_goods decisions, log={log:?}");
    assert!(!game.cans.is_empty(), "expected jettisoned can in space");
    for drop in &drops {
        assert_eq!(
            drop["goods"],
            json!(["Carbon", "Feldspar", "Silica"]),
            "only Feldspar/Carbon/Silica may be dropped, never Nickel-iron or Feral Data: {drop}"
        );
        assert_eq!(drop["stacks"], json!(3), "expected exactly the 3 spare stacks dropped: {drop}");
    }
    // P1:refine ran and collected Debris, and P1:drop was dispatched for refined outputs too.
    assert!(game.refiner.as_ref().unwrap().made >= 2, "expected Debris refining to complete");
    assert!(
        named(&log, "arbiter").iter().any(|order| order["goal_id"] == "P1:drop"),
        "expected P1:drop after P1:refine collection"
    );
}

#[tokio::test(start_paused = true)]
async fn settle_salvage_refine_waits_with_only_waits_for_running_job_to_collect_before_drop() {
    let (mut game, _) = game_at_rest();
    // Pre-existing running Debris refine job finishing at t = 4 s.
    game.refiner = Some(Refiner { job: Some((2, 4.0)), ..Refiner::default() });
    game.mock.set_default(
        "list_cargo",
        json!({
            "containers": [{"container_id": 1, "capacity": 500.0, "free": 300.0, "dedicated": false}],
            "items": [
                {"item_id": 201, "container_id": 1, "type_name": "Silica", "quantity": 830.0, "volume": 4.0}
            ]
        }),
    );
    game.mock.set_default("jettison", json!({"issued": true}));
    let round = json!([{"do": "wreck_round", "lookouts": [], "refuel": false, "drop": ["Silica"]}]).to_string();
    let (_, log) = watch_game(&mut game, "settle_salvage_refine", 40, Some(&round)).await;
    assert_eq!(game.refiner.as_ref().unwrap().made, 2, "MachineWork should collect the running job under OnlyWaits");
    let done = told(&log, "mission_done");
    let [(_, done_s)] = done[..] else { panic!("expected mission_done, log={log:?}") };
    assert!(done_s < 12.0, "settle_salvage_refine should return promptly after collection, done at {done_s:.1} s");
    assert!(!named(&log, "dropped_goods").is_empty(), "expected Silica dropped right after collection");
}

#[tokio::test(start_paused = true)]
async fn p1_drop_backs_off_on_refusal_and_does_not_hold_shield_at_rest_down() {
    let silica_cargo = json!({
        "containers": [{"container_id": 1, "capacity": 500.0, "free": 300.0, "dedicated": false}],
        "items": [
            {"item_id": 301, "container_id": 1, "type_name": "Silica", "quantity": 830.0, "volume": 4.0}
        ]
    });

    // 1. Without shield_at_rest: refused P1:drop backs off exponentially instead of retrying every other tick.
    let dir = temp_dir("p1_drop_backoff");
    let overlay = dir.join("overlay.toml");
    std::fs::write(&overlay, "drop = [\"Silica\"]\n").unwrap();
    let (mut game, _) = game_at_rest();
    // Ready salvage job collected by MachineWork during settle_salvage_refine, populating drop_after_refine.
    game.refiner = Some(Refiner { job: Some((1, 1.0)), ..Refiner::default() });
    game.mock.set_default("list_cargo", silica_cargo.clone());
    game.refuses = &["jettison"];
    game.later = vec![(110.0, |g| g.refuses = &[])];
    let round = json!([{"do": "wreck_round", "lookouts": [], "refuel": false, "drop": ["Silica"]}]).to_string();
    put_on_stack(&dir, &round);
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 160, Some(overlay))).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let drop_orders: Vec<f64> = told(&log, "arbiter")
        .into_iter()
        .filter(|(id, _)| id == "P1:drop")
        .map(|(_, at)| at)
        .collect();
    let (refused, accepted): (Vec<f64>, Vec<f64>) = drop_orders.into_iter().partition(|&at| at < 110.0);
    assert!(
        (4..=10).contains(&refused.len()),
        "expected exponential refusal backoff (4..=10 attempts before 110 s), got {} attempts: {refused:?}",
        refused.len()
    );
    assert!(!accepted.is_empty(), "expected P1:drop to succeed once jettison refusal cleared");

    // 2. With a mission-requested pending shield raise (e.g. trailing `shield up` on cooldown):
    //    refused P1:drop does not hold the requested shield raise down.
    let dir = temp_dir("p1_drop_pending_shield");
    let overlay = dir.join("overlay.toml");
    std::fs::write(&overlay, "drop = [\"Silica\"]\n").unwrap();
    let (mut game, _) = game_at_rest();
    game.shield = Some(Shield::down());
    game.refiner = Some(Refiner { job: Some((1, 1.0)), ..Refiner::default() });
    game.mock.set_default("list_cargo", silica_cargo);
    game.refuses = &["jettison"];
    let round_with_shield = json!([
        {"do": "wreck_round", "lookouts": [], "refuel": false, "drop": ["Silica"]},
        {"do": "shield", "up": true}
    ])
    .to_string();
    put_on_stack(&dir, &round_with_shield);
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 40, Some(overlay))).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        told(&log, "arbiter").iter().any(|(id, _)| id == "P1:drop"),
        "expected P1:drop to be tried and refused"
    );
    assert!(
        game.is_shielded(),
        "mission-requested shield raise must still complete when P1:drop is refused"
    );
}

#[tokio::test(start_paused = true)]
async fn is_mission_over_does_not_hang_when_docked_or_shielded_after_refine_collects() {
    let silica_cargo = json!({
        "containers": [{"container_id": 1, "capacity": 500.0, "free": 300.0, "dedicated": false}],
        "items": [
            {"item_id": 401, "container_id": 1, "type_name": "Silica", "quantity": 830.0, "volume": 4.0}
        ]
    });

    // 1. Shield raised before P1:refine finishes collecting: gmind run must complete without hanging.
    let (mut game, _) = game_at_rest();
    game.shield = Some(Shield::down());
    // Job finishes at t = 25 s (after wreck_round's 15 s settle wait and after shield up raises the shield).
    game.refiner = Some(Refiner { job: Some((1, 25.0)), ..Refiner::default() });
    game.mock.set_default("list_cargo", silica_cargo.clone());
    game.mock.set_default("jettison", json!({"issued": true}));
    let mission = json!([
        {"do": "wreck_round", "lookouts": [], "refuel": false, "drop": ["Silica"]},
        {"do": "shield", "up": true}
    ])
    .to_string();
    let (_, log) = watch_game(&mut game, "drop_shielded_done", 60, Some(&mission)).await;
    assert_eq!(named(&log, "mission_done").len(), 1, "shielded run must finish cleanly");
    assert!(game.is_shielded(), "shield must remain raised");

    // 2. Ship docks before P1:refine finishes collecting: drop_after_refine clears and gmind run finishes.
    let (mut game, _) = game_at_rest();
    game.refiner = Some(Refiner { job: Some((1, 20.0)), ..Refiner::default() });
    game.mock.set_default("list_cargo", silica_cargo);
    game.mock.set_default("jettison", json!({"issued": true}));
    game.later = vec![(17.0, |g| {
        g.mock.set_default("get_dock_status", json!({"docked": true, "docking_mode": false}));
    })];
    let mission = json!([{"do": "wreck_round", "lookouts": [], "refuel": false, "drop": ["Silica"]}]).to_string();
    let (_, log) = watch_game(&mut game, "drop_docked_done", 60, Some(&mission)).await;
    assert_eq!(named(&log, "mission_done").len(), 1, "docked run must finish cleanly without hanging");
}

#[tokio::test(start_paused = true)]
async fn failed_mission_raises_shield_only_when_mission_sets_shield_on_failure() {
    // 1. Mission lowers the shield then fails on a later step without `shield_on_failure`:
    //    daemon must NOT log `shield_after_failure` or raise the shield on its own.
    let dir = temp_dir("no_shield_after_fail_default");
    let (mut game, _) = game_at_rest();
    game.sunny_k = 120.0;
    game.shield = Some(Shield::up());
    let mission = json!([
        {"do": "shield", "up": false},
        {"do": "flight", "to": "point", "point": [500_000_000.0, 0.0, 0.0]}
    ])
    .to_string();
    put_on_stack(&dir, &mission);
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 140, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(named(&log, "goal_failed").len(), 1, "flight past limit must fail");
    assert!(
        named(&log, "shield_after_failure").is_empty(),
        "mission without shield_on_failure must not log shield_after_failure: {log:?}"
    );
    assert!(
        !game.is_shielded(),
        "daemon must not raise shield after failure unless the mission asked"
    );
    assert_eq!(game.calls.get("activate_module").copied().unwrap_or(0), 0);

    // 2. Same failing mission WITH `"shield_on_failure": true`: daemon logs `shield_after_failure`
    //    and raises the Displacement Shield once cooldown clears.
    let dir2 = temp_dir("shield_after_fail_opt_in");
    let (mut game2, _) = game_at_rest();
    game2.sunny_k = 120.0;
    game2.shield = Some(Shield::up());
    let opt_in = json!({
        "format": 1,
        "shield_on_failure": true,
        "steps": [
            {"do": "shield", "up": false},
            {"do": "flight", "to": "point", "point": [500_000_000.0, 0.0, 0.0], "cast": false}
        ]
    })
    .to_string();
    std::fs::write(dir2.join("flight.json"), &opt_in).unwrap();
    crate::stack::save_stack_file(
        &dir2.join("stack.toml"),
        &crate::stack::StackFile {
            format: 1,
            missions: vec![crate::stack::StackFileEntry {
                assignment_id: None,
                id: "flight".into(),
                priority: 1,
                path: dir2.join("flight.json").display().to_string(),
                params: BTreeMap::new(),
            }],
        },
    )
    .unwrap();
    let (_, log2) = Box::pin(watch_session(&mut game2, &dir2, 140, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir2);
    assert_eq!(named(&log2, "goal_failed").len(), 1);
    assert_eq!(
        named(&log2, "shield_after_failure").len(),
        1,
        "mission with shield_on_failure=true must log shield_after_failure: {log2:?}"
    );
    assert!(
        game2.is_shielded(),
        "mission with shield_on_failure=true must raise shield after failure"
    );

    // 3. Replay of a hot blind-arrival cast refusal after lowering the shield (heavy 1-booster hull
    //    whose cast fails with blind-arrival cast cap shortfall): raises NO shield by default, and
    //    raises the shield when `shield_on_failure: true` is set on the mission.
    for (tag, shield_on_failure) in [("cast_fail_no_shield", false), ("cast_fail_with_shield", true)] {
        let dir3 = temp_dir(tag);
        let (mut game3, _) = game_at_rest();
        game3.leap_mps = 1_000.0;
        game3.fit_cast_gear();
        game3.shield = Some(Shield::up());
        game3.capacitor_mj = 250.0;
        // 16 Gm cast with 487 km spread into hot star sunlight triggers blind-arrival cast cap shortfall.
        game3.sunny_k = 730.0;
        game3.landing_k = Some(730.0);
        game3.landing_spread_m = Some(487_000.0);
        let doc = json!({
            "format": 1,
            "shield_on_failure": shield_on_failure,
            "steps": [
                {"do": "shield", "up": false},
                {"do": "cast", "point": [16_000_000_000.0, 0.0, 0.0], "refuel": false}
            ]
        })
        .to_string();
        std::fs::write(dir3.join("cast.json"), &doc).unwrap();
        crate::stack::save_stack_file(
            &dir3.join("stack.toml"),
            &crate::stack::StackFile {
                format: 1,
                missions: vec![crate::stack::StackFileEntry {
                    assignment_id: None,
                    id: "cast".into(),
                    priority: 1,
                    path: dir3.join("cast.json").display().to_string(),
                    params: BTreeMap::new(),
                }],
            },
        )
        .unwrap();
        let (_, log3) = Box::pin(watch_session(&mut game3, &dir3, 140, None)).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir3);
        let failed = named(&log3, "goal_failed");
        assert_eq!(failed.len(), 1, "{tag}: cast must fail: {log3:?}");
        assert!(
            failed[0]["error"]
                .as_str()
                .unwrap_or("")
                .contains("blind-arrival cast cap shortfall"),
            "{tag}: expected blind-arrival cast cap shortfall, got {:?}",
            failed[0]
        );
        assert_eq!(
            named(&log3, "shield_after_failure").len(),
            usize::from(shield_on_failure),
            "{tag}: shield_after_failure mismatch: {log3:?}"
        );
        assert_eq!(
            game3.is_shielded(),
            shield_on_failure,
            "{tag}: final shield state mismatch"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn post_failure_shield_raise_survives_resting_orders_and_clears_on_flight() {
    let failing = json!({
        "format": 1,
        "shield_on_failure": true,
        "steps": [
            {"do": "shield", "up": false},
            {"do": "flight", "to": "point", "point": [500_000_000.0, 0.0, 0.0], "cast": false}
        ]
    })
    .to_string();

    // 1. Resting follow-up orders (refuel, wait, print) with `background = false` (returned by
    //    `want_ship`) accepted in the same second after a failed mission that lowered the shield
    //    must keep `raise_shield` latched so the shield is raised back up once done, even with
    //    `shield_at_rest = false`.
    for (tag, followup) in [
        ("refuel", json!([{"do": "refuel", "to_kg": 900.0, "parked_ok": 1}]).to_string()),
        ("wait", json!([{"do": "wait", "seconds": 10}]).to_string()),
        (
            "print",
            json!([{"do": "craft", "module_id": PRINTER_ID, "recipe_id": 300, "runs": 1, "parked_ok": 1}]).to_string(),
        ),
    ] {
        let dir = temp_dir(&format!("shield_after_fail_{tag}"));
        let overlay = dir.join("overlay.toml");
        std::fs::write(&overlay, "shield_at_rest = false\n").unwrap();
        let (mut game, _) = game_at_rest();
        game.sunny_k = 120.0;
        game.shield = Some(Shield::up());
        game.fuel_kg = 400.0;
        game.hold_kg = 500.0;
        game.printer.borrow_mut().job_s = Some(5.0);
        put_all_on_stack(&dir, &[("failing-trip", failing.as_str())]);
        let stack_dir = dir.clone();
        let followup_owned = followup.clone();
        let tag_owned = tag.to_owned();
        // `failing-trip` lowers the shield (~11 s) and fails at ~11.88 s; accept the follow-up in
        // the same second (at 12.0 s, ~0.12 s after `goal_failed`), matching the live sequence.
        game.then = Some((
            12.0,
            Box::new(move || put_all_on_stack(&stack_dir, &[(tag_owned.as_str(), followup_owned.as_str())])),
        ));
        let (_, log) = Box::pin(watch_session(&mut game, &dir, 140, Some(overlay))).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let failed = told(&log, "goal_failed");
        let done = told(&log, "mission_done");
        assert_eq!(failed.len(), 1, "{tag}: failing-trip must fail");
        assert_eq!(
            named(&log, "shield_after_failure").len(),
            1,
            "{tag}: must log shield_after_failure: {log:?}"
        );
        assert_eq!(done.len(), 1, "{tag}: resting follow-up must complete: {log:?}");
        let fail_s = failed[0].1;
        let done_s = done[0].1;
        assert!(
            fail_s <= 12.0 && done_s > fail_s,
            "{tag}: follow-up must be accepted after goal_failed and finish afterwards (fail_s={fail_s:.2}, done_s={done_s:.2})"
        );
        if tag == "refuel" {
            assert!(
                done_s - fail_s < 10.0,
                "refuel must finish promptly after failure (fail_s={fail_s:.2}, done_s={done_s:.2})"
            );
            assert!(
                game.calls.get("refuel").copied().unwrap_or(0) >= 1,
                "refuel follow-up must actually run refuel RPC"
            );
            assert!(game.fuel_kg > 400.0, "refuel follow-up must load fuel, got {}", game.fuel_kg);
        }
        assert!(
            game.is_shielded(),
            "{tag}: Displacement Shield must still be raised after resting follow-up: {log:?}"
        );
    }

    // 2. A real flight mission accepted in the same second in place of refuel still clears
    //    `raise_shield` so a `shield_at_rest = false` ship stays unshielded after the flight finishes.
    let dir = temp_dir("shield_after_fail_flight");
    let overlay = dir.join("overlay.toml");
    std::fs::write(&overlay, "shield_at_rest = false\n").unwrap();
    let (mut game, there) = game_at_rest();
    game.sunny_k = 120.0;
    game.shield = Some(Shield::up());
    let flight = json!([{"do": "flight", "to": "point", "point": there, "gap": 100}]).to_string();
    put_all_on_stack(&dir, &[("failing-trip", failing.as_str())]);
    let stack_dir = dir.clone();
    game.then = Some((
        12.0,
        Box::new(move || put_all_on_stack(&stack_dir, &[("next-flight", flight.as_str())])),
    ));
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 140, Some(overlay))).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let failed = told(&log, "goal_failed");
    let done = told(&log, "mission_done");
    assert_eq!(failed.len(), 1, "failing-trip must fail");
    assert_eq!(named(&log, "shield_after_failure").len(), 1, "must log shield_after_failure");
    assert_eq!(done.len(), 1, "next-flight must complete: {log:?}");
    assert!(
        failed[0].1 <= 12.0 && done[0].1 > failed[0].1,
        "next-flight must be accepted after goal_failed and finish afterwards (fail_s={:.2}, done_s={:.2})",
        failed[0].1,
        done[0].1
    );
    assert!(
        !game.is_shielded(),
        "a flight mission following a failure must still clear raise_shield when shield_at_rest = false"
    );
}


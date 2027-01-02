use super::*;

#[tokio::test(start_paused = true)]
async fn no_order_goes_by_a_look_from_before_the_lease_was_claimed_anew() {
    let (dir, config) = in_folder("reclaimed");
    let mut game = LeapGame::new([172.0e9, 0.0, 0.0], [0.0; 3], 0.0);
    let mut session = begin(&mut game, &config, &LocalOverlay::default()).await;
    assert!(session.observe().await.unwrap().is_some());
    session.heartbeat.mark_reclaimed();
    assert!(session.observe().await.unwrap().is_none());
    assert!(session.observe().await.unwrap().is_some());
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn the_modules_are_looked_up_again_when_the_ship_has_its_power_back() {
    let (dir, config) = in_folder("power");
    let mut game = LeapGame::new([172.0e9, 0.0, 0.0], [0.0; 3], 0.0);
    let mut session = begin(&mut game, &config, &LocalOverlay::default()).await;
    // The game tells of the power every few ticks.
    for (powered, looks) in [(true, 1), (false, 1), (true, 2), (true, 2)] {
        session.client.mock.set_default("list_abilities", json!({"ship_powered": powered, "modules": []}));
        for _ in 0..6 {
            session.observe().await.unwrap();
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
        assert_eq!((session.was_powered, session.client.calls["list_modules"]), (powered, looks));
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn the_ship_gets_the_name_that_the_overlay_wants() {
    let (dir, config) = in_folder("name");
    for (wanted, renames) in [(None, 0), (Some(" "), 0), (Some("Example"), 1)] {
        let mut game = LeapGame::new([172.0e9, 0.0, 0.0], [0.0; 3], 0.0);
        let overlay = LocalOverlay { preferred_ship_name: wanted.map(str::to_owned), ..LocalOverlay::default() };
        for _ in 0..2 {
            begin(&mut game, &config, &overlay).await;
            assert_eq!(game.names.len(), renames, "{wanted:?}");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn the_wait_for_the_next_tick_ends_with_an_event_or_with_the_leap() {
    let (signals, options) = (EventSignals::new(), RunOptions::default());
    let mut client = MockClient::new();
    client.set_default("get_ship_state", json!({"position": [1.0e6, 0.0, 0.0], "speed": 0.0}));
    client.set_default("get_flight_input", json!({"forward": [-1.0, 0.0, 0.0]}));
    let tick = Duration::from_secs(1);
    let looks = |client: &MockClient| {
        client.history().iter().filter(|call| call.command == "get_flight_input").count()
    };

    let started = Instant::now();
    let leg = LeapLeg::toward(&mut client, json!(1), [0.0; 3], 0.0, &RunOptions::default()).await;
    let leap = LeapUnderWay { goal_id: "flight".into(), leg, coasts: false, due: started + tick / 2 };
    let leap = leap.look(&mut client, &options).await.ongoing;
    assert_eq!(looks(&client), 0, "it looked before the look was due");

    signals.ingest(&json!({"event": "came_to_rest", "payload": {}}), None);
    let no_fight = || None::<(&FightTrack, &mut MockClient)>;
    let no_helm = || None::<(&mut Helm, &mut MockClient)>;
    let leap = wait_for_tick(started + tick, leap, no_fight(), no_helm(), &signals, None, &mut client, &options).await.ongoing;
    assert!(leap.is_some() && started.elapsed().is_zero(), "the event did not end the wait");

    // The game refuses the Leap at the first look.
    client.push_error("activate_module", GameError::new(-32000, "client", "no capacitor"));
    let leap = wait_for_tick(started + tick, leap, no_fight(), no_helm(), &signals, None, &mut client, &options).await.ongoing;
    assert!(leap.is_none());
    assert_eq!((looks(&client), started.elapsed()), (1, tick / 2), "the next tick is late");

    let leap = wait_for_tick(started + tick, None, no_fight(), no_helm(), &signals, None, &mut client, &options).await.ongoing;
    assert!(leap.is_none());
    assert_eq!(started.elapsed(), tick);
}

#[tokio::test]
async fn arbiter_daemon_runs_foreground_travel_and_background_craft_concurrently_and_preempts_on_pipe1_hit()
{
    let dir = temp_dir("concurrent");
    let stack_path = dir.join("stack.toml");
    let travel_path = dir.join("travel.json");
    let craft_path = dir.join("craft.json");
    let travel = r#"[{"do": "flight", "to": "point", "point": [50000.0, 0.0, 0.0], "gap": 50.0}]"#;
    let craft = r#"[{"do": "craft", "module": "Emergency Printer", "recipe_id": 77, "runs": 1}]"#;
    std::fs::write(&travel_path, declared(travel)).unwrap();
    std::fs::write(&craft_path, declared(craft)).unwrap();
    crate::stack::save_stack_file(
        &stack_path,
        &crate::stack::StackFile {
            format: 1,
            missions: vec![
                crate::stack::StackFileEntry {
                    assignment_id: None,
                    id: "fg-travel".into(),
                    priority: 2,
                    path: travel_path.display().to_string(),
                    params: BTreeMap::new(),
                },
                crate::stack::StackFileEntry {
                    assignment_id: None,
                    id: "bg-craft".into(),
                    priority: 1,
                    path: craft_path.display().to_string(),
                    params: BTreeMap::new(),
                },
            ],
        },
    )
    .unwrap();

    let mut client = MockClient::new();
    client.set_default(
        "get_ship_state",
        json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
    );
    client.set_default(
        "get_temperature",
        json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
    );
    client.set_default(
        "get_shell_status",
        json!({"shell_points": 2.0, "shell_points_cap": 100.0}),
    );
    client.set_default(
        "get_vitals",
        json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
    );
    client.set_default("list_ships", json!({"ships": []}));
    client.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
    client.set_default("get_flight_input", json!({"guided": {"flight": null}}));
    client.set_default("get_cast_status", json!({"plotted": false}));
    client.set_default("list_abilities", json!({"ship_powered": true, "abilities": []}));
    client.set_default("list_modules", json!({"modules": []}));
    client.set_default("list_cargo", json!({"items": []}));
    client.set_default(
        "list_landmarks",
        json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}),
    );
    client.set_default(
        "list_nearby",
        json!({"objects": [{"ball_id": "ast-1", "category_name": "Asteroid", "type_name": "Silicate", "distance": 1_500.0}]}),
    );
    client.set_default(
        "get_direction",
        json!({"direction": [1.0, 0.0, 0.0], "centre_distance": 1_700.0, "distance": 1_500.0}),
    );
    client.set_default("get_collision_shapes", json!({"shapes": []}));
    client.push_reply(
        "list_industry",
        json!({"modules": [{"module_id": 11, "name": "Emergency Printer", "job": {"state": "idle"}}]}),
    );
    client.set_default(
        "list_industry",
        json!({"modules": [{"module_id": 11, "name": "Emergency Printer", "job": {"state": "ready"}}]}),
    );
    client.set_default("fly_to", json!({"ok": true}));
    client.set_default("start_job", json!({"ok": true}));
    client.set_default("collect_output", json!({"ok": true}));
    client.set_default("stop", json!({"ok": true}));

    let cfg = DaemonConfig {
        stack_file: stack_path,
        control_file: dir.join("daemon.control.json"),
        status_file: dir.join("daemon.status.json"),
        atlas_path: Some(dir.join("atlas.json")),
        overlay_path: None,
        duel_policy_path: None,
        shields_path: None,
        auto_update_fetcher: None,
        hooks: Vec::new(),
        detour_hook: None,
        render_off: false,
        tick_interval: Duration::ZERO,
        max_ticks: 2,
    };
    let signals = EventSignals::new();
    let heartbeat = LeaseHeartbeat::new();
    let log_path = dir.join("watch.ndjson");
    let sink = crate::telemetry::LogSink::spawn(&log_path, "test").unwrap();
    // Tick 1: both bg-craft (`start_job`) AND fg-travel (`fly_to`) fire on the SAME tick!
    // Tick 2: simulate Pipe 1 `industry_job_ready` -> collects craft while continuing travel!
    let rep = run_arbiter_daemon_session(
        &mut client,
        &cfg,
        &RunOptions {
            log: Some(sink.clone()),
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        },
        0,
        Arc::clone(&signals),
        Arc::clone(&heartbeat),
    )
    .await
    .unwrap();
    assert_eq!(rep.ticks, 2);
    assert!(
        client.history().iter().any(|c| c.command == "fly_to"),
        "foreground travel must run"
    );
    assert!(
        client.history().iter().any(|c| c.command == "start_job"),
        "background craft must run concurrently on free Printer slot"
    );

    // Now inject a Pipe 1 manual Cutting Laser hit -> P0 Safety Shield preempts immediately!
    signals.ingest(
        &json!({"event": "game_message", "payload": {"kind": "combat", "text": "95 hits from RaiderLaser"}}),
        None,
    );
    let cfg2 = DaemonConfig { max_ticks: 1, ..cfg };
    let rep2 = run_arbiter_daemon_session(
        &mut client,
        &cfg2,
        &RunOptions {
            log: Some(sink.clone()),
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        },
        0,
        signals,
        heartbeat,
    )
    .await
    .unwrap();
    assert_eq!(rep2.guard_escapes, 1, "Pipe 1 combat hit must trigger P0 safety escape");

    sink.flush();
    let rows = operations(&log_path);
    let started = |slot:&str| rows.iter().any(|r| r["name"]=="action_started" && r["resource_slot"]["slot"]==slot);
    assert!(started("printer") && started("hull_motion"));
    // The mocked ship never moves. Both travel attempts finish before the hit in session two.
    let travel: Vec<_> = rows.iter().filter(|r| r["mission"]=="fg-travel").collect();
    let attempts: Vec<_> = travel.iter().filter(|r|r["name"]=="action_started").collect();
    assert_eq!(attempts.len(),2);
    assert_ne!(attempts[0]["action_id"], attempts[1]["action_id"]);
    assert_eq!(attempts[0]["step_id"], attempts[1]["step_id"]);
    assert!(travel.iter().any(|r|r["name"]=="action_retry_scheduled"));
    assert!(travel.iter().any(|r|r["name"]=="step_resumed"));
    assert!(rows.iter().any(|r|r["name"]=="resource_contended" && r["mission"]=="bg-craft"));
    assert!(!rows.iter().any(|r| r["name"]=="mission_preempted_by_safety" && r["mission"]=="bg-craft"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn arbiter_swap_waits_for_safe_boundary_then_persists_state_and_exits() {
    let dir = temp_dir("swap");
    let ctrl_path = dir.join("daemon.control.json");
    let status_path = dir.join("daemon.status.json");
    let state_path = dir.join("daemon_state.json");
    crate::daemon::write_swap_request(&ctrl_path, "upgrade to v0.2.0").unwrap();

    let mut client = MockClient::new();
    client.set_default(
        "get_ship_state",
        json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
    );
    // Tick 1: hot sunlit + hostile raider -> P0 escape active -> swap MUST WAIT!
    // Tick 2: safe shaded + no threats -> chain closes -> swap saves state and exits cleanly!
    client.push_reply(
        "get_temperature",
        json!({"external": 650.0, "internal": 460.0, "overheat_at": 500.0}),
    );
    client.set_default(
        "get_temperature",
        json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
    );
    client.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
    client.set_default(
        "get_vitals",
        json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
    );
    client.push_reply(
        "list_ships",
        json!({"ships": [{"ball_id": "r-1", "npc": true, "name": "Raider", "distance": 5_000.0, "attacking_me": true}]}),
    );
    client.set_default("list_ships", json!({"ships": []}));
    client.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
    client.set_default("get_flight_input", json!({"guided": {"flight": null}}));
    client.set_default("get_cast_status", json!({"plotted": false}));
    client.set_default("list_abilities", json!({"ship_powered": true, "abilities": []}));
    client.set_default("list_modules", json!({"modules": []}));
    client.set_default("list_cargo", json!({"items": []}));
    client.set_default("list_landmarks", json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}));
    client.set_default(
        "list_nearby",
        json!({"objects": [{"ball_id": "ast-1", "category_name": "Asteroid", "type_name": "Silicate", "distance": 1_500.0}]}),
    );
    client.set_default(
        "get_direction",
        json!({"direction": [1.0, 0.0, 0.0], "centre_distance": 1_700.0, "distance": 1_500.0}),
    );
    client.set_default("get_collision_shapes", json!({"shapes": []}));
    client.set_default("fly_to", json!({"ok": true}));
    client.set_default("stop", json!({"ok": true}));

    let cfg = DaemonConfig {
        stack_file: dir.join("missing.toml"),
        control_file: ctrl_path.clone(),
        status_file: status_path.clone(),
        atlas_path: Some(dir.join("atlas.json")),
        overlay_path: None,
        duel_policy_path: None,
        shields_path: None,
        auto_update_fetcher: None,
        hooks: Vec::new(),
        detour_hook: None,
        render_off: false,
        tick_interval: Duration::ZERO,
        max_ticks: 10,
    };
    let rep = run_arbiter_daemon_session(
        &mut client,
        &cfg,
        &RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        },
        0,
        EventSignals::new(),
        LeaseHeartbeat::new(),
    )
    .await
    .unwrap();

    assert!(rep.stopped_cleanly);
    assert!(rep.ticks >= 2, "swap must defer past tick 1 active escape");
    assert!(
        rep.stop_reason.as_deref().is_some_and(|r| r.starts_with("swap:")),
        "{:?}",
        rep.stop_reason
    );
    assert!(!ctrl_path.exists(), "swap control file must be cleared on handoff");
    assert!(state_path.exists(), "daemon_state.json must be flushed before swap exit");
    let st = crate::daemon::read_daemon_status(&status_path).unwrap().unwrap();
    assert_eq!(st.state, "ready_for_swap");

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn arbiter_emits_mode_transitions_craft_decisions_beam_overview_and_reloads_overlay() {
    let dir = temp_dir("watch_parity");
    let log_path = dir.join("watch.ndjson");
    let overlay_path = dir.join("overlay.toml");
    let stack_path = dir.join("stack.toml");
    let craft_path = dir.join("craft.json");
    std::fs::write(&overlay_path, "avoid_pilots = []\n").unwrap();
    let craft = r#"[{"do": "craft", "module": "Emergency Printer", "recipe_id": 77, "runs": 1, "keep": ["Platinoids"]}]"#;
    std::fs::write(&craft_path, declared(craft)).unwrap();
    crate::stack::save_stack_file(
        &stack_path,
        &crate::stack::StackFile {
            format: 1,
            missions: vec![crate::stack::StackFileEntry {
                assignment_id: None,
                id: "salves".into(),
                priority: 2,
                path: craft_path.display().to_string(),
                params: BTreeMap::new(),
            }],
        },
    )
    .unwrap();

    let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-daemon").unwrap();
    let mut raw = MockClient::new();
    raw.set_default(
        "get_ship_state",
        json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
    );
    raw.set_default(
        "get_temperature",
        json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
    );
    raw.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
    raw.set_default(
        "get_vitals",
        json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
    );
    raw.set_default("list_ships", json!({"ships": []}));
    raw.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
    raw.set_default("get_flight_input", json!({"guided": {"flight": null}}));
    raw.set_default("get_cast_status", json!({"plotted": false}));
    raw.set_default("list_abilities", json!({"ship_powered": true, "abilities": []}));
    raw.set_default("get_beam_state", json!({"firing": false}));
    raw.set_default("list_overview", json!({"objects": []}));
    raw.set_default(
        "list_modules",
        json!({"modules": [{"module_id": 55, "type_name": "Cutting Laser"}]}),
    );
    let stacks = gmind_testgame::stock_up(&mut raw, 77);
    raw.set_default("list_landmarks", json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}));
    raw.set_default("list_nearby", json!({"objects": []}));
    raw.push_reply(
        "list_industry",
        json!({"modules": [{"module_id": 11, "name": "Emergency Printer", "job": {"state": "idle"}}]}),
    );
    raw.set_default(
        "list_industry",
        json!({"modules": [{"module_id": 11, "name": "Emergency Printer", "job": {"state": "ready"}}]}),
    );
    raw.set_default("start_job", json!({"ok": true}));
    raw.set_default("collect_output", json!({"ok": true}));

    let mut logged = crate::telemetry::LoggingClient::new(raw, sink.clone());
    let cfg = DaemonConfig {
        stack_file: stack_path,
        control_file: dir.join("daemon.control.json"),
        status_file: dir.join("daemon.status.json"),
        atlas_path: Some(dir.join("atlas.json")),
        overlay_path: Some(overlay_path),
        duel_policy_path: None,
        shields_path: None,
        auto_update_fetcher: None,
        hooks: Vec::new(),
        detour_hook: None,
        render_off: false,
        tick_interval: Duration::ZERO,
        max_ticks: 32,
    };
    let signals = EventSignals::new();
    let _rep = run_arbiter_daemon_session(
        &mut logged,
        &cfg,
        &RunOptions {
            poll_interval: Duration::ZERO,
            log: Some(sink.clone()),
            ..RunOptions::default()
        },
        0,
        signals,
        LeaseHeartbeat::new(),
    )
    .await
    .unwrap();
    sink.flush();
    drop(logged);
    drop(sink);

    let body = std::fs::read_to_string(&log_path).unwrap();
    let records: Vec<Value> = body.lines().map(|line| serde_json::from_str(line).unwrap()).collect();
    let poll = |name: &str, args: Value| records.iter().any(|v| v["kind"] == "poll" && v["name"] == name && v["args"] == args);
    assert!(poll("get_beam_state", json!({"module_id":55})));
    assert!(poll("start_job", json!({"item_ids":stacks,"module_id":11,"recipe_id":77,"runs":1})));
    assert!(poll("collect_output", json!({"module_id":11})));
    let accepted = records.iter().find(|r| r["name"] == "command_accepted" && r["payload"]["command"] == "start_job").unwrap();
    let finished = records.iter().find(|r| r["name"] == "step_completed" && r["step_id"] == accepted["step_id"]).unwrap();
    assert!(accepted["seq"].as_u64().unwrap() < finished["seq"].as_u64().unwrap());
    assert!(records.iter().any(|r| r["name"]=="collect_output" && r["step_id"] == accepted["step_id"] && r["action_id"] != accepted["action_id"]));
    assert!(!body.contains("\"name\":\"list_overview\""), "passive reads must not run on the controller");
    assert!(body.contains("\"from\":\"Rest\",\"to\":\"Mission\""), "{body}");
    assert!(body.contains("\"kind\":\"decision\",\"name\":\"craft_started\""), "{body}");
    assert!(body.contains("\"kind\":\"decision\",\"name\":\"crafted\""), "{body}");

    let state_path = dir.join("daemon_state.json");
    assert!(state_path.exists(), "daemon_state.json must be saved");
    let persisted = ArbiterState::load(&state_path).unwrap();
    assert!(
        persisted.active_jobs.is_empty(),
        "CollectCraft must clear active_jobs in daemon_state.json, found {:?}",
        persisted.active_jobs
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn emergency_park_preempts_missions_flies_to_nearest_shade_and_holds() {
    let dir = temp_dir("park_now");
    let ctrl_path = dir.join("daemon.control.json");
    let status_path = dir.join("daemon.status.json");
    let stack_path = dir.join("stack.toml");
    let travel_path = dir.join("travel.json");
    std::fs::write(&travel_path, declared(r#"[{"do": "flight", "to": "point", "point": [90000.0, 0.0, 0.0]}]"#)).unwrap();
    crate::stack::save_stack_file(
        &stack_path,
        &crate::stack::StackFile {
            format: 1,
            missions: vec![crate::stack::StackFileEntry {
                assignment_id: None,
                id: "far-trip".into(),
                priority: 1,
                path: travel_path.display().to_string(),
                params: BTreeMap::new(),
            }],
        },
    )
    .unwrap();
    crate::daemon::write_park_request(&ctrl_path, "alarm triggered").unwrap();

    let mut client = MockClient::new();
    client.set_default(
        "get_ship_state",
        json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [10_000.0, 0.0, 0.0], "speed": 20.0}),
    );
    // Tick 1: sunlit -> park flies to nearest shade behind ast-1.
    // Tick 2: shaded and moving -> park issues Stop and transitions to parked_in_shade.
    client.push_reply(
        "get_temperature",
        json!({"external": 480.0, "internal": 200.0, "overheat_at": 500.0}),
    );
    client.set_default(
        "get_temperature",
        json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
    );
    client.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
    client.set_default(
        "get_vitals",
        json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
    );
    client.set_default("list_ships", json!({"ships": []}));
    client.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
    client.set_default("get_flight_input", json!({"guided": {"flight": null}}));
    client.set_default("get_cast_status", json!({"plotted": false}));
    client.set_default("list_abilities", json!({"ship_powered": true, "abilities": []}));
    client.set_default("list_modules", json!({"modules": []}));
    client.set_default("list_cargo", json!({"items": []}));
    client.set_default("list_overview", json!({"objects": []}));
    client.set_default("list_landmarks", json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}));
    client.set_default(
        "list_nearby",
        json!({"objects": [{"ball_id": "ast-1", "category_name": "Asteroid", "type_name": "Silicate", "distance": 1_500.0}]}),
    );
    client.set_default(
        "get_direction",
        json!({"direction": [1.0, 0.0, 0.0], "centre_distance": 1_700.0, "distance": 1_500.0}),
    );
    client.set_default("get_collision_shapes", json!({"shapes": []}));
    client.set_default("fly_to", json!({"ok": true}));
    client.set_default("stop", json!({"ok": true}));

    let cfg = DaemonConfig {
        stack_file: stack_path,
        control_file: ctrl_path.clone(),
        status_file: status_path.clone(),
        atlas_path: Some(dir.join("atlas.json")),
        overlay_path: None,
        duel_policy_path: None,
        shields_path: None,
        auto_update_fetcher: None,
        hooks: Vec::new(),
        detour_hook: None,
        render_off: false,
        tick_interval: Duration::ZERO,
        max_ticks: 2,
    };
    let _rep = run_arbiter_daemon_session(
        &mut client,
        &cfg,
        &RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        },
        0,
        EventSignals::new(),
        LeaseHeartbeat::new(),
    )
    .await
    .unwrap();

    let fly_calls: Vec<_> = client.history().iter().filter(|c| c.command == "fly_to").collect();
    assert!(!fly_calls.is_empty(), "park while sunlit must fly to nearest certified shade");
    assert!(
        fly_calls.iter().all(|c| c.arguments["x"].as_f64().unwrap_or(0.0) < 50_000.0),
        "park must preempt the 90 km mission destination: {fly_calls:?}"
    );
    assert!(client.history().iter().any(|c| c.command == "stop"), "park in shade must stop");
    let persisted = ArbiterState::load(&dir.join("daemon_state.json")).unwrap();
    assert!(persisted.goals.is_empty(), "park must clear active mission goals");
    assert!(ctrl_path.exists(), "park control file must remain active until cleared");

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn idle_arbiter_refuels_from_cargo_restores_power_and_alarms_on_low_fuel_reserve() {
    let dir = temp_dir("fuel_guard");
    let log_path = dir.join("watch.ndjson");
    let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-daemon").unwrap();

    let mut raw = MockClient::new();
    raw.set_default(
        "get_ship_state",
        json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
    );
    raw.set_default(
        "get_temperature",
        json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
    );
    raw.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
    // Tick 1: bays dry (0 kg) + ship unpowered; after refuel bays are 200 kg so tick 2 restores power,
    // while total fuel (200 + 100 = 300 kg < 500 kg reserve) emits decision/fuel_low.
    raw.push_reply(
        "get_vitals",
        json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 0.0}),
    );
    raw.set_default(
        "get_vitals",
        json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 200.0}),
    );
    raw.set_default("list_ships", json!({"ships": []}));
    raw.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
    raw.set_default("get_flight_input", json!({"guided": {"flight": null}}));
    raw.set_default("get_cast_status", json!({"plotted": false}));
    raw.set_default("list_abilities", json!({"ship_powered": false, "abilities": []}));
    raw.set_default("list_modules", json!({"modules": []}));
    raw.set_default(
        "list_cargo",
        json!({"items": [{"item_id": 5001, "type_name": "D-Fuel", "type_id": 98667, "is_fuel": true, "quantity": 100.0}]}),
    );
    raw.set_default("list_overview", json!({"objects": []}));
    raw.set_default("list_landmarks", json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}));
    raw.set_default("list_nearby", json!({"objects": []}));
    raw.set_default("refuel", json!({"loads": 1, "pending": false}));
    raw.set_default("set_ship_power", json!({"ok": true}));

    let mut logged = crate::telemetry::LoggingClient::new(raw, sink.clone());
    let cfg = DaemonConfig {
        stack_file: dir.join("missing.toml"),
        control_file: dir.join("daemon.control.json"),
        status_file: dir.join("daemon.status.json"),
        atlas_path: Some(dir.join("atlas.json")),
        overlay_path: None,
        duel_policy_path: None,
        shields_path: None,
        auto_update_fetcher: None,
        hooks: Vec::new(),
        detour_hook: None,
        render_off: false,
        tick_interval: Duration::ZERO,
        max_ticks: 2,
    };
    let _rep = run_arbiter_daemon_session(
        &mut logged,
        &cfg,
        &RunOptions {
            poll_interval: Duration::ZERO,
            log: Some(sink.clone()),
            ..RunOptions::default()
        },
        0,
        EventSignals::new(),
        LeaseHeartbeat::new(),
    )
    .await
    .unwrap();
    sink.flush();
    let inner = logged.into_inner();
    drop(sink);

    assert!(inner.history().iter().any(|c| c.command == "refuel" && c.arguments == json!({"item_id": 5001})));
    assert!(inner.history().iter().any(|c| c.command == "set_ship_power" && c.arguments == json!({"on": true})));
    let body = std::fs::read_to_string(&log_path).unwrap();
    assert!(body.contains("\"goal_id\":\"P1:fuel_guard\"") && body.contains("\"goal_id\":\"P1:power\""), "{body}");
    assert!(body.contains("\"kind\":\"decision\",\"name\":\"fuel_low\""), "{body}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn arbiter_drops_failing_goal_with_goal_failed_and_reconciles_stack_removals() {
    let dir = temp_dir("fail_reconcile");
    let log_path = dir.join("watch.ndjson");
    let status_path = dir.join("daemon.status.json");
    let stack_path = dir.join("stack.toml");
    let bad_cast = dir.join("bad_cast.json");
    let keep_travel = dir.join("keep_travel.json");
    std::fs::write(&bad_cast, declared(r#"[{"do": "cast", "point": [100000.0, 0.0, 0.0]}]"#)).unwrap();
    std::fs::write(&keep_travel, declared(r#"[{"do": "flight", "to": "point", "point": [90000.0, 0.0, 0.0]}]"#)).unwrap();
    crate::stack::save_stack_file(
        &stack_path,
        &crate::stack::StackFile {
            format: 1,
            missions: vec![
                crate::stack::StackFileEntry {
                    assignment_id: None,
                    id: "bad-cast".into(),
                    priority: 1,
                    path: bad_cast.display().to_string(),
                    params: BTreeMap::new(),
                },
                crate::stack::StackFileEntry {
                    assignment_id: None,
                    id: "long-route".into(),
                    priority: 2,
                    path: keep_travel.display().to_string(),
                    params: BTreeMap::new(),
                },
            ],
        },
    )
    .unwrap();

    let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-daemon").unwrap();
    let mut raw = MockClient::new();
    raw.set_default(
        "get_ship_state",
        json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
    );
    raw.set_default(
        "get_temperature",
        json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
    );
    raw.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
    raw.set_default(
        "get_vitals",
        json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 500.0}),
    );
    raw.set_default("list_ships", json!({"ships": []}));
    raw.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
    raw.set_default("get_flight_input", json!({"guided": {"flight": null}}));
    raw.set_default("get_cast_status", json!({"plotted": false}));
    raw.set_default("list_abilities", json!({"ship_powered": true, "abilities": []}));
    raw.set_default("list_modules", json!({"modules": []}));
    raw.set_default("list_cargo", json!({"items": []}));
    raw.set_default("list_overview", json!({"objects": []}));
    raw.set_default("list_landmarks", json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}));
    raw.set_default("list_nearby", json!({"objects": []}));
    raw.set_default("fly_to", json!({"ok": true}));
    // Force invalid_params on get_cast_quote so bad-cast drops immediately on attempt 1!
    raw.push_error(
        "get_cast_quote",
        gmind_client::GameError::new(-32602, "invalid_params", "bad cast param"),
    );

    let mut logged = crate::telemetry::LoggingClient::new(raw, sink.clone());
    let cfg = DaemonConfig {
        stack_file: stack_path.clone(),
        control_file: dir.join("daemon.control.json"),
        status_file: status_path.clone(),
        atlas_path: Some(dir.join("atlas.json")),
        overlay_path: None,
        duel_policy_path: None,
        shields_path: None,
        auto_update_fetcher: None,
        hooks: Vec::new(),
        detour_hook: None,
        render_off: false,
        tick_interval: Duration::ZERO,
        max_ticks: 2,
    };
    let _ = run_arbiter_daemon_session(
        &mut logged,
        &cfg,
        &RunOptions {
            poll_interval: Duration::ZERO,
            log: Some(sink.clone()),
            ..RunOptions::default()
        },
        0,
        EventSignals::new(),
        LeaseHeartbeat::new(),
    )
    .await
    .unwrap();
    sink.flush();

    let state_after_fail = ArbiterState::load(&dir.join("daemon_state.json")).unwrap();
    assert!(
        !state_after_fail.goals.iter().any(|g| g.id == "bad-cast"),
        "fatal invalid_params must drop failing goal immediately"
    );
    assert!(
        state_after_fail.goals.iter().any(|g| g.id == "long-route"),
        "other valid goals stay active"
    );
    let body = std::fs::read_to_string(&log_path).unwrap();
    assert!(body.contains("\"kind\":\"decision\",\"name\":\"goal_failed\""), "{body}");
    let removals = || {
        let removed = decisions(&log_path).into_iter().filter(|r| r["name"] == "goal_removed");
        removed.map(|r| r["payload"].clone()).collect::<Vec<_>>()
    };
    assert_eq!(removals(), [json!(null); 0], "a failed goal is not a removed one");

    // Now empty stack.toml (missions = []) -> declarative reconciliation must remove long-route!
    crate::stack::save_stack_file(
        &stack_path,
        &crate::stack::StackFile {
            format: 1,
            missions: vec![],
        },
    )
    .unwrap();
    let _ = run_arbiter_daemon_session(
        &mut logged,
        &cfg,
        &RunOptions {
            poll_interval: Duration::ZERO,
            log: Some(sink.clone()),
            ..RunOptions::default()
        },
        0,
        EventSignals::new(),
        LeaseHeartbeat::new(),
    )
    .await
    .unwrap();
    let state_after_empty = ArbiterState::load(&dir.join("daemon_state.json")).unwrap();
    assert!(
        state_after_empty.goals.is_empty(),
        "emptying stack.toml must remove active goals from daemon_state.json"
    );
    sink.flush();
    let rows = operations(&log_path);
    for name in ["action_failed", "step_failed", "mission_failed"] {
        assert!(rows.iter().any(|r| r["mission"]=="bad-cast" && r["name"]==name),"{name}");
    }
    assert!(rows.iter().any(|r|r["mission"]=="long-route" && r["name"]=="mission_cancelled"));
    let reason = "removed from stack manifest";
    assert_eq!(removals(), [json!({"goal_id": "long-route", "reason": reason})]);

    drop(logged);
    drop(sink);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn arbiter_preemptively_prints_field_fuel_and_logs_fuel_headroom() {
    let dir = temp_dir("preemptive_fuel");
    let log_path = dir.join("watch.ndjson");
    let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-daemon").unwrap();

    let mut raw = MockClient::new();
    raw.set_default(
        "get_ship_state",
        json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 30_000_002, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
    );
    raw.set_default(
        "get_temperature",
        json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
    );
    raw.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
    raw.set_default(
        "get_vitals",
        json!({"hull_hp": 2100.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 257.0, "fuel": 350.0}),
    );
    raw.set_default("list_ships", json!({"ships": []}));
    raw.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
    raw.set_default("get_flight_input", json!({"guided": {"flight": null}}));
    raw.set_default("get_cast_status", json!({"plotted": false}));
    raw.set_default("list_abilities", json!({"ship_powered": true, "modules": []}));
    raw.set_default("list_modules", json!({"modules": []}));
    raw.set_default(
        "list_cargo",
        json!({"items": [
            {"type_name": "D-Fuel", "type_id": 98667, "is_fuel": true, "quantity": 100.0},
            {"type_name": "Oxidiser", "type_id": 98215, "quantity": 45.0},
            {"type_name": "Organics", "type_id": 96697, "quantity": 600.0}
        ]}),
    );
    raw.push_reply(
        "list_industry",
        json!({"modules": [{"module_id": 88, "name": "Emergency Printer", "job": {"state": "idle"}}]}),
    );
    raw.set_default(
        "list_industry",
        json!({"modules": [{"module_id": 88, "name": "Emergency Printer", "job": {"state": "ready"}}]}),
    );
    raw.set_default("list_overview", json!({"objects": []}));
    raw.set_default("list_landmarks", json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}));
    raw.set_default("list_nearby", json!({"objects": []}));
    raw.set_default("start_job", json!({"ok": true}));
    raw.set_default("collect_output", json!({"ok": true}));

    let mut overlay = LocalOverlay::default();
    overlay.fuel.home_system_id = Some(30_000_001);
    overlay.fuel.return_casts_from_away = Some(4);
    overlay.fuel.per_cast_fuel_kg = Some(170.0);
    overlay.fuel.escape_reserve_kg = Some(200.0);

    let mut logged = crate::telemetry::LoggingClient::new(raw, sink.clone());
    let cfg = DaemonConfig {
        stack_file: dir.join("missing.toml"),
        control_file: dir.join("daemon.control.json"),
        status_file: dir.join("daemon.status.json"),
        atlas_path: Some(dir.join("atlas.json")),
        overlay_path: None,
        duel_policy_path: None,
        shields_path: None,
        auto_update_fetcher: None,
        hooks: Vec::new(),
        detour_hook: None,
        render_off: false,
        tick_interval: Duration::ZERO,
        max_ticks: 2,
    };
    let signals = EventSignals::new();
    let _rep = run_arbiter_daemon_session(
        &mut logged,
        &cfg,
        &RunOptions {
            poll_interval: Duration::ZERO,
            log: Some(sink.clone()),
            ..RunOptions::by(overlay)
        },
        0,
        signals,
        LeaseHeartbeat::new(),
    )
    .await
    .unwrap();
    sink.flush();
    let inner = logged.into_inner();
    drop(sink);

    assert!(
        inner.history().iter().any(|c| c.command == "start_job"
            && c.arguments["module_id"] == json!(88)
            && c.arguments["recipe_id"] == json!(RECIPE_FIELD_FUEL_ID)
            && c.arguments["runs"].as_u64().is_some_and(|r| (1..=5).contains(&r))),
        "expected pre-emptive r300 Field Fuel print on Emergency Printer: {:?}",
        inner.history()
    );
    let body = std::fs::read_to_string(&log_path).unwrap();
    assert!(body.contains("\"name\":\"fuel_headroom\""), "{body}");
    assert!(body.contains("\"goal_id\":\"P1:fuel_print\""), "{body}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn bingo_fuel_refuses_outbound_cast_and_auto_queues_configured_home_mission() {
    let dir = temp_dir("bingo_home");
    let log_path = dir.join("watch.ndjson");
    let stack_path = dir.join("stack.toml");
    let survey_path = dir.join("survey.json");
    let home_path = dir.join("home.json");
    std::fs::write(&survey_path, declared(r#"[{"do": "cast", "target_id": 600001}]"#)).unwrap();
    std::fs::write(&home_path, declared(r#"[{"do": "wait", "seconds": 1}]"#)).unwrap();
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

    let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-daemon").unwrap();
    let mut raw = MockClient::new();
    raw.set_default(
        "get_ship_state",
        json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 30_000_002, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
    );
    raw.set_default(
        "get_temperature",
        json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
    );
    raw.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
    // Away system with 700 kg fuel (0 cargo): 4 return casts * 170 + 200 escape = 880 kg floor.
    raw.set_default(
        "get_vitals",
        json!({"hull_hp": 2100.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 257.0, "fuel": 700.0}),
    );
    raw.set_default("list_ships", json!({"ships": []}));
    raw.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
    raw.set_default("get_flight_input", json!({"guided": {"flight": null}}));
    raw.set_default("get_cast_status", json!({"plotted": false}));
    raw.set_default("list_abilities", json!({"ship_powered": true, "modules": []}));
    raw.set_default("list_modules", json!({"modules": []}));
    raw.set_default("list_cargo", json!({"items": []}));
    raw.set_default("list_overview", json!({"objects": []}));
    raw.set_default("list_landmarks", json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}));
    raw.set_default("list_nearby", json!({"objects": []}));
    raw.set_default(
        "get_cast_quote",
        json!({"castable": true, "arrival": 1.0, "fuel_kg": 170.0, "landing_spread": 50.0, "external_k": 2.7}),
    );
    raw.set_default("cast_plot", json!({"ok": true}));

    let mut overlay = LocalOverlay::default();
    overlay.fuel.home_system_id = Some(30_000_001);
    overlay.fuel.home_mission = Some(home_path.display().to_string());
    overlay.fuel.return_casts_from_away = Some(4);
    overlay.fuel.escape_reserve_kg = Some(200.0);

    let mut logged = crate::telemetry::LoggingClient::new(raw, sink.clone());
    let cfg = DaemonConfig {
        stack_file: stack_path,
        control_file: dir.join("daemon.control.json"),
        status_file: dir.join("daemon.status.json"),
        atlas_path: Some(dir.join("atlas.json")),
        overlay_path: None,
        duel_policy_path: None,
        shields_path: None,
        auto_update_fetcher: None,
        hooks: Vec::new(),
        detour_hook: None,
        render_off: false,
        tick_interval: Duration::ZERO,
        max_ticks: 2,
    };
    let _rep = run_arbiter_daemon_session(
        &mut logged,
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
    let inner = logged.into_inner();
    drop(sink);

    // Cast MUST NOT have been plotted (refused at bingo_fuel before cast_plot!).
    assert!(
        !inner.history().iter().any(|c| c.command == "cast_plot"),
        "bingo fuel must refuse outbound cast before cast_plot"
    );
    let body = std::fs::read_to_string(&log_path).unwrap();
    assert!(body.contains("\"name\":\"bingo_fuel\""), "{body}");
    assert!(body.contains("\"name\":\"bingo_home_queued\""), "{body}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn escape_resolved_drop_foreground_emits_goal_failed_and_logs_sunlit_harvest_search() {
    let dir = temp_dir("escape_drop_goal_failed");
    let log_path = dir.join("watch.ndjson");
    let status_path = dir.join("daemon.status.json");
    let stack_path = dir.join("stack.toml");
    let harvest_path = dir.join("harvest.json");
    let harvest = r#"[{"do": "harvest", "kind": "Ingot", "stock": 100.0, "yields": {"Tetrataenite": 1.0}}]"#;
    std::fs::write(&harvest_path, declared(harvest)).unwrap();
    crate::stack::save_stack_file(
        &stack_path,
        &crate::stack::StackFile {
            format: 1,
            missions: vec![crate::stack::StackFileEntry {
                assignment_id: None,
                id: "survey-hot-site".into(),
                priority: 1,
                path: harvest_path.display().to_string(),
                params: BTreeMap::new(),
            }],
        },
    )
    .unwrap();

    let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-daemon").unwrap();
    let mut raw = MockClient::new();
    raw.set_default(
        "get_ship_state",
        json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 30_000_002, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
    );
    // Tick 1: extreme 1,100 K sunlight + internal 470 K (Inflight heat escape, drops foreground).
    // Tick 2: shaded (2.7 K) + cool (120 K) -> EscapeTick::Resolved { drop_foreground: true }.
    raw.push_reply(
        "get_temperature",
        json!({"external": 1100.0, "internal": 470.0, "overheat_at": 500.0}),
    );
    raw.set_default(
        "get_temperature",
        json!({"external": 2.7, "internal": 120.0, "overheat_at": 500.0}),
    );
    raw.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
    raw.set_default(
        "get_vitals",
        json!({"hull_hp": 2100.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 257.0, "fuel": 800.0}),
    );
    raw.set_default("list_ships", json!({"ships": []}));
    raw.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
    raw.set_default("get_flight_input", json!({"guided": {"flight": null}}));
    raw.set_default("get_cast_status", json!({"plotted": false}));
    raw.set_default("list_abilities", json!({"ship_powered": true, "modules": []}));
    raw.set_default("list_modules", json!({"modules": []}));
    let salve = json!({"items": [{"item_id": 7, "type_name": "Thermal Salve", "quantity": 1}]});
    raw.set_default("list_cargo", salve);
    raw.set_default("use_item", json!({"used": true}));
    raw.set_default("list_overview", json!({"objects": []}));
    raw.set_default("list_landmarks", json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}));
    raw.set_default(
        "list_nearby",
        json!({"objects": [{"ball_id": "grist-1", "type_name": "Grist", "group_name": "Asteroid", "distance": 6_000.0}]}),
    );
    raw.set_default(
        "list_signatures",
        json!({"signatures": [{"scan_id": "-1000000000000000099", "title": "Belt", "distance": 260_000.0}]}),
    );
    raw.set_default("stop", json!({"ok": true}));

    let mut logged = crate::telemetry::LoggingClient::new(raw, sink.clone());
    let cfg = DaemonConfig {
        stack_file: stack_path,
        control_file: dir.join("daemon.control.json"),
        status_file: status_path.clone(),
        atlas_path: Some(dir.join("atlas.json")),
        overlay_path: None,
        duel_policy_path: None,
        shields_path: None,
        auto_update_fetcher: None,
        hooks: Vec::new(),
        detour_hook: None,
        render_off: false,
        tick_interval: Duration::ZERO,
        max_ticks: 2,
    };
    let _rep = run_arbiter_daemon_session(
        &mut logged,
        &cfg,
        &RunOptions {
            poll_interval: Duration::ZERO,
            auto_resume: false,
            log: Some(sink.clone()),
            ..RunOptions::default()
        },
        0,
        EventSignals::new(),
        LeaseHeartbeat::new(),
    )
    .await
    .unwrap();
    sink.flush();
    drop(logged);
    drop(sink);

    let body = std::fs::read_to_string(&log_path).unwrap();
    assert!(operations(&log_path).iter().any(|r|r["name"]=="mission_preempted_by_safety"));
    assert!(body.contains("\"name\":\"harvest_search\""), "sunlit heat escape must still log harvest_search: {body}");
    assert!(body.contains("\"Grist\":1"), "{body}");
    assert!(body.contains("\"name\":\"goal_failed\""), "displaced foreground goal must emit goal_failed: {body}");
    assert!(body.contains("\"goal_id\":\"survey-hot-site\""), "{body}");
    assert!(body.contains("displaced by escape"), "{body}");

    let st = crate::daemon::read_daemon_status(&status_path).unwrap().unwrap();
    assert_eq!(st.last_event.as_deref(), Some("goal_failed: survey-hot-site"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn bingo_fuel_with_home_mission_route_queues_go_home_automatically() {
    let dir = temp_dir("bingo_home_route");
    let log_path = dir.join("watch.ndjson");
    let stack_path = dir.join("stack.toml");
    let survey_path = dir.join("survey.json");
    std::fs::write(&survey_path, declared(r#"[{"do": "cast", "target_id": 600001}]"#)).unwrap();
    crate::stack::save_stack_file(
        &stack_path,
        &crate::stack::StackFile {
            format: 1,
            missions: vec![crate::stack::StackFileEntry {
                assignment_id: None,
                id: "survey-away".into(),
                priority: 2,
                path: survey_path.display().to_string(),
                params: BTreeMap::new(),
            }],
        },
    )
    .unwrap();

    let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-daemon").unwrap();
    let mut raw = MockClient::new();
    raw.set_default(
        "get_ship_state",
        json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 30_000_003, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
    );
    raw.set_default(
        "get_temperature",
        json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
    );
    raw.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
    raw.set_default(
        "get_vitals",
        json!({"hull_hp": 2100.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 257.0, "fuel": 700.0}),
    );
    raw.set_default("list_ships", json!({"ships": []}));
    raw.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
    raw.set_default("get_flight_input", json!({"guided": {"flight": null}}));
    raw.set_default("get_cast_status", json!({"plotted": false}));
    raw.set_default("list_abilities", json!({"ship_powered": true, "modules": []}));
    raw.set_default("list_modules", json!({"modules": []}));
    raw.set_default("list_cargo", json!({"items": []}));
    raw.set_default("list_overview", json!({"objects": []}));
    raw.set_default("list_landmarks", json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}));
    raw.set_default("list_nearby", json!({"objects": []}));
    raw.set_default(
        "get_cast_quote",
        json!({"castable": true, "arrival": 1.0, "fuel_kg": 170.0, "landing_spread": 50.0, "external_k": 2.7}),
    );
    raw.set_default("cast_plot", json!({"ok": true}));

    let mut overlay = LocalOverlay::default();
    overlay.fuel.home_system_id = Some(30_000_001);
    overlay.fuel.home_system_name = Some("SYS-HOME".into());
    overlay.fuel.home_point = Some([10_000.0, 0.0, 0.0]);
    overlay.fuel.home_mission = Some("route".into());
    overlay.fuel.return_casts_from_away = Some(4);
    overlay.fuel.escape_reserve_kg = Some(200.0);

    let mut logged = crate::telemetry::LoggingClient::new(raw, sink.clone());
    let cfg = DaemonConfig {
        stack_file: stack_path,
        control_file: dir.join("daemon.control.json"),
        status_file: dir.join("daemon.status.json"),
        atlas_path: Some(dir.join("atlas.json")),
        overlay_path: None,
        duel_policy_path: None,
        shields_path: None,
        auto_update_fetcher: None,
        hooks: Vec::new(),
        detour_hook: None,
        render_off: false,
        tick_interval: Duration::ZERO,
        max_ticks: 1,
    };
    let _rep = run_arbiter_daemon_session(
        &mut logged,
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
    drop(logged);
    drop(sink);

    let body = std::fs::read_to_string(&log_path).unwrap();
    assert!(body.contains("\"name\":\"bingo_fuel\""), "{body}");
    assert!(body.contains("\"name\":\"bingo_home_queued\""), "{body}");
    assert!(body.contains("\"mode\":\"route\""), "{body}");

    let st = ArbiterState::load(&dir.join("daemon_state.json")).unwrap();
    assert!(
        st.goals.iter().any(|g| g.id == "bingo-home"
            && matches!(&g.goal, GoalKind::DelegatedStep { step, .. } if matches!(step.as_ref(), Step::Flight(FlightTo::Home { .. })))),
        "expected bingo-home GoHome goal in daemon_state.json: {:?}",
        st.goals
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn a_session_claims_the_lease_to_act_and_ends_without_acting_once_it_is_lost() {
    let dir = temp_dir("lease_gone");
    let mut client = MockClient::new();
    client.set_default(
        "get_ship_state",
        json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
    );
    client.set_default(
        "get_temperature",
        json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
    );
    client.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
    client.set_default(
        "get_vitals",
        json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 100.0}),
    );
    client.set_default("list_ships", json!({"ships": []}));
    client.set_default(
        "list_cargo",
        json!({"items": [{"item_id": 5001, "type_name": "D-Fuel", "type_id": 98667, "quantity": 100.0}]}),
    );
    client.set_default("refuel", json!({"loads": 1, "pending": false}));
    let cfg = DaemonConfig {
        stack_file: dir.join("missing.toml"),
        control_file: dir.join("daemon.control.json"),
        status_file: dir.join("daemon.status.json"),
        atlas_path: None,
        overlay_path: None,
        duel_policy_path: None,
        shields_path: None,
        auto_update_fetcher: None,
        hooks: Vec::new(),
        detour_hook: None,
        render_off: false,
        tick_interval: Duration::ZERO,
        max_ticks: 1,
    };
    let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
    let refuels = |c: &MockClient| c.history().iter().filter(|r| r.command == "refuel").count();

    // A ship this low on fuel is refuelled at once.
    client.set_holds_lease(false);
    run_arbiter_daemon_session(
        &mut client,
        &cfg,
        &opts,
        0,
        EventSignals::new(),
        LeaseHeartbeat::new(),
    )
    .await
    .unwrap();
    let sent = refuels(&client);
    assert!(sent > 0 && client.holds_lease());

    // Nothing would renew it any more.
    let heartbeat = LeaseHeartbeat::new();
    heartbeat.mark_lost();
    let err = run_arbiter_daemon_session(
        &mut client,
        &cfg,
        &opts,
        0,
        EventSignals::new(),
        heartbeat,
    )
    .await
    .unwrap_err();
    assert!(err.to_string().contains("writer lease"), "{err:#}");
    assert_eq!(refuels(&client), sent);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn safe_only_auto_swap_respects_shade_rest_casts_and_trusted_players() {
    use crate::daemon::{read_daemon_status, write_swap_request_with};

    let run_case_overlay = |external_k: f64, ships: Value, cast_plotted: bool, overlay: LocalOverlay| async move {
        let dir = temp_dir("safe_only_swap");
        let control = dir.join("daemon.control.json");
        let status = dir.join("daemon.status.json");
        write_swap_request_with(&control, "auto-update to edge-test", true).unwrap();

        let mut client = MockClient::new();
        client.set_holds_lease(true);
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 1, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
        );
        client.set_default("get_temperature", json!({"external": external_k, "internal": 40.0, "overheat_at": 500.0}));
        client.set_default("get_shell_status", json!({"shell_points": 0.0, "shell_points_cap": 100.0}));
        client.set_default("get_vitals", json!({"hull_hp": 2100.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 500.0}));
        client.set_default("list_ships", ships);
        client.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
        client.set_default("get_flight_input", json!({"guided": {"flight": null}}));
        client.set_default("get_cast_status", json!({"plotted": cast_plotted}));
        client.set_default("list_abilities", json!({"ship_powered": true, "abilities": [], "modules": []}));
        client.set_default("list_modules", json!({"modules": []}));
        client.set_default("list_cargo", json!({"items": []}));
        client.set_default("get_character_sheet", json!({"character_id": 1001, "tribe_id": null}));

        let cfg = DaemonConfig {
            stack_file: dir.join("missing.toml"),
            control_file: control,
            status_file: status.clone(),
            atlas_path: None,
            overlay_path: None,
            duel_policy_path: None,
            shields_path: None,
            auto_update_fetcher: None,
            hooks: Vec::new(),
            detour_hook: None,
            render_off: false,
            tick_interval: Duration::ZERO,
            max_ticks: 2,
        };
        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::by(overlay) };
        let rep = run_arbiter_daemon_session(
            &mut client,
            &cfg,
            &opts,
            0,
            EventSignals::new(),
            LeaseHeartbeat::new(),
        )
        .await
        .unwrap();
        let st = read_daemon_status(&status).unwrap().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        (rep, st)
    };
    let run_case = |external_k: f64, ships: Value, cast_plotted: bool, never_attack: Vec<u64>| {
        let overlay = LocalOverlay { never_attack: Some(never_attack), ..LocalOverlay::default() };
        run_case_overlay(external_k, ships, cast_plotted, overlay)
    };

    // 1. Clean rest in shade -> hands over cleanly as ready_for_swap.
    let (_, st) = run_case(2.7, json!({"ships": []}), false, vec![]).await;
    assert_eq!(st.state, "ready_for_swap", "clean rest in shade should swap: {st:?}");

    // 2. Sunlit -> refuses safe_only swap.
    let (_, st) = run_case(350.0, json!({"ships": []}), false, vec![]).await;
    assert_ne!(st.state, "ready_for_swap", "sunlit ship must not auto-swap: {st:?}");

    // 3. Cast plotted -> refuses safe_only swap.
    let (_, st) = run_case(2.7, json!({"ships": []}), true, vec![]).await;
    assert_ne!(st.state, "ready_for_swap", "plotted cast must not auto-swap: {st:?}");

    // 4. Harmless stationary stranger nearby -> does NOT block auto-swap.
    let stranger = json!({"ships": [{"ball_id": "p-1", "npc": false, "name": "Hull", "pilot_id": 9999, "pilot_name": "Stranger", "distance": 40_000.0, "speed": 0.0, "targeting_me": false, "attacking_me": false}]});
    let (_, st) = run_case(2.7, stranger.clone(), false, vec![]).await;
    assert_eq!(st.state, "ready_for_swap", "harmless stranger in view must not block auto-swap: {st:?}");

    // 5. Peaceful never_attack player nearby -> ignored, hands over cleanly.
    let trusted = json!({"ships": [{"ball_id": "p-2", "npc": false, "name": "WingHull", "pilot_id": 7777, "pilot_name": "Wingman", "distance": 40_000.0, "speed": 0.0, "targeting_me": false, "attacking_me": false}]});
    let (_, st) = run_case(2.7, trusted, false, vec![7777]).await;
    assert_eq!(st.state, "ready_for_swap", "peaceful never_attack ship should not block auto-swap: {st:?}");

    // 6. never_attack player locking/targeting us -> still blocks auto-swap!
    let locking = json!({"ships": [{"ball_id": "p-2", "npc": false, "name": "WingHull", "pilot_id": 7777, "pilot_name": "Wingman", "distance": 15_000.0, "speed": 0.0, "targeting_me": true, "attacking_me": false}]});
    let (_, st) = run_case(2.7, locking, false, vec![7777]).await;
    assert_ne!(st.state, "ready_for_swap", "locking player must block auto-swap even if never_attack: {st:?}");

    // 7. Distant unresolved/unpiloted hulls beyond 100 km (122 km and 182 km) -> do NOT block auto-swap.
    let far_hulls = json!({"ships": [
        {"ball_id": "p-far-1", "npc": false, "resolved": false, "name": "", "pilot_id": null, "owner_id": null, "distance": 122_000.0, "speed": 0.0, "targeting_me": false, "attacking_me": false},
        {"ball_id": "p-far-2", "npc": false, "resolved": false, "name": "", "pilot_id": null, "owner_id": null, "distance": 182_000.0, "speed": 0.0, "targeting_me": false, "attacking_me": false},
    ]});
    let (_, st) = run_case(2.7, far_hulls, false, vec![]).await;
    assert_eq!(st.state, "ready_for_swap", "distant >100 km ships/hulls must not block auto-swap: {st:?}");

    // 8. Known hostile (avoid_pilots) at 40 km -> still blocks auto-swap.
    let hostile_overlay = LocalOverlay {
        avoid_pilots: vec!["Stranger".into()],
        ..LocalOverlay::default()
    };
    let (_, st) = run_case_overlay(2.7, stranger, false, hostile_overlay).await;
    assert_ne!(st.state, "ready_for_swap", "avoid_pilots hostile must block auto-swap: {st:?}");

    // 9. Closing stranger approaching from 45 km -> 43 km across ticks -> blocks auto-swap.
    {
        let dir = temp_dir("safe_only_closing");
        let control = dir.join("daemon.control.json");
        let status = dir.join("daemon.status.json");
        let mut client = MockClient::new();
        client.set_holds_lease(true);
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 1, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
        );
        client.set_default("get_temperature", json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}));
        client.set_default("get_shell_status", json!({"shell_points": 0.0, "shell_points_cap": 100.0}));
        client.set_default("get_vitals", json!({"hull_hp": 2100.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 500.0}));
        client.push_reply(
            "list_ships",
            json!({"ships": [{"ball_id": "p-9", "npc": false, "name": "Hull", "pilot_id": 9998, "pilot_name": "Approacher", "distance": 45_000.0, "speed": 100.0, "targeting_me": false, "attacking_me": false}]}),
        );
        client.set_default(
            "list_ships",
            json!({"ships": [{"ball_id": "p-9", "npc": false, "name": "Hull", "pilot_id": 9998, "pilot_name": "Approacher", "distance": 43_000.0, "speed": 100.0, "targeting_me": false, "attacking_me": false}]}),
        );
        client.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
        client.set_default("get_flight_input", json!({"guided": {"flight": null}}));
        client.set_default("get_cast_status", json!({"plotted": false}));
        client.set_default("list_abilities", json!({"ship_powered": true, "abilities": [], "modules": []}));
        client.set_default("list_modules", json!({"modules": []}));
        client.set_default("list_cargo", json!({"items": []}));
        client.set_default("get_character_sheet", json!({"character_id": 1001, "tribe_id": null}));
        let cfg = DaemonConfig {
            stack_file: dir.join("missing.toml"),
            control_file: control.clone(),
            status_file: status.clone(),
            atlas_path: None,
            overlay_path: None,
            duel_policy_path: None,
            shields_path: None,
            auto_update_fetcher: None,
            hooks: Vec::new(),
            detour_hook: None,
            render_off: false,
            tick_interval: Duration::ZERO,
            max_ticks: 2,
        };
        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let mut session = Session::begin(
            &mut client,
            Some(&cfg),
            StackWatch::new(cfg.stack_file.clone()),
            &opts,
            0,
            EventSignals::new(),
            LeaseHeartbeat::new(),
        )
        .await;
        // Tick 1 establishes baseline distance (45 km).
        assert!(session.step_once().await.unwrap().is_none());
        // Now request safe_only swap while Approacher closes to 43 km on tick 2.
        write_swap_request_with(&control, "auto-update closing test", true).unwrap();
        assert!(
            session.step_once().await.unwrap().is_none(),
            "closing stranger must block safe_only swap"
        );
        assert!(
            session
                .status
                .last_event
                .as_deref()
                .is_some_and(|ev| ev.contains("closing player")),
            "expected closing player wait reason, got {:?}",
            session.status.last_event
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    // 10. Newly appeared stranger (40 km, 900 m/s) on the same tick as a waiting safe_only swap
    //     request -> blocks on tick 1 while checking motion, then blocks on tick 2 as closing.
    {
        let dir = temp_dir("safe_only_newcomer");
        let control = dir.join("daemon.control.json");
        let status = dir.join("daemon.status.json");
        write_swap_request_with(&control, "manual safe_only swap", true).unwrap();
        let mut client = MockClient::new();
        client.set_holds_lease(true);
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 1, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
        );
        client.set_default("get_temperature", json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}));
        client.set_default("get_shell_status", json!({"shell_points": 0.0, "shell_points_cap": 100.0}));
        client.set_default("get_vitals", json!({"hull_hp": 2100.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 500.0}));
        client.push_reply(
            "list_ships",
            json!({"ships": [{"ball_id": "p-10", "npc": false, "name": "Hull", "pilot_id": 9997, "pilot_name": "Newcomer", "distance": 40_000.0, "speed": 900.0, "targeting_me": false, "attacking_me": false}]}),
        );
        client.set_default(
            "list_ships",
            json!({"ships": [{"ball_id": "p-10", "npc": false, "name": "Hull", "pilot_id": 9997, "pilot_name": "Newcomer", "distance": 39_100.0, "speed": 900.0, "targeting_me": false, "attacking_me": false}]}),
        );
        client.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
        client.set_default("get_flight_input", json!({"guided": {"flight": null}}));
        client.set_default("get_cast_status", json!({"plotted": false}));
        client.set_default("list_abilities", json!({"ship_powered": true, "abilities": [], "modules": []}));
        client.set_default("list_modules", json!({"modules": []}));
        client.set_default("list_cargo", json!({"items": []}));
        client.set_default("get_character_sheet", json!({"character_id": 1001, "tribe_id": null}));
        let cfg = DaemonConfig {
            stack_file: dir.join("missing.toml"),
            control_file: control,
            status_file: status,
            atlas_path: None,
            overlay_path: None,
            duel_policy_path: None,
            shields_path: None,
            auto_update_fetcher: None,
            hooks: Vec::new(),
            detour_hook: None,
            render_off: false,
            tick_interval: Duration::ZERO,
            max_ticks: 2,
        };
        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let mut session = Session::begin(
            &mut client,
            Some(&cfg),
            StackWatch::new(cfg.stack_file.clone()),
            &opts,
            0,
            EventSignals::new(),
            LeaseHeartbeat::new(),
        )
        .await;
        assert!(
            session.step_once().await.unwrap().is_none(),
            "first-tick newcomer must block safe_only swap until motion is measured"
        );
        assert!(
            session
                .status
                .last_event
                .as_deref()
                .is_some_and(|ev| ev.contains("checking motion")),
            "expected checking motion wait reason on tick 1, got {:?}",
            session.status.last_event
        );
        assert!(
            session.step_once().await.unwrap().is_none(),
            "closing newcomer on tick 2 must continue blocking safe_only swap"
        );
        assert!(
            session
                .status
                .last_event
                .as_deref()
                .is_some_and(|ev| ev.contains("closing player")),
            "expected closing player wait reason on tick 2, got {:?}",
            session.status.last_event
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[tokio::test]
async fn safe_only_auto_swap_allows_raised_displacement_shield_with_fuel_despite_stranger_and_sun() {
    use crate::daemon::{read_daemon_status, write_swap_request_with};

    let run_shielded = |shield_up: bool, fuel_kg: f64| async move {
        let dir = temp_dir("shielded_swap");
        let control = dir.join("daemon.control.json");
        let status = dir.join("daemon.status.json");
        write_swap_request_with(&control, "auto-update behind shield", true).unwrap();

        let mut client = MockClient::new();
        client.set_holds_lease(true);
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 1, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
        );
        client.set_default("get_temperature", json!({"external": 460.0, "internal": 40.0, "overheat_at": 500.0}));
        client.set_default("get_shell_status", json!({"shell_points": 0.0, "shell_points_cap": 100.0}));
        client.set_default("get_vitals", json!({"hull_hp": 2100.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": fuel_kg}));
        client.set_default(
            "list_ships",
            json!({"ships": [{"ball_id": "p-1", "npc": false, "name": "Hull", "pilot_id": 9999, "pilot_name": "Stranger", "distance": 35_000.0, "speed": 0.0, "targeting_me": false, "attacking_me": false}]}),
        );
        client.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
        client.set_default("get_flight_input", json!({"guided": {"flight": null}}));
        client.set_default("get_cast_status", json!({"plotted": false}));
        client.set_default(
            "list_abilities",
            json!({
                "ship_powered": true,
                "modules": [
                    {"module_id": 91, "type_name": "Displacement Shield", "name": "Displacement Shield", "active": shield_up, "online": true}
                ]
            }),
        );
        client.set_default("list_modules", json!({"modules": []}));
        client.set_default("list_cargo", json!({"items": []}));
        client.set_default("get_character_sheet", json!({"character_id": 1001, "tribe_id": null}));

        let cfg = DaemonConfig {
            stack_file: dir.join("missing.toml"),
            control_file: control,
            status_file: status.clone(),
            atlas_path: None,
            overlay_path: None,
            duel_policy_path: None,
            shields_path: None,
            auto_update_fetcher: None,
            hooks: Vec::new(),
            detour_hook: None,
            render_off: false,
            tick_interval: Duration::ZERO,
            max_ticks: 2,
        };
        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let _ = run_arbiter_daemon_session(
            &mut client,
            &cfg,
            &opts,
            0,
            EventSignals::new(),
            LeaseHeartbeat::new(),
        )
        .await
        .unwrap();
        let st = read_daemon_status(&status).unwrap().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        st
    };

    // Raised Displacement Shield + at rest + reactor fuel -> swaps despite stranger & sunlight.
    let st_ok = run_shielded(true, 120.0).await;
    assert_eq!(st_ok.state, "ready_for_swap", "shielded ship with fuel must swap: {st_ok:?}");

    // Raised shield with empty reactor fuel -> refuses swap.
    let st_dry = run_shielded(true, 0.0).await;
    assert_ne!(st_dry.state, "ready_for_swap", "shielded ship with 0 fuel must not swap: {st_dry:?}");

    // Unshielded with stranger in view -> refuses swap.
    let st_down = run_shielded(false, 120.0).await;
    assert_ne!(st_down.state, "ready_for_swap", "unshielded ship with stranger must not swap: {st_down:?}");
}

#[tokio::test]
async fn session_loads_and_hot_reloads_landmarks_json_into_atlas() {
    let dir = temp_dir("landmarks_reload");
    let overlay_path = dir.join("overlay.toml");
    let atlas_path = dir.join("atlas.json");
    let landmarks_path = dir.join("landmarks.json");
    let log_path = dir.join("watch.ndjson");
    std::fs::write(&overlay_path, "").unwrap();
    let v1 = json!({
        "schema_version": 1,
        "updated_ms": 1_700_000_001_000u64,
        "systems": {
            "100": {
                "name": "SYS-A",
                "landmarks": [
                    {"kind": "sun", "name": "Star A", "position": [0.0, 0.0, 0.0]},
                    {"kind": "gate", "name": "Stargate (SYS-B)", "position": [1_000_000.0, 0.0, 0.0], "to_system_id": 200, "to_system_name": "SYS-B"}
                ]
            }
        }
    });
    std::fs::write(&landmarks_path, serde_json::to_string(&v1).unwrap()).unwrap();

    let mut client = MockClient::new();
    client.set_holds_lease(true);
    client.set_default(
        "get_ship_state",
        json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 100, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
    );
    client.set_default("get_temperature", json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}));
    client.set_default("get_shell_status", json!({"shell_points": 0.0, "shell_points_cap": 100.0}));
    client.set_default("get_vitals", json!({"hull_hp": 2100.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 500.0}));
    client.set_default("list_ships", json!({"ships": []}));
    client.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
    client.set_default("get_flight_input", json!({"guided": {"flight": null}}));
    client.set_default("get_cast_status", json!({"plotted": false}));
    client.set_default("list_abilities", json!({"ship_powered": true, "abilities": [], "modules": []}));
    client.set_default("list_modules", json!({"modules": []}));
    client.set_default("list_cargo", json!({"items": []}));
    client.set_default("list_landmarks", json!({"landmarks": []}));
    client.set_default("get_character_sheet", json!({"character_id": 1001, "tribe_id": null}));

    let cfg = DaemonConfig {
        stack_file: dir.join("missing.toml"),
        control_file: dir.join("daemon.control.json"),
        status_file: dir.join("daemon.status.json"),
        atlas_path: Some(atlas_path.clone()),
        overlay_path: Some(overlay_path.clone()),
        duel_policy_path: None,
        shields_path: None,
        auto_update_fetcher: None,
        hooks: Vec::new(),
        detour_hook: None,
        render_off: false,
        tick_interval: Duration::ZERO,
        max_ticks: 2,
    };
    let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-daemon").unwrap();
    let opts = RunOptions {
        poll_interval: Duration::ZERO,
        log: Some(sink.clone()),
        ..RunOptions::default()
    };
    run_arbiter_daemon_session(
        &mut client,
        &cfg,
        &opts,
        0,
        EventSignals::new(),
        LeaseHeartbeat::new(),
    )
    .await
    .unwrap();
    sink.flush();
    drop(opts);
    drop(sink);

    let log_text = std::fs::read_to_string(&log_path).unwrap_or_default();
    assert!(
        log_text.contains("\"name\":\"landmarks_reloaded\""),
        "expected landmarks_reloaded decision log: {log_text}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn auto_update_watch_does_not_panic_while_fetch_is_in_flight_and_stages_cleanly() {
    use crate::daemon::{AutoUpdateConfig, AutoUpdateFetcher, StagedAutoUpdate, save_auto_update};
    use crate::telemetry::LogSink;
    use std::sync::{Arc, Condvar, Mutex};

    let make_rest_client = || {
        let mut client = MockClient::new();
        client.set_default("claim_lease", json!({"lease_id": "l1", "ttl_s": 60}));
        client.set_default("renew_lease", json!({"ok": true}));
        client.set_default("release_lease", json!({"ok": true}));
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 1, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
        );
        client.set_default("get_temperature", json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}));
        client.set_default("get_shell_status", json!({"shell_points": 0.0, "shell_points_cap": 100.0}));
        client.set_default("get_vitals", json!({"hull_hp": 2100.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 500.0}));
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
        client.set_default("get_flight_input", json!({"guided": {"flight": null}}));
        client.set_default("get_cast_status", json!({"plotted": false}));
        client.set_default("list_abilities", json!({"ship_powered": true, "abilities": [], "modules": []}));
        client.set_default("list_modules", json!({"modules": []}));
        client.set_default("list_cargo", json!({"items": []}));
        client.set_default("get_character_sheet", json!({"character_id": 1001, "tribe_id": null}));
        client
    };

    // Case 1: Fetch stays in flight across ticks 1..6 at a clean rest moment in shade.
    // Previously panicked on tick 2 at `staged.take().expect("staged checked above")`.
    {
        let dir = tempfile::tempdir().unwrap();
        let status = dir.path().join("daemon.status.json");
        save_auto_update(
            &status,
            &AutoUpdateConfig {
                enabled: true,
                no_relaunch: true,
                ..AutoUpdateConfig::default()
            },
        )
        .unwrap();
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let gate_bg = Arc::clone(&gate);
        let fetcher = AutoUpdateFetcher::new(move |_| {
            let (lock, cv) = &*gate_bg;
            let mut done = lock.lock().unwrap();
            while !*done {
                done = cv.wait(done).unwrap();
            }
            Ok(None)
        });
        let mut client = make_rest_client();
        let cfg = DaemonConfig {
            stack_file: dir.path().join("missing.toml"),
            control_file: dir.path().join("daemon.control.json"),
            status_file: status,
            atlas_path: None,
            overlay_path: None,
            duel_policy_path: None,
            shields_path: None,
            auto_update_fetcher: Some(fetcher),
            hooks: Vec::new(),
            detour_hook: None,
            render_off: false,
            tick_interval: Duration::from_millis(10),
            max_ticks: 6,
        };
        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::by(LocalOverlay::default()) };
        let rep = run_arbiter_daemon_session(
            &mut client,
            &cfg,
            &opts,
            0,
            EventSignals::new(),
            LeaseHeartbeat::new(),
        )
        .await
        .unwrap();
        assert_eq!(rep.ticks, 6);
        *gate.0.lock().unwrap() = true;
        gate.1.notify_all();
    }

    // Case 2: Fetch completes returning a staged binary at rest in shade ->
    // logs `auto_update_staged` and reaches the swap handoff (`auto_update_swapping`) cleanly.
    {
        let dir = tempfile::tempdir().unwrap();
        let status = dir.path().join("daemon.status.json");
        let control = dir.path().join("daemon.control.json");
        let log_file = dir.path().join("watch.ndjson");
        save_auto_update(
            &status,
            &AutoUpdateConfig {
                enabled: true,
                no_relaunch: true,
                ..AutoUpdateConfig::default()
            },
        )
        .unwrap();
        let stage_dir = dir.path().join("stage_v9");
        std::fs::create_dir_all(&stage_dir).unwrap();
        let staged_exe = stage_dir.join("gmind_fake");
        std::fs::write(&staged_exe, b"fake").unwrap();
        let stage_dir_bg = stage_dir.clone();
        let staged_exe_bg = staged_exe.clone();
        let fetcher = AutoUpdateFetcher::new(move |_| {
            Ok(Some(StagedAutoUpdate {
                id: "testsha".into(),
                version: "edge-testsha".into(),
                staged_exe: staged_exe_bg.clone(),
                cleanup_dir: stage_dir_bg.clone(),
            }))
        });
        let mut client = make_rest_client();
        let sink = LogSink::spawn(&log_file, "test").unwrap();
        let stop_control = control.clone();
        let stop_log = log_file.clone();
        let stop_sink = sink.clone();
        let stopper = tokio::spawn(async move {
            for _ in 0..200 {
                tokio::time::sleep(Duration::from_millis(25)).await;
                stop_sink.flush();
                let txt = std::fs::read_to_string(&stop_log).unwrap_or_default();
                if txt.contains("\"auto_update_swapping\"") || txt.contains("\"auto_update_swap_error\"") {
                    let _ = crate::daemon::write_stop_request(&stop_control, "test done");
                    break;
                }
            }
        });
        let cfg = DaemonConfig {
            stack_file: dir.path().join("missing.toml"),
            control_file: control,
            status_file: status,
            atlas_path: None,
            overlay_path: None,
            duel_policy_path: None,
            shields_path: None,
            auto_update_fetcher: Some(fetcher),
            hooks: Vec::new(),
            detour_hook: None,
            render_off: false,
            tick_interval: Duration::from_millis(25),
            max_ticks: 200,
        };
        let opts = RunOptions {
            poll_interval: Duration::ZERO,
            log: Some(sink.clone()),
            ..RunOptions::by(LocalOverlay::default())
        };
        let rep = run_arbiter_daemon_session(
            &mut client,
            &cfg,
            &opts,
            0,
            EventSignals::new(),
            LeaseHeartbeat::new(),
        )
        .await
        .unwrap();
        stopper.abort();
        sink.flush();
        assert!(rep.ticks >= 2, "expected at least 2 ticks, got {}", rep.ticks);
        let log_text = std::fs::read_to_string(&log_file).unwrap_or_default();
        assert!(log_text.contains("\"auto_update_staged\""), "expected auto_update_staged in log: {log_text}");
        assert!(
            log_text.contains("\"auto_update_swapping\"") || log_text.contains("\"auto_update_swap_error\""),
            "expected swap handoff attempt in log: {log_text}"
        );
    }
}

#[tokio::test]
async fn automatic_update_installs_with_harmless_stranger_and_resumes_interrupted_missions() {
    use crate::daemon::{
        AutoUpdateConfig, AutoUpdateFetcher, StagedAutoUpdate, read_daemon_status,
        save_auto_update, write_swap_request_full,
    };
    use crate::script_ipc::{ClaimMode, IpcEnvelope, OrderState, ScriptIpcPaths, ScriptRequest, ScriptResponse};
    use crate::step::{MissionStep, Step};
    use crate::telemetry::LogSink;

    let make_client_with_stranger = || {
        let mut client = MockClient::new();
        client.set_holds_lease(true);
        client.set_default("claim_lease", json!({"lease_id": "l1", "ttl_s": 60}));
        client.set_default("renew_lease", json!({"ok": true}));
        client.set_default("release_lease", json!({"ok": true}));
        client.set_default("stop", json!({"ok": true}));
        client.set_default("rename_ship", json!({"ok": true}));
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 1, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
        );
        client.set_default("get_temperature", json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}));
        client.set_default("get_shell_status", json!({"shell_points": 0.0, "shell_points_cap": 100.0}));
        client.set_default("get_vitals", json!({"hull_hp": 2100.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 500.0}));
        // Harmless stationary stranger in view (not a friend, not in never_attack).
        client.set_default(
            "list_ships",
            json!({"ships": [{"ball_id": "p-stranger", "npc": false, "name": "Hull", "pilot_id": 9999, "pilot_name": "Stranger", "distance": 35_000.0, "speed": 0.0, "targeting_me": false, "attacking_me": false}]}),
        );
        client.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
        client.set_default("get_flight_input", json!({"guided": {"flight": null}}));
        client.set_default("get_cast_status", json!({"plotted": false}));
        client.set_default("list_abilities", json!({"ship_powered": true, "abilities": [], "modules": []}));
        client.set_default("list_modules", json!({"modules": []}));
        client.set_default("list_cargo", json!({"items": []}));
        client.set_default("get_character_sheet", json!({"character_id": 1001, "tribe_id": null}));
        client
    };

    // Part A: Stacked three-step mission interrupted by an automatic update with a harmless
    // stranger in view and nobody clicking -> hands over cleanly mid-mission and carries on in
    // the replacement session without repeating step 1.
    {
        let dir = temp_dir("auto_update_stranger_stack");
        let status = dir.join("daemon.status.json");
        let control = dir.join("daemon.control.json");
        let log_file = dir.join("watch.ndjson");
        let mission_steps = json!([
            {"do": "rename_ship", "name": "Step-One"},
            {"do": "wait", "seconds": 0.4, "reason": "cooldown between steps", "until": "0.4 s elapsed"},
            {"do": "rename_ship", "name": "Step-Two"}
        ]);
        put_on_stack(&dir, &mission_steps.to_string());

        // Enable built-in auto-update (nobody clicking).
        save_auto_update(
            &status,
            &AutoUpdateConfig {
                enabled: true,
                no_relaunch: true,
                ..AutoUpdateConfig::default()
            },
        )
        .unwrap();
        let stage_dir = dir.join("stage_v2");
        std::fs::create_dir_all(&stage_dir).unwrap();
        let staged_exe = stage_dir.join("gmind_v2");
        std::fs::write(&staged_exe, b"staged-binary").unwrap();
        let stage_dir_bg = stage_dir.clone();
        let staged_exe_bg = staged_exe.clone();
        let fetcher = AutoUpdateFetcher::new(move |_| {
            // Brief delay so Step-One completes and enters the Wait step before staging.
            std::thread::sleep(Duration::from_millis(40));
            Ok(Some(StagedAutoUpdate {
                id: "newsha2".into(),
                version: "edge-newsha2".into(),
                staged_exe: staged_exe_bg.clone(),
                cleanup_dir: stage_dir_bg.clone(),
            }))
        });

        let mut client1 = make_client_with_stranger();
        let sink1 = LogSink::spawn(&log_file, "test").unwrap();
        let cfg1 = DaemonConfig {
            stack_file: dir.join("stack.toml"),
            control_file: control.clone(),
            status_file: status.clone(),
            atlas_path: None,
            overlay_path: None,
            duel_policy_path: None,
            shields_path: None,
            auto_update_fetcher: Some(fetcher),
            hooks: Vec::new(),
            detour_hook: None,
            render_off: false,
            tick_interval: Duration::from_millis(15),
            max_ticks: 200,
        };
        let opts1 = RunOptions {
            poll_interval: Duration::ZERO,
            log: Some(sink1.clone()),
            ..RunOptions::default()
        };
        // Simulate the detached swap helper writing `Swap { safe_only: true, no_relaunch: true }`
        // as soon as `watch_auto_update` logs `auto_update_swapping` with nobody clicking.
        let sw_control = control.clone();
        let sw_log = log_file.clone();
        let sw_sink = sink1.clone();
        let helper_triggered = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let helper_triggered_bg = std::sync::Arc::clone(&helper_triggered);
        let helper = tokio::spawn(async move {
            for _ in 0..200 {
                tokio::time::sleep(Duration::from_millis(10)).await;
                sw_sink.flush();
                let txt = std::fs::read_to_string(&sw_log).unwrap_or_default();
                if txt.contains("\"auto_update_swapping\"") || txt.contains("\"auto_update_swap_error\"") {
                    helper_triggered_bg.store(true, std::sync::atomic::Ordering::SeqCst);
                    let _ = write_swap_request_full(&sw_control, "auto-update to edge-newsha2", true, true);
                    break;
                }
            }
        });
        let rep1 = run_arbiter_daemon_session(
            &mut client1,
            &cfg1,
            &opts1,
            0,
            EventSignals::new(),
            LeaseHeartbeat::new(),
        )
        .await
        .unwrap();
        helper.abort();
        sink1.flush();
        assert!(
            helper_triggered.load(std::sync::atomic::Ordering::SeqCst),
            "watch_auto_update must trigger swapping automatically with a harmless stranger in view"
        );
        let log1_text = std::fs::read_to_string(&log_file).unwrap_or_default();
        assert!(
            log1_text.contains("\"name\":\"swap_holding_missions\""),
            "expected swap_holding_missions decision in ship log while holding active mission for swap: {log1_text}"
        );
        assert!(
            log1_text.contains("\"name\":\"daemon_stopped\"")
                && log1_text.contains("swap: auto-update to edge-newsha2"),
            "expected decision/daemon_stopped with swap reason before supervised swap exit: {log1_text}"
        );
        assert_eq!(rep1.exit_code, Some(crate::daemon::SWAP_RELAUNCH_EXIT_CODE));
        let st1 = read_daemon_status(&status).unwrap().unwrap();
        assert_eq!(st1.state, "ready_for_swap");
        let saved1 = ArbiterState::load(&dir.join("daemon_state.json")).unwrap();
        assert_eq!(saved1.goals.len(), 1, "interrupted mission must remain saved in daemon_state.json");
        let renames1: Vec<String> = client1
            .history()
            .iter()
            .filter(|c| c.command == "rename_ship")
            .filter_map(|c| c.arguments["name"].as_str().map(str::to_owned))
            .collect();
        assert_eq!(renames1, vec!["Step-One"], "step 2 must not run before the swap completes: {renames1:?}");

        // Session 2 (the updated daemon) boots with the same state dir and carries on!
        save_auto_update(
            &status,
            &AutoUpdateConfig {
                enabled: false,
                ..AutoUpdateConfig::default()
            },
        )
        .unwrap();
        let mut client2 = make_client_with_stranger();
        let cfg2 = DaemonConfig {
            auto_update_fetcher: None,
            tick_interval: Duration::from_millis(25),
            max_ticks: 40,
            ..cfg1
        };
        let opts2 = RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        };
        let _rep2 = run_arbiter_daemon_session(
            &mut client2,
            &cfg2,
            &opts2,
            0,
            EventSignals::new(),
            LeaseHeartbeat::new(),
        )
        .await
        .unwrap();
        let saved2 = ArbiterState::load(&dir.join("daemon_state.json")).unwrap();
        assert!(saved2.goals.is_empty(), "resumed mission must complete in session 2: {:?}", saved2.goals);
        let renames2: Vec<String> = client2
            .history()
            .iter()
            .filter(|c| c.command == "rename_ship")
            .filter_map(|c| c.arguments["name"].as_str().map(str::to_owned))
            .collect();
        assert_eq!(renames2, vec!["Step-Two"], "session 2 must run only remaining Step-Two: {renames2:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    // Part B: Script / coordinator (`script_ipc`) multi-step order interrupted by an automatic
    // update with a harmless stranger in view -> carries on in the new daemon and reports `Done`
    // for the original `order_id`.
    {
        let dir = temp_dir("auto_update_stranger_script");
        let status = dir.join("daemon.status.json");
        let control = dir.join("daemon.control.json");
        let log_file = dir.join("watch.ndjson");
        let ipc = ScriptIpcPaths::from_status_file(&status);
        save_auto_update(
            &status,
            &AutoUpdateConfig {
                enabled: true,
                no_relaunch: true,
                ..AutoUpdateConfig::default()
            },
        )
        .unwrap();
        let stage_dir = dir.join("stage_v3");
        std::fs::create_dir_all(&stage_dir).unwrap();
        let staged_exe = stage_dir.join("gmind_v3");
        std::fs::write(&staged_exe, b"staged-binary-v3").unwrap();
        let stage_dir_bg = stage_dir.clone();
        let staged_exe_bg = staged_exe.clone();
        let fetcher = AutoUpdateFetcher::new(move |_| {
            std::thread::sleep(Duration::from_millis(40));
            Ok(Some(StagedAutoUpdate {
                id: "newsha3".into(),
                version: "edge-newsha3".into(),
                staged_exe: staged_exe_bg.clone(),
                cleanup_dir: stage_dir_bg.clone(),
            }))
        });

        let fly_req = ScriptRequest::Fly {
            script_id: "coord-1".into(),
            claim_seq: None,
            order_id: "job-77#1".into(),
            steps: vec![
                MissionStep::new(Step::RenameShip { name: "Coord-Step-1".into() }),
                MissionStep::new(Step::Wait {
                    seconds: 0.4,
                    reason: Some("cooldown between steps".into()),
                    until: Some("0.4 s elapsed".into()),
                    power_off: false,
                }),
                MissionStep::new(Step::RenameShip { name: "Coord-Step-2".into() }),
            ],
            requires: Default::default(),
            when_attacked: None,
            max_death_chance: None,
            raider_outlook_s: None, loot_kills: None, max_gear_loss_chance: None,
            avoid_zones: Vec::new(),
            override_escape: false,
            shield_on_failure: false,
            fuel_reserve_kg: None,
            return_casts: None,
            max_shell_injuries: None,
            on_stranger: None,
            on_escape: None,
            check_in_every_s: None,
            stuck_after_check_ins: None,
            switch_wait_s: None,
            max_online_leaps: None,
            allow_rights: Vec::new(),
            mode: ClaimMode::Normal,
        };
        ipc.ensure_dirs().unwrap();
        std::fs::write(
            ipc.request_path("req-fly-1"),
            serde_json::to_vec(&IpcEnvelope { req_id: "req-fly-1".into(), sent_ms: 1, request: fly_req }).unwrap(),
        )
        .unwrap();

        let mut client1 = make_client_with_stranger();
        let sink1 = LogSink::spawn(&log_file, "test").unwrap();
        let cfg1 = DaemonConfig {
            stack_file: dir.join("missing.toml"),
            control_file: control.clone(),
            status_file: status.clone(),
            atlas_path: None,
            overlay_path: None,
            duel_policy_path: None,
            shields_path: None,
            auto_update_fetcher: Some(fetcher),
            hooks: Vec::new(),
            detour_hook: None,
            render_off: false,
            tick_interval: Duration::from_millis(15),
            max_ticks: 200,
        };
        let opts1 = RunOptions {
            poll_interval: Duration::ZERO,
            log: Some(sink1.clone()),
            ..RunOptions::default()
        };
        let sw_control = control.clone();
        let sw_log = log_file.clone();
        let sw_sink = sink1.clone();
        let helper_triggered = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let helper_triggered_bg = std::sync::Arc::clone(&helper_triggered);
        let helper = tokio::spawn(async move {
            for _ in 0..200 {
                tokio::time::sleep(Duration::from_millis(10)).await;
                sw_sink.flush();
                let txt = std::fs::read_to_string(&sw_log).unwrap_or_default();
                if txt.contains("\"auto_update_swapping\"") || txt.contains("\"auto_update_swap_error\"") {
                    helper_triggered_bg.store(true, std::sync::atomic::Ordering::SeqCst);
                    let _ = write_swap_request_full(&sw_control, "auto-update to edge-newsha3", true, true);
                    break;
                }
            }
        });
        let rep1 = run_arbiter_daemon_session(
            &mut client1,
            &cfg1,
            &opts1,
            0,
            EventSignals::new(),
            LeaseHeartbeat::new(),
        )
        .await
        .unwrap();
        helper.abort();
        sink1.flush();
        assert!(
            helper_triggered.load(std::sync::atomic::Ordering::SeqCst),
            "session 1 must auto-swap during script mission"
        );
        assert_eq!(rep1.exit_code, Some(crate::daemon::SWAP_RELAUNCH_EXIT_CODE));
        let saved1 = ArbiterState::load(&dir.join("daemon_state.json")).unwrap();
        let fly_resp = std::fs::read_to_string(ipc.response_path("req-fly-1")).unwrap_or_default();
        assert_eq!(
            saved1.goals.len(),
            1,
            "expected 1 saved script goal; fly_resp={fly_resp}; outcomes={:?}; claim={:?}; owner_held={:?}",
            saved1.order_outcomes,
            saved1.script_claim,
            saved1.owner_held_reason
        );
        assert_eq!(saved1.script_claim.as_ref().map(|c| c.script_id.as_str()), Some("coord-1"));
        assert!(!saved1.order_outcomes.contains_key("job-77#1"));
        let renames1: Vec<String> = client1
            .history()
            .iter()
            .filter(|c| c.command == "rename_ship")
            .filter_map(|c| c.arguments["name"].as_str().map(str::to_owned))
            .collect();
        assert_eq!(renames1, vec!["Coord-Step-1"]);

        // Session 2 boots, resumes `job-77#1`, finishes Coord-Step-2, and answers `Poll` with Done.
        save_auto_update(
            &status,
            &AutoUpdateConfig {
                enabled: false,
                ..AutoUpdateConfig::default()
            },
        )
        .unwrap();
        let mut client2 = make_client_with_stranger();
        let cfg2 = DaemonConfig {
            auto_update_fetcher: None,
            tick_interval: Duration::from_millis(25),
            max_ticks: 40,
            ..cfg1
        };
        let opts2 = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let _rep2 = run_arbiter_daemon_session(
            &mut client2,
            &cfg2,
            &opts2,
            0,
            EventSignals::new(),
            LeaseHeartbeat::new(),
        )
        .await
        .unwrap();
        let saved2 = ArbiterState::load(&dir.join("daemon_state.json")).unwrap();
        assert!(saved2.goals.is_empty(), "resumed script mission must complete: {:?}", saved2.goals);
        let outcome = saved2
            .order_outcomes
            .get("job-77#1")
            .expect("terminal Done outcome must be recorded for job-77#1");
        assert_eq!(outcome.state, OrderState::Done, "resumed coordinator order must finish Done: {outcome:?}");
        // Also verify ScriptRequest::Poll returns that exact Done outcome to the returning script.
        let poll_req = ScriptRequest::Poll {
            script_id: "coord-1".into(),
            claim_seq: saved1.script_claim.as_ref().map(|c| c.claim_seq),
            order_id: "job-77#1".into(),
        };
        std::fs::write(
            ipc.request_path("req-poll-1"),
            serde_json::to_vec(&IpcEnvelope { req_id: "req-poll-1".into(), sent_ms: 2, request: poll_req }).unwrap(),
        )
        .unwrap();
        let mut session_poll = Session::begin(
            &mut client2,
            Some(&cfg2),
            StackWatch::new(cfg2.stack_file.clone()),
            &opts2,
            0,
            EventSignals::new(),
            LeaseHeartbeat::new(),
        )
        .await;
        assert!(session_poll.step_once().await.unwrap().is_none());
        let raw_resp = std::fs::read_to_string(ipc.response_path("req-poll-1")).expect("poll response written");
        let resp: ScriptResponse = serde_json::from_str(&raw_resp).unwrap();
        match resp {
            ScriptResponse::Outcome { outcome, .. } => {
                assert_eq!(outcome.state, OrderState::Done, "poll must return Done: {outcome:?}");
            }
            other => panic!("expected Done outcome after auto-update resume, got {other:?}"),
        }
        let renames2: Vec<String> = client2
            .history()
            .iter()
            .filter(|c| c.command == "rename_ship")
            .filter_map(|c| c.arguments["name"].as_str().map(str::to_owned))
            .collect();
        assert_eq!(renames2, vec!["Coord-Step-2"]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[tokio::test(start_paused = true)]
async fn auto_update_refreshes_stale_staged_build_while_waiting() {
    use crate::daemon::{AutoUpdateConfig, AutoUpdateFetcher, StagedAutoUpdate, save_auto_update};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    let dir = temp_dir("auto_update_stale_refresh");
    let status = dir.join("daemon.status.json");
    let control = dir.join("daemon.control.json");
    save_auto_update(
        &status,
        &AutoUpdateConfig {
            enabled: true,
            interval_s: 60,
            no_relaunch: true,
            ..AutoUpdateConfig::default()
        },
    )
    .unwrap();

    let dir_v1 = dir.join("stage_v1");
    let dir_v2 = dir.join("stage_v2");
    std::fs::create_dir_all(&dir_v1).unwrap();
    std::fs::create_dir_all(&dir_v2).unwrap();
    let exe_v1 = dir_v1.join("gmind_v1");
    let exe_v2 = dir_v2.join("gmind_v2");
    std::fs::write(&exe_v1, b"v1").unwrap();
    std::fs::write(&exe_v2, b"v2").unwrap();

    let calls = Arc::new(AtomicUsize::new(0));
    let calls_bg = Arc::clone(&calls);
    let (d1, e1, d2, e2) = (dir_v1.clone(), exe_v1.clone(), dir_v2.clone(), exe_v2.clone());
    let fetcher = AutoUpdateFetcher::new(move |_| {
        let n = calls_bg.fetch_add(1, Ordering::SeqCst);
        if n == 0 {
            Ok(Some(StagedAutoUpdate {
                id: "sha-v1".into(),
                version: "edge-v1".into(),
                staged_exe: e1.clone(),
                cleanup_dir: d1.clone(),
            }))
        } else {
            Ok(Some(StagedAutoUpdate {
                id: "sha-v2".into(),
                version: "edge-v2".into(),
                staged_exe: e2.clone(),
                cleanup_dir: d2.clone(),
            }))
        }
    });

    let mut client = MockClient::new();
    client.set_holds_lease(true);
    client.set_default(
        "get_ship_state",
        json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 1, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
    );
    // Sunlit so auto-update stages v1 and waits instead of swapping immediately.
    client.set_default("get_temperature", json!({"external": 350.0, "internal": 40.0, "overheat_at": 500.0}));
    client.set_default("get_shell_status", json!({"shell_points": 0.0, "shell_points_cap": 100.0}));
    client.set_default("get_vitals", json!({"hull_hp": 2100.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 500.0}));
    client.set_default("list_ships", json!({"ships": []}));
    client.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
    client.set_default("get_flight_input", json!({"guided": {"flight": null}}));
    client.set_default("get_cast_status", json!({"plotted": false}));
    client.set_default("list_abilities", json!({"ship_powered": true, "abilities": [], "modules": []}));
    client.set_default("list_modules", json!({"modules": []}));
    client.set_default("list_cargo", json!({"items": []}));
    client.set_default("get_character_sheet", json!({"character_id": 1001, "tribe_id": null}));

    let cfg = DaemonConfig {
        stack_file: dir.join("missing.toml"),
        control_file: control,
        status_file: status,
        atlas_path: None,
        overlay_path: None,
        duel_policy_path: None,
        shields_path: None,
        auto_update_fetcher: Some(fetcher),
        hooks: Vec::new(),
        detour_hook: None,
        render_off: false,
        tick_interval: Duration::ZERO,
        max_ticks: 50,
    };
    let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
    let mut session = Session::begin(
        &mut client,
        Some(&cfg),
        StackWatch::new(cfg.stack_file.clone()),
        &opts,
        0,
        EventSignals::new(),
        LeaseHeartbeat::new(),
    )
    .await;

    // Wait for v1 to stage while sunlit.
    for _ in 0..20 {
        assert!(session.step_once().await.unwrap().is_none());
        if session.auto_update.staged.as_ref().is_some_and(|s| s.id == "sha-v1") {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(session.auto_update.staged.as_ref().map(|s| s.id.as_str()), Some("sha-v1"));

    // Advance virtual clock past interval_s (60 s) while still waiting -> must refresh to sha-v2.
    tokio::time::advance(Duration::from_secs(65)).await;
    for _ in 0..20 {
        assert!(session.step_once().await.unwrap().is_none());
        if session.auto_update.staged.as_ref().is_some_and(|s| s.id == "sha-v2") {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(session.auto_update.staged.as_ref().map(|s| s.id.as_str()), Some("sha-v2"));
    assert!(!dir_v1.exists(), "superseded stage_v1 cleanup_dir must be removed");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn fuel_guard_stalls_after_refuel_failure_until_cargo_changes() {
    let dir = temp_dir("fuel_guard_stall");
    let mut client = MockClient::new();
    client.set_holds_lease(true);
    client.set_default(
        "get_ship_state",
        json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 1, "position": [0.0, 0.0, 0.0], "speed": 0.0}),
    );
    client.set_default("get_temperature", json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}));
    client.set_default("get_shell_status", json!({"shell_points": 0.0, "shell_points_cap": 100.0}));
    client.set_default(
        "get_vitals",
        json!({"hull_hp": 2100.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 112.0, "fuel_capacity": 1500.0}),
    );
    client.set_default("list_ships", json!({"ships": []}));
    client.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
    client.set_default("get_flight_input", json!({"guided": {"flight": null}}));
    client.set_default("list_abilities", json!({"ship_powered": true, "abilities": [], "modules": []}));
    client.set_default("list_modules", json!({"modules": []}));
    client.set_default(
        "list_cargo",
        json!({"items": [{"item_id": 88, "type_id": 98667, "type_name": "D-Fuel", "quantity": 2.0, "is_fuel": true}]}),
    );
    client.set_default("get_character_sheet", json!({"character_id": 1001, "tribe_id": null}));
    client.push_error(
        "refuel",
        gmind_client::GameError::new(-32000, "game_error", "missing_resources"),
    );
    client.set_default("refuel", json!({"loads": 0}));

    let cfg = DaemonConfig {
        stack_file: dir.join("missing.toml"),
        control_file: dir.join("daemon.control.json"),
        status_file: dir.join("daemon.status.json"),
        atlas_path: None,
        overlay_path: None,
        duel_policy_path: None,
        shields_path: None,
        auto_update_fetcher: None,
        hooks: Vec::new(),
        detour_hook: None,
        render_off: false,
        tick_interval: Duration::ZERO,
        max_ticks: 10,
    };
    let opts = RunOptions {
        poll_interval: Duration::ZERO,
        ..RunOptions::by(LocalOverlay::default())
    };
    run_arbiter_daemon_session(
        &mut client,
        &cfg,
        &opts,
        0,
        EventSignals::new(),
        LeaseHeartbeat::new(),
    )
    .await
    .unwrap();
    let refuel_calls = client.history().iter().filter(|c| c.command == "refuel").count();
    assert_eq!(
        refuel_calls, 1,
        "P1:fuel_guard must stop retrying after failure until cargo fuel or dock state changes (got {refuel_calls})"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn fuel_guard_rest_top_up_above_150_kg_stays_stalled_and_transient_refuel_error_does_not_stall() {
    assert!(!crate::session::is_fuel_guard_resource_refusal("refuel refused: breaker tripped"));
    assert!(!crate::session::is_fuel_guard_resource_refusal("refuel_at_dock timed out"));
    assert!(crate::session::is_fuel_guard_resource_refusal("game_error: missing_resources"));
    assert!(crate::session::is_fuel_guard_resource_refusal("refuel loaded 0 kg across 1 cargo fuel stack(s)"));

    // 1. Above 150 kg bay fuel (rest_top_up with a missing tank) hitting 0 loads must stay stalled
    //    across subsequent ticks instead of clearing immediately because fuel_kg >= 150 kg.
    let dir = temp_dir("fuel_guard_rest_top_up_stall");
    let mut client = gmind_client::MockClient::new();
    client.set_default("get_ship_state", json!({
        "in_space": true, "ball_id": "self-1", "solar_system_id": 42,
        "position": [10_000.0, 0.0, 0.0], "speed": 0.0, "max_speed": 100.0, "mode": 16
    }));
    client.set_default("get_temperature", json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}));
    client.set_default("get_shell_status", json!({"shell_points": 0.0, "shell_points_cap": 100.0}));
    client.set_default("get_vitals", json!({
        "hull_hp": 2100.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0,
        "fuel": 500.0, "fuel_capacity": 1500.0,
        "fuel_tanks": [
            {"module_id": 1, "fuel": 500.0, "capacity": 500.0},
            {"module_id": 2, "fuel": 0.0, "capacity": 500.0}
        ]
    }));
    client.set_default("list_ships", json!({"ships": []}));
    client.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
    client.set_default("get_flight_input", json!({"guided": {"flight": null}}));
    client.set_default("list_abilities", json!({"ship_powered": true, "abilities": [], "modules": []}));
    client.set_default("list_modules", json!({"modules": []}));
    client.set_default(
        "list_cargo",
        json!({"items": [{"item_id": 89, "type_id": 98667, "type_name": "D-Fuel", "quantity": 50.0, "is_fuel": true}]}),
    );
    client.set_default("get_character_sheet", json!({"character_id": 1001, "tribe_id": null}));
    client.set_default("refuel", json!({"loads": 0}));

    let mut overlay = LocalOverlay::default();
    overlay.fuel.keep_ready_kg = Some(1000.0);
    let cfg = DaemonConfig {
        stack_file: dir.join("missing.toml"),
        control_file: dir.join("daemon.control.json"),
        status_file: dir.join("daemon.status.json"),
        atlas_path: None,
        overlay_path: None,
        duel_policy_path: None,
        shields_path: None,
        auto_update_fetcher: None,
        hooks: Vec::new(),
        detour_hook: None,
        render_off: false,
        tick_interval: Duration::ZERO,
        max_ticks: 8,
    };
    let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::by(overlay) };
    run_arbiter_daemon_session(
        &mut client,
        &cfg,
        &opts,
        0,
        EventSignals::new(),
        LeaseHeartbeat::new(),
    )
    .await
    .unwrap();
    let refuel_calls = client.history().iter().filter(|c| c.command == "refuel").count();
    assert_eq!(
        refuel_calls, 1,
        "rest_top_up >= 150 kg must stay stalled after 0 loads (got {refuel_calls})"
    );
    let _ = std::fs::remove_dir_all(&dir);

    // 2. Transient "refuel: breaker tripped" refusal must NOT latch fuel_guard_stalled, so Refusals
    //    retries once the refusal clears.
    let dir2 = temp_dir("fuel_guard_transient_retry");
    let mut client2 = gmind_client::MockClient::new();
    client2.set_default("get_ship_state", json!({
        "in_space": true, "ball_id": "self-1", "solar_system_id": 42,
        "position": [10_000.0, 0.0, 0.0], "speed": 0.0, "max_speed": 100.0, "mode": 16
    }));
    client2.set_default("get_temperature", json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}));
    client2.set_default("get_shell_status", json!({"shell_points": 0.0, "shell_points_cap": 100.0}));
    client2.set_default("get_vitals", json!({
        "hull_hp": 2100.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0,
        "fuel": 112.0, "fuel_capacity": 1500.0
    }));
    client2.set_default("list_ships", json!({"ships": []}));
    client2.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
    client2.set_default("get_flight_input", json!({"guided": {"flight": null}}));
    client2.set_default("list_abilities", json!({"ship_powered": true, "abilities": [], "modules": []}));
    client2.set_default("list_modules", json!({"modules": []}));
    client2.set_default(
        "list_cargo",
        json!({"items": [{"item_id": 90, "type_id": 98667, "type_name": "D-Fuel", "quantity": 50.0, "is_fuel": true}]}),
    );
    client2.set_default("get_character_sheet", json!({"character_id": 1001, "tribe_id": null}));
    client2.push_error(
        "refuel",
        gmind_client::GameError::new(-32000, "game_error", "refuel: breaker tripped"),
    );
    client2.set_default("refuel", json!({"loads": 1}));
    let cfg2 = DaemonConfig {
        stack_file: dir2.join("missing.toml"),
        control_file: dir2.join("daemon.control.json"),
        status_file: dir2.join("daemon.status.json"),
        atlas_path: None,
        overlay_path: None,
        duel_policy_path: None,
        shields_path: None,
        auto_update_fetcher: None,
        hooks: Vec::new(),
        detour_hook: None,
        render_off: false,
        tick_interval: Duration::ZERO,
        max_ticks: 6,
    };
    let opts2 = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::by(LocalOverlay::default()) };
    run_arbiter_daemon_session(
        &mut client2,
        &cfg2,
        &opts2,
        0,
        EventSignals::new(),
        LeaseHeartbeat::new(),
    )
    .await
    .unwrap();
    let refuel_calls2 = client2.history().iter().filter(|c| c.command == "refuel").count();
    assert!(
        refuel_calls2 >= 2,
        "transient 'refuel: breaker tripped' error must retry via Refusals instead of stalling (got {refuel_calls2})"
    );
    let _ = std::fs::remove_dir_all(&dir2);
}

#[tokio::test(start_paused = true)]
async fn displaced_mission_persists_failed_state_and_error_for_stack_list() {
    let dir = temp_dir("displaced_stack_err");
    let mut game = game_in_sunlight(777.0);
    game.hits = vec![(3.0, 40.0)];
    let mission = json!([
        {"do": "flight", "to": "point", "point": [501_505.0, 0.0, -60_000.0]},
        {"do": "wait", "seconds": 300}
    ])
    .to_string();
    put_on_stack(&dir, &mission);
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 120, None)).await.unwrap();
    let saved = crate::stack::SavedWork::load(&dir.join("daemon.status.json")).unwrap();
    let stack = crate::stack::load_stack_file(&dir.join("stack.toml")).unwrap();
    let progress = saved.progress(&dir.join("stack.toml"), &stack.missions[0]).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        named(&log, "goal_failed").iter().any(|f| f["displaced_by_escape"] == true),
        "expected displaced_by_escape in log: {:?}",
        named(&log, "goal_failed")
    );
    assert_eq!(progress.state, crate::stack::StackedState::Failed, "{progress:?}");
    assert!(
        progress.error.as_deref().is_some_and(|e| e.contains("displaced by escape")),
        "stack list must report displaced-by-escape reason: {progress:?}"
    );
}

#[tokio::test(start_paused = true)]
async fn daemon_watch_immobile_probes_dock_status_and_logs_captured_on_stationary_throttle() {
    use crate::telemetry::LogSink;

    let dir = temp_dir("watch_immobile_captured");
    let log_path = dir.join("watch.ndjson");
    let sink = LogSink::spawn(&log_path, "test").unwrap();

    let mut client = gmind_client::MockClient::new();
    // Simulate brief manual throttle pushes (0.5, 0.0, 0.7) while speed stays 0 and position never moves.
    client.push_reply("get_ship_state", json!({
        "in_space": true, "ball_id": "self-1", "solar_system_id": 42,
        "position": [10_000.0, 0.0, 0.0], "speed": 0.0, "speed_fraction": 0.5, "max_speed": 77.0, "mode": 16
    }));
    client.push_reply("get_ship_state", json!({
        "in_space": true, "ball_id": "self-1", "solar_system_id": 42,
        "position": [10_000.0, 0.0, 0.0], "speed": 0.0, "speed_fraction": 0.0, "max_speed": 77.0, "mode": 16
    }));
    client.set_default("get_ship_state", json!({
        "in_space": true, "ball_id": "self-1", "solar_system_id": 42,
        "position": [10_000.0, 0.0, 0.0], "speed": 0.0, "speed_fraction": 0.7, "max_speed": 77.0, "mode": 16
    }));
    client.set_default("get_temperature", json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}));
    client.set_default("get_shell_status", json!({"shell_points": 0.0, "shell_points_cap": 100.0}));
    client.set_default("get_vitals", json!({
        "hull_hp": 2100.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0,
        "fuel": 500.0, "fuel_capacity": 1500.0
    }));
    client.set_default("list_ships", json!({"ships": []}));
    client.set_default("get_dock_status", json!({
        "docked": false,
        "docking_mode": false,
        "approach": {"state": "captured", "port_id": 999}
    }));
    client.set_default("get_flight_input", json!({
        "throttle": 0.7,
        "suppressed": false,
        "guided": {"flight": null}
    }));
    client.set_default("list_abilities", json!({"ship_powered": true, "abilities": [], "modules": []}));
    client.set_default("list_modules", json!({"modules": []}));
    client.set_default("list_cargo", json!({"items": []}));
    client.set_default("get_character_sheet", json!({"character_id": 1001, "tribe_id": null}));

    let cfg = DaemonConfig {
        stack_file: dir.join("missing.toml"),
        control_file: dir.join("daemon.control.json"),
        status_file: dir.join("daemon.status.json"),
        atlas_path: None,
        overlay_path: None,
        duel_policy_path: None,
        shields_path: None,
        auto_update_fetcher: None,
        hooks: Vec::new(),
        detour_hook: None,
        render_off: false,
        tick_interval: Duration::from_secs(1),
        max_ticks: 6,
    };
    let opts = RunOptions {
        poll_interval: Duration::ZERO,
        log: Some(sink.clone()),
        ..RunOptions::by(LocalOverlay::default())
    };
    run_arbiter_daemon_session(
        &mut client,
        &cfg,
        &opts,
        0,
        EventSignals::new(),
        LeaseHeartbeat::new(),
    )
    .await
    .unwrap();
    sink.flush();
    drop(opts);
    drop(sink);

    let log_text = std::fs::read_to_string(&log_path).unwrap_or_default();
    let immobile_lines: Vec<&str> = log_text
        .lines()
        .filter(|line| line.contains("\"name\":\"ship_immobile\""))
        .collect();
    assert_eq!(
        immobile_lines.len(),
        1,
        "expected exactly 1 cooldown-gated ship_immobile decision: {log_text}"
    );
    assert!(
        immobile_lines[0].contains("\"cause\":\"dock_status_captured\""),
        "expected dock_status_captured cause: {}",
        immobile_lines[0]
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn daemon_refuses_harvest_cast_before_casting_when_only_non_ore_dedicated_hold_has_room() {
    let dir = temp_dir("harvest_preflight_hold_full");
    let mission = json!([
        {"do": "cast", "point": [1_000_000.0, 0.0, 0.0]},
        {"do": "harvest", "kind": "Spar", "max_cuts": 1},
        {"do": "flight", "to": "shade"}
    ])
    .to_string();
    put_on_stack(&dir, &mission);

    let mut client = gmind_client::MockClient::new();
    client.set_default("get_ship_state", json!({
        "in_space": true, "ball_id": "self-1", "solar_system_id": 42,
        "position": [10_000.0, 0.0, 0.0], "speed": 0.0, "speed_fraction": 0.0, "max_speed": 77.0, "mode": 2
    }));
    client.set_default("get_temperature", json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}));
    client.set_default("get_shell_status", json!({"shell_points": 0.0, "shell_points_cap": 100.0}));
    client.set_default("get_vitals", json!({
        "hull_hp": 5000.0, "hull_damage": 0.0, "capacitor": 500.0, "capacitor_capacity": 500.0,
        "fuel": 1500.0, "fuel_capacity": 1500.0
    }));
    client.set_default("list_ships", json!({"ships": []}));
    client.set_default("list_abilities", json!({"ship_powered": true, "abilities": [], "modules": []}));
    client.set_default("list_modules", json!({"modules": []}));
    client.set_default("list_cargo", json!({
        "containers": [
            {"container_id": 1, "name": "Cargo Hold #A", "dedicated": false, "free": -4.37},
            {"container_id": 2, "name": "Cargo Hold #B", "dedicated": false, "free": 0.8},
            {"container_id": 3, "name": "Ore Hold #C", "dedicated": true, "free": 0.9},
            {"container_id": 4, "name": "Crude Matter Hold #D", "dedicated": true, "free": 177.9}
        ],
        "items": []
    }));
    client.set_default("get_character_sheet", json!({"character_id": 1001, "tribe_id": null}));

    let log_path = dir.join("watch.ndjson");
    let sink = crate::telemetry::LogSink::spawn(&log_path, "test").unwrap();
    let cfg = DaemonConfig {
        stack_file: dir.join("stack.toml"),
        control_file: dir.join("daemon.control.json"),
        status_file: dir.join("daemon.status.json"),
        atlas_path: None,
        overlay_path: None,
        duel_policy_path: None,
        shields_path: None,
        auto_update_fetcher: None,
        hooks: Vec::new(),
        detour_hook: None,
        render_off: false,
        tick_interval: Duration::from_secs(1),
        max_ticks: 4,
    };
    let opts = RunOptions {
        poll_interval: Duration::ZERO,
        log: Some(sink.clone()),
        ..RunOptions::by(LocalOverlay::default())
    };
    run_arbiter_daemon_session(
        &mut client,
        &cfg,
        &opts,
        0,
        EventSignals::new(),
        LeaseHeartbeat::new(),
    )
    .await
    .unwrap();
    sink.flush();
    drop(opts);
    drop(sink);

    // Must never issue any cast command or quote.
    assert!(
        !client.history().iter().any(|c| c.command == "cast" || c.command == "get_cast_quote"),
        "must refuse before casting: {:?}",
        client.history().iter().map(|c| &c.command).collect::<Vec<_>>()
    );
    let log_text = std::fs::read_to_string(&log_path).unwrap_or_default();
    let failed: Vec<&str> = log_text
        .lines()
        .filter(|l| l.contains("\"name\":\"goal_failed\""))
        .collect();
    assert_eq!(failed.len(), 1, "expected 1 fatal goal_failed: {log_text}");
    assert!(failed[0].contains("refused before cast for upcoming harvest of \\\"Spar\\\""), "{}", failed[0]);
    assert!(failed[0].contains("Cargo Hold #A -4.4 m3 free"), "{}", failed[0]);
    assert!(failed[0].contains("Ore Hold #C 0.9 m3 free"), "{}", failed[0]);
    assert!(failed[0].contains("free space cannot take ore: Crude Matter Hold #D 177.9 m3 free"), "{}", failed[0]);
    assert!(failed[0].contains("\"attempts\":1"), "must fail on attempt 1 without retries: {}", failed[0]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn daemon_refuses_go_home_without_destination_before_step_one() {
    let dir = temp_dir("go_home_missing_dest");
    let mission = json!([
        {"do": "cast", "point": [1_000_000.0, 0.0, 0.0]},
        {"do": "flight", "to": "home"}
    ])
    .to_string();
    put_on_stack(&dir, &mission);

    let mut client = gmind_client::MockClient::new();
    client.set_default("get_ship_state", json!({
        "in_space": true, "ball_id": "self-1", "solar_system_id": 42,
        "position": [10_000.0, 0.0, 0.0], "speed": 0.0, "speed_fraction": 0.0, "max_speed": 77.0, "mode": 2
    }));
    client.set_default("get_temperature", json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}));
    client.set_default("get_shell_status", json!({"shell_points": 0.0, "shell_points_cap": 100.0}));
    client.set_default("get_vitals", json!({
        "hull_hp": 5000.0, "hull_damage": 0.0, "capacitor": 500.0, "capacitor_capacity": 500.0,
        "fuel": 1500.0, "fuel_capacity": 1500.0
    }));
    client.set_default("list_ships", json!({"ships": []}));
    client.set_default("list_abilities", json!({"ship_powered": true, "abilities": [], "modules": []}));
    client.set_default("list_modules", json!({"modules": []}));
    client.set_default("list_cargo", json!({"items": []}));
    client.set_default("get_character_sheet", json!({"character_id": 1001, "tribe_id": null}));

    let log_path = dir.join("watch.ndjson");
    let sink = crate::telemetry::LogSink::spawn(&log_path, "test").unwrap();
    let cfg = DaemonConfig {
        stack_file: dir.join("stack.toml"),
        control_file: dir.join("daemon.control.json"),
        status_file: dir.join("daemon.status.json"),
        atlas_path: None,
        overlay_path: None,
        duel_policy_path: None,
        shields_path: None,
        auto_update_fetcher: None,
        hooks: Vec::new(),
        detour_hook: None,
        render_off: false,
        tick_interval: Duration::from_secs(1),
        max_ticks: 4,
    };
    let opts = RunOptions {
        poll_interval: Duration::ZERO,
        log: Some(sink.clone()),
        ..RunOptions::by(LocalOverlay::default())
    };
    run_arbiter_daemon_session(
        &mut client,
        &cfg,
        &opts,
        0,
        EventSignals::new(),
        LeaseHeartbeat::new(),
    )
    .await
    .unwrap();
    sink.flush();
    drop(opts);
    drop(sink);

    assert!(
        !client.history().iter().any(|c| c.command == "cast" || c.command == "get_cast_quote"),
        "must refuse bare go_home before step 1 casts: {:?}",
        client.history().iter().map(|c| &c.command).collect::<Vec<_>>()
    );
    let log_text = std::fs::read_to_string(&log_path).unwrap_or_default();
    let failed: Vec<&str> = log_text
        .lines()
        .filter(|l| l.contains("\"name\":\"goal_failed\""))
        .collect();
    assert_eq!(failed.len(), 1, "expected 1 fatal goal_failed: {log_text}");
    assert!(failed[0].contains("go_home requires home_system_id"), "{}", failed[0]);
    assert!(failed[0].contains("\"attempts\":1"), "must fail on attempt 1: {}", failed[0]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn upcoming_can_put_fuel_kg_reserves_fuel_and_stops_at_board_ship() {
    let seq = |raw: &str| {
        let steps = crate::parse_mission_str(raw).unwrap();
        GoalKind::Sequence {
            steps: steps
                .into_iter()
                .map(|s| GoalKind::DelegatedStep {
                    step: Box::new(s.step),
                    completed: false,
                    next: None,
                    progress: Value::Null,
                    in_flight: false,
                    recovered_in_flight: false,
                })
                .collect(),
            cursor: 0,
        }
    };
    let lifted = seq(r#"[
        {"do": "cast", "point": [1000000, 0, 0]},
        {"do": "can_put", "items": {"D-Fuel": 700, "Railgun Slug": 20}},
        {"do": "board_ship", "target": {"assembly": "Other Hull"}},
        {"do": "can_put", "items": {"D-Fuel": 500}}
    ]"#);
    assert_eq!(upcoming_can_put_fuel_kg(&lifted), 700.0);

    let lifted_all = seq(r#"[
        {"do": "cast", "point": [1000000, 0, 0]},
        {"do": "can_put", "items": {"D-Fuel": "all"}}
    ]"#);
    assert!(upcoming_can_put_fuel_kg(&lifted_all).is_infinite());

    let lifted_non_fuel = seq(r#"[
        {"do": "cast", "point": [1000000, 0, 0]},
        {"do": "can_put", "items": {"Fuel Bay": 1, "Pyroxenite": 20}}
    ]"#);
    assert_eq!(upcoming_can_put_fuel_kg(&lifted_non_fuel), 0.0);
}

#[tokio::test(start_paused = true)]
async fn daemon_session_recovers_from_death_screen_via_emergency_shell_without_disconnecting() {
    let dir = temp_dir("auto_respawn_e2e");
    let stack_path = dir.join("stack.toml");
    let log_path = dir.join("watch.ndjson");
    crate::stack::save_stack_file(
        &stack_path,
        &crate::stack::StackFile {
            format: 1,
            missions: Vec::new(),
        },
    )
    .unwrap();

    let mut client = MockClient::new();
    // Tick 1: ship dead -> get_ship_state GameError -> get_respawn_state death_screen -> sever_connection.
    client.push_error(
        "get_ship_state",
        gmind_client::GameError::new(-32000, "no_ship", "No active ship"),
    );
    client.push_reply(
        "get_respawn_state",
        json!({
            "phase": "death_screen",
            "death": {"title": "Shell Lost", "solar_system_name": "TEST-1", "cause": "hull_loss"},
            "locations": null
        }),
    );
    client.set_default("sever_connection", json!({"issued": true, "pending": true}));
    // Tick 2..4: choosing_location; picks Emergency Shell on tick 2 and stays on cooldown on ticks 3..4.
    for _ in 0..3 {
        client.push_error(
            "get_ship_state",
            gmind_client::GameError::new(-32000, "no_ship", "No active ship"),
        );
    }
    client.set_default(
        "get_respawn_state",
        json!({
            "phase": "choosing_location",
            "death": null,
            "locations": [
                {
                    "solar_system_id": 1001,
                    "solar_system_name": "CRECHE-1",
                    "title": "Creche",
                    "method": "creche",
                    "spawn_index": 0,
                    "method_index": 0,
                    "available": true,
                    "ship_type_id": null
                },
                {
                    "solar_system_id": 2002,
                    "solar_system_name": "HOME-1",
                    "title": "Emergency Shell",
                    "method": "emergency_shell",
                    "spawn_index": 1,
                    "method_index": 2,
                    "available": true,
                    "ship_type_id": 500
                }
            ]
        }),
    );
    client.set_default(
        "respawn_at",
        json!({"issued": true, "pending": true, "solar_system_name": "HOME-1"}),
    );
    // Tick 7+: alive again in shade!
    client.set_default(
        "get_ship_state",
        json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 2002, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
    );
    client.set_default("get_temperature", json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}));
    client.set_default("get_shell_status", json!({"shell_points": 0.0, "shell_points_cap": 100.0}));
    client.set_default(
        "get_vitals",
        json!({"hull_hp": 1_000.0, "hull_damage": 0.0, "capacitor": 200.0, "capacitor_capacity": 200.0, "fuel": 500.0}),
    );
    client.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
    client.set_default("list_ships", json!({"ships": []}));
    client.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
    client.set_default("get_flight_input", json!({"guided": {"flight": null}}));
    client.set_default("list_abilities", json!({"ship_powered": true, "abilities": []}));
    client.set_default("get_beam_state", json!({"firing": false}));
    client.set_default("list_modules", json!({"modules": []}));
    client.set_default("list_cargo", json!({"items": [], "containers": []}));
    client.set_default("list_landmarks", json!({"landmarks": []}));
    client.set_default("list_nearby", json!({"objects": []}));
    client.set_default("list_industry", json!({"modules": []}));

    let mut cfg = DaemonConfig::with_defaults(stack_path).unwrap();
    cfg.status_file = dir.join("status.json");
    cfg.control_file = dir.join("control.json");
    cfg.atlas_path = Some(dir.join("atlas.json"));
    cfg.tick_interval = Duration::from_secs(2);
    cfg.max_ticks = 8;

    let sink = crate::telemetry::LogSink::spawn(&log_path, "test").unwrap();
    let opts = RunOptions {
        poll_interval: Duration::from_secs(2),
        log: Some(sink.clone()),
        ..RunOptions::by(LocalOverlay::default())
    };
    let rep = run_arbiter_daemon_session(
        &mut client,
        &cfg,
        &opts,
        0,
        EventSignals::new(),
        LeaseHeartbeat::new(),
    )
    .await
    .expect("daemon session must stay alive through death/respawn without disconnecting");
    assert!(rep.stopped_cleanly);
    sink.flush();
    drop(opts);
    drop(sink);

    let sever_calls = client.history().iter().filter(|c| c.command == "sever_connection").count();
    let respawn_calls: Vec<_> = client.history().iter().filter(|c| c.command == "respawn_at").collect();
    assert_eq!(sever_calls, 1, "expected 1 sever_connection");
    assert_eq!(respawn_calls.len(), 1, "expected 1 respawn_at");
    assert_eq!(
        respawn_calls[0].arguments,
        json!({"solar_system_id": 2002, "spawn_index": 1, "method_index": 2})
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn daemon_refuses_mission_before_step_one_when_craft_inputs_are_short() {
    let dir = temp_dir("craft_shortages_e2e");
    let stack_path = dir.join("stack.toml");
    let mission_path = dir.join("build_pod.json");
    let log_path = dir.join("watch.ndjson");
    let mission = r#"[
        {"do": "cast", "point": [1000000000.0, 0.0, 0.0]},
        {"do": "craft", "module": "Emergency Assembler", "recipe_id": 233, "runs": 1}
    ]"#;
    std::fs::write(&mission_path, declared(mission)).unwrap();
    crate::stack::save_stack_file(
        &stack_path,
        &crate::stack::StackFile {
            format: 1,
            missions: vec![crate::stack::StackFileEntry {
                assignment_id: None,
                id: "build-pod".into(),
                priority: 1,
                path: mission_path.display().to_string(),
                params: BTreeMap::new(),
            }],
        },
    )
    .unwrap();

    let mut client = MockClient::new();
    client.set_default(
        "get_ship_state",
        json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
    );
    client.set_default("get_temperature", json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}));
    client.set_default("get_shell_status", json!({"shell_points": 0.0, "shell_points_cap": 100.0}));
    client.set_default(
        "get_vitals",
        json!({"hull_hp": 1_000.0, "hull_damage": 0.0, "capacitor": 200.0, "capacitor_capacity": 200.0, "fuel": 500.0}),
    );
    client.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
    client.set_default("list_ships", json!({"ships": []}));
    client.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
    client.set_default("get_flight_input", json!({"guided": {"flight": null}}));
    client.set_default("list_abilities", json!({"ship_powered": true, "abilities": []}));
    client.set_default("get_beam_state", json!({"firing": false}));
    client.set_default("list_modules", json!({"modules": []}));
    client.set_default(
        "list_cargo",
        json!({"items": [{"item_id": 1, "type_name": "Structural Plate", "quantity": 100.0, "volume": 10.0}], "containers": []}),
    );
    client.set_default("list_landmarks", json!({"landmarks": []}));
    client.set_default("list_nearby", json!({"objects": []}));
    client.set_default(
        "list_industry",
        json!({"modules": [{"module_id": 50, "name": "Emergency Assembler", "job": {"state": "idle"}}]}),
    );
    client.set_default(
        "list_recipes",
        json!({"recipes": [{
            "recipe_id": 233,
            "name": "Command Pod",
            "output_name": "Command Pod",
            "output_qty": 1.0,
            "inputs_per_run": [
                {"type_name": "Structural Plate", "per_run": 300.0},
                {"type_name": "Control Frame", "per_run": 3.0}
            ]
        }]}),
    );

    let mut cfg = DaemonConfig::with_defaults(stack_path).unwrap();
    cfg.status_file = dir.join("status.json");
    cfg.control_file = dir.join("control.json");
    cfg.atlas_path = Some(dir.join("atlas.json"));
    cfg.tick_interval = Duration::from_millis(5);
    cfg.max_ticks = 4;

    let sink = crate::telemetry::LogSink::spawn(&log_path, "test").unwrap();
    let opts = RunOptions {
        poll_interval: Duration::ZERO,
        log: Some(sink.clone()),
        ..RunOptions::by(LocalOverlay::default())
    };
    run_arbiter_daemon_session(
        &mut client,
        &cfg,
        &opts,
        0,
        EventSignals::new(),
        LeaseHeartbeat::new(),
    )
    .await
    .unwrap();
    sink.flush();
    drop(opts);
    drop(sink);

    assert!(
        client
            .history()
            .iter()
            .all(|c| c.command != "cast" && c.command != "start_job"),
        "must refuse before step 1 casts or starts any job"
    );
    let log_text = std::fs::read_to_string(&log_path).unwrap_or_default();
    assert!(log_text.contains("\"name\":\"craft_shortages\""), "{log_text}");
    let failed: Vec<&str> = log_text
        .lines()
        .filter(|l| l.contains("\"name\":\"goal_failed\""))
        .collect();
    assert_eq!(failed.len(), 1, "expected 1 fatal goal_failed: {log_text}");
    assert!(failed[0].contains("Structural Plate") && failed[0].contains("Control Frame"), "{}", failed[0]);
    assert!(failed[0].contains("\"attempts\":1"), "must fail on attempt 1: {}", failed[0]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn shield_down_respects_mission_max_death_chance_and_reports_stationary_hold_stuck() {
    use crate::exec::leap_game::{LeapGame, Shield};
    let arms: crate::group_fire::Arms = serde_json::from_str(
        r#"{"pilots": {"GateWatcher": {"Cutting Laser": 2}}}"#,
    )
    .unwrap();

    // 1. Default max_death_chance (0.10): stationary ship at 26.4 km holds shield down and emits
    //    hold_stuck once stationary >= 3 min.
    let dir1 = temp_dir("shield_hold_stuck");
    let stack1 = dir1.join("stack.toml");
    let mission1 = dir1.join("leave.json");
    let log1 = dir1.join("watch.ndjson");
    std::fs::write(
        &mission1,
        json!({
            "format": 1,
            "steps": [{"do": "shield", "up": false}, {"do": "wait", "seconds": 1}]
        })
        .to_string(),
    )
    .unwrap();
    crate::stack::save_stack_file(
        &stack1,
        &crate::stack::StackFile {
            format: 1,
            missions: vec![crate::stack::StackFileEntry {
                assignment_id: None,
                id: "leave-default".into(),
                priority: 1,
                path: mission1.display().to_string(),
                params: BTreeMap::new(),
            }],
        },
    )
    .unwrap();
    let mut game1 = LeapGame::new([0.0; 3], [100_000.0, 0.0, 0.0], 0.0);
    game1.sunny_k = 200.0;
    game1.ship.hull_damage = 760.0; // 2,100 - 760 = 1,340 HP left
    game1.shield = Some(Shield::up());
    game1.players = vec![("GateWatcher", [23_000.0, 0.0, 0.0], [0.0; 3])];
    let mut cfg1 = DaemonConfig::with_defaults(stack1).unwrap();
    cfg1.status_file = dir1.join("status.json");
    cfg1.control_file = dir1.join("control.json");
    cfg1.atlas_path = Some(dir1.join("atlas.json"));
    cfg1.tick_interval = Duration::from_secs(60);
    cfg1.max_ticks = 6;
    let sink1 = crate::telemetry::LogSink::spawn(&log1, "test").unwrap();
    let opts1 = RunOptions {
        poll_interval: Duration::from_secs(1),
        log: Some(sink1.clone()),
        ..RunOptions::by(LocalOverlay {
            arms: std::sync::Arc::new(arms.clone()),
            avoid_pilots: vec!["GateWatcher".into()],
            ..LocalOverlay::default()
        })
    };
    run_arbiter_daemon_session(
        &mut game1,
        &cfg1,
        &opts1,
        0,
        EventSignals::new(),
        LeaseHeartbeat::new(),
    )
    .await
    .unwrap();
    sink1.flush();
    drop(opts1);
    drop(sink1);
    assert!(game1.is_shielded(), "default 0.10 limit must keep shield up");
    let text1 = std::fs::read_to_string(&log1).unwrap_or_default();
    let stuck: Vec<Value> = text1
        .lines()
        .filter_map(|l| serde_json::from_str(l).ok())
        .filter(|v: &Value| v["name"] == "hold_stuck")
        .collect();
    assert_eq!(stuck.len(), 1, "expected 1 hold_stuck notice after >= 3 min: {text1}");
    assert_eq!(stuck[0]["payload"]["ship_name"], "GateWatcher");
    assert!(stuck[0]["payload"]["stationary_s"].as_u64().unwrap_or(0) >= 180);
    assert!(
        stuck[0]["payload"]["message"]
            .as_str()
            .unwrap_or("")
            .contains("max_death_chance"),
        "{}",
        stuck[0]
    );
    let _ = std::fs::remove_dir_all(&dir1);

    // 2. Mission max_death_chance = 0.25 lets the exact same shield down order go through.
    let dir2 = temp_dir("shield_hold_override");
    let stack2 = dir2.join("stack.toml");
    let mission2 = dir2.join("leave_override.json");
    std::fs::write(
        &mission2,
        json!({
            "format": 1,
            "max_death_chance": 0.50,
            "steps": [{"do": "shield", "up": false}, {"do": "wait", "seconds": 1}]
        })
        .to_string(),
    )
    .unwrap();
    crate::stack::save_stack_file(
        &stack2,
        &crate::stack::StackFile {
            format: 1,
            missions: vec![crate::stack::StackFileEntry {
                assignment_id: None,
                id: "leave-override".into(),
                priority: 1,
                path: mission2.display().to_string(),
                params: BTreeMap::new(),
            }],
        },
    )
    .unwrap();
    let mut game2 = LeapGame::new([0.0; 3], [100_000.0, 0.0, 0.0], 0.0);
    game2.sunny_k = 200.0;
    game2.ship.hull_damage = 760.0; // 2,100 - 760 = 1,340 HP left
    game2.shield = Some(Shield::up());
    game2.players = vec![("GateWatcher", [23_000.0, 0.0, 0.0], [0.0; 3])];
    let mut cfg2 = DaemonConfig::with_defaults(stack2).unwrap();
    cfg2.status_file = dir2.join("status.json");
    cfg2.control_file = dir2.join("control.json");
    cfg2.atlas_path = Some(dir2.join("atlas.json"));
    cfg2.tick_interval = Duration::from_secs(2);
    cfg2.max_ticks = 4;
    let opts2 = RunOptions {
        poll_interval: Duration::from_millis(500),
        ..RunOptions::by(LocalOverlay {
            arms: std::sync::Arc::new(arms),
            ..LocalOverlay::default()
        })
    };
    run_arbiter_daemon_session(
        &mut game2,
        &cfg2,
        &opts2,
        0,
        EventSignals::new(),
        LeaseHeartbeat::new(),
    )
    .await
    .unwrap();
    assert!(
        !game2.is_shielded(),
        "mission max_death_chance=0.25 must lower shield and proceed"
    );
    let _ = std::fs::remove_dir_all(&dir2);
}

#[tokio::test(start_paused = true)]
async fn laid_cast_torch_reach_and_refuse_reach_cistern_fail_once_without_retry() {
    use ghost_world::cast::LIGHT_YEAR_M;

    for (tag, charge_need, deploy_error, expected_deploys) in [
        ("over_torch_capacity", Some(2_739.0), None, 0usize),
        (
            "raw_refuse_reach_cistern",
            None,
            Some("Your Capacitors cannot hold enough charge (RefuseReachCistern)".to_owned()),
            1usize,
        ),
    ] {
        let dir = temp_dir(&format!("laid_cast_reach_{tag}"));
        let stack = dir.join("stack.toml");
        let mission = dir.join("jump_out.json");
        let log_path = dir.join("watch.ndjson");
        std::fs::write(
            &mission,
            json!({
                "format": 1,
                "steps": [{"do": "laid_cast", "system": "SYS-B", "one_way": true}]
            })
            .to_string(),
        )
        .unwrap();
        crate::stack::save_stack_file(
            &stack,
            &crate::stack::StackFile {
                format: 1,
                missions: vec![crate::stack::StackFileEntry {
                    assignment_id: None,
                    id: format!("reach-{tag}"),
                    priority: 1,
                    path: mission.display().to_string(),
                    params: BTreeMap::new(),
                }],
            },
        )
        .unwrap();
        let mut game = LeapGame::new([1.2e12, 5.0e11, 0.0], [100_000.0, 0.0, 0.0], 0.0);
        game.laid.torches = 12;
        game.laid.distance_m = Some(84.0 * LIGHT_YEAR_M);
        game.laid.quote_charge_need_mj = charge_need;
        game.laid.torch_capacity_mj = 138.0;
        game.laid.deploy_error = deploy_error;

        let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-test").unwrap();
        let mut cfg = DaemonConfig::with_defaults(stack).unwrap();
        cfg.status_file = dir.join("status.json");
        cfg.control_file = dir.join("control.json");
        cfg.atlas_path = Some(dir.join("atlas.json"));
        cfg.tick_interval = Duration::from_secs(1);
        cfg.max_ticks = 6;
        let opts = RunOptions {
            poll_interval: Duration::from_secs(1),
            log: Some(sink.clone()),
            ..RunOptions::default()
        };
        run_arbiter_daemon_session(
            &mut game,
            &cfg,
            &opts,
            0,
            EventSignals::new(),
            LeaseHeartbeat::new(),
        )
        .await
        .unwrap();
        sink.flush();

        assert_eq!(
            game.calls.get("deploy_cast").copied().unwrap_or(0),
            expected_deploys,
            "{tag}: unexpected deploy_cast count"
        );
        assert_eq!(
            game.calls.get("charge_torches").copied().unwrap_or(0),
            1,
            "{tag}: must not retry the laid cast a second time"
        );
        assert_eq!(game.laid.torches, 12, "{tag}: no Torches should be spent");
        let lines = std::fs::read_to_string(&log_path).unwrap();
        let failed: Vec<Value> = lines
            .lines()
            .filter_map(|l| serde_json::from_str::<Value>(l).ok())
            .filter(|v| v["name"] == "goal_failed")
            .map(|v| v["payload"].clone())
            .collect();
        assert_eq!(failed.len(), 1, "{tag}: expected exactly 1 goal_failed, got {failed:?}");
        assert_eq!(failed[0]["attempts"], json!(1), "{tag}: must fail on attempt 1 without retry: {:?}", failed[0]);
        assert_eq!(failed[0]["fatal_invalid_params"], json!(true), "{tag}: {:?}", failed[0]);
        assert_eq!(failed[0]["reason"], json!("way_blocked"), "{tag}: {:?}", failed[0]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[tokio::test(start_paused = true)]
async fn laid_cast_in_caustic_and_same_system_miss_stop_without_burning_torches() {
    // 1. Daemon running a laid_cast mission from a Caustic where the game quotes an in-cell
    //    distance (1.2e13 m inside a 50,000 LS Caustic) must fail fatally on attempt 1 with
    //    0 Torches spent and never retry.
    let dir1 = temp_dir("laid_cast_caustic_fatal");
    let stack1 = dir1.join("stack.toml");
    let mission1 = dir1.join("jump_out.json");
    std::fs::write(
        &mission1,
        json!({
            "format": 1,
            "steps": [{"do": "laid_cast", "system": "SYS-B", "size_ls": 32000, "one_way": true, "min_chance": 0.70}]
        })
        .to_string(),
    )
    .unwrap();
    crate::stack::save_stack_file(
        &stack1,
        &crate::stack::StackFile {
            format: 1,
            missions: vec![crate::stack::StackFileEntry {
                assignment_id: None,
                id: "caustic-in-cell".into(),
                priority: 1,
                path: mission1.display().to_string(),
                params: BTreeMap::new(),
            }],
        },
    )
    .unwrap();
    let mut game1 = LeapGame::new([1.2e12, 5.0e11, 0.0], [100_000.0, 0.0, 0.0], 0.0);
    game1.laid.torches = 12;
    game1.laid.by_gates = false;
    game1.laid.scatter_m = 600_000.0;
    game1.laid.distance_m = Some(1.2e13);
    game1.laid.sizes = ["50,000 LS", "32,000 LS"];
    let mut cfg1 = DaemonConfig::with_defaults(stack1).unwrap();
    cfg1.status_file = dir1.join("status.json");
    cfg1.control_file = dir1.join("control.json");
    cfg1.atlas_path = Some(dir1.join("atlas.json"));
    cfg1.tick_interval = Duration::from_secs(1);
    cfg1.max_ticks = 6;
    let opts1 = RunOptions { poll_interval: Duration::from_secs(1), ..RunOptions::default() };
    run_arbiter_daemon_session(
        &mut game1,
        &cfg1,
        &opts1,
        0,
        EventSignals::new(),
        LeaseHeartbeat::new(),
    )
    .await
    .unwrap();
    assert_eq!(game1.laid.laid.len(), 0, "in-cell quote must not lay any Torches");
    assert_eq!(game1.laid.torches, 12, "all 12 Torches must stay aboard");
    let _ = std::fs::remove_dir_all(&dir1);

    // 2. If Throw 1 misses into BEYOND and Throw 2 from BEYOND also lands in BEYOND (same system),
    //    the daemon must treat "stayed in system" as fatal and stop immediately rather than
    //    looping through MAX_GOAL_CONSECUTIVE_FAILURES (5) and burning all remaining Torches.
    let dir2 = temp_dir("laid_cast_same_sys_fatal");
    let stack2 = dir2.join("stack.toml");
    let mission2 = dir2.join("miss_loop.json");
    std::fs::write(
        &mission2,
        json!({
            "format": 1,
            "steps": [{"do": "laid_cast", "system": "SYS-B", "size_ls": 50000, "one_way": true, "min_chance": 0.65}]
        })
        .to_string(),
    )
    .unwrap();
    crate::stack::save_stack_file(
        &stack2,
        &crate::stack::StackFile {
            format: 1,
            missions: vec![crate::stack::StackFileEntry {
                assignment_id: None,
                id: "miss-loop".into(),
                priority: 1,
                path: mission2.display().to_string(),
                params: BTreeMap::new(),
            }],
        },
    )
    .unwrap();
    let mut game2 = LeapGame::new([2.0e12, 0.0, 0.0], [100_000.0, 0.0, 0.0], 0.0);
    game2.laid.torches = 15;
    game2.laid.by_gates = false;
    game2.laid.misses = 5;
    game2.laid.scatter_m = 50_000.0 * crate::daemon::LIGHT_SECOND_M * 0.212;
    game2.laid.out_there = |command, args| match command {
        "get_ship_state" => Some(json!(crate::exec::leap_game::BEYOND)),
        "get_map_info" if args["system"] == "SYS-B" => Some(json!({
            "system_id": crate::exec::leap_game::SYS_B,
            "title": "SYS-B",
            "header": [{"text": "50,000 LS"}],
            "celestials": [{"kind": "stellar_object"}]
        })),
        _ => Some(json!({"systems": []})),
    };
    let mut cfg2 = DaemonConfig::with_defaults(stack2).unwrap();
    cfg2.status_file = dir2.join("status.json");
    cfg2.control_file = dir2.join("control.json");
    cfg2.atlas_path = Some(dir2.join("atlas.json"));
    cfg2.tick_interval = Duration::from_secs(1);
    cfg2.max_ticks = 8;
    let opts2 = RunOptions { poll_interval: Duration::from_secs(1), ..RunOptions::default() };
    run_arbiter_daemon_session(
        &mut game2,
        &cfg2,
        &opts2,
        0,
        EventSignals::new(),
        LeaseHeartbeat::new(),
    )
    .await
    .unwrap();
    assert!(
        game2.laid.laid.len() <= 2,
        "must stop after same-system miss instead of looping (laid {} times)",
        game2.laid.laid.len()
    );
    assert!(
        game2.laid.torches >= 9,
        "must keep remaining Torches instead of burning them in a loop ({} left)",
        game2.laid.torches
    );
    let _ = std::fs::remove_dir_all(&dir2);
}

#[tokio::test(start_paused = true)]
async fn a_mission_that_brings_the_ship_home_keeps_only_the_escape_reserve() {
    let out = json!({"do": "laid_cast", "system": "SYS-B", "size_ls": 9_000, "min_chance": 0.1});
    let to_gate = json!({"do": "cast", "gate_to": "SYS-B"});
    let [home, there, back] = ["SYS-HOME", "SYS-B", "SYS-A"].map(|name| json!({"do": "jump", "gate_to": name}));
    // A cast takes 170 kg and an escape 200 kg. The atlas knows no Stargate to the home system, so a round trip keeps the
    // two casts that its own steps take on the way back, and not the four of the policy.
    for (tag, steps, fuel_kg, goes) in [
        ("way home by Torches", vec![&out, &home], 800.0, true),
        ("no fuel for an escape", vec![&out, &home], 150.0, false),
        ("round trip by Torches", vec![&out, &back, &home], 800.0, true),
        ("no fuel for the way back by Torches", vec![&out, &back, &home], 500.0, false),
        ("way home by a Stargate", vec![&to_gate, &there, &home], 800.0, true),
        ("round trip by a Stargate", vec![&to_gate, &there, &back, &home], 800.0, true),
        ("no fuel for the way back by a Stargate", vec![&to_gate, &there, &back, &home], 600.0, false),
        ("an end from where no way is known", vec![&to_gate, &there], 800.0, false),
    ] {
        let (dir, (mut game, _)) = (temp_dir("way_home"), game_at_rest());
        let overlay = dir.join("overlay.toml");
        let policy = "home_system_id = 30000009\nhome_system_name = \"SYS-HOME\"\nreturn_casts_from_away = 4\n\
                      per_cast_fuel_kg = 170.0\nescape_reserve_kg = 200.0\n";
        std::fs::write(&overlay, format!("[fuel]\n{policy}")).unwrap();
        let mut atlas = Atlas::default();
        atlas.record_gate_link(30_000_001, Some("SYS-A"), 30_000_002, Some("SYS-B"), 1_000);
        atlas.save(&dir.join("atlas.json")).unwrap();
        (game.fuel_kg, game.laid.torches) = (fuel_kg, 6);
        game.gate = Some((add(game.position, [5.0e10, 0.0, 0.0]), 18_200.0));
        put_on_stack(&dir, &json!(steps).to_string());
        let (_, log) = Box::pin(watch_session(&mut game, &dir, 60, Some(overlay))).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let went = !game.laid.laid.is_empty() || !game.casts.is_empty();
        assert_eq!(went, goes, "{tag}: {:?}", named(&log, "goal_error"));
    }
}

#[tokio::test(start_paused = true)]
async fn a_merged_piece_gives_up_its_engines_and_is_cut_off_again_by_one_order() {
    use gmind_testgame::creche_game::{CrecheGame, Dock, Find, Outfit};
    let mission = r#"[
        {"do": "merge_section"},
        {"do": "uninstall", "type": "Thruster", "merged": true},
        {"do": "uninstall", "type": "Thruster", "merged": true},
        {"do": "uninstall", "type": "Thruster", "merged": true},
        {"do": "detach_section", "merged": true, "confirm": true},
        {"do": "uninstall", "type": "Thruster", "merged": true}
    ]"#;
    for restarts in [false, true] {
        let (dir, config) = in_folder("merged_piece");
        put_on_stack(&dir, mission);
        let state_path = config.status_file.with_file_name("daemon_state.json");
        let place = [500_000.0, 0.0, 0.0];
        let outside = vec![("Thruster", "y-"); 3];
        let piece = Find { id: "piece", owner: "Keeper", place, cargo: Vec::new(), outside };
        let mut outfit = Outfit::new(vec![piece]);
        outfit.pieces.insert("piece", 3);
        let own_engine = outfit.fit("Thruster", "y-", 0.0, 0.0);
        let dock = Dock { id: "piece", place, lane: "connect", ready: [1, 1], closes: |_| true, hold: Vec::new() };
        let mut game = CrecheGame::new(LeapGame::new(place, [0.0; 3], 0.0), vec![dock]).with_outfit(outfit);
        game.set_docked(Some(0));
        game.sections_take_s = 5.0;

        let options = RunOptions::by(LocalOverlay::default());
        let mut failed = None;
        let mut restarted = false;
        // Each round is one daemon: the first one ends after the merge when `restarts`.
        while failed.is_none() {
            let signals = Arc::clone(&game.ship.signals);
            let stack = StackWatch::new(config.stack_file.clone());
            let mut session =
                Session::begin(&mut game, Some(&config), stack, &options, 0, signals, LeaseHeartbeat::new()).await;
            let mut stops = false;
            for _ in 0..600 {
                session.step_once().await.unwrap();
                let state = ArbiterState::load(&state_path).unwrap_or_default();
                failed = state.failed_missions.values().next().cloned();
                let has_merged = state.goals.iter().any(|goal| !goal.merged_section_ids.is_empty());
                stops = restarts && !restarted && has_merged;
                if failed.is_some() || stops {
                    break;
                }
            }
            assert!(failed.is_some() || stops, "the order did not end (restarts: {restarts})");
            restarted |= stops;
        }

        assert_eq!(restarted, restarts);
        let why = failed.unwrap();
        assert!(why.contains("on the merged Sections"), "{why}");
        let now_s = game.ship.time_s;
        let outfit = game.outfit.as_ref().unwrap();
        assert_eq!(outfit.fitted("Thruster", now_s), vec![own_engine]);
        assert_eq!(outfit.section_ids(), vec![7, 8]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[tokio::test]
async fn can_put_persists_last_can_ball_id_across_restart_and_defers_auto_update_swap() {
    use crate::daemon::{
        AutoUpdateConfig, AutoUpdateFetcher, StagedAutoUpdate, read_daemon_status,
        save_auto_update, write_swap_request_full,
    };
    use crate::telemetry::LogSink;
    use std::sync::{Arc, Mutex};

    #[derive(Default)]
    struct CanHandoffState {
        ship_a_has_ore: bool,
        ship_b_has_ore: bool,
        on_ship_b: bool,
        can_present: bool,
        shield_up: bool,
        looted_ball_ids: Vec<u64>,
        renames: Vec<String>,
    }

    #[derive(Clone)]
    struct CanHandoffClient {
        state: Arc<Mutex<CanHandoffState>>,
        kept: Arc<Mutex<gmind_client::Kept>>,
    }

    impl GhostClient for CanHandoffClient {
        type Beside = Self;

        async fn beside(&self) -> Result<Self> {
            Ok(self.clone())
        }

        fn kept(&mut self) -> Option<gmind_client::KeptGuard<'_>> {
            Some(gmind_client::KeptGuard::Locked(self.kept.lock().unwrap()))
        }

        fn since_landing(&self) -> Option<Duration> {
            None
        }

        fn recent_events(&self, _name: &str, _within: Duration) -> Option<Vec<Value>> {
            None
        }

        fn set_harmless(&self, _ships: std::collections::HashSet<String>) {}

        fn is_in_front(&self) -> Option<bool> {
            None
        }

        fn holds_lease(&self) -> bool {
            true
        }

        async fn try_claim(&mut self, _controller_id: &str, _ttl_seconds: u32) -> Result<Value> {
            Ok(json!({"claimed": true, "lease_id": "l1", "ttl_s": 60}))
        }

        async fn release(&mut self) -> Result<()> {
            Ok(())
        }

        async fn wait_event(&mut self, _names: &[&str], _timeout: Duration) -> Result<Option<Value>> {
            Ok(None)
        }

        async fn call(&mut self, command: &str, arguments: Value) -> Result<Value> {
            let mut st = self.state.lock().unwrap();
            match command {
                "claim_lease" => Ok(json!({"lease_id": "l1", "ttl_s": 60})),
                "renew_lease" | "release_lease" | "stop" | "stack_all" => Ok(json!({"ok": true})),
                "get_ship_state" => {
                    let (ball_id, item_id, name) = if st.on_ship_b {
                        ("700002", 700_002u64, "Hull B")
                    } else {
                        ("700001", 700_001u64, "Hull A")
                    };
                    Ok(json!({
                        "in_space": true,
                        "ball_id": ball_id,
                        "ship_item_id": item_id,
                        "ship_name": name,
                        "solar_system_id": 30_000_001,
                        "position": [10_000.0, 0.0, 0.0],
                        "velocity": [0.0, 0.0, 0.0],
                        "speed": 0.0,
                    }))
                }
                "get_temperature" => {
                    Ok(json!({"external": 65.0, "internal": 75.0, "overheat_at": 500.0}))
                }
                "get_vitals" => Ok(json!({
                    "hull_hp": 2100.0,
                    "hull_damage": 0.0,
                    "capacitor": 500.0,
                    "capacitor_capacity": 500.0,
                    "fuel": 500.0,
                    "fuel_capacity": 900.0,
                })),
                "get_shell_status" => Ok(json!({"shell_points": 0.0, "shell_points_cap": 100.0})),
                "get_dock_status" => Ok(json!({"docked": false, "docking_mode": false})),
                "get_flight_input" => Ok(json!({"guided": {"flight": null}})),
                "get_cast_status" => Ok(json!({"plotted": false})),
                "get_character_sheet" => Ok(json!({"character_id": 1001, "tribe_id": 42})),
                "list_tribe_members" => Ok(json!({"members": [{"character_id": 1001}]})),
                "list_abilities" => {
                    let modules = if st.shield_up {
                        vec![json!({
                            "module_id": 9001,
                            "name": "Displacement Shield",
                            "type_name": "Displacement Shield",
                            "online": true,
                            "active": true,
                        })]
                    } else {
                        Vec::new()
                    };
                    Ok(json!({"ship_powered": true, "abilities": [], "modules": modules}))
                }
                "list_modules" => Ok(json!({"modules": []})),
                "list_industry" => Ok(json!({"modules": []})),
                "get_beam_state" | "get_mining_state" => Ok(json!({"firing": false})),
                "get_messages" => Ok(json!({"messages": []})),
                "get_ship_stats" | "set_render_enabled" | "list_stored_ships" => Ok(json!({})),
                "list_ships" => {
                    let ships = if st.on_ship_b {
                        Vec::new()
                    } else {
                        vec![json!({
                            "ball_id": "700002",
                            "npc": false,
                            "type_name": "Assembly",
                            "pilot_id": null,
                            "pilot_name": null,
                            "name": "Hull B",
                            "distance": 50.0,
                            "speed": 0.0,
                        })]
                    };
                    Ok(json!({"ships": ships}))
                }
                "list_nearby" | "list_overview" => {
                    let mut objects = Vec::new();
                    if !st.on_ship_b {
                        objects.push(json!({
                            "ball_id": "700002",
                            "category_name": "Ship",
                            "group_name": "Modular",
                            "name": "Hull B",
                            "distance": 50.0,
                        }));
                    }
                    if st.can_present {
                        objects.push(json!({
                            "ball_id": "700101",
                            "group_name": "Cargo Container",
                            "type_name": "Cargo Container",
                            "name": "Cargo Container",
                            "distance": 20.0,
                            "lootable": true,
                        }));
                    }
                    Ok(json!({"objects": objects}))
                }
                "list_cargo" => {
                    let has_ore = if st.on_ship_b { st.ship_b_has_ore } else { st.ship_a_has_ore };
                    let cid = if st.on_ship_b { 2 } else { 1 };
                    let items = if has_ore {
                        vec![json!({
                            "item_id": 700_201,
                            "container_id": cid,
                            "type_name": "Pyroxenite",
                            "quantity": 29.0,
                            "volume": 29.0,
                        })]
                    } else {
                        Vec::new()
                    };
                    Ok(json!({
                        "containers": [{"container_id": cid, "capacity": 350.0, "free": 300.0, "dedicated": false}],
                        "items": items,
                    }))
                }
                "jettison" => {
                    st.ship_a_has_ore = false;
                    st.can_present = true;
                    Ok(json!({"issued": true}))
                }
                "board_ship" => {
                    let target = arguments["ball_id"]
                        .as_u64()
                        .or_else(|| arguments["ball_id"].as_str().and_then(|s| s.parse().ok()));
                    assert_eq!(target, Some(700_002), "unexpected board_ship target: {arguments}");
                    st.on_ship_b = true;
                    Ok(json!({"issued": true, "settled": true}))
                }
                "list_container" => {
                    let target = arguments["ball_id"]
                        .as_u64()
                        .or_else(|| arguments["ball_id"].as_str().and_then(|s| s.parse().ok()));
                    assert_eq!(target, Some(700_101), "unexpected list_container target: {arguments}");
                    let items = if st.can_present {
                        vec![json!({
                            "item_id": 700_201,
                            "type_name": "Pyroxenite",
                            "quantity": 29.0,
                            "volume": 29.0,
                        })]
                    } else {
                        Vec::new()
                    };
                    Ok(json!({"ball_id": "700101", "items": items}))
                }
                "loot" => {
                    let target = arguments["ball_id"]
                        .as_u64()
                        .or_else(|| arguments["ball_id"].as_str().and_then(|s| s.parse().ok()))
                        .expect("loot ball_id");
                    st.looted_ball_ids.push(target);
                    assert_eq!(target, 700_101);
                    st.can_present = false;
                    st.ship_b_has_ore = true;
                    Ok(json!({"issued": true}))
                }
                "rename_ship" => {
                    if let Some(name) = arguments["name"].as_str() {
                        st.renames.push(name.to_owned());
                    }
                    Ok(json!({"ok": true}))
                }
                other => anyhow::bail!("unexpected RPC in CanHandoffClient: {other} ({arguments})"),
            }
        }
    }

    // Helper checks on ActiveGoal::has_pending_can_handoff.
    {
        let mut dump_only = crate::arbiter::mission_to_active_goal(
            "dump",
            2,
            "sha-dump",
            &crate::step::parse_mission_str(r#"[{"do": "can_put", "items": {"Pyroxenite": 5}}]"#).unwrap(),
        )
        .unwrap();
        dump_only.last_can_ball_id = Some("700101".into());
        assert!(!dump_only.has_pending_can_handoff(), "dump-only mission has no pending can_take");

        let mut two_pairs = crate::arbiter::mission_to_active_goal(
            "two-pairs",
            2,
            "sha-two",
            &crate::step::parse_mission_str(
                r#"[
                    {"do": "can_put", "items": {"Pyroxenite": 5}},
                    {"do": "can_take"},
                    {"do": "can_put", "items": {"Pyroxenite": 5}},
                    {"do": "can_take"}
                ]"#,
            )
            .unwrap(),
        )
        .unwrap();
        two_pairs.last_can_ball_id = Some("700101".into());
        if let GoalKind::Sequence { cursor, .. } = &mut two_pairs.goal {
            *cursor = 2; // At second can_put: old can_id must not block before second can_put.
        }
        assert!(
            !two_pairs.has_pending_can_handoff(),
            "a later can_put resets the handoff boundary before any subsequent can_take"
        );
    }

    let dir = temp_dir("can_put_restart_and_auto_update");
    let status = dir.join("daemon.status.json");
    let control = dir.join("daemon.control.json");
    let log_file = dir.join("watch.ndjson");
    let state_path = dir.join("daemon_state.json");
    let mission_steps = json!([
        {"do": "can_put", "items": {"Pyroxenite": 29}, "require_friend": false},
        {"do": "wait", "seconds": 0.4, "reason": "handoff window", "until": "0.4 s elapsed"},
        {"do": "board_ship", "target": "700002"},
        {"do": "can_take"},
        {"do": "rename_ship", "name": "After-Take"}
    ]);
    put_on_stack(&dir, &mission_steps.to_string());

    // Stage an automatic update binary before the session starts, with shield UP so we also
    // verify `shielded_at_rest` cannot bypass the pending can-handoff swap deferral.
    save_auto_update(
        &status,
        &AutoUpdateConfig {
            enabled: true,
            no_relaunch: true,
            ..AutoUpdateConfig::default()
        },
    )
    .unwrap();
    let stage_dir = dir.join("stage_v99");
    std::fs::create_dir_all(&stage_dir).unwrap();
    let staged_exe = stage_dir.join("gmind_v99");
    std::fs::write(&staged_exe, b"staged-binary").unwrap();
    let make_fetcher = |stage_dir: PathBuf, staged_exe: PathBuf| {
        AutoUpdateFetcher::new(move |_| {
            Ok(Some(StagedAutoUpdate {
                id: "newsha99".into(),
                version: "edge-newsha99".into(),
                staged_exe: staged_exe.clone(),
                cleanup_dir: stage_dir.clone(),
            }))
        })
    };

    let shared = Arc::new(Mutex::new(CanHandoffState {
        ship_a_has_ore: true,
        shield_up: false,
        ..CanHandoffState::default()
    }));
    let mut client1 = CanHandoffClient {
        state: Arc::clone(&shared),
        kept: Arc::new(Mutex::new(gmind_client::Kept::default())),
    };
    let sink1 = LogSink::spawn(&log_file, "test").unwrap();
    let cfg1 = DaemonConfig {
        stack_file: dir.join("stack.toml"),
        control_file: control.clone(),
        status_file: status.clone(),
        atlas_path: None,
        overlay_path: None,
        duel_policy_path: None,
        shields_path: None,
        auto_update_fetcher: Some(make_fetcher(stage_dir.clone(), staged_exe.clone())),
        hooks: Vec::new(),
        detour_hook: None,
        render_off: false,
        tick_interval: Duration::from_millis(15),
        max_ticks: 200,
    };
    let opts1 = RunOptions {
        poll_interval: Duration::ZERO,
        log: Some(sink1.clone()),
        ..RunOptions::default()
    };

    // Session 1: run step 0 (can_put), verify auto_update and safe_only swap both defer during
    // the wait window, then step through board_ship and abruptly stop (simulating a restart
    // right between board_ship and can_take).
    let mut session1 = Session::begin(
        &mut client1,
        Some(&cfg1),
        StackWatch::new(cfg1.stack_file.clone()),
        &opts1,
        0,
        EventSignals::new(),
        LeaseHeartbeat::new(),
    )
    .await;
    // Avoid spawning an OS swap helper if watch_auto_update ever tried to swap.
    session1.status.exe_path = None;

    // Wait for can_put to finish and for auto_update fetcher to stage its binary.
    for _ in 0..40 {
        let rep = session1.step_once().await.unwrap();
        assert!(rep.is_none(), "session 1 must not swap while can_put handoff is pending");
        let persisted = ArbiterState::load(&state_path).unwrap_or_default();
        if persisted.goals.first().and_then(|g| g.last_can_ball_id.as_deref()) == Some("700101")
            && session1.auto_update.staged.is_some()
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(15)).await;
    }
    let persisted1 = ArbiterState::load(&state_path).unwrap();
    sink1.flush();
    let log_after_put = std::fs::read_to_string(&log_file).unwrap_or_default();
    assert_eq!(
        persisted1.goals.first().and_then(|g| g.last_can_ball_id.as_deref()),
        Some("700101"),
        "daemon_state.json must persist last_can_ball_id after can_put (log={log_after_put})"
    );
    assert!(
        persisted1.goals[0].has_pending_can_handoff(),
        "goal must report pending can handoff after can_put"
    );

    // Raise Displacement Shield after can_put (matching live can_put -> shield -> board_ship -> can_take)
    // to verify `shielded_at_rest` cannot bypass the pending can-handoff swap deferral.
    shared.lock().unwrap().shield_up = true;
    // Step once with a safe_only swap request written to control_file (like ghub does):
    // both watch_auto_update and hand_over_if_asked must defer even though shield_up == true.
    write_swap_request_full(&control, "safe swap during can handoff", true, true).unwrap();
    let rep_during_handoff = session1.step_once().await.unwrap();
    assert!(
        rep_during_handoff.is_none(),
        "safe_only swap must defer while can_put -> can_take handoff is pending"
    );
    let st_during = read_daemon_status(&status).unwrap().unwrap();
    assert_eq!(
        st_during.safe_to_restart,
        Some(false),
        "daemon.status.json must report safe_to_restart=false while can handoff is pending"
    );
    sink1.flush();
    let log1 = std::fs::read_to_string(&log_file).unwrap();
    assert!(
        log1.contains("\"auto_update_waiting\"") && log1.contains("uncollected jettisoned can handoff"),
        "expected auto_update_waiting for pending can handoff, got: {log1}"
    );
    assert!(
        !log1.contains("\"auto_update_swapping\""),
        "watch_auto_update must not swap while can handoff is pending: {log1}"
    );

    // Lower shield, clear control file, and advance through wait + board_ship (stopping before can_take).
    shared.lock().unwrap().shield_up = false;
    let _ = std::fs::remove_file(&control);
    for _ in 0..80 {
        let rep = session1.step_once().await.unwrap();
        assert!(rep.is_none(), "must not swap before can_take completes");
        if shared.lock().unwrap().on_ship_b {
            break;
        }
        tokio::time::sleep(Duration::from_millis(15)).await;
    }
    assert!(shared.lock().unwrap().on_ship_b, "expected board_ship to switch to Hull B");
    assert!(
        shared.lock().unwrap().looted_ball_ids.is_empty(),
        "can_take should not have run yet before simulated restart"
    );
    let persisted_after_board = ArbiterState::load(&state_path).unwrap();
    assert_eq!(
        persisted_after_board.goals.first().and_then(|g| g.last_can_ball_id.as_deref()),
        Some("700101"),
        "last_can_ball_id must remain persisted across board_ship"
    );
    drop(session1);

    // Session 2: brand-new daemon process with fresh RunOptions (in-memory last_can_ball_id is None).
    // Seed Session 2's base options with a bogus id to also verify per-goal isolation uses
    // goal.last_can_ball_id ("700101") rather than whatever sat on self.options.
    let mut client2 = CanHandoffClient {
        state: Arc::clone(&shared),
        kept: Arc::new(Mutex::new(gmind_client::Kept::default())),
    };
    let sink2 = LogSink::spawn(&log_file, "test-restarted").unwrap();
    let cfg2 = DaemonConfig {
        stack_file: dir.join("stack.toml"),
        control_file: control.clone(),
        status_file: status.clone(),
        atlas_path: None,
        overlay_path: None,
        duel_policy_path: None,
        shields_path: None,
        auto_update_fetcher: None,
        hooks: Vec::new(),
        detour_hook: None,
        render_off: false,
        tick_interval: Duration::from_millis(15),
        max_ticks: 200,
    };
    let opts2 = RunOptions {
        poll_interval: Duration::ZERO,
        log: Some(sink2.clone()),
        ..RunOptions::default()
    };
    *opts2.last_can_ball_id.lock().unwrap() = Some("999999".into());

    let mut session2 = Session::begin(
        &mut client2,
        Some(&cfg2),
        StackWatch::new(cfg2.stack_file.clone()),
        &opts2,
        0,
        EventSignals::new(),
        LeaseHeartbeat::new(),
    )
    .await;
    for _ in 0..40 {
        let _ = session2.step_once().await.unwrap();
        let done = {
            let st = shared.lock().unwrap();
            st.ship_b_has_ore && st.renames.iter().any(|r| r == "After-Take")
        };
        if done {
            break;
        }
        tokio::time::sleep(Duration::from_millis(15)).await;
    }
    {
        let st = shared.lock().unwrap();
        assert_eq!(
            st.looted_ball_ids,
            vec![700_101],
            "restarted daemon must recover persisted last_can_ball_id 700101 for can_take"
        );
        assert!(st.ship_b_has_ore, "Pyroxenite must be looted aboard Hull B");
        assert_eq!(st.renames, vec!["After-Take"]);
    }

    // Once can_take and the mission complete, a safe_only swap request is accepted immediately.
    write_swap_request_full(&control, "safe swap after can_take", true, true).unwrap();
    let rep_after = session2.step_once().await.unwrap();
    assert_eq!(
        rep_after.and_then(|r| r.exit_code),
        Some(crate::daemon::SWAP_RELAUNCH_EXIT_CODE),
        "safe_only swap must proceed once the can handoff finishes"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn daemon_mission_survives_respawn_hull_change_and_runs_next_step() {
    let dir = temp_dir("respawn_mission_survives");
    let stack_path = dir.join("stack.toml");
    let mission_path = dir.join("respawn_and_rename.json");
    let log_path = dir.join("watch.ndjson");
    let mission = r#"[
        {"do": "respawn", "at": "Emergency Shell", "timeout_s": 5},
        {"do": "rename_ship", "name": "Fresh-Shell"}
    ]"#;
    std::fs::write(&mission_path, mission).unwrap();
    std::fs::write(
        &stack_path,
        format!(
            "[[missions]]\nid = \"respawn-next\"\npriority = 2\npath = \"{}\"\n",
            mission_path.display()
        ),
    )
    .unwrap();

    let mut client = MockClient::new();
    // Initial observe tick on old ship 100, then execute_respawn reads 100, then wakes on 200.
    client.push_reply(
        "get_ship_state",
        json!({"in_space": true, "solar_system_id": 1001, "ship_item_id": 100, "speed": 0.0, "position": [0.0, 0.0, 0.0]}),
    );
    client.push_reply(
        "get_ship_state",
        json!({"in_space": true, "solar_system_id": 1001, "ship_item_id": 100, "speed": 0.0, "position": [0.0, 0.0, 0.0]}),
    );
    client.set_default(
        "get_ship_state",
        json!({"in_space": true, "solar_system_id": 1002, "ship_item_id": 200, "speed": 0.0, "position": [0.0, 0.0, 0.0]}),
    );
    client.set_default(
        "get_temperature",
        json!({"internal_temp_k": 290.0, "external_temp_k": 100.0, "in_shadow": true}),
    );
    client.set_default(
        "get_vitals",
        json!({"hull_hp": 1_000.0, "hull_damage": 0.0, "capacitor": 200.0, "capacitor_capacity": 200.0, "fuel": 500.0}),
    );
    client.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
    client.set_default("list_ships", json!({"ships": []}));
    client.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
    client.set_default("get_flight_input", json!({"guided": {"flight": null}}));
    client.set_default("list_abilities", json!({"ship_powered": true, "abilities": []}));
    client.set_default("get_beam_state", json!({"firing": false}));
    client.set_default("list_modules", json!({"modules": []}));
    client.set_default("list_cargo", json!({"items": [], "containers": []}));
    client.set_default("list_landmarks", json!({"landmarks": []}));
    client.set_default("list_nearby", json!({"objects": []}));
    client.set_default("list_industry", json!({"modules": []}));
    client.set_default("self_destruct", json!({"outcome": "accepted", "asked": false}));
    client.push_reply(
        "get_respawn_state",
        json!({
            "phase": "choosing_location",
            "locations": [
                {
                    "solar_system_id": 1002,
                    "solar_system_name": "SYS-B",
                    "title": "Emergency Shell",
                    "method": "shell",
                    "spawn_index": 0,
                    "method_index": 1,
                    "available": true
                }
            ]
        }),
    );
    client.set_default("get_respawn_state", json!({"phase": "none", "locations": null}));
    client.set_default("respawn_at", json!({"issued": true}));
    client.set_default("rename_ship", json!({"ok": true}));

    let mut cfg = DaemonConfig::with_defaults(stack_path).unwrap();
    cfg.status_file = dir.join("status.json");
    cfg.control_file = dir.join("control.json");
    cfg.atlas_path = Some(dir.join("atlas.json"));
    cfg.tick_interval = Duration::from_millis(10);
    cfg.max_ticks = 6;

    let sink = crate::telemetry::LogSink::spawn(&log_path, "test").unwrap();
    let opts = RunOptions {
        poll_interval: Duration::from_millis(10),
        log: Some(sink.clone()),
        ..RunOptions::by(LocalOverlay::default())
    };
    let signals = EventSignals::new();
    let rep = run_arbiter_daemon_session(
        &mut client,
        &cfg,
        &opts,
        0,
        signals,
        LeaseHeartbeat::new(),
    )
    .await
    .expect("daemon session must complete post-respawn step");
    assert!(rep.stopped_cleanly);
    sink.flush();
    drop(opts);
    drop(sink);

    assert_eq!(
        client.history().iter().filter(|c| c.command == "self_destruct").count(),
        1
    );
    assert_eq!(
        client.history().iter().filter(|c| c.command == "respawn_at").count(),
        1
    );
    let renames: Vec<_> = client
        .history()
        .iter()
        .filter(|c| c.command == "rename_ship")
        .collect();
    assert_eq!(
        renames.len(),
        1,
        "post-respawn rename_ship step must run instead of being cancelled by handle_ship_lost"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

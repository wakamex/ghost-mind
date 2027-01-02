use super::*;

/// Scripted printer that holds one job at a time, finished once somebody has looked `looks` times.
struct PrinterGame {
    mock: MockClient,
    name: &'static str,
    job: Option<u64>,
    looks: u32,
    started: Vec<u64>,
    collected: Vec<u64>,
    /// Each claim of the writer lease, and each time it was given back.
    leases: Vec<bool>,
}

impl GhostClient for PrinterGame {
    type Beside = MockClient;

    async fn beside(&self) -> Result<MockClient> {
        self.mock.beside().await
    }

    async fn call(&mut self, command: &str, arguments: Value) -> Result<Value> {
        match command {
            "list_industry" => {
                let state = if self.looks == 0 { "ready" } else { "running" };
                self.looks = self.looks.saturating_sub(1);
                Ok(json!({"modules": [{
                    "job": self.job.map(|recipe| json!({"recipe_id": recipe, "state": state})),
                    "kind": "printer",
                    "module_id": 11,
                    "name": self.name,
                    "online": true
                }]}))
            }
            "start_job" => {
                assert!(self.mock.holds_lease(), "another program could act now");
                anyhow::ensure!(self.job.is_none(), "the printer still holds a job");
                let recipe = arguments["recipe_id"].as_u64().unwrap();
                self.job = Some(recipe);
                self.started.push(recipe);
                Ok(json!({"started": true}))
            }
            "collect_output" => {
                anyhow::ensure!(self.looks == 0, "the job is not finished");
                self.collected.extend(self.job.take());
                Ok(json!({"collected": true}))
            }
            _ => self.mock.call(command, arguments).await,
        }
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
        self.leases.push(true);
        self.mock.try_claim(controller_id, ttl_seconds).await
    }

    async fn release(&mut self) -> Result<()> {
        self.leases.push(false);
        self.mock.release().await
    }

    async fn wait_event(&mut self, names: &[&str], timeout: Duration) -> Result<Option<Value>> {
        self.mock.wait_event(names, timeout).await
    }
}

impl PrinterGame {
    /// A ship at rest in the shade whose printer holds a job of recipe `job`.
    fn holding(name: &'static str, job: u64) -> Self {
        let mut mock = MockClient::new();
        mock.set_default(
            "get_ship_state",
            json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
        );
        mock.set_default(
            "get_temperature",
            json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
        );
        mock.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
        mock.set_default(
            "get_vitals",
            json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 900.0}),
        );
        mock.set_default("list_ships", json!({"ships": []}));
        let module = json!({"module_id": 11, "type_name": name, "group_name": "Manufacturing", "online": true});
        mock.set_default("list_modules", json!({"modules": [module]}));
        let (job, looks) = (Some(job), 0);
        Self { mock, name, job, looks, started: Vec::new(), collected: Vec::new(), leases: Vec::new() }
    }

    /// Runs the daemon for `max_ticks` on the stack file in `dir`, and returns how many missions it finished.
    async fn run_daemon(&mut self, dir: &Path, sink: &crate::telemetry::LogSink, max_ticks: u64) -> u64 {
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
            tick_interval: Duration::ZERO,
            max_ticks,
        };
        let options = RunOptions {
            poll_interval: Duration::ZERO,
            log: Some(sink.clone()),
            ..RunOptions::default()
        };
        let session = run_arbiter_daemon_session(
            self,
            &cfg,
            &options,
            0,
            EventSignals::new(),
            LeaseHeartbeat::new(),
        );
        session.await.unwrap().stack_runs
    }
}

#[tokio::test]
async fn the_fuel_mission_empties_the_printer_and_prints_two_batches() {
    for name in ["Emergency Printer", "Printer"] {
        // The printer is done with the last job, or still at it.
        for looks in [0, 3] {
            let mission_json = json!({
                "format": 1,
                "name": "Print Fuel",
                "steps": [
                    {"do": "craft", "module": name, "recipe_id": 300, "runs": 5},
                    {"do": "craft", "module": name, "recipe_id": 300, "runs": 5}
                ]
            })
            .to_string();
            let mission = crate::mission::parse_mission_doc_str(&mission_json).unwrap();
            let mut game = PrinterGame { looks, ..PrinterGame::holding(name, 315) };
            game.try_claim("test", 30).await.unwrap();
            let options = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
            run_mission(&mut game, &mission.steps, &options).await.unwrap();
            assert_eq!((game.collected, game.started), (vec![315, 300, 300], vec![300, 300]), "{name}, {looks}");

            let dir = temp_dir(&format!("fuel_{looks}_{}", name.len()));
            let file = dir.join("print-fuel.json");
            std::fs::write(&file, &mission_json).unwrap();
            let entry = crate::stack::StackFileEntry {
                assignment_id: None,
                id: "fuel".into(),
                priority: 2,
                path: file.display().to_string(),
                params: BTreeMap::new(),
            };
            let stack = crate::stack::StackFile { format: 1, missions: vec![entry] };
            crate::stack::save_stack_file(&dir.join("stack.toml"), &stack).unwrap();
            let sink = crate::telemetry::LogSink::spawn(dir.join("watch.ndjson"), "gmind-daemon").unwrap();
            let mut game = PrinterGame { looks, ..PrinterGame::holding(name, 315) };
            let done = game.run_daemon(&dir, &sink, 200).await;
            assert_eq!((game.collected, game.started), (vec![315, 300, 300], vec![300, 300]), "{name}, {looks}");
            assert_eq!(done, 1, "{name}, {looks}");
            sink.flush();
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}

#[tokio::test]
async fn craft_goal_counts_only_the_batches_it_started_across_a_restart() {
    // What an earlier mission left in the printer: another recipe, or one of the same kind.
    for (leftover, machine) in [(315, r#""module_id": 11"#), (300, r#""module": "Emergency Printer""#)] {
        let dir = temp_dir(&format!("craft_leftover_{leftover}"));
        let log_path = dir.join("watch.ndjson");
        let stack_path = dir.join("stack.toml");
        let craft_path = dir.join("fuel.json");
        let step = format!(r#"{{"do": "craft", {machine}, "recipe_id": 300, "runs": 5}}"#);
        std::fs::write(&craft_path, declared(&format!("[{step}, {step}]"))).unwrap();
        crate::stack::save_stack_file(
            &stack_path,
            &crate::stack::StackFile {
                format: 1,
                missions: vec![crate::stack::StackFileEntry {
                    assignment_id: Some("request-17".into()),
                    id: "fuel".into(),
                    priority: 2,
                    path: craft_path.display().to_string(),
                    params: BTreeMap::new(),
                }],
            },
        )
        .unwrap();

        // The first session ends while the goal's first batch is still in the printer.
        let mut game = PrinterGame::holding("Emergency Printer", leftover);
        let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-daemon").unwrap();
        let mut goals_done = 0;
        for max_ticks in [5, 80] {
            goals_done += game.run_daemon(&dir, &sink, max_ticks).await;
        }
        sink.flush();

        assert_eq!(game.collected, [leftover, 300, 300], "leftover {leftover}");
        assert_eq!((game.started, goals_done), (vec![300, 300], 1), "leftover {leftover}");
        let rows = operations(&log_path);
        let mission: Vec<_> = rows.iter().filter(|r|r["mission"] == "fuel").collect();
        let accepted = mission.iter().find(|r|r["name"] == "mission_accepted").unwrap();
        assert_eq!(accepted["assignment_id"], "request-17");
        assert!(mission.iter().all(|r|r["mission_execution_id"] == accepted["mission_execution_id"]));
        assert!(mission.iter().any(|r|r["name"] == "mission_restored"));
        assert!(mission.iter().any(|r|r["name"] == "mission_completed"));
        let log = std::fs::read_to_string(&log_path).unwrap();
        let records = log.lines().map(|l| serde_json::from_str::<Value>(l).unwrap());
        let crafted: Vec<Value> = records
            .filter(|r| r["name"] == "crafted")
            .map(|r| r["payload"]["recipe_id"].clone())
            .collect();
        assert_eq!(crafted, [leftover, 300, 300], "leftover {leftover}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// The game takes five runs in a job.
#[tokio::test(start_paused = true)]
async fn a_craft_goes_on_with_the_runs_that_one_job_does_not_take() {
    let craft = json!([{"do": "craft", "module_id": PRINTER_ID, "recipe_id": 300, "runs": 12}]).to_string();
    let flight = json!([flight_for(90.0)]).to_string();
    // The daemon starts again while the first job, or the last one, is in the printer.
    for (tag, missions, sessions) in [
        ("alone", vec![("prints", craft.as_str())], vec![80]),
        ("beside_a_flight", vec![("flight", &flight), ("prints", &craft)], vec![110]),
        ("restarted_at_the_first", vec![("prints", &craft)], vec![5, 80]),
        ("restarted_at_the_last", vec![("prints", &craft)], vec![32, 40]),
    ] {
        let (mut game, _) = game_at_rest();
        (game.printer.borrow_mut().job_s, game.printer.borrow_mut().most_runs) = (Some(10.0), Some(5));
        let dir = temp_dir(&format!("runs_{tag}"));
        put_all_on_stack(&dir, &missions);
        let mut logs = Vec::new();
        for ticks in sessions {
            let (state, log) = Box::pin(watch_session(&mut game, &dir, ticks, None)).await.unwrap();
            logs.push((state.goals.len(), log));
        }
        let printer = game.printer.borrow();
        assert_eq!((&printer.runs[..], printer.collected.len()), (&[5, 5, 2][..], 3), "{tag}: {printer:?}");
        let (goals_left, log) = logs.last().unwrap();
        assert_eq!((*goals_left, told(log, "goal_error").len()), (0, 0), "{tag}: {log:#?}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// What a job has made is aboard also when the answer that says so was lost, or when somebody else has taken it out.
#[tokio::test(start_paused = true)]
async fn a_job_that_is_gone_from_its_machine_is_not_made_again() {
    /// Its name, the missions, the ticks of a session, which answers are lost, and what happens between two sessions.
    type Case<'a> = (&'a str, Vec<(&'a str, &'a str)>, u64, fn(usize) -> bool, Change);
    let craft = json!([{"do": "craft", "module_id": PRINTER_ID, "recipe_id": 300, "runs": 12}]).to_string();
    let flight = r#"[{"do": "wait", "seconds": 90, "parked_ok": 12}]"#;
    let (alone, beside_a_flight) = (vec![("prints", craft.as_str())], vec![("flight", flight), ("prints", &craft)]);
    let by_hand = |game: &mut LeapGame| _ = game.reply("collect_output", &json!({"module_id": PRINTER_ID})).unwrap();
    // The game takes five runs in a job, so there are three. An answer that is lost takes only its own connection along.
    let cases: [Case; 6] = [
        ("the_first", alone.clone(), 80, |before| before == 0, |_| ()),
        ("the_last", alone.clone(), 80, |before| before == 2, |_| ()),
        ("each", alone.clone(), 80, |_| true, |_| ()),
        ("the_first_beside_a_flight", beside_a_flight.clone(), 80, |before| before == 0, |_| ()),
        ("each_beside_a_flight", beside_a_flight, 80, |_| true, |_| ()),
        ("by_hand_while_the_daemon_is_away", alone, 5, |_| false, by_hand),
    ];
    for (tag, missions, ticks, loses, meanwhile) in cases {
        let (mut game, _) = game_at_rest();
        let dir = temp_dir(&format!("gone_{tag}"));
        put_all_on_stack(&dir, &missions);
        let (job_s, made) = (10.0, game.printer.clone());
        (made.borrow_mut().job_s, made.borrow_mut().most_runs) = (Some(job_s), Some(5));
        made.borrow_mut().loses = Some(loses);
        let (mut goals_left, mut sessions) = (missions.len(), 0);
        while goals_left > 0 {
            sessions += 1;
            assert!(sessions < 20, "{tag}: {:?}", made.borrow());
            if let Ok((state, _)) = Box::pin(watch_session(&mut game, &dir, ticks, None)).await {
                goals_left = state.goals.len();
            }
            game.pass(job_s).await;
            meanwhile(&mut game);
        }
        assert_eq!((&made.borrow().runs[..], made.borrow().collected.len()), (&[5, 5, 2][..], 3), "{tag}");
        let log = decisions(&dir.join("watch.ndjson"));
        let _ = std::fs::remove_dir_all(&dir);
        let told = ["crafted", "mission_done", "goal_failed"].map(|name| named(&log, name).len());
        assert_eq!(told, [3, missions.len(), 0], "{tag}: {log:#?}");
    }
}


#[tokio::test(start_paused = true)]
async fn a_step_added_during_a_flight_goes_right_after_it_and_the_mission_then_goes_on() {
    let dir = temp_dir("by_hand");
    let entry = |id: &str, priority: u32, points: &[Vec3]| {
        let path = dir.join(format!("{id}.json"));
        let to = |point: &Vec3| json!({"do": "flight", "to": "point", "point": point, "gap": 100, "economy": 1.0});
        let flights = points.iter().map(to);
        std::fs::write(&path, declared(&flights.collect::<Value>().to_string())).unwrap();
        let (id, path) = (id.to_owned(), path.display().to_string());
        crate::stack::StackFileEntry { assignment_id: None, id, priority, path, params: BTreeMap::new() }
    };
    let stack = |missions| crate::stack::StackFile { format: 1, missions };
    let (home, far, side) = ([500_000.0, 0.0, 0.0], [503_000.0, 0.0, 0.0], [500_000.0, 0.0, 2_000.0]);
    let (flight, by_hand) = (entry("flight", 2, &[far, home]), entry("by-hand", 1, &[side]));
    let stack_path = dir.join("stack.toml");
    crate::stack::save_stack_file(&stack_path, &stack(vec![flight.clone()])).unwrap();
    let mut game = LeapGame::new(home, far, 0.0);
    let both = stack(vec![by_hand, flight]);
    game.then = Some((10.0, Box::new(move || crate::stack::save_stack_file(&stack_path, &both).unwrap())));
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 120, None)).await.unwrap();
    let done: Vec<Value> = named(&log, "mission_done").iter().map(|what| what["goal_id"].clone()).collect();
    assert_eq!((&done[..], game.flown_from.len()), (&[json!("by-hand"), json!("flight")][..], 3));
    let ends = game.flown_from.iter().skip(1).map(|flight| flight.1).chain([game.position]);
    for (end, goal) in ends.zip([far, side, home]) {
        assert!(norm(sub(end, goal)) <= 160.0, "ended at {end:?}, not at {goal:?}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Hot in sunlight with no cast drive, and a 6 km rock 60 km off that casts the only shade.
pub(super) fn game_with_far_shade() -> (LeapGame, Vec3) {
    let rock = [500_000.0, 0.0, 60_000.0];
    // (the way to the shade behind it passes beside the rock)
    let mut game = LeapGame::new([513_000.0, 0.0, 0.0], rock, 102.0);
    game.rock = Some((rock, 6_000.0));
    (game, add(rock, scale(normalize(rock).unwrap(), 7_200.0)))
}

#[tokio::test(start_paused = true)]
async fn daemon_escape_turns_leaps_and_lets_go_in_the_shade_it_chose() {
    let (mut game, shade) = game_with_far_shade();
    // Someone has plotted a cast by hand.
    game.call("cast_plot", json!({"x": 9e9, "y": 0.0, "z": 0.0})).await.unwrap();
    watch_game(&mut game, "escape_leap", 90, None).await;
    assert_eq!((game.aborts, game.calls["get_cast_status"]), (1, 2));
    assert_eq!((game.engaged.len(), game.refused_flights), (1, 0));
    assert!(!game.leaping(), "the Leap was never let go");
    let left = norm(sub(shade, game.position));
    assert!(left < 5_000.0, "ended {left:.0} m from the shade");
}

#[tokio::test(start_paused = true)]
async fn one_leap_takes_a_ship_into_a_narrow_shade_from_any_speed() {
    // Such small things float around a station. Their shades are 350 m wide.
    let fields = [
        [[530_000.0, 0.0, 25_000.0], [500_000.0, 0.0, -45_000.0], [470_000.0, 0.0, 30_000.0]],
        [[500_000.0, 0.0, 40_000.0], [495_000.0, 0.0, -45_000.0], [460_000.0, 0.0, 30_000.0]],
        [[505_000.0, 20_000.0, 40_000.0], [495_000.0, 0.0, -45_000.0], [490_000.0, 30_000.0, 30_000.0]],
        [[505_000.0, 20_000.0, 14_000.0], [495_000.0, 0.0, -55_000.0], [490_000.0, 30_000.0, 50_000.0]],
        [[499_000.0, 0.0, 3_300.0], [500_000.0, 5_000.0, -4_000.0], [502_000.0, -8_000.0, 0.0]],
    ];
    for velocity in [[0.0; 3], [0.0, 0.0, 4_000.0], [-2_000.0, 1_000.0, 0.0]] {
        for rocks in fields {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [560_000.0, 0.0, 0.0], 40.0);
            (game.mass_kg, game.leap_mps, game.order_s) = (2.5e6, 6_996.0, 0.12);
            (game.across_drag, game.velocity, game.sun_k) = (ACROSS_THE_NOSE, velocity, 666.0);
            game.rock = Some((rocks[0], 175.0));
            game.others = vec![("rock-2", rocks[1], 175.0), ("rock-3", rocks[2], 175.0)];
            let (_, log) = watch_game(&mut game, "narrow_shade", 45, None).await;
            let case = format!("at {velocity:?} among {rocks:?}");
            for look in named(&log, "psf_snapshot") {
                assert_eq!(look["state"]["ship_params"]["mass_kg"], game.mass_kg, "{case}");
            }
            assert!(game.shaded(), "{case}: comes to {:?}", game.position);
            assert_eq!(game.engaged.len(), 1, "{case}: {:?}", game.flown_from);
        }
    }
}

#[tokio::test(start_paused = true)]
async fn a_batch_counts_for_the_mission_that_started_it() {
    let dir = temp_dir("whose_batch");
    // The one names the printer by its id, the other by its type.
    let entry = |id: &str, priority: u32, batches: usize, printer: Value| {
        let path = dir.join(format!("{id}.json"));
        let mut print = json!({"do": "craft", "recipe_id": 300, "runs": 5});
        print.as_object_mut().unwrap().extend(printer.as_object().unwrap().clone());
        std::fs::write(&path, declared(&json!(vec![print; batches]).to_string())).unwrap();
        let (id, path) = (id.to_owned(), path.display().to_string());
        crate::stack::StackFileEntry { assignment_id: None, id, priority, path, params: BTreeMap::new() }
    };
    let stack = |missions| crate::stack::StackFile { format: 1, missions };
    let stack_path = dir.join("stack.toml");
    let prints = entry("prints", 2, 2, json!({"module": "Printer"}));
    crate::stack::save_stack_file(&stack_path, &stack(vec![prints.clone()])).unwrap();
    let (mut game, _) = game_at_rest();
    game.printer.borrow_mut().job_s = Some(10.0);
    // The more urgent mission is there by the time the first batch is done, and so collects it.
    let both = stack(vec![entry("urgent", 1, 1, json!({"module_id": PRINTER_ID})), prints]);
    game.then = Some((5.0, Box::new(move || crate::stack::save_stack_file(&stack_path, &both).unwrap())));
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap();
    let done: Vec<Value> = named(&log, "mission_done").iter().map(|what| what["goal_id"].clone()).collect();
    let printer = game.printer.borrow();
    assert_eq!(done, ["urgent", "prints"], "{:?}", printer.started);
    assert_eq!((printer.started.len(), printer.collected.len()), (3, 3), "{:?}", printer.started);
    let _ = std::fs::remove_dir_all(&dir);
}

/// One session of the daemon with a mission that flies and one that prints.
async fn watch_flight_and_prints(
    game: &mut LeapGame,
    tag: &str,
    max_ticks: u64,
    [flight, prints]: [&str; 2],
) -> (ArbiterState, Vec<Value>) {
    let dir = temp_dir(tag);
    put_all_on_stack(&dir, &[("flight", flight), ("prints", prints)]);
    let watched = Box::pin(watch_session(game, &dir, max_ticks, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    watched
}

#[tokio::test(start_paused = true)]
async fn the_printer_goes_on_while_a_step_has_the_ship() {
    let mut flight = flight_for(90.0);
    flight["parked_ok"] = json!(12);
    // While the ship is the daemon's and has no charge for a Leap, it starts no job with a neighbour this near.
    let neighbour = ("Neighbour", [501_505.0, 15_000.0, 0.0], [0.0; 3]);
    for (has_no_link, players) in [(false, vec![]), (false, vec![neighbour]), (true, vec![])] {
        let (mut game, _) = game_at_rest();
        (game.players, game.capacitor_mj) = (players, 0.0);
        (game.printer.borrow_mut().job_s, game.printer.borrow_mut().has_no_link) = (Some(10.0), has_no_link);
        let (state, log) = watch_flight_and_prints(&mut game, "print_beside", 100, [&json!([flight]).to_string(), &prints(5)]).await;
        let printer = game.printer.borrow();
        // A job takes 1 s to start and 2.5 s to collect. Without a connection for it, all of them wait for the step.
        let expected = if has_no_link { 88.0..165.0 } else { 0.0..70.0 };
        assert!(expected.contains(&printer.started[0]) && expected.contains(&printer.collected[4]), "{printer:?}");
        assert_eq!((state.goals.len(), printer.collected.len()), (0, 5), "{printer:?}");
        let done: Vec<Value> = named(&log, "mission_done").iter().map(|done| done["goal_id"].clone()).collect();
        assert_eq!(done, if has_no_link { ["flight", "prints"] } else { ["prints", "flight"] });
    }
}

/// A refuelling never goes on beside a step, and nothing does where the game takes no second connection.
#[tokio::test(start_paused = true)]
async fn what_cannot_go_on_beside_a_step_goes_before_the_next_one() {
    let flight = json!([40.0, 7.0, 40.0].map(flight_for)).to_string();
    let refuel = r#"[{"do": "refuel", "to_kg": 900.0}]"#;
    for (tag, other, has_no_link) in [("refuel_first", refuel, false), ("print_between", &prints(1), true)] {
        let (mut game, _) = game_at_rest();
        (game.fuel_kg, game.hold_kg) = (500.0, 700.0);
        (game.printer.borrow_mut().job_s, game.printer.borrow_mut().has_no_link) = (Some(5.0), has_no_link);
        let (state, log) = watch_flight_and_prints(&mut game, tag, 150, [&flight, other]).await;
        let done: Vec<String> = told(&log, "mission_done").into_iter().map(|(goal, _)| goal).collect();
        assert_eq!((state.goals.len(), &done[..]), (0, &["prints".to_owned(), "flight".to_owned()][..]), "{tag}");
    }
}

#[tokio::test(start_paused = true)]
async fn fuel_below_the_reserve_is_told_once_until_there_was_enough_again() {
    let (mut game, _) = game_at_rest();
    let has: [Change; 4] = [
        |game| game.fuel_kg = 810.0,
        |game| game.fuel_kg = 790.0,
        |game| (game.fuel_kg, game.hold_kg) = (780.0, 100.0),
        |game| game.hold_kg = 0.0,
    ];
    game.later = [10.0, 80.0, 150.0, 220.0].into_iter().zip(has).collect();
    let dir = temp_dir("reserve_low");
    let overlay = dir.join("overlay.toml");
    std::fs::write(&overlay, "[fuel]\nreserve_kg = 800.0\n").unwrap();
    let told = dir.join("told");
    std::fs::write(dir.join("hook"), format!("reserve_low=tee -a {}", told.display())).unwrap();
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 300, Some(overlay))).await.unwrap();
    let told = std::fs::read_to_string(told).unwrap_or_default().matches(r#""event":"reserve_low""#).count();
    let _ = std::fs::remove_dir_all(&dir);
    let has_kg: Vec<_> = named(&log, "reserve_low").iter().map(|low| low["total_fuel_kg"].as_f64()).collect();
    assert_eq!((has_kg, named(&log, "fuel_low").len()), (vec![Some(790.0), Some(780.0)], 0));
    // (a Windows machine may have a `tee` or none)
    assert!(told == 2 || cfg!(windows) && told == 0, "the hook is told {told} times");
}

/// The client would hold back the order that ends the Leap until the game has refuelled the ship.
#[tokio::test(start_paused = true)]
async fn the_daemon_does_not_refuel_during_a_leap_of_its_own() {
    let (mut game, _) = game_with_far_shade();
    (game.sunny_k, game.ship.internal_k, game.hold_kg) = (350.0, 300.0, 300.0);
    // The fuel gets short while the ship leaps into shade.
    game.later = vec![(5.0, |game| game.fuel_kg = 100.0)];
    let dir = temp_dir("refuel_later");
    write_park_request(&dir.join("daemon.control.json"), "test").unwrap();
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 40, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let refuelled_s = told(&log, "arbiter").into_iter().find(|(goal, _)| goal == "P1:fuel_guard").unwrap().1;
    let [(engaged_s, _)] = game.engaged[..] else { panic!("{:?}", game.engaged) };
    let released_s = game.released[0].0;
    assert!(engaged_s < 5.0 && 5.0 < released_s && released_s < refuelled_s, "{released_s} s, {refuelled_s} s");
}

#[tokio::test(start_paused = true)]
async fn a_ship_parks_by_leap_from_a_few_km_beside_its_shade() {
    let (mut game, _) = game_at_rest();
    // Its way across the shade is some 10 km long.
    (game.position[1], game.sunny_k) = (2_500.0, 200.0);
    let dir = temp_dir("parks_by_leap");
    write_park_request(&dir.join("daemon.control.json"), "test").unwrap();
    Box::pin(watch_session(&mut game, &dir, 45, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!((game.engaged.len(), game.shaded()), (1, true), "at {:?}", game.position);
}

/// One session of the daemon in which the stack changes from `before` to `after` at `at_s`.
async fn watch_change(
    game: &mut LeapGame,
    tag: &str,
    at_s: f64,
    before: Vec<(&'static str, String)>,
    after: Vec<(&'static str, String)>,
) -> (ArbiterState, Vec<Value>) {
    let dir = temp_dir(tag);
    put_all_on_stack(&dir, &before);
    let same_dir = dir.clone();
    game.then = Some((at_s, Box::new(move || put_all_on_stack(&same_dir, &after))));
    let watched = Box::pin(watch_session(game, &dir, 250, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    watched
}

#[tokio::test(start_paused = true)]
async fn a_new_order_of_the_stack_counts_for_the_missions_under_way() {
    let (mut game, there) = game_at_rest();
    let flight = json!([{"do": "wait", "seconds": 20}, {"do": "flight", "to": "point", "point": there, "gap": 100.0}]).to_string();
    let [first, second] = ["first", "second"].map(|id| (id, flight.clone()));
    let (before, after) = (vec![first.clone(), second.clone()], vec![second, first]);
    let (state, log) = watch_change(&mut game, "new_order", 5.0, before, after).await;
    let done: Vec<String> = told(&log, "mission_done").into_iter().map(|(goal, _)| goal).collect();
    assert_eq!((done, state.goals.len()), (vec!["second".into(), "first".into()], 0));
}


#[tokio::test(start_paused = true)]
async fn prints_that_come_or_go_while_a_step_has_the_ship_count_at_once() {
    let flight = || ("flight", json!([flight_for(90.0)]).to_string());
    let jobs = |jobs| ("prints", prints(jobs));
    for (tag, before, after, orders) in [
        ("print_comes", vec![flight()], vec![flight(), jobs(2)], (2, 2)),
        ("more_come", vec![flight(), jobs(1)], vec![flight(), ("more", prints(1))], (2, 2)),
        // The job in the printer at that time is left there.
        ("print_goes", vec![flight(), jobs(20)], vec![flight()], (2, 1)),
        ("flight_goes", vec![flight(), jobs(5)], vec![jobs(5)], (5, 5)),
    ] {
        let (mut game, _) = game_at_rest();
        game.printer.borrow_mut().job_s = Some(10.0);
        let (state, log) = watch_change(&mut game, tag, 20.0, before, after).await;
        let printer = game.printer.borrow();
        assert_eq!((printer.started.len(), printer.collected.len()), orders, "{tag}: {printer:?}");
        assert!(state.goals.is_empty(), "{tag}: {:?}", state.goals);
        let (done, removed) = (told(&log, "mission_done"), told(&log, "goal_removed"));
        let is_at = |what: &[(String, f64)], expected: &[(&str, std::ops::Range<f64>)]| {
            what.len() == expected.len()
                && what.iter().zip(expected).all(|((id, at), (goal, when))| id == goal && when.contains(at))
        };
        let (is_done, is_removed) = match tag {
            "print_comes" => (is_at(&done, &[("prints", 40.0..55.0), ("flight", 88.0..95.0)]), removed.is_empty()),
            "more_come" => {
                let expected = [("prints", 10.0..18.0), ("more", 30.0..40.0), ("flight", 88.0..95.0)];
                (is_at(&done, &expected), removed.is_empty())
            }
            "print_goes" => (is_at(&done, &[("flight", 88.0..95.0)]), is_at(&removed, &[("prints", 19.0..23.0)])),
            _ => (is_at(&done, &[("prints", 65.0..75.0)]), is_at(&removed, &[("flight", 19.0..25.0)])),
        };
        assert!(is_done && is_removed, "{tag}: done {done:?}, removed {removed:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_mission_replaced_during_its_step_begins_with_its_first_step_after_that() {
    let (mut game, there) = game_at_rest();
    game.printer.borrow_mut().job_s = Some(5.0);
    let flight = |step: Value| ("flight", json!([step]).to_string());
    let before = vec![flight(flight_for(30.0))];
    let after = vec![flight(json!({"do": "flight", "to": "point", "point": there, "gap": 100.0})), ("prints", prints(1))];
    let (_, log) = watch_change(&mut game, "replaced", 10.0, before, after).await;
    assert!(game.flown_from.get(1).is_some_and(|(at_s, _)| *at_s > 28.0), "{:?}", game.flown_from);
    assert!(norm(sub(game.position, there)) <= 160.0, "ended at {:?}", game.position);
    let done: Vec<String> = told(&log, "mission_done").into_iter().map(|(goal, _)| goal).collect();
    assert_eq!(done, ["prints", "flight"]);
}

#[tokio::test(start_paused = true)]
async fn a_mission_that_takes_the_place_of_a_failing_one_has_all_its_attempts() {
    let (mut game, _) = game_at_rest();
    game.printer.borrow_mut().job_s = Some(5.0);
    for _ in 0..20 {
        game.mock.push_error("set_module_online", GameError::new(-32000, "game_error", "module busy"));
    }
    let switch = |online: bool| {
        ("flight", json!([{"do": "set_module_online", "module": "Leap", "online": online}]).to_string())
    };
    let after = vec![switch(true), ("prints", prints(1))];
    let (_, log) = watch_change(&mut game, "replaced_failing", 3.0, vec![switch(false)], after).await;
    let changed_s = told(&log, "goal_removed")[0].1;
    let (before, after): (Vec<_>, Vec<_>) =
        told(&log, "goal_error").into_iter().partition(|(_, at_s)| *at_s < changed_s);
    assert!((1..5).contains(&before.len()) && after.len() == 5, "before {before:?}, after {after:?}");
}

#[tokio::test(start_paused = true)]
async fn an_order_that_waits_for_the_end_of_a_leap_goes_with_its_mission() {
    let (gate, far) = ([500_000.0, 0.0, 0.0], [600_000.0, 0.0, 0.0]);
    let jump = || ("flight", r#"[{"do": "jump", "gate_to": "SYS-B"}]"#.to_string());
    let print = |id: &'static str| (id, prints(20));
    let mut drop_at_s = f64::INFINITY;
    for is_dropped in [false, true] {
        let mut game = LeapGame::new(far, gate, 90.0);
        game.gate = Some((gate, 18_200.0));
        // The first job is collected as the Leap begins, so the order for the second has to wait.
        game.printer.borrow_mut().job_s = Some(0.2);
        let all = vec![jump(), print("prints"), print("others")];
        let (_, log) = watch_change(&mut game, "drop_in_leap", drop_at_s, all, vec![jump(), print("others")]).await;
        let (from_s, to_s) = (game.engaged[0].0, game.released[0].0);
        let mut started = told(&log, "craft_started");
        started.retain(|(goal, at_s)| goal == "prints" && *at_s > from_s);
        assert_eq!(started.is_empty(), is_dropped, "{started:?}, Leap from {from_s} to {to_s} s");
        drop_at_s = (from_s + to_s) / 2.0;
    }
}

#[cfg(unix)]
#[tokio::test(start_paused = true)]
async fn the_hooks_are_told_of_each_finished_mission_once() {
    let dir = temp_dir("hook");
    let told = dir.join("told");
    std::fs::write(dir.join("hook"), format!("stack_complete=tee -a {}", told.display())).unwrap();
    put_all_on_stack(&dir, &[("flight", json!([flight_for(40.0)]).to_string()), ("prints", prints(1))]);
    let (mut game, _) = game_at_rest();
    game.printer.borrow_mut().job_s = Some(10.0);
    Box::pin(watch_session(&mut game, &dir, 50, None)).await.unwrap();
    let told = std::fs::read_to_string(&told).unwrap();
    let goals: Vec<_> = told.split("\"goal_id\":\"").skip(1).map(|rest| rest.split('"').next().unwrap()).collect();
    assert_eq!(goals, ["prints", "flight"], "{told}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn a_print_to_be_fitted_is_collected_between_two_steps() {
    let flight = json!([flight_for(30.0), flight_for(7.0)]).to_string();
    for (fit, done_s, fitted) in [
        (false, 15.0..25.0, vec![]),
        (true, 28.0..40.0, vec![json!(-(PRINTER_ID as i64))]),
    ] {
        let (mut game, _) = game_at_rest();
        game.printer.borrow_mut().job_s = Some(7.0);
        // This one is another's, so it is collected at once and stays in the hold.
        game.call("start_job", json!({"module_id": PRINTER_ID, "recipe_id": 1})).await.unwrap();
        for (command, reply) in [
            ("list_cargo", json!({"items": [{"item_id": 7, "type_name": "Railgun", "quantity": 1}]})),
            ("show_info", json!({"attributes": []})),
            ("list_fit_spots", json!({"spots": [{"section_id": 1, "level": 0, "rotation": 0, "x": 2, "y": 3}]})),
            ("install_module", json!({"installed": true})),
        ] {
            game.mock.set_default(command, reply);
        }
        let print = json!([{"do": "craft", "module_id": PRINTER_ID, "recipe_id": 300, "fit": fit}]).to_string();
        let (state, _) = watch_flight_and_prints(&mut game, "print_to_fit", 100, [&flight, &print]).await;
        assert!(state.goals.is_empty(), "{:?}", state.goals);
        let printer = game.printer.borrow();
        if fit {
            assert!(
                printer.collected.len() == 1
                    && printer.collected[0] < 15.0
                    && printer.fitted.len() == 1
                    && done_s.contains(&printer.fitted[0]),
                "{printer:?}"
            );
        } else {
            assert!(printer.collected[0] < 15.0 && done_s.contains(&printer.collected[1]), "{printer:?}");
        }
        let calls = game.mock.history().iter().filter(|call| call.command == "install_module");
        assert_eq!(calls.map(|call| call.arguments["item_id"].clone()).collect::<Vec<_>>(), fitted);
    }
}

#[tokio::test(start_paused = true)]
async fn craft_with_fit_installs_directly_from_machine_or_falls_back_to_hold_and_refuses_when_neither_fits() {
    let setup_cargo_hold_recipe = |game: &mut LeapGame, container_cap: f64, container_free: f64, fit_spots: Value| {
        game.printer.borrow_mut().job_s = Some(5.0);
        game.mock.set_default(
            "list_recipes",
            json!({"recipes": [{
                "recipe_id": 233,
                "name": "Cargo Hold",
                "outputs_per_run": [{"type_id": 99901, "type_name": "Cargo Hold", "per_run": 1.0}],
                "inputs_per_run": [{"type_name": "Structural Plate", "per_run": 100.0}]
            }]}),
        );
        game.mock.set_default(
            "show_info",
            json!({"type_id": 99901, "name": "Cargo Hold", "group_name": "Cargo Hold", "volume": 384.0, "attributes": []}),
        );
        game.mock.set_default(
            "list_cargo",
            json!({
                "containers": [{"container_id": 1, "name": "Cargo Hold", "capacity": container_cap, "free": container_free, "dedicated": false}],
                "items": [{"item_id": 1, "type_name": "Structural Plate", "quantity": 500.0, "volume": 50.0}]
            }),
        );
        game.mock.set_default(
            "list_modules",
            json!({"modules": [{
                "module_id": 42,
                "type_id": 99901,
                "type_name": "Cargo Hold",
                "side": "interior",
                "online": true,
                "placement": {"section_id": 1, "level": 0, "x": 0, "y": 0, "rotation": 0}
            }]}),
        );
        game.mock.set_default("list_fit_spots", fit_spots);
        game.mock.set_default("install_module", json!({"fitted": true}));
    };

    let print = json!([{"do": "craft", "module_id": PRINTER_ID, "recipe_id": 233, "runs": 1, "fit": true}]).to_string();

    // 1. 384 m3 Cargo Hold with less container capacity/free room than 384 m3, and an open hull spot:
    //    preflight lets it through, install_module installs straight from the printer (-PRINTER_ID),
    //    and collect_output is never called.
    {
        let (mut game, _) = game_at_rest();
        setup_cargo_hold_recipe(
            &mut game,
            349.8,
            123.0,
            json!({"spots": [
                {"section_id": 1, "level": 0, "x": 0, "y": 0, "rotation": 0},
                {"section_id": 1, "level": 0, "x": 3, "y": 0, "rotation": 0}
            ]}),
        );
        let dir = temp_dir("fit_direct_from_machine");
        put_on_stack(&dir, &print);
        let (state, log) = Box::pin(watch_session(&mut game, &dir, 40, None)).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(state.goals.is_empty(), "mission should finish: {:?}", state.goals);
        assert_eq!(named(&log, "mission_done").len(), 1, "expected mission_done: {log:?}");
        assert_eq!(named(&log, "craft_fitted_from_machine").len(), 1, "expected direct fit decision: {log:?}");
        let printer = game.printer.borrow();
        assert_eq!(printer.started.len(), 1, "expected start_job to run");
        assert!(printer.collected.is_empty(), "collect_output must not be called: {printer:?}");
        assert_eq!(printer.fitted.len(), 1, "expected direct fit from printer: {printer:?}");
        let installs: Vec<_> = game
            .mock
            .history()
            .iter()
            .filter(|c| c.command == "install_module")
            .map(|c| c.arguments["item_id"].clone())
            .collect();
        assert_eq!(installs, vec![json!(-(PRINTER_ID as i64))]);
    }

    // 2. No place on the hull, but enough room in the hold: still ends in the hold via collect_output.
    {
        let (mut game, _) = game_at_rest();
        setup_cargo_hold_recipe(&mut game, 500.0, 450.0, json!({"spots": [], "why": "no_room"}));
        let dir = temp_dir("fit_fallback_to_hold");
        put_on_stack(&dir, &print);
        let (state, log) = Box::pin(watch_session(&mut game, &dir, 40, None)).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(state.goals.is_empty(), "mission should finish: {:?}", state.goals);
        assert_eq!(named(&log, "mission_done").len(), 1, "expected mission_done: {log:?}");
        let printer = game.printer.borrow();
        assert_eq!(printer.started.len(), 1, "expected start_job to run");
        assert_eq!(printer.collected.len(), 1, "expected fallback collect_output: {printer:?}");
        assert!(printer.fitted.is_empty(), "must not install directly when no hull spot exists: {printer:?}");
        assert!(
            !game.mock.history().iter().any(|c| c.command == "install_module"),
            "install_module must not be called when list_fit_spots is empty"
        );
    }

    // 3. Neither a place on the hull nor enough cargo container capacity: refused before start_job
    //    is called (zero materials consumed).
    {
        let (mut game, _) = game_at_rest();
        setup_cargo_hold_recipe(&mut game, 349.8, 123.0, json!({"spots": [], "why": "hull_limit"}));
        let dir = temp_dir("fit_refused_neither");
        put_on_stack(&dir, &print);
        let (state, log) = Box::pin(watch_session(&mut game, &dir, 20, None)).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(state.goals.is_empty(), "mission should fail immediately: {:?}", state.goals);
        let failed = named(&log, "goal_failed");
        assert_eq!(failed.len(), 1, "expected goal_failed before starting: {log:?}");
        let err = failed[0]["error"].as_str().unwrap_or_default();
        assert!(
            err.contains("craft output too large for any cargo container")
                && err.contains("no interior fit spot"),
            "expected clear preflight refusal, got: {err}"
        );
        let printer = game.printer.borrow();
        assert!(printer.started.is_empty(), "must not call start_job or consume materials: {printer:?}");
        assert!(printer.collected.is_empty(), "must not call collect_output: {printer:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn no_order_to_a_printer_goes_out_during_a_leap_of_a_step_or_once_the_ship_is_attacked() {
    let (gate, far) = ([500_000.0, 0.0, 0.0], [600_000.0, 0.0, 0.0]);
    let jump = r#"[{"do": "jump", "gate_to": "SYS-B"}]"#;
    let cast = r#"[{"do": "cast", "point": [82e9, 0.0, 0.0], "refuel": false}]"#;
    // (how soon the jump comes depends on how the ship flies the rest of its way to the gate)
    for (tag, flight, hits, orders) in
        [("jump", jump, vec![], 2..=20), ("cast", cast, vec![], 17..=17), ("hit", cast, vec![(6.0, 5.0)], 3..=3)]
    {
        let mut game = LeapGame::new(far, gate, 0.0);
        game.gate = Some((gate, 18_200.0));
        game.printer.borrow_mut().job_s = Some(2.0);
        game.raiders = vec![("Raider", [605_000.0, 0.0, 0.0], [0.0; 3])];
        game.hits = hits.clone();
        watch_flight_and_prints(&mut game, tag, 30, [flight, &prints(20)]).await;
        let quiet = match (game.engaged.first(), hits.first()) {
            (Some((engaged_s, _)), _) => *engaged_s..game.released[0].0,
            (_, Some((hit_s, _))) => *hit_s..game.landed_s,
            _ => 0.0..0.0,
        };
        let printer = game.printer.borrow();
        let sent: Vec<f64> = printer.started.iter().chain(&printer.collected).copied().collect();
        assert!(!sent.iter().any(|at| quiet.contains(at)), "{tag}: {sent:?}, but quiet in {quiet:?}");
        let ends_s = game.jumped_s.unwrap_or(game.landed_s);
        let count = sent.iter().filter(|at| **at < ends_s).count();
        assert!(orders.contains(&count), "{tag}: {sent:?} until {ends_s}");
    }
}

#[tokio::test(start_paused = true)]
async fn an_order_the_game_refuses_beside_a_step_is_tried_again_and_ends_its_mission_only_between_steps() {
    let [there, back] = [40.0, 7.0].map(flight_for);
    let flight = json!([there, back, there, back, there]).to_string();
    type Lacks = fn(usize) -> bool;
    let cases: [(Lacks, [usize; 3], &[u64]); 3] = [
        // Two orders beside the first step, one after it and one beside the second.
        (|before| before < 4, [3, 0, 2], &[1]),
        // (the ship is elsewhere after each step, so the same failure counts anew)
        (|_| true, [10, 1, 1], &[1, 2, 3, 4, 5]),
        // The fourth starts a job, so the count of failed attempts starts over.
        (|before| before < 6 && before != 3, [3, 0, 2], &[1, 1]),
    ];
    for (lacks, ends, attempts) in cases {
        let (mut game, _) = game_at_rest();
        (game.printer.borrow_mut().job_s, game.printer.borrow_mut().lacks) = (Some(10.0), Some(lacks));
        let (_, log) = watch_flight_and_prints(&mut game, "print_later", 30, [&flight, &prints(2)]).await;
        let names = ["craft_refused", "goal_failed", "mission_done"];
        let printer = game.printer.borrow();
        assert_eq!(names.map(|name| named(&log, name).len()), ends, "{printer:?}");
        assert_eq!(printer.collected.len(), if ends[1] == 0 { 2 } else { 0 }, "{printer:?}");
        let errors = named(&log, "goal_error");
        assert_eq!(errors.iter().filter_map(|error| error["attempt"].as_u64()).collect::<Vec<_>>(), attempts);
    }
}

#[tokio::test(start_paused = true)]
async fn the_printer_goes_on_beside_the_next_step_after_an_attack() {
    let cast = json!({"do": "cast", "point": [82e9, 0.0, 0.0], "refuel": false});
    let flight = json!([cast, {"do": "flight", "to": "point", "point": [82e9, 0.0, 4_100.0], "economy": 1.0}]).to_string();
    let mut game = LeapGame::new([600_000.0, 0.0, 0.0], [500_000.0, 0.0, 0.0], 0.0);
    (game.printer.borrow_mut().job_s, game.hits) = (Some(10.0), vec![(6.0, 5.0)]);
    let (_, log) = watch_flight_and_prints(&mut game, "print_after_hit", 30, [&flight, &prints(4)]).await;
    let done: Vec<Value> = named(&log, "mission_done").iter().map(|done| done["goal_id"].clone()).collect();
    assert_eq!(done, ["prints", "flight"], "{:?} landed at {} s", game.printer.borrow(), game.landed_s);
}

#[tokio::test(start_paused = true)]
async fn an_order_to_the_printer_that_is_out_when_a_step_ends_counts_once() {
    for way_m in (0..32).map(|n| f64::from(n) * 30.0) {
        let (mut game, _) = game_at_rest();
        game.printer.borrow_mut().job_s = Some(10.0);
        let flight = json!([{"do": "flight", "to": "point", "point": [501_505.0 + way_m, 0.0, 0.0]}]).to_string();
        let (state, log) = watch_flight_and_prints(&mut game, "print_ends", 40, [&flight, &prints(2)]).await;
        let printer = game.printer.borrow();
        let refused = ["craft_refused", "goal_error"].map(|name| named(&log, name).len());
        assert_eq!((printer.started.len(), printer.collected.len(), refused), (2, 2, [0, 0]), "{way_m} m: {printer:?}");
        assert_eq!((state.goals.len(), named(&log, "crafted").len()), (0, 2), "{way_m} m");
    }
}

#[tokio::test(start_paused = true)]
async fn a_craft_waits_for_a_job_that_somebody_else_starts_after_the_last_look() {
    let (mut game, _) = game_at_rest();
    game.printer.borrow_mut().job_s = Some(10.0);
    let by_hand: Change = |game| {
        _ = game.reply("start_job", &json!({"module_id": PRINTER_ID, "recipe_id": 1, "runs": 1})).unwrap().unwrap();
    };
    game.later = vec![(3.5, by_hand)];
    let mission = json!([{"do": "wait", "seconds": 5}, {"do": "craft", "module_id": PRINTER_ID, "recipe_id": 300}]);
    let (_, log) = watch_game(&mut game, "by_hand", 60, Some(&mission.to_string())).await;
    let printer = game.printer.borrow();
    assert_eq!((printer.runs.len(), printer.collected.len()), (2, 2), "{printer:?}");
    assert_eq!(["goal_error", "mission_done"].map(|name| named(&log, name).len()), [1, 1]);
}

#[tokio::test(start_paused = true)]
async fn a_job_that_a_raw_call_starts_is_waited_for() {
    let (mut game, _) = game_at_rest();
    game.printer.borrow_mut().job_s = Some(10.0);
    let job = json!({"module_id": PRINTER_ID, "recipe_id": 1, "runs": 1});
    let own = json!([{"do": "call", "command": "start_job", "arguments": job}]).to_string();
    let (_, log) = watch_flight_and_prints(&mut game, "print_itself", 60, [&own, &prints(2)]).await;
    let printer = game.printer.borrow();
    assert_eq!((printer.collected.len(), named(&log, "goal_error")), (3, vec![]), "{printer:?}");
    assert_eq!((&printer.runs[..], named(&log, "mission_done").len()), (&[1, 5, 5][..], 2));
}

#[tokio::test(start_paused = true)]
async fn a_mission_that_waits_for_the_ship_prints_first_but_flies_only_after_the_other() {
    let (mut game, there) = game_at_rest();
    game.printer.borrow_mut().job_s = Some(10.0);
    let first = json!([flight_for(60.0)]).to_string();
    let mut steps: Vec<Value> = serde_json::from_str(&prints(1)).unwrap();
    steps.extend([json!({"do": "flight", "to": "point", "point": there, "gap": 100.0}), steps[0].clone()]);
    let (_, log) = watch_flight_and_prints(&mut game, "print_then_fly", 140, [&first, &json!(steps).to_string()]).await;
    let printer = game.printer.borrow();
    let (printed_s, flies_s) = (printer.collected[0], game.flown_from[1].0);
    assert!(printed_s < 15.0 && 58.0 < flies_s && flies_s < printer.started[1], "{printer:?}, flies at {flies_s} s");
    assert_eq!(named(&log, "mission_done").len(), 2);
}

#[tokio::test(start_paused = true)]
async fn a_salve_that_a_mission_uses_is_in_the_log() {
    let (mut game, _) = game_at_rest();
    let salve = json!({"items": [{"item_id": 5002, "type_name": "Thermal Salve", "quantity": 1.0}]});
    game.mock.set_default("list_cargo", salve);
    game.mock.set_default("use_item", json!({}));
    let mission = r#"[{"do": "use", "type": "Thermal Salve"}]"#;
    let (state, log) = watch_game(&mut game, "salve", 5, Some(mission)).await;
    assert_eq!(named(&log, "salve"), [json!({"goal_id": "flight", "type": "Thermal Salve"})]);
    assert_eq!((state.goals.len(), named(&log, "mission_done").len()), (0, 1));
}

#[tokio::test(start_paused = true)]
async fn a_mission_that_waits_in_the_middle_of_its_way_keeps_the_ship() {
    let (mut game, there) = game_at_rest();
    game.printer.borrow_mut().job_s = Some(10.0);
    let here = game.position;
    let side = [here[0] + 3_000.0, here[1], here[2]];
    let to = |point: Vec3| json!({"do": "flight", "to": "point", "point": point, "gap": 100.0, "economy": 1.0});
    let first = json!([to(there), {"do": "wait", "seconds": 60}, to(here)]).to_string();
    let second = json!([to(side)]).to_string();
    let dir = temp_dir("keeps_the_ship");
    put_all_on_stack(&dir, &[("first", &first), ("second", &second), ("prints", &prints(3))]);
    Box::pin(watch_session(&mut game, &dir, 200, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let ends: Vec<Vec3> = game.flown_from.iter().skip(1).map(|flight| flight.1).chain([game.position]).collect();
    assert_eq!(ends.len(), 3, "{:?}", game.flown_from);
    for (end, goal) in ends.iter().zip([there, here, side]) {
        assert!(norm(sub(*end, goal)) <= 160.0, "ended at {end:?}, not at {goal:?}");
    }
    let (printer, sets_off_s) = (game.printer.borrow(), game.flown_from[1].0);
    assert!(printer.collected.len() == 3 && printer.collected[2] < sets_off_s, "{printer:?}, sets off at {sets_off_s} s");
}

#[tokio::test(start_paused = true)]
async fn the_emergency_printer_is_left_alone_beside_a_step_while_fuel_runs_short() {
    let dir = temp_dir("fuel_first");
    let overlay = dir.join("overlay.toml");
    let policy = "home_system_id = 30000009\nreturn_casts_from_away = 4\nper_cast_fuel_kg = 170.0\n";
    std::fs::write(&overlay, format!("[fuel]\n{policy}")).unwrap();
    let (mut game, _) = game_at_rest();
    (game.printer.borrow_mut().job_s, game.printer.borrow_mut().is_for_emergencies) = (Some(10.0), true);
    game.fuel_kg = 350.0;
    game.mock.set_default("list_cargo", json!({"items": [
        {"type_name": "D-Fuel", "type_id": 98667, "is_fuel": true, "quantity": 100.0},
        {"type_name": "Oxidiser", "type_id": 98215, "quantity": 45.0},
        {"type_name": "Organics", "type_id": 96697, "quantity": 600.0},
    ]}));
    put_all_on_stack(&dir, &[("flight", json!([flight_for(60.0)]).to_string()), ("prints", prints(4))]);
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 60, Some(overlay))).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    for name in ["craft_started", "crafted"] {
        let goals: Vec<Value> = named(&log, name).iter().map(|job| job["goal_id"].clone()).collect();
        assert_eq!(goals[..2], ["P1:fuel_print", "prints"], "{name}");
    }
    let printer = game.printer.borrow();
    assert!(printer.started[0] < 5.0 && printer.started[1] > 58.0, "{printer:?}");
    assert_eq!(named(&log, "goal_error"), Vec::<Value>::new());
}

#[tokio::test(start_paused = true)]
async fn an_escape_waits_for_no_printer_and_no_refuelling_unless_the_ship_cannot_move() {
    let prints = || ("prints", prints(30));
    let refuel = ("fuel", r#"[{"do": "refuel", "to_kg": 5000.0}]"#.to_owned());
    for (cruise_mps, goes_on) in [(777.0, false), (0.0, true)] {
        let mut game = game_in_sunlight(cruise_mps);
        game.printer.borrow_mut().job_s = Some(2.0);
        game.mock.set_default("refuel", json!({"loads": 1, "pending": false}));
        game.raiders = vec![("Wright", [501_505.0, 9_000.0, 0.0], [0.0, 1_000.0, 0.0]); 6];
        game.hits = vec![(12.0, 26.0), (15.0, 26.0)];
        let (_, log) = watch_change(&mut game, "flee", 14.0, vec![prints()], vec![prints(), refuel.clone()]).await;
        let (escape, orders) = (escapes(&log)[0].clone(), told(&log, "arbiter"));
        let is_ordered = |goal: &str| orders.iter().any(|order| order.0 == goal && escape.contains(&order.1));
        assert_eq!([is_ordered("prints"), is_ordered("fuel")], [goes_on; 2], "in {escape:?}: {orders:?}");
        assert!(orders.iter().any(|order| order.0 == "prints" && order.1 >= escape.end), "after {escape:?}: {orders:?}");
    }
}

/// With many stacks in the hold the game takes long to answer an order that changes it. When the ship is hit meanwhile, it
/// flies as soon as the client lets it.
#[tokio::test(start_paused = true)]
async fn the_ship_gets_away_while_the_game_still_works_on_an_order() {
    let (flight, prints) = (json!([flight_for(300.0)]).to_string(), prints(2));
    let refuel = r#"[{"do": "refuel", "to_kg": 900.0}]"#.to_owned();
    // When the ship is hit, how soon it flies if the client lets it, and when the order is answered.
    let cases = [
        ("starts", vec![("prints", prints.clone())], 3.0, 1.2, 11.2),
        ("collects", vec![("prints", prints.clone())], 15.0, 1.2, 23.8),
        ("refuels", vec![("fuel", refuel)], 3.0, 1.2, 13.2),
        ("starts_beside_a_flight", vec![("flight", flight), ("prints", prints)], 3.0, 2.5, 11.2),
    ];
    let both = cases.iter().flat_map(|case| [(case, false), (case, true)]);
    for ((tag, missions, hit_s, soon_s, answered_s), holds_back) in both {
        let (tag, hit_s) = (format!("{tag}_{holds_back}"), *hit_s);
        let mut game = game_in_sunlight(777.0);
        (game.hold_slow_s, game.fuel_kg, game.hold_kg) = (10.0, 500.0, 700.0);
        (game.holds_back, game.printer.borrow_mut().job_s) = (holds_back, Some(5.0));
        game.raiders = vec![("Wright", [501_505.0, 9_000.0, 0.0], [0.0, 1_000.0, 0.0]); 6];
        game.hits = vec![(hit_s, 26.0), (hit_s + 3.0, 26.0)];
        let dir = temp_dir(&tag);
        put_all_on_stack(&dir, missions);
        let (state, log) = Box::pin(watch_session(&mut game, &dir, 400, None)).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let flown_s = game.flown_from.iter().map(|flight| flight.0).find(|at_s| *at_s > hit_s).unwrap();
        let flies_s = if holds_back { *answered_s..answered_s + 0.5 } else { hit_s..hit_s + soon_s };
        assert!(flies_s.contains(&flown_s), "{tag}: hit at {hit_s} s, away at {flown_s} s");
        // The answer counts when it comes, and the escape costs no attempt.
        let printer = game.printer.borrow();
        let refuels = tag.starts_with("refuels");
        let jobs = if refuels { 0 } else { 2 };
        assert_eq!((printer.started.len(), printer.collected.len()), (jobs, jobs), "{tag}: {printer:?}");
        assert_eq!(state.goals.len(), 0, "{tag}: {log:#?}");
        // An escape gives up a flight.
        for name in ["goal_error", "goal_failed"] {
            let goals: Vec<String> = told(&log, name).into_iter().map(|(goal, _)| goal).collect();
            assert_eq!(goals, vec!["flight"; missions.len() - 1], "{tag}: {name}");
        }
        assert!(!refuels || game.fuel_kg > 900.0 && game.calls["refuel"] == 2, "{} kg", game.fuel_kg);
    }
}

/// Raiders who could kill the ship are beside it from this time on, for 100 s.
pub(super) fn strong_raiders_come(at_s: f64) -> Vec<(f64, Change)> {
    vec![
        (at_s, |game| game.raiders = vec![("Shambler", game.position, [0.0; 3]); 12]),
        (at_s + 100.0, |game| game.raiders.clear()),
    ]
}

#[tokio::test(start_paused = true)]
async fn a_ship_that_takes_or_loots_gets_away_from_raiders_who_could_destroy_it() {
    for (step, does) in [
        (json!({"do": "take_nearby", "type": "Silicate Ore", "count": 12}), "takes"),
        (json!({"do": "loot_nearby"}), "loots"),
    ] {
        let steps = json!([step]).to_string();
        let begin = || {
            let mut game = game_beside_a_rock();
            game.fit_cast_gear();
            let beside = |m: f64| add(game.position, [0.0, 0.0, m]);
            let wrecks = ["a", "b", "c", "d", "e", "f", "g"].into_iter().zip(2..);
            game.wrecks = wrecks.map(|(id, n)| (id, "Wreck", beside(800.0 * f64::from(n)))).collect();
            game.loose = (0..20).map(|n| (format!("piece-{n}"), 3.0, beside(800.0))).collect();
            game
        };
        // From three it would get away once they attack, so it goes on beside them and does not ask where they are. With
        // eight around it only what is within reach already is safe to take.
        let mut asked = vec![];
        for (raiders, refused) in [(0, 0), (3, 0), (8, if does == "loots" { 5 } else { 0 })] {
            let mut game = begin();
            game.raiders = vec![("Shambler", game.position, [0.0; 3]); raiders];
            let (_, log) = watch_game(&mut game, &format!("{does}_beside_{raiders}"), 60, Some(&steps)).await;
            assert_eq!((escapes(&log).len(), named(&log, "mission_done").len()), (0, 1), "{does}: {log:#?}");
            assert_eq!(named(&log, "place_refused").len(), refused, "{does} beside {raiders}");
            asked.push(game.calls["get_direction"]);
        }
        assert!(asked[1] < asked[0] + 8, "{does}: {asked:?}");
        // Without an attack, before it begins and while it is at it.
        for at_s in [0.0, 12.0] {
            let mut game = begin();
            game.later = strong_raiders_come(at_s);
            let begins = game.position;
            let (_, log) = watch_game(&mut game, &format!("{does}_{at_s}"), 60, Some(&steps)).await;
            let away = escapes(&log);
            assert!(away.first().is_some_and(|away| (at_s..at_s + 4.0).contains(&away.start)), "{does}: {away:?}");
            // A Leap is enough, because they have not attacked and could not kill the ship from there. It does not pass
            // near them again on its way into shade.
            let far_m = norm(sub(game.position, begins));
            assert!(game.casts.is_empty() && far_m > 30_000.0, "{does} from {at_s} s on: {far_m:.0} m away");
        }
    }
}

/// A step does not leave the ship alone either while it waits for such an answer.
#[tokio::test(start_paused = true)]
async fn the_ship_gets_away_while_a_step_waits_for_an_order_on_the_hold() {
    let fill: fn(&mut LeapGame) = |game| (game.room_m3, game.junk) = (Some(60.0), vec![1, 2, 3]);
    let burn: fn(&mut LeapGame) = |game| (game.fuel_kg, game.hold_kg) = (500.0, 700.0);
    // The order that is out when the ship is hit, and when it is answered.
    let cases = [
        ("loot", json!({"do": "loot_nearby"}), None, 3.0, 13.2),
        ("jettison", json!({"do": "loot_nearby", "room": 60}), Some(fill), 3.0, 13.2),
        ("refuel", json!({"do": "cast", "point": [82e9, 0.0, 0.0], "refuel": true}), Some(burn), 3.0, 13.2),
        ("refuel", json!({"do": "wreck_round", "lookouts": []}), Some(burn), 3.0, 13.2),
        ("stack_all", json!({"do": "wreck_round", "lookouts": [], "refuel": false}), Some(fill), 33.0, 40.0),
    ];
    let both = cases.iter().flat_map(|case| [(case, false), (case, true)]);
    for ((order, step, prepare, hit_s, answered_s), holds_back) in both {
        let tag = format!("{order}_{holds_back}");
        let mut game = game_in_sunlight(777.0);
        (game.hold_slow_s, game.holds_back, game.sunny_k) = (10.0, holds_back, 200.0);
        game.wrecks = vec![("wreck", "Wreck", [501_505.0, 1_000.0, 0.0])];
        game.later = strong_raiders_come(hit_s - 0.5);
        game.hits = vec![(*hit_s, 26.0), (hit_s + 3.0, 26.0)];
        if let Some(prepare) = prepare {
            prepare(&mut game);
        }
        let (_, log) = watch_game(&mut game, &tag, 60, Some(&json!([step]).to_string())).await;
        let flown_s = game.flown_from.iter().map(|flight| flight.0).find(|at_s| at_s > hit_s).unwrap();
        let flies_s = if holds_back { *answered_s..answered_s + 0.8 } else { *hit_s..hit_s + 0.8 };
        assert!(flies_s.contains(&flown_s), "{tag}: hit at {hit_s} s, away at {flown_s} s");
        let errors = named(&log, "goal_error");
        assert!(errors[0]["error"].as_str().unwrap().starts_with("aborted while "), "{tag}: {errors:?}");
        assert_eq!((errors.len(), game.calls[*order]), (1, 1), "{tag}");
    }
}

/// Fills the hold with so many stacks.
fn put_aboard(game: &mut LeapGame, stacks: usize) {
    let stack = |id| json!({"item_id": id, "type_name": "Silicate Ore", "quantity": 1.0, "volume": 1.0});
    game.mock.set_default("list_cargo", json!({"items": (0..stacks).map(stack).collect::<Vec<_>>()}));
}

/// The game's client can hold back an order to fly for as long as such an order takes, and somebody near could use that.
#[tokio::test(start_paused = true)]
async fn an_order_that_takes_long_waits_for_a_player_who_could_kill_the_ship_meanwhile() {
    // How far the neighbour is, the stacks in the hold, and whether a collect waits until the neighbour has gone.
    for (km, stacks, waits) in [(10.0, 900, true), (10.0, 5, false), (25.0, 900, false)] {
        for flight in ["[]".to_owned(), json!([flight_for(100.0)]).to_string()] {
            let tag = format!("neighbour_{km}_{stacks}_{waits}");
            let (mut game, _) = game_at_rest();
            put_aboard(&mut game, stacks);
            game.printer.borrow_mut().job_s = Some(5.0);
            game.players = vec![("Neighbour", [501_505.0, km * 1_000.0, 0.0], [10.0, 0.0, 0.0])];
            game.later = vec![(40.0, |game| game.players.clear())];
            let (_, log) = watch_flight_and_prints(&mut game, &tag, 120, [&flight, &prints(1)]).await;
            let (printer, held) = (game.printer.borrow(), named(&log, "held"));
            assert!(printer.started[0] < 3.0, "{tag}: {printer:?}");
            assert_eq!(printer.collected[0] > 40.0, waits, "{tag}: {printer:?}");
            let told = held.iter().any(|held| held["goals"][0].as_str().is_some_and(|why| why.contains("Neighbour")));
            assert_eq!(told, waits, "{tag}: {held:?}");
        }
    }
}

#[tokio::test(start_paused = true)]
async fn a_refuelling_waits_for_somebody_very_near_unless_the_ship_cannot_move() {
    for (cruise_mps, km, waits) in [(777.0, 3.0, true), (777.0, 15.0, false), (0.0, 3.0, false)] {
        let (mut game, _) = game_at_rest();
        (game.cruise_mps, game.fuel_kg, game.hold_kg) = (cruise_mps, 500.0, 700.0);
        game.players = vec![("Neighbour", [501_505.0, km * 1_000.0, 0.0], [10.0, 0.0, 0.0])];
        game.later = vec![(40.0, |game| game.players.clear())];
        let (_, log) = watch_game(&mut game, "refuel_beside", 60, Some(r#"[{"do": "refuel", "to_kg": 900.0}]"#)).await;
        let done_s = told(&log, "mission_done").first().map(|done| done.1);
        assert_eq!(done_s.unwrap() > 40.0, waits, "{km} km: {:?}", named(&log, "held"));
    }
}

/// A connection of its own knows the ships that the first one has seen.
#[tokio::test(start_paused = true)]
async fn a_refuelling_takes_no_raider_for_a_player_whose_details_the_game_has_stopped_to_tell() {
    let dir = temp_dir("untold_raider");
    // This ship keeps its distance from everybody else.
    std::fs::write(dir.join("overlay.toml"), "min_player_clearance_m = 60000.0\n").unwrap();
    put_on_stack(&dir, r#"[{"do": "wait", "seconds": 10}, {"do": "refuel", "to_kg": 900.0}]"#);
    let (mut game, _) = game_at_rest();
    (game.fuel_kg, game.hold_kg) = (500.0, 700.0);
    game.npcs = vec![Npc::new("npc-1", "Frail Mycena", [501_505.0, 4_000.0, 0.0])];
    game.later = vec![(8.0, |game| game.untold = Some("npc-1"))];
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 60, Some(dir.join("overlay.toml")))).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!((named(&log, "goal_error"), named(&log, "mission_done").len()), (vec![], 1));
}

/// What a machine does now shows only in the answer to its last order, so that is waited for at the end of a session. A
/// refuelling is not, and nothing keeps a session that has lost the game from the next one.
#[tokio::test(start_paused = true)]
async fn a_session_waits_for_the_answer_of_a_machine_when_it_ends() {
    type Ask = fn(&Path, &str) -> Result<()>;
    let (stop, swap): (Ask, Ask) = (write_stop_request, crate::daemon::write_swap_request);
    let refuel = r#"[{"do": "refuel", "to_kg": 900.0}]"#;
    // What ends the session, and how many seconds after its begin. The answer comes after 61 to 63 s, and a client that hears
    // nothing gives up after 45 s.
    let cases: [(&str, &str, Option<Ask>, std::ops::Range<f64>); 5] = [
        ("stop", &prints(1), Some(stop), 61.0..62.5),
        ("swap", &prints(1), Some(swap), 61.0..62.5),
        ("stop_refuelling", refuel, Some(stop), 10.0..11.5),
        ("swap_refuelling", refuel, Some(swap), 10.0..11.5),
        ("lost", &prints(1), None, 55.0..57.0),
    ];
    for (tag, mission, ask, ends_s) in cases {
        let (mut game, _) = game_at_rest();
        (game.hold_slow_s, game.fuel_kg, game.hold_kg) = (60.0, 500.0, 700.0);
        // (a client that holds back all other orders would also hold back the stop at the end)
        game.holds_back = false;
        let made = game.printer.clone();
        made.borrow_mut().job_s = Some(0.0);
        let dir = temp_dir(&format!("last_order_{tag}"));
        put_on_stack(&dir, mission);
        match ask {
            Some(ask) => {
                let control = dir.join("daemon.control.json");
                game.then = Some((10.0, Box::new(move || ask(&control, "test").unwrap())));
            }
            None => game.mute_s = 10.0,
        }
        let began = Instant::now();
        let ended = Box::pin(watch_session(&mut game, &dir, 200, None)).await;
        assert_eq!(ended.is_ok(), ask.is_some(), "{tag}");
        let took_s = began.elapsed().as_secs_f64();
        assert!(ends_s.contains(&took_s), "{tag}: ended after {took_s} s");
        let let_go_s = game.leases.iter().find(|(_, held)| !held).map_or(took_s, |(at_s, _)| *at_s);
        assert!(let_go_s >= ends_s.start, "{tag}: gave the lease back at {let_go_s} s");
        // The next session goes on from there and adopts any in-flight job on the printer instead
        // of starting it a second time.
        (game.mute_s, game.hold_slow_s) = (f64::INFINITY, 0.0);
        let (state, log) = Box::pin(watch_session(&mut game, &dir, 30, None)).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let jobs = match tag {
            "stop" | "swap" | "lost" => 1,
            _ => 0,
        };
        assert_eq!((state.goals.len(), made.borrow().started.len()), (0, jobs), "{tag}: {log:#?}");
        assert_eq!(made.borrow().collected.len(), jobs, "{tag}");
    }
}

#[tokio::test(start_paused = true)]
async fn the_answer_to_an_order_of_a_mission_that_is_gone_changes_nothing() {
    for lacks in [None, Some((|_| true) as fn(usize) -> bool)] {
        let (mut game, _) = game_at_rest();
        game.hold_slow_s = 10.0;
        (game.printer.borrow_mut().job_s, game.printer.borrow_mut().lacks) = (Some(5.0), lacks);
        let (state, log) = watch_change(&mut game, "gone_meanwhile", 5.0, vec![("prints", prints(2))], vec![]).await;
        assert_eq!((state.goals.len(), told(&log, "goal_error").len() + told(&log, "mission_done").len()), (0, 0));
        assert!(game.printer.borrow().started.len() <= 1, "{:?}", game.printer.borrow());
        // Nobody else may give the ship an order before the answer, which comes after 11 s.
        let [(_, true), (let_go_s, false)] = game.leases[..] else { panic!("{:?}", game.leases) };
        assert!((11.0..13.0).contains(&let_go_s), "gave the lease back at {let_go_s} s");
    }
}

/// An order that is refused at once gets its next try with the next tick, and one that takes longer than a tick is followed
/// by the next order at once.
#[tokio::test(start_paused = true)]
async fn the_next_order_follows_an_answer_that_took_long_at_once() {
    let (mut game, _) = game_at_rest();
    game.hold_slow_s = -0.9;
    let always: fn(usize) -> bool = |_| true;
    (game.printer.borrow_mut().job_s, game.printer.borrow_mut().lacks) = (Some(5.0), Some(always));
    let (_, log) = watch_game(&mut game, "refused_at_once", 10, Some(&prints(1))).await;
    let [(_, first_s), (_, second_s)] = told(&log, "goal_error")[..] else { panic!("{log:#?}") };
    assert!((0.9..1.2).contains(&(second_s - first_s)), "tried at {first_s} and {second_s} s");

    let (mut game, _) = game_at_rest();
    game.printer.borrow_mut().job_s = Some(2.0);
    let (_, log) = watch_game(&mut game, "at_once", 60, Some(&prints(4))).await;
    let orders: Vec<f64> = told(&log, "arbiter").into_iter().map(|(_, at_s)| at_s).collect();
    assert_eq!(orders.len(), 8);
    // Each second one collects a job, which takes 2.5 s.
    for order in orders[1..7].chunks(2) {
        let [collect_s, start_s] = order else { panic!("{orders:?}") };
        assert!((2.5..2.8).contains(&(start_s - collect_s)), "collects at {collect_s} s, and starts the next at {start_s} s");
    }
}

#[tokio::test(start_paused = true)]
async fn the_printer_goes_on_while_the_ship_cools_down_in_shade() {
    let (mut game, _) = game_with_far_shade();
    game.printer.borrow_mut().job_s = Some(2.0);
    // Keep internal_k above overheat in shade so EscapeMode holds in thermal Cooldown while
    // verifying that the printer continues to run and collect outputs.
    game.ship.internal_k = 505.0;
    let (_, log) = watch_game(&mut game, "print_and_cool", 120, Some(&prints(5))).await;
    let escape = escapes(&log).remove(0);
    let (in_shade_s, printer) = (game.released[0].0, game.printer.borrow());
    assert_eq!((escape.end, printer.collected.len()), (f64::INFINITY, 5), "{printer:?}");
    assert!(printer.started[0] > in_shade_s, "in shade at {in_shade_s} s: {printer:?}");
}

#[tokio::test(start_paused = true)]
async fn the_ship_is_looked_at_between_two_orders_to_machines() {
    let dir = temp_dir("two_machines");
    let (mut game, _) = game_at_rest();
    let done = |id: u64, name: &str| json!({"module_id": id, "name": name, "job": {"recipe_id": 300, "state": "ready"}});
    game.mock.set_default("list_industry", json!({"modules": [done(1, "Printer"), done(2, "Refinery")]}));
    game.mock.set_default("collect_output", json!({}));
    let made_by = |id: u64| json!([{"do": "craft", "module_id": id, "recipe_id": 300}]).to_string();
    put_all_on_stack(&dir, &[("one", &made_by(1)), ("two", &made_by(2))]);
    Box::pin(watch_session(&mut game, &dir, 8, None)).await.unwrap();
    let log = std::fs::read_to_string(dir.join("watch.ndjson")).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let told: Vec<Value> = log.lines().map(|line| serde_json::from_str(line).unwrap()).collect();
    let calls = told.iter().filter(|record| record["kind"] == "poll").map(|record| record["name"].as_str().unwrap());
    let calls: Vec<&str> = calls.filter(|name| ["get_ship_state", "collect_output"].contains(name)).collect();
    assert!(calls.iter().filter(|name| **name == "collect_output").count() > 1, "{calls:?}");
    assert!(!calls.windows(2).any(|two| two == ["collect_output"; 2]), "{calls:?}");
}

#[tokio::test(start_paused = true)]
async fn no_order_to_a_printer_goes_out_while_the_daemon_flies_a_leap() {
    let (in_the_sun, shade) = game_with_far_shade();
    let far = [501_505.0, 60_000.0, 0.0];
    let travel = json!([{"do": "flight", "to": "point", "point": far, "gap": 100.0}]).to_string();
    let games = [("escapes", in_the_sun, "[]", shade), ("travels", game_in_sunlight(777.0), &travel, far)];
    for (tag, mut game, flight, there) in games {
        game.printer.borrow_mut().job_s = Some(2.0);
        watch_flight_and_prints(&mut game, tag, 120, [flight, &prints(10)]).await;
        let (turns_s, engaged_s, released_s) = (game.flown_from[0].0, game.engaged[0].0, game.released[0].0);
        let printer = game.printer.borrow();
        let mut orders = printer.started.iter().chain(&printer.collected);
        assert!(orders.all(|at_s| !(turns_s..released_s).contains(at_s)), "{orders:?} between {turns_s} and {released_s} s");
        assert!(engaged_s - turns_s < 4.0, "turns at {turns_s} s, Leap at {engaged_s} s");
        assert_eq!(printer.collected.len(), 10, "the printer goes on after the Leap");
        assert!(norm(sub(there, game.position)) < 5_000.0, "ended at {:?}", game.position);
    }
}

#[tokio::test(start_paused = true)]
async fn repeated_craft_and_install_from_module_starts_each_job_and_refreshes_machines() {
    let setup = |game: &mut LeapGame| {
        {
            let mut p = game.printer.borrow_mut();
            p.job_s = Some(5.0);
            p.is_for_emergencies = true;
        }
        game.mock.set_default(
            "list_recipes",
            json!({"recipes": [{
                "recipe_id": 233,
                "name": "Cargo Blister",
                "outputs_per_run": [{"type_id": 99901, "type_name": "Cargo Blister", "per_run": 1.0}],
                "inputs_per_run": [{"type_name": "Structural Plate", "per_run": 100.0}]
            }]}),
        );
        game.mock.set_default(
            "show_info",
            json!({"type_id": 99901, "name": "Cargo Blister", "group_name": "Cargo Hold", "volume": 100.0, "attributes": []}),
        );
        game.mock.set_default(
            "list_cargo",
            json!({
                "containers": [{"container_id": 1, "name": "Cargo Hold", "capacity": 500.0, "free": 400.0, "dedicated": false}],
                "items": [{"item_id": 1, "type_name": "Structural Plate", "quantity": 1000.0, "volume": 50.0}]
            }),
        );
        game.mock.set_default(
            "list_modules",
            json!({"modules": [{
                "module_id": PRINTER_ID,
                "type_id": 99001,
                "type_name": "Emergency Printer",
                "side": "interior",
                "online": true,
                "placement": {"section_id": 1, "level": 0, "x": 0, "y": 0, "rotation": 0}
            }]}),
        );
        game.mock.set_default(
            "list_fit_spots",
            json!({"spots": [
                {"section_id": 1, "level": 0, "x": 0, "y": 0, "rotation": 0},
                {"section_id": 1, "level": 0, "x": 3, "y": 0, "rotation": 0}
            ]}),
        );
        game.mock.set_default("install_module", json!({"fitted": true}));
    };

    // 1. Two back-to-back craft + install(from_module) pairs on the same printer:
    //    both crafts must call start_job (neither may reuse the stale ready job), list_industry
    //    must be re-read after each install_module, and both installs must fit from -PRINTER_ID.
    {
        let (mut game, _) = game_at_rest();
        setup(&mut game);
        let mission = json!([
            {"do": "craft", "module": "Emergency Printer", "recipe_id": 233, "runs": 1},
            {"do": "install", "from_module": "Emergency Printer"},
            {"do": "craft", "module": "Emergency Printer", "recipe_id": 233, "runs": 1},
            {"do": "install", "from_module": "Emergency Printer"}
        ])
        .to_string();
        let dir = temp_dir("repeat_craft_install_from_module");
        put_on_stack(&dir, &mission);
        let (state, log) = Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap();
        let raw_log: Vec<Value> = std::fs::read_to_string(dir.join("watch.ndjson"))
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(state.goals.is_empty(), "mission must complete cleanly: {:?}", state.goals);
        assert_eq!(named(&log, "mission_done").len(), 1, "expected mission_done: {log:?}");
        let printer = game.printer.borrow();
        assert_eq!(printer.started.len(), 2, "both craft steps must call start_job: {printer:?}");
        assert!(printer.collected.is_empty(), "LeaveInMachine must skip collect_output: {printer:?}");
        assert_eq!(printer.fitted.len(), 2, "both install steps must fit from printer: {printer:?}");

        // Verify list_industry was called again right after the first install_module, before the
        // second start_job (`LeapGame` intercepts `list_industry`/`start_job` before `mock.history`,
        // so read the full RPC sequence from `watch.ndjson`).
        let rpc_seq: Vec<&str> = raw_log
            .iter()
            .filter_map(|r| r["name"].as_str())
            .filter(|&name| matches!(name, "install_module" | "list_industry" | "start_job"))
            .collect();
        let first_install = rpc_seq
            .iter()
            .position(|&c| c == "install_module")
            .unwrap_or_else(|| panic!("first install_module in log: {rpc_seq:?}"));
        let second_install = rpc_seq
            .iter()
            .rposition(|&c| c == "install_module")
            .expect("second install_module in log");
        assert!(second_install > first_install, "must have two distinct install_module calls: {rpc_seq:?}");
        let between = &rpc_seq[first_install + 1..second_install];
        let refresh_idx = between
            .iter()
            .position(|&c| c == "list_industry")
            .unwrap_or_else(|| panic!("list_industry must be called again after install_module(from_module): {between:?}"));
        let second_start_idx = between
            .iter()
            .position(|&c| c == "start_job")
            .unwrap_or_else(|| panic!("second start_job must run after install_module(from_module): {between:?}"));
        assert!(
            refresh_idx < second_start_idx,
            "list_industry must refresh before the second start_job: {between:?}"
        );
    }

    // 2. If a ready job of the SAME recipe_id (233) is already sitting in the printer before the
    //    mission starts, craft(233) -> install(from_module) must clear the pre-existing job via
    //    collect_output first and still start + install its own job (never counting the old job).
    {
        let (mut game, _) = game_at_rest();
        setup(&mut game);
        game.call("start_job", json!({"module_id": PRINTER_ID, "recipe_id": 233, "runs": 1}))
            .await
            .unwrap();
        game.time_s += 10.0;
        let pre_started = game.printer.borrow().started.len();
        assert_eq!(pre_started, 1);
        let mission = json!([
            {"do": "craft", "module": "Emergency Printer", "recipe_id": 233, "runs": 1},
            {"do": "install", "from_module": "Emergency Printer"}
        ])
        .to_string();
        let dir = temp_dir("stale_same_recipe_before_craft_install");
        put_on_stack(&dir, &mission);
        let (state, log) = Box::pin(watch_session(&mut game, &dir, 50, None)).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(state.goals.is_empty(), "mission must complete cleanly: {:?}", state.goals);
        assert_eq!(named(&log, "mission_done").len(), 1, "expected mission_done: {log:?}");
        let printer = game.printer.borrow();
        assert_eq!(printer.collected.len(), 1, "pre-existing ready job must be collected first: {printer:?}");
        assert_eq!(
            printer.started.len(),
            pre_started + 1,
            "craft step must still start its own job after clearing stale ready job: {printer:?}"
        );
        assert_eq!(printer.fitted.len(), 1, "install step must fit the step's own crafted job: {printer:?}");
    }
}

#![allow(clippy::disallowed_methods, unused_imports)]
mod beam_tests {
    use gmind_mission::exec::ExecContext;
    use gmind_mission::safety::near_the_beam;
    use anyhow::Result;
    use ghost_world::shapes::{Vec3, add, cross, dot, norm, normalize, scale, sub};
    use gmind_client::{GhostClient, MockClient};
    use gmind_mission::resolve::parse_vec3;
    use gmind_mission::safety::SafetySnapshot;
    use gmind_mission::step::{MissionStep, Step, parse_mission_str};
    use serde_json::{Value, json};
    use std::collections::HashSet;
    use std::time::Duration;
    use gmind_mission::exec::beam::*;
    use gmind_mission::exec::harvest::{HarvestParams, execute_harvest};
    use gmind_testgame::leap_game::LeapGame;
    use gmind_mission::runner::RunOptions;
    use gmind_mission::safety::{SafetyLimits, read_safety_snapshot};
    use ghost_world::safety_filter::{NearbyPlayer, check_beam_corridor};
    use std::cell::RefCell;
    use std::collections::BTreeMap;
    use std::rc::Rc;
    use std::sync::Arc;

    const CENTRE: Vec3 = [500_000.0, 0.0, 0.0];
    const RADIUS_M: f64 = 325.0;

    /// A ship in the shade of an asteroid of five rocks, `away_m` from its centre.
    fn asteroid(away_m: f64) -> LeapGame {
        let mut game = LeapGame::new(add(CENTRE, [away_m, 0.0, 0.0]), CENTRE, 0.0);
        game.rock = Some((CENTRE, RADIUS_M));
        game.parts = vec![("rock-2", 291.0), ("rock-3", 282.0), ("rock-4", 259.0), ("rock-5", 254.0)];
        game
    }

    /// The same rock, 9 km from a ship in a mild sun, which needs no shade.
    fn far_asteroid() -> LeapGame {
        let mut game = LeapGame::new(add(CENTRE, [-9_000.0, 0.0, 0.0]), CENTRE, 0.0);
        (game.rock, game.sunny_k, game.sun_k) = (Some((CENTRE, RADIUS_M)), 200.0, 22.7);
        game
    }

    async fn harvest(
        game: &mut impl GhostClient,
        opts: &RunOptions,
        max_cuts: usize,
        cut_s: u64,
    ) -> Result<Value> {
        let yields = BTreeMap::from([("Silicate Ore".to_owned(), 1.0)]);
        let params = HarvestParams {
            target: None,
            kind: "Silicate",
            stock: Some(1_000.0),
            yields: &yields,
            max_cuts: Some(max_cuts),
            cut_s: Some(cut_s),
            max_rock_s: None,
            min_pieces_per_min: None,
            min_fuel_kg: None,
            search_range_m: None,
            require_clear_exit: None,
            light_early: true,
            pickup_beat: false,
            stand_m: None,
        };
        // Each is a step of its own.
        let opts = RunOptions { progress: Arc::default(), ..opts.clone() };
        execute_harvest(game, &params, &mut ExecContext::new(0.0, &opts)).await
    }

    #[tokio::test(start_paused = true)]
    async fn a_beam_that_is_through_moves_to_rock_and_later_cuts_start_there() {
        let opts = RunOptions::default();
        let mut game = asteroid(1_225.0);
        game.gone = vec![([0.0; 3], 12.0)];
        let out = harvest(&mut game, &opts, 2, 35).await.unwrap();
        assert_eq!(out["cuts"], 2);
        // Another mission, some minutes later.
        game.pass(600.0).await;
        harvest(&mut game, &opts, 1, 35).await.unwrap();

        let [(moved_s, found)] = game.aims[..] else {
            panic!("moved {} times", game.aims.len());
        };
        assert!(moved_s < 2.0, "moved after {moved_s:.1} s");
        assert!((norm(found) - 25.0).abs() < 0.1, "{found:?}");
        let rock = || "rock-1".to_owned();
        assert_eq!(game.cut_at, [(rock(), [0.0; 3]), (rock(), found), (rock(), found)]);
        assert!((104.5..106.5).contains(&game.on_rock_s), "{} s on rock", game.on_rock_s);
        let cuts_s: f64 = game.cuts_s.iter().sum();
        assert!(cuts_s - game.on_rock_s < 2.0, "{:?}", game.cuts_s);
    }

    #[tokio::test(start_paused = true)]
    async fn a_cut_lasts_until_the_beam_was_on_rock_long_enough() {
        let mut game = asteroid(1_225.0);
        game.bore_s = 10.0;
        harvest(&mut game, &RunOptions::default(), 1, 35).await.unwrap();
        assert_eq!(game.aims.len(), 3, "through every 10 s");
        assert!((35.0..37.0).contains(&game.on_rock_s), "{} s on rock", game.on_rock_s);
        assert!(game.cuts_s[0] < 40.0, "{:?}", game.cuts_s);
    }

    #[tokio::test(start_paused = true)]
    async fn a_cut_among_crumbs_ends_when_the_search_takes_longer() {
        let mut game = asteroid(1_225.0);
        game.bore_s = 0.8;
        harvest(&mut game, &RunOptions::default(), 1, 35).await.unwrap();
        assert!(game.aims.len() > 15, "{} aims", game.aims.len());
        assert!((40.0..75.0).contains(&game.cuts_s[0]), "{:?}", game.cuts_s);
    }

    #[tokio::test(start_paused = true)]
    async fn a_hit_turns_the_beam_off_before_the_ship_gets_away() {
        // On rock, and while the beam looks for some. `LeapGame` takes no cast with the beam on.
        for gone in [vec![], vec![([0.0; 3], 1_000.0)]] {
            let mut game = asteroid(1_225.0);
            game.fit_cast_gear();
            (game.gone, game.hits) = (gone, vec![(5.0, 30.0)]);
            let signals = Some(game.signals.clone());
            let opts = RunOptions { signals, ..RunOptions::default() };
            let cuts = r#"[{"do": "harvest", "kind": "Silicate", "yields": {"Silicate Ore": 1}, "stock": 1000, "cut_s": 35}]"#;
            let cuts = gmind_mission::step::parse_mission_str(cuts).unwrap();
            let err = Box::pin(gmind_mission::runner::run_mission(&mut game, &cuts, &opts)).await.unwrap_err();
            let err = format!("{err:#}");
            assert!(err.contains("displaced by escape Hit"), "{err}");
            assert_eq!((game.cuts_s.len(), game.cut_at.len()), (1, 1));
            assert!(game.cuts_s[0] < 7.0, "{:?}", game.cuts_s);
            assert_eq!(game.casts.len(), 1, "stayed: {err}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn the_lasers_burn_before_the_ship_has_arrived_and_the_cut_takes_them_over() {
        let mut game = far_asteroid();
        game.fit_lasers(&[106, 201, 202, 203, 204]);
        let out = harvest(&mut game, &RunOptions::default(), 1, 20).await.unwrap();
        assert_eq!(out["cuts"], 1);
        assert_eq!(game.beams_started.len(), 5, "each is lit once: {:?}", game.beams_started);
        assert_eq!(game.active_beams(), 0);
        let longest_s = game.cuts_s.iter().copied().fold(0.0, f64::max);
        assert!(longest_s > 25.0, "a cut of 20 s and {longest_s:.1} s of light");
    }

    #[tokio::test(start_paused = true)]
    async fn a_mission_can_keep_the_lasers_dark_until_the_ship_is_there() {
        let cut = async |light_early: &str| {
            let mut game = far_asteroid();
            let steps = format!(
                r#"[{{"do": "harvest", "kind": "Silicate", "yields": {{"Silicate Ore": 1}}, "stock": 1000, "max_cuts": 1, "cut_s": 20{light_early}}}]"#
            );
            let steps = gmind_mission::step::parse_mission_str(&steps).unwrap();
            let _ = Box::pin(gmind_mission::runner::run_mission(&mut game, &steps, &RunOptions::default())).await;
            game.cuts_s.iter().copied().fold(0.0, f64::max)
        };
        let (early_s, late_s) = (cut("").await, cut(r#", "light_early": false"#).await);
        assert!(late_s > 15.0 && late_s < 25.0 && early_s > late_s + 5.0, "{early_s:.1} s and {late_s:.1} s of light");
    }

    #[tokio::test(start_paused = true)]
    async fn a_slow_approach_to_shade_from_eight_km_lights_the_laser_before_the_stop() {
        let mut game = LeapGame::new(add(CENTRE, [-8_000.0, 0.0, 0.0]), CENTRE, 0.0);
        game.rock = Some((CENTRE, RADIUS_M));
        game.cruise_mps = 60.0;
        // Hot enough to take the shade branch (`fly_into_shade`), cool enough not to abort.
        game.sun_k = 300.0;
        game.sunny_k = 200.0;
        let opts = RunOptions { flight_economy: 1.0, ..RunOptions::default() };
        let out = harvest(&mut game, &opts, 1, 20).await.unwrap();
        assert_eq!(out["cuts"], 1);
        assert_eq!(game.beams_started.len(), 1, "lit once: {:?}", game.beams_started);
        assert_eq!(game.active_beams(), 0);
        let longest_s = game.cuts_s.iter().copied().fold(0.0, f64::max);
        assert!(longest_s > 60.0, "expected early light during 60 m/s approach, got {longest_s:.1} s");
    }

    #[tokio::test(start_paused = true)]
    async fn approach_from_shade_to_shade_eight_km_lights_early_and_ends_in_shade() {
        let here = add(CENTRE, [0.0, 8_000.0, 0.0]);
        let place = add(CENTRE, [RADIUS_M + 1_200.0, 0.0, 0.0]);
        let mut game = LeapGame::new(here, CENTRE, 0.0);
        game.others.push(("hulk", add(here, [-1_000.0, 0.0, 0.0]), 500.0));
        game.rock = Some((CENTRE, RADIUS_M));
        game.cruise_mps = 60.0;
        game.sun_k = 300.0;
        game.sunny_k = 200.0;
        assert!(game.shaded(), "test ship must start in shade");
        let opts = RunOptions { flight_economy: 1.0, ..RunOptions::default() };
        let out = harvest(&mut game, &opts, 1, 20).await.unwrap();
        assert_eq!(out["cuts"], 1);
        assert_eq!(game.beams_started.len(), 1, "lit once: {:?}", game.beams_started);
        assert_eq!(game.active_beams(), 0);
        assert!(game.shaded(), "ship must end in shade: {:?}", game.position);
        let off_m = norm(sub(place, game.position));
        assert!(off_m < 210.0, "expected arrival at shade place, ended {off_m:.0} m off");
        let longest_s = game.cuts_s.iter().copied().fold(0.0, f64::max);
        assert!(longest_s > 60.0, "expected early light during 60 m/s shade-to-shade approach, got {longest_s:.1} s");
    }

    #[tokio::test(start_paused = true)]
    async fn a_last_leg_on_engines_after_a_short_leap_lights_early_and_ends_in_shade() {
        let here = add(CENTRE, [-60_000.0, 0.0, 0.0]);
        let place = add(CENTRE, [RADIUS_M + 1_200.0, 0.0, 0.0]);
        let mut game = LeapGame::new(here, CENTRE, 0.0);
        game.rock = Some((CENTRE, RADIUS_M));
        game.cruise_mps = 60.0;
        game.sun_k = 300.0;
        game.sunny_k = 200.0;
        let out = harvest(&mut game, &RunOptions::default(), 1, 20).await.unwrap();
        assert_eq!(out["cuts"], 1);
        assert!(!game.engaged.is_empty(), "expected a Leap leg before the engine finish");
        assert_eq!(game.beams_started.len(), 1, "lit once: {:?}", game.beams_started);
        assert_eq!(game.active_beams(), 0);
        assert!(game.shaded(), "ship must end in shade: {:?}", game.position);
        let off_m = norm(sub(place, game.position));
        assert!(off_m < 210.0, "expected arrival at shade place, ended {off_m:.0} m off");
        let longest_s = game.cuts_s.iter().copied().fold(0.0, f64::max);
        assert!(longest_s > 25.0, "expected early light on final engine leg after Leap, got {longest_s:.1} s");
    }

    #[tokio::test(start_paused = true)]
    async fn a_piece_out_of_reach_from_shade_is_left_and_reported_as_missed() {
        let dir = tempfile::tempdir().unwrap();
        let log_path = dir.path().join("harvest.ndjson");
        let sink = gmind_mission::telemetry::LogSink::spawn(&log_path, "gmind-test").unwrap();
        let here = add(CENTRE, [-8_000.0, 0.0, 0.0]);
        let place = add(CENTRE, [RADIUS_M + 1_200.0, 0.0, 0.0]);
        let mut game = LeapGame::new(here, CENTRE, 0.0);
        game.rock = Some((CENTRE, RADIUS_M));
        game.cruise_mps = 60.0;
        game.sun_k = 300.0;
        game.sunny_k = 200.0;
        // More than 2,400 m (and within 4,000 m) from the shade point on the sunny side.
        game.loose.push(("far-piece".to_owned(), 10.0, add(CENTRE, [-1_600.0, 0.0, 0.0])));
        let opts = RunOptions { flight_economy: 1.0, log: Some(sink.clone()), ..RunOptions::default() };
        let out = harvest(&mut game, &opts, 1, 20).await.unwrap();
        sink.flush();
        assert_eq!(out["cuts"], 1);
        assert!(game.shaded(), "ship must stay in shade: {:?}", game.position);
        let off_m = norm(sub(place, game.position));
        assert!(off_m < 210.0, "expected ship to stay at shade place, ended {off_m:.0} m off");
        assert!(game.loose.iter().any(|(id, _, _)| id == "far-piece"), "out-of-reach piece must stay");
        let log = std::fs::read_to_string(&log_path).unwrap();
        let rows: Vec<Value> = log.lines().filter_map(|line| serde_json::from_str(line).ok()).collect();
        let cycle = rows
            .iter()
            .find(|row| row["name"] == "mining_cycle")
            .map(|row| &row["payload"])
            .expect("expected mining_cycle log entry");
        let why = cycle["pieces_missed"]["far-piece"]
            .as_str()
            .expect("expected far-piece in mining_cycle pieces_missed");
        assert!(why.contains("shade"), "expected shade reason, got: {why}");
    }

    #[tokio::test(start_paused = true)]
    async fn three_lasers_with_one_lens_starts_only_the_lensed_one() {
        struct EmptyUnknownCharges {
            inner: LeapGame,
            empty_ids: HashSet<u64>,
        }
        impl GhostClient for EmptyUnknownCharges {
            type Beside = <LeapGame as GhostClient>::Beside;
            async fn call(&mut self, command: &str, arguments: Value) -> anyhow::Result<Value> {
                if command == "list_charges"
                    && arguments["module_id"].as_u64().is_some_and(|id| self.empty_ids.contains(&id))
                {
                    return Ok(json!({}));
                }
                self.inner.call(command, arguments).await
            }
            async fn beside(&self) -> anyhow::Result<Self::Beside> { self.inner.beside().await }
            fn holds_lease(&self) -> bool { self.inner.holds_lease() }
            async fn try_claim(&mut self, controller_id: &str, ttl_seconds: u32) -> anyhow::Result<Value> {
                self.inner.try_claim(controller_id, ttl_seconds).await
            }
            async fn release(&mut self) -> anyhow::Result<()> { self.inner.release().await }
            async fn wait_event(&mut self, names: &[&str], timeout: Duration) -> anyhow::Result<Option<Value>> {
                self.inner.wait_event(names, timeout).await
            }
            fn kept(&mut self) -> Option<gmind_client::KeptGuard<'_>> { self.inner.kept() }
            fn since_landing(&self) -> Option<Duration> { self.inner.since_landing() }
            fn recent_events(&self, name: &str, within: Duration) -> Option<Vec<Value>> {
                self.inner.recent_events(name, within)
            }
            fn set_harmless(&self, ships: HashSet<String>) { self.inner.set_harmless(ships); }
            fn is_in_front(&self) -> Option<bool> { self.inner.is_in_front() }
        }

        let mut inner = asteroid(1_505.0);
        inner.fit_lasers(&[106, 201, 202]);
        // 106 explicitly reports no lens; 201 returns empty `{}` from list_charges; only 202 has a lens.
        inner.lensless_lasers.insert(106);
        let mut game = EmptyUnknownCharges { inner, empty_ids: HashSet::from([201]) };
        let out = harvest(&mut game, &RunOptions::default(), 1, 20).await.unwrap();
        assert_eq!(out["cuts"], 1);
        assert_eq!(out["lasers_ready"], 1);
        let started_ids: Vec<u64> = game.inner.beams_started.iter().map(|(id, _, _)| *id).collect();
        assert_eq!(started_ids, vec![202], "must start only lensed laser 202: {started_ids:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn second_unlinked_laser_refused_with_manual_turret_busy_is_not_retried() {
        struct ManualTurretBusyGame {
            inner: LeapGame,
            busy_id: u64,
            busy_starts: usize,
            pending: std::collections::VecDeque<Value>,
        }
        impl GhostClient for ManualTurretBusyGame {
            type Beside = <LeapGame as GhostClient>::Beside;
            async fn call(&mut self, command: &str, arguments: Value) -> anyhow::Result<Value> {
                if command == "start_mining" && arguments["module_id"].as_u64() == Some(self.busy_id) {
                    self.busy_starts += 1;
                    self.pending.push_back(json!({
                        "event": "beam_failed",
                        "payload": {"reason": "ManualTurretBusy", "module_id": self.busy_id, "cause": ""},
                    }));
                    return Ok(json!({"issued": true}));
                }
                if command == "get_beam_state" && arguments["module_id"].as_u64() == Some(self.busy_id) {
                    return Ok(json!({"firing": false, "hitting": false, "range": 12_000.0}));
                }
                self.inner.call(command, arguments).await
            }
            async fn beside(&self) -> anyhow::Result<Self::Beside> { self.inner.beside().await }
            fn holds_lease(&self) -> bool { self.inner.holds_lease() }
            async fn try_claim(&mut self, controller_id: &str, ttl_seconds: u32) -> anyhow::Result<Value> {
                self.inner.try_claim(controller_id, ttl_seconds).await
            }
            async fn release(&mut self) -> anyhow::Result<()> { self.inner.release().await }
            async fn wait_event(&mut self, names: &[&str], timeout: Duration) -> anyhow::Result<Option<Value>> {
                if names.contains(&"beam_failed")
                    && let Some(ev) = self.pending.pop_front()
                {
                    return Ok(Some(ev));
                }
                self.inner.wait_event(names, timeout).await
            }
            fn kept(&mut self) -> Option<gmind_client::KeptGuard<'_>> { self.inner.kept() }
            fn since_landing(&self) -> Option<Duration> { self.inner.since_landing() }
            fn recent_events(&self, name: &str, within: Duration) -> Option<Vec<Value>> {
                self.inner.recent_events(name, within)
            }
            fn set_harmless(&self, ships: HashSet<String>) { self.inner.set_harmless(ships); }
            fn is_in_front(&self) -> Option<bool> { self.inner.is_in_front() }
        }

        let mut inner = asteroid(1_225.0);
        inner.fit_lasers(&[106, 201]);
        let mut game = ManualTurretBusyGame {
            inner,
            busy_id: 201,
            busy_starts: 0,
            pending: std::collections::VecDeque::new(),
        };
        let out = harvest(&mut game, &RunOptions::default(), 1, 30).await.unwrap();
        assert_eq!(out["cuts"], 1);
        assert_eq!(game.busy_starts, 1, "laser 201 refused with ManualTurretBusy must not be retried");
        assert_eq!(game.inner.active_beams(), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn lasers_lit_on_the_way_to_a_rock_without_solid_blocks_go_out() {
        let mut game = far_asteroid();
        game.fit_lasers(&[106, 201]);
        game.rock_solid.insert("rock-1".into(), 0);
        let _ = harvest(&mut game, &RunOptions::default(), 1, 35).await;
        let longest_s = game.cuts_s.iter().copied().fold(0.0, f64::max);
        assert!(longest_s > 40.0, "lit for {longest_s:.1} s, so not on the way");
        assert_eq!(game.active_beams(), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn a_laser_that_the_game_puts_out_on_the_way_is_lit_again_for_the_cut() {
        let mut game = far_asteroid();
        game.later = vec![(60.0, |game| {
            assert_eq!(game.active_beams(), 1, "no laser was lit yet");
            game.drop_beams();
        })];
        // (on the engines, as after a Leap this short the cut is over by then)
        let opts = RunOptions { flight_economy: 1.0, ..RunOptions::default() };
        let out = harvest(&mut game, &opts, 1, 20).await.unwrap();
        assert_eq!((out["cuts"].as_u64(), game.beams_started.len()), (Some(1), 2));
        assert!(out["pieces_taken"].as_u64() > Some(0), "{out}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_hit_on_the_way_to_the_rock_turns_the_lasers_off_before_the_ship_gets_away() {
        // `LeapGame` takes no cast with the beam on. The ship flies on its engines, as no laser is lit on a Leap.
        let mut game = far_asteroid();
        game.fit_cast_gear();
        game.hits = vec![(5.0, 30.0)];
        let signals = Some(game.signals.clone());
        let opts = RunOptions { signals, flight_economy: 1.0, ..RunOptions::default() };
        let cuts = r#"[{"do": "harvest", "kind": "Silicate", "yields": {"Silicate Ore": 1}, "stock": 1000, "cut_s": 35}]"#;
        let cuts = gmind_mission::step::parse_mission_str(cuts).unwrap();
        let err = Box::pin(gmind_mission::runner::run_mission(&mut game, &cuts, &opts)).await.unwrap_err();
        let err = format!("{err:#}");
        assert!(err.contains("displaced by escape Hit"), "{err}");
        assert!(!game.beams_started.is_empty(), "no laser was lit yet");
        assert_eq!((game.active_beams(), game.casts.len()), (0, 1), "{err}");
    }

    #[tokio::test(start_paused = true)]
    async fn five_online_lasers_light_together_on_solid_block_and_stop_on_finish() {
        let lasers = [106, 201, 202, 203, 204];
        let opts = RunOptions::default();
        let mut game = asteroid(1_225.0);
        game.fit_lasers(&lasers);
        // Hollow centre forces all five beams to swing together onto one solid exposed block;
        // the second cut then lights all five directly on that solid block.
        game.gone = vec![([0.0; 3], 12.0)];

        let out = harvest(&mut game, &opts, 2, 35).await.unwrap();
        assert_eq!(out["cuts"], 2);
        assert_eq!(out["lasers_ready"], 5);
        assert_eq!(game.peak_concurrent_beams, 5, "all five lasers must cut together");
        assert_eq!(game.active_beams(), 0, "all five lasers must stop on finish");

        // All five lasers moved together to the same solid exposed block during cut 1.
        let aimed_ids: HashSet<u64> = game.beams_aimed.iter().map(|(id, _, _)| *id).collect();
        assert_eq!(aimed_ids, HashSet::from(lasers), "all five lasers must swing together onto solid rock");
        let solid_aim = game.beams_aimed[0].2;
        assert!(
            game.beams_aimed.iter().all(|(_, _, aim)| norm(sub(*aim, solid_aim)) < 1e-6),
            "all five lasers must share the same solid exposed block: {:?}",
            game.beams_aimed
        );

        // Cut 1 lit all five at centre, cut 2 lit all five directly on the shared solid exposed block.
        assert_eq!(game.beams_started.len(), 10, "expected 5 starts x 2 cuts: {:?}", game.beams_started);
        let cut2_starts = &game.beams_started[5..10];
        let cut2_ids: HashSet<u64> = cut2_starts.iter().map(|(id, _, _)| *id).collect();
        assert_eq!(cut2_ids, HashSet::from(lasers));
        assert!(
            cut2_starts.iter().all(|(_, _, aim)| norm(sub(*aim, solid_aim)) < 1e-6),
            "second cut must start all five lasers on the solid exposed block: {cut2_starts:?}"
        );

        // Every laser was stopped on both cuts (10 stops total).
        assert_eq!(game.beams_stopped.len(), 10, "expected 5 stops x 2 cuts: {:?}", game.beams_stopped);
        for id in lasers {
            let stops = game.beams_stopped.iter().filter(|&&s| s == id).count();
            assert_eq!(stops, 2, "laser {id} stopped {stops} times");
        }
        // Five beams cutting together deliver ~5x rock-seconds of cutting (~350 s across two 35 s cuts).
        assert!(game.on_rock_s > 300.0, "expected 5x cutting time, got {:.1} s", game.on_rock_s);
    }

    #[tokio::test(start_paused = true)]
    async fn five_lasers_all_stop_on_escape_and_on_failure() {
        let lasers = [106, 201, 202, 203, 204];

        // 1. Escape on hull hit: LeapGame panics if any beam is still on when cast_plot runs.
        let mut esc = asteroid(1_225.0);
        esc.fit_cast_gear();
        esc.fit_lasers(&lasers);
        esc.hits = vec![(5.0, 30.0)];
        let opts = RunOptions { signals: Some(esc.signals.clone()), ..RunOptions::default() };
        let mission = parse_mission_str(
            r#"[{"do": "harvest", "kind": "Silicate", "yields": {"Silicate Ore": 1}, "stock": 1000, "cut_s": 35}]"#,
        )
        .unwrap();
        let err = Box::pin(gmind_mission::runner::run_mission(&mut esc, &mission, &opts))
            .await
            .unwrap_err();
        assert!(format!("{err:#}").contains("displaced by escape Hit"), "{err:#}");
        assert_eq!(esc.peak_concurrent_beams, 5);
        assert_eq!(esc.active_beams(), 0, "all five lasers must stop before escape");
        assert_eq!(esc.beams_stopped.len(), 5, "all five lasers must receive stop_mining: {:?}", esc.beams_stopped);
        assert_eq!(esc.casts.len(), 1);

        // 2. Failure without escape (no cast drive, hull hit aborts step via Pipe 1 combat signal).
        let mut fail = asteroid(1_225.0);
        fail.fit_lasers(&lasers);
        fail.no_cast_drive = true;
        fail.hits = vec![(5.0, 30.0)];
        let fail_opts = RunOptions { signals: Some(fail.signals.clone()), ..RunOptions::default() };
        let err = harvest(&mut fail, &fail_opts, 1, 35).await.unwrap_err();
        assert!(format!("{err:#}").contains("aborted while harvest"), "{err:#}");
        assert_eq!(fail.peak_concurrent_beams, 5);
        assert_eq!(fail.active_beams(), 0, "all five lasers must stop on failure");
        assert_eq!(fail.beams_stopped.len(), 5, "all five lasers must receive stop_mining: {:?}", fail.beams_stopped);

        // 3. Unexpected mid-cut RPC error inside cut_many still stops all five lit lasers.
        let mut rpc_fail = MockClient::new();
        gmind_testgame::seed_safe_space(&mut rpc_fail);
        rpc_fail.set_default(
            "get_temperature",
            json!({"external": 50.0, "internal": 150.0, "overheat_at": 500.0}),
        );
        rpc_fail.set_default("list_abilities", json!({"modules": []}));
        rpc_fail.set_default("start_mining", json!({"issued": true}));
        rpc_fail.set_default("stop_mining", json!({"issued": true}));
        rpc_fail.set_default("get_beam_state", json!({"firing": true, "hitting": true}));
        let fast = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &fast);
        let snap = read_safety_snapshot(&mut rpc_fail, &fast.limits).await.unwrap();
        // Force ctx.read(client) to fail during look() after all five lasers are lit.
        rpc_fail.push_error(
            "get_vitals",
            gmind_client::GameError::new(-32000, "disconnected", "client lost"),
        );
        let ids: Vec<Value> = lasers.iter().map(|&id| json!(id)).collect();
        let err = cut_many(&mut rpc_fail, &ids, "rock-1", None, Duration::from_secs(10), &snap, &mut ctx)
            .await
            .unwrap_err();
        assert!(format!("{err:#}").contains("client lost"), "{err:#}");
        let stopped: HashSet<u64> = rpc_fail
            .history()
            .iter()
            .filter(|c| c.command == "stop_mining")
            .filter_map(|c| c.arguments["module_id"].as_u64())
            .collect();
        assert_eq!(stopped, HashSet::from(lasers), "all five lit lasers must stop after RPC error");
    }

    #[tokio::test(start_paused = true)]
    async fn lensless_hot_or_refused_laser_does_not_stop_the_others() {
        let lasers = [106, 201, 202, 203, 204];
        let mut game = asteroid(1_225.0);
        game.fit_lasers(&lasers);
        // 201 has no lens (skipped at selection), 202 is too hot until t=10 s (relights mid-cut),
        // 203 is refused on start_mining, while 106 and 204 are healthy from t=0.
        game.lensless_lasers.insert(201);
        game.laser_hot_until_s.insert(202, 10.0);
        game.laser_start_errors.insert(203, ("game_error", "module blocked"));

        let out = harvest(&mut game, &RunOptions::default(), 1, 35).await.unwrap();
        assert_eq!(out["cuts"], 1);
        assert_eq!(out["lasers_ready"], 4, "lensless laser 201 must be excluded at selection");
        assert_eq!(game.active_beams(), 0, "all lit lasers must stop cleanly");

        let started_ids: HashSet<u64> = game.beams_started.iter().map(|(id, _, _)| *id).collect();
        assert!(!started_ids.contains(&201), "lensless laser must never start: {started_ids:?}");
        assert!(!started_ids.contains(&203), "refused laser must not light: {started_ids:?}");
        assert_eq!(
            started_ids,
            HashSet::from([106, 202, 204]),
            "healthy lasers 106 & 204 must light and cooled laser 202 must relight mid-cut"
        );
        assert_eq!(game.peak_concurrent_beams, 3, "106, 204, and relit 202 must all run together");
        let stopped_ids: HashSet<u64> = game.beams_stopped.iter().copied().collect();
        assert_eq!(stopped_ids, HashSet::from([106, 202, 204]));
    }

    #[tokio::test(start_paused = true)]
    async fn slow_starts_and_stops_escape_as_fast_as_one_laser_and_check_signals_between_starts() {
        let lasers = [106, 201, 202, 203, 204];
        let mission = parse_mission_str(
            r#"[{"do": "harvest", "kind": "Silicate", "yields": {"Silicate Ore": 1}, "stock": 1000, "cut_s": 35}]"#,
        )
        .unwrap();

        // 0. LeapGame models Bridge.pump_one's single command worker: five stop_mining calls sent
        //    concurrently across five beside() links serialize to >= 15 s (5 x 3 s), not 3 s.
        let mut serialized = asteroid(1_225.0);
        serialized.fit_lasers(&lasers);
        serialized.mining_order_s = Some(3.0);
        let serialized_s = serialized
            .share(async |mut l0| {
                l0.try_claim("test", 60).await.unwrap();
                for id in lasers {
                    l0.call("start_mining", json!({"module_id": id, "ball_id": "rock-1", "x": 0.0, "y": 0.0, "z": 0.0}))
                        .await
                        .unwrap();
                }
                let mut l1 = l0.beside().await.unwrap();
                let mut l2 = l0.beside().await.unwrap();
                let mut l3 = l0.beside().await.unwrap();
                let mut l4 = l0.beside().await.unwrap();
                let started = tokio::time::Instant::now();
                let _ = tokio::join!(
                    l0.call("stop_mining", json!({"module_id": 106})),
                    l1.call("stop_mining", json!({"module_id": 201})),
                    l2.call("stop_mining", json!({"module_id": 202})),
                    l3.call("stop_mining", json!({"module_id": 203})),
                    l4.call("stop_mining", json!({"module_id": 204})),
                );
                started.elapsed().as_secs_f64()
            })
            .await;
        assert!(
            serialized_s >= 14.5,
            "LeapGame must serialize stop_mining across links (single worker), took {serialized_s:.2} s"
        );

        // 1. With 3 s per start_mining and stop_mining and single-worker serialization, five lit
        //    lasers send the escape's cast_plot BEFORE stopping the beams (strictly faster than
        //    one laser waiting on its stop), then drain all five deferred stops once escaped.
        let mut one = asteroid(1_225.0);
        one.fit_cast_gear();
        one.mining_order_s = Some(3.0);
        one.hits = vec![(20.0, 30.0)];
        let one_opts = RunOptions { signals: Some(one.signals.clone()), ..RunOptions::default() };
        let one_err = one
            .share(async |mut link| Box::pin(gmind_mission::runner::run_mission(&mut link, &mission, &one_opts)).await)
            .await
            .unwrap_err();
        assert!(format!("{one_err:#}").contains("displaced by escape Hit"), "{one_err:#}");
        let one_escape_s = one.cast_plot_times_s[0];

        let mut five = asteroid(1_225.0);
        five.fit_cast_gear();
        five.fit_lasers(&lasers);
        five.mining_order_s = Some(3.0);
        five.hits = vec![(20.0, 30.0)];
        let five_opts = RunOptions { signals: Some(five.signals.clone()), ..RunOptions::default() };
        let five_err = five
            .share(async |mut link| Box::pin(gmind_mission::runner::run_mission(&mut link, &mission, &five_opts)).await)
            .await
            .unwrap_err();
        assert!(format!("{five_err:#}").contains("displaced by escape Hit"), "{five_err:#}");
        let five_escape_s = five.cast_plot_times_s[0];

        assert_eq!(five.peak_concurrent_beams, 5);
        assert_eq!(five.active_beams(), 0, "all five deferred lasers must stop after escape");
        assert_eq!(five.beams_stopped.len(), 5);
        assert_eq!(five.casts.len(), 1);
        assert!(
            five_escape_s <= one_escape_s + 0.1,
            "five-laser escape ({five_escape_s:.2} s) must not lag one-laser escape ({one_escape_s:.2} s)"
        );

        // 1b. If the server refuses cast_plot while beams are lit, escape falls back to stopping
        //     all deferred beams and retries cast_plot so the ship still escapes cleanly.
        let mut refused = asteroid(1_225.0);
        refused.fit_cast_gear();
        refused.fit_lasers(&lasers);
        refused.mining_order_s = Some(3.0);
        refused.refuse_leave_with_beams = true;
        refused.hits = vec![(20.0, 30.0)];
        let ref_opts = RunOptions { signals: Some(refused.signals.clone()), ..RunOptions::default() };
        let ref_err = refused
            .share(async |mut link| Box::pin(gmind_mission::runner::run_mission(&mut link, &mission, &ref_opts)).await)
            .await
            .unwrap_err();
        assert!(format!("{ref_err:#}").contains("displaced by escape Hit"), "{ref_err:#}");
        assert_eq!(refused.casts.len(), 1, "fallback after beam-lit refusal must still escape");
        assert_eq!(refused.active_beams(), 0);
        assert_eq!(refused.beams_stopped.len(), 5);

        // 2. A hit arriving during the second of five 3 s starts is acted on before the third start.
        let mut mid_start = asteroid(1_225.0);
        mid_start.fit_cast_gear();
        mid_start.fit_lasers(&lasers);
        mid_start.mining_order_s = Some(3.0);
        mid_start.hits = vec![(4.5, 30.0)];
        let mid_opts = RunOptions { signals: Some(mid_start.signals.clone()), ..RunOptions::default() };
        let mid_err = mid_start
            .share(async |mut link| Box::pin(gmind_mission::runner::run_mission(&mut link, &mission, &mid_opts)).await)
            .await
            .unwrap_err();
        assert!(format!("{mid_err:#}").contains("displaced by escape Hit"), "{mid_err:#}");
        assert_eq!(
            mid_start.beams_started.len(),
            2,
            "hit during 2nd start must stop before 3rd start: {:?}",
            mid_start.beams_started
        );
        assert_eq!(mid_start.beams_stopped.len(), 2);
        assert_eq!(mid_start.active_beams(), 0);
        assert_eq!(mid_start.casts.len(), 1);

        // 3. Normal finish checks signals between sequential stops and stops all five.
        let mut seq_stop = asteroid(1_225.0);
        seq_stop.fit_lasers(&lasers);
        seq_stop.mining_order_s = Some(3.0);
        // 5 starts (~15 s) + 2 s cut (~17 s), hit arrives during the 2nd sequential stop (~21 s).
        seq_stop.hits = vec![(21.0, 30.0)];
        let seq_opts = RunOptions { signals: Some(seq_stop.signals.clone()), ..RunOptions::default() };
        let seq_err = harvest(&mut seq_stop, &seq_opts, 1, 2).await.unwrap_err();
        assert!(format!("{seq_err:#}").contains("aborted while harvest"), "{seq_err:#}");
        assert_eq!(seq_stop.active_beams(), 0);
        assert_eq!(seq_stop.beams_stopped.len(), 5);
    }

    #[tokio::test(start_paused = true)]
    async fn pickups_happen_while_beams_stay_lit_and_keep_beam_uptime_high() {
        let lasers = [106, 201, 202, 203, 204];

        // 1. Five lasers cutting while hold has room for 4 pieces: pieces are taken and arrive
        //    aboard while all five beams stay lit, and hold_full stops the cut early with all five
        //    beams turned off.
        let mut live = asteroid(1_225.0);
        live.fit_lasers(&lasers);
        live.ore_room = 3.0;
        let out = harvest(&mut live, &RunOptions::default(), 1, 60).await.unwrap();
        assert_eq!(out["cuts"], 1);
        assert_eq!(live.peak_concurrent_beams, 5);
        assert_eq!(live.active_beams(), 0, "all five lasers must stop when hold fills mid-cut");
        assert_eq!(live.aboard, 3.0);
        assert!(
            live.taken_while_lit.len() >= 3,
            "expected >= 3 take orders while beams stayed lit, got {:?}",
            live.taken_while_lit
        );
        assert_eq!(
            live.reeled_while_lit.len(),
            3,
            "all 3 pieces must arrive aboard while beams stayed lit: {:?}",
            live.reeled_while_lit
        );
        assert!(
            out["hold_full"]
                .as_str()
                .is_some_and(|s| s.contains("NotEnoughCargoSpace")),
            "expected mid-cut full-hold prompt, got {out}"
        );
        assert!(
            live.cuts_s[0] < 50.0,
            "cut should stop early when hold fills mid-cut: {:?}",
            live.cuts_s
        );

        // 2. Two 35 s cuts at a rock (matching eris spar dxvb 1550): beams stay lit for most of
        //    the time at the rock (> 65%, compared to 70/157 = 44.6% without live pickups).
        let mut spar = asteroid(1_225.0);
        let out = harvest(&mut spar, &RunOptions::default(), 2, 35).await.unwrap();
        assert_eq!(out["cuts"], 2);
        let lit_s: f64 = spar.cuts_s.iter().sum();
        assert!(
            lit_s / spar.time_s > 0.65,
            "expected beam lit for > 65% of time at rock, got {lit_s:.1} / {:.1} s ({:.1}%)",
            spar.time_s,
            100.0 * lit_s / spar.time_s
        );
        assert!(
            spar.reeled_while_lit.len() >= 4,
            "expected pieces to finish reeling while beam stayed lit: {:?}",
            spar.reeled_while_lit
        );

        // 3. Ship crossing the beam line still interrupts all five lasers even with live pickups on
        //    (five sequential 0.2 s stops add 0.8 s = 40 m of travel at 50 m/s vs one laser).
        let mut crossing = asteroid(1_225.0);
        crossing.fit_lasers(&lasers);
        crossing.ore_room = 2.0;
        crossing.raiders.push(("Silphid", [500_900.0, 900.0, 0.0], [0.0, -50.0, 0.0]));
        let _ = harvest(&mut crossing, &RunOptions::default(), 1, 35).await.unwrap();
        assert!(
            crossing.beam_spared_m > 100.0,
            "Silphid came within {:.0} m of lit beam",
            crossing.beam_spared_m
        );
        assert_eq!(crossing.active_beams(), 0);
        assert!(!crossing.taken_while_lit.is_empty());

        // 4. Foreign full-hold prompts (tracker's probe at 6, 12, 20, 30 s with unbounded hold,
        //    plus ErisPrime's real NotEnoughCargoSpaceFor1Unit for Cargo Blister on a 12.3 m3 hold)
        //    never cut a harvest short or drop an in-flight reel.
        for at_s in [6.0, 12.0, 20.0, 30.0] {
            let mut foreign = asteroid(1_225.0);
            foreign.later = vec![(at_s, |game| {
                game.open_foreign_prompt(
                    "message:NotEnoughCargoSpace",
                    "21.00 cargo units would be required to complete this operation.",
                );
            })];
            let out = harvest(&mut foreign, &RunOptions::default(), 2, 35).await.unwrap();
            assert_eq!(out["cuts"], 2, "foreign box at {at_s} s must not end cut early: {out}");
            assert_eq!(out["hold_full"], Value::Null, "foreign box at {at_s} s set hold_full: {out}");
            assert!(
                foreign.aboard >= 8.0 && out["pieces_taken"].as_u64().unwrap_or(0) >= 8,
                "foreign box at {at_s} s dropped pieces: aboard={} out={out}",
                foreign.aboard
            );
        }

        let mut blister = asteroid(1_225.0);
        blister.ore_room = 12.3;
        blister.later = vec![(12.0, |game| {
            game.open_foreign_prompt(
                "message:NotEnoughCargoSpaceFor1Unit",
                "One unit of Cargo Blister would take 16.00 units of space. This container only has 12.30 units free.",
            );
        })];
        let out = harvest(&mut blister, &RunOptions::default(), 2, 35).await.unwrap();
        assert_eq!(out["cuts"], 2, "foreign Cargo Blister prompt must not abort ore harvest: {out}");
        assert_eq!(out["hold_full"], Value::Null, "{out}");
        assert!(blister.aboard >= 8.0, "expected >= 8 ore pieces aboard, got {}", blister.aboard);
    }

    #[tokio::test(start_paused = true)]
    async fn loose_pieces_come_in_during_a_cut_as_fast_as_the_game_reels() {
        let mut game = asteroid(1_225.0);
        game.fit_lasers(&[106, 201, 202, 203, 204]);
        // The median of 1,155 pieces that our ships took aboard.
        game.reel_s = 2.25;
        game.later = vec![(10.0, |game| {
            let place = add(game.position, [0.0, 800.0, 0.0]);
            game.loose.extend((0..60).map(|n| (format!("loose-{n}"), 1.0, place)));
        })];
        harvest(&mut game, &RunOptions::default(), 1, 60).await.unwrap();
        // Each of the five beams has its own time.
        let lit_s = game.cuts_s.iter().copied().fold(0.0, f64::max);
        let per_min = game.reeled_while_lit.len() as f64 * 60.0 / (lit_s - 10.0);
        assert!(per_min > 18.0, "{per_min:.1} pieces a minute in {lit_s:.0} s of light");
    }

    async fn harvest_with_beat(
        game: &mut LeapGame,
        pickup_beat: bool,
        max_cuts: usize,
        cut_s: u64,
    ) -> (Result<Value>, Vec<Value>) {
        let dir = tempfile::tempdir().unwrap();
        let log_path = dir.path().join("harvest.ndjson");
        let sink = gmind_mission::telemetry::LogSink::spawn(&log_path, "gmind-test").unwrap();
        let opts = RunOptions { log: Some(sink.clone()), ..RunOptions::default() };
        let yields = BTreeMap::from([("Silicate Ore".to_owned(), 1.0)]);
        let params = HarvestParams {
            target: None,
            kind: "Silicate",
            stock: Some(1_000.0),
            yields: &yields,
            max_cuts: Some(max_cuts),
            cut_s: Some(cut_s),
            max_rock_s: None,
            min_pieces_per_min: None,
            min_fuel_kg: None,
            search_range_m: None,
            require_clear_exit: None,
            light_early: true,
            pickup_beat,
            stand_m: None,
        };
        let out = execute_harvest(game, &params, &mut ExecContext::new(0.0, &opts)).await;
        sink.flush();
        let log = std::fs::read_to_string(&log_path).unwrap();
        let cycles = log
            .lines()
            .filter_map(|line| serde_json::from_str::<Value>(line).ok())
            .filter(|v| v["name"] == "mining_cycle")
            .collect();
        (out, cycles)
    }

    #[tokio::test(start_paused = true)]
    async fn pickup_beat_outperforms_one_at_a_time_when_reels_do_not_cancel() {
        let setup = || {
            let mut game = asteroid(1_225.0);
            game.fit_lasers(&[106, 201, 202, 203, 204]);
            game.reel_s = 2.25;
            game.concurrent_reels = true;
            game.later = vec![(10.0, |game| {
                let place = add(game.position, [0.0, 800.0, 0.0]);
                game.loose.extend((0..60).map(|n| (format!("loose-{n}"), 1.0, place)));
            })];
            game
        };

        let mut single_game = setup();
        let (single_out, single_cycles) = harvest_with_beat(&mut single_game, false, 1, 60).await;
        single_out.unwrap();
        let single_lit_s = single_game.cuts_s.iter().copied().fold(0.0, f64::max);
        let single_rate = single_game.reeled_while_lit.len() as f64 * 60.0 / (single_lit_s - 10.0);

        let mut beat_game = setup();
        let (beat_out, beat_cycles) = harvest_with_beat(&mut beat_game, true, 1, 60).await;
        beat_out.unwrap();
        let beat_lit_s = beat_game.cuts_s.iter().copied().fold(0.0, f64::max);
        let beat_rate = beat_game.reeled_while_lit.len() as f64 * 60.0 / (beat_lit_s - 10.0);

        assert!(
            beat_rate > single_rate,
            "expected beat ({beat_rate:.1}/min) > one_at_a_time ({single_rate:.1}/min)"
        );

        let s = &single_cycles[0]["payload"];
        assert_eq!(s["pickup_mode"], "one_at_a_time", "{s}");
        assert!(s["pickup_beat_s"].is_null(), "{s}");
        assert!(s["pickup_orders"].as_u64().unwrap() > 0, "{s}");
        assert!(s["pieces_taken"].as_u64().unwrap() > 0, "{s}");
        assert!(s["total_units"].as_f64().unwrap() > 0.0, "{s}");

        let b = &beat_cycles[0]["payload"];
        assert_eq!(b["pickup_mode"], "beat", "{b}");
        assert!(b["pickup_beat_s"].as_f64().is_some_and(|v| v > 0.0), "{b}");
        assert!(b["pickup_orders"].as_u64().unwrap() > 0, "{b}");
        assert!(b["pieces_taken"].as_u64().unwrap() > 0, "{b}");
        assert!(b["total_units"].as_f64().unwrap() > 0.0, "{b}");
    }

    #[tokio::test(start_paused = true)]
    async fn pickup_beat_settles_without_loss_when_later_take_cancels() {
        let mut game = asteroid(1_225.0);
        game.fit_lasers(&[106, 201, 202, 203, 204]);
        game.reel_s = 2.25;
        game.concurrent_reels = false;
        game.later = vec![(10.0, |game| {
            let place = add(game.position, [0.0, 800.0, 0.0]);
            game.loose.extend((0..12).map(|n| (format!("loose-{n}"), 1.0, place)));
        })];
        let (out, cycles) = harvest_with_beat(&mut game, true, 1, 60).await;
        out.unwrap();
        let left_spawned: Vec<_> = game
            .loose
            .iter()
            .filter(|(id, _, _)| id.starts_with("loose-"))
            .collect();
        assert!(left_spawned.is_empty(), "lost spawned pieces: {left_spawned:?}");
        assert!(game.aboard >= 12.0, "expected >= 12 units aboard, got {}", game.aboard);

        let c = &cycles[0]["payload"];
        assert_eq!(c["pickup_mode"], "beat", "{c}");
        assert!(c["pickup_beat_s"].is_null(), "expected fallback to sequential waiting: {c}");
        assert!(c["pickup_orders"].as_u64().unwrap() >= 12, "{c}");
        assert!(c["pieces_taken"].as_u64().unwrap() >= 12, "{c}");
        assert!(c["total_units"].as_f64().unwrap() >= 12.0, "{c}");
    }

    #[tokio::test(start_paused = true)]
    async fn object_removed_orders_next_nearest_piece_immediately_and_logs_timings() {
        let mut game = asteroid(1_225.0);
        game.fit_lasers(&[106, 201, 202, 203, 204]);
        game.reel_s = 2.25;
        game.emit_object_removed = true;
        game.later = vec![(10.0, |game| {
            let p_far = add(game.position, [0.0, 1_500.0, 0.0]);
            let p_mid = add(game.position, [0.0, 900.0, 0.0]);
            let p_near = add(game.position, [0.0, 400.0, 0.0]);
            game.loose.push(("far-1".to_owned(), 3.0, p_far));
            game.loose.push(("mid-1".to_owned(), 2.0, p_mid));
            game.loose.push(("near-1".to_owned(), 1.0, p_near));
        })];
        let (out, cycles) = harvest_with_beat(&mut game, false, 1, 30).await;
        out.unwrap();

        let spawned_order: Vec<&str> = game
            .taken
            .iter()
            .map(String::as_str)
            .filter(|id| matches!(*id, "near-1" | "mid-1" | "far-1"))
            .collect();
        assert_eq!(spawned_order, ["near-1", "mid-1", "far-1"], "expected nearest-first: {spawned_order:?}");

        let near_done = game.reeled_times_s.iter().find(|(id, _)| id == "near-1").unwrap().1;
        let next_take_after_near = game
            .taken_times_s
            .iter()
            .find(|(id, t)| id != "near-1" && *t >= near_done)
            .expect("next take after near-1")
            .1;
        assert!(
            next_take_after_near - near_done < 0.40,
            "expected immediate re-order on object_removed, got {:.3} s gap",
            next_take_after_near - near_done
        );

        let pieces = cycles[0]["payload"]["pickup_pieces"].as_array().expect("pickup_pieces array");
        assert!(pieces.len() >= 3, "{pieces:?}");
        let near_log = pieces.iter().find(|p| p["ball_id"] == "near-1").expect("near-1 logged");
        assert!(
            near_log["distance_m"].as_f64().is_some_and(|d| (350.0..450.0).contains(&d)),
            "{near_log}"
        );
        assert!(
            near_log["gone_s"].as_f64().is_some_and(|s| (2.1..2.6).contains(&s)),
            "{near_log}"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn pickup_falls_back_to_polling_when_object_removed_is_absent() {
        let mut game = asteroid(1_225.0);
        game.fit_lasers(&[106, 201, 202, 203, 204]);
        game.reel_s = 2.25;
        game.emit_object_removed = false;
        game.later = vec![(10.0, |game| {
            let p_near = add(game.position, [0.0, 400.0, 0.0]);
            let p_mid = add(game.position, [0.0, 900.0, 0.0]);
            game.loose.push(("mid-1".to_owned(), 2.0, p_mid));
            game.loose.push(("near-1".to_owned(), 1.0, p_near));
        })];
        let (out, cycles) = harvest_with_beat(&mut game, false, 1, 30).await;
        out.unwrap();

        let spawned_order: Vec<&str> = game
            .taken
            .iter()
            .map(String::as_str)
            .filter(|id| matches!(*id, "near-1" | "mid-1"))
            .collect();
        assert_eq!(spawned_order, ["near-1", "mid-1"], "{spawned_order:?}");
        let pieces = cycles[0]["payload"]["pickup_pieces"].as_array().expect("pickup_pieces array");
        assert!(pieces.iter().any(|p| p["ball_id"] == "near-1"), "{pieces:?}");
        assert!(pieces.iter().any(|p| p["ball_id"] == "mid-1"), "{pieces:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn default_harvest_stands_within_about_1_km_when_safe() {
        for mut game in [far_asteroid(), asteroid(2_325.0), asteroid(1_775.0)] {
            harvest(&mut game, &RunOptions::default(), 1, 20).await.unwrap();
            let surface_dist_m = norm(sub(CENTRE, game.position)) - RADIUS_M;
            assert!(
                surface_dist_m <= 1_100.0,
                "expected ship to stand within ~1 km of rock surface, got {surface_dist_m:.0} m"
            );
        }
    }

    #[tokio::test(start_paused = true)]
    async fn foreign_full_hold_box_at_every_half_second_never_ends_harvest_early() {
        let mut baseline = asteroid(1_225.0);
        baseline.ore_room = 50.0;
        let base_out = harvest(&mut baseline, &RunOptions::default(), 2, 35).await.unwrap();
        assert_eq!(base_out["cuts"], 2);
        assert_eq!(base_out["hold_full"], Value::Null);
        assert_eq!(base_out["pieces_taken"], json!(baseline.aboard as usize));
        assert!(baseline.aboard >= 8.0, "baseline aboard={}", baseline.aboard);
        // Confirm the harvest exercises both in-cut and between-cuts pickup reels.
        assert!(
            baseline.taken.len() > baseline.taken_while_lit.len(),
            "expected between-cuts reel_in pickups too: taken={} lit={}",
            baseline.taken.len(),
            baseline.taken_while_lit.len()
        );

        let half_secs = (baseline.time_s * 2.0).ceil() as usize;
        assert!(half_secs >= 150, "expected full 2-cut harvest span, got {} half-seconds", half_secs);

        // 1. Open somebody else's full-hold box at every 0.5 s across the entire 2-cut harvest
        //    (covering both in-cut beams and between-cuts pickup::reel_in), with finite room left
        //    on even steps and unbounded room on odd steps.
        for step in 1..=half_secs {
            let at_s = step as f64 * 0.5;
            let mut game = asteroid(1_225.0);
            if step % 2 == 0 {
                game.ore_room = 50.0;
            }
            game.later = vec![(at_s, |g| {
                g.open_foreign_prompt(
                    "message:NotEnoughCargoSpace",
                    "21.00 cargo units would be required to complete this operation.",
                );
            })];
            let out = harvest(&mut game, &RunOptions::default(), 2, 35).await.unwrap();
            assert_eq!(out["cuts"], 2, "foreign box at {at_s:.1} s ended harvest early: {out}");
            assert_eq!(out["hold_full"], Value::Null, "foreign box at {at_s:.1} s set hold_full: {out}");
            assert_eq!(
                out["pieces_taken"],
                json!(game.aboard as usize),
                "foreign box at {at_s:.1} s mismatched pieces_taken vs aboard={}: {out}",
                game.aboard
            );
            assert_eq!(
                game.aboard, baseline.aboard,
                "foreign box at {at_s:.1} s lost ore: got {} vs baseline {}",
                game.aboard, baseline.aboard
            );
        }

        // 2. Repeated foreign full-hold boxes firing every 0.5 s inside a single 2-cut harvest
        //    (both finite roomy hold with NotEnoughCargoSpace and 12.3 m3 hold with type-mismatched
        //    NotEnoughCargoSpaceFor1Unit for Cargo Blister) complete both cuts with all ore aboard.
        let mut storm = asteroid(1_225.0);
        storm.ore_room = 50.0;
        storm.later = (1..=half_secs)
            .map(|step| {
                (step as f64 * 0.5, (|g: &mut LeapGame| {
                    g.open_foreign_prompt(
                        "message:NotEnoughCargoSpace",
                        "21.00 cargo units would be required to complete this operation.",
                    );
                }) as fn(&mut LeapGame))
            })
            .collect();
        let out = harvest(&mut storm, &RunOptions::default(), 2, 35).await.unwrap();
        assert_eq!(out["cuts"], 2, "foreign prompt storm ended harvest early: {out}");
        assert_eq!(out["hold_full"], Value::Null, "foreign prompt storm set hold_full: {out}");
        assert_eq!(out["pieces_taken"], json!(storm.aboard as usize), "{out}");
        assert_eq!(storm.aboard, baseline.aboard, "{out}");

        let mut blister_storm = asteroid(1_225.0);
        blister_storm.ore_room = 12.3;
        blister_storm.later = (1..=half_secs)
            .map(|step| {
                (step as f64 * 0.5, (|g: &mut LeapGame| {
                    g.open_foreign_prompt(
                        "message:NotEnoughCargoSpaceFor1Unit",
                        "One unit of Cargo Blister would take 16.00 units of space. This container only has 12.30 units free.",
                    );
                }) as fn(&mut LeapGame))
            })
            .collect();
        let out = harvest(&mut blister_storm, &RunOptions::default(), 2, 35).await.unwrap();
        assert_eq!(out["cuts"], 2, "foreign Cargo Blister storm ended harvest early: {out}");
        assert_eq!(out["hold_full"], Value::Null, "foreign Cargo Blister storm set hold_full: {out}");
        assert_eq!(out["pieces_taken"], json!(blister_storm.aboard as usize), "{out}");
        assert_eq!(blister_storm.aboard, baseline.aboard, "{out}");

        // 3. A hold that really fills still ends the harvest, reports hold_full, and answers any
        //    real full-hold prompt (both filling mid-reel and hitting the cut-start reserve).
        for (room, expected_aboard, expected_why) in [
            (3.0, 3.0, "NotEnoughCargoSpace"),
            (5.0, 4.0, "no hold has room"),
        ] {
            let mut full = asteroid(1_225.0);
            full.ore_room = room;
            let out = harvest(&mut full, &RunOptions::default(), 2, 35).await.unwrap();
            assert!(
                out["hold_full"].as_str().is_some_and(|s| s.contains(expected_why)),
                "room={room} must end harvest with {expected_why:?}: {out}"
            );
            assert_eq!(full.aboard, expected_aboard, "room={room} aboard mismatch: {out}");
            assert_eq!(out["pieces_taken"], json!(expected_aboard as usize), "room={room}: {out}");
            assert!(!full.full_box, "room={room} left real full-hold prompt unanswered");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn rock_analysis_judges_leftovers_stall_relights_and_ten_second_aim_hold() {
        let lasers = [106, 201, 202, 203, 204];

        // 1. A beam that reports hitting on a leftover with 0 solid blocks is counted as a miss
        //    and moved onto solid rock even though hitting == true and reach matches rock distance.
        let mut leftover = asteroid(1_225.0);
        leftover.fit_lasers(&lasers);
        leftover.rock_solid.insert("rock-1".into(), 500);
        leftover.rock_solid.insert("leftover-0".into(), 0);
        leftover.leftover_zones.push(([0.0; 3], 15.0, "leftover-0".into()));
        let out = harvest(&mut leftover, &RunOptions::default(), 1, 25).await.unwrap();
        assert_eq!(out["cuts"], 1);
        assert!(!leftover.aims.is_empty(), "beam hitting 0-block leftover must move off [0,0,0]");
        assert!(
            leftover.aims[0].0 < 5.0,
            "beam on 0-block leftover must move promptly, moved at {:.1} s",
            leftover.aims[0].0
        );
        assert!(
            leftover.rock_solid["rock-1"] < 500,
            "moving off 0-block leftover must break real solid blocks: {:?}",
            leftover.rock_solid
        );

        // 2. 20 s without a new block breaking in get_rock_analysis.solid lets go (stop_mining),
        //    waits out a 12 s server stopping window (longer than turn_on's 6 s retry patience)
        //    until get_beam_state reads !firing && !stopping, and relights on fresh solid points.
        let mut stalled = asteroid(1_225.0);
        stalled.fit_lasers(&lasers);
        stalled.rock_solid.insert("rock-1".into(), 500);
        stalled.stall_aims.push([0.0; 3]);
        stalled.beam_stopping_s = 12.0;
        let out = harvest(&mut stalled, &RunOptions::default(), 1, 35).await.unwrap();
        assert_eq!(out["cuts"], 1);
        assert!(
            stalled.beams_started.len() >= 10,
            "20 s stall must stop, wait out stopping window, and relight all five lasers: starts={:?}",
            stalled.beams_started
        );
        assert!(
            stalled.beams_stopped.len() >= 10,
            "20 s stall must stop all five lasers before relighting: stops={:?}",
            stalled.beams_stopped
        );
        let relight_aim = stalled.beams_started[5].2;
        assert!(
            norm(relight_aim) > 10.0,
            "relight must pick a fresh point away from stalled [0,0,0], got {relight_aim:?}"
        );
        assert!(
            stalled.rock_solid["rock-1"] < 500,
            "fresh relight point must resume breaking blocks: {:?}",
            stalled.rock_solid
        );

        // 3. A beam that is breaking blocks on a composite rock holds its aim for at least 10 s
        //    before re-aiming (even if a transient beam miss occurs before 10 s).
        let mut hold_aim = asteroid(1_225.0);
        hold_aim.rock_solid.insert("rock-1".into(), 500);
        hold_aim.block_s = 2.0;
        // Beam breaks blocks for 0..4 s, then suffers a brief miss at 4..7 s (< 10 s aim hold).
        hold_aim.beam_misses_s = (4.0, 7.0);
        let out = harvest(&mut hold_aim, &RunOptions::default(), 1, 20).await.unwrap();
        assert_eq!(out["cuts"], 1);
        assert!(
            hold_aim.aims.iter().all(|(t, _)| *t >= 10.0),
            "beam breaking a block must not re-aim before 10 s: {:?}",
            hold_aim.aims
        );
        assert!(
            hold_aim.rock_solid["rock-1"] < 495,
            "beam must keep breaking blocks on its held aim: {:?}",
            hold_aim.rock_solid
        );

        // 4. Struck-rock solid tracking (sweep.py line 15 case): when target ball_id ("rock-1")
        //    is a 0-block leftover beside a real composite fragment ("rock-2", solid 500), moving
        //    onto "rock-2" tracks "rock-2"'s solid, breaks blocks, and enforces the 10 s aim hold.
        let mut zero_target = asteroid(1_225.0);
        zero_target.rock_solid.insert("rock-1".into(), 0);
        zero_target.rock_solid.insert("rock-2".into(), 500);
        zero_target.leftover_zones.push(([0.0; 3], 15.0, "rock-1".into()));
        zero_target.fragment_zones.push(([0.0; 3], 1_000.0, "rock-2".into()));
        zero_target.block_s = 2.0;
        // After moving off 0-block rock-1 onto rock-2 (~2 s), a brief miss at 6..8 s (< 10 s hold)
        // must NOT trigger another re-aim because rock-2 has positive solid and is breaking blocks.
        zero_target.beam_misses_s = (6.0, 8.0);
        let out = harvest(&mut zero_target, &RunOptions::default(), 1, 20).await.unwrap();
        assert_eq!(out["cuts"], 1);
        assert_eq!(
            zero_target.aims.len(),
            1,
            "must move off 0-block rock-1 once onto rock-2 and hold >= 10 s through brief miss: {:?}",
            zero_target.aims
        );
        assert!(
            zero_target.rock_solid["rock-2"] < 495,
            "must break blocks on neighbor fragment rock-2: {:?}",
            zero_target.rock_solid
        );

        // 5. Conversely, when target ball_id ("rock-1") stays constant at solid 500 while beams
        //    actively cut an adjacent composite fragment ("rock-2"), rock-2's decreasing solid
        //    resets the stall clock so 20 s stall relight does NOT pull beams off a working rock.
        let mut working_neighbor = asteroid(1_225.0);
        working_neighbor.fit_lasers(&lasers);
        working_neighbor.rock_solid.insert("rock-1".into(), 500);
        working_neighbor.rock_solid.insert("rock-2".into(), 500);
        working_neighbor.fragment_zones.push(([0.0; 3], 1_000.0, "rock-2".into()));
        let out = harvest(&mut working_neighbor, &RunOptions::default(), 1, 35).await.unwrap();
        assert_eq!(out["cuts"], 1);
        assert_eq!(working_neighbor.rock_solid["rock-1"], 500);
        assert!(
            working_neighbor.rock_solid["rock-2"] < 490,
            "must break blocks on neighbor fragment rock-2: {:?}",
            working_neighbor.rock_solid
        );
        assert_eq!(
            working_neighbor.beams_started.len(),
            5,
            "working neighbor fragment must not trigger a 20 s stall relight: starts={:?}",
            working_neighbor.beams_started
        );
    }

    /// Mines with a log, `meanwhile` something else happens in the game, and tells what came of it, the rocks in the
    /// order of their cuts, and the log.
    async fn harvest_while(
        game: &mut LeapGame,
        min_rate: Option<f64>,
        min_fuel_kg: Option<f64>,
        max_cuts: usize,
        meanwhile: impl AsyncFnOnce(Rc<RefCell<LeapGame>>),
    ) -> (Result<Value>, Vec<String>, Vec<Value>) {
        let dir = tempfile::tempdir().unwrap();
        let log_path = dir.path().join("harvest.ndjson");
        let sink = gmind_mission::telemetry::LogSink::spawn(&log_path, "gmind-test").unwrap();
        let opts = RunOptions { log: Some(sink.clone()), ..RunOptions::default() };
        let yields = BTreeMap::from([("Silicate Ore".to_owned(), 1.0)]);
        let params = HarvestParams {
            target: None,
            kind: "Silicate",
            stock: Some(1_000.0),
            yields: &yields,
            max_cuts: Some(max_cuts),
            cut_s: Some(35),
            max_rock_s: None,
            min_pieces_per_min: min_rate,
            min_fuel_kg,
            search_range_m: None,
            require_clear_exit: None,
            light_early: true,
            pickup_beat: false,
            stand_m: None,
        };
        let out = game
            .share(async |mut link| {
                let shared = link.game();
                let happens = async {
                    meanwhile(shared).await;
                    std::future::pending::<()>().await;
                };
                let mut ctx = ExecContext::new(0.0, &opts);
                tokio::select! {
                    out = Box::pin(execute_harvest(&mut link, &params, &mut ctx)) => out,
                    () = happens => unreachable!(),
                }
            })
            .await;
        sink.flush();
        let log = std::fs::read_to_string(&log_path).unwrap();
        let log = log.lines().filter_map(|line| serde_json::from_str(line).ok()).collect();
        (out, game.cut_at.iter().map(|(id, _)| id.clone()).collect(), log)
    }

    /// Waits until the lasers have burnt for 15 s in the cut with this number.
    async fn during_cut(game: &Rc<RefCell<LeapGame>>, number: usize) {
        while game.borrow().cut_at.len() < number {
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
        tokio::time::sleep(Duration::from_secs(15)).await;
    }

    fn told<'a>(log: &'a [Value], name: &str) -> Vec<&'a Value> {
        log.iter().filter(|line| line["name"] == name).map(|line| &line["payload"]).collect()
    }

    /// A rock beside the ship, and a second one beside it that is 2 km farther off.
    fn two_rocks() -> LeapGame {
        let mut game = asteroid(1_225.0);
        game.parts = vec![];
        game.others = vec![("rock-2", [501_505.0, 2_300.0, 0.0], 300.0)];
        game
    }

    #[tokio::test(start_paused = true)]
    async fn a_rock_that_was_rich_and_became_poor_is_left_although_its_average_is_still_good() {
        let mut game = two_rocks();
        game.piece_s = Some(5.0);
        let runs_dry = async |game: Rc<RefCell<LeapGame>>| {
            during_cut(&game, 5).await;
            game.borrow_mut().piece_s = Some(30.0);
        };
        let (out, cut, log) = harvest_while(&mut game, Some(4.0), None, 9, runs_dry).await;
        out.unwrap();
        let on_first = cut.iter().take_while(|id| *id == "rock-1").count();
        assert!((6..=8).contains(&on_first) && cut[on_first] == "rock-2", "{cut:?}");
        let cycles = told(&log, "mining_cycle");
        let sum = |key: &str| cycles[..on_first].iter().map(|cycle| cycle[key].as_f64().unwrap()).sum::<f64>();
        let average = sum("pieces_taken") * 60.0 / sum("beam_seconds");
        assert!(average > 4.0, "{average}");
        let left = told(&log, "rock_left_slow");
        assert!(left[0]["pieces_per_min"].as_f64().unwrap() < 4.0, "{left:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_harvest_ends_as_done_when_only_slow_rocks_are_left() {
        let mut game = two_rocks();
        game.piece_s = Some(25.0);
        let (out, cut, _) = harvest_while(&mut game, Some(4.0), None, 20, async |_| ()).await;
        let out = out.unwrap();
        assert_eq!(cut, ["rock-1", "rock-1", "rock-2", "rock-2"]);
        assert_eq!(out["reason"], "only_slow_rocks_left", "{out}");
        assert!(out["gained_stock"].as_f64().unwrap() > 0.0, "{out}");
    }

    #[tokio::test(start_paused = true)]
    async fn the_next_rock_is_chosen_during_the_cut_and_anew_when_it_has_gone() {
        for goes in [false, true] {
            let mut game = two_rocks();
            game.others.push(("rock-3", [501_505.0, 0.0, 2_400.0], 300.0));
            game.piece_s = Some(25.0);
            let meanwhile = async |game: Rc<RefCell<LeapGame>>| {
                during_cut(&game, 2).await;
                if goes {
                    game.borrow_mut().others.retain(|other| other.0 != "rock-2");
                }
            };
            let (out, cut, log) = harvest_while(&mut game, Some(4.0), None, 3, meanwhile).await;
            out.unwrap();
            let next = if goes { "rock-3" } else { "rock-2" };
            assert_eq!(cut, ["rock-1", "rock-1", next]);
            let at = |name: &str| log.iter().position(|line| line["name"] == name).unwrap();
            assert!(at("next_rock") < at("mining_cycle"), "it was chosen only after the cut");
            let chosen = told(&log, "next_rock");
            assert_eq!(chosen[0]["ball_id"], "rock-2", "{chosen:?}");
            assert!(chosen[0]["distance_m"].as_f64().is_some_and(|away_m| away_m < 2_500.0), "{chosen:?}");
            let anew = chosen.iter().find(|choice| choice["instead_of"] == "rock-2");
            assert_eq!(anew.map(|choice| &choice["ball_id"]), goes.then(|| &chosen[1]["ball_id"]), "{chosen:?}");
            assert!(!goes || chosen[1]["ball_id"] == "rock-3", "{chosen:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn with_little_fuel_a_harvest_flies_to_no_other_rock_and_ends_as_done() {
        for (min_fuel_kg, flies) in [(5_000.0, false), (1.0, true)] {
            let mut game = two_rocks();
            (game.sunny_k, game.sun_k) = (200.0, 22.7);
            game.others = vec![("rock-2", [500_000.0, 0.0, -25_000.0], 500.0)];
            game.piece_s = Some(25.0);
            let (out, cut, log) = harvest_while(&mut game, Some(4.0), Some(min_fuel_kg), 3, async |_| ()).await;
            let out = out.unwrap();
            let on_first = ["rock-1", "rock-1"];
            assert_eq!(cut[..2], on_first);
            assert_eq!(cut.get(2).map(String::as_str), flies.then_some("rock-2"));
            assert_eq!(out["reason"], if flies { Value::Null } else { json!("low_fuel") }, "{out}");
            assert!(out["gained_stock"].as_f64().unwrap() > 0.0, "{out}");
            assert_eq!(told(&log, "harvest_low_fuel").len(), usize::from(!flies));
        }
        // Nor does it set out to the first one.
        let mut game = far_asteroid();
        let (out, cut, _) = harvest_while(&mut game, None, Some(5_000.0), 3, async |_| ()).await;
        assert_eq!(out.unwrap()["reason"], "low_fuel");
        assert!(cut.is_empty() && game.flown_from.is_empty(), "{cut:?}");

        let bad = gmind_mission::mission::parse_mission_doc_str(
            r#"{"format": 1, "name": "bad-fuel", "steps": [{"do": "harvest", "kind": "Spar", "min_fuel_kg": -1.0}]}"#,
        )
        .unwrap();
        let report = gmind_mission::lint::lint_mission(&bad, gmind_mission::lint::LintOptions { strict: false });
        assert!(report.diagnostics.iter().any(|d| d.message.contains("min_fuel_kg")), "{:?}", report.diagnostics);
    }

    #[tokio::test(start_paused = true)]
    async fn harvest_leaves_slow_rock_only_when_mission_sets_min_pieces_per_min() {
        let yields = BTreeMap::from([("Silicate Ore".to_owned(), 1.0)]);
        let run_case = |piece_s: Option<f64>, min_rate: Option<f64>| {
            let yields = yields.clone();
            async move {
                let mut game = asteroid(1_225.0);
                game.parts = vec![];
                game.others = vec![("rock-2", [501_505.0, 2_300.0, 0.0], 300.0)];
                game.piece_s = piece_s;
                let opts = RunOptions::default();
                let params = HarvestParams {
                    target: None,
                    kind: "Silicate",
                    stock: Some(1_000.0),
                    yields: &yields,
                    max_cuts: Some(3),
                    cut_s: Some(35),
                    max_rock_s: None,
                    min_pieces_per_min: min_rate,
                    min_fuel_kg: None,
                    search_range_m: None,
                    require_clear_exit: None,
                    light_early: true,
                    pickup_beat: false,
            stand_m: None,
                };
                let out = execute_harvest(&mut game, &params, &mut ExecContext::new(0.0, &opts))
                    .await
                    .unwrap();
                let cut: Vec<String> = game.cut_at.iter().map(|(id, _)| id.clone()).collect();
                (out, cut)
            }
        };

        // 1. Slow rock (~1.7 pieces/min, 1 piece per 25 s) under mission-set 4.0 pieces/min stays
        //    through the 60 s sample window (cuts 1-2, ~70 s) then leaves for rock-2 on cut 3.
        let (out_slow, cut_slow) = run_case(Some(25.0), Some(4.0)).await;
        assert_eq!(out_slow["cuts"], 3);
        assert_eq!(
            cut_slow,
            ["rock-1", "rock-1", "rock-2"],
            "rock yielding ~1.7 pieces/min must be left after 60 s when min_pieces_per_min is 4.0"
        );

        // 2. Productive rock (~4.3 pieces/min, 1 piece per 13.5 s: 2 pieces in cut 1, 3 in cut 2)
        //    above mission-set 4.0 pieces/min is NOT left early after cut 1 or after 60 s.
        let (out_fast, cut_fast) = run_case(Some(13.5), Some(4.0)).await;
        assert_eq!(out_fast["cuts"], 3);
        assert_eq!(
            cut_fast,
            ["rock-1", "rock-1", "rock-1"],
            "rock yielding ~4.3 pieces/min must stay on rock-1 when min_pieces_per_min is 4.0"
        );

        // 3. Mission that sets no min_pieces_per_min never leaves a slow rock for yield rate.
        let (out_unset, cut_unset) = run_case(Some(25.0), None).await;
        assert_eq!(out_unset["cuts"], 3);
        assert_eq!(
            cut_unset,
            ["rock-1", "rock-1", "rock-1"],
            "mission without min_pieces_per_min must never leave rock-1 for low yield rate"
        );

        // 4. Mission JSON parses min_pieces_per_min and linter rejects non-positive rates.
        let parsed = parse_mission_str(
            r#"[{"do": "harvest", "kind": "Spar", "min_pieces_per_min": 4.0}]"#,
        )
        .unwrap();
        assert!(matches!(
            &parsed[0].step,
            Step::Harvest { min_pieces_per_min: Some(rate), .. } if (*rate - 4.0).abs() < 1e-9
        ));
        let bad = gmind_mission::mission::parse_mission_doc_str(
            r#"{"format": 1, "name": "bad-rate", "steps": [{"do": "harvest", "kind": "Spar", "min_pieces_per_min": 0.0}]}"#,
        )
        .unwrap();
        let report = gmind_mission::lint::lint_mission(
            &bad,
            gmind_mission::lint::LintOptions { strict: false },
        );
        assert!(
            report.diagnostics.iter().any(|d| d.message.contains("min_pieces_per_min")),
            "linter must reject min_pieces_per_min <= 0: {:?}",
            report.diagnostics
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_rock_is_used_up_only_when_no_aim_hits_it() {
        for (gone, left) in [
            (([0.0; 3], 200.0), "a ring"),
            (([0.0, 130.0, 0.0], 260.0), "a piece below"),
            (([0.0, 0.0, -130.0], 260.0), "a piece on one side"),
        ] {
            let mut game = asteroid(1_225.0);
            game.gone = vec![gone];
            let out = harvest(&mut game, &RunOptions::default(), 1, 35).await.unwrap();
            assert_eq!(out["cuts"], 1, "{left}");
            assert!((34.0..36.0).contains(&game.on_rock_s), "{left}: {} s", game.on_rock_s);
        }

        let mut game = asteroid(1_225.0);
        game.gone = vec![([0.0; 3], 1_000.0)];
        let opts = RunOptions::default();
        let err = harvest(&mut game, &opts, 5, 35).await.unwrap_err();
        let err = format!("{err:#}");
        assert!(err.contains("1 place(s) with nothing left to cut"), "{err}");
        assert_eq!(game.cut_at.len(), 1, "the other rocks share the place: {:?}", game.cut_at);
        assert!(game.aims.len() > 30, "gave up after {}", game.aims.len());
        assert!(game.time_s < 60.0, "took {:.0} s", game.time_s);
        // Later harvests do not come back for it.
        game.position = add(game.position, [0.0, 40_000.0, 0.0]);
        (game.sunny_k, game.sun_k, game.hides) = (200.0, 22.7, |_, _| true);
        let flights = game.flown_from.len();
        let err = harvest(&mut game, &opts, 5, 35).await.unwrap_err().to_string();
        assert!(err.contains("(saw none; scans"), "{err}");
        assert_eq!(game.flown_from.len(), flights);
    }

    #[tokio::test(start_paused = true)]
    async fn harvest_distinguishes_already_empty_never_hit_and_cut_empty_rocks() {
        let read_cycles = |path: &std::path::Path| -> Vec<Value> {
            std::fs::read_to_string(path)
                .unwrap()
                .lines()
                .filter_map(|l| serde_json::from_str::<Value>(l).ok())
                .filter(|v| v["name"] == "mining_cycle")
                .map(|v| v["payload"].clone())
                .collect()
        };

        // 1. Rock already 0-solid empty on arrival: mining_cycle logs rock_state="already_empty"
        //    with initial_solid=0/final_solid=0, and nothing_to_harvest reports already_empty.
        {
            let dir = tempfile::tempdir().unwrap();
            let log_path = dir.path().join("already_empty.ndjson");
            let sink = gmind_mission::telemetry::LogSink::spawn(&log_path, "gmind-test").unwrap();
            let mut game = asteroid(1_225.0);
            game.rock_solid.insert("rock-1".into(), 0);
            let opts = RunOptions { log: Some(sink.clone()), ..RunOptions::default() };
            let err = harvest(&mut game, &opts, 2, 35).await.unwrap_err();
            let msg = format!("{err:#}");
            assert_eq!(
                gmind_spec::script_ipc::classify_reason(&msg),
                "nothing_to_harvest",
                "{msg}"
            );
            assert!(msg.contains("1 already_empty"), "expected already_empty in error: {msg}");
            assert!(!msg.contains("cut_empty"), "already-empty rock must not say cut_empty: {msg}");

            sink.flush();
            let cycles = read_cycles(&log_path);
            assert!(!cycles.is_empty(), "expected mining_cycle log entry");
            assert_eq!(cycles[0]["rock_state"], json!("already_empty"), "{cycles:?}");
            assert_eq!(cycles[0]["initial_solid"], json!(0), "{cycles:?}");
            assert_eq!(cycles[0]["final_solid"], json!(0), "{cycles:?}");
        }

        // 2. Rock never hit by the beam (no 0-solid analysis, beam misses every aim):
        //    mining_cycle logs rock_state="never_hit", and nothing_to_harvest reports never_hit.
        {
            let dir = tempfile::tempdir().unwrap();
            let log_path = dir.path().join("never_hit.ndjson");
            let sink = gmind_mission::telemetry::LogSink::spawn(&log_path, "gmind-test").unwrap();
            let mut game = asteroid(1_225.0);
            game.gone = vec![([0.0; 3], 1_000.0)];
            let opts = RunOptions { log: Some(sink.clone()), ..RunOptions::default() };
            let err = harvest(&mut game, &opts, 2, 35).await.unwrap_err();
            let msg = format!("{err:#}");
            assert_eq!(
                gmind_spec::script_ipc::classify_reason(&msg),
                "nothing_to_harvest",
                "{msg}"
            );
            assert!(msg.contains("1 never_hit"), "expected never_hit in error: {msg}");
            assert!(!msg.contains("cut_empty"), "never-hit rock must not say cut_empty: {msg}");

            sink.flush();
            let cycles = read_cycles(&log_path);
            assert!(!cycles.is_empty(), "expected mining_cycle log entry");
            assert_eq!(cycles[0]["rock_state"], json!("never_hit"), "{cycles:?}");
            assert_eq!(cycles[0]["beam_hit"], json!(false), "{cycles:?}");
        }

        // 3. Rock that yielded pieces during cutting and then ran dry: mining_cycle logs
        //    rock_state="cut_empty" and nothing_to_harvest reports cut_empty.
        {
            let dir = tempfile::tempdir().unwrap();
            let log_path = dir.path().join("cut_empty.ndjson");
            let sink = gmind_mission::telemetry::LogSink::spawn(&log_path, "gmind-test").unwrap();
            let mut game = asteroid(1_225.0);
            game.later = vec![(15.0, |g| {
                g.gone = vec![([0.0; 3], 1_000.0)];
            })];
            let opts = RunOptions { log: Some(sink.clone()), ..RunOptions::default() };
            let err = harvest(&mut game, &opts, 3, 35).await.unwrap_err();
            let msg = format!("{err:#}");
            assert_eq!(
                gmind_spec::script_ipc::classify_reason(&msg),
                "nothing_to_harvest",
                "{msg}"
            );
            assert!(msg.contains("1 cut_empty"), "expected cut_empty in error: {msg}");
            assert!(!msg.contains("already_empty"), "{msg}");
            assert!(!msg.contains("never_hit"), "{msg}");

            sink.flush();
            let cycles = read_cycles(&log_path);
            assert!(
                cycles.iter().any(|c| c["rock_state"] == json!("cut_empty")),
                "expected cut_empty mining_cycle: {cycles:?}"
            );
        }

        // 4. Missed rock with a pre-existing stray loose piece 400 m away: taking the stray piece
        //    must NOT turn a never-hit rock into cut_empty.
        {
            let dir = tempfile::tempdir().unwrap();
            let log_path = dir.path().join("stray_piece.ndjson");
            let sink = gmind_mission::telemetry::LogSink::spawn(&log_path, "gmind-test").unwrap();
            let mut game = asteroid(1_225.0);
            game.gone = vec![([0.0; 3], 1_000.0)];
            game.loose.push(("stray-1".to_owned(), 1.0, add(game.position, [0.0, 400.0, 0.0])));
            let opts = RunOptions { log: Some(sink.clone()), ..RunOptions::default() };
            let err = harvest(&mut game, &opts, 2, 35).await.unwrap_err();
            let msg = format!("{err:#}");
            assert!(msg.contains("1 place(s) with nothing left to cut (1 never_hit)"), "{msg}");
            assert!(!msg.contains("cut_empty"), "stray piece without beam hit must not be cut_empty: {msg}");

            sink.flush();
            let cycles = read_cycles(&log_path);
            assert!(!cycles.is_empty(), "expected mining_cycle log entry");
            assert_eq!(cycles[0]["rock_state"], json!("never_hit"), "{cycles:?}");
            assert_eq!(cycles[0]["beam_hit"], json!(false), "{cycles:?}");
            assert_eq!(cycles[0]["pieces_taken"], json!(1), "{cycles:?}");
        }

        // 5. Target rock at 0 solid beside an active fragment: cuts with used_up=false must log
        //    rock_state="active" (never "cut_empty"), and when the fragment later runs dry the
        //    rock is counted once (not twice).
        {
            let dir = tempfile::tempdir().unwrap();
            let log_path = dir.path().join("fragment_active.ndjson");
            let sink = gmind_mission::telemetry::LogSink::spawn(&log_path, "gmind-test").unwrap();
            let mut game = asteroid(1_225.0);
            game.rock_solid.insert("rock-1".into(), 0);
            game.rock_solid.insert("frag-1".into(), 500);
            game.fragment_zones.push(([0.0; 3], 600.0, "frag-1".into()));
            let opts = RunOptions { log: Some(sink.clone()), ..RunOptions::default() };
            let out = harvest(&mut game, &opts, 2, 10).await.unwrap();
            assert_eq!(out["cuts"], json!(2), "{out}");

            sink.flush();
            let cycles = read_cycles(&log_path);
            assert_eq!(cycles.len(), 2, "{cycles:?}");
            for c in &cycles {
                assert_eq!(c["used_up"], json!(false), "{c:?}");
                assert_eq!(
                    c["rock_state"],
                    json!("active"),
                    "active fragment cut with used_up=false must not log cut_empty: {c:?}"
                );
            }
        }

        // 6. Unanalyzed full rock: get_rock_analysis returns {solid: 0, analyzed: 0, dwell_s: 0.0,
        //    snr: 0.0, analyzed_share: 0.0, materials: []}. Beam must hold on target and cut ore
        //    normally instead of treating the rock as an empty leftover or reporting already_empty.
        {
            let dir = tempfile::tempdir().unwrap();
            let log_path = dir.path().join("unanalyzed_rock.ndjson");
            let sink = gmind_mission::telemetry::LogSink::spawn(&log_path, "gmind-test").unwrap();
            let mut game = asteroid(1_225.0);
            game.unanalyzed_rocks.insert("rock-1".into());
            let opts = RunOptions { log: Some(sink.clone()), ..RunOptions::default() };
            let out = harvest(&mut game, &opts, 1, 20).await.unwrap();
            assert_eq!(out["cuts"], json!(1), "{out}");
            assert!(
                out["pieces_taken"].as_u64().unwrap_or(0) >= 1,
                "unanalyzed full rock must yield ore instead of sweeping aims as already_empty: {out}"
            );

            sink.flush();
            let cycles = read_cycles(&log_path);
            assert_eq!(cycles.len(), 1, "{cycles:?}");
            assert_eq!(cycles[0]["beam_hit"], json!(true), "{cycles:?}");
            assert_eq!(cycles[0]["beam_moves"], json!(0), "{cycles:?}");
            assert_eq!(cycles[0]["rock_state"], json!("active"), "{cycles:?}");
            assert!(cycles[0]["initial_solid"].is_null(), "{cycles:?}");
            assert!(cycles[0]["final_solid"].is_null(), "{cycles:?}");
        }

        // 6. Cut blocked before any laser lights (lasers_fired=0, used_up=false): mining_cycle
        //    logs rock_state=null (not "never_hit") and does not count the rock as used_up.
        {
            let dir = tempfile::tempdir().unwrap();
            let log_path = dir.path().join("blocked_no_beam.ndjson");
            let sink = gmind_mission::telemetry::LogSink::spawn(&log_path, "gmind-test").unwrap();
            let mut game = asteroid(1_225.0);
            // Ship parked directly on the beam line between [500_000, 0, 0] and rock [502_000, 0, 0].
            game.players = vec![("Blocker", [501_000.0, 0.0, 0.0], [0.0; 3])];
            let opts = RunOptions { log: Some(sink.clone()), ..RunOptions::default() };
            let err = harvest(&mut game, &opts, 1, 15).await.unwrap_err();
            let msg = format!("{err:#}");
            assert!(!msg.contains("never_hit"), "blocked cut with 0 lasers_fired must not report never_hit: {msg}");
            assert!(!msg.contains("place(s) with nothing left to cut"), "{msg}");

            sink.flush();
            let cycles = read_cycles(&log_path);
            assert!(!cycles.is_empty(), "expected mining_cycle log entry");
            assert_eq!(cycles[0]["lasers_fired"], json!(0), "{cycles:?}");
            assert_eq!(cycles[0]["rock_state"], Value::Null, "{cycles:?}");
        }
    }

    #[test]
    fn a_kept_point_is_the_same_for_every_rock_of_an_asteroid() {
        let rock = Rock { system: 1, centre: CENTRE, radius_m: 210.0 };
        let part = Rock { centre: add(CENTRE, [0.0, 72.0, 0.0]), radius_m: 200.0, ..rock };
        let faces = Faces::default();
        assert_eq!(faces.of(&rock), [0.0; 3], "not cut yet");
        faces.keep(part, add(CENTRE, [0.0, 90.0, 5.0]));
        faces.keep(rock, add(CENTRE, [0.0, 90.0, 30.0]));
        assert_eq!(faces.of(&rock), [0.0, 90.0, 30.0]);
        assert_eq!(faces.of(&part), [0.0, 18.0, 30.0]);
        let beside = Rock { centre: add(CENTRE, [0.0, 250.0, 0.0]), ..rock };
        let elsewhere = Rock { system: 2, ..rock };
        assert_eq!((faces.of(&beside), faces.of(&elsewhere)), ([0.0; 3], [0.0; 3]));
    }

    #[test]
    fn aims_find_all_that_is_left_of_a_rock_from_a_third_of_its_width_on() {
        let rock = Rock { system: 1, centre: CENTRE, radius_m: RADIUS_M };
        let left_m = RADIUS_M / 3.0;
        for sight in [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.6, 0.0, 0.8]] {
            let ship = sub(CENTRE, scale(sight, 1_505.0));
            let side = normalize(cross(sight, [0.3, 0.5, -0.4])).unwrap();
            let up = cross(side, sight);
            let across = |x: f64, y: f64| add(scale(side, x), scale(up, y));
            for face in [across(0.0, 0.0), across(280.0, 0.0), across(-150.0, 240.0)] {
                let mut aims = rock.aims_around(face, ship);
                assert!((norm(sub(aims[0], face)) - 25.0).abs() < 0.1 || norm(aims[0]) < RADIUS_M);
                assert!(aims.len() < 50, "{} aims", aims.len());
                assert!(aims.iter().all(|aim| norm(*aim) <= RADIUS_M && dot(*aim, sight).abs() < 1e-6));
                aims.push(face);
                for step in 0..2_500 {
                    let (x, y) = (f64::from(step % 50) - 24.5, f64::from(step / 50) - 24.5);
                    let left = across(x * 9.0, y * 9.0);
                    let found = aims.iter().any(|aim| norm(sub(*aim, left)) < left_m);
                    assert!(found || norm(left) > RADIUS_M - left_m, "missed {left:?} from {face:?}");
                }
            }
        }
        let small = Rock { radius_m: 20.0, ..rock };
        assert!(small.aims_around([0.0; 3], [0.0; 3]).is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn a_beam_that_slips_off_a_small_rock_gets_time_to_come_back() {
        for (beam_misses_s, seconds) in [
            ((f64::INFINITY, f64::INFINITY), 35.0..35.4),
            ((10.0, 13.1), 38.1..39.0),
            ((10.0, f64::INFINITY), 13.5..15.0),
        ] {
            let mut game = asteroid(920.0);
            (game.rock, game.parts) = (Some((CENTRE, 20.0)), Vec::new());
            game.beam_misses_s = beam_misses_s;
            let out = harvest(&mut game, &RunOptions::default(), 1, 35).await;
            assert_eq!(game.cuts_s.len(), 1, "{out:?}");
            assert!(game.aims.is_empty(), "{:?}", game.aims);
            let cut_s = game.cuts_s[0];
            assert!(seconds.contains(&cut_s), "beam off at {beam_misses_s:?}: cut of {cut_s:.1} s");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_beam_that_ends_on_something_else_is_not_on_the_rock() {
        for wall_m in [200.0, 4_000.0] {
            let mut game = asteroid(1_225.0);
            (game.gone, game.wall_m) = (vec![([0.0; 3], 12.0)], Some(wall_m));
            harvest(&mut game, &RunOptions::default(), 1, 35).await.unwrap();
            assert_eq!(game.aims.len(), 1, "wall at {wall_m} m");
            assert!((34.0..36.0).contains(&game.on_rock_s), "{} s on rock", game.on_rock_s);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn the_laser_fires_again_once_it_has_cooled() {
        let mut game = asteroid(1_225.0);
        // Too short for a piece to break off, so nothing happens between the cuts.
        let _ = harvest(&mut game, &RunOptions::default(), 2, 3).await;
        assert_eq!((game.cuts_s.len(), game.fired_hot), (2, 0));
        let idle_s = game.time_s - game.cuts_s.iter().sum::<f64>();
        assert!((2.3..5.0).contains(&idle_s), "{idle_s:.1} s without the beam");
    }

    #[tokio::test(start_paused = true)]
    async fn the_beam_does_not_swing_near_another_ship() {
        let beside = add(CENTRE, [0.0, 420.0, 0.0]);
        let limits = SafetyLimits { parked_ok: true, parked_ok_limit: Some(12), ..SafetyLimits::default() };
        let opts = RunOptions { limits, ..RunOptions::default() };
        for name in ["Bystander", "Silphid"] {
            let mut game = asteroid(2_600.0);
            let ships = if name == "Silphid" { &mut game.raiders } else { &mut game.players };
            ships.push((name, beside, [0.0; 3]));
            (game.parts, game.gone) = (vec![], vec![([0.0; 3], 1_000.0)]);
            let ship = game.position;
            // There may be rock left on that side.
            let err = format!("{:#}", harvest(&mut game, &opts, 1, 35).await.unwrap_err());
            assert!(err.contains(&format!("1 left out, the last because {name} is ")), "{err}");
            assert!(err.contains(" m from the line of the beam"), "{err}");
            assert!(!err.contains("nothing left to cut"), "{err}");
            let ball = || name.to_owned();
            let bystander = NearbyPlayer { ball_id: ball(), name: ball(), pos: beside, radius_m: 30.0, speed_mps: 0.0 };
            let mut from = CENTRE;
            for (_, aim) in &game.aims {
                let to = add(CENTRE, *aim);
                let swept_from = (name == "Bystander").then_some(from);
                let beam = check_beam_corridor(ship, to, swept_from, std::slice::from_ref(&bystander));
                assert!(beam.clear, "{}", beam.reason);
                from = to;
            }
            assert!((15..38).contains(&game.aims.len()), "{} of 39 aims", game.aims.len());
            // The ship is looked after as often as in flight, and not at each of them.
            let (looks, time_s) = (game.calls["list_ships"], game.time_s);
            assert!((0.4..0.7).contains(&(looks as f64 / time_s)), "{looks} looks in {time_s:.0} s");
        }
    }

    /// How long a harvest of one cut takes with nobody around.
    async fn alone_s() -> f64 {
        let mut game = asteroid(1_225.0);
        harvest(&mut game, &RunOptions::default(), 1, 35).await.unwrap();
        game.time_s
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_that_crosses_its_line_interrupts_the_beam() {
        // It is within 280 m of the line from 12.4 to 23.6 s after the start.
        let crossing = ([500_900.0, 900.0, 0.0], [0.0, -50.0, 0.0]);
        let alone_s = alone_s().await;
        for name in ["Silphid", "Mate"] {
            let mut game = asteroid(1_225.0);
            let ships = if name == "Silphid" { &mut game.raiders } else { &mut game.players };
            ships.push((name, crossing.0, crossing.1));
            game.tribe = Some(vec!["Mate"]);
            let out = harvest(&mut game, &RunOptions::default(), 1, 35).await.unwrap();
            assert_eq!((&out["cuts"], game.cut_at.len(), game.aims.len()), (&json!(1), 2, 0), "{name}");
            assert!(game.beam_spared_m > 130.0, "{name} was {:.0} m from the beam", game.beam_spared_m);
            // It gets as long on the rock as without the ship, and waits hardly longer than for it
            // (up to one full 10 s live-pickup reel can finish during the 11.2 s crossing pause).
            assert!((34.0..36.0).contains(&game.on_rock_s), "{name}: {} s on rock", game.on_rock_s);
            assert!((12.0..14.8).contains(&game.cuts_s[0]), "{name}: {:?}", game.cuts_s);
            let waited_s = game.time_s - alone_s;
            assert!((1.0..16.0).contains(&waited_s), "{name}: {waited_s:.1} s");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn the_beam_looks_on_for_rock_once_a_ship_has_crossed_its_line() {
        // A ring is left of the rock, which the beam finds after some 11 s. The ship crosses from 5 to 16 s.
        let mut game = asteroid(1_225.0);
        game.gone = vec![([0.0; 3], 200.0)];
        game.raiders = vec![("Silphid", [500_750.0, 530.0, 0.0], [0.0, -50.0, 0.0])];
        let out = harvest(&mut game, &RunOptions::default(), 1, 35).await.unwrap();
        assert_eq!((&out["cuts"], game.cut_at.len()), (&json!(1), 2));
        assert!(game.beam_spared_m > 130.0, "{:.0} m from the beam", game.beam_spared_m);
        assert!((34.0..36.0).contains(&game.on_rock_s), "{} s on rock", game.on_rock_s);
    }

    #[tokio::test(start_paused = true)]
    async fn a_rock_is_left_out_when_a_ship_stays_near_the_line_to_it() {
        let alone_s = alone_s().await;
        // In front of the rock, behind it where the beam ends that is through it, and beside the line or behind the ship.
        for (place, stays) in [
            ([500_900.0, 200.0, 0.0], true),
            ([490_000.0, -200.0, 0.0], true),
            ([500_900.0, 300.0, 0.0], false),
            ([485_000.0, 0.0, 0.0], false),
            ([501_800.0, 0.0, 0.0], false),
        ] {
            let field = |others: Vec<(&'static str, Vec3, f64)>| {
                let mut game = asteroid(1_225.0);
                (game.parts, game.others, game.raiders) = (vec![], others, vec![("Silphid", place, [0.0; 3])]);
                game
            };
            let mut game = field(vec![("rock-2", [501_505.0, 2_300.0, 0.0], 300.0)]);
            let out = harvest(&mut game, &RunOptions::default(), 1, 35).await.unwrap();
            assert_eq!(out["cuts"], 1, "{place:?}");
            let cut: Vec<&str> = game.cut_at.iter().map(|(id, _)| &id[..]).collect();
            assert_eq!(cut, [if stays { "rock-2" } else { "rock-1" }], "{place:?}");
            assert_eq!(game.time_s > alone_s + 29.0, stays, "{place:?}: {:.1} s", game.time_s);
            if stays {
                let err = harvest(&mut field(vec![]), &RunOptions::default(), 1, 35).await.unwrap_err();
                let why = "; 1 left out, the last because Silphid is 200 m from the line of the beam; ";
                assert!(format!("{err:#}").contains(why), "{err:#}");
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn the_ship_gets_away_from_an_attack_while_the_beam_waits_for_a_ship() {
        let mut game = asteroid(1_225.0);
        game.fit_cast_gear();
        (game.raiders, game.hits) = (vec![("Silphid", [500_900.0, 200.0, 0.0], [0.0; 3])], vec![(5.0, 30.0)]);
        game.later = vec![(5.0, |game| {
            game.raiders.extend(vec![("Wright", [500_900.0, 2_000.0, 0.0], [0.0; 3]); 2]);
            game.ship.hull_damage = 1_950.0;
        })];
        let opts = RunOptions { signals: Some(game.signals.clone()), ..RunOptions::default() };
        let cuts = r#"[{"do": "harvest", "kind": "Silicate", "yields": {"Silicate Ore": 1}, "stock": 1000}]"#;
        let cuts = gmind_mission::step::parse_mission_str(cuts).unwrap();
        let err = Box::pin(gmind_mission::runner::run_mission(&mut game, &cuts, &opts)).await.unwrap_err();
        assert!(format!("{err:#}").contains("displaced by escape Hit"), "{err:#}");
        assert_eq!((game.casts.len(), game.cut_at.len()), (1, 0));
        assert!(game.set_out_s < 12.0, "{:.1} s", game.set_out_s);
    }

    #[tokio::test(start_paused = true)]
    async fn without_the_place_of_the_rock_every_ship_nearby_is_in_the_way() {
        let near = Some("the game does not say where the rock is, and Silphid is near");
        for (away_m, near) in [(4_900.0, near), (5_100.0, None)] {
            let mut game = asteroid(1_225.0);
            game.raiders = vec![("Silphid", add(game.position, [away_m, 0.0, 0.0]), [0.0; 3])];
            let snap = read_safety_snapshot(&mut game, &SafetyLimits::default()).await.unwrap();
            assert_eq!(near_the_beam(&mut game, &snap, None).await.as_deref(), near);
        }
    }
}

mod bursts_tests {
    use gmind_mission::exec::ExecContext;
    use gmind_mission::exec::bursts::TURNED_RAD;
    use anyhow::Result;
    use ghost_world::shapes::{Vec3, add, cross, dot, norm, normalize, scale, sub};
    use gmind_client::{GhostClient, MockClient};
    use gmind_mission::resolve::parse_vec3;
    use gmind_mission::safety::{SafetyLimits, SafetySnapshot, read_safety_snapshot};
    use gmind_mission::step::{MissionStep, Step, parse_mission_str};
    use serde_json::{Value, json};
    use std::collections::HashSet;
    use std::sync::Arc;
    use std::time::Duration;
    use gmind_mission::exec::bursts::*;
    use gmind_testgame::leap_game::LeapGame;
    use gmind_mission::runner::{RunOptions, execute_step};
    use gmind_mission::telemetry::LogSink;

    /// Takes the step with these fields in `game`. Returns how it ended and the bursts that it logged.
    async fn bursts(game: &mut LeapGame, fields: Value) -> (Result<Value>, Vec<Value>) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("watch.ndjson");
        let sink = LogSink::spawn(&path, "gmind-test").unwrap();
        let mut step = json!({"do": "leap_bursts"});
        step.as_object_mut().unwrap().extend(fields.as_object().unwrap().clone());
        let step = serde_json::from_value(step).unwrap();
        let options = RunOptions { log: Some(sink.clone()), ..RunOptions::default() };
        let out = execute_step(game, &step, 0.0, &options).await;
        sink.flush();
        let log = std::fs::read_to_string(&path).unwrap();
        let lines = log.lines().map(|line| serde_json::from_str::<Value>(line).unwrap());
        (out, lines.filter(|line| line["name"] == "leap_burst").map(|line| line["payload"].clone()).collect())
    }

    /// When the order `command` of `burst` was sent and answered.
    fn order(burst: &Value, command: &str) -> (f64, f64) {
        let mut orders = burst["orders"].as_array().unwrap().iter();
        let order = orders.find(|order| order["command"] == command).unwrap();
        (order["sent_ms"].as_f64().unwrap(), order["answered_ms"].as_f64().unwrap())
    }

    /// The highest speed that the readings of `burst` show.
    fn top_speed(burst: &Value) -> f64 {
        let readings = burst["readings"].as_array().unwrap().iter();
        readings.filter_map(|reading| parse_vec3(&reading[2])).map(norm).fold(0.0, f64::max)
    }

    #[tokio::test(start_paused = true)]
    async fn the_step_flies_each_burst_at_each_throttle_from_rest_and_logs_the_orders_and_readings() {
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        let fields = json!({"bursts_s": [0.25, 1.0], "repeats": 1, "throttles": [1.0, 0.0]});
        let (out, logged) = bursts(&mut game, fields).await;
        assert_eq!(out.unwrap()["ended"], "all bursts flown");
        let kinds: Vec<_> = logged.iter().map(|burst| (burst["throttle"].as_f64(), burst["burst_s"].as_f64())).collect();
        let flown = [(1.0, 0.25), (1.0, 1.0), (0.0, 0.25), (0.0, 1.0)].map(|(throttle, burst_s)| (Some(throttle), Some(burst_s)));
        assert_eq!(kinds, flown);
        assert_eq!(game.engaged.len(), 4);
        for burst in &logged {
            let (engaged, released) = (order(burst, "activate_module").1, order(burst, "deactivate_module").0);
            let held_s = (released - engaged) / 1_000.0;
            assert!((held_s - burst["burst_s"].as_f64().unwrap()).abs() < 0.02, "held {held_s} s: {burst}");
            // The readings come as often as the game allows, but for the orders between them, from the turn to well past
            // the release.
            let orders = burst["orders"].as_array().unwrap().iter();
            let slowest_ms = orders.map(|order| order["answered_ms"].as_f64().unwrap() - order["sent_ms"].as_f64().unwrap());
            let slowest_ms = slowest_ms.fold(0.0, f64::max);
            let readings = burst["readings"].as_array().unwrap();
            let times: Vec<f64> = readings.iter().map(|reading| reading[0].as_f64().unwrap()).collect();
            assert!(times.windows(2).all(|pair| pair[1] - pair[0] <= 51.0 + slowest_ms), "{times:?}");
            assert!(times[0] < engaged && *times.last().unwrap() > released + 2_900.0, "{times:?}");
            // The nose has turned toward home's side, and still turns, when the Leap engages.
            let (nose, way) = (parse_vec3(&burst["nose"]).unwrap(), parse_vec3(&burst["turns_to"]).unwrap());
            let noses = readings.iter().filter(|reading| reading[0].as_f64().unwrap() < engaged);
            let noses: Vec<Vec3> = noses.filter_map(|reading| parse_vec3(&reading[3])).collect();
            let [.., before, last] = noses[..] else { panic!("{noses:?}") };
            assert!(dot(sub(last, nose), way) > 0.0 && dot(last, nose) < TURNED_RAD.cos(), "{noses:?}");
            assert!(norm(sub(last, before)) > 0.01, "{noses:?}");
        }
        // The yaw key turns the nose to the left in the test game's axes, so the step finds the other way where home is
        // to the right.
        let yaws: Vec<_> = logged.iter().map(|burst| burst["yaw"].as_f64().unwrap()).collect();
        assert!(yaws.contains(&1.0) && yaws.contains(&-1.0), "{yaws:?}");
        assert_eq!(game.yaw, 0.0, "the step leaves the yaw key up");
        assert!(top_speed(&logged[1]) > top_speed(&logged[0]), "{} {}", top_speed(&logged[1]), top_speed(&logged[0]));
        // Each burst turns the nose to the side that points home, so that the ship stays near where it started.
        assert!(norm(sub(game.position, [500_000.0, 0.0, 0.0])) < 30_000.0, "{:?}", game.position);
    }

    #[tokio::test(start_paused = true)]
    async fn the_step_flies_no_burst_while_a_stranger_is_near() {
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.players = vec![("Stranger", [500_000.0, 0.0, 20_000.0], [0.0; 3])];
        let (out, logged) = bursts(&mut game, json!({})).await;
        let out = out.unwrap();
        assert!(out["ended"].as_str().unwrap().ends_with("within 30 km"), "{out}");
        assert!(logged.is_empty() && game.engaged.is_empty());
    }
}

mod creche_tests {
    use gmind_client::GameError;
    use gmind_mission::exec::ExecContext;
    use gmind_mission::exec::fit::{LEAP_BOOSTER as BOOSTER, LEAP_TWIN_BOOSTER as TWIN_BOOSTER};
    use gmind_mission::overlay::{CrechePlan, HullBox};
    use gmind_mission::step::{ExteriorSpot, InteriorSpot, ModuleTarget};
    use std::collections::BTreeSet;
    use std::time::UNIX_EPOCH;
    use anyhow::Result;
    use ghost_world::shapes::{Vec3, add, cross, dot, norm, normalize, scale, sub};
    use gmind_client::{GhostClient, MockClient};
    use gmind_mission::resolve::parse_vec3;
    use gmind_mission::safety::{SafetyLimits, SafetySnapshot, read_safety_snapshot};
    use gmind_mission::step::{MissionStep, Step};
    use serde_json::{Value, json};
    use std::collections::HashSet;
    use std::path::PathBuf;
    use std::time::Duration;
    use gmind_mission::exec::creche::*;
    use gmind_testgame::creche_game::{CrecheGame, Dock, Find, Outfit};
    use gmind_testgame::leap_game::{LeapGame, heard, listen};
    use gmind_mission::overlay::LocalOverlay;
    use gmind_mission::runner::{RunOptions, run_mission};
    use gmind_mission::step::parse_mission_str;
    use gmind_mission::telemetry::LogSink;
    use std::collections::BTreeMap;
    use std::sync::Arc;

    const WAY_IN: [Vec3; 2] = [[0.0, 0.0, 800.0], [2_500.0, 0.0, 800.0]];
    const WAY_OUT: [Vec3; 3] = [[2_500.0, -300.0, 800.0], [2_500.0, -1_200.0, 800.0], [15_000.0, -1_200.0, 800.0]];
    const HULL: [(usize, Vec3); 3] =
        [(2, [0.0, 0.0, 0.0]), (5, [1_200.0, 0.0, 0.0]), (9, [300.0, 900.0, 200.0])];
    const BAY: Vec3 = [3_500.0, 0.0, 800.0];

    /// A place of the plan in the creche around the ship, which is turned and stands elsewhere.
    fn there([x, y, z]: Vec3) -> Vec3 {
        [500_000.0 + z, x, y]
    }

    /// The deck between the bay and the Fueling Docks, which only a shaft of the way out goes through.
    fn deck([_, _, from_y]: Vec3, [_, x, y]: Vec3) -> bool {
        (from_y > -500.0) != (y > -500.0) && (x - 2_500.0).abs() > 200.0
    }

    fn options() -> RunOptions {
        let plan = CrechePlan {
            hull: HULL.map(|(number, centre)| HullBox { number, centre }),
            way_in: WAY_IN.to_vec(),
            way_out: WAY_OUT.to_vec(),
        };
        let creches = BTreeMap::from([("Old Hull".into(), plan)]);
        RunOptions::by(LocalOverlay { creches, ..LocalOverlay::default() })
    }

    fn assembly(id: &'static str, owner: &'static str, at: Vec3, cargo: Vec<(&'static str, u64)>) -> Find {
        let outside = vec![("Thruster", "y-"), ("Thruster", "y-"), ("Capacitor", "up")];
        Find { id, owner, place: there(at), cargo, outside }
    }

    /// A new ship at the start of the way in, with fuel for the way to an Assembly.
    fn wakes_up(finds: Vec<Find>) -> CrecheGame {
        let dock = |id, place, lane, closes| Dock { id, place, lane, ready: [1, 1], closes, hold: Vec::new() };
        let mut docks: Vec<Dock> = finds.iter().map(|f| dock(f.id, f.place, "connect", |_| true)).collect();
        docks.push(dock("fuel-1", there([2_400.0, -1_000.0, 800.0]), "quay", |_| false));
        docks.push(dock("fuel-2", there([2_900.0, -1_000.0, 800.0]), "quay", |_| true));
        let mut ship = LeapGame::new(there([0.0; 3]), there(WAY_IN[0]), 0.0);
        (ship.fuel_kg, ship.wall) = (491.0, deck);
        let mut outfit = Outfit::new(finds);
        outfit.hull = (0..12).map(|n| there([40.0 * f64::from(n), 70.0, 10.0])).collect();
        for (number, place) in HULL {
            outfit.hull[number] = there(place);
        }
        outfit.fuel_docks = vec!["fuel-1", "fuel-2"];
        let mut game = CrecheGame::new(ship, docks).with_outfit(outfit);
        game.stops_in_reach = true;
        game
    }

    async fn exit(game: &mut CrecheGame, options: &RunOptions) -> Result<Value> {
        execute_creche_exit(game, true, false, false, true, &mut ExecContext::new(0.0, options)).await
    }

    /// Whether the ship has come to the end, where a beacon of 16 m can stand.
    fn is_out(game: &CrecheGame) -> bool {
        norm(sub(game.ship.position, there(WAY_OUT[2]))) <= 125.0
    }

    /// How many Thrusters, Leaps and boosters work.
    fn working(game: &CrecheGame) -> (usize, usize, usize) {
        let works = game.outfit.as_ref().unwrap().working(game.ship.time_s);
        let count = |kind: &str| works.iter().filter(|module| module.0 == kind).count();
        (count("Thruster"), count(LEAP), count(BOOSTER))
    }

    #[tokio::test(start_paused = true)]
    async fn a_new_ship_finds_an_assembly_and_leaves_with_a_leap_and_fuel() {
        let mut game = wakes_up(vec![
            assembly("somebody", "Unknown", [2_600.0, 0.0, 800.0], vec![]),
            assembly("keeper", "Keeper", BAY, vec![("Leap Booster", 2), ("Leap", 1)]),
        ]);
        let out = exit(&mut game, &options()).await.unwrap();
        assert_eq!(out, json!({"boosters": 2, "fuel": {"fuel": 982.0, "fuel_capacity": 1_498.0}}));
        assert!(is_out(&game), "ended {:?}", game.ship.position);

        let flown: Vec<Vec3> = game.ship.flown_from.iter().map(|leg| leg.1).collect();
        for point in WAY_IN.iter().chain(&WAY_OUT[..2]) {
            let off_m = flown.iter().map(|at| norm(sub(*at, there(*point)))).fold(f64::MAX, f64::min);
            assert!(off_m <= 18.0, "turned {off_m} m from {point:?}");
        }
        assert_eq!(flown.len(), 16, "{flown:.0?}");
        assert_eq!(working(&game), (2, 1, 2));
        let outfit = game.outfit.unwrap();
        assert_eq!((outfit.merged, outfit.sides_tried.join(" ")), (vec!["keeper"], "y- y-".into()));
    }

    #[tokio::test(start_paused = true)]
    async fn a_second_run_undocks_and_flies_the_rest_of_the_way() {
        let mut game = wakes_up(vec![assembly("keeper", "Keeper", BAY, vec![])]);
        let outfit = game.outfit.as_mut().unwrap();
        for (kind, side) in [("Thruster", "y-"), (LEAP, ""), (BOOSTER, "y-"), (BOOSTER, "y-")] {
            outfit.fit(kind, side, 0.0, 0.0);
        }
        (game.ship.position, game.ship.fuel_kg) = (there([2_900.0, -900.0, 800.0]), 982.0);
        game.call("dock", json!({"ball_id": "fuel-2"})).await.unwrap();
        game.ship.pass(25.0).await;
        assert_eq!(game.call("get_dock_status", json!({})).await.unwrap()["docked"], true);
        exit(&mut game, &options()).await.unwrap();
        assert!(is_out(&game) && !game.is_docked());
        // By the foot of the shaft, which is nearest.
        assert_eq!((game.ship.flown_from.len(), game.asked.len()), (2, 1));
        assert!(game.outfit.unwrap().merged.is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_joins_the_way_where_it_can() {
        let options = options();
        let ways = Ways { out: WAY_OUT.map(there).to_vec(), ..Ways::default() };
        for (from, flights) in [
            // In the bay, above the end of the way, which is the nearest point but below the deck.
            ([14_000.0, 0.0, 800.0], 4),
            ([3_000.0, 0.0, 800.0], 3),
            // On its way down the shaft, and out of it.
            ([2_540.0, -400.0, 800.0], 2),
            (WAY_OUT[1], 1),
            ([4_000.0, -1_200.0, 840.0], 1),
        ] {
            let mut game = wakes_up(Vec::new());
            game.ship.position = there(from);
            let mut way = Way::new(&ways.out, &ways);
            while way.go_on(&mut game, &mut ExecContext::new(0.0, &options)).await.unwrap() {}
            assert!(is_out(&game) && !game.ship.goes_around, "from {from:?}");
            assert_eq!(game.ship.flown_from.len(), flights, "from {from:?}");
        }
        // Between walls on all sides it tries every point, and then lets the game steer.
        let mut game = wakes_up(Vec::new());
        game.ship.wall = |from, to| from != to;
        let mut ctx = ExecContext::new(0.0, &options);
        let failed = Way::new(&ways.out, &ways).go_on(&mut game, &mut ctx).await.unwrap_err();
        assert_eq!(failed.to_string(), "the flight ended short: blocked: something is in the way");
        assert_eq!((game.ship.flown_from.len(), game.ship.goes_around), (4, true));
    }

    #[tokio::test(start_paused = true)]
    async fn what_the_first_assembly_lacks_comes_from_containers_and_the_next_one() {
        let container = |id, at, cargo| Find { id, owner: "Unknown", place: there(at), cargo, outside: vec![] };
        for (in_container, merged) in [(vec![(LEAP, 1), (BOOSTER, 3)], 1), (vec![("Docking Clamp", 1)], 2)] {
            let mut game = wakes_up(vec![
                assembly("first", "Keeper", BAY, vec![]),
                assembly("second", "Keeper", [4_500.0, 0.0, 800.0], vec![(LEAP, 2), (BOOSTER, 1)]),
                container("box", [1_000.0, 300.0, 800.0], in_container),
            ]);
            exit(&mut game, &options()).await.unwrap();
            assert!(is_out(&game));
            assert_eq!(working(&game), (2 * merged, 1, 3 - merged));
            let outfit = game.outfit.unwrap();
            assert_eq!((outfit.merged.len(), outfit.looted), (merged, vec!["box"]));
        }
        // Default creche_exit leaves under sublight when no Assembly brings a Leap.
        let mut game = wakes_up(vec![assembly("first", "Keeper", BAY, vec![])]);
        let sublight = exit(&mut game, &options()).await.unwrap();
        assert!(is_out(&game), "expected sublight exit, ended {:?}", game.ship.position);
        assert_eq!(sublight["sublight_exit"], json!(true));
        assert_eq!(sublight["has_leap"], json!(false));
        assert!(
            sublight["outfit_note"]
                .as_str()
                .is_some_and(|s| s.contains("no Leap for the way out: tried 1 of the Keeper's Assemblies")),
            "{sublight}"
        );
        // With require_leap: true, it still refuses and instructs by hand.
        let mut strict_game = wakes_up(vec![assembly("first", "Keeper", BAY, vec![])]);
        let opts = options();
        let err = execute_creche_exit(&mut strict_game, true, true, false, true, &mut ExecContext::new(0.0, &opts))
            .await
            .unwrap_err()
            .to_string();
        assert_eq!(err, format!("no Leap for the way out: tried 1 of the Keeper's Assemblies. {BY_HAND}"));
    }

    #[tokio::test(start_paused = true)]
    async fn a_booster_goes_to_a_side_where_it_works() {
        for (aft, tried) in [("y-", "y- y-"), ("x+", "y- up down x- x+ x+")] {
            let mut keeper = assembly("keeper", "Keeper", BAY, vec![(LEAP, 1), (BOOSTER, 1)]);
            keeper.outside.push((BOOSTER, "up"));
            let mut game = wakes_up(vec![keeper]);
            game.outfit.as_mut().unwrap().aft = aft;
            exit(&mut game, &options()).await.unwrap();
            assert_eq!(working(&game), (2, 1, 2), "aft is {aft}");
            assert_eq!(game.outfit.unwrap().sides_tried.join(" "), tried);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn without_a_plan_the_ship_goes_by_what_the_tutorial_marks() {
        let mut other_hull = options();
        let creches = &mut Arc::make_mut(&mut other_hull.overlay).creches;
        creches.get_mut("Old Hull").unwrap().hull[1].centre[0] += 20.0;
        let blocked = "the flight ended short: blocked: something is in the way";
        let unknown = |why| format!("no way out is known: {why}, and no beacon is marked. Fly out by hand");
        let no_way = "no way through Old Hull is known";
        let other = "the hull of Old Hull is not the one that the known way is for";
        for (options, marked, clear_hull, fails) in [
            (RunOptions::default(), &WAY_OUT[..], false, None),
            (RunOptions::default(), &WAY_OUT[2..], false, Some(blocked.into())),
            // When no beacons are marked and hull boxes exist, derives an exit point outside the hull.
            (RunOptions::default(), &[], false, None),
            // When no beacons AND no hull boxes exist, falls back to the manual-exit refusal.
            (RunOptions::default(), &[], true, Some(unknown(no_way))),
            (other_hull, &[], true, Some(unknown(other))),
        ] {
            let mut game = wakes_up(vec![assembly("keeper", "Keeper", BAY, vec![(BOOSTER, 2), (LEAP, 1)])]);
            if clear_hull {
                game.outfit.as_mut().unwrap().hull.clear();
            }
            let mut beacons = vec![there(WAY_IN[1])];
            beacons.extend(marked.iter().copied().map(there));
            let ids = ["beacon-1", "beacon-2", "beacon-3", "beacon-4"][..beacons.len()].iter().rev();
            game.ship.others.extend(ids.zip(&beacons).map(|(id, place)| (*id, *place, 16.0)));
            game.outfit.as_mut().unwrap().beacons = beacons;
            let out = exit(&mut game, &options).await;
            assert_eq!(working(&game), (2, 1, 2));
            if !marked.is_empty() {
                assert_eq!(is_out(&game), fails.is_none(), "{out:?}");
            } else if fails.is_none() {
                // Derived exit point lies at least EXIT_CLEARANCE_M (2,000 m) outside the hull boxes.
                let dist_from_start = norm(sub(game.ship.position, there([0.0; 3])));
                assert!(dist_from_start >= 1_800.0, "expected outside hull, ended {:?}", game.ship.position);
            }
            assert_eq!(out.map_err(|err| err.to_string()).err(), fails);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn the_way_through_a_creche_that_ships_have_flown_needs_no_overlay() {
        let plan = known_way("Creche 01").unwrap();
        let (bay, open) = (*plan.way_in.last().unwrap(), *plan.way_out.last().unwrap());
        for (creches, assembly_at, end) in [
            (BTreeMap::new(), add(bay, [-400.0, 0.0, 0.0]), open),
            // The pilot's own way goes before it.
            (BTreeMap::from([("Creche 01".into(), Arc::unwrap_or_clone(options().overlay).creches.remove("Old Hull").unwrap())]), BAY, WAY_OUT[2]),
        ] {
            let mut game = wakes_up(vec![assembly("keeper", "Keeper", assembly_at, vec![(BOOSTER, 2), (LEAP, 1)])]);
            game.hull_type = "Creche 01";
            game.ship.fuel_kg = 982.0;
            let is_known = creches.is_empty();
            if is_known {
                game.ship.wall = |_, _| false;
                game.outfit.as_mut().unwrap().hull = vec![there([0.0; 3]); 360];
                for HullBox { number, centre } in &plan.hull {
                    game.outfit.as_mut().unwrap().hull[*number] = there(*centre);
                }
            }
            exit(&mut game, &RunOptions::by(LocalOverlay { creches, ..LocalOverlay::default() })).await.unwrap();
            let off_m = |point: Vec3, at: Vec3| norm(sub(at, there(point)));
            assert!(off_m(end, game.ship.position) <= 125.0, "ended {:?}", game.ship.position);
            let flown: Vec<Vec3> = game.ship.flown_from.iter().map(|leg| leg.1).collect();
            for point in plan.way_in.iter().chain(&plan.way_out[1..5]).filter(|_| is_known) {
                let nearest_m = flown.iter().map(|at| off_m(*point, *at)).fold(f64::MAX, f64::min);
                assert!(nearest_m <= 18.0, "turned {nearest_m} m from {point:?}");
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn whoever_watches_hears_how_far_the_ship_has_come() {
        heard();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("watch.ndjson");
        let log = LogSink::spawn(&path, "gmind-test").unwrap();
        let options = RunOptions { tell: Some(listen), log: Some(log.clone()), ..options() };
        let steps = parse_mission_str(r#"[{"do": "creche_exit"}]"#).unwrap();
        let finds = |cargo| vec![
            assembly("keeper", "Keeper", BAY, vec![]),
            Find { id: "box", owner: "Unknown", place: there([3_000.0, 200.0, 800.0]), cargo, outside: vec![] },
        ];
        let mut game = wakes_up(finds(vec![(LEAP, 1), (BOOSTER, 2)]));
        Box::pin(run_mission(&mut game, &steps, &options)).await.unwrap();
        assert_eq!(
            heard(),
            [
                "Starting creche exit.",
                "The way through this creche is known.",
                "Checking Keeper Assemblies and Cargo Containers for a drive kit.",
                "The ship has no Thruster yet, so it looks for Keeper Assembly 1 of 3.",
                "Flying to one of them.",
                "Docking with it.",
                "Docked with it.",
                "Merged: the ship has 3 Sections and 5 modules now. They need a minute or so to come online.",
                "The new modules are online (no Leap aboard yet).",
                "Looted a Cargo Container: Leap, Leap Booster.",
                "The Leap and 2 of its boosters are fitted.",
                "Flying to a Fueling Dock.",
                "The ship got no fuel there: the way in to the port ended: blocked.",
                "Flying to a Fueling Dock.",
                "The tank holds 982 of 1498 kg.",
                "Flying out.",
                "The ship is out of the creche.",
                "run: creche_exit is done.",
            ]
        );
        let logged = || {
            log.flush();
            let lines = std::fs::read_to_string(&path).unwrap();
            let lines = lines.lines().map(|line| serde_json::from_str::<Value>(line).unwrap());
            let of_step = lines.filter(|record| record["name"] == "creche_exit");
            of_step.map(|record| record["payload"].clone()).collect::<Vec<_>>()
        };
        let stages: Vec<_> = logged().iter().map(|record| record["stage"].clone()).collect();
        assert_eq!(
            stages,
            [
                "enter",
                "start",
                "outfit",
                "assembly",
                "way_in",
                "way_in",
                "assembly_found",
                "merge",
                "loot",
                "fitted",
                "fuel",
                "leave",
                "out",
            ]
        );

        let mut game = wakes_up(vec![assembly("keeper", "Keeper", BAY, vec![(BOOSTER, 2), (LEAP, 1)])]);
        game.outfit.as_mut().unwrap().fuel_docks.clear();
        Box::pin(run_mission(&mut game, &steps, &options)).await.unwrap();
        assert!(heard().ends_with(&[
            "No Fueling Dock is in sight.",
            "The tank holds 491 of 1498 kg.",
            "Flying out.",
            "The ship is out of the creche.",
            "run: creche_exit is done.",
        ].map(String::from)));
        let fuel = logged().into_iter().rfind(|record| record["stage"] == "fuel").unwrap();
        assert_eq!(fuel["detail"], json!({"fuel": 491.0, "fuel_capacity": 1_498.0, "refused": "no Fueling Dock in sight"}));

        // A dock that has the ship in its berth and gives nothing is the only one it tries, and without
        // `refuel` it flies to none.
        for (step, docks_tried) in [(r#"[{"do": "creche_exit"}]"#, 1), (r#"[{"do": "creche_exit", "refuel": false}]"#, 0)] {
            let mut game = wakes_up(vec![assembly("keeper", "Keeper", BAY, vec![(BOOSTER, 2), (LEAP, 1)])]);
            let outfit = game.outfit.as_mut().unwrap();
            (outfit.gives_no_fuel, outfit.fuel_docks) = (true, vec!["fuel-2", "fuel-1"]);
            Box::pin(run_mission(&mut game, &parse_mission_str(step).unwrap(), &options)).await.unwrap();
            let flights = heard().iter().filter(|line| *line == "Flying to a Fueling Dock.").count();
            assert_eq!((flights, is_out(&game)), (docks_tried, true), "{step}");
        }

        let strict_steps = parse_mission_str(r#"[{"do": "creche_exit", "require_leap": true}]"#).unwrap();
        let mut game = wakes_up(finds(vec![]));
        game.outfit.as_mut().unwrap().refusal = Some("These ports do not fit");
        let refused = Box::pin(run_mission(&mut game, &strict_steps, &options)).await.unwrap_err();
        let why = "no Thruster for the way out: tried 1 of the Keeper's Assemblies; These ports do not fit";
        assert!(refused.to_string().ends_with(&format!("{why}. {BY_HAND}")), "{refused}");
        let heard = heard();
        assert!(heard.contains(&"The ship did not merge with it: These ports do not fit.".into()), "{heard:#?}");
        let again = format!("run: this did not work and is tried again: {why}. {BY_HAND}");
        assert!(heard.contains(&again), "{heard:#?}");
    }

    #[tokio::test(start_paused = true)]
    async fn other_ships_in_the_creche_do_not_hold_up_a_ship_that_has_its_leap() {
        for is_fitted in [false, true] {
            let mut game = wakes_up(vec![assembly("keeper", "Keeper", BAY, vec![(BOOSTER, 2), (LEAP, 1)])]);
            for (kind, side) in [("Thruster", "y-"), (LEAP, ""), (BOOSTER, "y-"), (BOOSTER, "y-")] {
                if is_fitted {
                    game.outfit.as_mut().unwrap().fit(kind, side, 0.0, 0.0);
                }
            }
            let near = if is_fitted { [500.0, 0.0, 0.0] } else { [3_000.0, -700.0, 800.0] };
            game.ship.players = vec![("Newcomer", there(near), [0.0; 3])];
            let steps = parse_mission_str(r#"[{"do": "creche_exit"}]"#).unwrap();
            Box::pin(run_mission(&mut game, &steps, &options())).await.unwrap();
            assert!(is_out(&game), "{is_fitted}");
        }
    }

    #[tokio::test]
    async fn find_ways_treats_outside_wreckage_as_already_out_of_creche() {
        let mut client = gmind_client::MockClient::new();
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "ball_id": "self", "position": [0.0, 0.0, 0.0], "speed": 0.0}),
        );
        client.set_default("get_temperature", json!({"external": 2.7, "internal": 280.0, "overheat_at": 500.0}));
        client.set_default("get_shell_status", json!({"shell_points": 0.0, "shell_points_cap": 100.0}));
        client.set_default("get_vitals", json!({"hull_hp": 1000.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 800.0}));
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default(
            "list_collision_objects",
            json!({
                "objects": [
                    {"ball_id": "10", "type_name": "Dungeon Decor", "boxes": 0, "pieces": 2128, "gap": 0.0},
                    {"ball_id": "20", "type_name": "Salvageable Wreckage", "boxes": 9, "pieces": 253, "gap": 848.0}
                ]
            }),
        );
        client.set_default(
            "get_collision_shapes",
            json!({"objects": [{"ball_id": "20", "type_name": "Salvageable Wreckage", "boxes": []}]}),
        );
        let opts = options();
        let mut ctx = ExecContext::new(0.0, &opts);
        let ways = find_ways(&mut client, &mut ctx).await.unwrap();
        assert!(ways.unknown.is_none(), "outside wreckage should not set unknown: {:?}", ways.unknown);
        assert!(ways.out.is_empty());
        leave(&mut client, &ways, POINT_GAP_M, false, &mut ctx).await.unwrap();
    }

    #[tokio::test]
    async fn nearby_retries_list_nearby_with_scenery_skipped_and_overview_when_truncated() {
        let mut client = gmind_client::MockClient::new();
        // Call 1 (skip [2]): crowded by lights/asteroids -> truncated=true, no match.
        client.push_reply(
            "list_nearby",
            json!({
                "objects": [{"ball_id": "1", "type_name": "Creche Light", "distance": 120.0}],
                "truncated": true
            }),
        );
        // Call 2 (skip [2, 25, 54]): finds non-HUD object cleanly with truncated=false.
        client.push_reply(
            "list_nearby",
            json!({
                "objects": [{"ball_id": "9001", "type_name": "Mummified Corpse", "distance": 492_000.0}],
                "truncated": false
            }),
        );
        let found = nearby(&mut client, "Mummified Corpse", 600_000.0).await.unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0]["ball_id"], "9001");
        assert_eq!(
            client.history()[1].arguments["skip_category_ids"],
            json!([2, 25, 54])
        );

        // Also falls back to category_ids=[6] / list_overview for Assembly when still truncated.
        let mut client2 = gmind_client::MockClient::new();
        client2.push_reply("list_nearby", json!({"objects": [], "truncated": true}));
        client2.push_reply("list_nearby", json!({"objects": [], "truncated": true}));
        client2.push_reply(
            "list_nearby",
            json!({
                "objects": [{"ball_id": "9002", "type_name": "Assembly", "owner_name": "Keeper", "distance": 1_500.0}],
                "truncated": false
            }),
        );
        let found2 = nearby(&mut client2, "Assembly", 30_000.0).await.unwrap();
        assert_eq!(found2.len(), 1);
        assert_eq!(found2[0]["ball_id"], "9002");
        assert_eq!(client2.history()[2].arguments["category_ids"], json!([6]));
    }

    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn creche_exit_queries_detour_hook_before_flying_on_known_way() {
        let mut game = wakes_up(vec![assembly("keeper", "Keeper", BAY, vec![(BOOSTER, 2), (LEAP, 1)])]);
        game.ship.wall = |_, _| false;
        let first_way_in = there(WAY_IN[0]);
        let detour_wp = add(first_way_in, [0.0, 200.0, 0.0]);
        let dir = tempfile::tempdir().unwrap();
        let asked = dir.path().join("asked");
        let reply = serde_json::to_string(&gmind_mission::DetourReply::RockPath {
            waypoints: vec![detour_wp, first_way_in],
            turn_radii_m: None,
        })
        .unwrap();
        // Echo the first reply on query 1, then Clear on subsequent queries.
        let clear = serde_json::to_string(&gmind_mission::DetourReply::Clear).unwrap();
        let script = format!(
            "cd {} && cat >> asked && echo >> asked && if [ $(wc -l < asked) -eq 1 ]; then printf '%s\\n' '{}'; else printf '%s\\n' '{}'; fi",
            dir.path().display(),
            reply,
            clear
        );
        let hook = gmind_mission::WaypointDetourHook::from_command(
            vec!["sh".into(), "-c".into(), script],
            Duration::from_secs(5),
        );
        let opts = RunOptions {
            detour_hook: Some(hook),
            ..options()
        };
        let mut ctx = ExecContext::new(0.0, &opts);
        let ways = find_ways(&mut game, &mut ctx).await.unwrap();
        assert!(ways.unknown.is_none(), "expected known creche way");
        let mut way = Way::new(&ways.into, &ways);
        assert!(way.go_on(&mut game, &mut ctx).await.unwrap());
        let queries = std::fs::read_to_string(&asked).unwrap_or_default();
        assert!(
            !queries.trim().is_empty(),
            "detour hook must be queried before flying on a known creche way"
        );
        assert_eq!(
            game.ship.flown_from.len(),
            2,
            "expected exactly the 2 hook-planned legs (no prior blind fly_on leg), got {:?}",
            game.ship.flown_from
        );
        // Leg 0 flew to the hook's detour waypoint (so leg 1 starts there), and the ship ended at way_in[0].
        assert!(
            norm(sub(game.ship.flown_from[1].1, detour_wp)) <= 40.0,
            "leg 1 started at {:?} instead of detour waypoint {:?}",
            game.ship.flown_from[1].1,
            detour_wp
        );
        assert!(
            norm(sub(game.ship.position, first_way_in)) <= 125.0,
            "ship ended at {:?} instead of {:?}",
            game.ship.position,
            first_way_in
        );
    }

    #[tokio::test(start_paused = true)]
    async fn way_go_on_plans_to_end_in_one_flight_and_falls_back_to_checkpoints() {
        use std::sync::{Arc, Mutex};

        let pts = [
            there([0.0, 0.0, 800.0]),
            there([800.0, 450.0, 800.0]),
            there([1_600.0, 450.0, 800.0]),
            there([2_500.0, 0.0, 800.0]),
        ];
        let ways = Ways { into: pts.to_vec(), ..Ways::default() };
        let bypass_corner = there([1_250.0, 600.0, 800.0]);
        let end = pts[3];

        // `there([x, y, z])` maps to `[500_000 + z, x, y]`, so local x is index 1 and local y is index 2.
        // Place a real solid wall across x = 1_200 for y < 250 so any straight flight from start to end hits it.
        let hits_wall = |from: Vec3, to: Vec3| -> bool {
            let from_local = sub(from, there([0.0; 3]));
            let to_local = sub(to, there([0.0; 3]));
            let crosses_x = (from_local[1] <= 1_200.0 && to_local[1] >= 1_200.0)
                || (from_local[1] >= 1_200.0 && to_local[1] <= 1_200.0);
            crosses_x && from_local[2].min(to_local[2]) < 250.0
        };
        assert!(
            hits_wall(there([1_150.0, 0.0, 800.0]), there([1_250.0, 0.0, 800.0])),
            "wall must block the straight line between start and end"
        );

        // 1. With a planner that finds a route around the wall to the end of the way:
        //    one go_on flight, one planner query targeting pts[3], zero stops at pts[0..3],
        //    zero wall hits, arrives at pts[3].
        let mut game = wakes_up(vec![assembly("keeper", "Keeper", BAY, vec![])]);
        game.ship.wall = hits_wall;
        let queried: Arc<Mutex<Vec<Vec3>>> = Arc::new(Mutex::new(Vec::new()));
        let q_clone = Arc::clone(&queried);
        let hook = gmind_mission::WaypointDetourHook::in_process(move |q| {
            q_clone.lock().unwrap().push(q.to);
            Ok(gmind_mission::DetourReply::RockPath {
                waypoints: vec![bypass_corner, end],
                turn_radii_m: None,
            })
        });
        let opts = RunOptions { detour_hook: Some(hook), ..options() };
        let mut ctx = ExecContext::new(0.0, &opts);
        let mut way = Way::new(&ways.into, &ways);
        let mut go_on_calls = 0usize;
        while way.go_on(&mut game, &mut ctx).await.unwrap() {
            go_on_calls += 1;
        }
        assert_eq!(go_on_calls, 1, "expected a single planned flight across the whole way");
        let qs = queried.lock().unwrap().clone();
        assert_eq!(qs.len(), 1, "expected exactly 1 planner query to the end: {qs:?}");
        assert!(norm(sub(qs[0], end)) <= 1.0, "query targeted {:?} instead of end {:?}", qs[0], end);
        assert_eq!(game.ship.flown_from.len(), 2, "expected only [bypass_corner, end] legs");
        for mid in &pts[..3] {
            assert!(
                game.ship.flown_from.iter().all(|(_, start)| norm(sub(*start, *mid)) > 200.0),
                "ship must not stop at intermediate checkpoint {mid:?}: {:?}",
                game.ship.flown_from
            );
        }
        assert!(norm(sub(game.ship.position, end)) <= 125.0, "ended at {:?}", game.ship.position);

        // 2. When the planner returns Shut for the direct end query, Way::go_on falls back to
        //    the known checkpoints and still reaches the end cleanly without touching a wall.
        let mut fallback_game = wakes_up(vec![assembly("keeper", "Keeper", BAY, vec![])]);
        fallback_game.ship.wall = hits_wall;
        let fb_queried: Arc<Mutex<Vec<Vec3>>> = Arc::new(Mutex::new(Vec::new()));
        let fb_clone = Arc::clone(&fb_queried);
        let fb_hook = gmind_mission::WaypointDetourHook::in_process(move |q| {
            fb_clone.lock().unwrap().push(q.to);
            if norm(sub(q.to, end)) <= 1.0 && norm(sub(q.from, there([0.0; 3]))) < 200.0 {
                Ok(gmind_mission::DetourReply::Shut { reason: Some("blocked".into()) })
            } else {
                Ok(gmind_mission::DetourReply::RockPath {
                    waypoints: vec![q.to],
                    turn_radii_m: None,
                })
            }
        });
        let fb_opts = RunOptions { detour_hook: Some(fb_hook), ..options() };
        let mut fb_ctx = ExecContext::new(0.0, &fb_opts);
        let mut fb_way = Way::new(&ways.into, &ways);
        let mut fb_steps = 0usize;
        while fb_way.go_on(&mut fallback_game, &mut fb_ctx).await.unwrap() {
            fb_steps += 1;
        }
        assert_eq!(fb_steps, 4, "Shut direct plan must fall back to all 4 known checkpoints");
        assert!(norm(sub(fallback_game.ship.position, end)) <= 125.0);

        // 3. Without a planner (detour_hook: None), the known checkpoints are flown as before.
        let mut plain_game = wakes_up(vec![assembly("keeper", "Keeper", BAY, vec![])]);
        plain_game.ship.wall = hits_wall;
        let plain_opts = options();
        let mut plain_ctx = ExecContext::new(0.0, &plain_opts);
        let mut plain_way = Way::new(&ways.into, &ways);
        let mut plain_steps = 0usize;
        while plain_way.go_on(&mut plain_game, &mut plain_ctx).await.unwrap() {
            plain_steps += 1;
        }
        assert_eq!(plain_steps, 4, "without a planner all 4 checkpoints must be flown");
        assert_eq!(plain_game.ship.flown_from.len(), 4);
        assert!(norm(sub(plain_game.ship.position, end)) <= 125.0);

        // 4. Mid-flight NoWay / Unplanned fallback: when direct planning moves the ship partway
        //    along the way (past pts[2] to x = 2_000) and the replan answers Shut (NoWay),
        //    UnknownSite (Unplanned), or Clear (Unplanned), Way::go_on recomputes its fallback
        //    checkpoint from the ship's current position and continues forward to pts[3] instead
        //    of backtracking to pts[0].
        let straight_pts = [
            there([0.0, 0.0, 800.0]),
            there([800.0, 0.0, 800.0]),
            there([1_600.0, 0.0, 800.0]),
            there([2_500.0, 0.0, 800.0]),
        ];
        let straight_ways = Ways { into: straight_pts.to_vec(), ..Ways::default() };
        let mid_end = straight_pts[3];
        let mid_wall = |from: Vec3, to: Vec3| -> bool {
            let from_local = sub(from, there([0.0; 3]));
            let to_local = sub(to, there([0.0; 3]));
            let crosses = (from_local[1] <= 2_050.0 && to_local[1] >= 2_050.0)
                || (from_local[1] >= 2_050.0 && to_local[1] <= 2_050.0);
            crosses && from_local[2].min(to_local[2]) < 200.0
        };
        for (label, second_reply) in [
            ("Shut", gmind_mission::DetourReply::Shut { reason: Some("blocked".into()) }),
            ("UnknownSite", gmind_mission::DetourReply::UnknownSite),
            ("Clear", gmind_mission::DetourReply::Clear),
        ] {
            let mut mid_game = wakes_up(vec![assembly("keeper", "Keeper", BAY, vec![])]);
            mid_game.ship.wall = mid_wall;
            let mid_calls: Arc<Mutex<usize>> = Arc::new(Mutex::new(0));
            let mid_calls_c = Arc::clone(&mid_calls);
            let mid_queried: Arc<Mutex<Vec<Vec3>>> = Arc::new(Mutex::new(Vec::new()));
            let mid_queried_c = Arc::clone(&mid_queried);
            let mid_hook = gmind_mission::WaypointDetourHook::in_process(move |q| {
                let mut n = mid_calls_c.lock().unwrap();
                *n += 1;
                mid_queried_c.lock().unwrap().push(q.to);
                if *n == 1 {
                    // Direct plan takes the ship to x = 2_000, then into the wall at x = 2_050.
                    Ok(gmind_mission::DetourReply::RockPath {
                        waypoints: vec![there([2_000.0, 0.0, 800.0]), mid_end],
                        turn_radii_m: None,
                    })
                } else if *n == 2 {
                    // Retry of the direct plan returns Shut (NoWay), UnknownSite, or Clear after moving.
                    Ok(second_reply.clone())
                } else {
                    // Fallback checkpoint query routes cleanly around the wall at y = 400 before crossing x = 2_050.
                    Ok(gmind_mission::DetourReply::RockPath {
                        waypoints: vec![
                            there([1_900.0, 400.0, 800.0]),
                            there([2_250.0, 400.0, 800.0]),
                            q.to,
                        ],
                        turn_radii_m: None,
                    })
                }
            });
            let mid_opts = RunOptions { detour_hook: Some(mid_hook), ..options() };
            let mut mid_ctx = ExecContext::new(0.0, &mid_opts);
            let mut mid_way = Way::new(&straight_ways.into, &straight_ways);
            let mut mid_steps = 0usize;
            while mid_way.go_on(&mut mid_game, &mut mid_ctx).await.unwrap() {
                mid_steps += 1;
            }
            assert_eq!(
                mid_steps, 1,
                "{label}: mid-flight fallback at x=2000 must continue straight to pts[3], not restart at pts[0]"
            );
            assert!(
                mid_queried.lock().unwrap().iter().all(|q| norm(sub(*q, mid_end)) <= 1.0),
                "{label}: fallback must target only pts[3], never earlier checkpoints: {:?}",
                mid_queried.lock().unwrap()
            );
            assert!(norm(sub(mid_game.ship.position, mid_end)) <= 125.0, "{label}: ended at {:?}", mid_game.ship.position);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn take_all_merges_every_reachable_assembly_loots_all_containers_and_fits_extra_drives() {
        let container = |id, at, cargo| Find { id, owner: "Unknown", place: there(at), cargo, outside: vec![] };
        let mut game = wakes_up(vec![
            assembly("keeper-1", "Keeper", BAY, vec![(LEAP, 1), (BOOSTER, 2)]),
            assembly("keeper-2", "Keeper", [4_200.0, 0.0, 800.0], vec![(LEAP, 1), (BOOSTER, 2)]),
            assembly("keeper-3", "Keeper", [4_800.0, 0.0, 800.0], vec![(LEAP, 1), (BOOSTER, 1)]),
            container("box-1", [3_200.0, 200.0, 800.0], vec![(LEAP, 1), (BOOSTER, 2)]),
        ]);
        let opts = options();
        let steps = parse_mission_str(r#"[{"do": "creche_exit", "take_all": true}]"#).unwrap();
        let out = Box::pin(run_mission(&mut game, &steps, &opts)).await.unwrap();
        assert!(is_out(&game), "ended {:?}", game.ship.position);
        let (thrusters, leaps, boosters) = working(&game);
        assert_eq!(thrusters, 6, "all 3 Keeper Assemblies must be merged");
        assert!(leaps >= 2, "expected multiple fitted Leaps, got {leaps}");
        assert!(boosters >= 4, "expected >2 fitted boosters, got {boosters}");
        let outfit = game.outfit.unwrap();
        assert_eq!(outfit.merged, vec!["keeper-1", "keeper-2", "keeper-3"]);
        assert_eq!(outfit.looted, vec!["box-1"]);
        assert_eq!(out.steps[0].detail["leaps"].as_u64(), Some(leaps as u64));
        assert_eq!(out.steps[0].detail["boosters"].as_u64(), Some(boosters as u64));
    }

    #[tokio::test(start_paused = true)]
    async fn creche_exit_switches_off_spare_leaps_and_respects_max_online_leaps() {
        let mut game = wakes_up(vec![
            assembly("keeper-1", "Keeper", BAY, vec![(LEAP, 2)]),
            assembly("keeper-2", "Keeper", [4_200.0, 0.0, 800.0], vec![(LEAP, 2)]),
        ]);
        let mut opts = options();
        opts.max_online_leaps = Some(2);
        let steps = parse_mission_str(r#"[{"do": "creche_exit", "take_all": true}]"#).unwrap();
        let out = Box::pin(run_mission(&mut game, &steps, &opts)).await.unwrap();
        assert!(is_out(&game), "ended {:?}", game.ship.position);
        let (_, online_leaps, _) = working(&game);
        assert_eq!(
            online_leaps, 2,
            "creche_exit must trim spare Leaps down to max_online_leaps=2 (fitted={:?})",
            out.steps[0].detail["leaps"]
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_leap_that_the_server_refuses_once_is_fitted_in_place_and_a_further_one_can_stay_in_the_hold() {
        let steps = parse_mission_str(r#"[{"do": "creche_exit", "take_all": true}]"#).unwrap();
        // The first install is refused once; or every one after the first.
        for (refuses, fitted) in [((|n| n == 0) as fn(usize) -> bool, 2), (|n| n > 0, 1)] {
            let mut game = wakes_up(vec![
                assembly("keeper-1", "Keeper", BAY, vec![(LEAP, 1), (BOOSTER, 2)]),
                assembly("keeper-2", "Keeper", [4_200.0, 0.0, 800.0], vec![(LEAP, 1), (BOOSTER, 2)]),
            ]);
            game.outfit.as_mut().unwrap().refuses_install = refuses;
            let out = Box::pin(run_mission(&mut game, &steps, &options())).await.unwrap();
            assert!(is_out(&game), "ended {:?}", game.ship.position);
            assert_eq!(out.steps[0].detail["leaps"], fitted);
            assert_eq!(working(&game).1, fitted);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn take_all_goes_on_past_three_assemblies_until_the_ship_is_full() {
        let ids = ["keeper-1", "keeper-2", "keeper-3", "keeper-4", "keeper-5", "keeper-6"];
        let steps = parse_mission_str(r#"[{"do": "creche_exit", "take_all": true}]"#).unwrap();
        let new_game = || {
            let finds = ids.iter().enumerate().map(|(n, id)| {
                let at = [3_000.0 + 400.0 * n as f64, 0.0, 800.0];
                Find { outside: vec![("Thruster", "y-"), (BOOSTER, "y-")], ..assembly(id, "Keeper", at, vec![(LEAP, 1)]) }
            });
            wakes_up(finds.collect())
        };
        // How many merge before the game answers that the joints would not hold.
        for holds in [6, 4] {
            let mut game = new_game();
            game.outfit.as_mut().unwrap().refusal_by_id =
                ids[holds..].iter().map(|id| (*id, "CreationError_MergePastCritical")).collect();
            Box::pin(run_mission(&mut game, &steps, &options())).await.unwrap();
            assert!(is_out(&game), "ended {:?}", game.ship.position);
            assert_eq!(working(&game).2, holds, "the boosters are back on");
            assert_eq!(game.outfit.unwrap().merged.len(), holds);
            let docks = game.ship.mock.history();
            let docks = docks.iter().filter(|call| {
                call.command == "dock" && call.arguments["ball_id"].as_str().is_some_and(|id| id.starts_with("keeper"))
            });
            assert_eq!(docks.count(), 6.min(holds + 1), "one refusal is enough");
        }

        // With a full hold nothing can come off, and the ship leaves with what it has.
        let mut game = new_game();
        game.outfit.as_mut().unwrap().hold_is_full = true;
        Box::pin(run_mission(&mut game, &steps, &options())).await.unwrap();
        assert!(is_out(&game) && working(&game).1 > 0, "ended {:?}", game.ship.position);
        assert!((1..6).contains(&game.outfit.unwrap().merged.len()));
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_whose_own_sections_block_all_its_connectors_looks_for_no_further_assembly() {
        // (words that scripts go by)
        assert!(gmind_mission::exec::dock::NO_CONNECTOR_FITS.starts_with("no connector is free on both sides"));
        let ids = ["keeper-1", "keeper-2", "keeper-3", "keeper-4", "keeper-5", "keeper-6"];
        // After how many merges the ship is walled in, whether the third Assembly offers no connector at all, how many
        // merge, and how many the ship flies up to.
        for (walled_in_after, third_has_none, merge, looked_at) in
            [(None, false, 6, 6), (Some(2), false, 2, 3), (None, true, 5, 6)]
        {
            let finds = ids.iter().enumerate().map(|(n, id)| {
                let at = [3_000.0 + 400.0 * n as f64, 0.0, 800.0];
                Find { outside: vec![("Thruster", "y-"), (BOOSTER, "y-")], ..assembly(id, "Keeper", at, vec![(LEAP, 1)]) }
            });
            let mut game = wakes_up(finds.collect());
            game.outfit.as_mut().unwrap().walled_in_after = walled_in_after;
            if third_has_none {
                game.docks.iter_mut().find(|dock| dock.id == "keeper-3").unwrap().ready = [0, 0];
            }
            execute_creche_exit(&mut game, true, false, true, true, &mut ExecContext::new(0.0, &options())).await.unwrap();
            assert!(is_out(&game), "ended {:?}", game.ship.position);
            assert_eq!(game.outfit.as_ref().unwrap().merged.len(), merge);
            let looked: std::collections::HashSet<_> = game.ship.mock.history().iter()
                .filter(|call| call.command == "list_dock_ports")
                .filter_map(|call| call.arguments["ball_id"].as_str().map(str::to_owned))
                .filter(|id| id.starts_with("keeper"))
                .collect();
            assert_eq!(looked.len(), looked_at, "{looked:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn spare_clamps_make_way_for_further_assemblies_and_for_the_boosters_of_the_leap() {
        // So many clamps and lasers, all online, fill the ship up; the Assemblies in sight; the boosters in the hold.
        for (clamps, lasers, ids, boosters) in [(9, 1, vec!["k-1", "k-2", "k-3"], 0), (3, 7, vec![], 2)] {
            let finds = ids.iter().enumerate().map(|(n, id)| {
                let outside = vec![("Docking Clamp", "x+"), (BOOSTER, "y-")];
                Find { outside, ..assembly(id, "Keeper", [3_000.0 + 300.0 * n as f64, 0.0, 800.0], vec![]) }
            });
            let mut game = wakes_up(finds.collect());
            let outfit = game.outfit.as_mut().unwrap();
            outfit.fit(LEAP, "", 0.0, 0.0);
            let fitted = [("Thruster", "y-", 4), ("Hatch", "up", 1), ("Cutting Laser", "up", lasers)];
            for (kind, side, count) in fitted.into_iter().chain([("Docking Clamp", "x+", clamps)]) {
                for _ in 0..count {
                    outfit.fit(kind, side, 0.0, 0.0);
                }
            }
            if boosters > 0 {
                outfit.stow(BOOSTER, boosters, 0.0);
            }
            execute_creche_exit(&mut game, true, false, true, true, &mut ExecContext::new(0.0, &options())).await.unwrap();
            assert!(is_out(&game), "ended {:?}", game.ship.position);
            let outfit = game.outfit.as_ref().unwrap();
            assert_eq!(outfit.merged.len(), ids.len(), "{clamps} clamps");
            let on = outfit.working(game.ship.time_s);
            let count = |kind: &str| on.iter().filter(|(k, _)| *k == kind).count();
            assert!(count("Docking Clamp") >= 1 && count(BOOSTER) >= 2, "{clamps} clamps: {on:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_merge_that_the_game_still_saves_does_not_end_the_merging() {
        let ids = ["keeper-1", "keeper-2", "keeper-3", "keeper-4", "keeper-5", "keeper-6"];
        // For how long after a merge no module comes off, and whether all merge then.
        for (merge_syncs_s, all_merge) in [(0.0, true), (16.0, true), (600.0, false)] {
            let finds = ids.iter().enumerate().map(|(n, id)| {
                let at = [3_000.0 + 400.0 * n as f64, 0.0, 800.0];
                Find { outside: vec![("Thruster", "y-"), (BOOSTER, "y-")], ..assembly(id, "Keeper", at, vec![(LEAP, 1)]) }
            });
            let mut game = wakes_up(finds.collect());
            game.outfit.as_mut().unwrap().merge_syncs_s = merge_syncs_s;
            execute_creche_exit(&mut game, true, false, true, true, &mut ExecContext::new(0.0, &options())).await.unwrap();
            assert!(is_out(&game), "ended {:?}", game.ship.position);
            let merged = game.outfit.unwrap().merged.len();
            assert_eq!(merged == ids.len(), all_merge, "{merged} merged with {merge_syncs_s} s");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn take_all_at_exterior_limit_docks_with_none_and_flies_on_while_trimmable_hull_merges_cleanly() {
        let assembly_docks = |game: &CrecheGame| -> Vec<String> {
            game.ship
                .mock
                .history()
                .iter()
                .filter(|c| c.command == "dock")
                .filter_map(|c| c.arguments["ball_id"].as_str().map(str::to_owned))
                .filter(|id| id.starts_with("keeper-"))
                .collect()
        };

        // 1. Ship already at its exterior module limit (15 online exterior modules, limit 15):
        //    creche_exit(take_all=true) must dock with NO Keeper Assembly and fly straight out.
        let mut full_game = wakes_up(vec![
            assembly("keeper-1", "Keeper", BAY, vec![(LEAP, 1), (BOOSTER, 2)]),
            assembly("keeper-2", "Keeper", [4_200.0, 0.0, 800.0], vec![(LEAP, 1), (BOOSTER, 2)]),
            assembly("keeper-3", "Keeper", [4_800.0, 0.0, 800.0], vec![(LEAP, 1), (BOOSTER, 1)]),
        ]);
        full_game.ship.fuel_kg = 982.0;
        {
            let outfit = full_game.outfit.as_mut().unwrap();
            outfit.fit(LEAP, "", 0.0, 0.0);
            outfit.fit("Thruster", "y-", 0.0, 0.0);
            outfit.fit(BOOSTER, "y-", 0.0, 0.0);
            outfit.fit(BOOSTER, "y-", 0.0, 0.0);
            for _ in 0..12 {
                outfit.fit("Cutting Laser", "x+", 0.0, 0.0);
            }
        }
        let opts = options();
        let steps = parse_mission_str(r#"[{"do": "creche_exit", "take_all": true}]"#).unwrap();
        Box::pin(run_mission(&mut full_game, &steps, &opts)).await.unwrap();
        assert!(is_out(&full_game), "full ship must exit creche, ended {:?}", full_game.ship.position);
        assert!(
            full_game.asked.is_empty() && assembly_docks(&full_game).is_empty(),
            "ship at exterior limit must not dock with any Assembly: asked={:?}",
            full_game.asked
        );
        assert!(
            full_game.outfit.as_ref().unwrap().merged.is_empty(),
            "ship at exterior limit must not merge any Assembly"
        );

        // 2. Ship over the exterior limit even after trimming every offline module (15 online +
        //    1 offline = 16/15 -> floor after trim is 15/15): docks with NO Assembly and flies on
        //    (while still refueling at a Fueling Dock when fuel is low).
        let mut over_game = wakes_up(vec![
            assembly("keeper-1", "Keeper", BAY, vec![(LEAP, 1), (BOOSTER, 2)]),
            assembly("keeper-2", "Keeper", [4_200.0, 0.0, 800.0], vec![(LEAP, 1), (BOOSTER, 2)]),
        ]);
        {
            let outfit = over_game.outfit.as_mut().unwrap();
            outfit.fit(LEAP, "", 0.0, 0.0);
            outfit.fit("Thruster", "y-", 0.0, 0.0);
            outfit.fit(BOOSTER, "y-", 0.0, 0.0);
            outfit.fit(BOOSTER, "y-", 0.0, 0.0);
            for _ in 0..12 {
                outfit.fit("Cutting Laser", "x+", 0.0, 0.0);
            }
            // One offline exterior module still leaves 15/15 online even after trimming.
            outfit.fit("Spare Gun", "up", 0.0, f64::INFINITY);
        }
        Box::pin(run_mission(&mut over_game, &steps, &opts)).await.unwrap();
        assert!(is_out(&over_game), "untrimmable ship must exit creche, ended {:?}", over_game.ship.position);
        assert!(
            assembly_docks(&over_game).is_empty(),
            "ship still at exterior limit after trimming must not dock with any Assembly: {:?}",
            assembly_docks(&over_game)
        );

        // 3. Ship at 15/15 with 4 offline exterior junk modules (floor 11/15) trims BEFORE docking,
        //    merges cleanly with zero MergeExteriorCeiling refusals after docking, and exits.
        let mut trim_game = wakes_up(vec![
            assembly("keeper-1", "Keeper", BAY, vec![(LEAP, 1), (BOOSTER, 1)]),
        ]);
        trim_game.ship.fuel_kg = 982.0;
        {
            let outfit = trim_game.outfit.as_mut().unwrap();
            outfit.fit(LEAP, "", 0.0, 0.0);
            outfit.fit("Thruster", "y-", 0.0, 0.0);
            outfit.fit(BOOSTER, "y-", 0.0, 0.0);
            for _ in 0..9 {
                outfit.fit("Cutting Laser", "x+", 0.0, 0.0);
            }
            for _ in 0..4 {
                outfit.fit("Spare Gun", "up", 0.0, f64::INFINITY);
            }
        }
        let log_dir = tempfile::tempdir().unwrap();
        let log_path = log_dir.path().join("creche_trim.ndjson");
        let sink = gmind_mission::telemetry::LogSink::spawn(&log_path, "test").unwrap();
        let opts_log = RunOptions { log: Some(sink.clone()), ..options() };
        Box::pin(run_mission(&mut trim_game, &steps, &opts_log)).await.unwrap();
        sink.flush();
        drop(opts_log);
        drop(sink);
        assert!(is_out(&trim_game), "trimmed ship must exit creche, ended {:?}", trim_game.ship.position);
        assert_eq!(trim_game.outfit.as_ref().unwrap().merged, vec!["keeper-1"]);
        let log_text = std::fs::read_to_string(&log_path).unwrap_or_default();
        assert!(
            !log_text.contains("MergeExteriorCeiling") && !log_text.contains("exterior Modules, limit"),
            "proactive pre-dock trim must prevent exterior-limit refusal after docking: {log_text}"
        );

        // 4. Ship near the exterior limit (14/15 online, 0 trimmable offline) where every
        //    reachable Assembly adds 4 exterior modules: stops after the first ceiling preview
        //    refusal instead of docking with every remaining Keeper Assembly in the bay.
        let mut tight_game = wakes_up(vec![
            assembly("keeper-1", "Keeper", BAY, vec![(LEAP, 1), (BOOSTER, 2)]),
            assembly("keeper-2", "Keeper", [4_200.0, 0.0, 800.0], vec![(LEAP, 1), (BOOSTER, 2)]),
            assembly("keeper-3", "Keeper", [4_800.0, 0.0, 800.0], vec![(LEAP, 1), (BOOSTER, 1)]),
        ]);
        tight_game.ship.fuel_kg = 982.0;
        {
            let outfit = tight_game.outfit.as_mut().unwrap();
            outfit.fit(LEAP, "", 0.0, 0.0);
            outfit.fit("Thruster", "y-", 0.0, 0.0);
            outfit.fit(BOOSTER, "y-", 0.0, 0.0);
            outfit.fit(BOOSTER, "y-", 0.0, 0.0);
            for _ in 0..11 {
                outfit.fit("Cutting Laser", "x+", 0.0, 0.0);
            }
        }
        Box::pin(run_mission(&mut tight_game, &steps, &opts)).await.unwrap();
        assert!(is_out(&tight_game), "tight ship must exit creche, ended {:?}", tight_game.ship.position);
        assert_eq!(
            assembly_docks(&tight_game).len(),
            1,
            "tight ship with nothing to trim must stop after 1 ceiling refusal instead of looping: {:?}",
            assembly_docks(&tight_game)
        );

        // 5. With require_leap=true and no Leap aboard, hitting the exterior limit must still
        //    report Incomplete (error), both pre-dock (15/15 online) and after a ceiling refusal
        //    when no trimmable exterior slots remain.
        let req_steps = parse_mission_str(r#"[{"do": "creche_exit", "take_all": true, "require_leap": true}]"#).unwrap();
        let mut no_leap_full = wakes_up(vec![
            assembly("keeper-1", "Keeper", BAY, vec![(LEAP, 1), (BOOSTER, 2)]),
        ]);
        no_leap_full.ship.fuel_kg = 982.0;
        {
            let outfit = no_leap_full.outfit.as_mut().unwrap();
            outfit.fit("Thruster", "y-", 0.0, 0.0);
            for _ in 0..14 {
                outfit.fit("Cutting Laser", "x+", 0.0, 0.0);
            }
        }
        let err_pre = Box::pin(run_mission(&mut no_leap_full, &req_steps, &opts))
            .await
            .expect_err("require_leap=true at 15/15 without Leap must fail as incomplete");
        assert!(format!("{err_pre:#}").contains("no Leap for the way out"), "{err_pre:#}");
        assert!(assembly_docks(&no_leap_full).is_empty());

        struct CeilingBumpClient {
            inner: CrecheGame,
            saw_preview: bool,
        }
        impl GhostClient for CeilingBumpClient {
            type Beside = <CrecheGame as GhostClient>::Beside;

            async fn call(&mut self, command: &str, arguments: Value) -> anyhow::Result<Value> {
                let mut reply = self.inner.call(command, arguments).await?;
                if command == "get_merge_preview" {
                    self.saw_preview = true;
                } else if command == "list_modules" && self.saw_preview {
                    reply["exterior_count"] = json!(15);
                    reply["exterior_ceiling"] = json!(15);
                }
                Ok(reply)
            }

            async fn beside(&self) -> anyhow::Result<Self::Beside> {
                self.inner.beside().await
            }

            fn holds_lease(&self) -> bool {
                self.inner.holds_lease()
            }

            async fn try_claim(&mut self, controller_id: &str, ttl_seconds: u32) -> anyhow::Result<Value> {
                self.inner.try_claim(controller_id, ttl_seconds).await
            }

            async fn release(&mut self) -> anyhow::Result<()> {
                self.inner.release().await
            }

            async fn wait_event(&mut self, names: &[&str], timeout: Duration) -> anyhow::Result<Option<Value>> {
                self.inner.wait_event(names, timeout).await
            }

            fn kept(&mut self) -> Option<gmind_client::KeptGuard<'_>> {
                self.inner.kept()
            }

            fn since_landing(&self) -> Option<Duration> {
                self.inner.since_landing()
            }

            fn recent_events(&self, name: &str, within: Duration) -> Option<Vec<Value>> {
                self.inner.recent_events(name, within)
            }

            fn set_harmless(&self, ships: std::collections::HashSet<String>) {
                self.inner.set_harmless(ships);
            }

            fn is_in_front(&self) -> Option<bool> {
                self.inner.is_in_front()
            }
        }
        let mut no_leap_post = wakes_up(vec![
            assembly("keeper-1", "Keeper", BAY, vec![(LEAP, 1), (BOOSTER, 2)]),
            assembly("keeper-2", "Keeper", [4_200.0, 0.0, 800.0], vec![(LEAP, 1), (BOOSTER, 2)]),
        ]);
        no_leap_post.ship.fuel_kg = 982.0;
        {
            let outfit = no_leap_post.outfit.as_mut().unwrap();
            outfit.fit("Thruster", "y-", 0.0, 0.0);
            for _ in 0..13 {
                outfit.fit("Cutting Laser", "x+", 0.0, 0.0);
            }
        }
        let mut wrapped = CeilingBumpClient { inner: no_leap_post, saw_preview: false };
        let err_post = Box::pin(run_mission(&mut wrapped, &req_steps, &opts))
            .await
            .expect_err("require_leap=true after MergeExteriorCeiling at 15/15 must fail as incomplete");
        assert!(format!("{err_post:#}").contains("no Leap for the way out"), "{err_post:#}");
        assert_eq!(
            assembly_docks(&wrapped.inner).len(),
            1,
            "must stop after the ceiling refusal without docking keeper-2"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn route_outside_exits_creche_under_sublight_without_outfitting() {
        let mut game = wakes_up(vec![assembly("keeper", "Keeper", BAY, vec![(LEAP, 1), (BOOSTER, 2)])]);
        let opts = options();
        let steps = parse_mission_str(r#"[{"do": "flight", "to": "outside"}]"#).unwrap();
        let out = Box::pin(run_mission(&mut game, &steps, &opts)).await.unwrap();
        assert!(is_out(&game), "expected sublight route outside, ended {:?}", game.ship.position);
        assert_eq!(out.steps[0].detail["sublight_exit"], json!(true));
        assert!(game.outfit.unwrap().merged.is_empty(), "route outside must not merge or outfit");
    }

    #[tokio::test]
    async fn find_ways_skips_non_enclosing_collision_objects() {
        let mut client = gmind_client::MockClient::new();
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "ball_id": "self", "solar_system_id": 1, "position": [0.0, 0.0, 0.0], "speed": 0.0}),
        );
        client.set_default("get_temperature", json!({"external": 2.7, "internal": 280.0, "overheat_at": 500.0}));
        client.set_default("get_shell_status", json!({"shell_points": 0.0, "shell_points_cap": 100.0}));
        client.set_default("get_vitals", json!({"hull_hp": 1000.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 800.0}));
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default("list_markers", json!({"markers": []}));
        client.set_default(
            "list_collision_objects",
            json!({
                "objects": [
                    {"ball_id": "10", "type_name": "Creche 02", "boxes": 10, "pieces": 500, "gap": 0.0},
                    {"ball_id": "20", "type_name": "Assembly", "boxes": 12, "pieces": 40, "gap": 600.0},
                    {"ball_id": "21", "type_name": "Assembly", "boxes": 12, "pieces": 40, "gap": 900.0},
                    {"ball_id": "22", "type_name": "Fueling Dock", "boxes": 8, "pieces": 120, "gap": 1200.0}
                ]
            }),
        );
        client.set_default(
            "get_collision_shapes",
            json!({
                "objects": [{
                    "ball_id": "10",
                    "type_name": "Creche 02",
                    "boxes": [[[0.0, 0.0, 0.0], [1000.0, 0.0, 0.0], [0.0, 500.0, 0.0], [0.0, 0.0, 1000.0]]]
                }]
            }),
        );
        let opts = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);
        let ways = find_ways(&mut client, &mut ctx).await.unwrap();
        let shape_calls: Vec<_> = client
            .history()
            .iter()
            .filter(|c| c.command == "get_collision_shapes")
            .collect();
        assert_eq!(shape_calls.len(), 1, "must query only the enclosing hull, not nearby gap>0 objects");
        assert_eq!(shape_calls[0].arguments["ball_id"], json!("10"));
        assert_eq!(ways.derived_out, Some([0.0, -2_500.0, 0.0]));
        assert_eq!(ways.out, vec![[0.0, -2_500.0, 0.0]]);
    }

    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn leave_with_detour_hook_queries_hook_once_for_entire_way_out() {
        let mut game = wakes_up(vec![]);
        game.ship.wall = |_, _| false;
        let final_out = there(WAY_OUT[2]);
        let mid = there(WAY_OUT[1]);
        let dir = tempfile::tempdir().unwrap();
        let asked = dir.path().join("asked");
        let reply = serde_json::to_string(&gmind_mission::DetourReply::RockPath {
            waypoints: vec![mid, final_out],
            turn_radii_m: None,
        })
        .unwrap();
        let script = format!(
            "cd {} && cat >> asked && echo >> asked && printf '%s\\n' '{}'",
            dir.path().display(),
            reply,
        );
        let hook = gmind_mission::WaypointDetourHook::from_command(
            vec!["sh".into(), "-c".into(), script],
            Duration::from_secs(5),
        );
        let opts = RunOptions { detour_hook: Some(hook), ..options() };
        let mut ctx = ExecContext::new(0.0, &opts);
        let ways = find_ways(&mut game, &mut ctx).await.unwrap();
        assert_eq!(ways.out.len(), 3);
        leave(&mut game, &ways, POINT_GAP_M, false, &mut ctx).await.unwrap();
        let queries: Vec<gmind_mission::DetourQuery> = std::fs::read_to_string(&asked)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(queries.len(), 1, "expected 1 hook query for the full exit, got {}", queries.len());
        assert!(
            norm(sub(queries[0].to, final_out)) < 1e-6,
            "hook must plan directly to the final exit point: got {:?}, want {:?}",
            queries[0].to,
            final_out
        );
        assert!(is_out(&game), "ended {:?}", game.ship.position);
    }

    #[tokio::test(start_paused = true)]
    async fn default_creche_exit_fits_twin_leap_booster_without_take_all() {
        let mut game = wakes_up(vec![assembly(
            "keeper",
            "Keeper",
            BAY,
            vec![(LEAP, 1), (TWIN_BOOSTER, 2)],
        )]);
        let out = exit(&mut game, &options()).await.unwrap();
        assert!(is_out(&game), "ended {:?}", game.ship.position);
        assert_eq!(out["boosters"], json!(2));
        let twin_online = game
            .outfit
            .as_ref()
            .unwrap()
            .working(game.ship.time_s)
            .iter()
            .filter(|(kind, _)| *kind == TWIN_BOOSTER)
            .count();
        assert_eq!(twin_online, 2, "default creche_exit must fit Twin Leap Boosters");
    }

    #[tokio::test(start_paused = true)]
    async fn ensure_ship_powered_retries_zero_capacitor_and_enables_offline_generator() {
        let mut client = gmind_client::MockClient::new();
        client.set_default("set_ship_power", json!({"on": true}));
        client.push_reply("get_vitals", json!({"capacitor": 0.0, "capacitor_capacity": 0.0}));
        client.push_reply("get_vitals", json!({"capacitor": 10.3, "capacitor_capacity": 128.6}));
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 101, "type_name": "Emergency Generator", "online": false},
                {"module_id": 102, "type_name": "Command Pod", "online": false},
                {"module_id": 103, "type_name": "Cargo Blister", "online": true}
            ]}),
        );
        client.set_default("set_module_online", json!({"ok": true}));

        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &opts);
        ensure_ship_powered(&mut client, &mut ctx).await.unwrap();

        let power_calls = client
            .history()
            .iter()
            .filter(|c| c.command == "set_ship_power")
            .count();
        assert_eq!(power_calls, 2, "must retry set_ship_power when capacitor starts at 0.0 MJ");
        let online_ids: Vec<u64> = client
            .history()
            .iter()
            .filter(|c| c.command == "set_module_online")
            .filter_map(|c| c.arguments["module_id"].as_u64())
            .collect();
        assert_eq!(online_ids, vec![101, 102], "must bring offline Generator and Command Pod online");
    }

    #[tokio::test(start_paused = true)]
    async fn docking_module_merge_refusal_does_not_consume_assembly_attempts() {
        let mut game = wakes_up(vec![
            assembly("dock-1", "Keeper", [3_100.0, 0.0, 800.0], vec![]),
            assembly("dock-2", "Keeper", [3_200.0, 0.0, 800.0], vec![]),
            assembly("dock-3", "Keeper", [3_300.0, 0.0, 800.0], vec![]),
            assembly("real-keeper", "Keeper", BAY, vec![(LEAP, 1), (BOOSTER, 2)]),
        ]);
        for bad in ["dock-1", "dock-2", "dock-3"] {
            game.outfit
                .as_mut()
                .unwrap()
                .refusal_by_id
                .insert(bad, "Docking Modules do not merge.");
        }
        let out = exit(&mut game, &options()).await.unwrap();
        assert!(is_out(&game), "ended {:?}", game.ship.position);
        assert_eq!(out["boosters"], json!(2));
        assert_eq!(working(&game), (2, 1, 2));
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_that_carries_no_more_exterior_modules_is_not_asked_where_one_could_go() {
        // A Leap, a Thruster and so many lasers, and whether a booster still goes on.
        for (lasers, fits) in [(12, true), (13, false)] {
            let mut game = wakes_up(vec![]);
            let outfit = game.outfit.as_mut().unwrap();
            outfit.fit(LEAP, "", 0.0, 0.0);
            for side in std::iter::repeat_n("y-", 2) {
                outfit.fit("Thruster", side, 0.0, 0.0);
            }
            for _ in 0..lasers {
                outfit.fit("Cutting Laser", "x+", 0.0, 0.0);
            }
            outfit.stow(BOOSTER, 2, 0.0);
            let opts = options();
            let boosters = fit_boosters(&mut game, false, true, &mut ExecContext::new(0.0, &opts)).await.unwrap();
            assert_eq!(boosters, usize::from(fits), "{lasers} lasers");
            let asked = game.ship.mock.history().iter().filter(|call| call.command == "list_exterior_spots").count();
            assert_eq!(asked > 0, fits, "{lasers} lasers: asked {asked} times");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn exterior_ceiling_refusal_does_not_consume_attempts_and_trims_offline_exterior_modules() {
        // 1. Exterior ceiling refusal with no removable offline modules does not consume attempts.
        let mut game = wakes_up(vec![
            assembly("full-1", "Keeper", [3_100.0, 0.0, 800.0], vec![]),
            assembly("full-2", "Keeper", [3_200.0, 0.0, 800.0], vec![]),
            assembly("full-3", "Keeper", [3_300.0, 0.0, 800.0], vec![]),
            assembly("real-keeper", "Keeper", BAY, vec![(LEAP, 1), (BOOSTER, 2)]),
        ]);
        for bad in ["full-1", "full-2", "full-3"] {
            game.outfit
                .as_mut()
                .unwrap()
                .refusal_by_id
                .insert(bad, "18 exterior Modules, limit 15");
        }
        let out = exit(&mut game, &options()).await.unwrap();
        assert!(is_out(&game), "ended {:?}", game.ship.position);
        assert_eq!(out["boosters"], json!(2));
        assert_eq!(working(&game), (2, 1, 2));

        // 2. free_exterior_modules_for_merge removes only offline exterior modules (preferring
        //    non-propulsion over offline thrusters) and never touches online or interior modules.
        let mut client = gmind_client::MockClient::new();
        client.set_default("get_ship_state", json!({"in_space": true, "solar_system_id": 1, "position": [0.0, 0.0, 0.0], "speed": 0.0}));
        client.set_default("get_temperature", json!({"external": 2.7, "internal": 280.0, "overheat_at": 500.0}));
        client.set_default("get_shell_status", json!({"shell_points": 0.0, "shell_points_cap": 100.0}));
        client.set_default("get_vitals", json!({"hull_hp": 1000.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 800.0}));
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default("uninstall_module", json!({"ok": true}));
        let initial_mods = json!({"modules": [
            {"module_id": 1, "type_name": "Thruster", "online": true, "placement": {"facing": "z-"}},
            {"module_id": 2, "type_name": "Emergency Generator", "online": false, "placement": {"section_id": 1, "level": 0, "x": 1, "y": 1}},
            {"module_id": 3, "type_name": "Thruster", "online": false, "placement": {"facing": "z-"}},
            {"module_id": 4, "type_name": "Searchlight", "online": false, "placement": {"facing": "y+"}},
            {"module_id": 5, "type_name": "Mining Laser", "online": false, "placement": {"facing": "x+"}}
        ]});
        let after_4 = json!({"modules": [
            {"module_id": 1, "type_name": "Thruster", "online": true, "placement": {"facing": "z-"}},
            {"module_id": 2, "type_name": "Emergency Generator", "online": false, "placement": {"section_id": 1, "level": 0, "x": 1, "y": 1}},
            {"module_id": 3, "type_name": "Thruster", "online": false, "placement": {"facing": "z-"}},
            {"module_id": 5, "type_name": "Mining Laser", "online": false, "placement": {"facing": "x+"}}
        ]});
        let after_5 = json!({"modules": [
            {"module_id": 1, "type_name": "Thruster", "online": true, "placement": {"facing": "z-"}},
            {"module_id": 2, "type_name": "Emergency Generator", "online": false, "placement": {"section_id": 1, "level": 0, "x": 1, "y": 1}},
            {"module_id": 3, "type_name": "Thruster", "online": false, "placement": {"facing": "z-"}}
        ]});
        client.push_reply("list_modules", initial_mods);
        client.push_reply("list_modules", after_4);
        client.set_default("list_modules", after_5);

        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &opts);
        let removed = free_exterior_modules_for_merge(&mut client, 2, &mut ctx).await.unwrap();
        assert_eq!(removed, 2);
        let uninstalled: Vec<u64> = client
            .history()
            .iter()
            .filter(|c| c.command == "uninstall_module")
            .filter_map(|c| c.arguments["module_id"].as_u64())
            .collect();
        assert_eq!(
            uninstalled,
            vec![4, 5],
            "must uninstall offline non-propulsion exterior modules first and leave online/interior untouched"
        );
    }

    #[tokio::test]
    async fn trim_and_fit_boosters_strip_aft_held_thrusters_first_and_online_valid_thrusters() {
        // 1. free_exterior_modules_for_merge removes "must face backward" dead modules BEFORE
        //    offline non-propulsion modules and BEFORE valid-facing offline Thrusters.
        let mut client = gmind_client::MockClient::new();
        client.set_default("get_ship_state", json!({"in_space": true, "solar_system_id": 1, "position": [0.0, 0.0, 0.0], "speed": 0.0}));
        client.set_default("get_temperature", json!({"external": 2.7, "internal": 280.0, "overheat_at": 500.0}));
        client.set_default("get_shell_status", json!({"shell_points": 0.0, "shell_points_cap": 100.0}));
        client.set_default("get_vitals", json!({"hull_hp": 1000.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 800.0}));
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default("uninstall_module", json!({"ok": true}));
        client.set_default("set_module_online", json!({"ok": true}));
        client.set_default("list_cargo", json!({"items": []}));

        let initial = json!({"modules": [
            {"module_id": 1, "type_name": "Thruster", "online": false, "offline_reason": null, "placement": {"section_id": 10, "facing": "y-"}},
            {"module_id": 2, "type_name": "Headlight", "online": false, "offline_reason": null, "placement": {"section_id": 10, "facing": "x+"}},
            {"module_id": 3, "type_name": "Thruster", "online": false, "offline_reason": "Held back: must face backward", "placement": {"section_id": 20, "facing": "x-"}},
        ]});
        let after_3 = json!({"modules": [
            {"module_id": 1, "type_name": "Thruster", "online": false, "offline_reason": null, "placement": {"section_id": 10, "facing": "y-"}},
            {"module_id": 2, "type_name": "Headlight", "online": false, "offline_reason": null, "placement": {"section_id": 10, "facing": "x+"}},
        ]});
        client.push_reply("list_modules", initial);
        client.set_default("list_modules", after_3);

        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &opts);
        let removed = free_exterior_modules_for_merge(&mut client, 1, &mut ctx).await.unwrap();
        assert_eq!(removed, 1);
        let uninstalled: Vec<u64> = client
            .history()
            .iter()
            .filter(|c| c.command == "uninstall_module")
            .filter_map(|c| c.arguments["module_id"].as_u64())
            .collect();
        assert_eq!(uninstalled, vec![3], "aft-held dead Thruster must be uninstalled before Headlight");

        // 2. fit_boosters strips remaining aft-held Thrusters and switches valid-facing offline
        //    Thrusters online, and recognizes the canonical "Leap Twin Booster" type name.
        assert_eq!(TWIN_BOOSTER, "Leap Twin Booster");
        let mut client2 = gmind_client::MockClient::new();
        client2.set_default("get_ship_state", json!({"in_space": true, "solar_system_id": 1, "position": [0.0, 0.0, 0.0], "speed": 0.0}));
        client2.set_default("get_temperature", json!({"external": 2.7, "internal": 280.0, "overheat_at": 500.0}));
        client2.set_default("get_shell_status", json!({"shell_points": 0.0, "shell_points_cap": 100.0}));
        client2.set_default("get_vitals", json!({"hull_hp": 1000.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 800.0}));
        client2.set_default("list_ships", json!({"ships": []}));
        client2.set_default("uninstall_module", json!({"ok": true}));
        client2.set_default("set_module_online", json!({"ok": true}));
        client2.set_default("list_cargo", json!({"items": []}));
        client2.push_reply(
            "list_modules",
            json!({"modules": [
                {"module_id": 10, "type_name": "Thruster", "online": false, "offline_reason": "Held back: must face backward", "placement": {"section_id": 20, "facing": "x-"}},
                {"module_id": 11, "type_name": "Thruster", "online": false, "offline_reason": null, "placement": {"section_id": 10, "facing": "y-"}},
                {"module_id": 12, "type_name": "Leap Twin Booster", "online": true, "placement": {"section_id": 10, "facing": "y-"}},
                {"module_id": 13, "type_name": "Leap Twin Booster", "online": true, "placement": {"section_id": 10, "facing": "y-"}},
            ]}),
        );
        client2.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 11, "type_name": "Thruster", "online": true, "offline_reason": null, "placement": {"section_id": 10, "facing": "y-"}},
                {"module_id": 12, "type_name": "Leap Twin Booster", "online": true, "placement": {"section_id": 10, "facing": "y-"}},
                {"module_id": 13, "type_name": "Leap Twin Booster", "online": true, "placement": {"section_id": 10, "facing": "y-"}},
            ]}),
        );
        let mut ctx2 = ExecContext::new(0.0, &opts);
        let working = fit_boosters(&mut client2, false, false, &mut ctx2).await.unwrap();
        assert_eq!(working, 2);
        assert!(
            client2
                .history()
                .iter()
                .any(|c| c.command == "uninstall_module" && c.arguments["module_id"] == 10),
            "must strip aft-held dead Thruster before fitting boosters"
        );
        assert!(
            client2
                .history()
                .iter()
                .any(|c| c.command == "set_module_online" && c.arguments["module_id"] == 11 && c.arguments["online"] == true),
            "must switch valid-facing offline Thruster online"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_merged_section_that_stays_offline_without_a_reason_is_switched_on() {
        let mut took_s = Vec::new();
        for merged_stays_off in [None, Some(0.0)] {
            let mut keeper = assembly("keeper", "Keeper", BAY, vec![(BOOSTER, 2), (LEAP, 1)]);
            keeper.outside = vec![("Thruster", "y-"), ("Propulsion Engine R10", "up")];
            let mut game = wakes_up(vec![keeper]);
            game.outfit.as_mut().unwrap().merged_stays_off = merged_stays_off;
            exit(&mut game, &options()).await.unwrap();
            let outfit = game.outfit.as_ref().unwrap();
            let on: Vec<_> = outfit.working(game.ship.time_s).into_iter().map(|(kind, _)| kind).collect();
            assert!(on.contains(&"Thruster") && on.contains(&"Propulsion Engine R10"), "{merged_stays_off:?}: {on:?}");
            took_s.push(game.ship.time_s);
        }
        assert!(took_s[1] < took_s[0] + 15.0, "took {took_s:?} s");
    }

    #[tokio::test(start_paused = true)]
    async fn a_later_merged_section_whose_first_order_is_refused_is_on_when_the_ship_leaves() {
        for refuses_s in [0.0, 3.0, 15.0] {
            let find = |id, at_m: f64| {
                let mut one = assembly(id, "Keeper", [BAY[0] + at_m, BAY[1], BAY[2]], vec![(BOOSTER, 2), (LEAP, 1)]);
                one.outside = vec![("Thruster", "y-"), ("Propulsion Engine R10", "up")];
                one
            };
            let mut game = wakes_up(vec![find("one", 0.0), find("two", 700.0), find("three", 1_300.0)]);
            game.outfit.as_mut().unwrap().merged_stays_off = Some(refuses_s);
            execute_creche_exit(&mut game, true, false, true, true, &mut ExecContext::new(0.0, &options())).await.unwrap();
            assert_eq!(game.outfit.as_ref().unwrap().merged.len(), 3);
            let listed = game.call("list_modules", json!({})).await.unwrap();
            let is_silent = |m: &&Value| m["online"] == false && m["offline_reason"].is_null();
            let off: Vec<_> = listed["modules"].as_array().unwrap().iter().filter(is_silent).collect();
            assert!(off.is_empty(), "refused for {refuses_s} s: {off:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn rotated_merge_with_only_aft_held_thrusters_completes_and_reinstalls_thruster_facing_aft() {
        // 1. merge() does not hang 60 s or bail "the merged modules did not come online" when all
        //    merged Thrusters settle into "Held back: must face backward".
        let mut client = gmind_client::MockClient::new();
        gmind_testgame::seed_safe_space(&mut client);
        client.set_default("get_dock_status", json!({"docked": true, "target_id": "asm-1"}));
        client.set_default("get_direction", json!({"direction": [1.0, 0.0, 0.0], "distance": 100.0, "centre_distance": 150.0, "radius": 50.0}));
        client.set_default("list_collision_objects", json!({"objects": []}));
        client.set_default("fly_to", json!({"ok": true}));
        client.set_default("get_flight_input", json!({"suppressed": false, "guided": {"flight": null}}));
        client.set_default("dock", json!({"ok": true}));
        client.set_default(
            "get_merge_preview",
            json!({"mergeable": true, "section_count": 3, "module_count": 3}),
        );
        client.set_default("merge_section", json!({"merged": "asm-1", "modules": 3, "sections": 3}));
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 1, "type_name": "Leap", "online": true},
                {"module_id": 2, "type_name": "Thruster", "online": false, "offline_reason": "Held back: must face backward", "placement": {"section_id": 20, "facing": "y-"}},
                {"module_id": 3, "type_name": "Thruster", "online": false, "offline_reason": "Held back: must face backward", "placement": {"section_id": 20, "facing": "y-"}},
            ]}),
        );
        let opts = RunOptions { poll_interval: Duration::from_secs(1), ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &opts);
        let res = merge(&mut client, "asm-1", &mut ctx).await.unwrap();
        assert!(res.is_ok(), "rotated merge with aft-held Thrusters must succeed cleanly: {res:?}");
        let mod_polls = client
            .history()
            .iter()
            .filter(|c| c.command == "list_modules")
            .count();
        assert!(mod_polls <= 3, "must settle immediately instead of polling 60 times, polled {mod_polls}");

        // 2. ensure_aft_thrusters strips aft-held dead Thrusters and reinstalls a working Thruster
        //    from cargo onto a valid aft face instead of leaving the hull at 45 m/s base thrust.
        let mut client2 = gmind_client::MockClient::new();
        gmind_testgame::seed_safe_space(&mut client2);
        client2.set_default("list_abilities", json!({"modules": []}));
        client2.set_default(
            "get_vitals",
            json!({"hull_hp": 1000.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 800.0, "engine_output": 100.0, "engine_output_max": 100.0}),
        );
        client2.set_default("show_info", json!({"title": "Thruster", "attributes": []}));
        client2.set_default("uninstall_module", json!({"ok": true}));
        client2.set_default("install_exterior_module", json!({"installed": true}));
        client2.set_default("set_module_online", json!({"ok": true}));
        client2.set_default(
            "list_exterior_spots",
            json!({"spots": [{"section_id": 10, "level": 0, "facing": "y-", "x": 0, "y": 0, "quarter_turns": 0}], "truncated": false}),
        );
        // Initial modules: 1 aft-held Thruster on rotated section 20 (0 online) + 1 online Leap Booster on (10, y-).
        client2.push_reply(
            "list_modules",
            json!({"modules": [
                {"module_id": 50, "type_name": "Thruster", "online": false, "offline_reason": "Held back: must face backward", "placement": {"section_id": 20, "facing": "x-"}},
                {"module_id": 51, "type_name": "Leap Booster", "online": true, "placement": {"section_id": 10, "facing": "y-"}},
            ]}),
        );
        // After uninstall of 50 (take_off + online count + 4 pre-install checks inside install_exterior_aligned).
        let base_after_strip = json!({"modules": [
            {"module_id": 51, "type_name": "Leap Booster", "online": true, "placement": {"section_id": 10, "facing": "y-"}},
        ]});
        for _ in 0..6 {
            client2.push_reply("list_modules", base_after_strip.clone());
        }
        client2.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 900, "type_name": "Thruster", "quantity": 1}]}),
        );
        // After install_exterior_module: Thruster 52 is fitted and online on (10, y-).
        client2.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 51, "type_name": "Leap Booster", "online": true, "placement": {"section_id": 10, "facing": "y-"}},
                {"module_id": 52, "type_name": "Thruster", "online": true, "placement": {"section_id": 10, "facing": "y-"}},
            ]}),
        );
        let opts_fast = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let mut ctx2 = ExecContext::new(0.0, &opts_fast);
        let mut excluded = Vec::new();
        let online = ensure_aft_thrusters(&mut client2, false, &mut excluded, &mut ctx2)
            .await
            .unwrap();
        assert_eq!(online, 1, "must reinstall a working Thruster facing aft");
        assert!(
            client2
                .history()
                .iter()
                .any(|c| c.command == "install_exterior_module" && c.arguments["facing"] == "y-"),
            "must install Thruster onto the validated aft face y-"
        );
    }

    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn creche_exit_resumes_past_outfitting_and_finishes_when_already_past_exit() {
        // 1. Saved CrecheProgress { outfitted: true } skips outfit/fit/refuel and flies straight out.
        let mut game = wakes_up(vec![assembly("keeper", "Keeper", BAY, vec![(LEAP, 1), (BOOSTER, 2)])]);
        game.ship.wall = |_, _| false;
        let opts = options();
        opts.progress.set(&CrecheProgress {
            outfitted: true,
            has_leap: true,
            leaps_fitted: 1,
            leaps_in_cargo: 0,
            boosters: 1,
            boosters_in_cargo: 0,
            fuel: json!({"fuel": 900.0, "fuel_capacity": 1500.0}),
            outfit_note: None,
            leave_off: None,
            collect_report: None,
        });
        let out = execute_creche_exit(&mut game, true, false, false, true, &mut ExecContext::new(0.0, &opts))
            .await
            .unwrap();
        assert!(is_out(&game), "resumed creche_exit must reach outside, ended {:?}", game.ship.position);
        assert!(
            game.outfit.as_ref().unwrap().merged.is_empty(),
            "resumed creche_exit must skip assembly merges"
        );
        assert_eq!(out["boosters"], json!(1));

        // 2. When the ship is already past way_out.last() along the exit direction and the detour
        //    hook confirms a clear path (Clear -> Flight::Unplanned), leave() returns immediately
        //    instead of flying backwards into the creche.
        let mut past_game = wakes_up(vec![]);
        let exit_pt = there(WAY_OUT[2]);
        let prev_pt = there(WAY_OUT[1]);
        let exit_dir = normalize(sub(exit_pt, prev_pt)).unwrap();
        let past_pos = add(exit_pt, scale(exit_dir, 5_000.0));
        past_game.ship.position = past_pos;
        let reply = serde_json::to_string(&gmind_mission::DetourReply::Clear).unwrap();
        let hook = gmind_mission::WaypointDetourHook::from_command(
            vec!["sh".into(), "-c".into(), format!("printf '%s\\n' '{reply}'")],
            Duration::from_secs(5),
        );
        let opts2 = RunOptions { detour_hook: Some(hook), ..options() };
        let mut ctx2 = ExecContext::new(0.0, &opts2);
        let ways = find_ways(&mut past_game, &mut ctx2).await.unwrap();
        leave(&mut past_game, &ways, POINT_GAP_M, true, &mut ctx2).await.unwrap();
        assert!(
            norm(sub(past_game.ship.position, past_pos)) < 1.0,
            "ship already past exit must not fly backwards: moved to {:?}",
            past_game.ship.position
        );
    }

    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn creche_exit_without_leap_retreats_to_shade_and_fails_too_hot_without_falling_back() {
        // Sublight ship (no Leap) inside a shaded creche whose exit point sits 15 km out in 666 K
        // sunlight. When the planned exit route enters continuous 666 K sunlight and sees the
        // remaining leg will overheat, leave() must retreat into shade and propagate too_hot
        // immediately rather than falling back to Way::go_on into sunlight.
        let mut game = wakes_up(vec![]);
        let start = game.ship.position;
        let far_exit = add(start, [0.0, 15_000.0, 0.0]);
        game.ship.rock = Some(([start[0] - 500.0, start[1], start[2]], 300.0));
        game.ship.sun_k = 666.0;
        game.ship.sunny_k = 120.0;
        game.ship.shade_k = 2.7;
        game.ship.ship.internal_k = 40.0;
        let reply = serde_json::to_string(&gmind_mission::DetourReply::RockPath {
            waypoints: vec![far_exit],
            turn_radii_m: None,
        })
        .unwrap();
        let hook = gmind_mission::WaypointDetourHook::from_command(
            vec!["sh".into(), "-c".into(), format!("printf '%s\\n' '{reply}'")],
            Duration::from_secs(5),
        );
        let opts = RunOptions { detour_hook: Some(hook), ..options() };
        let ways = Ways { out: vec![start, far_exit], ..Ways::default() };
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = leave(&mut game, &ways, POINT_GAP_M, false, &mut ctx)
            .await
            .expect_err("sublight creche_exit into infeasible 666 K sun must fail too_hot");
        let msg = format!("{err:#}");
        assert!(msg.contains("too_hot:"), "{msg}");
        assert!(
            game.ship.shaded(),
            "ship must be back in shade when creche_exit fails too_hot: pos {:?}",
            game.ship.position
        );
        assert!(
            norm(sub(game.ship.position, start)) < 1_500.0,
            "must not fall back into open sunlight: dist {:.0} m",
            norm(sub(game.ship.position, start))
        );
    }

    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn a_ship_with_a_leap_flies_the_planned_route_to_the_exit_mouth_and_not_by_the_known_points() {
        // The exit leg is 15 km in 666 K sunlight, so the ship goes to the mouth first and Leaps from there.
        let mut game = wakes_up(vec![]);
        game.outfit = None;
        let start = game.ship.position;
        let at = |x: f64, y: f64| add(start, [x, y, 0.0]);
        let (beside_wall, round_it, mouth, exit) = (at(-600.0, 500.0), at(300.0, 500.0), at(0.0, 1_000.0), at(0.0, 16_000.0));
        game.ship.rock = Some(([start[0] - 500.0, start[1], start[2]], 300.0));
        (game.ship.sun_k, game.ship.sunny_k, game.ship.shade_k) = (666.0, 120.0, 2.7);
        let reply = |reply| serde_json::to_string(&reply).unwrap();
        let path = reply(gmind_mission::DetourReply::RockPath { waypoints: vec![round_it, mouth], turn_radii_m: None });
        let clear = reply(gmind_mission::DetourReply::Clear);
        // The hook plans the way that it is asked for first, and finds everything after it clear.
        let (hook, asked) = noting_hook("plan", &path, &clear);
        let opts = RunOptions { detour_hook: Some(hook), ..options() };
        *opts.last_sunlit_k.lock().unwrap() = Some((game.ship.system_id(), start, 666.0));
        let ways = Ways { out: vec![beside_wall, mouth, exit], ..Ways::default() };
        leave(&mut game, &ways, POINT_GAP_M, true, &mut ExecContext::new(0.0, &opts)).await.unwrap();
        let goals = asked();
        let to_mouth = goals.iter().filter(|goal| norm(sub(**goal, mouth)) < 1.0).count();
        assert!(norm(sub(goals[0], mouth)) < 1.0 && to_mouth == 1, "asked for the ways to {goals:?}");
        let turns: Vec<_> = game.ship.flown_from.iter().map(|(_, from)| *from).collect();
        assert!(turns.iter().all(|from| norm(sub(*from, beside_wall)) > 500.0), "flew by the known point: {turns:?}");
        let leapt_from: Vec<_> = game.ship.engaged.iter().map(|(_, from)| norm(sub(*from, mouth))).collect();
        assert!(leapt_from.first().is_some_and(|m| *m < 1_000.0), "Leapt {leapt_from:?} m from the mouth");
        assert!(norm(sub(game.ship.position, exit)) < 1_000.0, "ended {:?}", game.ship.position);
    }

    #[tokio::test(start_paused = true)]
    async fn creche_exit_leaves_pre_merge_offline_own_modules_off_and_switches_on_merged_and_re_offlined_modules() {
        // 1. Single merge:
        //    - own_off: an own module already off without a reason before the merge -> stays off,
        //      never gets set_module_online(online=true), and is never waited on.
        //    - own_on_then_off: an own module that was online before the merge and knocked offline
        //      without a reason by merge_section -> switched back on.
        //    - merged Thruster: brought by the merged Assembly offline without a reason -> switched on.
        let mut game = wakes_up(vec![Find {
            outside: vec![("Thruster", "y-")],
            ..assembly("keeper", "Keeper", BAY, vec![(LEAP, 1), (BOOSTER, 1)])
        }]);
        game.ship.wall = |_, _| false;
        let (own_off_id, own_on_then_off_id) = {
            let outfit = game.outfit.as_mut().unwrap();
            outfit.merged_stays_off = Some(0.0);
            let off_id = outfit.fit("Scanner", "", 0.0, f64::INFINITY);
            let on_id = outfit.fit("Tractor", "", 0.0, 0.0);
            outfit.merge_turns_off_own.push(on_id);
            (off_id, on_id)
        };

        execute_creche_exit(&mut game, true, false, false, true, &mut ExecContext::new(0.0, &options()))
            .await
            .unwrap();
        assert!(is_out(&game), "creche_exit must reach outside, ended {:?}", game.ship.position);

        let listed = game.call("list_modules", json!({})).await.unwrap();
        let mods = listed["modules"].as_array().unwrap();
        let find_mod = |id: u64| mods.iter().find(|m| m["module_id"] == json!(id)).unwrap();
        assert_eq!(find_mod(own_off_id)["online"], json!(false), "pre-merge offline own module must stay off");
        assert_eq!(
            find_mod(own_on_then_off_id)["online"],
            json!(true),
            "own module that was online before merge and went off with merge must come back online"
        );
        let thruster_ids: Vec<u64> = mods
            .iter()
            .filter(|m| m["type_name"] == "Thruster")
            .filter_map(|m| m["module_id"].as_u64())
            .collect();
        assert!(
            mods.iter().any(|m| m["type_name"] == "Thruster" && m["online"] == json!(true)),
            "merged Thruster must be switched online: {mods:?}"
        );

        let online_calls: Vec<u64> = game
            .ship
            .mock
            .history()
            .iter()
            .filter(|c| c.command == "set_module_online" && c.arguments["online"] == json!(true))
            .filter_map(|c| c.arguments["module_id"].as_u64())
            .collect();
        assert!(
            online_calls.iter().any(|id| thruster_ids.contains(id)),
            "expected set_module_online(online=true) for merged Thruster {thruster_ids:?}, got {online_calls:?}"
        );
        assert!(
            online_calls.contains(&own_on_then_off_id),
            "expected set_module_online(online=true) for own module knocked off by merge ({own_on_then_off_id}), got {online_calls:?}"
        );
        assert!(
            !online_calls.contains(&own_off_id),
            "must never send set_module_online(online=true) for pre-merge offline own module ({own_off_id}), got {online_calls:?}"
        );

        // Verify merged_modules_work did not keep waiting for own_off_id after the merged Thruster
        // and re-offlined module were switched on.
        let history = game.ship.mock.history();
        let merge_idx = history.iter().position(|c| c.command == "merge_section").unwrap();
        let after_merge = &history[merge_idx + 1..];
        let switch_idx = after_merge
            .iter()
            .position(|c| {
                c.command == "set_module_online"
                    && c.arguments["online"] == json!(true)
                    && c.arguments["module_id"]
                        .as_u64()
                        .is_some_and(|id| thruster_ids.contains(&id))
            })
            .unwrap();
        let after_switch = &after_merge[switch_idx + 1..];
        let end_wait_idx = after_switch
            .iter()
            .position(|c| matches!(c.command.as_str(), "list_cargo" | "install_module" | "list_markers"))
            .unwrap_or(after_switch.len());
        let polls_after_switch = after_switch[..end_wait_idx]
            .iter()
            .filter(|c| c.command == "list_modules")
            .count();
        assert!(
            polls_after_switch <= 3,
            "merged_modules_work must not wait for pre-merge offline own module (polled {polls_after_switch} times)"
        );

        // 2. Two merges in a row (take_all = true):
        //    The ship already has an online Thruster so Merge 1's merged_modules_work returns early
        //    while Merge 1's newly merged modules are still offline (refused for 20 s). Merge 2
        //    begins while Merge 1's modules are still offline without a reason: Merge 1's modules
        //    must NOT be added to leave_off and must come online, while pre-merge own_off stays off.
        let mut game2 = wakes_up(vec![
            Find {
                outside: vec![("Thruster", "y-"), (BOOSTER, "y-")],
                ..assembly("keeper-1", "Keeper", BAY, vec![(LEAP, 1)])
            },
            Find {
                outside: vec![("Thruster", "y-")],
                ..assembly("keeper-2", "Keeper", [3_600.0, 0.0, 800.0], vec![])
            },
        ]);
        game2.ship.wall = |_, _| false;
        let own_off2 = {
            let outfit = game2.outfit.as_mut().unwrap();
            outfit.merged_stays_off = Some(20.0);
            outfit.fit("Thruster", "y-", 0.0, 0.0);
            outfit.fit("Scanner", "", 0.0, f64::INFINITY)
        };
        let opts2 = options();
        execute_creche_exit(&mut game2, true, false, true, true, &mut ExecContext::new(0.0, &opts2))
            .await
            .unwrap();
        assert!(is_out(&game2), "two-merge creche_exit must reach outside");
        assert_eq!(game2.outfit.as_ref().unwrap().merged.len(), 2, "expected both assemblies to merge");

        let listed2 = game2.call("list_modules", json!({})).await.unwrap();
        let mods2 = listed2["modules"].as_array().unwrap();
        assert_eq!(
            mods2.iter().find(|m| m["module_id"] == json!(own_off2)).unwrap()["online"],
            json!(false),
            "pre-merge offline own module must stay off across two merges"
        );
        // Every module brought by Merge 1 and Merge 2 (Thrusters, Leap Booster, Spare Guns) came online.
        for m in mods2.iter().filter(|m| m["module_id"] != json!(own_off2)) {
            assert_eq!(
                m["online"],
                json!(true),
                "module from Merge 1 or Merge 2 must not be mistaken for pre-merge offline own module: {m}"
            );
        }
        assert!(
            !game2.ship.mock.history().iter().any(|c| {
                c.command == "set_module_online"
                    && c.arguments["module_id"] == json!(own_off2)
                    && c.arguments["online"] == json!(true)
            }),
            "must never send set_module_online(online=true) for own_off2"
        );
        // Saved CrecheProgress preserves leave_off for restarts, and legacy JSON without leave_off loads cleanly.
        let saved2: CrecheProgress = opts2.progress.get();
        assert_eq!(saved2.leave_off, Some(vec![own_off2.to_string()]));
        let legacy: CrecheProgress = serde_json::from_value(json!({"outfitted": true})).unwrap();
        assert!(legacy.outfitted && legacy.leave_off.is_none());

        // 3. Post-outfit resume with persisted leave_off sends zero set_module_online calls and does
        //    not wait for the pre-merge offline own module.
        let mut game_post = wakes_up(vec![]);
        game_post.ship.wall = |_, _| false;
        let post_off_id = game_post.outfit.as_mut().unwrap().fit("Scanner", "", 0.0, f64::INFINITY);
        let opts_post = options();
        opts_post.progress.set(&CrecheProgress {
            outfitted: true,
            has_leap: true,
            leaps_fitted: 1,
            leaps_in_cargo: 0,
            boosters: 1,
            boosters_in_cargo: 0,
            fuel: json!({"fuel": 900.0, "fuel_capacity": 1500.0}),
            outfit_note: None,
            leave_off: Some(vec![post_off_id.to_string()]),
            collect_report: None,
        });
        execute_creche_exit(&mut game_post, true, false, false, true, &mut ExecContext::new(0.0, &opts_post))
            .await
            .unwrap();
        assert!(is_out(&game_post));
        assert_eq!(
            game_post
                .ship
                .mock
                .history()
                .iter()
                .filter(|c| c.command == "set_module_online")
                .count(),
            0,
            "resumed post-outfit switch_on must send zero set_module_online calls for persisted leave_off"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn creche_exit_collect_stops_at_count_and_all_reports_limit_and_may_drop() {
        let opts = options();

        // 1. collect {"Leap": 2} with 3 Keeper Assemblies each holding 1 Leap:
        //    merges the first 2, leaves keeper-3 untouched, and reports collected/aboard/left.
        let mut game_count = wakes_up(vec![
            assembly("keeper-1", "Keeper", BAY, vec![(LEAP, 1), (BOOSTER, 1)]),
            assembly("keeper-2", "Keeper", [4_200.0, 0.0, 800.0], vec![(LEAP, 1), (BOOSTER, 1)]),
            assembly("keeper-3", "Keeper", [4_800.0, 0.0, 800.0], vec![(LEAP, 1), (BOOSTER, 1)]),
        ]);
        game_count.ship.fuel_kg = 982.0;
        let steps_count = parse_mission_str(r#"[{"do": "creche_exit", "collect": {"Leap": 2}}]"#).unwrap();
        let outcomes = Box::pin(run_mission(&mut game_count, &steps_count, &opts)).await.unwrap();
        assert!(is_out(&game_count), "ended {:?}", game_count.ship.position);
        assert_eq!(game_count.outfit.as_ref().unwrap().merged, vec!["keeper-1", "keeper-2"]);
        let out = &outcomes.steps[0].detail;
        assert_eq!(out["collected"]["Leap"], json!(2), "{out}");
        assert_eq!(out["aboard"]["Leap"], json!(2), "{out}");
        assert_eq!(out["limit_reached"], json!("target_met"), "{out}");
        let left = out["left"].as_array().expect("left array");
        assert!(
            left.iter().any(|entry| entry["id"] == "keeper-3" && entry["reason"] == "target_met"),
            "keeper-3 must be listed as left with target_met: {left:?}"
        );

        // 2. collect {"Leap": "all"} at the exterior limit (15/15) without may_drop:
        //    uninstalls zero modules, reports would_drop, and lists remaining Assemblies with reason.
        let mut game_all = wakes_up(vec![
            assembly("keeper-1", "Keeper", BAY, vec![(LEAP, 1), (BOOSTER, 1)]),
        ]);
        game_all.ship.position = there(BAY);
        game_all.ship.fuel_kg = 982.0;
        {
            let outfit = game_all.outfit.as_mut().unwrap();
            outfit.fit(LEAP, "", 0.0, 0.0);
            outfit.fit("Thruster", "y-", 0.0, 0.0);
            outfit.fit(BOOSTER, "y-", 0.0, 0.0);
            for _ in 0..10 {
                outfit.fit("Cutting Laser", "x+", 0.0, 0.0);
            }
            for _ in 0..3 {
                outfit.fit("Spare Gun", "up", 0.0, f64::INFINITY);
            }
        }
        let steps_all = parse_mission_str(r#"[{"do": "creche_exit", "collect": {"Leap": "all"}}]"#).unwrap();
        let outcomes_all = Box::pin(run_mission(&mut game_all, &steps_all, &opts)).await.unwrap();
        assert!(is_out(&game_all), "ended {:?}", game_all.ship.position);
        assert!(
            game_all
                .ship
                .mock
                .history()
                .iter()
                .all(|c| c.command != "uninstall_module"),
            "without may_drop, creche_exit must uninstall nothing on its own"
        );
        let out_all = &outcomes_all.steps[0].detail;
        assert_eq!(out_all["limit_reached"], json!("exterior_limit"), "{out_all}");
        assert!(
            out_all["would_drop"].as_array().is_some_and(|a| !a.is_empty()),
            "must report which modules would have to go: {out_all}"
        );
        let left_all = out_all["left"].as_array().expect("left array");
        assert!(
            left_all.iter().any(|entry| {
                entry["id"] == "keeper-1"
                    && entry["reason"].as_str().is_some_and(|r| r.contains("exterior_limit"))
            }),
            "keeper-1 must be left with exterior_limit reason: {left_all:?}"
        );

        // 3. collect {"Leap": "all"} with may_drop: ["Headlight"] drops online Headlight modules
        //    to make room below the exterior limit, merges keeper-1, and exits.
        let mut game_drop = wakes_up(vec![
            assembly("keeper-1", "Keeper", BAY, vec![(LEAP, 1), (BOOSTER, 1)]),
        ]);
        game_drop.ship.fuel_kg = 982.0;
        {
            let outfit = game_drop.outfit.as_mut().unwrap();
            outfit.fit(LEAP, "", 0.0, 0.0);
            outfit.fit("Thruster", "y-", 0.0, 0.0);
            outfit.fit(BOOSTER, "y-", 0.0, 0.0);
            for _ in 0..8 {
                outfit.fit("Cutting Laser", "x+", 0.0, 0.0);
            }
            for _ in 0..5 {
                outfit.fit("Headlight", "up", 0.0, 0.0);
            }
        }
        let steps_drop = parse_mission_str(
            r#"[{"do": "creche_exit", "collect": {"Leap": "all"}, "may_drop": ["Headlight"]}]"#,
        )
        .unwrap();
        let outcomes_drop = Box::pin(run_mission(&mut game_drop, &steps_drop, &opts)).await.unwrap();
        assert!(is_out(&game_drop), "ended {:?}", game_drop.ship.position);
        assert_eq!(game_drop.outfit.as_ref().unwrap().merged, vec!["keeper-1"]);
        assert_eq!(outcomes_drop.steps[0].detail["collected"]["Leap"], json!(1), "{}", outcomes_drop.steps[0].detail);

        // 4. Ship at 14/15 exterior modules without may_drop docking with an Assembly that adds 4
        //    exterior modules (after = 18, limit = 15, excess = 3) reports 3 modules in would_drop.
        let mut game_excess = wakes_up(vec![
            assembly("keeper-1", "Keeper", BAY, vec![(LEAP, 1), (BOOSTER, 1)]),
        ]);
        game_excess.ship.fuel_kg = 982.0;
        {
            let outfit = game_excess.outfit.as_mut().unwrap();
            outfit.fit(LEAP, "", 0.0, 0.0);
            outfit.fit("Thruster", "y-", 0.0, 0.0);
            outfit.fit(BOOSTER, "y-", 0.0, 0.0);
            for _ in 0..12 {
                outfit.fit("Cutting Laser", "x+", 0.0, 0.0);
            }
        }
        let outcomes_excess = Box::pin(run_mission(&mut game_excess, &steps_all, &opts)).await.unwrap();
        assert!(is_out(&game_excess), "ended {:?}", game_excess.ship.position);
        let out_excess = &outcomes_excess.steps[0].detail;
        assert_eq!(out_excess["limit_reached"], json!("exterior_limit"), "{out_excess}");
        assert_eq!(
            out_excess["would_drop"].as_array().map(Vec::len),
            Some(3),
            "must report all 3 modules required to clear excess=3: {out_excess}"
        );
    }

    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn a_ship_with_a_leap_flies_by_the_known_points_when_the_hook_has_no_route_to_the_exit_mouth() {
        for (name, reply) in [
            ("clear", gmind_mission::DetourReply::Clear),
            ("unknown", gmind_mission::DetourReply::UnknownSite),
        ] {
            // The deck stands between the bay and the mouth.
            let mut game = wakes_up(vec![]);
            (game.outfit, game.ship.position) = (None, there(BAY));
            (game.ship.sun_k, game.ship.sunny_k, game.ship.shade_k) = (666.0, 120.0, 2.7);
            game.ship.rock = Some((there([3_500.0, 600.0, 800.0]), 300.0));
            let reply = serde_json::to_string(&reply).unwrap();
            let (hook, asked) = noting_hook(name, &reply, &reply);
            let opts = RunOptions { detour_hook: Some(hook), ..options() };
            *opts.last_sunlit_k.lock().unwrap() = Some((game.ship.system_id(), there(BAY), 666.0));
            let ways = Ways { out: WAY_OUT.map(there).to_vec(), ..Ways::default() };
            leave(&mut game, &ways, POINT_GAP_M, true, &mut ExecContext::new(0.0, &opts)).await.unwrap();
            asked();
            assert!(norm(sub(game.ship.position, there(WAY_OUT[2]))) < 1_000.0, "{name}: {:?}", game.ship.position);
        }
    }

    /// A hook with one answer to its first query and one to all others, and the places it was asked the way to.
    #[cfg(unix)]
    fn noting_hook(name: &str, first: &str, then: &str) -> (gmind_mission::WaypointDetourHook, impl Fn() -> Vec<Vec3>) {
        let file = std::env::temp_dir().join(format!("gmind-asked-{name}-{}", std::process::id()));
        let _ = std::fs::remove_file(&file);
        let at = file.display();
        let script = format!("[ -e {at} ] && say='{then}' || say='{first}'; {{ cat; echo; }} >> {at}; echo \"$say\"");
        let hook = gmind_mission::WaypointDetourHook::from_command(
            vec!["sh".into(), "-c".into(), script],
            Duration::from_secs(5),
        );
        let asked = move || {
            let lines = std::fs::read_to_string(&file).unwrap();
            let _ = std::fs::remove_file(&file);
            let queries = lines.lines().filter(|line| !line.is_empty());
            queries.map(|line| parse_vec3(&serde_json::from_str::<Value>(line).unwrap()["to"]).unwrap()).collect()
        };
        (hook, asked)
    }

    /// Builds a rotated, shifted Creche 01 game backed by the built-in `known_way("Creche 01")`
    /// plan (no overlay coordinates required).
    fn creche_01_game(respawn_local: Vec3, finds: Vec<Find>) -> CrecheGame {
        let plan = known_way("Creche 01").expect("built-in Creche 01 plan");
        let docks: Vec<Dock> = finds
            .iter()
            .map(|f| Dock {
                id: f.id,
                place: f.place,
                lane: "connect",
                ready: [1, 1],
                closes: |_| true,
                hold: Vec::new(),
            })
            .collect();
        let mut ship = LeapGame::new(there(respawn_local), there(plan.way_in[0]), 0.0);
        ship.fuel_kg = 491.0;
        let mut outfit = Outfit::new(finds);
        outfit.hull = (0..360)
            .map(|n| there([15.0 * f64::from(n), 40.0, 10.0]))
            .collect();
        for box_ref in &plan.hull {
            outfit.hull[box_ref.number] = there(box_ref.centre);
        }
        let mut game = CrecheGame::new(ship, docks).with_outfit(outfit);
        game.hull_type = "Creche 01";
        game.stops_in_reach = true;
        game
    }

    #[tokio::test(start_paused = true)]
    async fn creche_bay_reaches_keeper_assembly_from_three_respawn_places_without_docking_or_leaving() {
        let plan = known_way("Creche 01").expect("built-in Creche 01 plan");
        let bay_near = [-5_900.0, 120.0, 320.0];
        let bay_far = [-6_200.0, 240.0, 340.0];
        let steps = parse_mission_str(r#"[{"do": "creche_bay"}]"#).unwrap();
        let opts = RunOptions::by(LocalOverlay::default());

        let respawn_cases: [(&str, Vec3, bool); 3] = [
            ("starting_pocket", [50.0, -650.0, 70.0], false),
            ("mid_corridor_pocket", [-1_420.0, -410.0, 160.0], false),
            ("walled_off_first_waypoint", [-600.0, -100.0, 100.0], true),
        ];

        for (label, respawn_local, block_first_wp) in respawn_cases {
            let finds = vec![
                assembly("stranger-hull", "Unknown", [-1_500.0, -150.0, 140.0], vec![]),
                assembly("keeper-near", "Keeper", bay_near, vec![("Leap", 1)]),
                assembly("keeper-far", "Keeper", bay_far, vec![("Leap Booster", 2)]),
                Find {
                    id: "bay-container",
                    owner: "Unknown",
                    place: there([-5_700.0, 0.0, 310.0]),
                    cargo: vec![("Leap", 1)],
                    outside: vec![],
                },
            ];
            let mut game = creche_01_game(respawn_local, finds);
            if block_first_wp {
                // Deck plane at local y = -350 (remember there([x,y,z]) = [500000+z, x, y]):
                // respawn (-100) and way_in[1..=3] (-252, -20, -46) sit above the deck, while
                // nearest waypoint way_in[0] (-534) sits 184 m below it, so fly_on(way_in[0])
                // halts at the deck (> MISSED_M) and Way::go_on advances cleanly to way_in[1].
                game.ship.wall = |[_, _, from_y], [_, _, to_y]| (from_y > -350.0) != (to_y > -350.0);
            }

            let out = Box::pin(run_mission(&mut game, &steps, &opts))
                .await
                .unwrap_or_else(|e| panic!("{label}: creche_bay failed: {e:#}"));
            assert_eq!(out.steps.len(), 1, "{label}: expected 1 step result");
            let detail = &out.steps[0].detail;
            assert_eq!(detail["assembly"], "keeper-near", "{label}: {detail}");
            assert_eq!(
                detail["assemblies"],
                json!(["keeper-near", "keeper-far"]),
                "{label}: {detail}"
            );
            assert_eq!(detail["already_in_sight"], false, "{label}: {detail}");
            assert!(
                detail["waypoints_flown"].as_u64().unwrap_or(0) >= 1,
                "{label}: expected at least one way_in leg flown: {detail}"
            );
            let dist_to_keeper = norm(sub(game.ship.position, there(bay_near)));
            assert!(
                dist_to_keeper <= 3_000.0,
                "{label}: must stop with Keeper Assembly in sight, got {dist_to_keeper:.0} m"
            );
            let dist_to_exit = norm(sub(game.ship.position, there(*plan.way_out.last().unwrap())));
            assert!(
                dist_to_exit > 5_000.0,
                "{label}: must stop in the bay without flying way_out (exit dist {dist_to_exit:.0} m)"
            );
            assert!(!game.is_docked(), "{label}: must not dock");
            let outfit = game.outfit.as_ref().unwrap();
            assert!(outfit.merged.is_empty(), "{label}: must not merge with any Assembly");
            assert!(outfit.looted.is_empty(), "{label}: must not loot any container");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn creche_bay_returns_immediately_when_keeper_assembly_is_already_in_sight() {
        let bay_near = [-5_900.0, 120.0, 320.0];
        let mut game = creche_01_game(
            [-5_500.0, -40.0, 315.0],
            vec![assembly("keeper-near", "Keeper", bay_near, vec![])],
        );
        let steps = parse_mission_str(r#"[{"do": "creche_bay"}]"#).unwrap();
        let out = Box::pin(run_mission(&mut game, &steps, &RunOptions::by(LocalOverlay::default())))
            .await
            .unwrap();
        assert_eq!(out.steps.len(), 1);
        let detail = &out.steps[0].detail;
        assert_eq!(detail["assembly"], "keeper-near");
        assert_eq!(detail["assemblies"], json!(["keeper-near"]));
        assert_eq!(detail["already_in_sight"], true);
        assert_eq!(detail["waypoints_flown"], 0);
        assert!(game.ship.flown_from.is_empty(), "must not fly when Keeper is already in sight");
        assert!(game.outfit.as_ref().unwrap().merged.is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn creche_bay_fails_clearly_when_unknown_or_no_keeper_assembly_in_sight() {
        let steps = parse_mission_str(r#"[{"do": "creche_bay"}]"#).unwrap();
        let opts = RunOptions::by(LocalOverlay::default());

        // Known Creche 01 with only a non-Keeper Assembly: flies way_in and reports no Keeper.
        let mut empty_bay = creche_01_game(
            [50.0, -650.0, 70.0],
            vec![assembly("stranger-hull", "Unknown", [-5_900.0, 120.0, 320.0], vec![])],
        );
        let err = Box::pin(run_mission(&mut empty_bay, &steps, &opts))
            .await
            .expect_err("must fail when no Keeper Assembly is in sight after way_in");
        assert!(
            format!("{err:#}").contains("no Keeper Assembly in sight after flying"),
            "{err:#}"
        );

        // Unknown creche hull with no tutorial marker: fails cleanly without flying.
        let mut unknown = creche_01_game([50.0, -650.0, 70.0], vec![]);
        unknown.hull_type = "Mystery Creche 99";
        let err = Box::pin(run_mission(&mut unknown, &steps, &opts))
            .await
            .expect_err("must fail when creche hull is unknown and has no marker");
        assert!(
            format!("{err:#}").contains("no Keeper Assembly in sight and no way in is known"),
            "{err:#}"
        );
    }
}

mod fit_tests {
    use gmind_client::GameError;
    use gmind_mission::resolve::find_cargo_item;
    use gmind_mission::step::{ExteriorSpot, InteriorSpot};
    use gmind_mission::exec::ExecContext;
    use gmind_mission::overlay::CrechePlan;
    use gmind_mission::step::ModuleTarget;
    use std::collections::{BTreeMap, BTreeSet};
    use anyhow::Result;
    use ghost_world::shapes::{Vec3, add, cross, dot, norm, normalize, scale, sub};
    use gmind_client::GhostClient;
    use gmind_mission::resolve::parse_vec3;
    use gmind_mission::safety::{SafetyLimits, SafetySnapshot, read_safety_snapshot};
    use gmind_mission::step::{MissionStep, Step};
    use serde_json::{Value, json};
    use std::collections::HashSet;
    use std::sync::Arc;
    use std::time::Duration;
    use gmind_mission::exec::fit::*;
    use gmind_testgame::creche_game::{CrecheGame, Outfit};
    use gmind_testgame::leap_game::LeapGame;
    use gmind_mission::runner::{RunOptions, run_mission, run_steps};
    use gmind_mission::step::parse_mission_str;
    use gmind_client::MockClient;

    type Generator = fn(f64) -> f64;

    /// A ship on which 0.36 MW are in use, with a Railgun that needs 2.61 MW in the hold or aboard and off.
    fn ship(is_aboard: bool, generator: Generator) -> CrecheGame {
        let mut outfit = Outfit::new(Vec::new());
        outfit.generator = generator;
        outfit.fit("Extractor", "", 0.0, 0.0);
        outfit.fit("Leap", "", 0.0, 0.0);
        if is_aboard {
            outfit.fit("Railgun", "up", 0.0, f64::INFINITY);
        } else {
            outfit.stow("Railgun", 1, 0.0);
        }
        let ship = LeapGame::new([2.0e12, 0.0, 0.0], [0.0; 3], 0.0);
        CrecheGame::new(ship, Vec::new()).with_outfit(outfit)
    }

    /// Whether the Railgun works when some more time has gone by, in which the breaker can trip.
    async fn fires(game: &mut CrecheGame) -> bool {
        game.ship.pass(10.0).await;
        game.call("list_modules", json!({})).await.unwrap();
        game.outfit.as_ref().unwrap().working(game.ship.time_s).iter().any(|module| module.0 == "Railgun")
    }

    #[tokio::test(start_paused = true)]
    async fn a_module_comes_online_when_the_generator_can_feed_it() {
        const SHORT: &str = "\"Railgun\" needs 2.61 MW, and 0.36 of the generator's";
        let steps = [
            (false, json!([{"do": "install_exterior", "type": "Railgun"}])),
            (false, json!([{"do": "install", "type": "Railgun"}])),
            (true, json!([{"do": "set_module_online", "module": "Railgun", "online": true}])),
        ];
        // 2.97 MW are there at once, after 48.5 s of cooling, never, not for long enough, or need not be there.
        let cases: [(Generator, [f64; 2], Option<&str>); 5] = [
            (|_| 2.98, [0.0, 3.0], None),
            (|s| 2.0 + 0.02 * s, [48.5, 51.5], None),
            (|_| 1.85, [18.0, 23.0], Some("1.85 MW are in use")),
            (|s| (2.0 + 0.02 * s).min(2.5), [43.0, 48.0], Some("2.50 MW are in use")),
            (|_| 0.0, [0.0, 3.0], None),
        ];
        for (is_aboard, step) in &steps {
            let step = parse_mission_str(&step.to_string()).unwrap();
            for (generator, [from_s, to_s], refused) in cases {
                let mut game = ship(*is_aboard, generator);
                let done = run_steps(&mut game, &step, &RunOptions::default()).await;
                let took_s = game.ship.time_s;
                assert!((from_s..to_s).contains(&took_s), "{step:?} took {took_s} s, not {from_s} to {to_s}");
                assert_eq!(fires(&mut game).await, refused.is_none(), "{step:?} after {took_s} s");
                if let Some(numbers) = refused {
                    let err = format!("{:#}", done.unwrap_err());
                    assert!(err.contains(&format!("{SHORT} {numbers}")), "{err}");
                } else {
                    done.unwrap();
                }
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_module_that_works_or_is_switched_off_needs_no_more_power() {
        for online in [true, false] {
            let mut game = ship(false, |_| 0.4);
            let step = json!([{"do": "set_module_online", "module": "Extractor", "online": online}]).to_string();
            run_mission(&mut game, &parse_mission_str(&step).unwrap(), &RunOptions::default()).await.unwrap();
            assert!(game.ship.time_s < 3.0, "{} s", game.ship.time_s);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_module_stays_in_the_hold_when_the_generator_cannot_feed_it() {
        for (generator, fits) in [((|_| 1.85) as Generator, false), (|_| 16.6, true)] {
            for is_outside in [true, false] {
                let mut game = ship(false, generator);
                let item = find_cargo_item(&mut game, "Railgun").await.unwrap().unwrap();
                if is_outside {
                    assert_eq!(fit_outside(&mut game, &item, None, None).await.is_ok(), fits);
                } else {
                    fit_collected(&mut game, &json!({"items": [{"type_name": "Railgun"}]})).await;
                }
                assert_eq!(fires(&mut game).await, fits);
                assert_eq!(find_cargo_item(&mut game, "Railgun").await.unwrap().is_some(), !fits);
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn the_ship_is_looked_after_while_the_game_lists_its_sections_after_a_detach() {
        use gmind_client::HullSince;
        let (limits, overlay) = (gmind_mission::SafetyLimits::default(), gmind_mission::LocalOverlay::default());
        // A look of the telemetry reads the ship, then builds the world state from that. Returns the turn radius in it.
        let look = async |game: &mut CrecheGame, cache: &mut gmind_mission::StaggeredPollCache| {
            let from_s = game.ship.time_s;
            let (snap, extras) = gmind_mission::read_live_tick_batch(game, &limits, cache).await.unwrap();
            let world = gmind_mission::build_live_world_state_from_tick(game, &snap, &extras, &overlay, cache).await;
            let took_s = game.ship.time_s - from_s;
            assert!(took_s < 2.0 + game.modules_take_s, "a look took {took_s} s");
            game.ship.pass(1.0).await;
            world.turn_radius_m
        };
        // How long the game takes over the Sections and over the modules, whether it has listed the hull since an earlier
        // detach, and whether the server refuses this one late.
        for (sections_take_s, modules_take_s, hull, fails) in [
            (20.0, 0.0, HullSince::Cut, false),
            (60.0, 0.0, HullSince::Cut, false),
            (60.0, 0.0, HullSince::Listed, false),
            (20.0, 10.0, HullSince::Cut, false),
            (20.0, 0.0, HullSince::Cut, true),
        ] {
            let case = format!("Sections {sections_take_s} s, modules {modules_take_s} s, {hull:?}, fails: {fails}");
            let mut game = ship(false, |_| 16.6);
            let outfit = game.outfit.as_mut().unwrap();
            outfit.fit_into(8, "Cargo Hold");
            outfit.detach_fails = fails;
            game.sections_take_s = sections_take_s;
            let mut cache = gmind_mission::StaggeredPollCache::default();
            let looks = sections_take_s as usize + 10;
            for _ in 0..looks {
                look(&mut game, &mut cache).await;
            }
            assert_eq!((game.sections_asked.get(), game.kept().unwrap().sections.len()), (1, 2), "{case}");
            // (the test game does not tell of which type the root is, so it counts as the slowest)
            assert_eq!(game.kept().unwrap().turn_radius_m.as_ref().unwrap().1, 26.65, "{case}");
            game.kept().unwrap().turn_radius_m.as_mut().unwrap().1 = 8.62;

            let params = DetachSectionParams {
                section_id: Some(8),
                module_id: None,
                connector_id: None,
                confirm: true,
                expected_sections_leaving: Some(1),
                expected_section_ids: &[8],
                allow_groups_lost: false,
                allow_links_cut: false,
            };
            game.kept().unwrap().hull = hull;
            game.modules_take_s = modules_take_s;
            let options = RunOptions::default();
            let mut ctx = ExecContext::new(0.0, &options);
            let (from_s, looked) = (game.ship.time_s, game.ship.calls["get_ship_state"]);
            let out = execute_detach_section(&mut game, &params, &mut ctx).await.unwrap();
            let took_s = game.ship.time_s - from_s;
            if hull == HullSince::Listed {
                // The connector comes from a new list, and the ship is looked after until it is there.
                let looks = game.ship.calls["get_ship_state"] - looked;
                assert!(took_s >= sections_take_s && looks as f64 > took_s / 3.0, "{case}: {looks} looks in {took_s} s");
                game.kept().unwrap().turn_radius_m.as_mut().unwrap().1 = 8.62;
            } else {
                assert!(modules_take_s > 0.0 || took_s < 20.0, "{case}: the detach took {took_s} s");
            }
            assert_eq!((&out["confirmed"], out["reason"].is_null()), (&json!(!fails), !fails), "{case}: {out}");
            let left: &[u64] = if fails { &[7, 8] } else { &[7] };
            assert_eq!(game.outfit.as_ref().unwrap().section_ids(), left, "{case}");
            assert_eq!(game.kept().unwrap().sections.len(), left.len(), "{case}: a detach that failed can be tried again");

            // As after `dock_changed` or a step that changes the fit.
            cache.invalidate_modules();
            for _ in 0..looks {
                let radius_m = look(&mut game, &mut cache).await;
                let is_listed = game.kept().unwrap().hull == HullSince::Listed;
                assert!(radius_m == if is_listed { 26.65 } else { 8.62 }, "{case}: {radius_m} m, listed: {is_listed}");
            }
            assert_eq!(game.kept().unwrap().hull, HullSince::Listed, "{case}");
            assert_eq!(game.kept().unwrap().sections.len(), left.len(), "{case}");
            // The pilot may change the hull in the game itself, so the list is asked for again within a minute or so.
            let asked = game.sections_asked.get();
            for _ in 0..looks + 65 {
                look(&mut game, &mut cache).await;
            }
            assert!(game.sections_asked.get() > asked, "{case}: the list was not asked for again");
            // Sections that came may have changed the root, so the ship counts as slow until the list is there.
            game.kept().unwrap().turn_radius_m.as_mut().unwrap().1 = 8.62;
            game.kept().unwrap().note_grown();
            assert_eq!(look(&mut game, &mut cache).await, 26.65, "{case}");
            assert_eq!(game.ship.calls.get("list_sections"), None, "{case}: asked where the ship is flown");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_merge_tells_which_sections_it_brought_and_the_ship_is_looked_after_meanwhile() {
        use gmind_testgame::creche_game::{Dock, Find};
        for (sections_take_s, modules_take_s) in [(20.0, 0.0), (55.0, 0.0), (20.0, 10.0)] {
            let case = format!("Sections {sections_take_s} s, modules {modules_take_s} s");
            let place = [2.0e12, 0.0, 0.0];
            // Only the first of the three Sections carries a module.
            let outside = vec![("Thruster", "y-")];
            let mut outfit = Outfit::new(vec![Find { id: "piece", owner: "Keeper", place, cargo: Vec::new(), outside }]);
            outfit.pieces.insert("piece", 3);
            let dock = Dock { id: "piece", place, lane: "connect", ready: [1, 1], closes: |_| true, hold: Vec::new() };
            let mut game = CrecheGame::new(LeapGame::new(place, [0.0; 3], 0.0), vec![dock]).with_outfit(outfit);
            game.set_docked(Some(0));
            (game.sections_take_s, game.modules_take_s) = (sections_take_s, modules_take_s);

            let options = RunOptions::default();
            let mut ctx = ExecContext::new(0.0, &options);
            let from_s = game.ship.time_s;
            let out = execute_merge_section(&mut game, None, None, false, &mut ctx).await.unwrap();
            let took_s = game.ship.time_s - from_s;
            assert_eq!((&out["new_section_ids"], &out["reason"]), (&json!([101, 102, 103]), &Value::Null), "{case}");
            // One list from before the merge. The game shows what was merged after 33 s.
            assert!(took_s < 3.0 * sections_take_s + 15.0, "{case}: the merge took {took_s} s");
            let looks = game.ship.calls["get_ship_state"];
            assert!(looks as f64 > took_s / 3.0, "{case}: {looks} looks in {took_s} s");
            assert_eq!(game.kept().unwrap().hull, gmind_client::HullSince::Listed, "{case}");
            let joint = merged_joint(&mut game, &[101, 102, 103], &mut ctx).await.unwrap();
            assert_eq!(joint, (101, 1), "{case}");
            assert_eq!(game.ship.calls.get("list_sections"), None, "{case}: asked where the ship is flown");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_merge_after_boarding_the_piece_cut_off_tells_only_of_what_it_brought() {
        use gmind_client::HullSince;
        use gmind_testgame::creche_game::{Dock, Find};
        for is_raw in [false, true] {
            let place = [2.0e12, 0.0, 0.0];
            let outside = vec![("Thruster", "y-")];
            let mut outfit = Outfit::new(vec![Find { id: "piece", owner: "Keeper", place, cargo: Vec::new(), outside }]);
            outfit.pieces.insert("piece", 1);
            let dock = Dock { id: "piece", place, lane: "connect", ready: [1, 1], closes: |_| true, hold: Vec::new() };
            let mut game = CrecheGame::new(LeapGame::new(place, [0.0; 3], 0.0), vec![dock]).with_outfit(outfit);
            game.set_docked(Some(0));
            game.sections_take_s = 20.0;
            game.ship.other_ship = LeapGame::with_two_ships().await.other_ship;
            game.ship.others.push(("2", add(place, [300.0, 0.0, 0.0]), 0.0));
            {
                // As after a detach from the ship that the pilot then leaves. No telemetry runs beside these steps.
                let mut kept = game.kept().unwrap();
                kept.note_sections(&json!({"sections": [{"section_id": 1, "root": true}, {"section_id": 2}]}), 0);
                kept.note_cut_ordered();
                kept.note_cut(&[2]);
                assert_eq!((kept.hull, kept.sections.len()), (HullSince::Cut, 1));
            }
            let options = RunOptions { allow_raw_call: true, ..RunOptions::default() };
            let step = if is_raw {
                json!([{"do": "call", "command": "board_ship", "arguments": {"ball_id": 2}}])
            } else {
                json!([{"do": "board_ship", "target": "2", "allow_no_hatch": true}])
            };
            run_mission(&mut game, &parse_mission_str(&step.to_string()).unwrap(), &options).await.unwrap();
            assert_eq!(game.ship.ship.item_id, 2, "raw: {is_raw}");
            let mut ctx = ExecContext::new(0.0, &options);
            let out = execute_merge_section(&mut game, None, None, false, &mut ctx).await.unwrap();
            assert_eq!((&out["new_section_ids"], &out["reason"]), (&json!([101]), &Value::Null), "raw: {is_raw}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_merge_says_so_when_its_sections_do_not_show() {
        let sections = |ids: &[u64]| json!({"sections": ids.iter().map(|id| json!({"section_id": id})).collect::<Vec<_>>()});
        for (after, new) in [(sections(&[100, 200]), json!([200])), (sections(&[100]), json!([]))] {
            let mut client = MockClient::new();
            client.push_reply("list_sections", sections(&[100]));
            client.set_default("list_sections", after);
            client.set_default("get_merge_preview", json!({"mergeable": true, "module_count": 1}));
            client.set_default("merge_section", json!({"merged": "asm-1", "modules": 1}));
            let options = RunOptions::default();
            let mut ctx = ExecContext::new(0.0, &options);
            let out = execute_merge_section(&mut client, None, None, false, &mut ctx).await.unwrap();
            assert_eq!((&out["new_section_ids"], out["reason"].is_null()), (&new, new != json!([])), "{out}");
        }
    }

    #[test]
    fn the_sections_kept_are_the_listed_ones_less_those_cut_off() {
        use gmind_client::{HullSince, Kept};
        let mut kept = Kept::default();
        kept.note_sections(&json!({"sections": [
            {"section_id": 1, "root": true, "joints": [{"connector": 1, "section_id": 2}, {"connector": 2, "section_id": "3"}]},
            {"section_id": 2, "joints": [{"connector": 1, "section_id": 1}]},
            {"section_id": "3", "joints": [{"connector": 1, "section_id": 1}]}
        ]}), 0);
        kept.note_cut(&[3]);
        let rest = json!([
            {"section_id": 1, "root": true, "joints": [{"connector": 1, "section_id": 2}]},
            {"section_id": 2, "joints": [{"connector": 1, "section_id": 1}]}
        ]);
        assert_eq!((json!(kept.sections), kept.hull), (rest, HullSince::Cut));
        kept.note_grown();
        kept.note_cut(&[2]);
        assert_eq!(kept.hull, HullSince::Grown, "the list still lacks those that came");
        let listed = |ids: &[u64]| json!({"sections": ids.iter().map(|id| json!({"section_id": id})).collect::<Vec<_>>()});
        assert!(!kept.note_sections(&listed(&[1]), 1), "it lacks those that came");
        assert!(!kept.note_sections(&listed(&[1, 4, 5]), 0), "it was asked for before they came");
        kept.note_cut(&[4, 5]);
        assert!(kept.note_sections(&listed(&[1]), 1), "those that came have left again");
        assert_eq!(kept.hull, HullSince::Listed);
    }

    #[tokio::test(start_paused = true)]
    async fn an_order_that_brought_no_sections_is_forgotten_after_two_minutes() {
        use gmind_client::{HullSince, Kept};
        let listed = json!({"sections": [{"section_id": 1, "root": true}]});
        let mut kept = Kept::default();
        assert!(kept.note_sections(&listed, 0));
        kept.note_grown();
        tokio::time::advance(Duration::from_secs(60)).await;
        assert!(!kept.note_sections(&listed, 1), "they may still come");
        tokio::time::advance(Duration::from_secs(60)).await;
        assert!(kept.note_sections(&listed, 1), "the game has not carried out the order");
        assert_eq!((kept.hull, kept.sections.len()), (HullSince::Listed, 1));
    }

    #[test]
    fn after_a_raw_order_that_changes_the_hull_only_a_new_list_counts() {
        use gmind_client::{HullSince, Kept};
        let listed = json!({"sections": [{"section_id": 1, "root": true}, {"section_id": 2}]});
        for (command, arguments, hull) in [
            ("merge_section", json!({}), HullSince::Grown),
            ("deliver_section", json!({}), HullSince::Grown),
            ("set_root_section", json!({"section_id": 2}), HullSince::Grown),
            ("detach_section", json!({"section_id": 2, "confirm": true}), HullSince::Cut),
            ("detach_section", json!({"section_id": 2}), HullSince::Listed),
            ("dock", json!({}), HullSince::Listed),
            ("list_cargo", json!({}), HullSince::Listed),
        ] {
            let mut kept = Kept::default();
            assert!(kept.note_sections(&listed, 0));
            kept.note_raw_order(command, &arguments);
            let is_changed = hull != HullSince::Listed;
            assert_eq!((kept.hull, kept.sections.is_empty()), (hull, is_changed), "{command} {arguments}");
            assert_eq!(kept.note_sections(&listed, 0), !is_changed, "{command}: asked for before the order");
            assert!(kept.note_sections(&listed, u64::from(is_changed)), "{command}: the next list counts");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_mission_that_detaches_by_the_raw_command_has_the_sections_listed_anew() {
        use gmind_client::HullSince;
        let options = RunOptions { allow_raw_call: true, ..RunOptions::default() };
        for (confirm, hull) in [(true, HullSince::Cut), (false, HullSince::Listed)] {
            let mut game = ship(false, |_| 16.6);
            game.outfit.as_mut().unwrap().fit_into(8, "Cargo Hold");
            game.kept().unwrap().note_sections(&json!({"sections": [{"section_id": 7, "root": true}, {"section_id": 8}]}), 0);
            let arguments = json!({"section_id": 8, "connector_id": 1, "confirm": confirm});
            let step = json!([{"do": "call", "command": "detach_section", "arguments": arguments}]).to_string();
            run_mission(&mut game, &parse_mission_str(&step).unwrap(), &options).await.unwrap();
            assert_eq!(game.kept().unwrap().hull, hull, "confirm: {confirm}");
        }
    }

    #[tokio::test]
    async fn a_need_that_cannot_be_read_is_an_error() {
        let mut client = MockClient::new();
        client.set_default("show_info", json!({"attributes": [{"name": "Powergrid Usage", "value": "much"}]}));
        client.set_default("get_vitals", json!({"power_output": 1.85}));
        client.set_default("list_modules", json!({"modules": []}));
        let err = missing_power(&mut client, &json!(1)).await.unwrap_err().to_string();
        assert!(err.starts_with("no MW in "), "{err}");
    }

    #[tokio::test]
    async fn install_exterior_exact_spot_and_uninstall_by_module_id_pass_strict_lint() {
        use gmind_mission::lint::{LintOptions, Severity, lint_mission};
        use gmind_mission::mission::parse_mission_doc_str;

        let raw = r#"{
            "format": 1,
            "name": "pair-swap",
            "steps": [
                { "do": "uninstall", "module_id": 42, "type": "Railgun" },
                { "do": "uninstall", "module_id": 43 },
                {
                    "do": "install_exterior",
                    "type": "Railgun",
                    "spot": { "section_id": 2, "level": 1, "x": 6, "y": 5, "rotation": 2 }
                }
            ]
        }"#;
        let doc = parse_mission_doc_str(raw).unwrap();
        let report = lint_mission(&doc, LintOptions { strict: true });
        assert!(
            report.diagnostics.iter().all(|d| d.severity != Severity::Error),
            "strict lint failed: {:?}",
            report.diagnostics
        );

        let mut client = MockClient::new();
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 42, "type_name": "Railgun", "group_name": "Weapon", "online": false, "power_draw": 0.0},
                {"module_id": 43, "type_name": "Leap Twin Booster", "group_name": "Booster", "online": false, "power_draw": 0.0}
            ]}),
        );
        client.set_default("uninstall_module", json!({"ok": true}));
        client.set_default("list_cargo", json!({"items": [{"item_id": 99, "type_name": "Railgun", "quantity": 1}]}));
        client.set_default("show_info", json!({"title": "Railgun", "attributes": [{"name": "Powergrid Usage", "value": "2.0 MW"}]}));
        client.set_default("get_vitals", json!({"power_output": 10.0}));
        client.set_default(
            "list_exterior_spots",
            json!({"spots": [
                {"section_id": 2, "facing": "port", "level": 1, "quarter_turns": 0, "x": 6, "y": 5},
                {"section_id": 2, "facing": "port", "level": 1, "quarter_turns": 2, "x": 6, "y": 5}
            ]}),
        );
        client.set_default("install_exterior_module", json!({"ok": true}));

        // Uninstall by module_id succeeds and rejects a mismatched type.
        client.push_reply(
            "list_modules",
            json!({"modules": [
                {"module_id": 42, "type_name": "Railgun", "group_name": "Weapon", "online": false, "power_draw": 0.0},
                {"module_id": 43, "type_name": "Leap Twin Booster", "group_name": "Booster", "online": false, "power_draw": 0.0}
            ]}),
        );
        client.push_reply(
            "list_modules",
            json!({"modules": [
                {"module_id": 43, "type_name": "Leap Twin Booster", "group_name": "Booster", "online": false, "power_draw": 0.0}
            ]}),
        );
        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &opts);
        let out = execute_uninstall(&mut client, Some("Railgun"), Some(42), &mut ctx).await.unwrap();
        assert_eq!(out["module_id"], 42);
        let mismatch = execute_uninstall(&mut client, Some("Railgun"), Some(43), &mut ctx).await.unwrap_err();
        assert!(mismatch.to_string().contains("not \"Railgun\""), "{mismatch}");

        // SetModuleOnline breaks gate cloak and retries when refused for cloaking interference.
        client.push_reply("get_ship_state", json!({"in_space": true, "speed": 0.0, "mode_name": "stop"}));
        client.set_default("get_ship_state", json!({"in_space": true, "speed": 4.0, "mode_name": "manual"}));
        client.set_default("get_flight_input", json!({"suppressed": false}));
        client.set_default("set_throttle", json!({"issued": true}));
        client.set_default("stop", json!({"issued": true}));
        client.push_error(
            "set_module_online",
            gmind_client::GameError::new(
                -32000,
                "refused",
                "Interference from the cloaking you are doing is preventing your systems from functioning at this time.",
            ),
        );
        client.set_default("set_module_online", json!({"online": true}));
        let mod_out = execute_set_module_online(&mut client, &ModuleTarget::ByName("Railgun".into()), true, &mut ctx)
            .await
            .unwrap();
        assert_eq!(mod_out["online"], true);
        assert!(
            client
                .history()
                .iter()
                .any(|c| c.command == "set_throttle" && c.arguments["fraction"].as_f64().unwrap_or(0.0) > 0.0),
            "expected cloak-breaking throttle pulse before retrying set_module_online"
        );

        // InstallExterior with exact listed spot stops paging on page 0 even when truncated=true,
        // and picks quarter_turns=2.
        client.set_default(
            "list_exterior_spots",
            json!({
                "truncated": true,
                "spots": [
                    {"section_id": 2, "facing": "port", "level": 1, "quarter_turns": 0, "x": 6, "y": 5},
                    {"section_id": 2, "facing": "port", "level": 1, "quarter_turns": 2, "x": 6, "y": 5}
                ]
            }),
        );
        let list_calls_before = client.history().iter().filter(|c| c.command == "list_exterior_spots").count();
        let want = ExteriorSpot { section_id: 2, level: 1, x: 6, y: 5, rotation: Some(2) };
        let fitted = execute_install_exterior(&mut client, "Railgun", None, None, Some(&want), &mut ctx).await.unwrap();
        assert_eq!(fitted["spot"]["quarter_turns"], 2);
        let list_calls_after = client.history().iter().filter(|c| c.command == "list_exterior_spots").count();
        assert_eq!(list_calls_after - list_calls_before, 1, "should stop paging as soon as want_spot matches");
        let install_call = client.history().iter().rfind(|c| c.command == "install_exterior_module").unwrap();
        assert_eq!(install_call.arguments["quarter_turns"], 2);
        assert_eq!(install_call.arguments["section_id"], 2);

        // Rotation fallback: a spot carrying `rotation` instead of `quarter_turns` forwards it as `quarter_turns`.
        client.set_default(
            "list_exterior_spots",
            json!({
                "truncated": false,
                "spots": [
                    {"section_id": 2, "facing": "port", "level": 1, "rotation": 3, "x": 7, "y": 5}
                ]
            }),
        );
        let rot_want = ExteriorSpot { section_id: 2, level: 1, x: 7, y: 5, rotation: Some(3) };
        execute_install_exterior(&mut client, "Railgun", None, None, Some(&rot_want), &mut ctx).await.unwrap();
        let install_call = client.history().iter().rfind(|c| c.command == "install_exterior_module").unwrap();
        assert_eq!(install_call.arguments["quarter_turns"], 3);

        // Unlisted spot is refused without calling install_exterior_module.
        let calls_before = client.history().iter().filter(|c| c.command == "install_exterior_module").count();
        let unlisted = ExteriorSpot { section_id: 2, level: 1, x: 9, y: 9, rotation: Some(0) };
        let err = execute_install_exterior(&mut client, "Railgun", None, None, Some(&unlisted), &mut ctx).await.unwrap_err();
        assert!(err.to_string().contains("not among the game's listed fit spots"), "{err}");
        let calls_after = client.history().iter().filter(|c| c.command == "install_exterior_module").count();
        assert_eq!(calls_after, calls_before);

        // Empty uninstall type is refused by both lint and execution.
        let empty_doc = parse_mission_doc_str(
            r#"{"format": 1, "name": "bad", "steps": [{"do": "uninstall", "type": ""}]}"#,
        )
        .unwrap();
        let empty_report = lint_mission(&empty_doc, LintOptions { strict: true });
        assert!(empty_report.diagnostics.iter().any(|d| d.code == "uninstall_missing_target"));
        let empty_err = execute_uninstall(&mut client, Some("  "), None, &mut ctx).await.unwrap_err();
        assert!(empty_err.to_string().contains("must not be empty"), "{empty_err}");
    }

    #[tokio::test]
    async fn set_module_online_prefers_copy_whose_state_differs_from_requested() {
        let mut client = MockClient::new();
        client.set_default("show_info", json!({"title": "Cast Torch", "attributes": [{"name": "Powergrid Usage", "value": "0.01 MW"}]}));
        client.set_default("get_vitals", json!({"power_output": 20.0, "power_load": 2.0}));
        client.set_default("set_module_online", json!({"ok": true}));
        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &opts);

        // One Cast Torch online (#10), one offline (#11): requesting online=true picks #11.
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 10, "type_name": "Cast Torch", "group_name": "Cast Torch", "online": true, "power_draw": 0.01},
                {"module_id": 11, "type_name": "Cast Torch", "group_name": "Cast Torch", "online": false, "power_draw": 0.01}
            ]}),
        );
        execute_set_module_online(&mut client, &ModuleTarget::ByName("Cast Torch".into()), true, &mut ctx)
            .await
            .unwrap();
        let last = client.history().iter().rfind(|c| c.command == "set_module_online").unwrap();
        assert_eq!(last.arguments, json!({"module_id": 11, "online": true}));

        // One Railgun offline (#20), one online (#21): requesting online=false picks #21.
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 20, "type_name": "Railgun", "group_name": "Weapon", "online": false, "power_draw": 2.61},
                {"module_id": 21, "type_name": "Railgun", "group_name": "Weapon", "online": true, "power_draw": 2.61}
            ]}),
        );
        execute_set_module_online(&mut client, &ModuleTarget::ByName("Railgun".into()), false, &mut ctx)
            .await
            .unwrap();
        let last = client.history().iter().rfind(|c| c.command == "set_module_online").unwrap();
        assert_eq!(last.arguments, json!({"module_id": 21, "online": false}));

        // Both Cast Torches already online: requesting online=true still resolves cleanly without error.
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 10, "type_name": "Cast Torch", "group_name": "Cast Torch", "online": true, "power_draw": 0.01},
                {"module_id": 11, "type_name": "Cast Torch", "group_name": "Cast Torch", "online": true, "power_draw": 0.01}
            ]}),
        );
        execute_set_module_online(&mut client, &ModuleTarget::ByName("Cast Torch".into()), true, &mut ctx)
            .await
            .unwrap();
        let last = client.history().iter().rfind(|c| c.command == "set_module_online").unwrap();
        assert_eq!(last.arguments, json!({"module_id": 10, "online": true}));
    }

    #[tokio::test]
    async fn install_direct_from_builder_and_exact_interior_spot() {
        let mut client = MockClient::new();
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 501, "type_name": "Assembler", "group_name": "Industry", "online": true, "power_draw": 0.05}
            ]}),
        );
        client.set_default(
            "list_fit_spots",
            json!({"spots": [
                {"section_id": 302, "level": 0, "x": -2, "y": -5, "rotation": 0}
            ]}),
        );
        client.push_error(
            "install_module",
            GameError::new(-32000, "busy", "busy: A change is already waiting"),
        );
        client.push_reply("install_module", json!({"fitted": false, "pending": true}));
        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &opts);

        let spot = InteriorSpot {
            section_id: 302,
            level: 0,
            x: -2,
            y: -5,
            rotation: Some(0),
            tip_x: None,
            tip_y: None,
        };
        let out = execute_install(
            &mut client,
            Some("Ore Hold"),
            Some(&ModuleTarget::ByName("Assembler".into())),
            None,
            Some(&spot),
            &mut ctx,
        )
        .await
        .unwrap();
        assert_eq!(out["item_id"], json!(-501));
        assert!(!client.history().iter().any(|c| c.command == "show_info"));
        let install_calls: Vec<_> = client
            .history()
            .iter()
            .filter(|c| c.command == "install_module")
            .collect();
        assert_eq!(install_calls.len(), 2, "expected one busy retry");
        assert_eq!(install_calls[1].arguments["item_id"], -501);
        assert_eq!(install_calls[1].arguments["section_id"], 302);
        assert_eq!(install_calls[1].arguments["x"], -2);
        assert_eq!(install_calls[1].arguments["y"], -5);

        // Unlisted interior spot is refused without calling install_module.
        let before = client.history().iter().filter(|c| c.command == "install_module").count();
        let bad = InteriorSpot {
            section_id: 302,
            level: 0,
            x: 9,
            y: 9,
            rotation: Some(0),
            tip_x: None,
            tip_y: None,
        };
        let err = execute_install(
            &mut client,
            Some("Ore Hold"),
            Some(&ModuleTarget::ByName("Assembler".into())),
            None,
            Some(&bad),
            &mut ctx,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("not among the game's listed fit spots"), "{err}");
        assert_eq!(
            client.history().iter().filter(|c| c.command == "install_module").count(),
            before
        );
    }

    #[tokio::test]
    async fn move_module_retries_busy_and_confirms_placement() {
        let mut client = MockClient::new();
        client.push_reply(
            "list_modules",
            json!({"modules": [
                {"module_id": 601, "type_name": "Fuel Bay", "group_name": "Fuel", "online": true, "placement": {"section_id": 101, "level": 3, "x": 3, "y": 0}}
            ]}),
        );
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 601, "type_name": "Fuel Bay", "group_name": "Fuel", "online": true, "placement": {"section_id": 202, "level": 0, "x": -2, "y": -2}}
            ]}),
        );
        client.set_default(
            "list_fit_spots",
            json!({"spots": [
                {"section_id": 202, "level": 0, "x": -2, "y": -2, "rotation": 0}
            ]}),
        );
        client.push_error(
            "move_module",
            GameError::new(-32000, "busy", "busy: A change is already waiting"),
        );
        client.push_reply("move_module", json!({"pending": true}));
        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &opts);

        let spot = InteriorSpot {
            section_id: 202,
            level: 0,
            x: -2,
            y: -2,
            rotation: Some(0),
            tip_x: None,
            tip_y: None,
        };
        let out = execute_move_module(&mut client, &ModuleTarget::ById(601), None, Some(&spot), &mut ctx)
            .await
            .unwrap();
        assert_eq!(out["module_id"], 601);
        let calls: Vec<_> = client.history().iter().filter(|c| c.command == "move_module").collect();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[1].arguments["section_id"], 202);
        assert_eq!(calls[1].arguments["x"], -2);
    }

    #[tokio::test]
    async fn deliver_section_prefers_root_and_returns_new_section_id() {
        let mut client = MockClient::new();
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 502, "type_name": "Assembler", "group_name": "Industry", "online": true}
            ]}),
        );
        client.push_reply(
            "list_sections",
            json!({"sections": [
                {"section_id": 100, "root": false, "free_connectors": [4]},
                {"section_id": 200, "root": true, "free_connectors": [2]}
            ]}),
        );
        client.set_default(
            "list_sections",
            json!({"sections": [
                {"section_id": 100, "root": false, "free_connectors": [4]},
                {"section_id": 200, "root": true, "free_connectors": []},
                {"section_id": 300, "root": false, "free_connectors": [5, 6]}
            ]}),
        );
        client.set_default(
            "list_deliver_ports",
            json!({"ports": [
                {"port": [100, 4], "fits": [{"item_connector": 1, "rotation": 0}]},
                {"port": [200, 2], "fits": [{"item_connector": 1, "rotation": 90}]}
            ]}),
        );
        client.set_default("deliver_section", json!({"ok": true}));
        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &opts);

        let out = execute_deliver_section(
            &mut client,
            &ModuleTarget::ByName("Assembler".into()),
            None,
            None,
            None,
            None,
            &mut ctx,
        )
        .await
        .unwrap();
        assert_eq!(out["port"], json!([200, 2]));
        assert_eq!(out["rotation"], 90);
        assert_eq!(out["new_section_id"], 300);
    }

    #[tokio::test]
    async fn deliver_section_then_install_and_install_exterior_with_delivered_target_new_section() {
        let mut client = MockClient::new();
        client.set_default("list_abilities", json!({"modules": []}));
        client.set_default("get_vitals", json!({"engine_output": 100.0, "engine_output_max": 100.0}));
        client.set_default("get_temperature", json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}));
        client.set_default("show_info", json!({"powergrid_usage_mw": 0.0}));
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 502, "type_name": "Assembler", "group_name": "Industry", "online": true}
            ]}),
        );
        client.set_default(
            "list_cargo",
            json!({"items": [
                {"item_id": 901, "type_name": "Ore Hold", "quantity": 1},
                {"item_id": 902, "type_name": "Thruster", "quantity": 1}
            ]}),
        );
        client.push_reply(
            "list_sections",
            json!({"sections": [
                {"section_id": 200, "root": true, "free_connectors": [2]}
            ]}),
        );
        client.set_default(
            "list_sections",
            json!({"sections": [
                {"section_id": 200, "root": true, "free_connectors": []},
                {"section_id": 300, "root": false, "free_connectors": [5]}
            ]}),
        );
        client.set_default(
            "list_deliver_ports",
            json!({"ports": [
                {"port": [200, 2], "fits": [{"item_connector": 1, "rotation": 90}]}
            ]}),
        );
        client.set_default("deliver_section", json!({"ok": true}));
        client.set_default(
            "list_fit_spots",
            json!({
                "spots": [
                    {"section_id": 200, "level": 0, "x": 1, "y": 1, "rotation": 0},
                    {"section_id": 300, "level": 0, "x": 2, "y": 3, "rotation": 0}
                ],
                "truncated": false
            }),
        );
        client.set_default(
            "list_exterior_spots",
            json!({
                "spots": [
                    {"section_id": 200, "facing": "y-", "level": 0, "x": 0, "y": 0, "quarter_turns": 0},
                    {"section_id": 300, "facing": "y-", "level": 0, "x": 1, "y": 2, "quarter_turns": 1}
                ],
                "truncated": false
            }),
        );
        client.set_default("install_module", json!({"fitted": true}));
        client.set_default("install_exterior_module", json!({"fitted": true}));

        let steps = parse_mission_str(
            r#"[
                {"do": "deliver_section", "module": {"type": "Assembler"}},
                {"do": "install", "type": "Ore Hold", "delivered": true},
                {"do": "install_exterior", "type": "Thruster", "delivered": true}
            ]"#,
        )
        .unwrap();
        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };

        // Without an earlier deliver_section, delivered: true fails.
        let err = gmind_mission::runner::execute_step(&mut client, &steps[1].step, 0.0, &opts)
            .await
            .unwrap_err();
        assert!(format!("{err:#}").contains("deliver_section"), "{err:#}");

        for ms in &steps {
            gmind_mission::runner::execute_step(&mut client, &ms.step, 0.0, &opts)
                .await
                .unwrap();
        }
        assert_eq!(*opts.delivered_section_id.lock().unwrap(), Some(300));
        let interior_spots = client
            .history()
            .iter()
            .find(|c| c.command == "list_fit_spots")
            .expect("list_fit_spots call");
        assert_eq!(interior_spots.arguments["section_id"], 300);
        let interior = client
            .history()
            .iter()
            .find(|c| c.command == "install_module")
            .expect("install_module call");
        assert_eq!(interior.arguments["section_id"], 300);
        assert_eq!(interior.arguments["item_id"], 901);
        let exterior_spots = client
            .history()
            .iter()
            .find(|c| c.command == "list_exterior_spots")
            .expect("list_exterior_spots call");
        assert_eq!(exterior_spots.arguments["section_id"], 300);
        let exterior = client
            .history()
            .iter()
            .find(|c| c.command == "install_exterior_module")
            .expect("install_exterior_module call");
        assert_eq!(exterior.arguments["section_id"], 300);
        assert_eq!(exterior.arguments["item_id"], 902);
    }

    #[tokio::test]
    async fn detach_section_enforces_dry_run_guards_before_confirm() {
        // Real Ghost Protocol wire format: code -32000, data.code "game_error",
        // data.detail.reason "confirm_needed" with sections_leaving / modules_leaving / etc.
        let confirm_err = |mut detail: Value| {
            if let Some(obj) = detail.as_object_mut() {
                obj.insert("reason".into(), json!("confirm_needed"));
            }
            GameError::from_rpc_error(&json!({
                "code": -32000,
                "message": "Detaching takes 1 Section and 16 modules off your ship: pass confirm true to detach",
                "data": {
                    "code": "game_error",
                    "detail": detail,
                }
            }))
        };
        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &opts);

        // 0. Dry-run-only (confirm: false) resolves section_id from module_id, auto-resolves
        //    connector_id from list_sections joints, parses live data.detail preview, and never
        //    sends confirm: true.
        let mut dry = MockClient::new();
        dry.set_default(
            "list_modules",
            json!({"modules": [{"module_id": 8801, "type_name": "Command Pod", "placement": {"section_id": 300}}]}),
        );
        dry.set_default(
            "list_sections",
            json!({"sections": [
                {"section_id": 200, "root": true, "joints": [{"connector": 5, "section_id": 300, "their_connector": 2}]},
                {"section_id": 300, "root": false, "joints": [{"connector": 2, "section_id": 200, "their_connector": 5}]}
            ]}),
        );
        dry.push_error(
            "detach_section",
            confirm_err(json!({
                "sections_leaving": [{"section_id": 300, "name": "Section #1"}],
                "modules_leaving": [{"module_id": 8801, "type_name": "Command Pod"}],
                "groups_lost": [],
                "links_cut": []
            })),
        );
        let preview_out = execute_detach_section(
            &mut dry,
            &DetachSectionParams {
                section_id: None,
                module_id: Some(8801),
                connector_id: None,
                confirm: false,
                expected_sections_leaving: None,
                expected_section_ids: &[],
                allow_groups_lost: false,
                allow_links_cut: false,
            },
            &mut ctx,
        )
        .await
        .unwrap();
        assert_eq!(preview_out["confirmed"], false);
        assert_eq!(preview_out["section_id"], 300);
        assert_eq!(preview_out["connector_id"], 2);
        assert_eq!(preview_out["sections_leaving"][0]["section_id"], 300);
        assert_eq!(preview_out["modules_leaving"][0]["module_id"], 8801);
        assert!(
            preview_out["message"]
                .as_str()
                .is_some_and(|m| m.contains("pass confirm true to detach")),
            "{preview_out}"
        );
        assert_eq!(dry.history().iter().filter(|c| c.command == "detach_section").count(), 1);

        // 0b. Real refusal (detail.reason == "refused") still fails the dry run.
        let mut refused = MockClient::new();
        refused.set_default("list_sections", json!({"sections": [{"section_id": 200}]}));
        refused.push_error(
            "detach_section",
            GameError::from_rpc_error(&json!({
                "code": -32000,
                "message": "Cannot detach root section",
                "data": {"code": "game_error", "detail": {"reason": "refused"}}
            })),
        );
        let err = execute_detach_section(
            &mut refused,
            &DetachSectionParams {
                section_id: Some(200),
                module_id: None,
                connector_id: Some(2),
                confirm: false,
                expected_sections_leaving: None,
                expected_section_ids: &[],
                allow_groups_lost: false,
                allow_links_cut: false,
            },
            &mut ctx,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("detach_section dry run failed"), "{err}");

        // 0c. A confirm_needed error without sections_leaving still succeeds for preview-only
        //     (logging message), while confirm: true refuses so dry-run guards cannot be bypassed.
        let msg_only_err = || {
            GameError::from_rpc_error(&json!({
                "code": -32000,
                "message": "Detaching takes 1 Section and 16 modules off your ship: pass confirm true to detach",
                "data": {"code": "game_error", "detail": {"reason": "confirm_needed"}}
            }))
        };
        let mut msg_only_dry = MockClient::new();
        msg_only_dry.set_default("list_sections", json!({"sections": [{"section_id": 200}, {"section_id": 300}]}));
        msg_only_dry.push_error("detach_section", msg_only_err());
        let msg_out = execute_detach_section(
            &mut msg_only_dry,
            &DetachSectionParams {
                section_id: Some(300),
                module_id: None,
                connector_id: Some(2),
                confirm: false,
                expected_sections_leaving: None,
                expected_section_ids: &[],
                allow_groups_lost: false,
                allow_links_cut: false,
            },
            &mut ctx,
        )
        .await
        .unwrap();
        assert_eq!(msg_out["confirmed"], false);
        assert!(
            msg_out["message"]
                .as_str()
                .is_some_and(|m| m.contains("16 modules")),
            "{msg_out}"
        );

        let mut msg_only_live = MockClient::new();
        msg_only_live.set_default("list_sections", json!({"sections": [{"section_id": 200}, {"section_id": 300}]}));
        msg_only_live.push_error("detach_section", msg_only_err());
        let err = execute_detach_section(
            &mut msg_only_live,
            &DetachSectionParams {
                section_id: Some(300),
                module_id: None,
                connector_id: Some(2),
                confirm: true,
                expected_sections_leaving: Some(1),
                expected_section_ids: &[],
                allow_groups_lost: false,
                allow_links_cut: false,
            },
            &mut ctx,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("missing sections_leaving"), "{err}");
        assert_eq!(msg_only_live.history().iter().filter(|c| c.command == "detach_section").count(), 1);

        // 1. Mismatched section count aborts without confirm:true.
        let mut client = MockClient::new();
        client.set_default("list_sections", json!({"sections": [{"section_id": 200}, {"section_id": 300}, {"section_id": 301}]}));
        client.push_error(
            "detach_section",
            confirm_err(json!({"sections_leaving": [300, 301], "groups_lost": [], "links_cut": []})),
        );
        let err = execute_detach_section(
            &mut client,
            &DetachSectionParams {
                section_id: Some(200),
                module_id: None,
                connector_id: Some(2),
                confirm: true,
                expected_sections_leaving: Some(1),
                expected_section_ids: &[],
                allow_groups_lost: false,
                allow_links_cut: false,
            },
            &mut ctx,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("expected 1 section(s) leaving, got 2"), "{err}");
        assert!(
            !client
                .history()
                .iter()
                .any(|c| c.command == "detach_section" && c.arguments["confirm"] == true)
        );

        // 2. Non-empty groups_lost aborts when allow_groups_lost is false.
        let mut client = MockClient::new();
        client.set_default("list_sections", json!({"sections": [{"section_id": 200}, {"section_id": 300}]}));
        client.push_error(
            "detach_section",
            confirm_err(json!({"sections_leaving": [300], "groups_lost": ["Fuel"], "links_cut": []})),
        );
        let err = execute_detach_section(
            &mut client,
            &DetachSectionParams {
                section_id: Some(200),
                module_id: None,
                connector_id: Some(2),
                confirm: true,
                expected_sections_leaving: Some(1),
                expected_section_ids: &[300],
                allow_groups_lost: false,
                allow_links_cut: false,
            },
            &mut ctx,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("groups_lost is non-empty"), "{err}");
        assert_eq!(client.history().iter().filter(|c| c.command == "detach_section").count(), 1);

        // 3. Non-empty links_cut aborts when allow_links_cut is false.
        let mut client = MockClient::new();
        client.set_default("list_sections", json!({"sections": [{"section_id": 200}, {"section_id": 300}]}));
        client.push_error(
            "detach_section",
            confirm_err(json!({"sections_leaving": [300], "groups_lost": [], "links_cut": [{"source": 1, "target": 2}]})),
        );
        let err = execute_detach_section(
            &mut client,
            &DetachSectionParams {
                section_id: Some(200),
                module_id: None,
                connector_id: Some(2),
                confirm: true,
                expected_sections_leaving: Some(1),
                expected_section_ids: &[300],
                allow_groups_lost: false,
                allow_links_cut: false,
            },
            &mut ctx,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("links_cut is non-empty"), "{err}");
        assert_eq!(client.history().iter().filter(|c| c.command == "detach_section").count(), 1);

        // 4. Clean dry run proceeds to confirm:true, waits for the leaving modules to go, and reports new_ship.
        //    With the connector named, the Sections are never asked for.
        let mut client = MockClient::new();
        client.set_default("get_ship_state", json!({"ball_id": "100"}));
        client.push_reply("list_modules", json!({"modules": [{"module_id": 8801}]}));
        client.set_default("list_modules", json!({"modules": []}));
        client.push_reply("list_nearby", json!({"objects": []}));
        client.set_default(
            "list_nearby",
            json!({"objects": [{"ball_id": "900501", "item_id": 777001, "group_name": "Assembly", "name": "Assembly #NEW-1", "distance": 42.0}]}),
        );
        client.push_reply("list_ships", json!({"ships": []}));
        client.set_default(
            "list_ships",
            json!({"ships": [{"ball_id": "900501", "ship_item_id": 777001, "name": "Assembly #NEW-1", "distance": 42.0}]}),
        );
        client.push_error(
            "detach_section",
            confirm_err(json!({
                "sections_leaving": [300, 301], "modules_leaving": [{"module_id": 8801}],
                "groups_lost": [], "links_cut": []
            })),
        );
        client.push_reply("detach_section", json!({"detached": true, "creation_id": 777001}));
        let out = execute_detach_section(
            &mut client,
            &DetachSectionParams {
                section_id: Some(200),
                module_id: None,
                connector_id: Some(2),
                confirm: true,
                expected_sections_leaving: Some(2),
                expected_section_ids: &[300, 301],
                allow_groups_lost: false,
                allow_links_cut: false,
            },
            &mut ctx,
        )
        .await
        .unwrap();
        assert_eq!(out["confirmed"], true);
        assert_eq!(out["sections_leaving"], json!([300, 301]));
        assert_eq!(out["new_ship"]["item_id"], 777001);
        assert_eq!(out["new_ship"]["ball_id"], "900501");
        assert_eq!(out["new_ship"]["name"], "Assembly #NEW-1");
        let calls: Vec<_> = client.history().iter().filter(|c| c.command == "detach_section").collect();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].arguments["confirm"], false);
        assert_eq!(calls[1].arguments["confirm"], true);
        assert!(!client.history().iter().any(|c| c.command == "list_sections"));
        assert_eq!(client.history().iter().filter(|c| c.command == "list_modules").count(), 2);
    }

    #[tokio::test]
    async fn link_unlink_and_move_cargo_work() {
        let mut client = MockClient::new();
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 701, "type_name": "Handling Room", "group_name": "Weapon", "online": true},
                {"module_id": 702, "type_name": "Cutting Laser", "group_name": "Weapon", "online": true},
                {"module_id": 703, "type_name": "Railgun", "group_name": "Weapon", "online": false}
            ]}),
        );
        client.set_default("link_modules", json!({"linked": true}));
        client.set_default("unlink_modules", json!({"unlinked": true}));
        client.set_default(
            "list_cargo",
            json!({
                "containers": [
                    {"container_id": 801, "name": "Cargo Hold #A"},
                    {"container_id": 802, "name": "Cargo Hold #B"}
                ],
                "items": [
                    {"item_id": 901, "type_name": "Thruster", "quantity": 2.0, "container_id": 801},
                    {"item_id": 902, "type_name": "M-Lens", "quantity": 1.0, "container_id": 802}
                ]
            }),
        );
        client.set_default("move_to_container", json!({"moved": 1.0, "container_id": 802}));
        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &opts);

        execute_link_modules(
            &mut client,
            &ModuleTarget::ByName("Handling Room".into()),
            &ModuleTarget::ByName("Cutting Laser".into()),
            Some(&ModuleTarget::ById(703)),
            &mut ctx,
        )
        .await
        .unwrap();
        let link_call = client.history().iter().rfind(|c| c.command == "link_modules").unwrap();
        assert_eq!(link_call.arguments, json!({"source_id": 701, "target_id": 702, "swap_off": 703}));

        execute_unlink_modules(
            &mut client,
            &ModuleTarget::ById(701),
            &ModuleTarget::ById(702),
            &mut ctx,
        )
        .await
        .unwrap();
        let unlink_call = client.history().iter().rfind(|c| c.command == "unlink_modules").unwrap();
        assert_eq!(unlink_call.arguments, json!({"source_id": 701, "target_id": 702}));

        let moved = execute_move_cargo(
            &mut client,
            Some("Thruster"),
            None,
            None,
            Some("Cargo Hold #B"),
            Some(1.0),
            &mut ctx,
        )
        .await
        .unwrap();
        assert_eq!(moved["moved"], true);
        let mc = client.history().iter().rfind(|c| c.command == "move_to_container").unwrap();
        assert_eq!(mc.arguments, json!({"item_id": 901, "container_id": 802, "quantity": 1.0}));

        // Already in target container is a no-op without calling move_to_container again.
        let before = client.history().iter().filter(|c| c.command == "move_to_container").count();
        let same = execute_move_cargo(
            &mut client,
            Some("M-Lens"),
            None,
            Some(802),
            None,
            None,
            &mut ctx,
        )
        .await
        .unwrap();
        assert_eq!(same["already_there"], true);
        assert_eq!(client.history().iter().filter(|c| c.command == "move_to_container").count(), before);

        // Rounded-up quantity (< 1 unit above stack) moves the whole stack without splitting;
        // shortage of 1 unit or more refuses without calling move_to_container.
        client.set_default(
            "list_cargo",
            json!({
                "containers": [
                    {"container_id": 801, "name": "Cargo Hold #A"},
                    {"container_id": 802, "name": "Cargo Hold #B"}
                ],
                "items": [
                    {"item_id": 910, "type_name": "Tetrataenite", "container_id": 801, "quantity": 12_141.899},
                    {"item_id": 911, "type_name": "Carbon", "container_id": 801, "quantity": 512.0}
                ]
            }),
        );
        let moved_all = execute_move_cargo(
            &mut client,
            Some("Tetrataenite"),
            None,
            Some(802),
            None,
            Some(12_142.0),
            &mut ctx,
        )
        .await
        .unwrap();
        assert_eq!(moved_all["moved"], true);
        let mc_all = client.history().iter().rfind(|c| c.command == "move_to_container").unwrap();
        assert_eq!(mc_all.arguments, json!({"item_id": 910, "container_id": 802}));

        let before_short = client.history().iter().filter(|c| c.command == "move_to_container").count();
        let short_err = execute_move_cargo(
            &mut client,
            Some("Carbon"),
            None,
            Some(802),
            None,
            Some(513.0),
            &mut ctx,
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(short_err.contains("only 512.000") && short_err.contains("not 513.000"), "{short_err}");
        assert_eq!(
            client.history().iter().filter(|c| c.command == "move_to_container").count(),
            before_short
        );
    }

    #[tokio::test]
    async fn move_cargo_merged_moves_over_several_holds_and_stacks_and_detach_takes_none() {
        let confirm_err = |mut detail: Value| {
            if let Some(obj) = detail.as_object_mut() {
                obj.insert("reason".into(), json!("confirm_needed"));
            }
            GameError::from_rpc_error(&json!({
                "code": -32000,
                "message": "Detaching takes 2 Sections off your ship: pass confirm true to detach",
                "data": {"code": "game_error", "detail": detail}
            }))
        };
        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &opts);

        // Lint rejects merged: true combined with container_id or container.
        let bad_doc = gmind_mission::mission::parse_mission_doc_str(
            r#"{"format": 1, "name": "bad", "steps": [{"do": "move_cargo", "type": "Propulsion Engine R10", "merged": true, "container_id": 101}]}"#,
        )
        .unwrap();
        let bad_report = gmind_mission::lint::lint_mission(
            &bad_doc,
            gmind_mission::lint::LintOptions { strict: true },
        );
        assert!(bad_report.diagnostics.iter().any(|d| d.code == "move_cargo_merged_conflict"));

        let mut client = MockClient::new();
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 101, "type_name": "Cargo Hold", "online": true, "placement": {"section_id": 7}},
                {"module_id": 102, "type_name": "Cargo Hold", "online": true, "placement": {"section_id": 7}},
                {"module_id": 301, "type_name": "Cargo Hold", "online": true, "placement": {"section_id": 201}},
                {"module_id": 302, "type_name": "Cargo Hold", "online": true, "placement": {"section_id": 202}}
            ]}),
        );
        client.set_default(
            "list_sections",
            json!({"sections": [
                {"section_id": 7, "root": true, "joints": [{"connector": 1, "section_id": 201}]},
                {"section_id": 201, "root": false, "joints": [
                    {"connector": 1, "section_id": 7},
                    {"connector": 2, "section_id": 202}
                ]},
                {"section_id": 202, "root": false, "joints": [{"connector": 1, "section_id": 201}]}
            ]}),
        );
        // 24 R10 engines (10 m3 each) across 3 stacks and 2 merged holds (301, 302).
        // Own hold 101 already has 2 R10 engines (500) and 3 M-Lens (501); they must stay put.
        client.set_default(
            "list_cargo",
            json!({
                "containers": [
                    {"container_id": 101, "name": "Cargo Hold #A", "dedicated": false, "free": 100.0},
                    {"container_id": 102, "name": "Cargo Hold #B", "dedicated": false, "free": 140.0},
                    {"container_id": 301, "name": "Cargo Hold #M1", "dedicated": false, "free": 50.0},
                    {"container_id": 302, "name": "Cargo Hold #M2", "dedicated": false, "free": 50.0}
                ],
                "items": [
                    {"item_id": 500, "type_name": "Propulsion Engine R10", "quantity": 2.0, "volume": 20.0, "container_id": 101},
                    {"item_id": 501, "type_name": "M-Lens", "quantity": 3.0, "volume": 3.0, "container_id": 101},
                    {"item_id": 601, "type_name": "Propulsion Engine R10", "quantity": 10.0, "volume": 100.0, "container_id": 301},
                    {"item_id": 602, "type_name": "Propulsion Engine R10", "quantity": 6.0, "volume": 60.0, "container_id": 301},
                    {"item_id": 603, "type_name": "Propulsion Engine R10", "quantity": 8.0, "volume": 80.0, "container_id": 302}
                ]
            }),
        );
        client.set_default("move_to_container", json!({"moved": true}));

        let out = execute_move_cargo_merged(
            &mut client,
            Some("Propulsion Engine R10"),
            None,
            None,
            &[201, 202],
            &mut ctx,
        )
        .await
        .unwrap();
        assert_eq!(out["moved"], 24.0);
        assert_eq!(out["stayed"], 0.0);
        assert_eq!(out["remaining_in_merged"], 0.0);
        assert_eq!(out["moved_all"], true);

        let mut remaining: BTreeMap<u64, (u64, f64)> = BTreeMap::from([
            (500, (101, 2.0)),
            (501, (101, 3.0)),
            (601, (301, 10.0)),
            (602, (301, 6.0)),
            (603, (302, 8.0)),
        ]);
        let mut moved_to_own = 0.0;
        let moves: Vec<_> = client.history().iter().filter(|c| c.command == "move_to_container").collect();
        assert!(moves.len() >= 3, "expected moves across stacks/holds: {moves:?}");
        for call in moves {
            let item_id = call.arguments["item_id"].as_u64().unwrap();
            let dest = call.arguments["container_id"].as_u64().unwrap();
            assert!(matches!(dest, 101 | 102), "must move only into own holds, got {dest}");
            assert!(!matches!(item_id, 500 | 501), "goods already in own holds must stay where they are");
            let entry = remaining.get_mut(&item_id).unwrap();
            let qty = call.arguments.get("quantity").and_then(Value::as_f64).unwrap_or(entry.1);
            entry.1 -= qty;
            if entry.1 <= 1e-6 {
                entry.0 = dest;
            }
            moved_to_own += qty;
        }
        assert_eq!(moved_to_own, 24.0);
        assert_eq!(remaining[&500], (101, 2.0));
        assert_eq!(remaining[&501], (101, 3.0));
        for id in [601, 602, 603] {
            assert!(remaining[&id].1 <= 1e-6 || matches!(remaining[&id].0, 101 | 102), "item {id}: {:?}", remaining[&id]);
        }

        // Now detach_section(merged=true, confirm=true) cuts off [201, 202] with none of them aboard.
        let (sec, conn) = merged_joint(&mut client, &[201, 202], &mut ctx).await.unwrap();
        client.push_error(
            "detach_section",
            confirm_err(json!({
                "sections_leaving": [201, 202],
                "modules_leaving": [{"module_id": 301}, {"module_id": 302}],
                "groups_lost": [],
                "links_cut": []
            })),
        );
        client.push_reply("detach_section", json!({"detached": true, "creation_id": 777002}));
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 101, "type_name": "Cargo Hold", "online": true, "placement": {"section_id": 7}},
                {"module_id": 102, "type_name": "Cargo Hold", "online": true, "placement": {"section_id": 7}}
            ]}),
        );
        client.set_default("get_ship_state", json!({"ball_id": "100"}));
        client.set_default("list_nearby", json!({"objects": []}));
        client.set_default("list_ships", json!({"ships": []}));
        let detached = execute_detach_section(
            &mut client,
            &DetachSectionParams {
                section_id: Some(sec),
                module_id: None,
                connector_id: Some(conn),
                confirm: true,
                expected_sections_leaving: None,
                expected_section_ids: &[201, 202],
                allow_groups_lost: false,
                allow_links_cut: false,
            },
            &mut ctx,
        )
        .await
        .unwrap();
        assert_eq!(detached["confirmed"], true);
        assert_eq!(detached["sections_leaving"], json!([201, 202]));
    }

    #[tokio::test]
    async fn move_cargo_merged_moves_what_fits_and_reports_stayed() {
        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &opts);
        let mut client = MockClient::new();
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 101, "type_name": "Cargo Hold", "online": true, "placement": {"section_id": 7}},
                {"module_id": 102, "type_name": "Cargo Hold", "online": true, "placement": {"section_id": 7}},
                {"module_id": 301, "type_name": "Cargo Hold", "online": true, "placement": {"section_id": 201}}
            ]}),
        );
        // Own holds can fit 10 + 4 = 14 engines (10 m3 each); 24 sit in merged hold 301.
        client.set_default(
            "list_cargo",
            json!({
                "containers": [
                    {"container_id": 101, "name": "Cargo Hold #A", "dedicated": false, "free": 100.0},
                    {"container_id": 102, "name": "Cargo Hold #B", "dedicated": false, "free": 40.0},
                    {"container_id": 301, "name": "Cargo Hold #M1", "dedicated": false, "free": 50.0}
                ],
                "items": [
                    {"item_id": 601, "type_name": "Propulsion Engine R10", "quantity": 24.0, "volume": 240.0, "container_id": 301}
                ]
            }),
        );
        client.set_default("move_to_container", json!({"moved": true}));

        let out = execute_move_cargo_merged(
            &mut client,
            Some("Propulsion Engine R10"),
            None,
            Some(24.0),
            &[201],
            &mut ctx,
        )
        .await
        .unwrap();
        assert_eq!(out["moved"], 14.0);
        assert_eq!(out["stayed"], 10.0);
        assert_eq!(out["remaining_in_merged"], 10.0);
        assert_eq!(out["moved_all"], false);
        let msg = out["message"].as_str().unwrap_or("");
        assert!(msg.contains("14") && msg.contains("10") && msg.contains("stayed"), "{msg}");
        let moves: Vec<_> = client.history().iter().filter(|c| c.command == "move_to_container").collect();
        assert_eq!(moves.len(), 2);
        assert_eq!(moves[0].arguments, json!({"item_id": 601, "container_id": 101, "quantity": 10.0}));
        assert_eq!(moves[1].arguments, json!({"item_id": 601, "container_id": 102, "quantity": 4.0}));
    }

    #[tokio::test]
    async fn uninstall_merged_moves_module_from_merged_hold_to_own_hold_and_errors_when_own_full() {
        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &opts);

        // 1. Game drops uninstalled module into merged hold 301; we move it to own hold 101.
        let mut client = MockClient::new();
        client.push_reply(
            "list_modules",
            json!({"modules": [
                {"module_id": 101, "type_name": "Cargo Hold", "online": true, "placement": {"section_id": 7}},
                {"module_id": 301, "type_name": "Cargo Hold", "online": true, "placement": {"section_id": 201}},
                {"module_id": 401, "type_name": "Thruster", "online": true, "placement": {"section_id": 201}}
            ]}),
        );
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 101, "type_name": "Cargo Hold", "online": true, "placement": {"section_id": 7}},
                {"module_id": 301, "type_name": "Cargo Hold", "online": true, "placement": {"section_id": 201}}
            ]}),
        );
        client.push_reply(
            "list_cargo",
            json!({
                "containers": [
                    {"container_id": 101, "name": "Cargo Hold #A", "dedicated": false, "free": 100.0},
                    {"container_id": 301, "name": "Cargo Hold #M1", "dedicated": false, "free": 100.0}
                ],
                "items": []
            }),
        );
        client.set_default(
            "list_cargo",
            json!({
                "containers": [
                    {"container_id": 101, "name": "Cargo Hold #A", "dedicated": false, "free": 100.0},
                    {"container_id": 301, "name": "Cargo Hold #M1", "dedicated": false, "free": 90.0}
                ],
                "items": [
                    {"item_id": 401, "type_name": "Thruster", "quantity": 1.0, "volume": 10.0, "container_id": 301}
                ]
            }),
        );
        client.set_default("get_ship_state", json!({"in_space": true, "solar_system_id": 1, "position": [0.0, 0.0, 0.0], "speed": 0.0}));
        client.set_default("get_temperature", json!({"external": 2.7, "internal": 280.0, "overheat_at": 500.0}));
        client.set_default("get_shell_status", json!({"shell_points": 0.0, "shell_points_cap": 100.0}));
        client.set_default("get_vitals", json!({"hull_hp": 1000.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 800.0}));
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default("uninstall_module", json!({"ok": true}));
        client.set_default("move_to_container", json!({"moved": true}));

        let steps = parse_mission_str(r#"[{"do": "uninstall", "type": "Thruster", "merged": true}]"#).unwrap();
        let (scopes, _) = gmind_mission::derive_mission_permissions(&steps);
        assert!(scopes.contains("cargo"), "uninstall(merged=true) needs cargo scope: {scopes:?}");
        let scoped_opts = RunOptions {
            poll_interval: Duration::ZERO,
            allowed_scopes: scopes.into_iter().collect(),
            merged_section_ids: vec![201],
            ..RunOptions::default()
        };
        let out = gmind_mission::runner::execute_step(&mut client, &steps[0].step, 0.0, &scoped_opts)
            .await
            .unwrap();
        assert_eq!(out["module_id"], 401);
        assert_eq!(out["moved_from_merged_hold"], 301);
        let mc = client.history().iter().rfind(|c| c.command == "move_to_container").unwrap();
        assert_eq!(mc.arguments, json!({"item_id": 401, "container_id": 101}));

        // 2. When ship's own hold has no room, uninstall_merged errors instead of leaving it on the piece.
        let mut full = MockClient::new();
        full.push_reply(
            "list_modules",
            json!({"modules": [
                {"module_id": 101, "type_name": "Cargo Hold", "online": true, "placement": {"section_id": 7}},
                {"module_id": 301, "type_name": "Cargo Hold", "online": true, "placement": {"section_id": 201}},
                {"module_id": 401, "type_name": "Thruster", "online": true, "placement": {"section_id": 201}}
            ]}),
        );
        full.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 101, "type_name": "Cargo Hold", "online": true, "placement": {"section_id": 7}},
                {"module_id": 301, "type_name": "Cargo Hold", "online": true, "placement": {"section_id": 201}}
            ]}),
        );
        full.push_reply(
            "list_cargo",
            json!({
                "containers": [
                    {"container_id": 101, "name": "Cargo Hold #A", "dedicated": false, "free": 0.0},
                    {"container_id": 301, "name": "Cargo Hold #M1", "dedicated": false, "free": 100.0}
                ],
                "items": []
            }),
        );
        full.set_default(
            "list_cargo",
            json!({
                "containers": [
                    {"container_id": 101, "name": "Cargo Hold #A", "dedicated": false, "free": 0.0},
                    {"container_id": 301, "name": "Cargo Hold #M1", "dedicated": false, "free": 90.0}
                ],
                "items": [
                    {"item_id": 401, "type_name": "Thruster", "quantity": 1.0, "volume": 10.0, "container_id": 301}
                ]
            }),
        );
        full.set_default("get_ship_state", json!({"in_space": true, "solar_system_id": 1, "position": [0.0, 0.0, 0.0], "speed": 0.0}));
        full.set_default("get_temperature", json!({"external": 2.7, "internal": 280.0, "overheat_at": 500.0}));
        full.set_default("get_shell_status", json!({"shell_points": 0.0, "shell_points_cap": 100.0}));
        full.set_default("get_vitals", json!({"hull_hp": 1000.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 800.0}));
        full.set_default("list_ships", json!({"ships": []}));
        full.set_default("uninstall_module", json!({"ok": true}));

        let err = execute_uninstall_merged(&mut full, Some("Thruster"), None, &[201], &mut ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("merged hold 301") && err.contains("not enough room"), "{err}");
        assert!(!full.history().iter().any(|c| c.command == "move_to_container"));
    }

    #[tokio::test]
    async fn merge_section_enforces_preview_exterior_and_load_guards() {
        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &opts);

        // 1. Exterior count > 15 aborts without calling merge_section.
        let mut client = MockClient::new();
        client.set_default("list_sections", json!({"sections": [{"section_id": 100}]}));
        client.set_default(
            "get_merge_preview",
            json!({"mergeable": true, "exterior_modules": {"now": 10, "after": 16, "limit": 15}, "sections": []}),
        );
        let err = execute_merge_section(&mut client, None, None, false, &mut ctx)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("exceed limit (15)"), "{err}");
        assert!(!client.history().iter().any(|c| c.command == "merge_section"));

        // 2. Critical load aborts even with allow_overloaded=true.
        let mut client = MockClient::new();
        client.set_default("list_sections", json!({"sections": [{"section_id": 100}]}));
        client.set_default(
            "get_merge_preview",
            json!({"mergeable": true, "exterior_modules": {"now": 8, "after": 10, "limit": 15}, "sections": [{"section_id": 100, "load_mark": "Critical"}]}),
        );
        let err = execute_merge_section(&mut client, None, None, true, &mut ctx)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("critical load"), "{err}");
        assert!(!client.history().iter().any(|c| c.command == "merge_section"));

        // 3. Clean preview proceeds to merge_section.
        let mut client = MockClient::new();
        let on = |section_id: u64| json!({"section_id": section_id});
        client.push_reply("list_sections", json!({"sections": [on(100)]}));
        client.set_default("list_sections", json!({"sections": [on(100), on(200)]}));
        client.set_default(
            "get_merge_preview",
            json!({"mergeable": true, "exterior_modules": {"now": 8, "after": 10, "limit": 15}, "sections": [{"section_id": 100, "load_mark": ""}]}),
        );
        client.set_default("merge_section", json!({"merged": true}));
        let out = execute_merge_section(&mut client, None, None, false, &mut ctx)
            .await
            .unwrap();
        assert_eq!(out["result"]["merged"], true);
        assert!(client.history().iter().any(|c| c.command == "merge_section"));
        assert_eq!(out["new_section_ids"], json!([200]));
    }

    #[tokio::test]
    async fn what_was_merged_hangs_on_the_ship_by_one_joint() {
        let options = RunOptions::default();
        for (merged, joint) in [(&[300][..], Some((300, 4))), (&[200, 300][..], Some((200, 2))), (&[200][..], None), (&[][..], None)] {
            let mut client = MockClient::new();
            client.set_default("list_sections", json!({"sections": [
                {"section_id": 100, "root": true, "joints": [{"connector": 1, "section_id": 200}]},
                {"section_id": 200, "root": false, "joints": [
                    {"connector": 2, "section_id": 100}, {"connector": 3, "section_id": 300}
                ]},
                {"section_id": 300, "root": false, "joints": [{"connector": 4, "section_id": 200}]}
            ]}));
            let found = merged_joint(&mut client, merged, &mut ExecContext::new(0.0, &options)).await;
            assert_eq!(found.ok(), joint, "{merged:?}");
        }
    }

    #[test]
    fn shipbuilding_steps_lint_validation() {
        use gmind_mission::lint::{LintOptions, Severity, lint_mission};
        use gmind_mission::mission::parse_mission_doc_str;

        let valid = r#"{
            "format": 1,
            "name": "section-assembly",
            "steps": [
                { "do": "deliver_section", "module": "Assembler", "section_id": 200 },
                { "do": "install", "type": "Cargo Hold", "from_module": "Assembler", "spot": { "section_id": 300, "level": 0, "x": -2, "y": -5, "rotation": 0 } },
                { "do": "move_module", "module": "Fuel Bay", "spot": { "section_id": 300, "level": 0, "x": 2, "y": -5, "rotation": 90 } },
                { "do": "move_cargo", "type": "Thruster", "container_id": 802 },
                { "do": "link_modules", "source": "Handling Room", "target": "Cutting Laser" },
                { "do": "unlink_modules", "source": "Handling Room", "target": "Cutting Laser" },
                { "do": "detach_section", "section_id": 200, "connector_id": 2, "expected_sections_leaving": 1 },
                { "do": "merge_section", "max_exterior": 15 }
            ]
        }"#;
        let doc = parse_mission_doc_str(valid).unwrap();
        let report = lint_mission(&doc, LintOptions { strict: true });
        assert!(
            report.diagnostics.iter().all(|d| d.severity != Severity::Error),
            "unexpected strict lint errors: {:?}",
            report.diagnostics
        );

        let missing_expect = parse_mission_doc_str(
            r#"{"format": 1, "name": "bad-detach", "steps": [{"do": "detach_section", "section_id": 200, "connector_id": 2, "confirm": true}]}"#,
        )
        .unwrap();
        let r = lint_mission(&missing_expect, LintOptions { strict: true });
        assert!(r.diagnostics.iter().any(|d| d.code == "detach_missing_expectation"));

        // Dry-run detach_section named by module_id alone (confirm omitted -> false) passes strict lint.
        let dry_by_mod = parse_mission_doc_str(
            r#"{"format": 1, "name": "dry-detach", "steps": [{"do": "detach_section", "module_id": 8801}]}"#,
        )
        .unwrap();
        let r_dry = lint_mission(&dry_by_mod, LintOptions { strict: true });
        assert!(
            r_dry.diagnostics.iter().all(|d| d.severity != Severity::Error),
            "{:?}",
            r_dry.diagnostics
        );

        let bad_rot = parse_mission_doc_str(
            r#"{"format": 1, "name": "bad-rot", "steps": [{"do": "move_module", "module": "Fuel Bay", "spot": {"section_id": 300, "level": 0, "x": 0, "y": 0, "rotation": 45}}]}"#,
        )
        .unwrap();
        let r = lint_mission(&bad_rot, LintOptions { strict: true });
        assert!(r.diagnostics.iter().any(|d| d.code == "invalid_spot_rotation"));
    }

    #[tokio::test]
    async fn load_charge_loads_empty_cutting_lasers_only_and_skips_loaded() {
        let mut client = MockClient::new();
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": "laser-1", "type_name": "Cutting Laser", "online": true},
                {"module_id": "laser-2", "type_name": "Cutting Laser", "online": true}
            ]}),
        );
        // laser-1 already has M-Lens loaded; laser-2 has no lens loaded and M-Lens + Synthetic Mining Lens available.
        client.push_reply(
            "list_charges",
            json!({"loaded": {"type_id": 91001, "type_name": "M-Lens"}, "available": []}),
        );
        client.push_reply(
            "list_charges",
            json!({"loaded": null, "available": [
                {"type_id": 91002, "type_name": "Synthetic Mining Lens"},
                {"type_id": 91001, "type_name": "M-Lens"}
            ]}),
        );
        client.set_default("load_charge", json!({"ok": true}));

        let opts = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);
        let out = execute_load_charge(
            &mut client,
            "Cutting Laser",
            Some("M-Lens"),
            &["Synthetic Mining Lens".to_owned()],
            true,
            &mut ctx,
        )
        .await
        .expect("load_charge should load empty laser-2 with M-Lens");
        assert_eq!(out["loaded"].as_array().map(Vec::len), Some(1));
        assert_eq!(out["skipped"].as_array().map(Vec::len), Some(1));
        assert_eq!(out["loaded"][0]["module_id"], "laser-2");
        assert_eq!(out["loaded"][0]["charge"], "M-Lens");
        let calls: Vec<_> = client
            .history()
            .iter()
            .filter(|c| c.command == "load_charge")
            .collect();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments, json!({"module_id": "laser-2", "type_id": 91001}));
    }

    #[tokio::test]
    async fn link_modules_is_idempotent_when_already_linked() {
        let mut client = MockClient::new();
        client.set_default("list_abilities", json!({"modules": []}));
        client.set_default("get_vitals", json!({"engine_output": 100.0, "engine_output_max": 100.0}));
        client.set_default("get_temperature", json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}));
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": "room-1", "type_name": "Handling Room", "online": true},
                {"module_id": "laser-1", "type_name": "Cutting Laser", "online": true}
            ]}),
        );
        client.push_error(
            "link_modules",
            GameError::new(-32000, "already_linked", "They are linked already: unlink_modules drops the link"),
        );
        let opts = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);
        let out = execute_link_modules(
            &mut client,
            &ModuleTarget::ByName("Handling Room".into()),
            &ModuleTarget::ByName("Cutting Laser".into()),
            None,
            &mut ctx,
        )
        .await
        .expect("link_modules must treat 'linked already' as idempotent success");
        assert_eq!(out["already_linked"], true);
    }

    #[tokio::test]
    async fn install_exterior_prefers_existing_type_facing_reports_spots_and_checks_offline_reason() {
        let opts = RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        };

        // 1. With no facing given, prefers the y- facing of an already-fitted online Leap Booster
        //    over a closer x+ spot, and auto-links if the newly fitted module needs a link.
        let mut client = MockClient::new();
        client.set_default("list_abilities", json!({"modules": []}));
        client.set_default("get_vitals", json!({"engine_output": 100.0, "engine_output_max": 100.0}));
        client.set_default("get_temperature", json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}));
        client.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 502, "type_name": "Leap Booster", "quantity": 1}]}),
        );
        client.set_default("show_info", json!({"title": "Leap Booster", "attributes": []}));
        client.set_default(
            "list_exterior_spots",
            json!({"spots": [
                {"section_id": 10, "level": 0, "x": 1, "y": 0, "facing": "x+", "quarter_turns": 0},
                {"section_id": 10, "level": 0, "x": 4, "y": 4, "facing": "y-", "quarter_turns": 3},
            ], "truncated": false}),
        );
        client.set_default("install_exterior_module", json!({"ok": true}));
        client.set_default(
            "list_module_links",
            json!({"modules": [{"module_id": 100, "role": "free"}]}),
        );
        client.set_default("link_modules", json!({"linked": true}));
        // Initial list_modules before install, during wait_for_module_change, after install
        // (held for link), and after auto-link (online).
        let before = json!({"modules": [
            {"module_id": 100, "type_name": "Leap", "online": true, "placement": {"section_id": 10, "level": 0, "x": 0, "y": 0}},
            {"module_id": 501, "type_name": "Leap Booster", "online": true, "placement": {"section_id": 10, "level": 0, "x": 3, "y": 4, "facing": "y-", "quarter_turns": 3}},
        ]});
        let held = json!({"modules": [
            {"module_id": 100, "type_name": "Leap", "online": true, "placement": {"section_id": 10, "level": 0, "x": 0, "y": 0}},
            {"module_id": 501, "type_name": "Leap Booster", "online": true, "placement": {"section_id": 10, "level": 0, "x": 3, "y": 4, "facing": "y-", "quarter_turns": 3}},
            {"module_id": 502, "type_name": "Leap Booster", "online": false, "offline_reason": "Held back: it needs a link from an online Module", "placement": {"section_id": 10, "level": 0, "x": 4, "y": 4, "facing": "y-", "quarter_turns": 3}},
        ]});
        let online = json!({"modules": [
            {"module_id": 100, "type_name": "Leap", "online": true, "placement": {"section_id": 10, "level": 0, "x": 0, "y": 0}},
            {"module_id": 501, "type_name": "Leap Booster", "online": true, "placement": {"section_id": 10, "level": 0, "x": 3, "y": 4, "facing": "y-", "quarter_turns": 3}},
            {"module_id": 502, "type_name": "Leap Booster", "online": true, "offline_reason": null, "placement": {"section_id": 10, "level": 0, "x": 4, "y": 4, "facing": "y-", "quarter_turns": 3}},
        ]});
        client.push_reply("list_modules", before.clone());
        client.push_reply("list_modules", before.clone());
        client.push_reply("list_modules", before.clone());
        client.push_reply("list_modules", before);
        client.push_reply("list_modules", held.clone());
        client.push_reply("list_modules", held);
        client.set_default("list_modules", online);
        let mut ctx = ExecContext::new(0.0, &opts);
        let out = execute_install_exterior(&mut client, "Leap Booster", None, None, None, &mut ctx)
            .await
            .unwrap();
        assert_eq!(out["spot"]["facing"], "y-");
        assert_eq!(out["linked_to"], 100);

        // 2. When requested facing is absent, error reports listed spot count and seen facings.
        let mut no_face = MockClient::new();
        no_face.set_default("list_abilities", json!({"modules": []}));
        no_face.set_default("get_vitals", json!({"engine_output": 100.0, "engine_output_max": 100.0}));
        no_face.set_default("get_temperature", json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}));
        no_face.set_default("list_modules", json!({"modules": []}));
        no_face.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 503, "type_name": "Leap Booster", "quantity": 1}]}),
        );
        no_face.set_default("show_info", json!({"title": "Leap Booster", "attributes": []}));
        no_face.set_default(
            "list_exterior_spots",
            json!({"spots": [
                {"section_id": 10, "level": 0, "x": 1, "y": 0, "facing": "x+", "quarter_turns": 0},
                {"section_id": 10, "level": 0, "x": -1, "y": 0, "facing": "x-", "quarter_turns": 0},
            ], "truncated": false}),
        );
        let mut ctx2 = ExecContext::new(0.0, &opts);
        let err = execute_install_exterior(&mut no_face, "Leap Booster", Some("y-"), None, None, &mut ctx2)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("facing \"y-\"") && err.contains("2 spot(s) listed") && err.contains("x+, x-"),
            "{err}"
        );

        // 3. When the installed module is held offline for facing, rollback uninstalls it and
        //    bails with the facing reason if no alternative spot remains.
        let mut bad_face = MockClient::new();
        bad_face.set_default("list_abilities", json!({"modules": []}));
        bad_face.set_default("get_vitals", json!({"engine_output": 100.0, "engine_output_max": 100.0}));
        bad_face.set_default("get_temperature", json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}));
        bad_face.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 504, "type_name": "Leap Booster", "quantity": 1}]}),
        );
        bad_face.set_default("show_info", json!({"title": "Leap Booster", "attributes": []}));
        bad_face.set_default(
            "list_exterior_spots",
            json!({"spots": [
                {"section_id": 10, "level": 0, "x": 1, "y": 0, "facing": "x+", "quarter_turns": 0},
            ], "truncated": false}),
        );
        bad_face.set_default("install_exterior_module", json!({"ok": true}));
        bad_face.set_default("uninstall_module", json!({"ok": true}));
        bad_face.push_reply("list_modules", json!({"modules": []}));
        bad_face.push_reply("list_modules", json!({"modules": []}));
        bad_face.push_reply("list_modules", json!({"modules": []}));
        bad_face.push_reply("list_modules", json!({"modules": []}));
        bad_face.push_reply(
            "list_modules",
            json!({"modules": [
                {"module_id": 504, "type_name": "Leap Booster", "online": false, "offline_reason": "must face backward"}
            ]}),
        );
        bad_face.push_reply(
            "list_modules",
            json!({"modules": [
                {"module_id": 504, "type_name": "Leap Booster", "online": false, "offline_reason": "must face backward"}
            ]}),
        );
        bad_face.set_default("list_modules", json!({"modules": []}));
        let mut ctx3 = ExecContext::new(0.0, &opts);
        let err3 = execute_install_exterior(&mut bad_face, "Leap Booster", None, None, None, &mut ctx3)
            .await
            .unwrap_err()
            .to_string();
        assert!(err3.contains("must face backward"), "{err3}");
        assert!(
            bad_face
                .history()
                .iter()
                .any(|c| c.command == "uninstall_module" && c.arguments["module_id"] == 504),
            "must roll back misaligned module instead of leaving it bolted on"
        );
    }

    /// A ship of nine Sections with 190 spots each, of which the game lists 60 at a time, for one Section when asked.
    struct ManySpots {
        client: MockClient,
        fitted: Vec<Value>,
        pages: Vec<Option<u64>>,
        works_at: (u64, &'static str),
    }

    impl GhostClient for ManySpots {
        type Beside = MockClient;

        async fn beside(&self) -> Result<Self::Beside> {
            self.client.beside().await
        }

        fn holds_lease(&self) -> bool {
            self.client.holds_lease()
        }

        async fn try_claim(&mut self, controller_id: &str, ttl_s: u32) -> Result<Value> {
            self.client.try_claim(controller_id, ttl_s).await
        }

        async fn release(&mut self) -> Result<()> {
            self.client.release().await
        }

        async fn wait_event(&mut self, names: &[&str], timeout: Duration) -> Result<Option<Value>> {
            self.client.wait_event(names, timeout).await
        }

        fn kept(&mut self) -> Option<gmind_client::KeptGuard<'_>> {
            self.client.kept()
        }

        fn since_landing(&self) -> Option<Duration> {
            self.client.since_landing()
        }

        fn recent_events(&self, name: &str, within: Duration) -> Option<Vec<Value>> {
            self.client.recent_events(name, within)
        }

        fn set_harmless(&self, ships: HashSet<String>) {
            self.client.set_harmless(ships);
        }

        fn is_in_front(&self) -> Option<bool> {
            self.client.is_in_front()
        }

        async fn call(&mut self, command: &str, args: Value) -> Result<Value> {
            match command {
                "list_exterior_spots" => {
                    let only = args["section_id"].as_u64();
                    self.pages.push(only);
                    let all: Vec<_> = (1..=9_u64)
                        .filter(|section| only.is_none_or(|id| id == *section))
                        .flat_map(|section| (0..190).map(move |x| {
                            let side = ["up", "down", "x-", "x+", "y-"][x % 5];
                            json!({"section_id": section, "level": 3, "x": x, "y": 1, "quarter_turns": 0, "facing": side})
                        }))
                        .filter(|spot| !self.fitted.iter().any(|m| m["placement"]["section_id"] == spot["section_id"]
                            && m["placement"]["x"] == spot["x"]))
                        .collect();
                    let first = args["offset"].as_u64().unwrap() as usize;
                    let page: Vec<_> = all.iter().skip(first).take(60).cloned().collect();
                    Ok(json!({"count": all.len(), "spots": page}))
                }
                "install_exterior_module" => {
                    let is_good = (args["section_id"].as_u64().unwrap(), args["facing"].as_str().unwrap()) == self.works_at;
                    self.fitted.push(json!({
                        "module_id": 700 + self.fitted.len(), "type_name": "Leap Booster", "online": is_good,
                        "offline_reason": if is_good { Value::Null } else { json!("must face backward") },
                        "placement": args,
                    }));
                    Ok(json!({"fitted": true}))
                }
                "uninstall_module" => {
                    self.fitted.retain(|m| m["module_id"] != args["module_id"]);
                    Ok(json!({"ok": true}))
                }
                "list_modules" => Ok(json!({"modules": self.fitted})),
                _ => self.client.call(command, args).await,
            }
        }
    }

    #[tokio::test]
    async fn boosters_on_a_large_ship_list_its_spots_once_and_then_only_the_section_that_works() {
        let mut client = MockClient::new();
        client.set_default("list_abilities", json!({"modules": []}));
        client.set_default("get_vitals", json!({"engine_output": 100.0, "engine_output_max": 100.0}));
        client.set_default("get_temperature", json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}));
        client.set_default("list_cargo", json!({"items": [{"item_id": 502, "type_name": "Leap Booster", "quantity": 6}]}));
        client.set_default("show_info", json!({"title": "Leap Booster", "attributes": []}));
        let mut ship = ManySpots { client, fitted: Vec::new(), pages: Vec::new(), works_at: (3, "x-") };
        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &opts);

        // Several places are refused before the one that works, and the spots are listed once for all of them.
        let first = execute_install_exterior(&mut ship, "Leap Booster", None, None, None, &mut ctx).await.unwrap();
        assert_eq!((&first["spot"]["section_id"], &first["spot"]["facing"]), (&json!(3), &json!("x-")));
        assert_eq!(ship.pages, vec![None; 29]);

        // The next one goes beside it, and the game is asked for that Section alone.
        ship.pages.clear();
        let second = execute_install_exterior(&mut ship, "Leap Booster", None, None, None, &mut ctx).await.unwrap();
        assert_eq!((&second["spot"]["section_id"], &second["spot"]["facing"]), (&json!(3), &json!("x-")));
        assert_eq!(ship.pages, vec![Some(3); 4]);

        // A Section without the wanted side still says what the whole ship has.
        let none = execute_install_exterior(&mut ship, "Leap Booster", Some("y+"), Some(3), None, &mut ctx).await;
        let none = none.unwrap_err().to_string();
        assert!(none.contains("1708 spot(s) listed across sections [1, 2, 3, 4, 5, 6, 7, 8, 9]"), "{none}");
    }

    #[tokio::test]
    async fn install_exterior_spreads_cast_torches_across_opposite_and_distinct_facings() {
        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };

        // 1. Existing Cast Torch on y+: next Cast Torch must pick opposite facing y- (not bunch on y+).
        let mut client = MockClient::new();
        client.set_default("list_abilities", json!({"modules": []}));
        client.set_default("get_vitals", json!({"engine_output": 100.0, "engine_output_max": 100.0}));
        client.set_default("get_temperature", json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}));
        client.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 601, "type_name": "Cast Torch", "quantity": 1}]}),
        );
        client.set_default("show_info", json!({"title": "Cast Torch", "attributes": []}));
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 600, "type_name": "Cast Torch", "online": true,
                 "placement": {"section_id": 10, "level": 0, "x": -2, "y": 4, "facing": "y+"}}
            ]}),
        );
        client.set_default(
            "list_exterior_spots",
            json!({"spots": [
                {"section_id": 10, "level": 0, "x": -3, "y": 4, "facing": "y+", "quarter_turns": 0},
                {"section_id": 10, "level": 0, "x": 4, "y": 0, "facing": "x+", "quarter_turns": 0},
                {"section_id": 10, "level": 0, "x": 0, "y": -4, "facing": "y-", "quarter_turns": 0},
            ], "truncated": false}),
        );
        client.set_default("install_exterior_module", json!({"ok": true}));
        let mut ctx = ExecContext::new(0.0, &opts);
        let out = execute_install_exterior(&mut client, "Cast Torch", None, None, None, &mut ctx).await.unwrap();
        assert_eq!(out["spot"]["facing"], "y-", "2nd Cast Torch must prefer opposite face y-: {out}");

        // 2. Existing Cast Torches on y+ and y-: 3rd Cast Torch must pick unused facing x+.
        let mut third = MockClient::new();
        third.set_default("list_abilities", json!({"modules": []}));
        third.set_default("get_vitals", json!({"engine_output": 100.0, "engine_output_max": 100.0}));
        third.set_default("get_temperature", json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}));
        third.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 602, "type_name": "Cast Torch", "quantity": 1}]}),
        );
        third.set_default("show_info", json!({"title": "Cast Torch", "attributes": []}));
        third.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 600, "type_name": "Cast Torch", "online": true,
                 "placement": {"section_id": 10, "level": 0, "x": -2, "y": 4, "facing": "y+"}},
                {"module_id": 601, "type_name": "Cast Torch", "online": true,
                 "placement": {"section_id": 10, "level": 0, "x": 0, "y": -4, "facing": "y-"}}
            ]}),
        );
        third.set_default(
            "list_exterior_spots",
            json!({"spots": [
                {"section_id": 10, "level": 0, "x": -3, "y": 4, "facing": "y+", "quarter_turns": 0},
                {"section_id": 10, "level": 0, "x": 1, "y": -4, "facing": "y-", "quarter_turns": 0},
                {"section_id": 10, "level": 0, "x": 4, "y": 0, "facing": "x+", "quarter_turns": 0},
            ], "truncated": false}),
        );
        third.set_default("install_exterior_module", json!({"ok": true}));
        let mut ctx2 = ExecContext::new(0.0, &opts);
        let out2 = execute_install_exterior(&mut third, "Cast Torch", None, None, None, &mut ctx2).await.unwrap();
        assert_eq!(out2["spot"]["facing"], "x+", "3rd Cast Torch must pick unused face x+: {out2}");
    }

    #[tokio::test]
    async fn install_exterior_waits_for_transient_coming_online_and_recovers_on_retry() {
        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };

        // 1. Newly fitted Cast Torch initially reports "Waiting to come online", then comes online.
        let mut wait_on = MockClient::new();
        wait_on.set_default("list_abilities", json!({"modules": []}));
        wait_on.set_default("get_vitals", json!({"engine_output": 100.0, "engine_output_max": 100.0}));
        wait_on.set_default("get_temperature", json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}));
        wait_on.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 701, "type_name": "Cast Torch", "quantity": 1}]}),
        );
        wait_on.set_default("show_info", json!({"title": "Cast Torch", "attributes": []}));
        wait_on.set_default(
            "list_exterior_spots",
            json!({"spots": [{"section_id": 10, "level": 0, "x": 4, "y": 0, "facing": "x+", "quarter_turns": 0}], "truncated": false}),
        );
        wait_on.set_default("install_exterior_module", json!({"ok": true}));
        wait_on.push_reply("list_modules", json!({"modules": []}));
        wait_on.push_reply("list_modules", json!({"modules": []}));
        wait_on.push_reply(
            "list_modules",
            json!({"modules": [{"module_id": 701, "type_name": "Cast Torch", "online": false, "offline_reason": "Waiting to come online"}]}),
        );
        wait_on.push_reply(
            "list_modules",
            json!({"modules": [{"module_id": 701, "type_name": "Cast Torch", "online": false, "offline_reason": "Waiting to come online"}]}),
        );
        wait_on.set_default(
            "list_modules",
            json!({"modules": [{"module_id": 701, "type_name": "Cast Torch", "online": true}]}),
        );
        let mut ctx = ExecContext::new(0.0, &opts);
        let out = execute_install_exterior(&mut wait_on, "Cast Torch", None, None, None, &mut ctx).await.unwrap();
        assert_eq!(out["type"], "Cast Torch");

        // 2. Retry when cargo is empty because the torch is already fitted and waiting to come online.
        let mut retry = MockClient::new();
        retry.set_default("list_abilities", json!({"modules": []}));
        retry.set_default("list_cargo", json!({"items": []}));
        retry.push_reply(
            "list_modules",
            json!({"modules": [{"module_id": 701, "type_name": "Cast Torch", "online": false, "offline_reason": "Waiting to come online"}]}),
        );
        retry.set_default(
            "list_modules",
            json!({"modules": [{"module_id": 701, "type_name": "Cast Torch", "online": true}]}),
        );
        let mut ctx2 = ExecContext::new(0.0, &opts);
        let out2 = execute_install_exterior(&mut retry, "Cast Torch", None, None, None, &mut ctx2).await.unwrap();
        assert_eq!(out2["already_fitted"], true);
        assert_eq!(out2["online"], true);
    }

    #[tokio::test]
    async fn install_exterior_with_section_id_picks_anchor_only_on_requested_section() {
        let opts = RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        };
        let mut client = MockClient::new();
        client.set_default("list_abilities", json!({"modules": []}));
        client.set_default("show_info", json!({"attributes": []}));
        client.set_default("get_vitals", json!({"engine_output": 100.0, "engine_output_max": 100.0}));
        client.set_default("list_cargo", json!({"items": [{"item_id": 910, "type_name": "Hatch"}]}));
        client.set_default("get_ship_stats", json!({"power_available": 100.0, "power_used": 10.0}));
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 101, "type_name": "Command Module", "online": true, "placement": {"section_id": 100, "level": 0, "x": 0, "y": 0}}
            ]}),
        );
        client.set_default(
            "list_exterior_spots",
            json!({
                "truncated": false,
                "spots": [
                    {"section_id": 100, "level": 0, "x": 1, "y": 0, "facing": "x+", "quarter_turns": 0},
                    {"section_id": 200, "level": 1, "x": 2, "y": -1, "facing": "y+", "quarter_turns": 1}
                ]
            }),
        );
        client.set_default("install_exterior_module", json!({"installed": true}));
        let mut ctx = ExecContext::new(0.0, &opts);
        let out = execute_install_exterior(&mut client, "Hatch", None, Some(200), None, &mut ctx)
            .await
            .unwrap();
        assert_eq!(out["spot"]["section_id"], 200);
        let call = client
            .history()
            .iter()
            .find(|c| c.command == "install_exterior_module")
            .unwrap();
        assert_eq!(call.arguments["section_id"], 200);
        assert_eq!(call.arguments["x"], 2);

        // Requesting a section_id with no listed spots fails cleanly and names the sections that DO have spots.
        let mut missing = MockClient::new();
        missing.set_default("list_abilities", json!({"modules": []}));
        missing.set_default("show_info", json!({"attributes": []}));
        missing.set_default("get_vitals", json!({"engine_output": 100.0, "engine_output_max": 100.0}));
        missing.set_default("list_cargo", json!({"items": [{"item_id": 910, "type_name": "Hatch"}]}));
        missing.set_default("get_ship_stats", json!({"power_available": 100.0, "power_used": 10.0}));
        missing.set_default("list_modules", json!({"modules": []}));
        missing.set_default(
            "list_exterior_spots",
            json!({
                "truncated": false,
                "spots": [{"section_id": 100, "level": 0, "x": 1, "y": 0, "facing": "x+", "quarter_turns": 0}]
            }),
        );
        let mut ctx2 = ExecContext::new(0.0, &opts);
        let err = execute_install_exterior(&mut missing, "Hatch", None, Some(300), None, &mut ctx2)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("on section 300") && err.contains("100"), "{err}");
    }

    #[tokio::test]
    async fn install_exterior_rolls_back_rotated_section_and_finds_working_aft_face() {
        let opts = RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        };
        // Multi-section hull: section 10 has an online Leap Booster on y- (no free spots left on
        // section 10), while rotated section 20 has spots on y- (held back: must face backward)
        // and x+ (aligned aft, comes online).
        let mut client = MockClient::new();
        client.set_default("list_abilities", json!({"modules": []}));
        client.set_default("get_vitals", json!({"engine_output": 100.0, "engine_output_max": 100.0}));
        client.set_default("get_temperature", json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}));
        client.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 801, "type_name": "Leap Booster", "quantity": 1}]}),
        );
        client.set_default("show_info", json!({"title": "Leap Booster", "attributes": []}));
        client.set_default(
            "list_exterior_spots",
            json!({"spots": [
                {"section_id": 20, "level": 0, "x": 1, "y": 0, "facing": "y-", "quarter_turns": 0},
                {"section_id": 20, "level": 0, "x": 2, "y": 0, "facing": "x+", "quarter_turns": 1},
            ], "truncated": false}),
        );
        client.set_default("install_exterior_module", json!({"ok": true}));
        client.set_default("uninstall_module", json!({"ok": true}));

        let base = json!({"modules": [
            {"module_id": 100, "type_name": "Leap", "online": true, "placement": {"section_id": 10, "level": 0, "x": 0, "y": 0}},
            {"module_id": 501, "type_name": "Leap Booster", "online": true, "placement": {"section_id": 10, "level": 0, "x": 3, "y": 4, "facing": "y-"}},
        ]});
        let bad_attempt = json!({"modules": [
            {"module_id": 100, "type_name": "Leap", "online": true, "placement": {"section_id": 10, "level": 0, "x": 0, "y": 0}},
            {"module_id": 501, "type_name": "Leap Booster", "online": true, "placement": {"section_id": 10, "level": 0, "x": 3, "y": 4, "facing": "y-"}},
            {"module_id": 801, "type_name": "Leap Booster", "online": false, "offline_reason": "Held back: must face backward", "placement": {"section_id": 20, "level": 0, "x": 1, "y": 0, "facing": "y-"}},
        ]});
        let good_attempt = json!({"modules": [
            {"module_id": 100, "type_name": "Leap", "online": true, "placement": {"section_id": 10, "level": 0, "x": 0, "y": 0}},
            {"module_id": 501, "type_name": "Leap Booster", "online": true, "placement": {"section_id": 10, "level": 0, "x": 3, "y": 4, "facing": "y-"}},
            {"module_id": 801, "type_name": "Leap Booster", "online": true, "offline_reason": null, "placement": {"section_id": 20, "level": 0, "x": 2, "y": 0, "facing": "x+"}},
        ]});
        // Attempt 1: 4 pre-install checks -> installed on (20, y-) -> held back -> rolled back -> gone.
        for _ in 0..4 {
            client.push_reply("list_modules", base.clone());
        }
        client.push_reply("list_modules", bad_attempt.clone());
        client.push_reply("list_modules", bad_attempt);
        client.push_reply("list_modules", base.clone());
        // Attempt 2: 4 pre-install checks -> installed on (20, x+) -> online.
        for _ in 0..4 {
            client.push_reply("list_modules", base.clone());
        }
        client.set_default("list_modules", good_attempt);

        let mut ctx = ExecContext::new(0.0, &opts);
        let out = execute_install_exterior(&mut client, "Leap Booster", None, None, None, &mut ctx)
            .await
            .unwrap();
        assert_eq!(out["spot"]["section_id"], 20);
        assert_eq!(out["spot"]["facing"], "x+");
        let installs: Vec<_> = client
            .history()
            .iter()
            .filter(|c| c.command == "install_exterior_module")
            .map(|c| (c.arguments["section_id"].as_u64(), c.arguments["facing"].as_str().unwrap().to_owned()))
            .collect();
        assert_eq!(installs, vec![(Some(20), "y-".into()), (Some(20), "x+".into())]);
        let uninstalls: Vec<_> = client
            .history()
            .iter()
            .filter(|c| c.command == "uninstall_module")
            .map(|c| c.arguments["module_id"].clone())
            .collect();
        assert_eq!(uninstalls, vec![json!(801)], "misaligned first attempt must be uninstalled before retrying");
    }

    #[tokio::test]
    async fn install_exterior_prefers_aligned_section_when_facing_given_without_section_id() {
        let opts = RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        };
        let mut client = MockClient::new();
        client.set_default("list_abilities", json!({"modules": []}));
        client.set_default("get_vitals", json!({"engine_output": 100.0, "engine_output_max": 100.0}));
        client.set_default("get_temperature", json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}));
        client.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 802, "type_name": "Leap Twin Booster", "quantity": 1}]}),
        );
        client.set_default("show_info", json!({"title": "Leap Twin Booster", "attributes": []}));
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 10, "type_name": "Thruster", "online": true, "placement": {"section_id": 10, "level": 0, "x": 5, "y": 5, "facing": "y-"}},
                {"module_id": 20, "type_name": "Cargo Hold", "online": true, "placement": {"section_id": 20, "level": 0, "x": 0, "y": 0}},
            ]}),
        );
        // Section 20 has a closer y- spot (distance 1 to online Cargo Hold), but section 10 already
        // proved y- faces aft via its online Thruster, so section 10 must be chosen first.
        client.set_default(
            "list_exterior_spots",
            json!({"spots": [
                {"section_id": 20, "level": 0, "x": 1, "y": 0, "facing": "y-", "quarter_turns": 0},
                {"section_id": 10, "level": 0, "x": 0, "y": 0, "facing": "y-", "quarter_turns": 3},
            ], "truncated": false}),
        );
        client.set_default("install_exterior_module", json!({"ok": true}));

        let mut ctx = ExecContext::new(0.0, &opts);
        let out = execute_install_exterior(&mut client, "Leap Twin Booster", Some("y-"), None, None, &mut ctx)
            .await
            .unwrap();
        assert_eq!(out["spot"]["section_id"], 10);
        assert_eq!(out["spot"]["facing"], "y-");
    }
}

mod harvest_tests {
    use anyhow::Result;
    use gmind_spec::run_options::server_day;
    use std::time::UNIX_EPOCH;
    use ghost_world::shapes::{add, cross, dot, normalize, scale};
    use gmind_client::GhostClient;
    use gmind_mission::exec::ExecContext;
    use gmind_mission::resolve::parse_vec3;
    use gmind_mission::safety::{SafetySnapshot, read_safety_snapshot};
    use gmind_mission::step::{MissionStep, ModuleTarget, Step, parse_mission_str};
    use serde_json::{Value, json};
    use std::collections::{BTreeMap, BTreeSet, HashSet};
    use std::time::Duration;
    use gmind_mission::exec::beam::cut;
    use gmind_mission::exec::harvest::*;
    use gmind_mission::exec::Progress;
    use gmind_testgame::leap_game::{LeapGame, SCANNER_ID};
    use gmind_mission::runner::RunOptions;
    use gmind_mission::safety::SafetyLimits;
    use gmind_mission::telemetry::LogSink;
    use ghost_world::shapes::{Vec3, norm, sub};
    use gmind_client::MockClient;
    use std::sync::Arc;

    fn fast_opts() -> RunOptions {
        RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_scan_does_not_hide_who_comes_by() {
        let here = [500_000.0, 0.0, 0.0];
        for (company, hit) in [(false, false), (true, false), (false, true)] {
            let mut game = LeapGame::new(here, [0.0; 3], 0.0);
            let signals = Some(std::sync::Arc::clone(&game.signals));
            let options = RunOptions { signals, ..RunOptions::default() };
            if hit {
                game.hits = vec![(4.5, 16.0)];
            }
            if company {
                // Far off at the first look, and beside the ship at the second, 4 s into the scan.
                let place = |km: f64| [here[0], 0.0, 1_000.0 * (km - 4.0 * 50.0)];
                game.players = [("First", 3.0), ("Second", 4.0), ("Third", 5.0)]
                    .map(|(name, km)| (name, place(km), [0.0, 0.0, 50_000.0]))
                    .into();
            }
            let mut ctx = ExecContext::new(0.0, &options);
            let scanned = run_scan(&mut game, json!({"module_id": SCANNER_ID, "angle": 45.0}), &mut ctx).await;
            if !company && !hit {
                assert!(scanned.unwrap());
                assert!((7.0..8.0).contains(&game.time_s), "scanned until {:.1} s", game.time_s);
                continue;
            }
            let left = format!("{:#}", scanned.unwrap_err());
            assert!(left.contains("aborted while scanning"), "{left}");
            assert_eq!(left.contains("combat event"), hit, "{left}");
            assert!((4.0..6.0).contains(&game.time_s), "scanned until {:.1} s", game.time_s);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_scan_that_the_game_refuses_fails_with_what_it_says() {
        const SAYS: &str = "Not possible while the Mass Displacement Shield is active.";
        let options = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &options);
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        let scan = json!({"module_id": SCANNER_ID, "angle": 45.0});
        // Without enough charge the search goes on, because the next scan may have it.
        game.scans_fail_from_s = 0.0;
        assert!(run_scan(&mut game, scan.clone(), &mut ctx).await.unwrap());
        let tells = |game: &LeapGame, kind, text| {
            let told = json!({"event": "game_message", "payload": {"kind": kind, "text": text}});
            game.signals.ingest(&told, None);
        };
        tells(&game, "notify", "Your cargo is full.");
        game.scans_refused = Some(SAYS);
        let why = run_scan(&mut game, scan, &mut ctx).await.unwrap_err().to_string();
        assert_eq!(why, format!("the scan failed: REFUSED: {SAYS}"));
        // The game tells of shots by messages too, and an old one is not about this scan.
        tells(&game, "combat", "Caird misses you completely");
        let ended = |reason| json!({"event": "scan_finished", "payload": {"outcome": "failed", "reason": reason}});
        assert_eq!(check_scan(&game, &ended("REFUSED")).unwrap_err().to_string(), why);
        game.pass(11.0).await;
        let why = check_scan(&game, &ended("NO_SENSOR_LINK")).unwrap_err().to_string();
        assert_eq!(why, "the scan failed: NO_SENSOR_LINK");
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
            json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 200.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
        );
        client.set_default("list_ships", json!({"ships": []}));
    }

    #[tokio::test]
    async fn an_extraction_does_not_begin_beside_raiders_who_could_destroy_the_ship() {
        let mut client = MockClient::new();
        seed_clean(&mut client);
        let extractor = json!({"module_id": "ext-1", "type_name": "Crude Matter Extractor", "online": true});
        client.set_default("list_modules", json!({"modules": [extractor]}));
        client.set_default("get_beam_state", json!({"range": 15_000.0, "firing": false}));
        let fault = json!({"ball_id": "fault-1", "type_name": "Rift Fault", "distance": 5_000.0});
        client.set_default("list_nearby", json!({"objects": [fault]}));
        client.set_default("get_direction", json!({"direction": [1.0, 0.0, 0.0], "distance": 5_000.0}));
        let raider = json!({"ball_id": "raider-1", "type_name": "Shambler", "npc": true, "distance": 5_000.0});
        client.set_default("list_ships", json!({"ships": vec![raider; 5]}));
        client.set_default("start_mining", json!({"ok": true})).set_default("stop_mining", json!({"ok": true}));
        let opts = fast_opts();
        let mut ctx = ExecContext::new(0.0, &opts);
        let out = execute_extract(&mut client, None, Some(1), None, None, None, Some(false), &mut ctx).await;
        let err = out.unwrap_err().to_string();
        assert!(err.starts_with("aborted during extract: estimate only (no hit): if every raider attacked now"), "{err}");
        assert!(client.history().iter().all(|call| call.command != "start_mining"));
    }

    #[tokio::test]
    async fn extract_retries_cannot_activate_and_toohot_stops_at_want_and_casts_away() {
        let mut client = MockClient::new();
        seed_clean(&mut client);
        client.set_default(
            "list_modules",
            json!({"modules": [{"module_id": "ext-1", "type_name": "Crude Matter Extractor", "online": true}]}),
        );
        client.set_default("get_beam_state", json!({"range": 15_000.0, "firing": false}));
        client.set_default(
            "list_nearby",
            json!({"objects": [{"ball_id": "fault-1", "type_name": "Rift Fault", "group_name": "Crude Rift", "distance": 5_000.0}]}),
        );
        client.set_default("get_direction", json!({"direction": [1.0, 0.0, 0.0], "distance": 5_000.0}));
        client.push_error(
            "start_mining",
            gmind_client::GameError::new(-32000, "CannotActivate", "settling"),
        );
        client.push_error(
            "start_mining",
            gmind_client::GameError::new(-32000, "TooHot", "cooling down"),
        );
        client.set_default("start_mining", json!({"ok": true}));
        client.set_default("stop_mining", json!({"ok": true}));
        client.push_reply("list_cargo", json!({"items": []}));
        client.push_reply("list_cargo", json!({"items": []}));
        client.push_reply("list_cargo", json!({"items": []}));
        client.set_default(
            "list_cargo",
            json!({"items": [{"type_name": "Crude Matter", "quantity": 30.0}]}),
        );
        client.set_default("cast_plot", json!({"ok": true}));
        client.set_default("cast_commit", json!({"ok": true}));
        client.push_reply(
            "get_cast_status",
            json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": true, "off_rad": 0.001}}),
        );
        client.set_default(
            "get_cast_status",
            json!({"arrival": {"outcome": "arrived"}, "charging": false, "phase": null, "plot": null}),
        );

        let opts = fast_opts();
        let mut ctx = ExecContext::new(0.0, &opts);
        let out = execute_extract(
            &mut client,
            Some(30.0),
            Some(600),
            Some([100_000.0, 0.0, 0.0]),
            None,
            None,
            Some(true),
            &mut ctx,
        )
        .await
        .unwrap();
        assert_eq!(out["retries"], json!(2));
        assert_eq!(out["bursts"], json!(1));
        assert_eq!(out["crude_matter"], json!(30.0));
        assert_eq!(out["cast_escaped"], json!(true));
        assert!(client.history().iter().any(|c| c.command == "cast_commit"));
    }

    #[tokio::test]
    async fn harvest_bails_on_zero_rocks_and_retries_start_mining_cooldown() {
        // Case 1: 0 matching rocks -> must bail instead of returning silent Ok(cuts=0).
        let mut empty_client = MockClient::new();
        seed_clean(&mut empty_client);
        empty_client.set_default(
            "list_modules",
            json!({"modules": [{"module_id": "laser-1", "type_name": "Cutting Laser", "online": true}]}),
        );
        empty_client.set_default("list_charges", json!({"loaded": {"type_name": "Lens"}, "available": []}));
        empty_client.set_default("list_nearby", json!({"objects": []}));
        empty_client.set_default("list_overview", json!({"objects": []}));
        empty_client.set_default("list_cargo", json!({"items": []}));
        let mut yields = BTreeMap::new();
        yields.insert("Grist Ore".into(), 10.0);
        let opts = fast_opts();
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = execute_harvest(
            &mut empty_client,
            &HarvestParams {
                target: None,
                kind: "Grist",
                stock: Some(100.0),
                yields: &yields,
                max_cuts: Some(2),
                cut_s: Some(2),
                max_rock_s: Some(20),
                min_pieces_per_min: None,
                min_fuel_kg: None,
                search_range_m: None,
                require_clear_exit: None,
                light_early: true,
                pickup_beat: false,
            stand_m: None,
            },
            &mut ctx,
        )
        .await
        .expect_err("harvest with 0 matching rocks must fail instead of silent Ok");
        assert!(err.to_string().contains("no harvestable"), "{err:#}");

        // Case 2: start_mining hits module cooldown once, retries, and completes cut.
        let mut cd_client = MockClient::new();
        seed_clean(&mut cd_client);
        cd_client.set_default(
            "list_modules",
            json!({"modules": [{"module_id": "laser-1", "type_name": "Cutting Laser", "online": true}]}),
        );
        cd_client.set_default("list_charges", json!({"loaded": {"type_name": "Lens"}, "available": []}));
        cd_client.push_reply(
            "list_nearby",
            json!({"objects": [{"ball_id": "rock-1", "type_name": "Grist", "group_name": "Asteroid", "distance": 1_200.0}]}),
        );
        cd_client.set_default("list_nearby", json!({"objects": []}));
        cd_client.push_error(
            "start_mining",
            gmind_client::GameError::new(
                -32000,
                "game_error",
                "No fitted module can mine right now: module 123 cooldown",
            ),
        );
        cd_client.set_default("start_mining", json!({"ok": true}));
        cd_client.set_default("stop_mining", json!({"ok": true}));
        cd_client.push_reply("list_cargo", json!({"items": []}));
        cd_client.set_default(
            "list_cargo",
            json!({"items": [{"type_name": "Grist Ore", "quantity": 15.0}]}),
        );
        let mut ctx2 = ExecContext::new(0.0, &opts);
        let out = execute_harvest(
            &mut cd_client,
            &HarvestParams {
                target: None,
                kind: "Grist",
                stock: Some(100.0),
                yields: &yields,
                max_cuts: Some(2),
                cut_s: Some(2),
                max_rock_s: Some(20),
                min_pieces_per_min: None,
                min_fuel_kg: None,
                search_range_m: None,
                require_clear_exit: None,
                light_early: true,
                pickup_beat: false,
            stand_m: None,
            },
            &mut ctx2,
        )
        .await
        .expect("start_mining cooldown must retry cleanly");
        assert_eq!(out["cuts"], json!(1));
        assert_eq!(
            cd_client
                .history()
                .iter()
                .filter(|c| c.command == "start_mining")
                .count(),
            2
        );
    }

    /// One cut of 37 s into a rock beside the ship, with up to 12 parked players around.
    async fn cut_once(game: &mut LeapGame) -> Result<Value> {
        cut_for(game, 0.0, 1).await
    }

    async fn cut_for(game: &mut LeapGame, stock: f64, max_cuts: usize) -> Result<Value> {
        let opts = RunOptions {
            limits: SafetyLimits {
                sunlit_k: 600.0,
                parked_ok: true,
                parked_ok_limit: Some(12),
                ..SafetyLimits::default()
            },
            ..RunOptions::default()
        };
        let yields = BTreeMap::from([("Silicate Ore".to_owned(), 1.0)]);
        let params = HarvestParams {
            target: None,
            kind: "Silicate",
            stock: Some(stock),
            yields: &yields,
            max_cuts: Some(max_cuts),
            cut_s: Some(37),
            max_rock_s: None,
            min_pieces_per_min: None,
            min_fuel_kg: None,
            search_range_m: None,
            require_clear_exit: None,
            light_early: true,
            pickup_beat: false,
            stand_m: None,
        };
        game.rock = Some(([502_000.0, 0.0, 0.0], 500.0));
        execute_harvest(game, &params, &mut ExecContext::new(0.0, &opts)).await
    }

    #[tokio::test(start_paused = true)]
    async fn a_harvest_cuts_until_the_hold_has_the_stock_or_is_full() {
        for (stock, room, cuts, aboard, full) in [
            // A cut breaks off four or five pieces.
            (6.0, f64::INFINITY, 2, 9.0, None),
            (50.0, 3.0, 1, 3.0, Some("message:NotEnoughCargoSpace: 21.00 cargo units would be required")),
            (50.0, 4.0, 1, 4.0, Some("no hold has room for another unit of ore")),
        ] {
            let mut game = LeapGame::new([500_600.0, 0.0, 0.0], [502_000.0, 0.0, 0.0], 0.0);
            game.ore_room = room;
            let out = cut_for(&mut game, stock, 5).await.unwrap();
            assert_eq!((game.cuts_s.len(), game.aboard), (cuts, aboard), "{out}");
            assert_eq!((&out["cuts"], &out["gained_stock"]), (&json!(cuts), &json!(aboard)));
            assert_eq!(out["pieces_taken"], json!(aboard as usize));
            match full {
                Some(why) => assert!(out["hold_full"].as_str().is_some_and(|full| full.contains(why)), "{out}"),
                None => assert_eq!(out["hold_full"], Value::Null),
            }
        }

        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [502_000.0, 0.0, 0.0], 0.0);
        game.ore_room = 0.6;
        let err = cut_for(&mut game, 50.0, 5).await.unwrap_err();
        assert!(err.to_string().contains("in 0 cut(s): no hold has room"), "{err}");
        assert!(game.cuts_s.is_empty(), "cut for nothing");

        game.ore_room = f64::INFINITY;
        game.mock.set_default("list_charges", json!({"loaded": null, "available": []}));
        let err = cut_for(&mut game, 50.0, 5).await.unwrap_err();
        assert!(err.to_string().contains("no loaded lens"), "{err}");
        assert!(game.cuts_s.is_empty(), "cut without a lens");
    }

    #[tokio::test(start_paused = true)]
    async fn a_harvest_right_after_a_cast_waits_for_the_laser_and_cuts_the_same_rock() {
        let yields = BTreeMap::from([("Silicate Ore".to_owned(), 1.0)]);
        let params = HarvestParams {
            target: None,
            kind: "Silicate",
            stock: Some(1.0),
            yields: &yields,
            max_cuts: Some(1),
            cut_s: Some(20),
            max_rock_s: None,
            min_pieces_per_min: None,
            min_fuel_kg: None,
            search_range_m: None,
            require_clear_exit: None,
            light_early: true,
            pickup_beat: false,
            stand_m: None,
        };
        for (at_order, settles_s) in [(false, 20.0), (true, 20.0), (false, f64::INFINITY), (true, f64::INFINITY)] {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [502_000.0, 0.0, 0.0], 0.0);
            (game.rock, game.sunny_k) = (Some(([502_000.0, 0.0, 0.0], 500.0)), 200.0);
            (game.landed_s, game.laser_settles_s, game.refuses_at_order) = (0.0, settles_s, at_order);
            // The tries add up to more waiting for room than one step has.
            game.may_wait_s = f64::INFINITY;
            let opts = RunOptions::default();
            let out = execute_harvest(&mut game, &params, &mut ExecContext::new(0.0, &opts)).await;
            assert!(game.cut_at.len() > 1, "tried once");
            assert!(game.cut_at.iter().all(|(rock, _)| rock == "rock-1"), "{:?}", game.cut_at);
            if settles_s.is_finite() {
                let out = out.unwrap();
                assert!(game.time_s >= settles_s && game.aboard > 0.0, "{out}");
                assert_eq!((&out["cuts"], &out["gained_stock"]), (&json!(1), &json!(game.aboard)), "{out}");
            } else {
                let err = format!("{:#}", out.unwrap_err());
                assert!(err.contains("CreationError_CannotActivate"), "{err}");
                assert!(!err.contains("no harvestable") && !err.contains("yielded"), "{err}");
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn harvest_fails_short_of_stock_when_nothing_remains_to_cut() {
        let mut client = MockClient::new();
        seed_clean(&mut client);
        client.set_default(
            "list_modules",
            json!({"modules": [{"module_id": "laser-1", "type_name": "Cutting Laser", "online": true}]}),
        );
        client.set_default("list_charges", json!({"loaded": {"type_name": "Lens"}, "available": []}));
        client.set_default("list_overview", json!({"objects": []}));
        client.set_default("start_mining", json!({"ok": true}));
        client.set_default("stop_mining", json!({"ok": true}));
        client.set_default("aim_mining", json!({"ok": true}));
        client.set_default("get_beam_state", json!({"hitting": true, "target_ball_id": "debris-1"}));
        client.set_default("take", json!({"ok": true}));
        // First nearby shows one Cuttable Container Debris; after cutting it (marked spent because
        // it is debris), no targets remain even though stock=110 and max_cuts=130.
        client.set_default(
            "list_nearby",
            json!({"objects": [{"ball_id": "debris-1", "type_name": "Cuttable Container Debris", "group_name": "Debris", "distance": 150.0}]}),
        );
        // Initial cargo empty; after the single cut, 1 Debris is aboard (short of 110).
        client.push_reply("list_cargo", json!({"items": []}));
        client.push_reply("list_cargo", json!({"items": []}));
        client.set_default(
            "list_cargo",
            json!({"items": [{"type_name": "Debris", "quantity": 1.0, "volume_m3": 1.0, "unit": "units"}]}),
        );
        let yields = BTreeMap::from([("Debris".to_owned(), 1.0)]);
        let opts = fast_opts();
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = execute_harvest(
            &mut client,
            &HarvestParams {
                target: None,
                kind: "Cuttable Container Debris",
                stock: Some(110.0),
                yields: &yields,
                max_cuts: Some(130),
                cut_s: Some(1),
                max_rock_s: None,
                min_pieces_per_min: None,
                min_fuel_kg: None,
                search_range_m: Some(500.0),
                require_clear_exit: None,
                light_early: true,
                pickup_beat: false,
            stand_m: None,
            },
            &mut ctx,
        )
        .await
        .expect_err("harvest ending with 1 / 110 stock when nothing remains must fail")
        .to_string();
        assert!(err.contains("1.0 / 110.0"), "must report gained vs requested stock: {err}");
        assert!(err.contains("nothing left to cut"), "must report why it stopped: {err}");
        assert_eq!(
            gmind_spec::script_ipc::classify_reason(&err),
            "nothing_to_harvest",
            "short-of-stock exhaustion must classify as nothing_to_harvest: {err}"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_harvest_tried_again_goes_on_with_what_it_has_done() {
        let has = |cuts, seconds, spent: &[&str]| Haul {
            before: Some(0.0),
            cuts,
            pieces_taken: 2,
            seconds,
            cut_seconds: seconds,
            spent: spent.iter().map(|&id| id.to_owned()).collect(),
            ..Haul::default()
        };
        let yields = BTreeMap::from([("Silicate Ore".to_owned(), 1.0)]);
        for (so_far, stock, cut_at) in [
            (has(0, 0.0, &[]), 50.0, &["rock-1", "rock-1"][..]),
            (has(1, 0.0, &[]), 50.0, &["rock-1"]),
            (has(0, 90.0, &[]), 50.0, &[]),
            (has(0, 0.0, &["rock-1"]), 50.0, &["rock-2", "rock-2"]),
            (has(0, 0.0, &[]), 2.0, &[]),
        ] {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [502_000.0, 0.0, 0.0], 0.0);
            (game.rock, game.parts) = (Some(([502_000.0, 0.0, 0.0], 500.0)), vec![("rock-2", 400.0)]);
            (game.sunny_k, game.aboard) = (200.0, 2.0);
            let params = HarvestParams {
                target: None,
                kind: "Silicate",
                stock: Some(stock),
                yields: &yields,
                max_cuts: Some(2),
                cut_s: Some(20),
                max_rock_s: Some(90),
                min_pieces_per_min: None,
                min_fuel_kg: None,
                search_range_m: None,
                require_clear_exit: None,
                light_early: true,
                pickup_beat: false,
            stand_m: None,
            };
            let opts = RunOptions { progress: Arc::new(Progress::from(json!(so_far))), ..RunOptions::default() };
            let out = execute_harvest(&mut game, &params, &mut ExecContext::new(0.0, &opts)).await.unwrap();
            let cut: Vec<&str> = game.cut_at.iter().map(|(rock, _)| rock.as_str()).collect();
            assert_eq!((&cut[..], &out["gained_stock"]), (cut_at, &json!(game.aboard)), "{out}");
            let kept: Haul = opts.progress.get();
            assert_eq!(kept.cuts, so_far.cuts + cut.len());
            assert!(kept.seconds >= so_far.seconds + 20.0 * cut.len() as f64, "{} s kept", kept.seconds);
        }
    }

    /// The raiders stay at its rocks. From 2,500 km away the ship sees them, and from home it casts to there first. It could
    /// get away again from each of these packs.
    #[tokio::test(start_paused = true)]
    async fn a_harvest_comes_back_to_its_rocks_as_late_and_as_often_as_its_mission_says() {
        let (place, yields) = ([500_000.0, 0.0, 0.0], BTreeMap::new());
        let (wrights, caird) = (("Wright", 9_600.0, 3), ("Caird", 80_000.0, 1));
        for ((kind, raiders_m, count), clear_m, range_m, off_m, wait_s, set_out_back, waits, casts) in [
            (wrights, 100_000.0, 5.0e5, 2.5e6, 60.0, 0, true, 0),
            (wrights, 100_000.0, 5.0e5, 2.5e6, 900.0, 1, true, 0),
            (wrights, 100_000.0, 5.0e5, 2.0e9, 60.0, 0, true, 1),
            (wrights, 100_000.0, 5.0e5, 2.0e9, 60.0, 2, false, 0),
            // It would not have to cast back, because its rocks are within the search range.
            (wrights, 100_000.0, 3.0e6, 2.5e6, 60.0, 0, true, 0),
            (wrights, 100_000.0, 3.0e6, 2.5e6, 60.0, 2, false, 0),
            (caird, 100_000.0, 5.0e5, 6.0e4, 60.0, 0, true, 0),
            // The ship would not live through its work beside them.
            (wrights, 0.0, 5.0e5, 2.5e6, 60.0, 0, true, 0),
            // This one hardly hits from there, so that only the mission's distance tells.
            (caird, 100_000.0, 5.0e5, 2.5e6, 60.0, 0, true, 0),
            (caird, 50_000.0, 5.0e5, 2.5e6, 60.0, 0, false, 1),
        ] {
            let case = format!(
                "{kind}, {clear_m} m clear, {off_m} m away of {range_m}, {wait_s} s, {set_out_back} times before"
            );
            let mut game = LeapGame::new(add(place, [0.0, -off_m, 0.0]), [502_000.0, 0.0, 0.0], 0.0);
            game.fit_cast_gear();
            (game.rock, game.fuel_kg) = (Some(([502_000.0, 0.0, 0.0], 500.0)), 5_000.0);
            (game.sunny_k, game.sun_k) = (200.0, 22.7);
            game.raiders = vec![(kind, add(place, [0.0, raiders_m, 0.0]), [0.0; 3]); count];
            let back_to = Some(BackTo { system: game.ship.solar_system_id, place, wait_s, clear_m, max_returns: 2 });
            let so_far = Haul { back_to, set_out_back, ..Haul::default() };
            let params = HarvestParams {
                target: None,
                kind: "Silicate",
                stock: Some(12.0),
                yields: &yields,
                max_cuts: None,
                cut_s: None,
                max_rock_s: None,
                min_pieces_per_min: None,
                min_fuel_kg: None,
                search_range_m: Some(range_m),
                require_clear_exit: None,
                light_early: true,
                pickup_beat: false,
            stand_m: None,
            };
            let opts = RunOptions { progress: Arc::new(Progress::from(json!(so_far))), ..RunOptions::default() };
            let ended = execute_harvest(&mut game, &params, &mut ExecContext::new(0.0, &opts)).await;
            if clear_m == 50_000.0 {
                // What it then does at the rock is for other tests.
                let kept: Haul = opts.progress.get();
                let is_back = matches!(game.casts[..], [to] if norm(sub(to, place)) < 1_000.0);
                assert!(is_back && kept.back_to.is_none(), "{case}: {:?}: {ended:?}", game.casts);
                continue;
            }
            let err = format!("{:#}", ended.unwrap_err());
            assert!(err.contains(RAIDERS_STAY), "{case}: {err}");
            let waited_s = if waits { wait_s..wait_s + 90.0 } else { 0.0..10.0 };
            assert!(waited_s.contains(&game.time_s), "{case}: ended after {} s", game.time_s);
            let from_m: Vec<f64> = game.casts.iter().map(|to| norm(sub(*to, place))).collect();
            assert!(from_m.len() == casts && from_m.iter().all(|m| (m - 2.5e6).abs() < 1_000.0), "{case}: {from_m:?}");
            let left_m = norm(sub(game.position, place));
            assert!(left_m > off_m.min(2.5e6) - 1_000.0, "{case}: went to {left_m} m from it");
            let kept: Haul = opts.progress.get();
            assert_eq!((kept.set_out_back, kept.back_to.is_some()), (if waits { set_out_back + 1 } else { 2 }, true), "{case}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_far_rock_is_cut_from_its_shaded_side_where_the_sun_is_hot() {
        let (rock, place) = ([500_000.0, 0.0, 0.0], [501_700.0, 0.0, 0.0]);
        for (here, leaps) in [
            ([440_000.0, 0.0, 0.0], 1..=1),
            ([500_000.0, 0.0, 60_000.0], 1..=1),
            // (so near, what a Leap costs decides whether the ship takes one)
            ([492_000.0, 0.0, 0.0], 0..=1),
            // In the shadow of something else within a safe sublight sunlit leg, where the ship
            // cannot tell how hot the sun is before stepping out.
            ([498_000.0, 3_024.0, 0.0], 0..=1),
        ] {
            for sun_k in [560.0, 22.7] {
                let mut game = LeapGame::new(here, rock, 60.0);
                game.others.push(("hulk", [496_000.0, 3_000.0, 0.0], 500.0));
                (game.rock, game.sunny_k, game.sun_k) = (Some((rock, 500.0)), 200.0, sun_k);
                cut_one(&mut game).await.unwrap();
                let from = format!("from {here:?} in the sun of {sun_k} K");
                let (off_m, left_m) = (norm(sub(place, game.position)), norm(sub(rock, game.position)) - 500.0);
                assert!(left_m < 2_500.0, "{from}: cut {left_m:.0} m from the rock");
                assert_eq!(off_m < 210.0, sun_k == 560.0, "{from}: cut {off_m:.0} m from the place in the shade");
                assert!(leaps.contains(&game.engaged.len()), "{from}: {:?}", game.engaged);
                assert_eq!(game.cuts_s.len(), 1, "{from}");
            }
        }
    }

    /// One cut of 10 s into the nearest rock.
    async fn cut_one(game: &mut LeapGame) -> Result<Value> {
        cut_with(game, &RunOptions::default()).await
    }

    /// The same as a mission of its own, whose ship gets away from danger. Returns why it ends early.
    async fn cut_until_danger(game: &mut LeapGame) -> String {
        let cut = json!([{"do": "harvest", "kind": "Silicate", "yields": {"Silicate Ore": 1.0}, "stock": 1, "max_cuts": 1, "cut_s": 10}]);
        let steps = gmind_mission::step::parse_mission_str(&cut.to_string()).unwrap();
        let options = RunOptions { signals: Some(Arc::clone(&game.signals)), ..RunOptions::default() };
        let run = Box::pin(gmind_mission::runner::run_mission(game, &steps, &options));
        let ended = tokio::time::timeout(Duration::from_secs(600), run).await.expect("the ship never gets away");
        format!("{:#}", ended.unwrap_err())
    }

    async fn cut_with(game: &mut LeapGame, opts: &RunOptions) -> Result<Value> {
        let yields = BTreeMap::from([("Silicate Ore".to_owned(), 1.0)]);
        let params = HarvestParams {
            target: None,
            kind: "Silicate",
            stock: Some(0.0),
            yields: &yields,
            max_cuts: Some(1),
            cut_s: Some(10),
            max_rock_s: None,
            min_pieces_per_min: None,
            min_fuel_kg: None,
            search_range_m: None,
            require_clear_exit: None,
            light_early: true,
            pickup_beat: false,
            stand_m: None,
        };
        // Each is a step of its own.
        let opts = RunOptions { progress: Arc::default(), ..opts.clone() };
        execute_harvest(game, &params, &mut ExecContext::new(0.0, &opts)).await
    }

    #[tokio::test(start_paused = true)]
    async fn a_rock_out_of_sight_is_looked_for_from_where_the_ship_saw_it() {
        let (rock, near, behind) = ([500_000.0, 0.0, 0.0], [480_000.0, 0.0, 0.0], [530_000.0, 0.0, 0.0]);
        let opts = RunOptions::default();
        let mut game = LeapGame::new(near, rock, 60.0);
        (game.rock, game.sunny_k, game.sun_k) = (Some((rock, 500.0)), 200.0, 22.7);
        game.hides = |ship, rock| ship[0] > rock[0] + 1_000.0;
        cut_with(&mut game, &opts).await.unwrap();
        // It counts with the way by where it was seen.
        let known = opts.rocks_seen.listing(game.ship.solar_system_id, behind);
        assert_eq!(known["objects"][0]["distance"], 50_000.0 + 19_500.0);
        game.position = behind;
        cut_with(&mut game, &opts).await.unwrap();
        assert_eq!(game.cuts_s.len(), 2);
        // The way there may be blocked. (For a Leap only the turn would be, and the ship would get there all the same.)
        (game.position, game.blocked) = (add(near, [0.0, 0.0, 8_000.0]), 1);
        game.hides = |_, _| true;
        let on_engines = RunOptions { flight_economy: 1.0, ..opts.clone() };
        let err = cut_with(&mut game, &on_engines).await.unwrap_err().to_string();
        assert!(err.contains("1 left out, the last because travel ended"), "{err}");
        game.hides = |ship, rock| ship[0] > rock[0] + 1_000.0;
        game.position = near;
        cut_with(&mut game, &opts).await.unwrap();
        // It is gone for the ship when it does not see it from there either.
        (game.rock, game.position) = (None, behind);
        let err = cut_with(&mut game, &opts).await.unwrap_err().to_string();
        assert!(err.contains("no harvestable"), "{err}");
        assert!(norm(sub(game.position, near)) < 200.0, "it looked from {:?}", game.position);
        game.position = behind;
        let flights = game.flown_from.len();
        cut_with(&mut game, &opts).await.unwrap_err();
        assert_eq!(game.flown_from.len(), flights, "it looked for it again");
        // Nor does it look for one in another system, or from before a restart of the server, which brings others.
        let other = json!({"ball_id": "other", "category_name": "Asteroid", "type_name": "Silicate", "distance": 19_500.0});
        for (system, age_s) in [(1, 0), (game.ship.solar_system_id, 86_400)] {
            opts.rocks_seen.keep(system, near, &json!({"objects": [other]}), &BTreeSet::new());
            opts.rocks_seen.0.lock().unwrap().get_mut("other").unwrap().at -= Duration::from_secs(age_s);
            cut_with(&mut game, &opts).await.unwrap_err();
            assert_eq!(game.flown_from.len(), flights, "it looked for a rock in system {system}, {age_s} s old");
        }
        let day = |hour: u64, minute: u64| {
            server_day(UNIX_EPOCH + Duration::from_secs(86_400 + 3_600 * hour + 60 * minute))
        };
        assert_eq!([day(10, 59), day(11, 0), day(34, 59), day(35, 0)], [0, 1, 1, 2]);
    }

    #[tokio::test(start_paused = true)]
    async fn a_rock_that_the_ship_finds_no_way_to_is_left_out() {
        let rock = [500_000.0, 0.0, 0.0];
        let wandering = |from_x: f64, sun_k: f64, wall: fn(Vec3, Vec3) -> bool| {
            let mut game = LeapGame::new([from_x, 0.0, 0.0], rock, 60.0);
            (game.rock, game.sunny_k, game.sun_k) = (Some((rock, 500.0)), 200.0, sun_k);
            (game.wall, game.wanders) = (wall, true);
            game
        };
        let behind_it: fn(Vec3, Vec3) -> bool = |_, to| to[0] > 500_600.0;
        let before_it: fn(Vec3, Vec3) -> bool = |_, to| to[0] > 494_000.0;
        // Something stands behind the rock. Only in a hot sun the ship has to go there.
        let mut unhindered = wandering(440_000.0, 22.7, |_, _| false);
        cut_one(&mut unhindered).await.unwrap();
        let mut game = wandering(440_000.0, 22.7, behind_it);
        cut_one(&mut game).await.unwrap();
        assert_eq!((game.time_s, game.cuts_s.len()), (unhindered.time_s, 1));
        for (from_x, sun_k, wall, why, within_s) in [
            (440_000.0, 560.0, behind_it, "travel ended 1.2 km short", 300.0),
            (440_000.0, 22.7, before_it, "travel ended 4.6 km short", 300.0),
            (491_000.0, 22.7, before_it, "the approach did not end in time", 400.0),
        ] {
            let mut game = wandering(from_x, sun_k, wall);
            // (a ship this near leaps as well when time counts, and no look shows it this wall)
            let flight_economy = if from_x > 490_000.0 { 1.0 } else { RunOptions::default().flight_economy };
            let options = RunOptions { flight_economy, ..RunOptions::default() };
            let err = cut_with(&mut game, &options).await.unwrap_err().to_string();
            assert!(err.contains(&format!("1 left out, the last because {why}")), "{err}");
            assert!(game.stops > 0 && game.time_s < within_s, "{why}: gave up after {:.0} s", game.time_s);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn harvest_backs_off_touched_structure_or_fails_blocked_without_cutting_or_marking_spent() {
        let here = [500_000.0, 0.0, 0.0];
        let rock = [503_500.0, 0.0, 0.0];
        // Structure surface is 8 m behind the ship along -x (center at -58 m, radius 50 m).
        let touched_structure = ([499_942.0, 0.0, 0.0], 50.0);

        // 1. Blocked against a touched structure 8 m away with open space available: backs off
        //    straight into clear space, retries approach, reaches the rock, and cuts cleanly.
        let mut freed = LeapGame::new(here, rock, 60.0);
        (freed.rock, freed.sunny_k, freed.sun_k) = (Some((rock, 200.0)), 200.0, 22.7);
        freed.rubble = vec![touched_structure];
        freed.blocked = 1;
        cut_one(&mut freed).await.expect("ship should back off from 8 m structure and cut rock");
        assert_eq!(freed.cuts_s.len(), 1, "expected 1 cut after backing off");
        assert!(
            freed.flown_from.len() >= 3,
            "expected blocked approach, straight backoff, and retry approach, got {}",
            freed.flown_from.len()
        );

        // 2. Still blocked after backoff: never activates the mining laser, never marks the target
        //    spent, reports way_blocked (not nothing_to_harvest), and names the clear backoff point.
        let mut pinned = LeapGame::new(here, rock, 60.0);
        (pinned.rock, pinned.sunny_k, pinned.sun_k) = (Some((rock, 200.0)), 200.0, 22.7);
        pinned.rubble = vec![touched_structure];
        pinned.blocked = usize::MAX;
        let opts = RunOptions::default();
        let err = cut_with(&mut pinned, &opts).await.unwrap_err().to_string();
        assert_eq!(
            gmind_spec::script_ipc::classify_reason(&err),
            "way_blocked",
            "blocked harvest approach must classify as way_blocked, got: {err}"
        );
        assert!(
            err.contains("blocked: something is in the way"),
            "expected blocked reason in error: {err}"
        );
        assert!(
            err.contains("clear backoff point"),
            "expected suggested backoff point in error: {err}"
        );
        assert!(
            !err.contains("nothing left to cut"),
            "blocked target must not be reported as nothing left to cut: {err}"
        );
        assert!(pinned.cuts_s.is_empty(), "mining beam must not activate when approach is blocked");
        assert_eq!(
            pinned.calls.get("start_mining").copied().unwrap_or(0),
            0,
            "start_mining must not be called when approach is blocked"
        );
        let haul = opts.progress.get::<gmind_industry::exec::harvest::Haul>();
        assert!(
            haul.spent.is_empty(),
            "blocked target must not be marked spent: {:?}",
            haul.spent
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_rock_beside_players_is_cut_from_its_safe_side() {
        let rock = [500_000.0, 0.0, 0.0];
        // Two strangers are too much danger within some 15 km. In the shade the ship would be 11 km from them.
        let players = |km: f64| vec![
            ("First", [500_000.0 + 1_000.0 * km, 0.0, 0.0], [0.0; 3]),
            ("Second", [500_500.0 + 1_000.0 * km, 0.0, 0.0], [0.0; 3]),
        ];
        for (km, place) in [(40.0, [501_700.0, 0.0, 0.0]), (13.0, [497_100.0, 0.0, 0.0])] {
            let mut game = LeapGame::new([480_000.0, 0.0, 0.0], rock, 60.0);
            (game.rock, game.sunny_k) = (Some((rock, 500.0)), 200.0);
            game.players = players(km);
            cut_one(&mut game).await.unwrap();
            let off_m = norm(sub(place, game.position));
            let least_m = if km > 20.0 { 210.0 } else { 100.0 };
            assert!(off_m < least_m, "players {km} km off: cut {off_m:.0} m from the place for it");
            assert_eq!(game.cuts_s.len(), 1);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_rock_without_a_safe_side_is_left_for_another() {
        let here = [500_000.0, 0.0, 0.0];
        let crowded = [500_000.0, 0.0, 18_000.0];
        for others in [vec![("rock-2", [500_000.0, 0.0, -25_000.0], 500.0)], vec![]] {
            let mut game = LeapGame::new(here, crowded, 60.0);
            (game.rock, game.sunny_k) = (Some((crowded, 500.0)), 200.0);
            // (they move, as somebody who is seen to stay in place hardly counts)
            game.players = vec![
                ("First", [500_000.0, 1_500.0, 18_000.0], [10.0, 0.0, 0.0]),
                ("Second", [500_000.0, -1_500.0, 18_000.0], [10.0, 0.0, 0.0]),
            ];
            // (two looks at each of them tell that they move, on top of what the start of a harvest asks)
            game.may_wait_s = 4.0;
            let is_only_one = others.is_empty();
            game.others = others;
            let cut = cut_one(&mut game).await;
            if is_only_one {
                let err = format!("{:#}", cut.unwrap_err());
                assert!(err.contains("; 1 left out, the last because other players are too close to it"), "{err}");
                assert!(err.contains("chance of dying"), "{err}");
                assert_eq!(game.position, here, "it moved for nothing");
            } else {
                cut.unwrap();
                assert!(game.cut_at.iter().all(|(id, _)| id == "rock-2"), "{:?}", game.cut_at);
                assert!(game.flown_from.iter().all(|(_, from)| norm(sub(*from, crowded)) > 17_000.0));
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_harvest_casts_away_from_raiders_who_could_kill_the_ship_until_it_begins_to_cut() {
        let (here, rock) = ([440_000.0, 0.0, 0.0], [500_000.0, 0.0, 0.0]);
        let beside = |kinds: &[&'static str], place, velocity| {
            let mut game = LeapGame::new(here, rock, 60.0);
            (game.rock, game.sunny_k, game.sun_k) = (Some((rock, 500.0)), 200.0, 22.7);
            game.fit_cast_gear();
            game.raiders = kinds.iter().map(|kind| (*kind, place, velocity)).collect();
            game
        };
        // They could kill a ship with 2,100 hull points from some 32 km, and it gets away best by a cast at once.
        let pack = ["Wright"; 8];
        // The second time they come that near while the ship is in the Leap to the rock.
        for (place, velocity, flights) in
            [([440_000.0, 10_000.0, 0.0], [0.0; 3], 0), ([465_000.0, 50_000.0, 0.0], [0.0, -3_000.0, 0.0], 1)]
        {
            let err = cut_one(&mut beside(&pack, place, velocity)).await.unwrap_err().to_string();
            assert!(err.contains("estimate only (no hit): if every raider attacked now (\""), "{err}");
            assert!(err.ends_with("% estimated chance of dying)"), "{err}");
            let mut game = beside(&pack, place, velocity);
            let err = cut_until_danger(&mut game).await;
            assert_eq!(err, "step 1 of 1 (harvest): displaced by escape Company");
            assert_eq!((game.flown_from.len(), game.released.len()), (flights, flights), "{err}");
            assert_eq!((game.casts.len(), game.cuts_s.len()), (1, 0), "{err}");
            assert!(game.released.iter().all(|(_, place)| norm(sub(*place, rock)) > 20_000.0), "{err}");
        }
        // Nor does the ship stay beside them when there is nothing to cut, to cool down, or to hide in the shade nearby.
        // In shade and in a hot sun five are enough so close, because it casts farther from there.
        for (rock, sun_k, heat_grace) in [(None, 22.7, 0.0), (None, 22.7, 0.95), (Some((rock, 500.0)), 700.0, 0.0)] {
            let mut game = beside(&pack[..5], [440_000.0, 2_000.0, 0.0], [0.0; 3]);
            (game.rock, game.sun_k) = (rock, sun_k);
            let heat = json!([{"key": "heat", "grace": heat_grace}]);
            let shell = json!({"shell_points": 2.0, "shell_points_cap": 100.0, "effects": heat});
            game.mock.set_default("get_shell_status", shell);
            // It is cold where the cast ends.
            game.later = vec![(10.0, |game| {
                let shell = json!({"shell_points": 2.0, "shell_points_cap": 100.0});
                game.mock.set_default("get_shell_status", shell);
                game.sun_k = 22.7;
            })];
            let err = cut_until_danger(&mut game).await;
            assert_eq!((game.casts.len(), game.flown_from.len()), (1, 0), "{err}");
        }

        // One that the ship would survive is no reason to give up the ore, however near.
        for (kind, near) in [("Frail Mycena", [440_000.0, 37_200.0, 0.0]), ("Caird", [500_000.0, 3_000.0, 0.0])] {
            let mut game = beside(&[kind], near, [0.0; 3]);
            cut_one(&mut game).await.unwrap();
            assert_eq!((game.casts.len(), game.cuts_s.len()), (0, 1), "{kind}");
        }

        // Some that come near during the first of two cuts.
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [502_000.0, 0.0, 0.0], 0.0);
        game.fit_cast_gear();
        game.raiders = pack.map(|kind| (kind, [495_000.0, 70_000.0, 0.0], [0.0, -1_000.0, 0.0])).to_vec();
        cut_for(&mut game, 6.0, 5).await.unwrap();
        assert!(game.time_s > 60.0, "it was not near before the harvest ended after {:.0} s", game.time_s);
        assert_eq!((game.casts.len(), game.cuts_s.len()), (0, 2));
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_drifting_by_ends_a_cut_only_while_the_leap_is_not_ready() {
        let drifter = ("Drifter", [500_000.0, 22_900.0, 0.0], [0.0, -14.2, 0.0]);
        let mut alone_s = 0.0;
        for (players, usable) in [(vec![], true), (vec![drifter], true), (vec![drifter], false)] {
            let mut game = LeapGame::new([500_600.0, 0.0, 0.0], [502_000.0, 0.0, 0.0], 0.0);
            let company = !players.is_empty();
            game.players = players;
            if !usable {
                let offline = json!({"ship_powered": true, "modules": [
                    {"module_id": 102, "name": "Leap", "online": false, "abilities": [
                        {"ability": "activate_effect", "usable": false, "reason": "offline"}
                    ]}
                ]});
                game.mock.set_default("list_abilities", offline);
            }
            let out = cut_once(&mut game).await;
            match (company, usable) {
                (false, _) => alone_s = game.time_s,
                (true, true) => {
                    assert_eq!(game.cuts_s.len(), 1, "{out:?}");
                    assert!((37.0..37.3).contains(&game.cuts_s[0]), "cut of {:.1} s", game.cuts_s[0]);
                    let longer_s = game.time_s - alone_s;
                    assert!(longer_s < 1.0, "waited {longer_s:.1} s to see how fast they are");
                }
                (true, false) => {
                    let err = format!("{:#}", out.unwrap_err());
                    assert!(err.contains("22.9 km away (clearance 25 km)"), "{err}");
                    assert!(game.cuts_s.is_empty(), "{:?}", game.cuts_s);
                }
            }
        }
    }

    #[tokio::test]
    async fn harvest_bails_when_cuts_yield_zero_wanted_stock() {
        let mut client = MockClient::new();
        seed_clean(&mut client);
        client.set_default(
            "list_modules",
            json!({"modules": [{"module_id": "laser-1", "type_name": "Cutting Laser", "online": true}]}),
        );
        client.set_default("list_charges", json!({"loaded": {"type_name": "Lens"}, "available": []}));
        client.push_reply(
            "list_nearby",
            json!({"objects": [{"ball_id": "spar-1", "type_name": "Spar", "group_name": "Asteroid", "distance": 1_200.0}]}),
        );
        client.set_default(
            "list_nearby",
            json!({"objects": [{"ball_id": "piece-junk", "type_name": "Silicate Dust", "group_name": "Ore", "distance": 900.0}]}),
        );
        client.set_default("list_overview", json!({"objects": []}));
        client.set_default("start_mining", json!({"ok": true}));
        client.set_default("stop_mining", json!({"ok": true}));
        client.set_default("list_cargo", json!({"items": []}));

        let mut yields = BTreeMap::new();
        yields.insert("Clinker".into(), 1.0);
        let opts = fast_opts();
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = execute_harvest(
            &mut client,
            &HarvestParams {
                target: None,
                kind: "Spar",
                stock: Some(2.0),
                yields: &yields,
                max_cuts: Some(1),
                cut_s: Some(2),
                max_rock_s: Some(20),
                min_pieces_per_min: None,
                min_fuel_kg: None,
                search_range_m: None,
                require_clear_exit: None,
                light_early: true,
                pickup_beat: false,
            stand_m: None,
            },
            &mut ctx,
        )
        .await
        .expect_err("harvest with stock > 0 and 0 wanted stock gained must fail");
        assert!(err.to_string().contains("yielded 0 wanted stock"), "{err:#}");
        assert!(!client.history().iter().any(|c| c.command == "take"), "took a piece that nobody asked for");
    }

    #[tokio::test]
    async fn harvest_scans_belt_signatures_with_directional_scanner_and_logs_search_and_mining_cycle() {
        let dir = std::env::temp_dir().join(format!(
            "gmind_harvest_belt_scan_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let log_path = dir.join("watch.ndjson");
        let sink = gmind_mission::telemetry::LogSink::spawn(&log_path, "gmind-test").unwrap();

        let mut client = MockClient::new();
        seed_clean(&mut client);
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 1001, "type_name": "Cutting Laser", "online": true},
                {"module_id": 9001, "type_name": "Directional Scanner", "online": true},
                {"module_id": 2001, "type_name": "Leap", "online": true}
            ]}),
        );
        client.set_default(
            "list_charges",
            json!({"loaded": {"type_name": "Eclipsite Mining Lens", "health": 0.92}, "available": []}),
        );
        // Initial nearby has only 1 Grist rock (0 Ingots); after directional_scan on a signed
        // negative 64-bit string scan_id at 320 km (within default 500 km search_range_m), an Ingot resolves.
        client.push_reply(
            "list_nearby",
            json!({"objects": [{"ball_id": "grist-1", "type_name": "Grist", "group_name": "Asteroid", "distance": 5_000.0}]}),
        );
        client.set_default("list_overview", json!({"objects": []}));
        client.set_default(
            "list_signatures",
            json!({"signatures": [{"scan_id": "-1000000000000000042", "title": "Belt Blob", "distance": 320_000.0, "direction": [1.0, 0.0, 0.0]}]}),
        );
        client.set_default("directional_scan", json!({"ok": true}));
        client.push_reply(
            "list_nearby",
            json!({"objects": [
                {"ball_id": "grist-1", "type_name": "Grist", "group_name": "Asteroid", "distance": 5_000.0},
                {"ball_id": "ingot-65k", "type_name": "Ingot", "group_name": "Asteroid", "distance": 65_000.0}
            ]}),
        );
        client.set_default(
            "list_nearby",
            json!({"objects": [{"ball_id": "piece-tetra", "type_name": "Tetrataenite", "group_name": "Ore", "distance": 900.0}]}),
        );
        client.set_default(
            "get_direction",
            json!({"ball_id": "ingot-65k", "direction": [1.0, 0.0, 0.0], "distance": 1_200.0, "centre_distance": 1_200.0}),
        );
        client.set_default("fly_to", json!({"ok": true}));
        client.set_default("stop", json!({"ok": true}));
        client.set_default("activate_module", json!({"ok": true}));
        client.set_default("deactivate_module", json!({"ok": true}));
        client.set_default("get_flight_input", json!({"guided": {"flight": null}}));
        client.set_default("start_mining", json!({"ok": true}));
        client.set_default("stop_mining", json!({"ok": true}));
        client.set_default("take", json!({"ok": true}));
        // Empty cargo for: initial cargo_yield_worth, travel_point_multihop's list_cargo check,
        // and cargo_before_cut; then post-cut Tetrataenite in cargo for after_map & yield update.
        for _ in 0..3 {
            client.push_reply("list_cargo", json!({"items": []}));
        }
        client.set_default(
            "list_cargo",
            json!({"items": [{"type_name": "Tetrataenite", "quantity": 120.0, "unit": "kg", "volume": 45.0}]}),
        );

        let mut yields = BTreeMap::new();
        yields.insert("Tetrataenite".into(), 1.0);
        let mut opts = fast_opts();
        opts.log = Some(sink.clone());
        let mut ctx = ExecContext::new(0.0, &opts);
        let out = execute_harvest(
            &mut client,
            &HarvestParams {
                target: None,
                kind: "Ingot",
                stock: Some(100.0),
                yields: &yields,
                max_cuts: Some(1),
                cut_s: Some(2),
                max_rock_s: Some(20),
                min_pieces_per_min: None,
                min_fuel_kg: None,
                search_range_m: None,
                require_clear_exit: None,
                light_early: true,
                pickup_beat: false,
            stand_m: None,
            },
            &mut ctx,
        )
        .await
        .expect("belt scan must resolve distant Ingot and harvest it");
        assert_eq!(out["cuts"], json!(1));
        assert!(
            client.history().iter().any(|c| c.command == "directional_scan"
                && c.arguments["module_id"] == json!(9001)
                && c.arguments["scan_id"] == json!(-1000000000000000042_i64)
                && c.arguments["angle"].as_f64().is_some_and(|a| a <= 45.0)),
            "expected directional_scan with scanner module_id 9001, signed i64 scan_id, and angle <= 45"
        );
        sink.flush();
        let log_body = std::fs::read_to_string(&log_path).unwrap();
        assert!(log_body.contains("\"name\":\"harvest_search\""), "{log_body}");
        assert!(log_body.contains("\"found\":true"), "{log_body}");
        assert!(log_body.contains("\"scans_run\":1"), "{log_body}");
        assert!(log_body.contains("\"name\":\"mining_cycle\""), "{log_body}");
        assert!(log_body.contains("\"lens\":\"Eclipsite Mining Lens\""), "{log_body}");
        assert!(log_body.contains("\"total_volume_m3\":45.0"), "{log_body}");
        assert!(log_body.contains("\"name\":\"harvest_done\""), "{log_body}");
        assert!(log_body.contains("\"gained_stock\":120.0"), "{log_body}");

        drop(sink);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn harvest_empty_belt_after_scan_logs_rocks_by_type_and_fails_clearly() {
        let dir = std::env::temp_dir().join(format!(
            "gmind_harvest_belt_empty_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let log_path = dir.join("watch.ndjson");
        let sink = gmind_mission::telemetry::LogSink::spawn(&log_path, "gmind-test").unwrap();

        let mut client = MockClient::new();
        seed_clean(&mut client);
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 1001, "type_name": "Cutting Laser", "online": true},
                {"module_id": 9001, "type_name": "Directional Scanner", "online": true}
            ]}),
        );
        client.set_default("list_charges", json!({"loaded": {"type_name": "M-Lens"}, "available": []}));
        client.push_reply(
            "list_nearby",
            json!({"objects": [{"ball_id": "grist-1", "type_name": "Grist", "group_name": "Asteroid", "distance": 5_000.0}]}),
        );
        client.set_default(
            "list_nearby",
            json!({"objects": [
                {"ball_id": "grist-1", "type_name": "Grist", "group_name": "Asteroid", "distance": 5_000.0},
                {"ball_id": "spar-2", "type_name": "Spar", "group_name": "Asteroid", "distance": 45_000.0}
            ]}),
        );
        client.set_default("list_overview", json!({"objects": []}));
        client.push_reply(
            "list_signatures",
            json!({"signatures": [{"scan_id": 77, "title": "Rock Blob", "distance": 45_000.0}]}),
        );
        client.set_default("list_signatures", json!({"signatures": []}));
        client.set_default("directional_scan", json!({"ok": true}));
        client.set_default("list_cargo", json!({"items": []}));

        let mut yields = BTreeMap::new();
        yields.insert("Tetrataenite".into(), 1.0);
        let mut opts = fast_opts();
        opts.log = Some(sink.clone());
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = execute_harvest(
            &mut client,
            &HarvestParams {
                target: None,
                kind: "Ingot",
                stock: Some(100.0),
                yields: &yields,
                max_cuts: Some(1),
                cut_s: Some(2),
                max_rock_s: Some(20),
                min_pieces_per_min: None,
                min_fuel_kg: None,
                search_range_m: Some(150_000.0),
                require_clear_exit: None,
                light_early: true,
                pickup_beat: false,
            stand_m: None,
            },
            &mut ctx,
        )
        .await
        .expect_err("site with only Grist and Spar must fail Ingot harvest");
        let msg = format!("{err:#}");
        assert!(msg.contains("Grist:1, Spar:1"), "{msg}");
        assert!(msg.contains("scans=1"), "{msg}");
        assert!(!msg.contains("no_scanner"), "fitted scanner must not report no_scanner: {msg}");

        sink.flush();
        let log_body = std::fs::read_to_string(&log_path).unwrap();
        assert!(log_body.contains("\"name\":\"harvest_search\""), "{log_body}");
        assert!(log_body.contains("\"found\":false"), "{log_body}");
        assert!(log_body.contains("\"no_scanner\":false"), "{log_body}");
        assert!(log_body.contains("\"Grist\":1"), "{log_body}");
        assert!(log_body.contains("\"Spar\":1"), "{log_body}");

        drop(sink);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn harvest_reports_no_scanner_when_unresolved_signatures_exist_without_scanner() {
        let dir = tempfile::tempdir().unwrap();
        let log_path = dir.path().join("watch.ndjson");
        let sink = gmind_mission::telemetry::LogSink::spawn(&log_path, "gmind-test").unwrap();

        let mut client = MockClient::new();
        seed_clean(&mut client);
        // Online Cutting Laser only: no Directional Scanner fitted.
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 1001, "type_name": "Cutting Laser", "online": true}
            ]}),
        );
        client.set_default("list_charges", json!({"loaded": {"type_name": "M-Lens"}, "available": []}));
        client.set_default("list_nearby", json!({"objects": []}));
        client.set_default("list_overview", json!({"objects": []}));
        client.set_default(
            "list_signatures",
            json!({"signatures": [
                {"scan_id": 77, "title": "Rock Blob", "distance": 45_000.0, "direction": [1.0, 0.0, 0.0]}
            ]}),
        );
        client.set_default("list_cargo", json!({"items": []}));

        let mut yields = BTreeMap::new();
        yields.insert("Tetrataenite".into(), 1.0);
        let mut opts = fast_opts();
        opts.log = Some(sink.clone());
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = execute_harvest(
            &mut client,
            &HarvestParams {
                target: None,
                kind: "Ingot",
                stock: Some(100.0),
                yields: &yields,
                max_cuts: Some(1),
                cut_s: Some(2),
                max_rock_s: Some(20),
                min_pieces_per_min: None,
                min_fuel_kg: None,
                search_range_m: Some(150_000.0),
                require_clear_exit: None,
                light_early: true,
                pickup_beat: false,
            stand_m: None,
            },
            &mut ctx,
        )
        .await
        .expect_err("unscanned belt without a scanner must fail with no_scanner");
        let msg = format!("{err:#}");
        assert_eq!(
            gmind_spec::script_ipc::classify_reason(&msg),
            "nothing_to_harvest",
            "{msg}"
        );
        assert!(msg.contains("scans=0"), "{msg}");
        assert!(msg.contains("unresolved_sigs=1/1"), "{msg}");
        assert!(msg.contains("no_scanner"), "expected no_scanner in error: {msg}");

        sink.flush();
        let log_body = std::fs::read_to_string(&log_path).unwrap();
        assert!(log_body.contains("\"name\":\"harvest_search\""), "{log_body}");
        assert!(log_body.contains("\"no_scanner\":true"), "{log_body}");
        assert!(log_body.contains("\"scanner_used\":false"), "{log_body}");
    }

    #[tokio::test]
    async fn harvest_infers_yields_from_rock_kind_and_reports_other_dropped_ore() {
        // 1. Empty yields on Ingot automatically infers Bloom from chemistry.json and picks it up.
        let mut client = gmind_client::MockClient::new();
        seed_clean(&mut client);
        client.set_default(
            "list_modules",
            json!({"modules": [{"module_id": "laser-1", "type_name": "Cutting Laser", "online": true}]}),
        );
        client.set_default("list_charges", json!({"loaded": {"type_name": "M-Lens"}, "available": []}));
        client.set_default("list_overview", json!({"objects": []}));
        client.set_default("start_mining", json!({"ok": true}));
        client.set_default("stop_mining", json!({"ok": true}));
        client.set_default("get_direction", json!({"direction": [1.0, 0.0, 0.0]}));
        client.set_default("stop", json!({"ok": true}));
        client.set_default("take", json!({"ok": true}));
        client.push_reply(
            "list_nearby",
            json!({"objects": [{"ball_id": "100", "type_name": "Ingot", "group_name": "Asteroid", "distance": 1_200.0}]}),
        );
        client.push_reply(
            "list_nearby",
            json!({"objects": [{"ball_id": "101", "type_name": "Bloom", "group_name": "Ore", "distance": 100.0}]}),
        );
        client.set_default("list_nearby", json!({"objects": []}));
        client.push_reply("list_cargo", json!({"items": []}));
        client.push_reply("list_cargo", json!({"items": []}));
        client.set_default(
            "list_cargo",
            json!({"items": [{"type_name": "Bloom", "quantity": 1.0, "volume_m3": 10.0, "unit": "units"}]}),
        );
        let opts = fast_opts();
        let mut ctx = ExecContext::new(0.0, &opts);
        let empty_yields = BTreeMap::new();
        let out = execute_harvest(
            &mut client,
            &HarvestParams {
                target: None,
                kind: "Ingot",
                stock: Some(1.0),
                yields: &empty_yields,
                max_cuts: Some(1),
                cut_s: Some(1),
                max_rock_s: Some(10),
                min_pieces_per_min: None,
                min_fuel_kg: None,
                search_range_m: None,
                require_clear_exit: None,
                light_early: true,
                pickup_beat: false,
            stand_m: None,
            },
            &mut ctx,
        )
        .await
        .expect("empty yields on Ingot should infer Bloom and succeed");
        assert!(out["gained_stock"].as_f64().unwrap_or(0.0) >= 1.0, "{out}");

        // 2. Real case: Ingot with yields Basalt/Clinker when Bloom drops -> takes Bloom (does not
        //    leave main ore lying in space), and reports Bloom in the 0-wanted-stock error.
        let mut client2 = gmind_client::MockClient::new();
        seed_clean(&mut client2);
        client2.set_default(
            "list_modules",
            json!({"modules": [{"module_id": "laser-1", "type_name": "Cutting Laser", "online": true}]}),
        );
        client2.set_default("list_charges", json!({"loaded": {"type_name": "M-Lens"}, "available": []}));
        client2.set_default("list_overview", json!({"objects": []}));
        client2.set_default("start_mining", json!({"ok": true}));
        client2.set_default("stop_mining", json!({"ok": true}));
        client2.set_default("get_direction", json!({"direction": [1.0, 0.0, 0.0]}));
        client2.set_default("stop", json!({"ok": true}));
        client2.set_default("take", json!({"ok": true}));
        client2.push_reply(
            "list_nearby",
            json!({"objects": [{"ball_id": "100", "type_name": "Ingot", "group_name": "Asteroid", "distance": 1_200.0}]}),
        );
        client2.push_reply(
            "list_nearby",
            json!({"objects": [{"ball_id": "101", "type_name": "Bloom", "group_name": "Ore", "distance": 100.0}]}),
        );
        client2.push_reply(
            "list_nearby",
            json!({"objects": [{"ball_id": "101", "type_name": "Bloom", "group_name": "Ore", "distance": 100.0}]}),
        );
        client2.set_default("list_nearby", json!({"objects": []}));
        client2.push_reply("list_cargo", json!({"items": []}));
        client2.push_reply("list_cargo", json!({"items": []}));
        client2.set_default(
            "list_cargo",
            json!({"items": [{"type_name": "Bloom", "quantity": 1.0, "volume_m3": 10.0, "unit": "units"}]}),
        );
        let opts2 = fast_opts();
        let mut ctx2 = ExecContext::new(0.0, &opts2);
        let lesser_yields = BTreeMap::from([("Basalt".to_owned(), 1.0), ("Clinker".to_owned(), 1.0)]);
        let err = execute_harvest(
            &mut client2,
            &HarvestParams {
                target: None,
                kind: "Ingot",
                stock: Some(1.0),
                yields: &lesser_yields,
                max_cuts: Some(1),
                cut_s: Some(1),
                max_rock_s: Some(10),
                min_pieces_per_min: None,
                min_fuel_kg: None,
                search_range_m: None,
                require_clear_exit: None,
                light_early: true,
                pickup_beat: false,
            stand_m: None,
            },
            &mut ctx2,
        )
        .await
        .expect_err("0 wanted stock of Basalt/Clinker must still report shortfall");
        let msg = format!("{err:#}");
        assert!(msg.contains("dropped other ore: Bloom"), "{msg}");
        assert!(
            client2.history().iter().any(|c| c.command == "take"),
            "must take Bloom instead of leaving main ore lying in space"
        );
    }

    #[tokio::test]
    async fn harvest_selects_lensed_laser_when_first_is_empty_and_skips_vanished_rock() {
        let mut client = MockClient::new();
        gmind_testgame::seed_safe_space(&mut client);
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 1001, "type_name": "Cutting Laser", "group_name": "Mining", "online": true},
                {"module_id": 1002, "type_name": "Cutting Laser", "group_name": "Mining", "online": true}
            ]}),
        );
        // First laser (1001) has no lens; second laser (1002) has M-Lens at 27%.
        client.push_reply("list_charges", json!({"loaded": null, "available": []}));
        client.push_reply(
            "list_charges",
            json!({"loaded": {"type_name": "M-Lens", "health": 0.27}, "available": []}),
        );
        client.set_default(
            "list_charges",
            json!({"loaded": {"type_name": "M-Lens", "health": 0.27}, "available": []}),
        );

        let chosen = select_mining_module_with_lens(&mut client, None).await.unwrap();
        assert_eq!(chosen.module_id, json!(1002), "must pick the online laser that has a loaded lens");

        // Vanished rock on start_mining returns cut.used_up = true instead of aborting the step.
        let mut vanished = MockClient::new();
        gmind_testgame::seed_safe_space(&mut vanished);
        vanished.set_default("list_abilities", json!({"modules": []}));
        vanished.set_default("list_ships", json!({"ships": []}));
        vanished.push_error(
            "start_mining",
            gmind_client::GameError::new(-32000, "game_error", "No object 9001 near your ship"),
        );
        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &opts);
        let snap = read_safety_snapshot(&mut vanished, &opts.limits).await.unwrap();
        let res = cut(&mut vanished, &json!(1002), "9001", None, Duration::from_secs(5), &snap, &mut ctx)
            .await
            .unwrap();
        assert!(res.used_up && !res.hit, "vanished rock must finish as used_up without hit: {res:?}");
    }

    #[test]
    fn harvest_hold_room_accepts_ore_hold_and_explains_full_and_unusable_bays() {
        // 1. Dedicated Ore Hold with 177.9 m3 free accepts Spar ore even when both general holds are full.
        let cargo_with_ore_hold = json!({
            "containers": [
                {"container_id": 1, "name": "Cargo Hold #A", "dedicated": false, "free": -4.37},
                {"container_id": 2, "name": "Cargo Hold #B", "dedicated": false, "free": 0.8},
                {"container_id": 3, "name": "Ore Hold #C", "dedicated": true, "free": 177.9},
                {"container_id": 4, "name": "Ore Hold #D", "dedicated": true, "free": 0.9}
            ]
        });
        assert_eq!(harvest_hold_room_error(&cargo_with_ore_hold, "Spar"), None);

        // 2. Salvageable Debris cannot go into an Ore Hold: names full general holds and unusable Ore Hold.
        let debris_err = harvest_hold_room_error(&cargo_with_ore_hold, "Salvageable Debris").unwrap();
        assert!(debris_err.contains("Cargo Hold #A -4.4 m3 free"), "{debris_err}");
        assert!(debris_err.contains("Cargo Hold #B 0.8 m3 free"), "{debris_err}");
        assert!(debris_err.contains("free space cannot take Debris: Ore Hold #C 177.9 m3 free"), "{debris_err}");

        // 3. When all general and Ore Holds are full and only a Crude Matter Hold has free space,
        //    Spar harvest is refused with both the full bays and the unusable bay named.
        let cargo_only_crude_free = json!({
            "containers": [
                {"container_id": 1, "name": "Cargo Hold #A", "dedicated": false, "free": -4.37},
                {"container_id": 2, "name": "Cargo Hold #B", "dedicated": false, "free": 0.8},
                {"container_id": 3, "name": "Ore Hold #C", "dedicated": true, "free": 0.9},
                {"container_id": 4, "name": "Crude Matter Hold #D", "dedicated": true, "free": 177.9}
            ]
        });
        let spar_err = harvest_hold_room_error(&cargo_only_crude_free, "Spar").unwrap();
        assert!(spar_err.contains("no hold has room for another unit of ore"), "{spar_err}");
        assert!(spar_err.contains("Cargo Hold #A -4.4 m3 free"), "{spar_err}");
        assert!(spar_err.contains("Ore Hold #C 0.9 m3 free"), "{spar_err}");
        assert!(spar_err.contains("free space cannot take ore: Crude Matter Hold #D 177.9 m3 free"), "{spar_err}");
    }

    #[test]
    fn harvest_hold_room_with_reserve_stops_before_overfilling_14_88_m3_hold() {
        // Replay of a hold starting with 14.88 m3 free and cuts yielding 2.25 m3 each:
        // after 6 cuts, 1.38 m3 remains free; a 7th cut needs 1.0 + 2.25 = 3.25 m3, so the loop
        // stops cleanly with 1.38 m3 free (>= 1.0 m3) instead of overfilling to -3.12 m3.
        let mut free_m3 = 14.88_f64;
        let cut_vol_m3 = 2.25_f64;
        let mut max_cut_vol_m3 = 0.0_f64;
        let mut cuts = 0usize;
        for _ in 0..10 {
            let cargo = json!({
                "containers": [
                    {"container_id": 1, "name": "Cargo Hold", "dedicated": false, "free": free_m3}
                ]
            });
            if harvest_hold_room_error_with_reserve(&cargo, "Bone", HARVEST_HOLD_RESERVE_M3 + max_cut_vol_m3).is_some() {
                break;
            }
            free_m3 -= cut_vol_m3;
            max_cut_vol_m3 = max_cut_vol_m3.max(cut_vol_m3);
            cuts += 1;
        }
        assert_eq!(cuts, 6, "expected stop after 6 cuts, got {cuts} with {free_m3:.2} m3 free");
        assert!(free_m3 >= 1.0, "hold must keep >= 1.0 m3 free, got {free_m3:.2}");
    }

    #[tokio::test(start_paused = true)]
    async fn harvest_watches_lens_wear_swaps_below_ten_percent_and_drops_depleted_lasers() {
        // 1. A laser with a worn lens (health 5% < 10%) and a spare in cargo (real game shape:
        //    `quantity` + `health: null`) swaps via load_charge, waits the 1.5 s reload settle
        //    before polling, waits past intermediate in-flight replies (`loaded: null`,
        //    `(new type, health: null)`, and stale `(old lens, 0.05)`), and reads the real
        //    post-swap health (0.98) without logging harvest_lens_low.
        let dir = tempfile::tempdir().unwrap();
        let log_path = dir.path().join("lens.ndjson");
        let opts = RunOptions {
            poll_interval: Duration::from_millis(250),
            log: Some(LogSink::spawn(&log_path, "test").unwrap()),
            ..RunOptions::default()
        };
        let mut client = MockClient::new();
        gmind_testgame::seed_safe_space(&mut client);
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 1001, "type_name": "Cutting Laser", "group_name": "Mining", "online": true}
            ]}),
        );
        client.push_reply(
            "list_charges",
            json!({
                "loaded": {"type_id": 91001, "type_name": "M-Lens", "health": 0.05},
                "available": [{"type_id": 91001, "type_name": "M-Lens", "quantity": 2, "health": null}]
            }),
        );
        // Simulate in-flight reload answers: loaded: null, then pending (new type, health: null),
        // then stale (old lens, 0.05), then the real loaded 0.98 lens.
        client.push_reply(
            "list_charges",
            json!({
                "loaded": null,
                "available": [{"type_id": 91001, "type_name": "M-Lens", "quantity": 2, "health": null}]
            }),
        );
        client.push_reply(
            "list_charges",
            json!({
                "loaded": {"type_id": 91001, "type_name": "M-Lens", "health": null},
                "available": [{"type_id": 91001, "type_name": "M-Lens", "quantity": 2, "health": null}]
            }),
        );
        client.push_reply(
            "list_charges",
            json!({
                "loaded": {"type_id": 91001, "type_name": "M-Lens", "health": 0.05},
                "available": [{"type_id": 91001, "type_name": "M-Lens", "quantity": 2, "health": null}]
            }),
        );
        client.set_default(
            "list_charges",
            json!({
                "loaded": {"type_id": 91001, "type_name": "M-Lens", "health": 0.98},
                "available": [{"type_id": 91001, "type_name": "M-Lens", "quantity": 2, "health": null}]
            }),
        );
        client.set_default("load_charge", json!({"ok": true, "pending": true}));
        let swap_start = tokio::time::Instant::now();
        let chosen = select_mining_modules_with_lens(&mut client, Some(&opts))
            .await
            .unwrap();
        let swap_elapsed = swap_start.elapsed();
        assert!(
            swap_elapsed >= Duration::from_millis(1_500),
            "must wait >= 1.5 s reload settle after load_charge, elapsed={swap_elapsed:?}"
        );
        assert_eq!(chosen.len(), 1);
        assert_eq!(chosen[0].module_id, json!(1001));
        let loads: Vec<_> = client
            .history()
            .iter()
            .filter(|c| c.command == "load_charge")
            .collect();
        assert_eq!(loads.len(), 1, "worn 5% lens must trigger load_charge");
        assert_eq!(loads[0].arguments, json!({"module_id": 1001, "type_id": 91001}));
        let charge_polls = client
            .history()
            .iter()
            .filter(|c| c.command == "list_charges")
            .count();
        assert_eq!(
            charge_polls, 5,
            "must poll past null, (new type, health: null), and stale (old lens, 0.05) until real 0.98"
        );
        if let Some(sink) = opts.log.as_ref() {
            sink.flush();
        }
        let logged = std::fs::read_to_string(&log_path).unwrap();
        assert!(logged.contains("harvest_lens_swapped"), "{logged}");
        assert!(logged.contains("0.98"), "must log real post-swap health: {logged}");
        assert!(
            !logged.contains("harvest_lens_low"),
            "stale 0.05 before fresh 0.98 must not log harvest_lens_low: {logged}"
        );

        // 1b. Two worn lenses (loaded 5% and cargo spare also 5%, reported as health: null in cargo),
        //     with an intermediate pending (new type, health: null) right after load_charge:
        //     must wait past health: null, confirm real 0.05, log harvest_lens_low, report real
        //     0.05 lens_health across all 4 cuts, and never ping-pong load_charge on subsequent cuts.
        let log_path_worn = dir.path().join("both_worn.ndjson");
        let opts_worn = RunOptions {
            poll_interval: Duration::ZERO,
            log: Some(LogSink::spawn(&log_path_worn, "test").unwrap()),
            ..RunOptions::default()
        };
        let mut c_worn = MockClient::new();
        seed_clean(&mut c_worn);
        c_worn.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 1001, "type_name": "Cutting Laser", "group_name": "Mining", "online": true}
            ]}),
        );
        // Initial read sees 0.05; first post-load poll sees pending (M-Lens, health: null);
        // all subsequent polls see real 0.05.
        c_worn.push_reply(
            "list_charges",
            json!({
                "loaded": {"type_id": 91001, "type_name": "M-Lens", "health": 0.05},
                "available": [{"type_id": 91001, "type_name": "M-Lens", "quantity": 1, "health": null}]
            }),
        );
        c_worn.push_reply(
            "list_charges",
            json!({
                "loaded": {"type_id": 91001, "type_name": "M-Lens", "health": null},
                "available": [{"type_id": 91001, "type_name": "M-Lens", "quantity": 1, "health": null}]
            }),
        );
        c_worn.set_default(
            "list_charges",
            json!({
                "loaded": {"type_id": 91001, "type_name": "M-Lens", "health": 0.05},
                "available": [{"type_id": 91001, "type_name": "M-Lens", "quantity": 1, "health": null}]
            }),
        );
        c_worn.set_default("load_charge", json!({"ok": true}));
        c_worn.set_default("list_overview", json!({"objects": []}));
        c_worn.set_default("list_collision_objects", json!({"objects": []}));
        c_worn.set_default("start_mining", json!({"ok": true}));
        c_worn.set_default("stop_mining", json!({"ok": true}));
        c_worn.set_default("get_beam_state", json!({"firing": true, "hitting": true, "reach": 1_200.0}));
        c_worn.set_default("get_rock_analysis", json!({"solid": 500}));
        c_worn.set_default("take", json!({"ok": true}));
        c_worn.set_default("get_direction", json!({"direction": [1.0, 0.0, 0.0]}));
        c_worn.set_default(
            "list_nearby",
            json!({"objects": [
                {"ball_id": "rock-1", "type_name": "Spar", "group_name": "Asteroid", "distance": 1_200.0},
                {"ball_id": "rock-2", "type_name": "Spar", "group_name": "Asteroid", "distance": 1_250.0},
                {"ball_id": "rock-3", "type_name": "Spar", "group_name": "Asteroid", "distance": 1_300.0},
                {"ball_id": "rock-4", "type_name": "Spar", "group_name": "Asteroid", "distance": 1_350.0}
            ]}),
        );
        // Incremental ore across 4 cuts so harvest completes all 4 cuts cleanly.
        c_worn.push_reply("list_cargo", json!({"items": []})); // initial
        c_worn.push_reply("list_cargo", json!({"items": []})); // before cut 1
        c_worn.push_reply(
            "list_cargo",
            json!({"items": [{"item_id": 1, "type_name": "Pyroxenite", "quantity": 10.0, "volume": 1.0}]}),
        ); // after cut 1
        c_worn.push_reply(
            "list_cargo",
            json!({"items": [{"item_id": 1, "type_name": "Pyroxenite", "quantity": 10.0, "volume": 1.0}]}),
        ); // before cut 2
        c_worn.push_reply(
            "list_cargo",
            json!({"items": [{"item_id": 1, "type_name": "Pyroxenite", "quantity": 20.0, "volume": 2.0}]}),
        ); // after cut 2
        c_worn.push_reply(
            "list_cargo",
            json!({"items": [{"item_id": 1, "type_name": "Pyroxenite", "quantity": 20.0, "volume": 2.0}]}),
        ); // before cut 3
        c_worn.push_reply(
            "list_cargo",
            json!({"items": [{"item_id": 1, "type_name": "Pyroxenite", "quantity": 30.0, "volume": 3.0}]}),
        ); // after cut 3
        c_worn.push_reply(
            "list_cargo",
            json!({"items": [{"item_id": 1, "type_name": "Pyroxenite", "quantity": 30.0, "volume": 3.0}]}),
        ); // before cut 4
        c_worn.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 1, "type_name": "Pyroxenite", "quantity": 40.0, "volume": 4.0}]}),
        ); // after cut 4
        let mut yields_worn = BTreeMap::new();
        yields_worn.insert("Pyroxenite".into(), 1.0);
        let mut ctx_worn = ExecContext::new(0.0, &opts_worn);
        let out_worn = execute_harvest(
            &mut c_worn,
            &HarvestParams {
                kind: "Spar",
                target: None,
                stock: Some(50.0),
                yields: &yields_worn,
                max_cuts: Some(4),
                cut_s: Some(1),
                max_rock_s: None,
                search_range_m: Some(5_000.0),
                require_clear_exit: None,
                light_early: true,
                pickup_beat: false,
            stand_m: None,
                min_pieces_per_min: None,
                min_fuel_kg: None,
            },
            &mut ctx_worn,
        )
        .await
        .expect("both-worn harvest must finish 4 cuts without ping-pong swapping");
        assert_eq!(out_worn["cuts"], json!(4));
        let worn_loads = c_worn
            .history()
            .iter()
            .filter(|c| c.command == "load_charge")
            .count();
        assert_eq!(
            worn_loads, 1,
            "two worn lenses must swap at most once per harvest (no ping-pong), got {worn_loads}"
        );
        if let Some(sink) = opts_worn.log.as_ref() {
            sink.flush();
        }
        let logged_worn = std::fs::read_to_string(&log_path_worn).unwrap();
        assert!(logged_worn.contains("harvest_lens_low"), "{logged_worn}");
        let cycles: Vec<Value> = logged_worn
            .lines()
            .filter_map(|l| serde_json::from_str::<Value>(l).ok())
            .filter(|v| v["name"] == "mining_cycle")
            .collect();
        assert_eq!(cycles.len(), 4, "{logged_worn}");
        for row in &cycles {
            let h = row["payload"]["lens_health"].as_f64().unwrap_or(-1.0);
            assert!(
                (h - 0.05).abs() < 1e-6,
                "mining_cycle must report real 0.05 lens_health, never fake 1.0: {row}"
            );
        }

        // 1c. If list_charges keeps returning (new type, health: null) through the reload poll
        //     timeout, the laser is added to no_spare_swap so unknown health never causes
        //     another swap on subsequent cuts even when later cuts read 0.05.
        let mut c_null = MockClient::new();
        seed_clean(&mut c_null);
        c_null.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 1001, "type_name": "Cutting Laser", "group_name": "Mining", "online": true}
            ]}),
        );
        // Initial read sees 0.05; next 20 post-load polls all see health: null (timeout);
        // subsequent reads (read_mining_fit_info and cut 2 refresh) see 0.05.
        c_null.push_reply(
            "list_charges",
            json!({
                "loaded": {"type_id": 91001, "type_name": "M-Lens", "health": 0.05},
                "available": [{"type_id": 91001, "type_name": "M-Lens", "quantity": 1, "health": null}]
            }),
        );
        for _ in 0..20 {
            c_null.push_reply(
                "list_charges",
                json!({
                    "loaded": {"type_id": 91001, "type_name": "M-Lens", "health": null},
                    "available": [{"type_id": 91001, "type_name": "M-Lens", "quantity": 1, "health": null}]
                }),
            );
        }
        c_null.set_default(
            "list_charges",
            json!({
                "loaded": {"type_id": 91001, "type_name": "M-Lens", "health": 0.05},
                "available": [{"type_id": 91001, "type_name": "M-Lens", "quantity": 1, "health": null}]
            }),
        );
        c_null.set_default("load_charge", json!({"ok": true}));
        c_null.set_default("list_overview", json!({"objects": []}));
        c_null.set_default("list_collision_objects", json!({"objects": []}));
        c_null.set_default("start_mining", json!({"ok": true}));
        c_null.set_default("stop_mining", json!({"ok": true}));
        c_null.set_default("get_beam_state", json!({"firing": true, "hitting": true, "reach": 1_200.0}));
        c_null.set_default("get_rock_analysis", json!({"solid": 500}));
        c_null.set_default("take", json!({"ok": true}));
        c_null.set_default("get_direction", json!({"direction": [1.0, 0.0, 0.0]}));
        c_null.set_default(
            "list_nearby",
            json!({"objects": [
                {"ball_id": "rock-1", "type_name": "Spar", "group_name": "Asteroid", "distance": 1_200.0},
                {"ball_id": "rock-2", "type_name": "Spar", "group_name": "Asteroid", "distance": 1_250.0}
            ]}),
        );
        c_null.push_reply("list_cargo", json!({"items": []}));
        c_null.push_reply("list_cargo", json!({"items": []}));
        c_null.push_reply(
            "list_cargo",
            json!({"items": [{"item_id": 1, "type_name": "Pyroxenite", "quantity": 10.0, "volume": 1.0}]}),
        );
        c_null.push_reply(
            "list_cargo",
            json!({"items": [{"item_id": 1, "type_name": "Pyroxenite", "quantity": 10.0, "volume": 1.0}]}),
        );
        c_null.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 1, "type_name": "Pyroxenite", "quantity": 20.0, "volume": 2.0}]}),
        );
        let opts_null = fast_opts();
        let mut ctx_null = ExecContext::new(0.0, &opts_null);
        let out_null = execute_harvest(
            &mut c_null,
            &HarvestParams {
                kind: "Spar",
                target: None,
                stock: Some(30.0),
                yields: &yields_worn,
                max_cuts: Some(2),
                cut_s: Some(1),
                max_rock_s: None,
                search_range_m: Some(5_000.0),
                require_clear_exit: None,
                light_early: true,
                pickup_beat: false,
            stand_m: None,
                min_pieces_per_min: None,
                min_fuel_kg: None,
            },
            &mut ctx_null,
        )
        .await
        .expect("unknown-health timeout must not fail harvest");
        assert_eq!(out_null["cuts"], json!(2));
        let null_loads = c_null
            .history()
            .iter()
            .filter(|c| c.command == "load_charge")
            .count();
        assert_eq!(
            null_loads, 1,
            "persistent health: null timeout must set no_spare_swap so cut 2 never swaps again, got {null_loads}"
        );

        // 2. Across two cuts with 2 lasers, when laser 1001's lens breaks between cut 1 and cut 2
        //    with no spare in cargo, laser 1001 is dropped (harvest_laser_depleted) and cut 2
        //    continues with laser 1002 only.
        let log_path2 = dir.path().join("deplete.ndjson");
        let opts2 = RunOptions {
            poll_interval: Duration::ZERO,
            log: Some(LogSink::spawn(&log_path2, "test").unwrap()),
            ..RunOptions::default()
        };
        let mut c2 = MockClient::new();
        seed_clean(&mut c2);
        c2.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 1001, "type_name": "Cutting Laser", "group_name": "Mining", "online": true},
                {"module_id": 1002, "type_name": "Cutting Laser", "group_name": "Mining", "online": true}
            ]}),
        );
        // Initial select_mining_modules_with_lens (2 calls) + read_mining_fit_info (1 call).
        for _ in 0..3 {
            c2.push_reply(
                "list_charges",
                json!({"loaded": {"type_id": 91001, "type_name": "M-Lens", "health": 0.50}, "available": []}),
            );
        }
        // Refresh before cut 2: laser 1001 is empty with no spare; laser 1002 still has 40%.
        c2.push_reply("list_charges", json!({"loaded": null, "available": []}));
        c2.push_reply(
            "list_charges",
            json!({"loaded": {"type_id": 91001, "type_name": "M-Lens", "health": 0.40}, "available": []}),
        );
        c2.set_default("list_overview", json!({"objects": []}));
        c2.set_default("list_collision_objects", json!({"objects": []}));
        c2.set_default("start_mining", json!({"ok": true}));
        c2.set_default("stop_mining", json!({"ok": true}));
        c2.set_default("get_beam_state", json!({"firing": true, "hitting": true, "reach": 1_200.0}));
        c2.set_default("get_rock_analysis", json!({"solid": 500}));
        // Give incremental ore after each cut so harvest does not stop early.
        c2.push_reply("list_cargo", json!({"items": []})); // initial
        c2.push_reply("list_cargo", json!({"items": []})); // before cut 1
        c2.push_reply(
            "list_cargo",
            json!({"items": [{"item_id": 1, "type_name": "Pyroxenite", "quantity": 10.0, "volume": 1.0}]}),
        ); // after cut 1
        c2.push_reply(
            "list_cargo",
            json!({"items": [{"item_id": 1, "type_name": "Pyroxenite", "quantity": 10.0, "volume": 1.0}]}),
        ); // before cut 2
        c2.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 1, "type_name": "Pyroxenite", "quantity": 25.0, "volume": 2.5}]}),
        ); // after cut 2
        // Make cut 1 pick up a piece so rock-1 is not marked spent between cuts.
        c2.set_default("take", json!({"ok": true}));
        c2.set_default("get_direction", json!({"direction": [1.0, 0.0, 0.0]}));

        let mut yields = BTreeMap::new();
        yields.insert("Pyroxenite".into(), 1.0);
        let mut ctx2 = ExecContext::new(0.0, &opts2);
        // Simulate 2 cuts by having rock-1 and rock-2 so cut 2 runs even if rock-1 spent.
        c2.set_default(
            "list_nearby",
            json!({"objects": [
                {"ball_id": "rock-1", "type_name": "Spar", "group_name": "Asteroid", "distance": 1_200.0},
                {"ball_id": "rock-2", "type_name": "Spar", "group_name": "Asteroid", "distance": 1_300.0}
            ]}),
        );
        let out = execute_harvest(
            &mut c2,
            &HarvestParams {
                kind: "Spar",
                target: None,
                stock: Some(20.0),
                yields: &yields,
                max_cuts: Some(2),
                cut_s: Some(2),
                max_rock_s: None,
                search_range_m: Some(5_000.0),
                require_clear_exit: None,
                light_early: true,
                pickup_beat: false,
            stand_m: None,
                min_pieces_per_min: None,
                min_fuel_kg: None,
            },
            &mut ctx2,
        )
        .await
        .expect("second cut must proceed on remaining lensed laser 1002");
        assert_eq!(out["cuts"], json!(2));
        let start_ids: Vec<Value> = c2
            .history()
            .iter()
            .filter(|c| c.command == "start_mining")
            .map(|c| c.arguments["module_id"].clone())
            .collect();
        // Cut 1 fired both 1001 and 1002; cut 2 fired ONLY 1002.
        assert_eq!(start_ids, vec![json!(1001), json!(1002), json!(1002)]);
        if let Some(sink) = opts2.log.as_ref() {
            sink.flush();
        }
        let logged2 = std::fs::read_to_string(&log_path2).unwrap();
        assert!(logged2.contains("harvest_laser_depleted"), "{logged2}");
    }

    #[tokio::test(start_paused = true)]
    async fn harvest_rests_dry_coolant_laser_at_high_heat_and_relights_without_marking_rock_empty() {
        let dir = tempfile::tempdir().unwrap();
        let log_path = dir.path().join("coolant.ndjson");
        let opts = RunOptions {
            poll_interval: Duration::ZERO,
            log: Some(LogSink::spawn(&log_path, "test").unwrap()),
            ..RunOptions::default()
        };
        let mut client = MockClient::new();
        gmind_testgame::seed_safe_space(&mut client);
        client.set_default("list_abilities", json!({"modules": []}));
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default("start_mining", json!({"ok": true}));
        client.set_default("stop_mining", json!({"ok": true}));
        client.set_default("get_rock_analysis", json!({"solid": 400}));
        // First poll: laser firing with dry coolant at 94% heat -> must rest proactively.
        client.push_reply(
            "get_beam_state",
            json!({
                "firing": true,
                "hitting": true,
                "reach": 1_200.0,
                "heat": {"level": 0.94, "overheated": false, "release_in_s": 0.0},
                "coolant": {"room_id": 50, "units": 0.0, "capacity": 100.0, "percent": 0.0}
            }),
        );
        // After cooling and relighting: laser resumes cool at 35% heat.
        client.set_default(
            "get_beam_state",
            json!({
                "firing": true,
                "hitting": true,
                "reach": 1_200.0,
                "heat": {"level": 0.35, "overheated": false, "release_in_s": 0.0},
                "coolant": {"room_id": 50, "units": 0.0, "capacity": 100.0, "percent": 0.0}
            }),
        );
        let mut ctx = ExecContext::new(0.0, &opts);
        let snap = read_safety_snapshot(&mut client, &opts.limits).await.unwrap();
        let res = cut(
            &mut client,
            &json!(1001),
            "rock-1",
            None,
            Duration::from_secs(20),
            &snap,
            &mut ctx,
        )
        .await
        .unwrap();
        assert!(res.coolant_dry, "must record dry coolant: {res:?}");
        assert_eq!(res.heat_rests, 1, "must rest once at >= 92% heat with dry coolant: {res:?}");
        assert!(!res.used_up, "heat rest must never mark a good rock used_up: {res:?}");
        let starts = client
            .history()
            .iter()
            .filter(|c| c.command == "start_mining")
            .count();
        assert_eq!(starts, 2, "must relight after cooling rest");
        if let Some(sink) = opts.log.as_ref() {
            sink.flush();
        }
        let logged = std::fs::read_to_string(&log_path).unwrap();
        assert!(logged.contains("harvest_laser_heat_rest"), "{logged}");
    }

    #[tokio::test(start_paused = true)]
    async fn harvest_sweeps_already_loose_ore_within_take_reach_one_chunk_at_a_time() {
        let mut client = MockClient::new();
        seed_clean(&mut client);
        client.set_default(
            "list_modules",
            json!({"modules": [
                {"module_id": 1001, "type_name": "Cutting Laser", "group_name": "Mining", "online": true}
            ]}),
        );
        client.set_default(
            "list_charges",
            json!({"loaded": {"type_id": 91001, "type_name": "M-Lens", "health": 0.80}, "available": []}),
        );
        client.set_default("list_overview", json!({"objects": []}));
        client.set_default("take", json!({"ok": true}));
        // Two loose Pyroxenite chunks within 2.4 km (and one outside at 3.2 km), zero rocks left.
        client.push_reply(
            "list_nearby",
            json!({"objects": [
                {"ball_id": "ore-1", "type_name": "Pyroxenite", "group_name": "Silicate Regoliths", "distance": 1_200.0},
                {"ball_id": "ore-2", "type_name": "Pyroxenite", "group_name": "Silicate Regoliths", "distance": 1_800.0},
                {"ball_id": "ore-far", "type_name": "Pyroxenite", "group_name": "Silicate Regoliths", "distance": 3_200.0}
            ]}),
        );
        client.push_reply(
            "list_nearby",
            json!({"objects": [
                {"ball_id": "ore-2", "type_name": "Pyroxenite", "group_name": "Silicate Regoliths", "distance": 1_800.0},
                {"ball_id": "ore-far", "type_name": "Pyroxenite", "group_name": "Silicate Regoliths", "distance": 3_200.0}
            ]}),
        );
        client.set_default(
            "list_nearby",
            json!({"objects": [
                {"ball_id": "ore-far", "type_name": "Pyroxenite", "group_name": "Silicate Regoliths", "distance": 3_200.0}
            ]}),
        );
        // Both taken pieces vanish immediately and appear in cargo.
        client.set_default(
            "get_direction",
            json!({"error": "ignored"}),
        );
        client.push_error(
            "get_direction",
            gmind_client::GameError::new(-32000, "unknown_object", "No object ore-1"),
        );
        client.push_error(
            "get_direction",
            gmind_client::GameError::new(-32000, "unknown_object", "No object ore-2"),
        );
        // list_cargo replies: initial, before_cut, reel_in(ore-1) before, reel_in(ore-1) after,
        // reel_in(ore-2) before, reel_in(ore-2) after, cargo_after_sweep.
        client.push_reply("list_cargo", json!({"items": []}));
        client.push_reply("list_cargo", json!({"items": []}));
        client.push_reply("list_cargo", json!({"items": []}));
        client.push_reply(
            "list_cargo",
            json!({"items": [{"item_id": 1, "type_name": "Pyroxenite", "quantity": 12.0, "volume": 1.2}]}),
        );
        client.push_reply(
            "list_cargo",
            json!({"items": [{"item_id": 1, "type_name": "Pyroxenite", "quantity": 12.0, "volume": 1.2}]}),
        );
        client.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 1, "type_name": "Pyroxenite", "quantity": 24.0, "volume": 2.4}]}),
        );

        let mut yields = BTreeMap::new();
        yields.insert("Pyroxenite".into(), 1.0);
        let opts = fast_opts();
        let mut ctx = ExecContext::new(0.0, &opts);
        let out = execute_harvest(
            &mut client,
            &HarvestParams {
                kind: "Spar",
                target: None,
                stock: Some(20.0),
                yields: &yields,
                max_cuts: Some(3),
                cut_s: Some(5),
                max_rock_s: None,
                search_range_m: Some(5_000.0),
                require_clear_exit: None,
                light_early: true,
                pickup_beat: false,
            stand_m: None,
                min_pieces_per_min: None,
                min_fuel_kg: None,
            },
            &mut ctx,
        )
        .await
        .expect("loose ore within 2.4 km must satisfy stock cleanly without cutting");
        assert_eq!(out["pieces_taken"], json!(2));
        assert_eq!(out["cuts"], json!(0));
        assert!(out["gained_stock"].as_f64().unwrap() >= 20.0, "{out}");
        let takes: Vec<Value> = client
            .history()
            .iter()
            .filter(|c| c.command == "take")
            .map(|c| c.arguments["ball_id"].clone())
            .collect();
        assert_eq!(takes, vec![json!("ore-1"), json!("ore-2")]);
        assert!(
            !client.history().iter().any(|c| c.command == "fly_to"),
            "loose ore within 2.4 km must be taken without flying"
        );
    }
}

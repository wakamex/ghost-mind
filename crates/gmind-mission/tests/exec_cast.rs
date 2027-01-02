#![allow(clippy::disallowed_methods, unused_imports)]
mod cast_tests {
    use ghost_world::cast::{parse_cast_quote, parse_cast_status};
    use gmind_mission::exec::nav::FLIGHTS_ASIDE;
    use anyhow::{Result, bail};
    use ghost_world::safety_filter::WorldState;
    use ghost_world::shapes::{Vec3, add, dot, norm, normalize, scale, sub};
    use gmind_client::GhostClient;
    use gmind_mission::exec::ExecContext;
    use gmind_mission::exec::escape::Interrupted;
    use gmind_mission::exec::nav::NoWay;
    use gmind_mission::fuel::FuelHeadroom;
    use gmind_mission::runner::RunOptions;
    use gmind_mission::safety::{SafetyLimits, SafetySnapshot, read_safety_snapshot};
    use gmind_mission::step::{MissionStep, Step};
    use serde_json::{Value, json};
    use std::path::PathBuf;
    use std::time::Duration;
    use tokio::time::Instant;
    use gmind_mission::exec::cast::*;
    use gmind_testgame::leap_game::{Corruption, LeapGame, READ_S, TRANSIT_S};
    use gmind_mission::overlay::AvoidZone;
    use gmind_mission::runner::{RunReport, run_mission, run_steps};
    use gmind_testgame::seed_safe_space;
    use gmind_mission::step::parse_mission_str;
    use gmind_mission::telemetry::LogSink;
    use gmind_client::{GameError, MockClient};
    use std::sync::Arc;

    #[tokio::test(start_paused = true)]
    async fn a_cast_ends_with_its_surroundings_listed_and_the_next_flight_waits_for_the_ship() {
        let landing = [900_000.0, 0.0, 0.0];
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], landing, 40.0);
        let cast = parse_mission_str(r#"[{"do": "cast", "point": [900000.0, 0.0, 0.0]}]"#).unwrap();
        run_mission(&mut game, &cast, &RunOptions::default()).await.unwrap();
        let after_s = game.time_s - game.landed_s;
        assert!((0.96..2.0).contains(&after_s), "ended {after_s:.1} s after the landing");

        let fly = r#"[{"do": "flight", "to": "point", "point": [900000.0, 0.0, 1000.0], "gap": 100.0}]"#;
        let fly = parse_mission_str(fly).unwrap();
        run_mission(&mut game, &fly, &RunOptions::default()).await.unwrap();
        assert_eq!((game.too_early, game.flown_from.len()), (0, 1));
        let left_m = norm(sub([900_000.0, 0.0, 1_000.0], game.position));
        assert!((left_m - 100.0).abs() < 60.0, "{left_m:.0} m left");
        let took_s = game.time_s - game.landed_s;
        assert!(took_s < 28.0, "at the point {took_s:.1} s after the landing");
    }

    /// A cast that is charging 7 s after the start and forming 18 s after it.
    async fn cast_beside(change: impl FnOnce(&mut LeapGame)) -> (LeapGame, Result<Value>) {
        cast_with_clearance(SafetyLimits::default().cast_clearance_m, change).await
    }

    async fn cast_with_clearance(
        clearance_m: f64,
        change: impl FnOnce(&mut LeapGame),
    ) -> (LeapGame, Result<Value>) {
        const WEAK: &str = r#"{"pilots": {"Weak": {"Ray": 1}}, "weapons": {"Ray": {"range_m": 9000, "damage_by_s": [9]}}}"#;
        let to = [500_000.0, 0.0, 5.0e10];
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], to, 0.0);
        change(&mut game);
        let mut options = RunOptions::default();
        options.limits.arms = Arc::new(serde_json::from_str(WEAK).unwrap());
        options.limits.cast_clearance_m = clearance_m;
        let ended = Box::pin(execute_cast(&mut game, None, Some(to), None, false, 0.0, &options)).await;
        (game, ended)
    }

    #[tokio::test(start_paused = true)]
    async fn a_stranger_ends_a_step_that_looks_by_itself_only_when_told_to_move() {
        use gmind_mission::exec::flight::{rendezvous_with_ship, steer_to_object};
        const HERE: Vec3 = [500_000.0, 0.0, 0.0];
        for (speed_mps, step) in [(0.0, "object"), (20.0, "object"), (0.0, "ship"), (20.0, "ship"), (0.0, "cast")] {
            let to = [500_000.0, 0.0, 5.0e10];
            let mut game = LeapGame::new(HERE, to, 0.0);
            game.sunny_k = 300.0;
            game.ship.hull_damage = 1_100.0;
            game.rock = Some((add(HERE, [0.0, 0.0, 3_000.0]), 100.0));
            // One laser is enough for what is left of the hull. The game does not tell how fast they fly.
            game.players = vec![
                ("Stranger", add(HERE, [0.0, 5_700.0, 2_000.0]), [speed_mps, 0.0, 0.0]),
                ("Mate", add(HERE, [0.0, 0.0, -2_000.0]), [0.0; 3]),
            ];
            game.tribe = Some(vec!["Mate"]);
            let options = RunOptions::default();
            gmind_spec::friends::know_tribe_now(&mut game, None).await.unwrap();
            let ended = match step {
                "object" => Box::pin(steer_to_object(&mut game, "rock-1", 500.0, 1_100.0, &options)).await.map(drop),
                "ship" => Box::pin(rendezvous_with_ship(&mut game, "Mate", 50.0, 75.0, false, 1_100.0, &options)).await.map(drop),
                _ => Box::pin(execute_cast(&mut game, None, Some(to), None, false, 1_100.0, &options)).await.map(drop),
            };
            let what = format!("{step}, {speed_mps} m/s: {ended:?}");
            assert_eq!(ended.is_ok(), speed_mps == 0.0, "{what}");
            assert!(ended.is_ok() || ended.unwrap_err().is::<Interrupted>(), "{what}");
        }
    }

    const RAIDER: &str = "Shambler";

    fn put_beside(game: &mut LeapGame, name: &'static str, km: f64) {
        let ships = if name == RAIDER { &mut game.raiders } else { &mut game.players };
        ships.push((name, [500_000.0, km * 1_000.0, 0.0], [0.0; 3]));
    }

    #[tokio::test(start_paused = true)]
    async fn a_pilot_takes_an_inoculation_while_a_cast_forms() {
        let (game, ended) = cast_beside(|game| {
            game.later = vec![(20.0, |game| {
                game.corruption = Some(Corruption { risen: 0.97, inoculations: 2, ..Corruption::default() });
                game.raiders = vec![("Armilla", add(game.position, [0.0, 2_000.0, 0.0]), [0.0; 3])];
            })];
        })
        .await;
        ended.unwrap();
        let shell = game.corruption.as_ref().unwrap();
        assert!(shell.inoculated_s.len() == 1 && shell.points <= 10.0, "{:?}, {}", shell.inoculated_s, shell.points);
    }

    #[tokio::test(start_paused = true)]
    async fn a_cast_is_broken_off_only_when_a_leap_gets_the_ship_away_from_players_sooner() {
        type Case = (&'static str, fn(&mut LeapGame), bool);
        let cases: [Case; 12] = [
            ("nobody is there", |_| (), false),
            ("a player only stands there", |game| put_beside(game, "Stranger", 8.0), false),
            ("a player hits the ship", |game| {
                put_beside(game, "Stranger", 8.0);
                game.hits = vec![(7.0, 26.0)];
            }, true),
            ("a player locks the ship", |game| {
                put_beside(game, "Stranger", 8.0);
                game.later = vec![(7.0, |game| game.attackers = vec!["Stranger"])];
            }, true),
            ("players come who could kill it before it got away", |game| {
                game.later = vec![(7.0, |game| (0..4).for_each(|_| put_beside(game, "Stranger", 2.0)))];
            }, true),
            ("a player hits it once the charge is over", |game| {
                put_beside(game, "Stranger", 8.0);
                game.hits = vec![(18.0, 26.0)];
            }, false),
            ("a player hits it who cannot kill it", |game| {
                put_beside(game, "Weak", 8.0);
                game.hits = vec![(7.0, 9.0)];
            }, false),
            ("a player hits it from where an escape would cast away as well", |game| {
                put_beside(game, "Stranger", 30.0);
                game.hits = vec![(7.0, 26.0)];
            }, false),
            ("a player hits it while it has too little charge for a Leap", |game| {
                put_beside(game, "Stranger", 8.0);
                game.later = vec![(6.0, |game| game.capacitor_mj = 5.0)];
                game.hits = vec![(7.0, 26.0)];
            }, false),
            ("raiders lock it", |game| {
                put_beside(game, RAIDER, 20.0);
                game.later = vec![(7.0, |game| game.attackers = vec![RAIDER])];
            }, false),
            ("raiders lock it beside a player", |game| {
                put_beside(game, "Stranger", 8.0);
                put_beside(game, RAIDER, 20.0);
                game.later = vec![(7.0, |game| game.attackers = vec![RAIDER])];
            }, false),
            ("raiders who could kill it lock it beside a player", |game| {
                put_beside(game, "Stranger", 8.0);
                (0..4).for_each(|_| put_beside(game, RAIDER, 20.0));
                game.later = vec![(7.0, |game| game.attackers = vec![RAIDER])];
            }, false),
        ];
        for (case, change, is_broken_off) in cases {
            let (game, ended) = cast_beside(change).await;
            assert!(game.unread_s < 2.5, "{case}: {:.1} s without a look", game.unread_s);
            if !is_broken_off {
                assert!(ended.is_ok() && !game.calls.contains_key("cast_abort"), "{case}: {ended:?}");
                continue;
            }
            let error = ended.unwrap_err();
            assert!(error.is::<Interrupted>() && game.aborts == 1, "{case}: {error:#}");
            assert!((7.0..9.5).contains(&game.time_s), "{case}: after {:.1} s", game.time_s);
            assert!(error.to_string().contains("staying 28 s more"), "{case}: {error:#}");
        }
    }

    /// A ship in danger stands still for no question that can wait or that has its answer already.
    #[tokio::test(start_paused = true)]
    async fn an_escape_cast_begins_to_charge_as_soon_as_the_ship_is_lined_up() {
        const ROCK: Option<(Vec3, f64)> = Some(([500_000.0, 0.0, 9_000.0], 3_000.0));
        let args = json!({"target_id": 0, "x": 500_000.0, "y": 0.0, "z": 3.0e11, "distance": 3.0e11});
        let dir = tempfile::tempdir().unwrap();
        let log = LogSink::spawn(dir.path().join("watch.ndjson"), "gmind-test").unwrap();
        let options = RunOptions { is_fleeing: true, log: Some(log), ..RunOptions::default() };
        let cast = async |prepare: fn(&mut LeapGame)| {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [600_000.0, 0.0, 0.0], 0.0);
            prepare(&mut game);
            let ended = Box::pin(execute_cast_escape_sequence(&mut game, args.clone(), "far away", &options)).await;
            (game, ended)
        };
        let (game, ended) = cast(|_| ()).await;
        ended.unwrap();
        // After the plot and the turn of 3 s it looks at the plot once and gives the order.
        let soon_s = game.order_s + 2.0 * READ_S;
        assert!(game.set_out_s < 4.0 && game.commit_delays_s[0] < soon_s, "{:?} s", game.commit_delays_s);
        // The last look, while it charges.
        assert_eq!(game.calls["get_cast_quote"], 1);
        // It leaves at once from beside others too.
        let (game, ended) = cast(|game| put_beside(game, "Friend", 0.5)).await;
        ended.unwrap();
        assert_eq!((game.flown_from.len(), game.aborts, game.casts.len()), (0, 0, 1));
        assert!(game.set_out_s < 4.0, "after {:.1} s", game.set_out_s);
        // A rock is in the way from the start, or comes into it while the ship turns.
        for (prepare, soon_s) in [
            ((|game| game.snag = ROCK) as fn(&mut LeapGame), 1.0),
            (|game| game.later = vec![(1.5, |game| game.snag = ROCK)], 4.0),
        ] {
            let (game, ended) = cast(prepare).await;
            assert!(ended.unwrap_err().is::<NoWay>() && game.casts.is_empty());
            assert!(game.aborts == 1 && game.time_s < soon_s, "{:.2} s until it tries another way", game.time_s);
        }
    }

    /// The ship coasts to rest 577 m beside the line that it had at first, and is still 195 m from there when the cast is
    /// checked for the last time. A cast leaves from where it has come to rest.
    #[tokio::test(start_paused = true)]
    async fn a_cast_is_broken_off_when_the_ship_will_leave_from_behind_something() {
        const HERE: Vec3 = [500_000.0, 0.0, 0.0];
        let options = RunOptions { is_fleeing: true, ..RunOptions::default() };
        // How far the cast goes, how far ahead and how far beside the first line a rock with a radius of 150 m stands.
        for (goes_km, ahead_km, beside_m, looks, is_blocked) in [
            (2_500.0, 60.0, 707.0, 15, true),
            (2_500.0, 9.0, 577.0, 15, true),
            (2_500.0, 250.0, 577.0, 15, true),
            (2_500.0, 60.0, 780.0, 15, false),
            (40.0, 60.0, 577.0, 8, false),
        ] {
            let mut game = LeapGame::new(HERE, [600_000.0, 0.0, 0.0], 0.0);
            (game.mass_kg, game.velocity) = (2.5e6, [0.0, 110.0, 950.0]);
            game.cover = Some((add(HERE, [0.0, beside_m, ahead_km * 1_000.0]), 150.0));
            let distance = goes_km * 1_000.0;
            let args = json!({"target_id": 0, "x": HERE[0], "y": 0.0, "z": distance, "distance": distance});
            let ended = Box::pin(execute_cast_escape_sequence(&mut game, args, "far away", &options)).await;
            let what = format!("{ahead_km} km ahead of {goes_km}, {beside_m} m beside");
            assert_eq!(ended.as_ref().is_err_and(|err| err.is::<NoWay>()), is_blocked, "{what}: {ended:?}");
            assert_eq!((game.casts.len(), game.aborts), (1, usize::from(is_blocked)), "{what}");
            assert_eq!(game.calls["get_cast_quote"], 1 + looks, "{what}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_cast_starts_far_from_everybody_and_takes_no_empty_hull_along() {
        fn hull_beside(game: &mut LeapGame, km: f64) {
            put_beside(game, "Barge", km);
            game.adrift = vec!["Barge"];
        }
        type Case = (&'static str, fn(&mut LeapGame), (usize, usize));
        // How often the ship flies away from the other one, and how many casts it commits.
        let cases: [Case; 13] = [
            ("somebody right beside the ship", |game| put_beside(game, "Friend", 0.038), (1, 1)),
            ("somebody whom the cast would leave behind", |game| put_beside(game, "Friend", 0.346), (1, 1)),
            ("somebody farther off", |game| put_beside(game, "Friend", 2.4), (1, 1)),
            ("somebody far enough away", |game| put_beside(game, "Friend", 2.6), (0, 1)),
            ("somebody who comes while the ship turns", |game| {
                game.later = vec![(1.5, |game| put_beside(game, "Friend", 1.0))];
            }, (1, 1)),
            ("somebody who comes while the cast charges", |game| {
                game.later = vec![(7.0, |game| put_beside(game, "Friend", 1.0))];
            }, (1, 2)),
            ("a hull, weighed during the charge", |game| hull_beside(game, 0.038), (1, 2)),
            ("a hull, weighed before the commit", |game| {
                hull_beside(game, 0.038);
                game.weighs_after_s = 1.0;
            }, (1, 1)),
            ("a hull that the cast leaves behind", |game| hull_beside(game, 0.346), (0, 1)),
            ("a hull that is held in place", |game| game.laid.hulls = vec![("Barge", 20.0)], (0, 1)),
            ("a raider", |game| put_beside(game, RAIDER, 0.03), (0, 1)),
            ("a wreck", |game| {
                hull_beside(game, 0.6);
                game.wrecks = vec![("wreck-1", "Wreck", [500_000.0, 50.0, 0.0])];
            }, (0, 1)),
            ("nobody, but the ship is lighter by now", |game| {
                hull_beside(game, 0.346);
                game.later = vec![(5.0, |game| game.mass_kg *= 0.991)];
            }, (0, 1)),
        ];
        for (what, change, expected) in cases {
            let (game, ended) = cast_beside(change).await;
            ended.unwrap();
            assert_eq!((game.flown_from.len(), game.casts.len()), expected, "{what}");
            assert!(game.beside_m.iter().all(|m| *m >= 2_500.0), "{what}: {:?} m", game.beside_m);
            assert!(game.carried.is_empty(), "{what}");
        }

        // The Leap leads straight away, and without one the ship goes no farther than it has to.
        for (change, nearest_m) in [
            ((|game| put_beside(game, "Friend", 1.0)) as fn(&mut LeapGame), 11_000.0..15_000.0),
            (|game| {
                put_beside(game, "Friend", 1.0);
                game.strip();
                game.ship.internal_k = 40.0;
            }, 2_500.0..2_700.0),
        ] {
            let (game, ended) = cast_beside(change).await;
            ended.unwrap();
            assert!(nearest_m.contains(&game.beside_m[0]), "{:?} m, {:?}", game.beside_m, game.engaged);
        }
        // It stays where it is when the sun leaves no time for the flight within the Shell grace budget.
        for (change, reads_k, grace) in [
            ((|_| ()) as fn(&mut LeapGame), 505.0, 0.78),
            (LeapGame::strip, 490.0, 0.65),
        ] {
            let (game, ended) = cast_beside(|game| {
                put_beside(game, "Friend", 1.0);
                game.ship.internal_k = reads_k;
                game.mock.set_default(
                    "get_shell_status",
                    json!({"shell_points": 2.0, "shell_points_cap": 100.0, "heat": {"grace": grace, "triggered": false}}),
                );
                change(game);
            })
            .await;
            let why = format!("{:#}", ended.unwrap_err());
            assert!(why.starts_with("Friend is too near for a cast: 1000 m away"), "{why}");
            assert!(why.ends_with(": the sun leaves no time to get away from there"), "{why}");
            assert_eq!((game.flown_from.len(), game.plots.len()), (0, 0), "{reads_k} K");
        }
        // The pilot may ask for more.
        let (game, ended) = cast_with_clearance(5_000.0, |game| put_beside(game, "Friend", 4.0)).await;
        ended.unwrap();
        assert_eq!((game.flown_from.len(), game.casts.len()), (1, 1));

        // Somebody who stays beside the ship keeps it from casting.
        let (game, ended) = cast_beside(|game| {
            fn follow(game: &mut LeapGame) {
                game.players = vec![("Friend", add(game.position, [0.0, 38.0, 0.0]), [0.0; 3])];
            }
            game.later = (0..800).map(|n| (0.5 * f64::from(n), follow as fn(&mut LeapGame))).collect();
        })
        .await;
        let why = format!("{:#}", ended.unwrap_err());
        assert!(why.starts_with("Friend is too near for a cast: "), "{why}");
        assert!(why.contains(" m away, and a cast keeps 2500 m from everybody it does not take along"), "{why}");
        assert_eq!((game.flown_from.len(), game.casts.len()), (FLIGHTS_ASIDE, 0));
    }

    #[tokio::test(start_paused = true)]
    async fn a_cast_starts_only_when_the_game_tells_who_is_near() {
        fn stays_silent(game: &mut LeapGame) {
            game.mock.push_error("list_ships", GameError::new(-32000, "game_error", "the client is busy"));
        }
        // The last looks before the commit and before the end of the charge.
        for (at_s, goes) in [(3.0, false), (15.0, true)] {
            let (game, ended) = cast_beside(|game| game.later = vec![(at_s, stays_silent)]).await;
            let told = (ended.is_ok(), game.casts.len(), game.aborts);
            assert_eq!(told, (goes, usize::from(goes), usize::from(!goes)), "{at_s} s: {ended:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_cast_goes_only_with_exactly_those_whom_the_mission_names() {
        const FAR: Vec3 = [500_000.0, 0.0, 5.0e10];
        const FRIEND: &str = "Friend";
        async fn cast_with(who: &str, to: Vec3, change: &dyn Fn(&mut LeapGame)) -> (LeapGame, Result<RunReport>) {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], to, 0.0);
            (game.tribe, game.called) = (Some(vec![FRIEND]), vec![(FRIEND, "Barge")]);
            change(&mut game);
            let mission = json!([{"do": "cast", "point": to, "along": [who]}]).to_string();
            let ended = run_steps(&mut game, &parse_mission_str(&mission).unwrap(), &RunOptions::default()).await;
            (game, ended)
        }
        let comes = |game: &mut LeapGame| put_beside(game, FRIEND, 0.038);
        let landed_s = cast_with(FRIEND, FAR, &comes).await.0.landed_s;
        let listed_late = |game: &mut LeapGame| {
            comes(game);
            game.later = vec![
                (landed_s - 1.0, |game| game.untold = Some(FRIEND)),
                (landed_s + 2.0, |game| game.untold = None),
            ];
        };
        let breaks_near = |game: &mut LeapGame| {
            comes(game);
            game.breaks_short_m = [282_000.0].into();
        };
        for (what, who, to, change) in [
            ("the pilot", FRIEND, FAR, &comes as &dyn Fn(&mut LeapGame)),
            ("the ship", "barge", FAR, &comes),
            ("near the goal", FRIEND, FAR, &breaks_near),
            ("over 5 km", FRIEND, [500_000.0, 0.0, 5_000.0], &comes),
            ("listed late", FRIEND, FAR, &listed_late),
        ] {
            let (game, ended) = cast_with(who, to, change).await;
            ended.unwrap();
            assert_eq!((game.casts.len(), game.flown_from.len(), game.carried), (1, 0, vec![FRIEND]), "{what}");
        }

        // The commit waits until the game has weighed who comes along.
        let weighed_late = |game: &mut LeapGame| {
            comes(game);
            game.weighs_after_s = 5.0;
        };
        let (game, ended) = cast_with(FRIEND, FAR, &weighed_late).await;
        ended.unwrap();
        assert!((5.0..6.5).contains(&game.set_out_s) && game.carried == [FRIEND], "after {:.1} s", game.set_out_s);

        type Case = (fn(&mut LeapGame), usize, &'static str);
        // Who stands there, how many casts the ship commits, and why it fails. It never flies aside.
        let cases: [Case; 8] = [
            (|_| (), 0, "Friend is not within 500 m to come along"),
            (|game| put_beside(game, FRIEND, 0.6), 0, "Friend is not within 500 m to come along"),
            (|game| put_beside(game, FRIEND, 0.346), 0, "the game does not count Friend in, who is too far away"),
            (|game| {
                put_beside(game, FRIEND, 0.038);
                put_beside(game, "Other", 0.2);
                put_beside(game, "Stranger", 0.09);
                game.tribe = Some(vec![FRIEND, "Other", "Stranger"]);
            }, 0, "Stranger is too near for a cast: 90 m away"),
            (|game| {
                put_beside(game, FRIEND, 0.038);
                put_beside(game, "Stranger", 2.4);
            }, 0, "Stranger is too near for a cast: 2400 m away"),
            (|game| {
                put_beside(game, FRIEND, 0.038);
                put_beside(game, "Hulk", 0.09);
                game.adrift = vec!["Hulk"];
            }, 0, "the cast would take along Hulk, 90 m away"),
            (|game| {
                put_beside(game, FRIEND, 0.038);
                game.snag = Some(([500_000.0, 0.0, 3_000.0], 1_000.0));
                game.fuel_kg = 200.0;
            }, 0, CAST_WAY_BLOCKED),
            (|game| {
                put_beside(game, FRIEND, 0.038);
                // While the cast forms.
                game.later = vec![(20.0, |game| game.players[0].1[1] += 1_000.0)];
            }, 1, "Friend did not come along to "),
        ];
        for (change, commits, why) in cases {
            let (game, ended) = cast_with(FRIEND, FAR, &change).await;
            let error = format!("{:#}", ended.unwrap_err());
            assert!(error.contains(why), "{error}");
            assert_eq!((game.casts.len(), game.flown_from.len(), game.carried.len()), (commits, 0, 0), "{why}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_cast_that_breaks_where_a_leap_covers_the_rest_sooner_than_another_cast_has_landed() {
        const REACH_M: f64 = 1.7e16;
        // How far the ship can cast, how far short of their goals its casts break, and how many it takes.
        for (reach_m, breaks_short_m, casts) in [
            (REACH_M, vec![282_000.0], Some(1)),
            (REACH_M, vec![369_000.0], Some(1)),
            (REACH_M, vec![371_000.0], None),
            // The first and the second of two.
            (3.0e10, vec![282_000.0], Some(2)),
            (3.0e10, vec![0.0, 282_000.0], Some(2)),
        ] {
            let what = format!("{breaks_short_m:?} m short");
            let last_m = breaks_short_m.get(casts.unwrap_or(1) - 1).copied();
            let (game, ended) = cast_beside(|game| {
                (game.reach_m, game.breaks_short_m) = (reach_m, breaks_short_m.into());
            })
            .await;
            assert_eq!(game.casts.len(), casts.unwrap_or(1), "{what}");
            let left_m = norm(sub(game.position, [500_000.0, 0.0, 5.0e10]));
            match casts {
                Some(_) => {
                    let told_m = ended.unwrap()["short_m"].as_f64();
                    assert_eq!(told_m.map(f64::round), last_m, "{what}");
                    assert!(left_m < 600.0, "{what}: {left_m:.0} m left");
                }
                None => {
                    let why = ended.unwrap_err().to_string();
                    assert!(why.contains("cast landing failed for point: cast aperture broke mid-transit"), "{why}");
                    assert_eq!((game.flown_from.len(), Some(left_m.round())), (0, last_m), "{what}");
                }
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_cast_whose_charge_ends_before_the_game_can_stop_it_goes_on() {
        let landed_s = cast_beside(|_| ()).await.0.landed_s;
        let (game, ended) = cast_beside(|game| {
            put_beside(game, "Stranger", 8.0);
            game.hits = vec![(landed_s - TRANSIT_S - FORMS_S - 0.05, 26.0)];
        })
        .await;
        assert_eq!((game.calls.get("cast_abort"), game.aborts), (Some(&1), 0));
        ended.unwrap();
    }

    #[tokio::test(start_paused = true)]
    async fn a_charge_that_the_game_has_not_begun_yet_can_be_stopped_too() {
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        (0..4).for_each(|_| put_beside(&mut game, "Stranger", 2.0));
        let cast = json!({"charging": true, "phase": {"name": "landing", "left_s": 0.0}, "plot": null});
        let cast = parse_cast_status(&cast).unwrap();
        let ended = watch_cast(&mut game, "the cast", &cast, FORMS_S, &RunOptions::default()).await;
        assert!(ended.unwrap_err().to_string().contains("broke off the cast: staying 19 s more"));
    }

    #[tokio::test(start_paused = true)]
    async fn a_cast_that_our_own_locus_catches_has_arrived() {
        let (here, home) = ([172.0e9, 0.0, 0.0], [82.0e9, 0.0, 0.0]);
        let cast = r#"[{"do": "cast", "point": [82e9, 0.0, 0.0], "refuel": false}]"#;
        let cast = parse_mission_str(cast).unwrap();
        for ours in [true, false] {
            let mut game = LeapGame::new(here, home, 40.0);
            game.locus = Some((home, ours));
            let ended = run_mission(&mut game, &cast, &RunOptions::default()).await;
            let why = ended.as_ref().err().map(|err| format!("{err:#}")).unwrap_or_default();
            assert_eq!((ended.is_ok(), why.contains(CAUGHT_BY_OTHERS)), (ours, !ours), "{why}");
            let off_m = norm(sub(game.position, home));
            assert!((off_m - 5_342.0).abs() < 1.0, "{off_m:.0} m from the Locus");
        }
    }

    #[tokio::test]
    async fn the_nearest_ship_or_gate_is_what_caught_a_cast() {
        let ship = |id: &str| json!({"ball_id": id, "category_name": "Ship", "group_name": "Modular"});
        let gate = json!({"ball_id": "3", "category_name": "Celestial", "group_name": "Stargate"});
        let beacon = json!({"ball_id": "4", "category_name": "Celestial", "group_name": "Cloud"});
        let (ours, other) = (ship("1"), ship("2"));
        for (outcome, near, arrived) in [
            ("locus", vec![beacon.clone(), ours.clone(), other.clone()], true),
            ("locus", vec![other.clone(), ours.clone()], false),
            ("locus", vec![gate, other], true),
            ("locus", vec![beacon], false),
            ("broke", vec![ours.clone()], false),
            ("off_target", vec![], true),
        ] {
            let mut client = MockClient::new();
            client.push_reply("list_nearby", json!({"objects": near}));
            client.push_reply("list_nearby", json!({"objects": [ours]}));
            let status = json!({"arrival": {"outcome": outcome, "where": "destination"}});
            let failure = landing_failure(&mut client, &parse_cast_status(&status).unwrap()).await;
            assert_eq!(failure.is_none(), arrived, "{outcome}, {near:?}: {failure:?}");
            let trap = failure.is_some_and(|why| why.contains(CAUGHT_BY_OTHERS));
            assert_eq!(trap, outcome == "locus" && !arrived, "{outcome}, {near:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_cast_to_a_point_nearer_than_12_km_is_flown() {
        for (away_m, casts) in [(5_342.0, 0), (11_900.0, 0), (12_100.0, 1)] {
            let here = [500_000.0, 0.0, 0.0];
            let point = add(here, [0.0, 0.0, away_m]);
            let mut game = LeapGame::new(here, point, 40.0);
            let step = json!([{"do": "cast", "point": point, "refuel": false}]).to_string();
            let cast = parse_mission_str(&step).unwrap();
            let mut flights = Vec::new();
            for _ in 0..2 {
                run_mission(&mut game, &cast, &RunOptions::default()).await.unwrap();
                assert_eq!(game.casts.len(), casts, "{away_m} m");
                let left_m = norm(sub(point, game.position));
                assert!(left_m < 700.0, "{left_m:.0} m left of {away_m}");
                flights.push(game.flown_from.len());
            }
            assert_eq!(flights[0] == 0, casts == 1, "{away_m} m: {flights:?}");
            assert_eq!(flights[0], flights[1], "a second run of the step finds the ship there");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_cast_loads_fuel_while_the_game_holds_the_ship_after_its_landing() {
        const TO: Vec3 = [500_000.0, 0.0, 5.0e10];
        // How much is in the bays before, and in the end. A cast takes 165 kg, a load brings 140.
        type Case = (&'static str, f64, bool, fn(&mut LeapGame), usize, f64);
        let cases: [Case; 7] = [
            ("enough for two casts and an escape", 530.0, true, |_| (), 1, 505.0),
            ("too little for them", 529.0, true, |_| (), 4 + 1, 974.0),
            ("not asked to", 529.0, false, |_| (), 0, 364.0),
            ("nothing in the hold", 900.0, true, |game| game.hold_kg = 0.0, 0, 735.0),
            ("the game takes no fuel", 900.0, true, |game| {
                let fuel = json!({"item_id": 5_003, "type_name": "D-Fuel", "quantity": 140.0});
                let refusal = GameError::new(-32000, "game_error", "The ship has no power");
                game.hold_kg = 0.0;
                game.mock.set_default("list_cargo", json!({"items": [fuel]}));
                game.mock.push_error("refuel", refusal);
            }, 1, 735.0),
            ("a ship that still coasts", 900.0, true, |game| game.velocity = [0.0, 400.0, 0.0], 1, 875.0),
            ("a landing beside what is in the way", 900.0, true, |game| {
                game.cover = Some((add(TO, [0.0, 0.0, -10_000.0]), 5_000.0));
            }, 1, 875.0),
        ];
        let mut landed_s = 0.0;
        for (case, fuel_kg, refuel, change, loads, left_kg) in cases {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], TO, 0.0);
            (game.fuel_kg, game.tank_kg, game.hold_kg, game.stack_kg) = (fuel_kg, 999.0, 2_000.0, 140.0);
            change(&mut game);
            let options = RunOptions::default();
            Box::pin(cast_near(&mut game, None, Some(TO), None, refuel, 0.0, &options)).await.unwrap();
            let loaded = game.calls.get("refuel").copied().unwrap_or(0);
            assert_eq!((loaded, game.fuel_kg), (loads, left_kg), "{case}");
            let since_s = game.time_s - game.landed_s;
            assert!(since_s < game.hold_s, "{case}: {since_s:.1} s after the landing");
            landed_s = game.landed_s;
        }

        // Danger to the ship ends the step then as well.
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], TO, 0.0);
        (game.tank_kg, game.hold_kg, game.hits) = (999.0, 2_000.0, vec![(landed_s + 1.0, 26.0)]);
        put_beside(&mut game, "Stranger", 8.0);
        let options = RunOptions { signals: Some(Arc::clone(&game.signals)), ..RunOptions::default() };
        let ended = Box::pin(cast_near(&mut game, None, Some(TO), None, true, 0.0, &options)).await;
        assert!(ended.unwrap_err().is::<Interrupted>());
        assert_eq!(game.casts.len(), 1);
    }

    const CAST_HOME: &str = r#"[{"do": "cast", "point": [82e9, 0.0, 0.0], "refuel": false}]"#;

    #[tokio::test(start_paused = true)]
    async fn a_ship_leaps_out_of_the_way_of_a_blocked_cast_and_never_commits_to_break() {
        let (here, home) = ([172.0e9, 0.0, 0.0], [82.0e9, 0.0, 0.0]);
        let cast = parse_mission_str(CAST_HOME).unwrap();
        // Something 5 km ahead hides the ship, or will once the ship has drifted 60 m further.
        // Near its edge a cast may still come through.
        // The first plot after a flight aside only turns the ship.
        for (drift_mps, edge_m, plots, by_s) in [(0.0, -2_000.0, 2, 28.0), (88.0, 60.0, 3, 31.0)] {
            for cover_breaks in [1.0, 0.88, 0.06] {
                let mut game = LeapGame::new(here, home, 40.0);
                game.ship.internal_k = 40.0;
                game.velocity = [0.0, drift_mps, 0.0];
                game.cover = Some((add(here, [-5_000.0, 6_000.0 + edge_m, 0.0]), 6_000.0));
                game.cover_breaks = cover_breaks;
                let report = run_mission(&mut game, &cast, &RunOptions::default()).await.unwrap();
                let what = format!("edge at {edge_m} m, {cover_breaks}");
                assert_eq!((game.casts, game.plots.len()), (vec![home], plots), "{what}");
                assert_eq!(report.steps[0].detail["legs"], 1);
                assert!(game.set_out_s < by_s, "{what}: set out at {:.1} s", game.set_out_s);
                let beside_m = norm(sub(game.position, home));
                assert!(beside_m < 1_100.0, "{what}: landed {beside_m:.0} m beside its goal");
                let [(_, [x, y, z])] = game.released[..] else {
                    panic!("{what}: leapt {:?}", game.released);
                };
                assert!((x - here[0]).abs() < 1_000.0 && y.hypot(z) > 20_000.0, "{what}: let go at {x}, {y}, {z}");
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_cast_is_checked_once_more_when_the_ship_has_all_but_come_to_rest() {
        let (here, home) = ([172.0e9, 0.0, 0.0], [82.0e9, 0.0, 0.0]);
        let cast = parse_mission_str(CAST_HOME).unwrap();
        // The ship drifts 323 m across its line, about half of that after it has committed the cast.
        let cases = [("in the way in the end", 280.0, 900.0, 2), ("passed by then", 230.0, 290.0, 1)];
        for (what, from_m, to_m, commits) in cases {
            for poll_s in [2.0, 1.5] {
                let mut game = LeapGame::new(here, home, 40.0);
                game.ship.internal_k = 40.0;
                game.velocity = [0.0, 88.0, 0.0];
                game.cover = Some((add(here, [-5_000.0, (from_m + to_m) / 2.0, 0.0]), (to_m - from_m) / 2.0));
                let options = RunOptions { poll_interval: Duration::from_secs_f64(poll_s), ..RunOptions::default() };
                run_mission(&mut game, &cast, &options).await.unwrap();
                assert_eq!((game.casts, game.engaged.len()), (vec![home; commits], commits - 1), "{what}, {poll_s} s");
                let beside_m = norm(sub(game.position, home));
                assert!(beside_m < 1_100.0, "{what}, {poll_s} s: landed {beside_m:.0} m beside its goal");
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn what_only_a_plot_sees_in_the_way_of_a_cast_is_got_round_too() {
        let home = [82.0e9, 0.0, 0.0];
        let ship_at = |distance_m: f64| add(home, [distance_m, 0.0, 0.0]);
        let (far, near) = (ship_at(90.0e9), ship_at(500_000.0));
        let ahead_of = |ship: Vec3| add(ship, [-5_000.0, 0.0, 0.0]);
        // Where something with this radius stands, how far beside the goal the ship then lands, and after how many plots.
        let cases = [
            ("a rock beside the ship", far, ahead_of(far), 3_000.0, 0.0, 4),
            ("a rock beside the ship, on the way to a near goal", near, ahead_of(near), 3_000.0, 0.0, 12),
            ("a small one there", near, ahead_of(near), 100.0, 20_000.0, 4),
            ("one near the goal", far, ship_at(10_000.0), 5_000.0, 20_000.0, 4),
            ("a wide one near the goal", far, ship_at(100_000.0), 30_000.0, 50_000.0, 8),
        ];
        for (what, here, place, radius_m, beside_m, plots) in cases {
            let mut game = LeapGame::new(here, home, 40.0);
            game.ship.internal_k = 40.0;
            game.snag = Some((place, radius_m));
            let flown = run_mission(&mut game, &parse_mission_str(CAST_HOME).unwrap(), &RunOptions::default()).await;
            flown.unwrap_or_else(|err| panic!("{what}: {err:#}, plotted {:?}", game.plots));
            let [landed] = game.casts[..] else { panic!("{what}: cast to {:?}", game.casts) };
            let (lands_m, left_m) = (norm(sub(landed, home)), norm(sub(game.position, home)));
            assert!((lands_m - beside_m).abs() < 1.0, "{what}: landed {lands_m:.0} m beside the goal");
            assert!(left_m < 1_100.0, "{what}: {left_m:.0} m left");
            // The one Leap leads out of the way or from beside the goal to it. No plot is left behind.
            assert_eq!((game.plots.len(), game.aborts, game.engaged.len()), (plots, plots - 1, 1), "{what}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_lands_beside_a_point_to_which_the_line_is_blocked_and_flies_the_rest() {
        const HERE: Vec3 = [172.0e9, 0.0, 0.0];
        const NEAR: Vec3 = [82.0e9 + 500_000.0, 0.0, 0.0];
        let home = [82.0e9, 0.0, 0.0];
        let cast = parse_mission_str(CAST_HOME).unwrap();
        let zone = |z_m: f64| AvoidZone {
            name: "Den".into(),
            solar_system_id: None,
            position: add(home, [0.0, 0.0, z_m]),
            radius_m: 5_000.0,
        };
        // Where something with this radius stands on the line, how far before its end.
        let cases = [
            ("near the point", HERE, 10_000.0, 5_000.0, vec![], 20_000.0),
            ("a wide one", HERE, 100_000.0, 30_000.0, vec![], 50_000.0),
            ("a small one near the ship", NEAR, 495_000.0, 100.0, vec![], 20_000.0),
            ("an avoid zone there", HERE, 10_000.0, 5_000.0, vec![zone(20_000.0), zone(-20_000.0)], 20_000.0),
        ];
        for (what, here, before_m, radius_m, avoid_zones, beside_m) in cases {
            let mut game = LeapGame::new(here, home, 40.0);
            game.ship.internal_k = 40.0;
            game.cover = Some((add(home, [before_m, 0.0, 0.0]), radius_m));
            let options = RunOptions::out_of(avoid_zones);
            let report = run_mission(&mut game, &cast, &options).await.unwrap();
            let [landed] = game.casts[..] else { panic!("{what}: cast to {:?}", game.casts) };
            assert!((norm(sub(landed, home)) - beside_m).abs() < 1.0, "{what}: landed at {landed:?}");
            assert_eq!(landed[2].abs() > 1.0, options.overlay.avoid_zones.is_empty(), "{what}: landed at {landed:?}");
            let left_m = norm(sub(game.position, home));
            assert!(left_m < 700.0, "{what}: {left_m:.0} m left");
            assert_eq!((game.engaged.len(), &report.steps[0].detail["legs"]), (1, &json!(1)), "{what}");
        }

        // Nothing leads to a point in the middle of something, and no way there is tried.
        let mut game = LeapGame::new(HERE, home, 40.0);
        game.cover = Some((home, 80_000.0));
        let refused = run_mission(&mut game, &cast, &RunOptions::default()).await.unwrap_err();
        assert!(format!("{refused:#}").contains(CAST_UNREACHABLE), "{refused:#}");
        assert_eq!((game.plots.len(), game.casts.len(), game.position), (1, 0, HERE));
        // Without a Leap the rest would take minutes.
        let mut game = LeapGame::new(HERE, home, 40.0);
        game.strip();
        game.cover = Some((add(home, [10_000.0, 0.0, 0.0]), 5_000.0));
        run_mission(&mut game, &cast, &RunOptions::default()).await.unwrap_err();
        assert_eq!((game.plots.len(), game.casts.len(), game.position), (1, 0, HERE));
    }

    #[tokio::test(start_paused = true)]
    async fn a_blocked_cast_goes_by_open_space_when_the_ship_cannot_leap_out_of_the_way() {
        const HERE: Vec3 = [60.0e9, 0.0, 0.0];
        let home = [82.0e9, 0.0, 0.0];
        let ahead = |distance_m: f64| add(HERE, [distance_m, 0.0, 0.0]);
        let cast = parse_mission_str(CAST_HOME).unwrap();
        let all_round = AvoidZone {
            name: "Den".into(),
            solar_system_id: None,
            position: HERE,
            radius_m: 60_000.0,
        };
        type Change = fn(&mut LeapGame, &mut RunOptions);
        let cases: [(&str, usize, Vec<AvoidZone>, Change); 4] = [
            ("no Leap", 0, vec![], |game, _| game.strip()),
            ("no place to go", 0, vec![all_round], |_, _| {}),
            ("a hot sun", 0, vec![], |game, options| {
                // Ship is safely in shade behind a rock (no pre-cast heat escape), already warm
                // with 0.65 Shell heat grace, and the atlas records a 780 K sun outside at HERE
                // (667 K at home, below the 800 K cast ceiling) so Leaping out of shade exceeds
                // SAFE_PEAK_GRACE in stands_the_sun and go_round casts via open space instead.
                game.rock = Some((add(HERE, [-200.0, 0.0, 0.0]), 120.0));
                game.ship.internal_k = 490.0;
                game.mock.set_default(
                    "get_shell_status",
                    json!({
                        "shell_points": 2.0,
                        "shell_points_cap": 100.0,
                        "effects": [{
                            "key": "heat",
                            "name": "Overheating",
                            "armed": true,
                            "grace": 0.65,
                            "immune": false,
                            "triggered": false
                        }]
                    }),
                );
                let mut atlas = ghost_world::Atlas::default();
                let sys = atlas.system_mut(game.ship.solar_system_id);
                sys.stars = vec![[0.0, 0.0, 0.0]];
                sys.frostline_m = Some(norm(HERE) * (780.0_f64 / 150.0).powi(2));
                options.atlas = Some(atlas);
            }),
            ("still in the way", 2, vec![], |game, _| {
                game.cover = Some((add(HERE, [1e5, 0.0, 0.0]), 80_000.0));
            }),
        ];
        for (why, leaps, avoid_zones, change) in cases {
            let mut game = LeapGame::new(HERE, home, 40.0);
            game.ship.internal_k = 40.0;
            game.cover = Some((ahead(5_000.0), 2_000.0));
            let mut options = RunOptions::out_of(avoid_zones);
            change(&mut game, &mut options);
            let report = run_mission(&mut game, &cast, &options).await.unwrap();
            assert_eq!((game.engaged.len(), game.casts.len(), game.casts.last()), (leaps, 2, Some(&home)), "{why}");
            assert_eq!(report.steps[0].detail["legs"], 2, "{why}");
        }

        // Under fire the ship loses no time.
        let mut game = LeapGame::new(HERE, home, 40.0);
        game.ship.internal_k = 40.0;
        game.cover = Some((ahead(5_000.0), 2_000.0));
        game.hits = vec![(4.0, 300.0)];
        let options = RunOptions { signals: Some(Arc::clone(&game.signals)), ..RunOptions::default() };
        let left = run_mission(&mut game, &cast, &options).await.unwrap_err();
        assert!(format!("{left:#}").ends_with("displaced by escape Hit"), "{left:#}");
        assert_eq!((game.casts.len(), game.engaged.len()), (0, 1), "{:?}", game.calls);
        assert!(matches!(game.flown_from[..], [_, (away_s, _)] if away_s < 5.0), "{:?}", game.flown_from);

        // Too little fuel for two casts and an escape: the ship stays where it is.
        let mut game = LeapGame::new(HERE, home, 40.0);
        game.strip();
        game.cover = Some((ahead(5_000.0), 2_000.0));
        game.fuel_kg = 500.0;
        let refused = run_mission(&mut game, &cast, &RunOptions::default()).await.unwrap_err();
        assert!(format!("{refused:#}").contains("escape reserve"), "{refused:#}");
        assert_eq!((game.plots.len(), game.position), (0, HERE));
        // Going home needs no reserve.
        let options = RunOptions { exempt_from_bingo: true, ..RunOptions::default() };
        run_mission(&mut game, &cast, &options).await.unwrap();
        assert_eq!(game.position, home);

        const COLD: Vec3 = [172.0e9, 0.0, 0.0];
        let in_the_cold = |cover| {
            let mut game = LeapGame::new(COLD, home, 40.0);
            (game.ship.internal_k, game.cover) = (40.0, Some(cover));
            game
        };
        // A way aside takes minutes when the Leap is offline, also where the sun leaves time for it.
        let mut game = in_the_cold((add(COLD, [-5_000.0, 0.0, 0.0]), 2_000.0));
        let module = |(id, name)| json!({"module_id": id, "type_name": name, "online": id != 102});
        let modules = [(102, "Leap"), (103, "Leap Twin Booster"), (104, "Leap Twin Booster")].map(module);
        game.mock.set_default("list_modules", json!({"modules": modules}));
        game.mock.set_default("list_abilities", json!({"ship_powered": true, "modules": []}));
        run_mission(&mut game, &cast, &RunOptions::default()).await.unwrap();
        assert_eq!((game.flown_from.len(), game.casts.len()), (0, 2));
        // A way that is still blocked from open space, wherever that is, is given up, and not tried again.
        let mut game = in_the_cold((home, 1.0e13));
        let refused = run_mission(&mut game, &cast, &RunOptions::default()).await.unwrap_err();
        let is_told = [CAST_UNREACHABLE, CAST_WAY_BLOCKED].iter().all(|why| format!("{refused:#}").contains(why));
        assert!(is_told, "{refused:#}");
        assert_eq!((game.engaged.len(), game.casts.len()), (2, 1));
    }

    #[tokio::test]
    async fn certified_cast_and_jump_succeed_and_unsafe_sunlit_cast_is_rejected() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        client.set_default(
            "get_temperature",
            json!({"external": 80.0, "internal": 110.0, "overheat_at": 500.0}),
        );
        client.set_default(
            "list_overview",
            json!({"objects": [{"ball_id": "7001", "item_id": 60000001, "group_name": "Stargate", "name": "Stargate (SYS-B)", "distance": 500_000.0}]}),
        );
        client.set_default(
            "get_cast_quote",
            json!({"castable": true, "arrival": 0.99, "landing_spread": 2_000.0, "external_k": 80.0}),
        );
        client.set_default("list_cargo", json!({"items": [{"type_name": "Thermal Salve", "quantity": 8.0}]}));
        client.set_default("cast_plot", json!({"ok": true}));
        client.set_default("cast_commit", json!({"ok": true}));
        client.push_reply("get_cast_status", json!({"plotted": true, "aligned": true}));
        client.set_default("get_cast_status", json!({"plotted": false, "charging": false, "phase": {"name": "landing", "left_s": 0.0}}));
        client.set_default("get_direction", json!({"distance": 1_200.0}));
        client.set_default("jump", json!({"ok": true}));

        let steps = parse_mission_str(
            r#"[
                {"do": "cast", "gate_to": "SYS-B"},
                {"do": "jump", "gate_to": "SYS-B"}
            ]"#,
        )
        .unwrap();
        let report = run_mission(
            &mut client,
            &steps,
            &RunOptions {
                poll_interval: Duration::ZERO,
                ..RunOptions::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(report.steps.len(), 2);
        assert!(client.history().iter().any(|c| c.command == "cast_commit"));
        assert!(client.history().iter().any(|c| c.command == "jump"));

        // Zero salves into a hot sunlit landing (650 K) must be rejected by ghost-world certifier.
        let mut hot_client = MockClient::new();
        seed_safe_space(&mut hot_client);
        hot_client.set_default(
            "get_temperature",
            json!({"external": 80.0, "internal": 110.0, "overheat_at": 500.0}),
        );
        hot_client.set_default(
            "list_overview",
            json!({"objects": [{"ball_id": "7001", "item_id": 60000001, "group_name": "Stargate", "name": "Stargate (HOT-SYS)", "distance": 500_000.0}]}),
        );
        hot_client.set_default(
            "get_cast_quote",
            json!({"castable": true, "arrival": 0.99, "landing_spread": 5_000.0, "external_k": 650.0}),
        );
        hot_client.set_default("list_cargo", json!({"items": []}));
        let hot_steps = parse_mission_str(r#"[{"do": "cast", "gate_to": "HOT-SYS"}]"#).unwrap();
        let err = run_mission(
            &mut hot_client,
            &hot_steps,
            &RunOptions {
                poll_interval: Duration::ZERO,
                ..RunOptions::default()
            },
        )
        .await
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("ghost-world safety certifier"),
            "expected ghost-world certifier refusal, got: {err:#}"
        );
        assert!(!hot_client.history().iter().any(|c| c.command == "cast_commit"));
    }

    #[tokio::test]
    async fn execute_cast_handles_live_nested_plot_aligned_and_a_pending_commit() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        client.set_default(
            "get_vitals",
            json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 1490.0, "fuel_capacity": 1498.4}),
        );
        client.set_default("list_cargo", json!({"items": []}));
        client.set_default(
            "get_cast_quote",
            json!({"castable": true, "arrival": 1.0, "landing_spread": 50_000.0, "external_k": 2.7}),
        );
        client.set_default("cast_plot", json!({"aligning": true}));
        client.set_default("cast_commit", json!({"pending": true}));
        // As the game answers after a cast whose charge was broken off. Its phase and the arrival of the one before stay
        // until the next cast charges, and so does the plot when the game answers the commit with `pending`.
        let left = json!({"name": "stopped", "left_s": 0.0, "within_system": true});
        for (phase, charging, plot) in [
            (left.clone(), false, json!({"aligned": false, "off_rad": 1.12})),
            (left.clone(), false, json!({"aligned": true, "off_rad": 5.7e-6})),
            (left.clone(), false, json!({"aligned": true, "off_rad": 5.7e-6})),
            (left, true, Value::Null),
            (json!({"name": "charge", "left_s": 10.0}), true, Value::Null),
        ] {
            let last = json!({"outcome": "arrived"});
            let status = json!({"arrival": last, "charging": charging, "phase": phase, "plot": plot});
            client.push_reply("get_cast_status", status);
        }
        client.set_default(
            "get_cast_status",
            json!({"arrival": {"outcome": "arrived"}, "charging": false, "phase": null, "plot": null}),
        );

        let steps = parse_mission_str(
            r#"[{"do": "cast", "point": [1000000000.0, 0.0, 0.0], "refuel": true}]"#,
        )
        .unwrap();
        let options = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let report = run_mission(&mut client, &steps, &options)
            .await
            .expect("cast must commit on nested plot.aligned and land cleanly");
        assert_eq!(report.steps[0].status, "ok");
        assert_eq!(
            client
                .history()
                .iter()
                .filter(|c| c.command == "cast_commit")
                .count(),
            1,
            "must commit exactly once even when commit returns pending: true"
        );

        // A charge that is broken off ends the cast, whatever the game then tells of a plot.
        for plot in [Value::Null, json!({"aligned": true})] {
            let told = |charging: bool, phase: &str, plot: &Value| {
                let phase = json!({"name": phase, "left_s": 0.0});
                json!({"arrival": {"outcome": "arrived"}, "charging": charging, "phase": phase, "plot": plot})
            };
            client.push_reply("get_cast_status", told(false, "landing", &json!({"aligned": true})));
            client.push_reply("get_cast_status", told(true, "charge", &Value::Null));
            client.set_default("get_cast_status", told(false, "stopped", &plot));
            let failed = run_steps(&mut client, &steps, &options).await.unwrap_err();
            assert!(format!("{failed:#}").contains("stopped before landing"), "{plot}: {failed:#}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_cast_and_an_escape_go_after_a_cast_whose_charge_was_broken_off() {
        let (from, to) = ([500_000.0, 0.0, 0.0], [500_000.0, 0.0, 5.0e10]);
        for escapes in [false, true] {
            let mut game = LeapGame::new(from, to, 40.0);
            (game.outcome, game.phase) = (Some("arrived"), Some("stopped"));
            let options = RunOptions::default();
            if escapes {
                let ws = WorldState { pos: from, ..Default::default() };
                Box::pin(gmind_mission::guard::cast_away(&mut game, &ws, &options)).await.unwrap();
            } else {
                Box::pin(execute_cast(&mut game, None, Some(to), None, false, 0.0, &options)).await.unwrap();
            }
            assert_eq!((game.casts.len(), game.phase), (1, Some("landing")), "escapes: {escapes}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_committed_cast_that_never_charges_is_given_up_whatever_phase_is_shown() {
        let to = [500_000.0, 0.0, 5.0e10];
        for phase in ["landing", "formation", "stopped"] {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], to, 0.0);
            (game.phase, game.dud) = (Some(phase), true);
            let options = RunOptions::default();
            let cast = execute_cast(&mut game, None, Some(to), None, false, 0.0, &options);
            let err = Box::pin(cast).await.unwrap_err().to_string();
            assert!(err.contains("did not start charging within 30s"), "{phase}: {err}");
            assert!(game.time_s < 45.0 && game.aborts == 1, "{phase}: after {:.0} s", game.time_s);
        }
    }

    #[tokio::test]
    async fn a_cast_to_a_site_the_ship_has_reached_is_done() {
        let steps = parse_mission_str(r#"[{"do": "cast", "target_id": 600001, "refuel": false}]"#).unwrap();
        for (left_m, plots) in [(797.0, 0), (1_003.0, 1)] {
            let mut client = MockClient::new();
            seed_safe_space(&mut client);
            client.set_default("list_cargo", json!({"items": []}));
            let quote = json!({"castable": true, "arrival": 1.0, "distance": left_m, "external_k": 2.7});
            client.set_default("get_cast_quote", quote);
            let refusal = GameError::new(-32000, "refused", "no cast in this test");
            client.push_error("cast_plot", refusal);
            let ended = run_steps(&mut client, &steps, &RunOptions::default()).await;
            let plotted = client.history().iter().filter(|c| c.command == "cast_plot").count();
            assert_eq!((plotted, ended.is_ok()), (plots, plots == 0), "{left_m} m: {ended:?}");
        }
    }

    #[tokio::test]
    async fn execute_cast_aborts_and_fails_instead_of_hanging_when_unaligned_or_not_charging() {
        // Case 1: never aligns -> aborts plot and fails without calling cast_commit.
        let steps = parse_mission_str(
            r#"[{"do": "cast", "point": [1000000000.0, 0.0, 0.0], "refuel": false}]"#,
        )
        .unwrap();
        let turning = json!({"charging": false, "phase": null, "plot": {"aligned": false, "off_rad": 0.9}});
        let casting = json!({"charging": true, "phase": {"name": "formation", "left_s": 4.0}, "plot": null});
        for (status, waited_for) in [
            (turning, "waited for the ship to turn (0.900 rad off)"),
            (casting, "waited for another cast to end (formation, 4.0 s left)"),
        ] {
            let mut client = MockClient::new();
            seed_safe_space(&mut client);
            client.set_default("list_cargo", json!({"items": []}));
            client.set_default(
                "get_cast_quote",
                json!({"castable": true, "arrival": 1.0, "landing_spread": 50_000.0, "external_k": 2.7}),
            );
            client.set_default("cast_plot", json!({"aligning": true}));
            client.set_default("cast_abort", json!({"ok": true}));
            client.set_default("get_cast_status", status);
            let err = run_mission(
                &mut client,
                &steps,
                &RunOptions {
                    poll_interval: Duration::ZERO,
                    max_flight_polls: 3,
                    ..RunOptions::default()
                },
            )
            .await
            .expect_err("unaligned cast must fail instead of hanging or committing");
            assert!(err.to_string().ends_with(waited_for), "{err:#}");
            assert!(client.history().iter().any(|c| c.command == "cast_abort"));
            assert!(!client.history().iter().any(|c| c.command == "cast_commit"));
        }

        // Case 2: aligns and commits, but never enters charging/transit -> aborts and fails.
        let mut client2 = MockClient::new();
        seed_safe_space(&mut client2);
        client2.set_default("list_cargo", json!({"items": []}));
        client2.set_default(
            "get_cast_quote",
            json!({"castable": true, "arrival": 1.0, "landing_spread": 50_000.0, "external_k": 2.7}),
        );
        client2.set_default("cast_plot", json!({"aligning": true}));
        client2.set_default("cast_commit", json!({"pending": true}));
        client2.set_default("cast_abort", json!({"ok": true}));
        client2.set_default(
            "get_cast_status",
            json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": true, "off_rad": 0.0001}}),
        );
        let err2 = run_mission(
            &mut client2,
            &steps,
            &RunOptions {
                poll_interval: Duration::ZERO,
                max_flight_polls: 3,
                ..RunOptions::default()
            },
        )
        .await
        .expect_err("cast that never enters charge phase must abort and fail");
        assert!(
            err2.to_string().contains("never entered charge/transit"),
            "{err2:#}"
        );
        assert!(client2.history().iter().any(|c| c.command == "cast_abort"));
    }

    #[tokio::test]
    async fn execute_cast_aborts_uncommitted_plot_on_daemon_swap_or_stop_control_file() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        client.set_default("list_cargo", json!({"items": []}));
        client.set_default(
            "get_cast_quote",
            json!({"castable": true, "arrival": 1.0, "landing_spread": 50_000.0, "external_k": 2.7}),
        );
        client.set_default("cast_plot", json!({"aligning": true}));
        client.set_default("cast_abort", json!({"ok": true}));
        client.set_default(
            "get_cast_status",
            json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": false, "off_rad": 0.9}}),
        );

        let dir = std::env::temp_dir().join(format!(
            "gmind-cast-swap-ctrl-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let ctrl = dir.join("control.json");
        gmind_mission::daemon::write_swap_request(&ctrl, "upgrade binary").unwrap();

        let err = execute_cast(
            &mut client,
            None,
            Some([1_000_000_000.0, 0.0, 0.0]),
            None,
            false,
            0.0,
            &RunOptions {
                poll_interval: Duration::ZERO,
                control_file: Some(ctrl),
                ..RunOptions::default()
            },
        )
        .await
        .expect_err("swap control file must abort uncommitted cast cleanly");
        assert!(err.to_string().contains("daemon swap requested"), "{err:#}");
        assert!(client.history().iter().any(|c| c.command == "cast_plot"));
        assert!(client.history().iter().any(|c| c.command == "cast_abort"));
        assert!(!client.history().iter().any(|c| c.command == "cast_commit"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn execute_cast_waits_out_post_cast_cooldown_and_waits_for_arrival_after_charge() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        client.set_default("list_cargo", json!({"items": []}));
        // First quote reports post-cast cooldown; second quote succeeds.
        client.push_reply(
            "get_cast_quote",
            json!({"castable": false, "arrival": 1.0, "cooldown_s": 12.0, "landing_spread": 20.0, "external_k": 2.7}),
        );
        client.set_default(
            "get_cast_quote",
            json!({"castable": true, "arrival": 1.0, "cooldown_s": 0.0, "landing_spread": 20.0, "external_k": 2.7}),
        );
        client.set_default("cast_plot", json!({"aligning": true}));
        client.set_default("cast_commit", json!({"pending": false}));
        // Align -> Charge -> early plotted=false/charging=false with arrival=null -> real arrival!
        client.push_reply(
            "get_cast_status",
            json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": true, "off_rad": 0.0001}}),
        );
        client.push_reply(
            "get_cast_status",
            json!({"arrival": null, "charging": true, "phase": {"name": "charge", "left_s": 5.0}, "plot": {"aligned": true}}),
        );
        client.push_reply(
            "get_cast_status",
            json!({"arrival": null, "charging": false, "phase": null, "plot": null}),
        );
        client.set_default(
            "get_cast_status",
            json!({"arrival": {"outcome": "arrived"}, "charging": false, "phase": null, "plot": null}),
        );

        let steps = parse_mission_str(
            r#"[{"do": "cast", "point": [1000000000.0, 0.0, 0.0], "refuel": false}]"#,
        )
        .unwrap();
        let report = run_mission(
            &mut client,
            &steps,
            &RunOptions {
                poll_interval: Duration::ZERO,
                ..RunOptions::default()
            },
        )
        .await
        .expect("cast must wait out cooldown and wait for arrival before returning");
        assert_eq!(report.steps[0].status, "ok");
        assert_eq!(
            client
                .history()
                .iter()
                .filter(|c| c.command == "get_cast_quote")
                .count(),
            3,
            "must re-quote after cooldown_s > 0 and before the commit"
        );
        assert_eq!(
            client
                .history()
                .iter()
                .filter(|c| c.command == "get_cast_status")
                .count(),
            4,
            "must not exit early on plotted=false/charging=false before arrival populates"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn long_go_home_splits_when_only_cast_plot_reports_scatter_break() {
        /// Models a client where `get_cast_quote` omits passage scatter break (`arrival = 1.0`,
        /// `fathom = 0.35 Gm`) while `cast_plot` computes real break probability by hop length
        /// (and optionally a mid-way blocking sphere).
        struct PlotBreakClient {
            pos: Vec3,
            plotted_to: Option<Vec3>,
            blocker: Option<(Vec3, f64)>,
            casts: Vec<Vec3>,
        }

        impl PlotBreakClient {
            fn plot_quote(&self, to: Vec3) -> Value {
                let d = norm(sub(to, self.pos));
                let hit_blocker = self.blocker.is_some_and(|(c, r)| {
                    let way = sub(to, self.pos);
                    let len_sq = dot(way, way);
                    if len_sq <= 1.0 {
                        return false;
                    }
                    let t = (dot(sub(c, self.pos), way) / len_sq).clamp(0.0, 1.0);
                    let closest = add(self.pos, scale(way, t));
                    norm(sub(closest, c)) < r
                });
                let (arrival, brk) = if hit_blocker {
                    (0.0, Some(1.0))
                } else if d > 150.0e9 {
                    (0.35, Some(0.65))
                } else if d > 85.0e9 {
                    (0.61, Some(0.39))
                } else {
                    (1.0, None)
                };
                json!({
                    "arrival": arrival,
                    "break_chance": brk,
                    "break_warning": brk.is_some_and(|b| b > 0.1),
                    "castable": true,
                    "cooldown_s": 0.0,
                    "distance": d,
                    "fuel_kg": 66.0,
                    "fuel_held_kg": 1100.0,
                    "fuel_short": false,
                    "heat_k": 0.1,
                    "heat_limit_k": 800.0,
                    "landing_spread": (d / 15.0e9).powi(2) * 1.8e8,
                    "limit": "charge",
                    "payload_kg": 3_000_000.0,
                    "reaches": {"charge": 3.0e17, "fathom": 348_000_000.0},
                    "temperature_k": 120.0,
                    "external_k": 55.0
                })
            }
        }

        impl GhostClient for PlotBreakClient {
            type Beside = MockClient;

            async fn beside(&self) -> Result<MockClient> {
                Ok(MockClient::new())
            }

            fn holds_lease(&self) -> bool {
                true
            }

            async fn try_claim(&mut self, _controller_id: &str, _ttl_seconds: u32) -> Result<Value> {
                Ok(json!({"claimed": true}))
            }

            async fn release(&mut self) -> Result<()> {
                Ok(())
            }

            async fn wait_event(&mut self, _names: &[&str], _timeout: Duration) -> Result<Option<Value>> {
                Ok(None)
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

            fn set_harmless(&self, _ids: std::collections::HashSet<String>) {}

            fn is_in_front(&self) -> Option<bool> {
                Some(true)
            }

            async fn call(&mut self, command: &str, args: Value) -> Result<Value> {
                match command {
                    "get_ship_state" => Ok(json!({
                        "in_space": true, "solar_system_id": 30000001, "position": self.pos,
                        "velocity": [0.0, 0.0, 0.0], "speed": 0.0, "ball_id": "100", "radius": 28.0
                    })),
                    "get_vitals" => Ok(json!({
                        "hull_hp": 5000.0, "hull_damage": 0.0,
                        "capacitor": 600.0, "capacitor_capacity": 600.0, "fuel": 1100.0,
                        "fuel_capacity": 1400.0
                    })),
                    "get_temperature" => Ok(json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0})),
                    "get_shell_status" => Ok(json!({"condition": "Nominal", "effects": []})),
                    "list_ships" => Ok(json!({"ships": []})),
                    "list_cargo" => Ok(json!({"items": [{"type_name": "Thermal Salve", "quantity": 6.0}]})),
                    "get_ship_stats" => Ok(json!({"mass": 3_000_000.0, "max_speed": 80.0, "agility": 1.0})),
                    "list_abilities" => Ok(json!({"ship_powered": true, "modules": [{"module_id": 10, "name": "Leap", "type_name": "Leap", "online": true, "available": true}]})),
                    "get_cast_quote" => {
                        let d = args["distance"].as_f64().unwrap_or(0.0);
                        Ok(json!({
                            "arrival": 1.0, "castable": true, "cooldown_s": 0.0, "distance": d,
                            "fuel_kg": 66.0, "fuel_held_kg": 1100.0, "fuel_short": false,
                            "heat_k": 0.1, "heat_limit_k": 800.0, "landing_spread": 2_000.0,
                            "limit": "charge", "reaches": {"charge": 3.0e17, "fathom": 348_000_000.0},
                            "temperature_k": 40.0, "external_k": 2.7
                        }))
                    }
                    "cast_plot" => {
                        let to = [
                            args["x"].as_f64().unwrap_or(0.0),
                            args["y"].as_f64().unwrap_or(0.0),
                            args["z"].as_f64().unwrap_or(0.0),
                        ];
                        self.plotted_to = Some(to);
                        let q = self.plot_quote(to);
                        let dir = normalize(sub(to, self.pos)).unwrap_or([1.0, 0.0, 0.0]);
                        Ok(json!({"plotted": true, "aligning": true, "plot": {"direction": dir, "circle_rad": 0.26, "quote": q}}))
                    }
                    "cast_abort" => {
                        self.plotted_to = None;
                        Ok(json!({"aborted": true}))
                    }
                    "get_cast_status" => {
                        if let Some(to) = self.plotted_to {
                            let q = self.plot_quote(to);
                            let dir = normalize(sub(to, self.pos)).unwrap_or([1.0, 0.0, 0.0]);
                            Ok(json!({"plotted": true, "charging": false, "plot": {"aligned": true, "off_rad": 0.0, "direction": dir, "quote": q}, "arrival": null}))
                        } else {
                            Ok(json!({"plotted": false, "charging": false, "plot": null, "arrival": {"outcome": "arrived", "off_m": 0.0}}))
                        }
                    }
                    "cast_commit" => {
                        let to = self.plotted_to.take().expect("commit without plot");
                        self.pos = to;
                        self.casts.push(to);
                        Ok(json!({"committed": true, "pending": false, "charge_s": 1.0}))
                    }
                    other => bail!("unexpected command {other}"),
                }
            }
        }

        // Case 1: 200 Gm open-space return where `get_cast_quote` says arrival=1.0 but `cast_plot`
        // breaks at >150 Gm (35%) and >85 Gm (61%), clearing at <=85 Gm -> splits into 4 clear legs.
        let home = [-80.0e9, 120.0e9, 20.0e9];
        let start = add(home, [-200.0e9, 0.0, 0.0]);
        let mut client = PlotBreakClient { pos: start, plotted_to: None, blocker: None, casts: Vec::new() };
        let opts = RunOptions { poll_interval: Duration::ZERO, exempt_from_bingo: true, ..RunOptions::default() };
        let out = execute_cast(&mut client, None, Some(home), None, false, 0.0, &opts)
            .await
            .expect("200 Gm return should split recursively into clear legs");
        assert!(norm(sub(client.pos, home)) < 1.0, "expected to land at home, landed at {:?}", client.pos);
        assert!(client.casts.len() >= 3 && client.casts.len() <= 4, "casts={:?}", client.casts);
        assert_eq!(out["split"], true);

        // Case 1b: same 200 Gm return with `exempt_from_bingo: false` and `going_home` derived
        // only from `overlay.fuel.home_point`; recursive leg1 must inherit `going_home`.
        let mut home_overlay = gmind_mission::overlay::LocalOverlay::default();
        home_overlay.fuel.home_system_id = Some(30000001);
        home_overlay.fuel.home_point = Some(home);
        let opts_overlay = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::by(home_overlay) };
        let mut client1b = PlotBreakClient { pos: start, plotted_to: None, blocker: None, casts: Vec::new() };
        let out1b = execute_cast(&mut client1b, None, Some(home), None, false, 0.0, &opts_overlay)
            .await
            .expect("overlay home_point return must propagate going_home into recursive leg1");
        assert!(norm(sub(client1b.pos, home)) < 1.0, "expected to land at home, landed at {:?}", client1b.pos);
        assert!(client1b.casts.len() >= 3 && client1b.casts.len() <= 4, "casts={:?}", client1b.casts);
        assert_eq!(out1b["split"], true);

        // Case 2: 120 Gm return blocked at the midpoint by a 20 Gm body -> perpendicular dogleg routes around it.
        let start2 = add(home, [-120.0e9, 0.0, 0.0]);
        let mid = add(home, [-60.0e9, 0.0, 0.0]);
        let mut client2 = PlotBreakClient { pos: start2, plotted_to: None, blocker: Some((mid, 20.0e9)), casts: Vec::new() };
        let out2 = execute_cast(&mut client2, None, Some(home), None, false, 0.0, &opts)
            .await
            .expect("mid-way blocker should be routed around via perpendicular dogleg");
        assert!(norm(sub(client2.pos, home)) < 1.0, "expected to land at home, landed at {:?}", client2.pos);
        assert_eq!(out2["dogleg"], true);
        assert_eq!(client2.casts.len(), 2, "expected 2-leg dogleg, got {:?}", client2.casts);

        // Case 3: diagnostic detail reports quote metrics and star proximity when line crosses near (0,0,0).
        let q = parse_cast_quote(&json!({
            "arrival": 0.35, "break_chance": 0.65, "castable": true, "distance": 187.0e9,
            "landing_spread": 29.0e9, "reaches": {"fathom": 350_000_000.0}
        })).unwrap();
        let detail = cast_block_detail([-50.0e9, 2.0e9, 0.0], Some([50.0e9, 2.0e9, 0.0]), Some(&q));
        assert!(detail.contains("arrival 35%") && detail.contains("break 65%") && detail.contains("line passes 2.0 Gm from star"), "{detail}");
    }

    #[tokio::test(start_paused = true)]
    async fn gate_cast_splits_and_doglegs_and_field_fit_onlines_offline_cast_torch() {
        struct GateCastClient {
            pos: Vec3,
            gate_pos: Vec3,
            blocker: Option<(Vec3, f64)>,
            plotted_to: Option<Vec3>,
            second_torch_online: bool,
            onlined_ids: Vec<u64>,
            casts: Vec<Vec3>,
            gate_landed: bool,
        }

        impl GateCastClient {
            fn target_of(&self, args: &Value) -> (Vec3, bool) {
                if args["target_id"].as_u64() == Some(60000001) {
                    (self.gate_pos, true)
                } else {
                    (
                        [
                            args["x"].as_f64().unwrap_or(0.0),
                            args["y"].as_f64().unwrap_or(0.0),
                            args["z"].as_f64().unwrap_or(0.0),
                        ],
                        false,
                    )
                }
            }

            fn quote_for(&self, to: Vec3) -> Value {
                if !self.second_torch_online {
                    return json!({
                        "arrival": 0.0,
                        "castable": false,
                        "cooldown_s": 0.0,
                        "distance": norm(sub(to, self.pos)),
                        "why_not": "Your ship does not fit inside its own field"
                    });
                }
                let d = norm(sub(to, self.pos));
                let hit_blocker = self.blocker.is_some_and(|(c, r)| {
                    let way = sub(to, self.pos);
                    let len_sq = dot(way, way);
                    if len_sq <= 1.0 {
                        return false;
                    }
                    let t = (dot(sub(c, self.pos), way) / len_sq).clamp(0.0, 1.0);
                    let closest = add(self.pos, scale(way, t));
                    norm(sub(closest, c)) < r
                });
                let (arrival, brk) = if hit_blocker {
                    (0.0, Some(1.0))
                } else if d > 150.0e9 {
                    (3.76e-5, Some(1.0 - 3.76e-5))
                } else if d > 85.0e9 {
                    (0.61, Some(0.39))
                } else {
                    (1.0, None)
                };
                json!({
                    "arrival": arrival,
                    "break_chance": brk,
                    "break_warning": brk.is_some_and(|b| b > 0.1),
                    "castable": true,
                    "cooldown_s": 0.0,
                    "distance": d,
                    "fuel_kg": 66.0,
                    "fuel_held_kg": 1100.0,
                    "fuel_short": false,
                    "heat_k": 0.1,
                    "heat_limit_k": 800.0,
                    "landing_spread": 2_000.0,
                    "limit": "charge",
                    "payload_kg": 3_000_000.0,
                    "reaches": {"charge": 3.0e17, "fathom": 348_000_000.0},
                    "temperature_k": 40.0,
                    "external_k": 2.7
                })
            }
        }

        impl GhostClient for GateCastClient {
            type Beside = MockClient;

            async fn beside(&self) -> Result<MockClient> {
                Ok(MockClient::new())
            }

            fn holds_lease(&self) -> bool {
                true
            }

            async fn try_claim(&mut self, _controller_id: &str, _ttl_seconds: u32) -> Result<Value> {
                Ok(json!({"claimed": true}))
            }

            async fn release(&mut self) -> Result<()> {
                Ok(())
            }

            async fn wait_event(&mut self, _names: &[&str], _timeout: Duration) -> Result<Option<Value>> {
                Ok(None)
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

            fn set_harmless(&self, _ids: std::collections::HashSet<String>) {}

            fn is_in_front(&self) -> Option<bool> {
                Some(true)
            }

            async fn call(&mut self, command: &str, args: Value) -> Result<Value> {
                match command {
                    "get_ship_state" => Ok(json!({
                        "in_space": true, "solar_system_id": 30000001, "position": self.pos,
                        "velocity": [0.0, 0.0, 0.0], "speed": 0.0, "ball_id": "100", "radius": 28.0
                    })),
                    "get_vitals" => Ok(json!({
                        "hull_hp": 5000.0, "hull_damage": 0.0,
                        "capacitor": 600.0, "capacitor_capacity": 600.0, "fuel": 1100.0,
                        "fuel_capacity": 1400.0, "power_output": 17.1, "power_load": 0.5
                    })),
                    "get_temperature" => Ok(json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0})),
                    "get_shell_status" => Ok(json!({"condition": "Nominal", "effects": []})),
                    "list_ships" => Ok(json!({"ships": []})),
                    "list_cargo" => Ok(json!({"items": [{"type_name": "Thermal Salve", "quantity": 6.0}]})),
                    "get_ship_stats" => Ok(json!({"mass": 3_000_000.0, "max_speed": 80.0, "agility": 1.0})),
                    "list_abilities" => Ok(json!({"ship_powered": true, "modules": [{"module_id": 10, "name": "Leap", "type_name": "Leap", "online": true, "available": true}]})),
                    "list_overview" => Ok(json!({"objects": [{"ball_id": "7001", "item_id": 60000001, "group_name": "Stargate", "name": "Stargate (SYS-B)", "distance": norm(sub(self.gate_pos, self.pos))}]})),
                    "list_landmarks" => Ok(json!({"landmarks": [{"kind": "Stargate", "item_id": 60000001, "name": "Stargate (SYS-B)", "position": self.gate_pos}]})),
                    "list_modules" => Ok(json!({"modules": [
                        {"module_id": 201, "type_name": "Torchlighter", "group_name": "Cast Controller", "online": true, "power_switch": true, "power_draw": 0.1},
                        {"module_id": 202, "type_name": "Cast Torch", "group_name": "Cast Torch", "online": true, "power_switch": true, "power_draw": 0.1},
                        {"module_id": 203, "type_name": "Cast Torch", "group_name": "Cast Torch", "online": self.second_torch_online, "power_switch": true, "power_draw": 0.1},
                        {"module_id": 204, "type_name": "Utility Sensor", "group_name": "Utility", "online": false, "power_switch": true, "power_draw": 0.1}
                    ]})),
                    "set_module_online" => {
                        let mid = args["module_id"].as_u64().unwrap();
                        assert_eq!(mid, 203, "must only online offline Cast Torch, never unrelated module {mid}");
                        self.second_torch_online = true;
                        self.onlined_ids.push(mid);
                        Ok(json!({"online": true}))
                    }
                    "get_cast_quote" => {
                        let (to, _) = self.target_of(&args);
                        Ok(self.quote_for(to))
                    }
                    "cast_plot" => {
                        let (to, _) = self.target_of(&args);
                        self.plotted_to = Some(to);
                        let q = self.quote_for(to);
                        let dir = normalize(sub(to, self.pos)).unwrap_or([1.0, 0.0, 0.0]);
                        Ok(json!({"plotted": true, "aligning": true, "plot": {"direction": dir, "circle_rad": 0.26, "quote": q}}))
                    }
                    "cast_abort" => {
                        self.plotted_to = None;
                        Ok(json!({"aborted": true}))
                    }
                    "get_cast_status" => {
                        if let Some(to) = self.plotted_to {
                            let q = self.quote_for(to);
                            let dir = normalize(sub(to, self.pos)).unwrap_or([1.0, 0.0, 0.0]);
                            Ok(json!({"plotted": true, "charging": false, "plot": {"aligned": true, "off_rad": 0.0, "direction": dir, "quote": q}, "arrival": null}))
                        } else {
                            Ok(json!({"plotted": false, "charging": false, "plot": null, "arrival": {"outcome": "arrived", "off_m": 0.0}}))
                        }
                    }
                    "cast_commit" => {
                        let to = self.plotted_to.take().expect("commit without plot");
                        self.pos = to;
                        self.casts.push(to);
                        if norm(sub(to, self.gate_pos)) < 1.0 {
                            self.gate_landed = true;
                        }
                        Ok(json!({"committed": true, "pending": false, "charge_s": 1.0}))
                    }
                    other => bail!("unexpected command {other}"),
                }
            }
        }

        let gate_pos = [-80.0e9, 120.0e9, 20.0e9];
        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };

        // Case 1: 200 Gm gate_to cast with arrival=3.76e-5 splits recursively into clear legs and lands at gate.
        let mut c1 = GateCastClient {
            pos: add(gate_pos, [-200.0e9, 0.0, 0.0]),
            gate_pos,
            blocker: None,
            plotted_to: None,
            second_torch_online: true,
            onlined_ids: Vec::new(),
            casts: Vec::new(),
            gate_landed: false,
        };
        let out1 = execute_cast(&mut c1, Some("SYS-B"), None, None, false, 0.0, &opts)
            .await
            .expect("200 Gm gate cast should split into clear legs");
        assert!(c1.gate_landed && c1.casts.len() >= 3 && c1.casts.len() <= 4, "casts={:?}", c1.casts);
        assert_eq!(out1["split"], true);

        // Case 2: 120 Gm gate_to cast blocked mid-way by a 20 Gm body doglegs around it and lands at gate.
        let mid = add(gate_pos, [-60.0e9, 0.0, 0.0]);
        let mut c2 = GateCastClient {
            pos: add(gate_pos, [-120.0e9, 0.0, 0.0]),
            gate_pos,
            blocker: Some((mid, 20.0e9)),
            plotted_to: None,
            second_torch_online: true,
            onlined_ids: Vec::new(),
            casts: Vec::new(),
            gate_landed: false,
        };
        let out2 = execute_cast(&mut c2, Some("SYS-B"), None, None, false, 0.0, &opts)
            .await
            .expect("mid-way blocked gate cast should dogleg around blocker");
        assert!(c2.gate_landed && c2.casts.len() == 2, "casts={:?}", c2.casts);
        assert_eq!(out2["dogleg"], true);

        // Case 3: field-fit refusal with offline Cast Torch brings only the offline Cast Torch online and succeeds.
        let mut c3 = GateCastClient {
            pos: add(gate_pos, [-50.0e9, 0.0, 0.0]),
            gate_pos,
            blocker: None,
            plotted_to: None,
            second_torch_online: false,
            onlined_ids: Vec::new(),
            casts: Vec::new(),
            gate_landed: false,
        };
        execute_cast(&mut c3, Some("SYS-B"), None, None, false, 0.0, &opts)
            .await
            .expect("offline Cast Torch should be brought online to resolve field-fit refusal");
        assert_eq!(c3.onlined_ids, vec![203]);
        assert!(c3.gate_landed);

        // Case 4: without ship scope, field-fit refusal does not touch modules and explains offline Cast Torch clearly.
        let mut c4 = GateCastClient {
            pos: add(gate_pos, [-50.0e9, 0.0, 0.0]),
            gate_pos,
            blocker: None,
            plotted_to: None,
            second_torch_online: false,
            onlined_ids: Vec::new(),
            casts: Vec::new(),
            gate_landed: false,
        };
        let nav_only = RunOptions {
            poll_interval: Duration::ZERO,
            allowed_scopes: vec!["observe".into(), "nav".into()],
            ..RunOptions::default()
        };
        let err = execute_cast(&mut c4, Some("SYS-B"), None, None, false, 0.0, &nav_only)
            .await
            .unwrap_err()
            .to_string();
        assert!(c4.onlined_ids.is_empty(), "must not online modules without ship scope");
        assert!(err.contains("1 of 3 cast emitter module(s) offline"), "{err}");
    }

    #[tokio::test]
    async fn why_not_now_uses_plotted_payload_kg_when_point_quote_omits_carried_ship() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        client.set_default(
            "get_ship_stats",
            json!({"sections": [{"stats": [{"label": "Mass", "value": 2_000_000.0}]}]}),
        );
        client.set_default(
            "list_ships",
            json!({"ships": [{"ball_id": "p-1", "npc": false, "pilot_name": "Partner", "distance": 15.0}]}),
        );
        // Unplotted point-hop quote returns only own ship mass (2,000,000 kg), while the active
        // plot status carries the weighed 2-ship payload (3,500,000 kg).
        client.set_default(
            "get_cast_quote",
            json!({"castable": true, "arrival": 1.0, "payload_kg": 2_000_000.0, "distance": 1.0e11}),
        );
        let status = json!({
            "charging": false,
            "plot": {
                "aligned": true,
                "quote": {"castable": true, "arrival": 1.0, "payload_kg": 3_500_000.0, "distance": 1.0e11}
            }
        });
        let opts = RunOptions {
            along: vec!["Partner".into()],
            ..RunOptions::default()
        };
        let why = why_not_now(
            &mut client,
            &json!({"target_id": 0, "x": 0.0, "y": 1.0e11, "z": 0.0, "distance": 1.0e11}),
            &status,
            None,
            "point",
            &opts,
        )
        .await;
        assert!(why.is_none(), "plotted payload_kg must satisfy along check: {why:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn blocked_carry_cast_doglegs_through_open_space_without_flying_aside() {
        const HERE: Vec3 = [60.0e9, 0.0, 0.0];
        const DEST: Vec3 = [82.0e9, 0.0, 0.0];
        let mut game = LeapGame::new(HERE, DEST, 40.0);
        game.ship.internal_k = 40.0;
        game.tribe = Some(vec!["Partner"]);
        game.players = vec![("Partner", add(HERE, [0.0, 20.0, 0.0]), [0.0; 3])];
        // Place a body directly on the initial cast line so the direct carry is blocked from HERE,
        // forcing go_round -> cast_to_cold_space (without fly_aside) -> second leg to DEST.
        game.cover = Some((add(HERE, [5_000.0, 0.0, 0.0]), 2_000.0));
        let opts = RunOptions {
            along: vec!["Partner".into()],
            ..RunOptions::default()
        };
        let out = execute_cast(&mut game, None, Some(DEST), None, false, 0.0, &opts)
            .await
            .expect("blocked carry cast must dogleg through open space carrying Partner");
        assert!(out["via"].is_array(), "expected open-space dogleg via: {out}");
        assert_eq!(out["legs"], json!(2), "{out}");
        assert!(game.flown_from.is_empty(), "carry must not fly_aside and leave partner behind");
        assert!(
            game.carried.contains(&"Partner"),
            "partner must be carried along on dogleg + final cast: {:?}",
            game.carried
        );
        assert!(norm(sub(game.position, DEST)) < 1_000.0);
    }

    #[tokio::test(start_paused = true)]
    async fn cast_skips_post_landing_refuel_when_cargo_fuel_is_reserved_for_can_put() {
        const HERE: Vec3 = [60.0e9, 0.0, 0.0];
        const DEST: Vec3 = [65.0e9, 0.0, 0.0];

        let mut game = LeapGame::new(HERE, DEST, 40.0);
        game.ship.internal_k = 40.0;
        game.fuel_kg = 1_766.0;
        game.mock.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 501, "type_name": "D-Fuel", "quantity": 740.0, "is_fuel": true}]}),
        );
        game.mock.set_default("refuel", json!({"loads": 1, "pending": false}));

        // 1. With reserved_cargo_fuel_kg = 700.0 and adequate bays (1,766 kg >> floor),
        //    execute_cast must issue zero refuel calls (no opportunistic post-landing top-up).
        let reserved_opts = RunOptions {
            reserved_cargo_fuel_kg: 700.0,
            ..RunOptions::default()
        };
        execute_cast(&mut game, None, Some(DEST), None, true, 0.0, &reserved_opts)
            .await
            .unwrap();
        let refuels = game.mock.history().iter().filter(|c| c.command == "refuel").count();
        assert_eq!(refuels, 0, "reserved cargo fuel must not be drained by post-landing top-up");

        // 2. Without reserved cargo fuel (0.0), normal post-landing top-up still runs.
        let mut normal = LeapGame::new(HERE, DEST, 40.0);
        normal.ship.internal_k = 40.0;
        normal.fuel_kg = 1_766.0;
        normal.mock.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 501, "type_name": "D-Fuel", "quantity": 740.0, "is_fuel": true}]}),
        );
        normal.mock.set_default("refuel", json!({"loads": 1, "pending": false}));
        execute_cast(&mut normal, None, Some(DEST), None, true, 0.0, &RunOptions::default())
            .await
            .unwrap();
        let normal_refuels = normal.mock.history().iter().filter(|c| c.command == "refuel").count();
        assert!(normal_refuels >= 1, "unreserved cast must still perform normal post-landing top-up");

        // 3. With reserved_cargo_fuel_kg > 0.0 and fuel_kg < floor_kg plus incompatible/empty
        //    cargo fuel, soft pre-cast refuel must not bail with "refuel loaded 0 kg": cast proceeds.
        let mut incompat = LeapGame::new(HERE, DEST, 40.0);
        incompat.ship.internal_k = 40.0;
        incompat.fuel_kg = 250.0;
        incompat.mock.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 502, "type_name": "C-Fuel", "quantity": 700.0, "is_fuel": true}]}),
        );
        incompat.mock.push_error(
            "refuel",
            GameError::new(-32000, "game_error", "other_fuel: Fuel Bay holds another fuel"),
        );
        execute_cast(&mut incompat, None, Some(DEST), None, true, 0.0, &reserved_opts)
            .await
            .expect("incompatible reserved cargo fuel must not fatally abort pre-cast refuel");

        // 4. With reserved_cargo_fuel_kg > 0.0 and fuel_kg slightly below floor_kg, pre-cast refuel
        //    caps the requested amount to the deficit (floor_kg - fuel_kg) instead of draining a
        //    full 700 kg delivery stack.
        let mut capped = LeapGame::new(HERE, DEST, 40.0);
        capped.ship.internal_k = 40.0;
        // LeapGame quotes cast_kg = 100 kg -> floor_kg = 2*100 + max(100, 200) = 400 kg.
        capped.fuel_kg = 350.0;
        capped.mock.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 503, "type_name": "D-Fuel", "quantity": 700.0, "is_fuel": true}]}),
        );
        capped.mock.push_reply("refuel", json!({"loads": 1, "pending": false}));
        // After the 1st load, next get_vitals sees 400 kg? LeapGame returns self.fuel_kg, so push
        // a single refuel and verify its amount argument is capped at 50 kg (400 - 350).
        capped.mock.push_error(
            "refuel",
            GameError::new(-32000, "game_error", "Fuel bays are already full"),
        );
        execute_cast(&mut capped, None, Some(DEST), None, true, 0.0, &reserved_opts)
            .await
            .unwrap();
        let first_refuel = capped
            .mock
            .history()
            .iter()
            .find(|c| c.command == "refuel")
            .expect("expected capped pre-cast refuel call");
        let requested_amount = first_refuel.arguments["amount"].as_u64();
        assert_eq!(
            requested_amount,
            Some(180),
            "expected deficit-capped refuel amount (floor 530 - bay 350 = 180 kg < 700 kg stack), got {first_refuel:?}"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn bingo_fuel_allows_homeward_gate_cast_while_blocking_outbound() {
        let mut atlas = ghost_world::Atlas::default();
        atlas.record_gate_link(30_000_003, Some("SYS-FAR"), 30_000_002, Some("SYS-MID"), 1_000);
        atlas.record_gate_link(30_000_002, Some("SYS-MID"), 30_000_001, Some("SYS-HOME"), 1_000);
        atlas.record_gate_link(30_000_003, Some("SYS-FAR"), 30_000_004, Some("SYS-DEEP"), 1_000);

        let mut overlay = gmind_mission::overlay::LocalOverlay::default();
        overlay.fuel.home_system_id = Some(30_000_001);
        overlay.fuel.home_system_name = Some("SYS-HOME".to_owned());
        overlay.fuel.bingo_enforce = Some(true);
        let opts = RunOptions {
            atlas: Some(atlas),
            overlay: std::sync::Arc::new(overlay),
            ..RunOptions::default()
        };

        let mut client = MockClient::new();
        client.set_default("list_known_systems", json!({"systems": []}));
        assert!(
            is_homeward_gate_cast(&mut client, 30_000_003, "SYS-MID", &opts).await,
            "first Stargate hop toward home must be treated as homeward"
        );
        assert!(
            is_homeward_gate_cast(&mut client, 30_000_002, "SYS-HOME", &opts).await,
            "direct Stargate hop into home system must be treated as homeward"
        );
        assert!(
            !is_homeward_gate_cast(&mut client, 30_000_003, "SYS-DEEP", &opts).await,
            "outbound Stargate hop away from home must still be checked by bingo floor"
        );
        assert!(
            !is_homeward_gate_cast(&mut client, 30_000_001, "SYS-MID", &opts).await,
            "leaving the home system is outbound"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn cast_refuses_destination_predicted_above_800k_by_atlas_even_when_quote_omits_external_k() {
        // Live get_cast_quote returns the ship's own `temperature_k` (60 K), not destination
        // external_k. With a calibrated atlas (frostline_m = 1e11, star at origin), casting to
        // [1.45e9, 0, 0] (1,245.7 K) or [5e9, 0, 0] with 4e9 m spread (worst-case 1,500 K)
        // must be refused before cast_plot.
        let mut atlas = ghost_world::Atlas::default();
        let sys = atlas.system_mut(100);
        sys.record_stars(&[[0.0, 0.0, 0.0]], 1_000);
        sys.frostline_m = Some(1.0e11);

        let mut client = MockClient::new();
        gmind_testgame::seed_safe_space(&mut client);
        client.set_default(
            "get_ship_state",
            json!({
                "in_space": true,
                "solar_system_id": 100,
                "ball_id": "self",
                "position": [1.0e11, 0.0, 0.0],
                "velocity": [0.0, 0.0, 0.0],
                "speed": 0.0
            }),
        );
        client.set_default("get_temperature", json!({"external": 15.0, "internal": 60.0, "overheat_at": 500.0}));
        client.set_default(
            "get_cast_quote",
            json!({
                "castable": true,
                "arrival": 1.0,
                "landing_spread": 4.0e9,
                "temperature_k": 60.0,
                "heat_k": 40.0,
                "heat_limit_k": 800.0,
                "fuel_kg": 150.0
            }),
        );
        client.set_default("list_cargo", json!({"items": []}));

        let opts = RunOptions {
            atlas: Some(atlas),
            ..RunOptions::default()
        };
        let err = execute_cast(
            &mut client,
            None,
            Some([5.0e9, 0.0, 0.0]),
            None,
            false,
            0.0,
            &opts,
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("extreme star heat"),
            "expected star-heat refusal from atlas worst_case_sunlit_k, got: {err}"
        );
        assert!(
            client.history().iter().all(|c| c.command != "cast_plot" && c.command != "cast_commit"),
            "must refuse hot cast before cast_plot"
        );
    }

    #[tokio::test]
    async fn star_target_id_cast_refused_by_arrival_heat_even_without_gate_or_same_system_checks() {
        // Replays the 4:57:34 scenario at [1.478e11, 0, 0] in 66.7 K sunlight (frostline 2.92e10 m),
        // invoking execute_cast with a raw target_id (bypassing BOTH resolve_stargate and the
        // same-system check) and NO star label in list_landmarks (bypassing the star-ID filter!).
        // cast_plot reports direction [-1, 0, 0] and distance 1.47377e11 m (landing 4.23e8 m from
        // the star at 1,246 K). Arrival heat ALONE must abort the plot and refuse before cast_commit.
        let mut client = MockClient::new();
        gmind_testgame::seed_safe_space(&mut client);
        client.set_default(
            "get_ship_state",
            json!({
                "in_space": true,
                "solar_system_id": 30000099,
                "ball_id": "self",
                "position": [1.478e11, 0.0, 0.0],
                "velocity": [0.0, 0.0, 0.0],
                "speed": 0.0
            }),
        );
        client.set_default(
            "get_temperature",
            json!({"external": 66.7, "internal": 60.0, "overheat_at": 500.0}),
        );
        // Intentionally omit the target from list_landmarks so only cast_plot direction+distance
        // reveals the 4.23e8 m star-adjacent landing point.
        client.set_default(
            "list_landmarks",
            json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}),
        );
        client.set_default(
            "get_cast_quote",
            json!({
                "castable": true,
                "arrival": 1.0,
                "distance": 1.47377e11,
                "landing_spread": 207_450_000.0,
                "temperature_k": 60.0,
                "heat_k": 40.0,
                "heat_limit_k": 800.0,
                "fuel_kg": 160.0
            }),
        );
        client.set_default(
            "cast_plot",
            json!({
                "plot": {
                    "aligned": true,
                    "direction": [-1.0, 0.0, 0.0],
                    "quote": {
                        "castable": true,
                        "arrival": 1.0,
                        "distance": 1.47377e11,
                        "landing_spread": 207_450_000.0
                    }
                }
            }),
        );
        client.set_default(
            "get_cast_status",
            json!({
                "arrival": null,
                "charging": false,
                "phase": null,
                "plot": {
                    "aligned": true,
                    "aligning": true,
                    "off_rad": 0.0001,
                    "direction": [-1.0, 0.0, 0.0],
                    "quote": {
                        "castable": true,
                        "arrival": 1.0,
                        "distance": 1.47377e11,
                        "landing_spread": 207_450_000.0
                    }
                }
            }),
        );
        client.set_default("list_cargo", json!({"items": []}));

        let opts = RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        };
        let err = execute_cast(&mut client, None, None, Some(40000999), false, 0.0, &opts)
            .await
            .expect_err("star-adjacent raw target_id must be refused by arrival heat before cast_commit")
            .to_string();
        assert!(err.contains("extreme star heat"), "got: {err}");
        assert!(
            client.history().iter().all(|c| c.command != "cast_commit"),
            "must never call cast_commit on extreme star heat"
        );
        assert!(
            client.history().iter().any(|c| c.command == "cast_abort"),
            "must call cast_abort after plotted arrival heat refusal"
        );

        // 2. From shade on visit 1 (no atlas frostline, external = 3 K), get_map_info celestial
        //    Local Temperature (73 K at 1.383e12 m -> frostline 3.28e11 m) calibrates frostline_m
        //    so a hot inner cast is refused while a cool outer-belt cast is allowed.
        let mut shaded = MockClient::new();
        gmind_testgame::seed_safe_space(&mut shaded);
        shaded.set_default(
            "get_ship_state",
            json!({
                "in_space": true,
                "solar_system_id": 30000100,
                "ball_id": "self",
                "position": [1.5e12, 0.0, 0.0],
                "velocity": [0.0, 0.0, 0.0],
                "speed": 0.0
            }),
        );
        shaded.set_default(
            "get_temperature",
            json!({"external": 3.0, "internal": 40.0, "overheat_at": 500.0}),
        );
        shaded.set_default(
            "list_landmarks",
            json!({
                "landmarks": [
                    {"kind": "Sun", "ball_id": "40000100", "item_id": 40000100, "name": "SYS-SHADE", "position": [0.0, 0.0, 0.0]},
                    {"kind": "planet", "ball_id": "40000200", "item_id": 40000200, "name": "Planet I", "position": [1.383e12, 0.0, 0.0]}
                ]
            }),
        );
        shaded.push_reply(
            "get_map_info",
            json!({
                "system_id": 30000100,
                "title": "SYS-SHADE",
                "celestials": [{"item_id": 40000200, "kind": "planet", "name": "Planet I"}]
            }),
        );
        shaded.push_reply(
            "get_map_info",
            json!({
                "title": "Planet I",
                "header": [{"label": "Local Temperature", "text": "73 K"}]
            }),
        );
        shaded.set_default(
            "get_cast_quote",
            json!({"castable": true, "arrival": 1.0, "landing_spread": 50_000.0, "temperature_k": 40.0}),
        );
        shaded.set_default("list_cargo", json!({"items": []}));
        let err_shaded = execute_cast(
            &mut shaded,
            None,
            Some([1.0e9, 0.0, 0.0]),
            None,
            false,
            0.0,
            &opts,
        )
        .await
        .expect_err("visit-1 shaded cast near star must be refused via get_map_info frostline")
        .to_string();
        assert!(err_shaded.contains("extreme star heat"), "got: {err_shaded}");

        // 3. When frostline cannot be determined at all (shade, no atlas, no get_map_info temp),
        //    an ordinary cast is refused as unknown arrival heat while an escape cast keeps its
        //    exception.
        let mut unknown = MockClient::new();
        gmind_testgame::seed_safe_space(&mut unknown);
        unknown.set_default(
            "get_ship_state",
            json!({
                "in_space": true,
                "solar_system_id": 30000101,
                "ball_id": "self",
                "position": [1.0e11, 0.0, 0.0],
                "velocity": [0.0, 0.0, 0.0],
                "speed": 0.0
            }),
        );
        unknown.set_default(
            "get_temperature",
            json!({"external": 3.0, "internal": 40.0, "overheat_at": 500.0}),
        );
        unknown.set_default("get_map_info", json!({}));
        unknown.set_default(
            "get_cast_quote",
            json!({"castable": true, "arrival": 1.0, "landing_spread": 50.0, "temperature_k": 40.0}),
        );
        unknown.set_default("list_cargo", json!({"items": []}));
        let err_unknown = execute_cast(
            &mut unknown,
            None,
            Some([2.0e11, 0.0, 0.0]),
            None,
            false,
            0.0,
            &opts,
        )
        .await
        .expect_err("ordinary cast with unknown arrival heat must be refused")
        .to_string();
        assert!(err_unknown.contains("arrival external temperature is unknown"), "got: {err_unknown}");
    }

    #[tokio::test(start_paused = true)]
    async fn ship_outside_field_unlinks_partial_cast_torch_link_or_reports_mismatch() {
        let emitters = json!({"modules": [
            {"module_id": 100, "type_name": "Torchlighter", "group_name": "Cast Controller", "online": true},
            {"module_id": 201, "type_name": "Cast Torch", "group_name": "Cast Torch", "online": true},
            {"module_id": 202, "type_name": "Cast Torch", "group_name": "Cast Torch", "online": true},
            {"module_id": 203, "type_name": "Cast Torch", "group_name": "Cast Torch", "online": true}
        ]});
        let partial_links = json!({"modules": [
            {"module_id": 100, "role": "source"},
            {"module_id": 201, "role": "linked"},
            {"module_id": 202, "role": "free"},
            {"module_id": 203, "role": "free"}
        ]});

        // 1. With "ship" scope permitted: unlinks the single partial Cast Torch link so all 3
        //    online Cast Torches participate and cast quote can be retried.
        let mut fixable = MockClient::new();
        fixable.set_default("list_modules", emitters.clone());
        fixable.set_default("list_module_links", partial_links.clone());
        fixable.set_default("unlink_modules", json!({"unlinked": true}));
        let opts_ship = RunOptions { allowed_scopes: vec!["observe".into(), "ship".into()], ..RunOptions::default() };
        let (retry, detail) = try_online_cast_emitters(&mut fixable, "test-cast", true, &opts_ship).await;
        assert!(retry, "expected retry=true after unlinking partial Cast Torch link, detail={detail}");
        let unlink = fixable
            .history()
            .iter()
            .find(|c| c.command == "unlink_modules")
            .expect("expected unlink_modules call");
        assert_eq!(unlink.arguments["source_id"], 100);
        assert_eq!(unlink.arguments["target_id"], 201);

        // 2. Without "ship" scope: does not mutate links and reports exact linked vs unlinked mismatch.
        let mut readonly = MockClient::new();
        readonly.set_default("list_modules", emitters);
        readonly.set_default("list_module_links", partial_links);
        let opts_ro = RunOptions { allowed_scopes: vec!["observe".into(), "fly".into()], ..RunOptions::default() };
        let (retry2, detail2) = try_online_cast_emitters(&mut readonly, "test-cast", true, &opts_ro).await;
        assert!(!retry2);
        assert!(
            detail2.contains("Torchlighter 100") && detail2.contains("201") && detail2.contains("202"),
            "expected explicit partial-link mismatch diagnostic, got: {detail2}"
        );
        assert!(readonly.history().iter().all(|c| c.command != "unlink_modules"));
    }

    #[tokio::test(start_paused = true)]
    async fn post_jump_295k_reading_uses_landmarks_or_map_info_and_still_refuses_hot_blind_arrival() {
        let gate_pos = [9.43e12, 0.0, 0.0];
        let cold_target = [2.08e12, 0.0, 0.0];
        let spread_m = 43_663_000.0;

        let make_mock = || {
            let mut m = MockClient::new();
            m.set_holds_lease(true);
            m.set_default(
                "get_ship_state",
                json!({
                    "in_space": true, "ball_id": "self-1", "solar_system_id": 501,
                    "position": gate_pos, "speed": 0.0, "max_speed": 80.0
                }),
            );
            // Game reports uninitialized 295.0 K immediately after a Stargate jump.
            m.set_default("get_temperature", json!({"external": 295.0, "internal": 134.0, "overheat_at": 500.0}));
            m.set_default("get_shell_status", json!({"shell_points": 0.0, "shell_points_cap": 100.0}));
            m.set_default("get_vitals", json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 800.0}));
            m.set_default("list_ships", json!({"ships": []}));
            m.set_default("list_nearby", json!({"objects": []}));
            m.set_default("list_cargo", json!({"items": []}));
            m.set_default("list_modules", json!({"modules": [
                {"module_id": 1, "type_name": "Leap", "online": true},
                {"module_id": 2, "type_name": "Leap Booster", "online": true},
                {"module_id": 3, "type_name": "Torchlighter", "online": true},
                {"module_id": 4, "type_name": "Cast Torch", "online": true}
            ]}));
            m.set_default("list_landmarks", json!({"landmarks": [
                {"kind": "Sun", "name": "Star", "item_id": 10, "position": [0.0, 0.0, 0.0]},
                {"kind": "Planet", "name": "Cold Rock", "item_id": 20, "position": [2.08e12, 0.0, 0.0]}
            ]}));
            m.set_default("get_map_info", json!({
                "celestials": [{"kind": "planet", "name": "Cold Rock", "item_id": 20}],
                "header": [{"label": "Local Temperature", "text": "24 K"}]
            }));
            m
        };

        // 1. With no atlas frostline and a 295.0 K post-jump reading: infer_frostline_from_reading
        //    must ignore 295.0 K so resolve_system_star_thermal falls through to get_map_info (24 K)
        //    and certify_cast accepts the 43,663 km spread cold arrival.
        let mut mock = make_mock();
        let thermal = gmind_mission::exec::gate::resolve_system_star_thermal(
            &mut mock,
            501,
            None,
            Some(gate_pos),
            295.0,
            true,
        )
        .await;
        let cold_k = thermal.worst_case_sunlit_k(cold_target, spread_m).expect("calibrated via get_map_info");
        assert!(cold_k < 30.0, "expected ~24 K from get_map_info (not 629 K from 295 K), got {cold_k}");
        let snap = read_safety_snapshot(&mut mock, &SafetyLimits::default()).await.unwrap();
        let dec = snap.certify_cast(Some(cold_target), spread_m, cold_k, true, 0, &[]);
        assert!(
            matches!(dec, ghost_world::safety_filter::SafetyDecision::Allow { .. }),
            "cold arrival after 295 K jump reading must be allowed, got {dec:?}"
        );

        // 2. With landmarks/atlas frostline = 52.7e9 m: arrival predicts ~24 K directly without
        //    even needing get_map_info, and certify_cast allows it.
        let mut atlas = ghost_world::atlas::Atlas::default();
        atlas.system_mut(501).record_stars(&[[0.0, 0.0, 0.0]], 1_000);
        atlas.system_mut(501).frostline_m = Some(52.7e9);
        let mut mock_atlas = make_mock();
        let thermal_atlas = gmind_mission::exec::gate::resolve_system_star_thermal(
            &mut mock_atlas,
            501,
            Some(&atlas),
            Some(gate_pos),
            295.0,
            true,
        )
        .await;
        let atlas_k = thermal_atlas.worst_case_sunlit_k(cold_target, spread_m).unwrap();
        assert!(atlas_k < 30.0, "expected ~24 K from atlas frostline, got {atlas_k}");
        let dec_atlas = snap.certify_cast(Some(cold_target), spread_m, atlas_k, true, 0, &[]);
        assert!(matches!(dec_atlas, ghost_world::safety_filter::SafetyDecision::Allow { .. }));

        // 3. A genuinely hot blind arrival (e.g. 629 K from a real star frostline) with 43,663 km
        //    spread must STILL be refused with blind-arrival cast cap shortfall.
        let dec_hot = snap.certify_cast(Some(cold_target), spread_m, 629.0, true, 0, &[]);
        assert!(
            matches!(dec_hot, ghost_world::safety_filter::SafetyDecision::RejectInfeasible { ref reason, .. } if reason.contains("blind-arrival cast cap shortfall")),
            "genuinely hot blind arrival must still be refused, got {dec_hot:?}"
        );
    }
}

mod duo_cast_tests {
    use gmind_mission::overlay::SharedCastPolicy;
    use gmind_mission::exec::cast::*;
    use gmind_mission::exec::nav::FLIGHTS_ASIDE;
    use gmind_mission::fuel::FuelHeadroom;
    use anyhow::{Result, bail};
    use ghost_world::safety_filter::WorldState;
    use ghost_world::shapes::{Vec3, dot, norm, normalize, scale, sub};
    use gmind_client::{GhostClient, MockClient};
    use gmind_mission::exec::ExecContext;
    use gmind_mission::exec::escape::Interrupted;
    use gmind_mission::exec::nav::NoWay;
    use gmind_mission::exec::duo_cast::ensure_shield_down;
    use gmind_mission::runner::RunOptions;
    use gmind_mission::safety::{SafetyLimits, SafetySnapshot, read_safety_snapshot};
    use gmind_mission::step::{MissionStep, Step};
    use serde_json::{Value, json};
    use std::sync::Arc;
    use std::time::Duration;
    use tokio::time::Instant;
    use gmind_mission::exec::duo_cast::*;
    use gmind_testgame::leap_game::{LeapGame, Shield};
    use gmind_mission::lint::{LintOptions, Severity, lint_mission};
    use gmind_mission::mission::parse_mission_doc_str;
    use gmind_mission::runner::run_steps;
    use gmind_mission::step::parse_mission_str;
    use ghost_world::shapes::add;

    #[tokio::test(start_paused = true)]
    async fn duo_cast_carry_closes_up_waits_for_payload_and_carries_partner() {
        const HERE: Vec3 = [500_000.0, 0.0, 0.0];
        const DEST: Vec3 = [500_000.0, 0.0, 5.0e10];
        let mut game = LeapGame::new(HERE, DEST, 0.0);
        game.tribe = Some(vec!["Partner"]);
        game.players = vec![("Partner", add(HERE, [800.0, 0.0, 0.0]), [0.0; 3])];
        game.weighs_after_s = 2.0;

        let step = json!([{"do": "duo_cast", "role": "carry", "partner": "Partner", "point": DEST}]).to_string();
        let report = run_steps(&mut game, &parse_mission_str(&step).unwrap(), &RunOptions::default())
            .await
            .unwrap();
        let detail = &report.steps[0].detail;
        assert_eq!(detail["role"], "carry");
        assert_eq!(detail["carried"], true, "{detail}");
        assert_eq!(detail["partner_present"], true);
        assert_eq!(game.casts.len(), 1);
        assert_eq!(game.carried, vec!["Partner"]);
    }

    #[tokio::test(start_paused = true)]
    async fn duo_cast_carry_waits_for_partner_catchup_when_left_behind() {
        const HERE: Vec3 = [500_000.0, 0.0, 0.0];
        const DEST: Vec3 = [500_000.0, 0.0, 5.0e10];
        let mut game = LeapGame::new(HERE, DEST, 0.0);
        game.tribe = Some(vec!["Partner"]);
        game.players = vec![("Partner", add(HERE, [30.0, 0.0, 0.0]), [0.0; 3])];
        // Partner drifts out during cast formation so it stays behind, then casts after at t=60 s.
        game.later = vec![
            (20.0, |game| game.players[0].1[1] += 1_000.0),
            (60.0, |game| {
                game.players[0].1 = add(game.position, [4_000.0, 0.0, 0.0]);
            }),
        ];

        let step = json!([{"do": "duo_cast", "role": "carry", "partner": "Partner", "point": DEST}]).to_string();
        let report = run_steps(&mut game, &parse_mission_str(&step).unwrap(), &RunOptions::default())
            .await
            .unwrap();
        let detail = &report.steps[0].detail;
        assert_eq!(detail["role"], "carry");
        assert_eq!(detail["carried"], false);
        assert_eq!(detail["partner_caught_up"], true);
        assert_eq!(detail["partner_present"], true);
        assert_eq!(game.casts.len(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn duo_cast_ride_checks_shield_closes_up_rides_along_and_casts_after_if_left_behind() {
        const HERE: Vec3 = [500_000.0, 0.0, 0.0];
        const DEST: Vec3 = [500_000.0, 0.0, 5.0e10];
        let step_json = json!([{"do": "duo_cast", "role": "ride", "partner": "Carrier", "point": DEST}]).to_string();
        let steps = parse_mission_str(&step_json).unwrap();

        // 1. Shield up on passenger is refused fast before closing up.
        let mut shielded = LeapGame::new(HERE, DEST, 0.0);
        shielded.shield = Some(Shield::up());
        shielded.players = vec![("Carrier", add(HERE, [500.0, 0.0, 0.0]), [0.0; 3])];
        let err = run_steps(&mut shielded, &steps, &RunOptions::default()).await.unwrap_err();
        assert!(err.to_string().contains("held_still"), "{err:#}");
        assert_eq!(shielded.flown_from.len(), 0);

        // 2. Shield down: closes up to Carrier and rides along when Carrier casts both to DEST.
        let mut carried = LeapGame::new(HERE, DEST, 0.0);
        carried.shield = Some(Shield::down());
        carried.tribe = Some(vec!["Carrier"]);
        carried.players = vec![("Carrier", add(HERE, [1_200.0, 0.0, 0.0]), [0.0; 3])];
        carried.later = vec![(50.0, |game| {
            game.position = DEST;
            game.players[0].1 = add(DEST, [35.0, 0.0, 0.0]);
            game.landed_s = game.time_s;
        })];
        let report = run_steps(&mut carried, &steps, &RunOptions::default()).await.unwrap();
        let detail = &report.steps[0].detail;
        assert_eq!(detail["role"], "ride");
        assert_eq!(detail["carried"], true, "{detail}");
        assert_eq!(detail["cast_after"], false);
        assert_eq!(detail["partner_present"], true);
        assert!(detail["post_carry_cooldown_s"].is_number(), "{detail}");
        assert_eq!(carried.casts.len(), 0, "carried ship should not burn a solo cast");

        // 3. Left behind when Carrier disappears from list_ships -> casts after at once.
        let mut left = LeapGame::new(HERE, DEST, 0.0);
        left.shield = Some(Shield::down());
        left.tribe = Some(vec!["Carrier"]);
        left.players = vec![("Carrier", add(HERE, [30.0, 0.0, 0.0]), [0.0; 3])];
        left.later = vec![(4.0, |game| game.players.clear())];
        let report = run_steps(&mut left, &steps, &RunOptions::default()).await.unwrap();
        let detail = &report.steps[0].detail;
        assert_eq!(detail["role"], "ride");
        assert_eq!(detail["carried"], false);
        assert_eq!(detail["cast_after"], true);
        assert_eq!(left.casts.len(), 1, "left-behind passenger must cast after at once");
    }

    #[test]
    fn duo_cast_json_round_trips_and_passes_strict_lint() {
        let src = r#"{
            "name": "Duo Hop",
            "steps": [
                {"do": "duo_cast", "role": "carry", "partner": "Wingman", "point": [100000.0, 0.0, 0.0], "refuel": true, "gap_m": 30.0, "wait_s": 120},
                {"do": "duo_cast", "role": "ride", "partner": "Lead", "gate_to": "SYS-B"}
            ]
        }"#;
        let doc = parse_mission_doc_str(src).unwrap();
        let report = lint_mission(&doc, LintOptions { strict: true });
        assert!(
            report.diagnostics.iter().all(|d| d.severity != Severity::Error),
            "{:?}",
            report.diagnostics
        );
        let round = parse_mission_doc_str(&serde_json::to_string(&doc).unwrap()).unwrap();
        assert_eq!(doc.steps, round.steps);
    }

    #[tokio::test(start_paused = true)]
    async fn duo_cast_ride_handles_two_leg_midpoint_short_hop_and_unclosed_blip() {
        const HERE: Vec3 = [500_000.0, 0.0, 0.0];
        const MID: Vec3 = [500_000.0, 0.0, 2.5e10];
        const DEST: Vec3 = [500_000.0, 0.0, 5.0e10];

        // 1. Two-leg carry (midpoint at t=4s, final DEST at t=14s): passenger stays in ride loop across MID.
        let step_json = json!([{"do": "duo_cast", "role": "ride", "partner": "Carrier", "point": DEST}]).to_string();
        let steps = parse_mission_str(&step_json).unwrap();
        let mut two_leg = LeapGame::new(HERE, DEST, 0.0);
        two_leg.tribe = Some(vec!["Carrier"]);
        two_leg.players = vec![("Carrier", add(HERE, [30.0, 0.0, 0.0]), [0.0; 3])];
        two_leg.later = vec![
            (4.0, |game| {
                game.position = MID;
                game.players[0].1 = add(MID, [30.0, 0.0, 0.0]);
                game.landed_s = game.time_s;
            }),
            (14.0, |game| {
                game.position = DEST;
                game.players[0].1 = add(DEST, [30.0, 0.0, 0.0]);
                game.landed_s = game.time_s;
            }),
        ];
        let report = run_steps(&mut two_leg, &steps, &RunOptions::default()).await.unwrap();
        let detail = &report.steps[0].detail;
        assert_eq!(detail["carried"], true, "{detail}");
        assert!(norm(sub(two_leg.position, DEST)) < 1_000.0, "must wait through midpoint until DEST");
        assert_eq!(two_leg.casts.len(), 0);

        // 2. Short carry hop (40 km < 100 km): detected by SHORT_CARRY_JUMP_M without waiting for wait_s.
        const SHORT_DEST: Vec3 = [500_000.0, 40_000.0, 0.0];
        let short_json =
            json!([{"do": "duo_cast", "role": "ride", "partner": "Carrier", "point": SHORT_DEST}]).to_string();
        let short_steps = parse_mission_str(&short_json).unwrap();
        let mut short_hop = LeapGame::new(HERE, SHORT_DEST, 0.0);
        short_hop.tribe = Some(vec!["Carrier"]);
        short_hop.players = vec![("Carrier", add(HERE, [30.0, 0.0, 0.0]), [0.0; 3])];
        short_hop.later = vec![(4.0, |game| {
            game.position = add(SHORT_DEST, [2_500.0, 0.0, 0.0]);
            game.players[0].1 = add(SHORT_DEST, [2_530.0, 0.0, 0.0]);
            game.landed_s = game.time_s;
        })];
        let report = run_steps(&mut short_hop, &short_steps, &RunOptions::default()).await.unwrap();
        let detail = &report.steps[0].detail;
        assert_eq!(detail["carried"], true, "{detail}");
        assert_eq!(short_hop.casts.len(), 0);

        // 3. Unshielded ship with max_speed == 0.0 does not stall 15 s in ensure_shield_down.
        let mut unshielded = gmind_client::MockClient::new();
        unshielded.set_default("list_abilities", json!({"modules": []}));
        unshielded.set_default("get_ship_state", json!({"max_speed": 0.0}));
        let opts = RunOptions::default();
        let mut ctx = ExecContext::new(0.0, &opts);
        let started = Instant::now();
        ensure_shield_down(&mut unshielded, "ride", &mut ctx).await.unwrap();
        assert!(started.elapsed() < Duration::from_secs(1), "unshielded ship must not stall");
    }

    #[tokio::test(start_paused = true)]
    async fn duo_cast_ride_holds_station_while_carrier_closes_in() {
        const HERE: Vec3 = [500_000.0, 0.0, 0.0];
        const DEST: Vec3 = [500_000.0, 0.0, 5.0e10];
        let step_json =
            json!([{"do": "duo_cast", "role": "ride", "partner": "Carrier", "point": DEST}]).to_string();
        let steps = parse_mission_str(&step_json).unwrap();

        let mut game = LeapGame::new(HERE, DEST, 0.0);
        game.shield = Some(Shield::down());
        game.tribe = Some(vec!["Carrier"]);
        // Carrier starts 2 km away and flies in steadily at 150 m/s until arriving at t=14s, then casts both at t=18s.
        game.players = vec![("Carrier", add(HERE, [2_000.0, 0.0, 0.0]), [-150.0, 0.0, 0.0])];
        game.later = vec![
            (13.0, |game| {
                game.players[0].1 = add(game.position, [30.0, 0.0, 0.0]);
                game.players[0].2 = [0.0; 3];
            }),
            (18.0, |game| {
                game.position = DEST;
                game.players[0].1 = add(DEST, [30.0, 0.0, 0.0]);
                game.landed_s = game.time_s;
            }),
        ];

        let report = run_steps(&mut game, &steps, &RunOptions::default()).await.unwrap();
        let detail = &report.steps[0].detail;
        assert_eq!(detail["carried"], true, "{detail}");
        assert_eq!(game.flown_from.len(), 0, "rider must not fly toward a closing carrier");
        assert_eq!(game.engaged.len(), 0, "rider must not Leap while carrier closes in");
    }

    #[tokio::test(start_paused = true)]
    async fn duo_cast_carry_tracks_and_hugs_moving_partner() {
        const HERE: Vec3 = [500_000.0, 0.0, 0.0];
        const DEST: Vec3 = [500_000.0, 0.0, 5.0e10];
        let step_json =
            json!([{"do": "duo_cast", "role": "carry", "partner": "Partner", "point": DEST}]).to_string();
        let steps = parse_mission_str(&step_json).unwrap();

        let mut game = LeapGame::new(HERE, DEST, 0.0);
        game.tribe = Some(vec!["Partner"]);
        // Partner drifts laterally at 18 m/s for 20 s from 1.2 km out, then settles at rest to be carried.
        game.players = vec![("Partner", add(HERE, [1_200.0, 200.0, 0.0]), [0.0, 18.0, 0.0])];
        game.later = vec![(20.0, |game| {
            game.players[0].2 = [0.0; 3];
        })];

        let report = run_steps(&mut game, &steps, &RunOptions::default()).await.unwrap();
        let detail = &report.steps[0].detail;
        assert_eq!(detail["role"], "carry");
        assert_eq!(detail["carried"], true, "{detail}");
        assert_eq!(game.carried, vec!["Partner"]);
        assert_eq!(game.casts.len(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn duo_cast_ride_without_cast_drive_holds_still_and_times_out_without_casting() {
        const HERE: Vec3 = [500_000.0, 0.0, 0.0];
        const DEST: Vec3 = [500_000.0, 0.0, 5.0e10];
        let step_json =
            json!([{"do": "duo_cast", "role": "ride", "partner": "Carrier", "point": DEST, "wait_s": 12}])
                .to_string();
        let steps = parse_mission_str(&step_json).unwrap();

        let mut game = LeapGame::new(HERE, DEST, 0.0);
        game.no_cast_drive = true;
        game.tribe = Some(vec!["Carrier"]);
        // Carrier starts beside us, then leaves at t=4s; without a Cast Vector Controller the
        // rider must hold still until wait_s=12s rather than breaking early to cast after.
        game.players = vec![("Carrier", add(HERE, [30.0, 0.0, 0.0]), [0.0; 3])];
        game.later = vec![(4.0, |game| game.players.clear())];

        let started = Instant::now();
        let err = run_steps(&mut game, &steps, &RunOptions::default()).await.unwrap_err();
        assert!(started.elapsed() >= Duration::from_secs(12), "must wait full wait_s before timing out: {err:#}");
        assert!(err.to_string().contains("timed out"), "{err:#}");
        assert!(err.to_string().contains("Cast Vector Controller"), "{err:#}");
        assert_eq!(game.plots.len(), 0, "must never attempt cast_plot without a Cast Vector Controller");
        assert_eq!(game.casts.len(), 0, "must never attempt cast_commit without a Cast Vector Controller");
    }

    #[tokio::test(start_paused = true)]
    async fn duo_cast_ride_gate_to_stays_through_cold_space_dogleg() {
        const HERE: Vec3 = [6.0e10, 0.0, 0.0];
        const COLD: Vec3 = [6.0e10, 1.5e11, 0.0];
        const GATE: Vec3 = [-6.0e10, 0.0, 0.0];
        let gate_land: Vec3 = add(GATE, [20_000.0, 0.0, 0.0]);
        let step_json =
            json!([{"do": "duo_cast", "role": "ride", "partner": "Carrier", "gate_to": "SYS-B"}]).to_string();
        let steps = parse_mission_str(&step_json).unwrap();

        let mut game = LeapGame::new(HERE, gate_land, 0.0);
        game.gate = Some((GATE, 18_200.0));
        game.tribe = Some(vec!["Carrier"]);
        game.players = vec![("Carrier", add(HERE, [30.0, 0.0, 0.0]), [0.0; 3])];
        // Leg 1 at t=4s: carrier doglegs both ships to cold space (far from GATE).
        // Leg 2 at t=14s: carrier casts both ships to gate_land (20 km from gate centre, outside 18.2 km radius).
        game.later = vec![
            (4.0, |game| {
                game.position = COLD;
                game.players[0].1 = add(COLD, [30.0, 0.0, 0.0]);
                game.landed_s = game.time_s;
            }),
            (14.0, |game| {
                let land = add(GATE, [20_000.0, 0.0, 0.0]);
                game.position = land;
                game.players[0].1 = add(land, [30.0, 0.0, 0.0]);
                game.landed_s = game.time_s;
            }),
        ];
        let report = run_steps(&mut game, &steps, &RunOptions::default()).await.unwrap();
        let detail = &report.steps[0].detail;
        assert_eq!(detail["carried"], true, "{detail}");
        assert!(
            norm(sub(game.position, gate_land)) < 1_000.0,
            "rider must wait through cold-space dogleg until landing at GATE, ended at {:?}",
            game.position
        );
        assert_eq!(game.casts.len(), 0);
    }

    fn intent(ship: &str, depart_at_ms: u64, mass_t: f64, solo_cast_kg: f64, total_fuel_kg: f64, bingo_floor_kg: f64) -> CastIntent {
        CastIntent {
            ship: ship.to_owned(),
            solar_system_id: 30001,
            next_system_id: 30002,
            depart_at_ms,
            mass_t,
            solo_cast_kg,
            headroom: FuelHeadroom {
                bay_fuel_kg: total_fuel_kg,
                cargo_dfuel_kg: 0.0,
                producible_dfuel_kg: 0.0,
                total_fuel_kg,
                return_casts: 1,
                per_cast_kg: solo_cast_kg,
                trip_home_kg: bingo_floor_kg * 0.5,
                escape_reserve_kg: bingo_floor_kg * 0.5,
                bingo_floor_kg,
                ..FuelHeadroom::default()
            },
            in_combat_or_escape: false,
            cloaked: false,
            shielded: false,
            aborted: false,
        }
    }

    #[test]
    fn shared_cast_enforces_economic_gate_bingo_rotation_and_rider_fallback() {
        let mut policy = SharedCastPolicy {
            enabled: true,
            departure_window_s: 60,
            max_wait_s: 90,
            min_fuel_saved_kg: 50.0,
            max_detour_hops: 0,
        };

        // 1. Economic gate: carrier carries 2 ships (combined 400 t -> carrier_cast_kg = 200 kg vs 220 kg solo sum = 20 kg saved < 50 kg).
        let a_low_save = intent("Alpha", 10_000, 200.0, 100.0, 1_000.0, 300.0);
        let b_low_save = intent("Beta", 20_000, 200.0, 120.0, 1_000.0, 300.0);
        assert!(plan_shared_cast(&[a_low_save.clone(), b_low_save.clone()], &policy, "next").is_none());

        // With higher solo cost on Beta (200 kg -> 300 kg solo sum vs 200 kg carrier = 100 kg saved >= 50 kg), plan forms.
        let mut b_good = b_low_save;
        b_good.solo_cast_kg = 200.0;
        let plan = plan_shared_cast(&[a_low_save.clone(), b_good.clone()], &policy, "next").unwrap();
        assert_eq!(plan.carrier, "Alpha");
        assert_eq!(plan.riders, vec!["Beta".to_owned()]);
        assert!(plan.estimated_fuel_saved_kg >= 50.0);

        // 2. Combined-mass carrier bingo-fuel refusal: Alpha passes solo (450 - 100 = 350 >= 300),
        //    but fails combined-mass cast (450 - 200 = 250 < 300), so Beta must not pick Alpha and
        //    when Beta is shielded, no carrier is eligible.
        let mut a_tight = a_low_save;
        a_tight.headroom.total_fuel_kg = 450.0;
        a_tight.headroom.bay_fuel_kg = 450.0;
        let mut b_shielded = b_good.clone();
        b_shielded.shielded = true;
        assert!(plan_shared_cast(&[a_tight, b_shielded], &policy, "next").is_none());

        // 3. 2-hop carrier rotation: Hop 1 picks Alpha (higher fuel margin: 1200 vs 900);
        //    after deducting hop 1 carrier fuel (400 kg) from Alpha (now 800 vs 900), Hop 2 rotates to Beta.
        let mut hop1_a = intent("Alpha", 10_000, 200.0, 150.0, 1_200.0, 300.0);
        let hop1_b = intent("Beta", 25_000, 200.0, 220.0, 900.0, 300.0);
        let p1 = plan_shared_cast(&[hop1_a.clone(), hop1_b.clone()], &policy, "hop1").unwrap();
        assert_eq!(p1.carrier, "Alpha");
        hop1_a.headroom.total_fuel_kg -= p1.carrier_cast_kg;
        hop1_a.headroom.bay_fuel_kg = hop1_a.headroom.total_fuel_kg;
        // On hop 2 both have same efficiency (100 kg solo each on 200 t + 100 t rider = 150 kg vs 220 kg).
        let hop2_a = intent("Alpha", 80_000, 100.0, 110.0, hop1_a.headroom.total_fuel_kg, 300.0);
        let hop2_b = intent("Beta", 90_000, 200.0, 110.0, hop1_b.headroom.total_fuel_kg, 300.0);
        let p2 = plan_shared_cast(&[hop2_a, hop2_b], &policy, "hop2").unwrap();
        assert_eq!(p2.carrier, "Beta");

        // 4. Rider solo fallback on carrier abort, combat/escape, or max_wait_s timeout.
        let mut carrier = intent("Alpha", 10_000, 200.0, 100.0, 1_000.0, 300.0);
        assert_eq!(
            resolve_rider_action(Some(&carrier), 30, &policy),
            RiderAction::RideWith { carrier: "Alpha".to_owned() }
        );
        assert!(matches!(
            resolve_rider_action(Some(&carrier), 90, &policy),
            RiderAction::SoloFallback { .. }
        ));
        carrier.aborted = true;
        assert!(matches!(
            resolve_rider_action(Some(&carrier), 10, &policy),
            RiderAction::SoloFallback { .. }
        ));
        carrier.aborted = false;
        carrier.in_combat_or_escape = true;
        assert!(matches!(
            resolve_rider_action(Some(&carrier), 10, &policy),
            RiderAction::SoloFallback { .. }
        ));
        policy.enabled = false;
        assert!(plan_shared_cast(&[b_good], &policy, "next").is_none());
    }
}

mod laid_cast_tests {
    use gmind_mission::daemon::LIGHT_SECOND_M;
    use ghost_world::cast::laid_cast_chance;
    use gmind_mission::exec::cast::*;
    use gmind_mission::exec::nav::FLIGHTS_ASIDE;
    use anyhow::{Result, bail};
    use ghost_world::safety_filter::WorldState;
    use ghost_world::shapes::{Vec3, dot, norm, normalize, sub};
    use gmind_client::{GhostClient, MockClient};
    use gmind_mission::exec::ExecContext;
    use gmind_mission::exec::escape::Interrupted;
    use gmind_mission::exec::nav::NoWay;
    use gmind_mission::exec::duo_cast::ensure_shield_down;
    use gmind_mission::runner::RunOptions;
    use gmind_mission::safety::{SafetyLimits, SafetySnapshot, read_safety_snapshot};
    use gmind_mission::step::{MissionStep, Step};
    use serde_json::{Value, json};
    use tokio::time::Instant;
    use gmind_mission::exec::laid_cast::*;
    use gmind_testgame::leap_game::{BEYOND, LeapGame, SYS_A, SYS_B};
    use gmind_mission::overlay::AvoidZone;
    use gmind_mission::exec::cast::CAUGHT_BY_OTHERS;
    use gmind_mission::runner::run_mission;
    use gmind_mission::step::parse_mission_str;
    use ghost_world::shapes::{add, scale};
    use std::sync::Arc;
    use std::time::Duration;

    const HERE: Vec3 = [2.0e12, 0.0, 0.0];
    /// Beyond the edge of SYS-A, which is 6.0e12 m from its star.
    const FAR_OUT: Vec3 = [1.0e14, 0.0, 0.0];

    fn options() -> RunOptions {
        RunOptions { poll_interval: Duration::from_secs(1), ..RunOptions::default() }
    }

    /// A ship at rest with six Torches in the hold.
    fn ship() -> LeapGame {
        let mut game = LeapGame::new(HERE, [0.0; 3], 0.0);
        game.laid.torches = 6;
        game
    }

    /// The same ship where a jump leaves it, with the Stargate between it and SYS-B.
    fn beside_a_gate() -> LeapGame {
        let mut game = ship();
        game.gate = Some((add(HERE, [-31_000.0, 0.0, 0.0]), 18_200.0));
        game.laid.star = [-1.0, 0.0, 0.0];
        game
    }

    async fn cast(
        game: &mut LeapGame,
        to: (Option<&str>, Option<Vec3>),
        along: &[&str],
        options: &RunOptions,
    ) -> Result<Value> {
        let along: Vec<String> = along.iter().map(|name| (*name).to_owned()).collect();
        execute_laid_cast(game, to.0, to.1, None, &along, false, None, &mut ExecContext::new(0.0, options)).await
    }

    const NEXT: (Option<&str>, Option<Vec3>) = (Some("SYS-B"), None);

    #[tokio::test(start_paused = true)]
    async fn a_laid_cast_ends_when_the_ship_is_in_the_other_system() {
        let mut game = ship();
        game.laid.settled_s = 40.0;
        // What the cast before this one left behind.
        (game.outcome, game.phase) = (Some("broke"), Some("stopped"));
        let done = cast(&mut game, NEXT, &[], &options()).await.unwrap();
        assert_eq!((&done["destination"], &done["torches_left"]), (&json!("SYS-B"), &json!(3.0)));
        let [(laid_s, _, None)] = game.laid.laid[..] else {
            panic!("laid {:?}", game.laid.laid);
        };
        assert!((40.0..41.5).contains(&laid_s), "laid at {laid_s:.1} s");
        assert_eq!(game.jump_stage(), 4);
        assert!(game.time_s - laid_s < 40.0, "took {:.1} s", game.time_s - laid_s);
        assert_eq!((game.fuel_kg, game.casts.len()), (900.0, 0));

        let again = cast(&mut game, NEXT, &[], &options()).await.unwrap();
        assert_eq!((&again["already_there"], game.laid.laid.len()), (&json!(true), 1));

        // Back through a gate, the ship has to be cast there anew.
        game.jumped_s = None;
        let back_s = game.time_s;
        cast(&mut game, NEXT, &[], &options()).await.unwrap();
        assert_eq!((game.laid.laid.len(), game.jump_stage()), (2, 4));
        let after_s = game.laid.laid[1].0 - back_s;
        assert!(after_s < 40.0, "laid again after {after_s:.1} s");
    }

    #[tokio::test(start_paused = true)]
    async fn a_laid_cast_is_broken_off_when_the_ship_gets_away_from_players_sooner_by_leap() {
        // The lay takes the whole charge. The ship is gone 19.8 s after the start, or some 10 s after it can Leap.
        for (charged_s, lands) in [(60.0, true), (10.0, true), (6.0, false)] {
            let mut game = ship();
            let players = |game: &mut LeapGame| {
                let here = (add(HERE, [0.0, 2_000.0, 0.0]), [10.0, 0.0, 0.0]);
                game.players = ["First", "Second", "Third", "Fourth"].map(|name| (name, here.0, here.1)).into();
            };
            game.later = vec![(5.0, players), (charged_s, |game| game.capacitor_mj = 100.0)];
            let ended = cast(&mut game, NEXT, &[], &options()).await;
            assert_eq!((ended.is_ok(), game.aborts), (lands, usize::from(!lands)), "{ended:?}");
            assert!(lands || (charged_s..charged_s + 2.5).contains(&game.time_s), "after {:.1} s", game.time_s);
            assert!(game.unread_s < 2.5, "{:.1} s without a look", game.unread_s);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_cast_to_a_star_is_refused_before_a_torch_is_gone() {
        type Change = fn(&mut LeapGame, &mut RunOptions);
        let from_home: Change = |_, options| {
            let fuel = &mut Arc::make_mut(&mut options.overlay).fuel;
            (fuel.home_system_id, fuel.per_cast_fuel_kg) = (Some(30_000_001), Some(170.0));
        };
        let refused: [(&str, Option<f64>, Change); 8] = [
            ("takes 3 Cast Torches, and the hold has 2", None, |game, _| game.laid.torches = 2),
            // A size that the quoted scatter alone would hit with a chance of 97%.
            ("is 19%", Some(0.95), |game, _| game.laid.sizes[1] = "8,000 LS"),
            ("is 0%", Some(0.95), |game, _| game.laid.scatter_m = 4.4e17),
            ("neither by Stargates nor with the 0 Torches left", None, |game, _| {
                (game.laid.torches, game.laid.by_gates, game.laid.sizes[0]) = (3, false, "50,000 LS");
            }),
            ("nor with the 3 Torches left, which take 3 and hit this system with a chance of 19%", None, |game, _| {
                game.laid.by_gates = false;
            }),
            ("below bingo floor 880 kg", None, from_home),
            ("Barge is 44 m away and might come along", None, |game, _| game.laid.hulls = vec![("Barge", 44.0)]),
            ("cast quote refused", None, |game, _| game.laid.settled_s = 1.0e6),
        ];
        for (why, min_chance, change) in refused {
            let (mut game, mut options) = (ship(), options());
            change(&mut game, &mut options);
            if why.starts_with("below") {
                game.fuel_kg = 800.0;
            }
            let torches = game.laid.torches;
            let err = execute_laid_cast(
                &mut game,
                NEXT.0,
                NEXT.1,
                None,
                &[],
                false,
                min_chance,
                &mut ExecContext::new(0.0, &options),
            )
            .await
            .unwrap_err();
            assert!(format!("{err:#}").contains(why), "{why}: {err:#}");
            assert_eq!((game.laid.laid.len(), game.laid.torches), (0, torches), "{why}");
        }

        let allowed: [Change; 4] = [
            |game, _| (game.laid.by_gates, game.laid.sizes[0]) = (false, "50,000 LS"),
            |game, options| {
                Arc::make_mut(&mut options.overlay).fuel.home_system_id = Some(30_000_002);
                (game.laid.torches, game.laid.by_gates, game.fuel_kg) = (3, false, 0.0);
            },
            |game, _| game.laid.hulls = vec![("Barge", 600.0)],
            from_home,
        ];
        for (i, change) in allowed.into_iter().enumerate() {
            let (mut game, mut options) = (ship(), options());
            change(&mut game, &mut options);
            let done = cast(&mut game, NEXT, &[], &options).await;
            assert!(done.is_ok(), "{i}: {done:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn the_mission_gives_the_size_of_a_system_only_until_the_pilot_has_been_there() {
        for (visited, on_the_map, size_ls, why) in [
            (false, "50,000.5 LS", None, Some("its size is unknown")),
            (false, "50,000.5 LS", Some(-50_000.0), Some("its size is unknown")),
            (false, "50,000.5 LS", Some(8_000.0), Some("is 19%")),
            (false, "8,000 LS", Some(50_000.0), None),
            (true, "8,000 LS", Some(50_000.0), Some("is 19%")),
            (true, "50,000.5 LS", Some(8_000.0), None),
        ] {
            let (mut game, options) = (ship(), options());
            (game.laid.visited, game.laid.sizes[1]) = (visited, on_the_map);
            let mut ctx = ExecContext::new(0.0, &options);
            let done = execute_laid_cast(&mut game, NEXT.0, NEXT.1, size_ls, &[], false, Some(0.95), &mut ctx).await;
            assert_eq!(game.laid.laid.len(), usize::from(why.is_none()), "{on_the_map} {size_ls:?}: {done:?}");
            if let Some(why) = why {
                assert!(done.unwrap_err().to_string().contains(why));
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_beside_a_gate_flies_across_until_its_line_is_clear() {
        let through = [1.0e12, 0.0, 0.0];
        for (to, settled_s) in [(NEXT, 0.0), (NEXT, 100.0), ((None, Some(through)), 0.0)] {
            let mut game = beside_a_gate();
            (game.laid.settled_s, game.laid.scatter_m) = (settled_s, 104_000.0);
            cast(&mut game, to, &[], &options()).await.unwrap();
            let [(laid_s, speed_mps, _)] = game.laid.laid[..] else {
                panic!("laid {:?}", game.laid.laid);
            };
            assert!(laid_s < settled_s.max(45.0) + 1.5, "laid at {laid_s:.1} s");
            assert!(speed_mps < 2.0, "laid at {speed_mps:.1} m/s");
            let [(_, [x, ..])] = game.released[..] else {
                panic!("leapt {:?}", game.released);
            };
            assert!((x - HERE[0]).abs() < 1_000.0, "flew {:.0} m away from the gate", x - HERE[0]);
        }

        let mut game = beside_a_gate();
        game.laid.star = [1.0, 0.0, 0.0];
        cast(&mut game, NEXT, &[], &options()).await.unwrap();
        assert!(game.flown_from.is_empty(), "the line was clear");
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_flies_aside_twice_before_the_cast_is_refused() {
        // Square to the way the ship takes first, so that this alone does not clear it.
        let star = normalize([1.0, 1.0, 0.0]).unwrap();
        for (radius_m, laid) in [(60_000.0, 1), (80_000.0, 0)] {
            let mut game = ship();
            (game.laid.star, game.cover) = (star, Some((add(HERE, scale(star, 100_000.0)), radius_m)));
            let done = cast(&mut game, NEXT, &[], &options()).await;
            assert_eq!((game.laid.laid.len(), game.engaged.len()), (laid, 2), "{radius_m} m: {done:?}");
            if laid == 0 {
                let err = done.unwrap_err().to_string();
                assert!(err.contains("in its line, also 50000 m to two sides"), "{err}");
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn the_line_to_a_point_tells_the_ship_which_way_leads_out_of_it() {
        // The way the ship takes first when it does not know the line.
        let line = normalize([1.0, -1.0, 1.0]).unwrap();
        let mut game = ship();
        game.laid.scatter_m = 104_000.0;
        game.cover = Some((add(HERE, scale(line, 100_000.0)), 40_000.0));
        cast(&mut game, (None, Some(add(HERE, scale(line, 1.0e12)))), &[], &options()).await.unwrap();
        assert_eq!((game.laid.laid.len(), game.engaged.len()), (1, 1));
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_does_not_fly_aside_from_a_hull_that_should_come_along() {
        let mut game = beside_a_gate();
        game.laid.hulls = vec![("Barge", 15.0)];
        let err = cast(&mut game, NEXT, &["Barge"], &options()).await.unwrap_err();
        assert!(err.to_string().contains("Barge would stay behind"), "{err}");
        assert_eq!((game.laid.torches, game.flown_from.len()), (6, 0));
    }

    #[tokio::test(start_paused = true)]
    async fn a_named_hull_has_to_be_there_before_and_after_the_cast() {
        for (distance_m, laid, why) in [
            (15.0, 1, None),
            (44.0, 0, Some("refused before laying Torches: Barge extends to 88 m")),
            (700.0, 0, Some("Barge is not within 500 m")),
        ] {
            let mut game = ship();
            game.laid.hulls = vec![("Barge", distance_m)];
            // The game has told of it before, but does not any more when the step looks who will come along.
            game.later = vec![(0.05, |game| game.untold = Some("Barge"))];
            let done = cast(&mut game, NEXT, &["Barge"], &options()).await;
            assert_eq!(game.laid.laid.len(), laid, "{distance_m} m: {done:?}");
            match why {
                None => assert_eq!(done.unwrap()["along"], json!(["Barge"])),
                Some(why) => {
                    let err = done.unwrap_err().to_string();
                    assert!(err.contains(why), "{distance_m} m: {err}");
                }
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn torches_are_laid_far_from_everybody_whom_the_cast_does_not_take_along() {
        fn stay_beside(game: &mut LeapGame) {
            game.players = vec![("Stranger", add(game.position, [0.0, 1_000.0, 0.0]), [0.0; 3])];
        }
        let mut game = ship();
        stay_beside(&mut game);
        cast(&mut game, NEXT, &[], &options()).await.unwrap();
        assert_eq!((game.laid.laid.len(), game.engaged.len()), (1, 1));
        assert!(game.beside_m[0] > 11_000.0, "laid {:.0} m from the other one", game.beside_m[0]);

        // Nobody is left behind who is to come along, and nobody can be left behind who follows.
        for (along, follows, flights) in [(["Barge"].as_slice(), false, 0), (&[], true, FLIGHTS_ASIDE)] {
            let mut game = ship();
            stay_beside(&mut game);
            game.laid.hulls = along.iter().map(|name| (*name, 15.0)).collect();
            if follows {
                game.later = (0..800).map(|n| (0.5 * f64::from(n), stay_beside as fn(&mut LeapGame))).collect();
            }
            let err = format!("{:#}", cast(&mut game, NEXT, along, &options()).await.unwrap_err());
            assert!(
                err.contains("Stranger is too near for a cast: 1000 m away")
                    || err.contains("Stranger is too near for a cast: 1001 m away"),
                "{err}"
            );
            assert_eq!((game.laid.torches, game.flown_from.len()), (6, flights), "{err}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_laid_cast_that_fails_says_why() {
        for (fails, why, within_s) in [
            (Some("stopped"), "the game stopped the charge", 8.0),
            (Some("broke"), "cast landing failed for SYS-B", 26.0),
            (None, "the game laid 1 of 3 Torches", 3.0),
        ] {
            let mut game = ship();
            game.laid.fails = fails;
            if fails.is_none() {
                game.laid.lays = 1;
            }
            let err = cast(&mut game, NEXT, &[], &options()).await.unwrap_err();
            assert!(format!("{err:#}").contains(why), "{err:#}");
            assert_eq!((game.laid.laid.len(), game.aborts), (1, usize::from(fails.is_none())), "{why}");
            assert!(game.time_s - game.laid.laid[0].0 < within_s, "{why} at {:.1} s", game.time_s);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_laid_cast_within_the_system_takes_neither_fuel_nor_a_way_back() {
        let there = [2.0e12, 0.0, 1.0e12];
        let to = (None, Some(there));
        let mut options = options();
        Arc::make_mut(&mut options.overlay).fuel.home_system_id = Some(30_000_001);
        let mut game = ship();
        (game.laid.scatter_m, game.fuel_kg, game.laid.torches) = (104_000.0, 0.0, 3);
        game.velocity = [0.0, 0.0, 70.0];
        cast(&mut game, to, &[], &options).await.unwrap();
        assert_eq!((game.position, game.laid.torches), (there, 0));
        assert!(game.laid.laid[0].1 < 2.0, "laid at {:.1} m/s", game.laid.laid[0].1);

        // A scatter quoted as a quarter of the way is the whole way in fact.
        let mut game = ship();
        game.laid.scatter_m = 0.25e12;
        let err = execute_laid_cast(
            &mut game,
            to.0,
            to.1,
            None,
            &[],
            false,
            Some(0.95),
            &mut ExecContext::new(0.0, &options),
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("refused"), "{err}");

        let mut game = ship();
        (game.laid.scatter_m, game.locus) = (104_000.0, Some((there, false)));
        let err = cast(&mut game, to, &[], &options).await.unwrap_err();
        assert!(err.to_string().contains(CAUGHT_BY_OTHERS), "{err}");

        let mut game = ship();
        cast(&mut game, (None, Some([2.0e12, 0.0, 9_000.0])), &[], &options).await.unwrap();
        assert_eq!((game.laid.torches, game.flown_from.is_empty()), (6, false), "near enough to fly");

        let system = Some(30_000_001);
        let trap = AvoidZone { name: "a trap".into(), solar_system_id: system, position: there, radius_m: 1.0e6 };
        Arc::make_mut(&mut options.overlay).avoid_zones.push(trap);
        let mut game = ship();
        game.laid.scatter_m = 104_000.0;
        cast(&mut game, to, &[], &options).await.unwrap_err();
        assert_eq!(game.laid.torches, 6, "laid for a place to stay away from");
    }

    /// What the star map says beyond the edge: SYS-B as from anywhere, and `title` and `size` for the place itself.
    fn map_out_there(args: &Value, title: &str, size: &str) -> Value {
        let is_sys_b = args["system"] == "30000002";
        let (id, title, size) = if is_sys_b { (SYS_B, "SYS-B", "50,000 LS") } else { (BEYOND, title, size) };
        let celestials = if is_sys_b { vec![json!({"kind": "stellar_object"})] } else { Vec::new() };
        json!({"system_id": id, "title": title, "header": [{"text": size}], "celestials": celestials})
    }

    /// Answers the game may give beyond the edge.
    type Answers = fn(&str, &Value) -> Option<Value>;
    const OUT_THERE: [(&str, Answers); 6] = [
        ("nothing at all", |_, _| None),
        ("nothing of the place", |command, args| {
            (command == "get_map_info" && args["system"] == "30000002").then(|| map_out_there(args, "", ""))
        }),
        ("a number and no size", |command, args| match command {
            "get_ship_state" => Some(json!(BEYOND)),
            "get_map_info" => Some(map_out_there(args, "1234567", "PRISTINE")),
            _ => Some(json!({"systems": [{"id": SYS_B, "name": "SYS-B", "stargate_jumps": null}]})),
        }),
        ("a number and a size", |command, args| match command {
            "get_ship_state" => Some(json!(BEYOND)),
            "get_map_info" => Some(map_out_there(args, "1234567", "9,000 LS")),
            _ => Some(json!({"here": {"id": BEYOND}, "systems": [{"id": BEYOND, "stargate_jumps": 0}]})),
        }),
        ("a name and no size", |command, args| match command {
            "get_ship_state" => Some(json!(BEYOND)),
            "get_map_info" => Some(map_out_there(args, "Between the stars", "0 LS")),
            _ => Some(json!({"systems": []})),
        }),
        ("a name and a size", |command, args| match command {
            "get_ship_state" => Some(json!(BEYOND)),
            "get_map_info" => Some(map_out_there(args, "Caustic 1234567", "9,000 LS")),
            _ => Some(json!({"systems": []})),
        }),
    ];

    #[tokio::test(start_paused = true)]
    async fn a_ship_comes_home_from_beyond_the_edge_whatever_the_game_says_there() {
        let out = json!({"do": "laid_cast", "point": FAR_OUT});
        let home = json!({"do": "laid_cast", "system": "30000002", "size_ls": 50_000});
        let steps = parse_mission_str(&format!("[{out}, {home}]")).unwrap();
        for (tag, out_there) in OUT_THERE {
            let mut game = ship();
            (game.laid.out_there, game.laid.scatter_m) = (out_there, 9.9e9);
            let done = run_mission(&mut game, &steps, &options()).await;
            assert!(done.is_ok(), "{tag}: {done:?}");
            let [(out_s, _, Some(FAR_OUT)), (home_s, _, None)] = game.laid.laid[..] else {
                panic!("{tag}: laid {:?}", game.laid.laid);
            };
            assert!(home_s - out_s < 42.0, "{tag}: laid again after {:.1} s", home_s - out_s);
            assert_eq!((game.system_id(), game.laid.torches), (SYS_B, 0), "{tag}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_cast_that_may_leave_the_system_takes_the_torches_for_the_way_back_along() {
        let near_the_edge = [0.0, 0.0, 5.5e12];
        for (point, scatter_m, torches, ends) in [
            (FAR_OUT, 9.9e9, 5, None),
            (FAR_OUT, 9.9e9, 6, Some(BEYOND)),
            (near_the_edge, 104_000.0, 3, Some(SYS_A)),
            (near_the_edge, 0.2e12, 5, None),
            (near_the_edge, 0.2e12, 6, Some(SYS_A)),
        ] {
            let tag = format!("{point:?} with {torches} Torches");
            let mut game = ship();
            (game.laid.scatter_m, game.laid.torches) = (scatter_m, torches);
            let to = (None, Some(point));
            let done = cast(&mut game, to, &[], &options()).await;
            let Some(ends) = ends else {
                let err = done.unwrap_err().to_string();
                assert!(err.contains("beyond the system's edge"), "{tag}: {err}");
                assert_eq!((game.laid.torches, game.system_id()), (torches, SYS_A), "{tag}");
                continue;
            };
            done.unwrap_or_else(|err| panic!("{tag}: {err:#}"));
            assert_eq!((game.laid.torches, game.system_id()), (torches - 3, ends), "{tag}");
        }

        let mut options = options();
        let fuel = &mut Arc::make_mut(&mut options.overlay).fuel;
        (fuel.home_system_id, fuel.per_cast_fuel_kg) = (Some(SYS_A), Some(170.0));
        let mut game = ship();
        (game.laid.scatter_m, game.fuel_kg) = (9.9e9, 800.0);
        let err = cast(&mut game, (None, Some(FAR_OUT)), &[], &options).await.unwrap_err();
        assert!(err.to_string().contains("below bingo floor 880 kg"), "{err}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_map_that_cannot_be_read_for_a_moment_is_no_place_beyond_the_edge() {
        let (map, list) = ("get_map_info", "list_known_systems");
        let (through, by_number) = ((None, Some([1.0e12, 0.0, 0.0])), (Some("30000002"), None));
        for (to, unread, by_gates) in [(through, map, true), (by_number, map, false), (by_number, list, true)] {
            let (mut game, options) = (ship(), options());
            (game.laid.torches, game.laid.scatter_m) = (3, 104_000.0);
            (game.laid.unread, game.laid.by_gates) = (unread, by_gates);
            let size_ls = to.0.map(|_| 50_000.0);
            let mut ctx = ExecContext::new(0.0, &options);
            let done = execute_laid_cast(&mut game, to.0, to.1, size_ls, &[], false, None, &mut ctx).await;
            let err = format!("{:#}", done.unwrap_err());
            assert!(err.contains("has not loaded yet"), "{unread}: {err}");
            assert_eq!(game.laid.torches, 3, "{unread}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_step_that_runs_again_beyond_the_edge_lays_nothing_more() {
        // A place with a name and a size is a system, in which the ship may have been sent to a point.
        for (tag, out_there) in &OUT_THERE[..5] {
            let mut game = ship();
            (game.laid.out_there, game.laid.scatter_m, game.laid.torches) = (*out_there, 9.9e9, 9);
            for already_there in [Value::Null, json!(true)] {
                let done = cast(&mut game, (None, Some(FAR_OUT)), &[], &options()).await.unwrap();
                assert_eq!((&done["already_there"], game.laid.torches), (&already_there, 6), "{tag}");
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_step_that_runs_again_waits_for_the_cast_it_laid_before() {
        for later_s in [2.0, 24.0] {
            let mut game = ship();
            game.laid.visited = false;
            game.call("deploy_cast", json!({"target_id": 30_000_002})).await.unwrap();
            game.pass(later_s).await;
            cast(&mut game, NEXT, &[], &options()).await.unwrap();
            assert_eq!((game.laid.laid.len(), game.jump_stage()), (1, 4), "after {later_s} s");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_lost_connection_ends_the_step_and_not_the_cast() {
        let mut game = ship();
        game.lost_s = 10.0;
        let err = cast(&mut game, NEXT, &[], &options()).await.unwrap_err();
        assert!(format!("{err:#}").contains("No character is in session"), "{err:#}");
        assert!(game.time_s < 12.0, "after {:.1} s", game.time_s);
        assert_eq!(game.aborts, 0);
    }

    #[tokio::test(start_paused = true)]
    async fn a_laid_cast_lowers_the_shield_when_safe_and_refuses_without_laying_torches_when_a_player_is_outside() {
        // 1. Safe space with Displacement Shield raised: lowers shield, then lays Torches and jumps.
        let mut game = ship();
        game.shield = Some(gmind_testgame::leap_game::Shield::up());
        cast(&mut game, NEXT, &[], &options()).await.unwrap();
        assert!(!game.is_shielded(), "shield must be lowered before laying torches");
        assert_eq!((game.system_id(), game.laid.torches), (SYS_B, 3));

        // 2. Dangerous group outside while shielded: refuses via execute_shield without lowering the
        // shield or wasting Torches.
        let mut guarded = ship();
        guarded.shield = Some(gmind_testgame::leap_game::Shield::up());
        let beside = ghost_world::shapes::add(guarded.position, [0.0, 0.0, 5_000.0]);
        guarded.players = vec![("Raider", beside, [0.0; 3])];
        let err = cast(&mut guarded, NEXT, &[], &options()).await.unwrap_err();
        assert!(format!("{err:#}").contains("the shield stays up"), "{err:#}");
        assert!(guarded.is_shielded(), "shield must stay up when a threat is outside");
        assert_eq!(guarded.laid.torches, 6, "no torches may be laid while shielded");
    }

    #[tokio::test(start_paused = true)]
    async fn laid_cast_beside_parked_lowers_shield_past_stationary_ship_and_refuses_moving_or_locking_ship() {
        // 1. Stationary non-attacking player at 5.5 km (> 5 km floor) would normally hold the shield up;
        // with beside_parked=true it lowers the shield and casts cleanly.
        let mut game = ship();
        game.shield = Some(gmind_testgame::leap_game::Shield::up());
        let parked_pos = ghost_world::shapes::add(game.position, [0.0, 0.0, 5_500.0]);
        game.players = vec![("Parked", parked_pos, [0.0; 3])];
        let mut opts = options();
        opts.limits.beside_parked = true;
        cast(&mut game, NEXT, &[], &opts).await.unwrap();
        assert!(!game.is_shielded(), "shield must drop when beside_parked=true and player is stationary");
        assert_eq!((game.system_id(), game.laid.torches), (SYS_B, 3));

        // 2. Moving player (50 m/s) at 5.5 km STILL refuses even with beside_parked=true.
        let mut moving = ship();
        moving.shield = Some(gmind_testgame::leap_game::Shield::up());
        let moving_pos = ghost_world::shapes::add(moving.position, [0.0, 0.0, 5_500.0]);
        moving.players = vec![("Mover", moving_pos, [0.0, 0.0, -50.0])];
        let err = cast(&mut moving, NEXT, &[], &opts).await.unwrap_err();
        assert!(format!("{err:#}").contains("the shield stays up"), "{err:#}");
        assert!(moving.is_shielded(), "shield must stay up when player is moving");
        assert_eq!(moving.laid.torches, 6);

        // 3. Locking/attacking player STILL refuses even with beside_parked=true.
        let mut locked = ship();
        locked.shield = Some(gmind_testgame::leap_game::Shield::up());
        let locked_pos = ghost_world::shapes::add(locked.position, [0.0, 0.0, 15_000.0]);
        locked.players = vec![("Locker", locked_pos, [0.0; 3])];
        locked.attackers = vec!["Locker"];
        let err = cast(&mut locked, NEXT, &[], &opts).await.unwrap_err();
        assert!(locked.is_shielded(), "shield must stay up when player attacks/locks: {err:#}");
        assert_eq!(locked.laid.torches, 6);

        // 4. JSON missions with beside_parked pass lint_single_order (usable over comms fly).
        let text = r#"{"name": "Breakout", "steps": [{"do": "shield", "up": false, "beside_parked": true}, {"do": "laid_cast", "system": "30000002", "beside_parked": true}]}"#;
        let doc = gmind_mission::mission::parse_mission_doc_str(text).unwrap();
        let lint = gmind_mission::lint::lint_single_order(&doc);
        assert!(!lint.has_errors(), "comms single-order lint must accept beside_parked: {:?}", lint.diagnostics);
    }

    #[tokio::test(start_paused = true)]
    async fn laid_cast_allows_one_way_or_known_gate_route_to_home_without_return_to_origin() {
        // Destination has no Stargate route back to origin and return chance to origin is < 99%.
        let setup = || {
            let mut game = ship();
            game.laid.torches = 8; // 5 left after laying 3
            game.laid.by_gates = false;
            game
        };

        // 1. Default (one_way = false, no home gate route): refused when return chance < 99%.
        let opts0 = options();
        let mut refused = setup();
        let mut ctx = ExecContext::new(0.0, &opts0);
        let err = execute_laid_cast(&mut refused, NEXT.0, NEXT.1, None, &[], false, None, &mut ctx)
            .await
            .unwrap_err();
        assert!(format!("{err:#}").contains("no way back is known"), "{err:#}");

        // 2. one_way = true: passes cleanly without requiring a way back to origin.
        let mut one_way_game = setup();
        let mut ctx = ExecContext::new(0.0, &opts0);
        execute_laid_cast(&mut one_way_game, NEXT.0, NEXT.1, None, &[], true, None, &mut ctx)
            .await
            .unwrap();
        assert_eq!((one_way_game.system_id(), one_way_game.laid.torches), (SYS_B, 5));

        // 3. Known Stargate route from destination (SYS_B) to home_system_id in Atlas: passes
        // automatically even with one_way = false.
        let mut via_home = setup();
        let mut opts = options();
        let home_id = 30_000_099;
        let mut overlay = (*opts.overlay).clone();
        overlay.fuel.home_system_id = Some(home_id);
        opts.overlay = std::sync::Arc::new(overlay);
        let mut atlas = ghost_world::Atlas::default();
        atlas.record_gate_link(SYS_B, Some("SYS-B"), home_id, Some("HOME"), 1_000);
        opts.atlas = Some(atlas);
        let mut ctx = ExecContext::new(0.0, &opts);
        execute_laid_cast(&mut via_home, NEXT.0, NEXT.1, None, &[], false, None, &mut ctx)
            .await
            .unwrap();
        assert_eq!((via_home.system_id(), via_home.laid.torches), (SYS_B, 5));

        // 4. JSON round-trip + comms single-order lint accept `one_way`.
        let text = r#"{"name": "Onward", "steps": [{"do": "laid_cast", "system": "30000002", "along": ["Partner"], "one_way": true}]}"#;
        let doc = gmind_mission::mission::parse_mission_doc_str(text).unwrap();
        let lint = gmind_mission::lint::lint_single_order(&doc);
        assert!(!lint.has_errors(), "single-order lint must accept one_way: {:?}", lint.diagnostics);
    }

    #[tokio::test]
    async fn laid_cast_refuses_oversized_touching_passenger_before_laying_torches() {
        // 1. Large passenger at gap=6.9 m (centre=72.7 m, own=27.1 m -> target_r=38.7 m, far_edge=111.4 m)
        //    and touching at full centre separation (centre=65.8 m, far_edge=104.5 m) are both refused before
        //    laying Torches because they extend past the ~82 m standard 3-Torch field.
        for (centre_m, gap_m, expected_edge) in [(65.8, 0.0, "104 m"), (72.7, 6.9, "111 m")] {
            let mut client = gmind_client::MockClient::new();
            client.set_default("get_ship_state", json!({"ball_id": "10", "ship_item_id": 100, "radius": 27.1}));
            client.set_default(
                "get_direction",
                json!({"centre_distance": centre_m, "distance": gap_m, "direction": [1.0, 0.0, 0.0]}),
            );
            let beside = vec![json!({
                "ball_id": "20",
                "name": "WidePassenger",
                "npc": false,
                "distance": gap_m,
            })];
            let err = check_along_fits_ring(&mut client, "SYS-B", &["WidePassenger".into()], &beside)
                .await
                .unwrap_err()
                .to_string();
            assert!(err.contains("refused before laying Torches"), "{err}");
            assert!(err.contains(expected_edge) || err.contains("105 m"), "{err}");
            assert!(!client.history().iter().any(|c| c.command == "deploy_cast"));
        }

        // 2. Same large passenger tucked close at gap=0 (centre=50.9 m, own=27.1 m -> far_edge=74.7 m <= 82 m)
        //    fits inside the ~82 m standard 3-Torch field and must be allowed (not falsely refused).
        let mut carried = gmind_client::MockClient::new();
        carried.set_default("get_ship_state", json!({"ball_id": "10", "ship_item_id": 100, "radius": 27.1}));
        carried.set_default(
            "get_direction",
            json!({"centre_distance": 50.9, "distance": 0.0, "direction": [1.0, 0.0, 0.0]}),
        );
        let close = vec![json!({"ball_id": "20", "name": "WidePassenger", "npc": false, "distance": 0.0})];
        assert!(
            !check_along_fits_ring(&mut carried, "SYS-B", &["WidePassenger".into()], &close)
                .await
                .unwrap()
        );

        // 3. Small 8 m passenger at 43.9 m surface gap from a 28.3 m carrier (centre=80.2 m, far_edge=88.2 m)
        //    extends outside the ~82 m field and is refused before laying Torches.
        let mut edge = gmind_client::MockClient::new();
        edge.set_default("get_ship_state", json!({"ball_id": "10", "ship_item_id": 100, "radius": 28.3}));
        edge.set_default(
            "get_direction",
            json!({"centre_distance": 80.2, "distance": 43.9, "direction": [1.0, 0.0, 0.0]}),
        );
        let barge = vec![json!({"ball_id": "22", "name": "SmallHull", "npc": false, "distance": 43.9})];
        let err_edge = check_along_fits_ring(&mut edge, "SYS-B", &["SmallHull".into()], &barge)
            .await
            .unwrap_err()
            .to_string();
        assert!(err_edge.contains("refused before laying Torches"), "{err_edge}");
        assert!(err_edge.contains("88 m"), "{err_edge}");

        // 4. Berthed passenger bypasses free-floating ring check (including string ship_item_id).
        let mut client = gmind_client::MockClient::new();
        client.set_default("get_ship_state", json!({"ball_id": "10", "ship_item_id": 100, "radius": 27.1}));
        client.set_default(
            "get_direction",
            json!({"centre_distance": 65.8, "distance": 0.0, "direction": [1.0, 0.0, 0.0]}),
        );
        let berthed = vec![json!({
            "ball_id": "20",
            "name": "WidePassenger",
            "npc": false,
            "distance": 0.0,
            "berth_host_id": "100",
        })];
        assert!(
            check_along_fits_ring(&mut client, "SYS-B", &["WidePassenger".into()], &berthed)
                .await
                .unwrap()
        );

        // 5. Small passenger tucked close to a concave carrier (centre=26 m, distance=0, own_radius=28.3 m)
        //    must not have target_radius inflated to 26 m.
        let mut tucked = gmind_client::MockClient::new();
        tucked.set_default("get_ship_state", json!({"ball_id": "10", "ship_item_id": "100", "radius": 28.3}));
        tucked.set_default(
            "get_direction",
            json!({"centre_distance": 26.0, "distance": 0.0, "direction": [1.0, 0.0, 0.0]}),
        );
        let small = vec![json!({"ball_id": "21", "name": "Pod", "npc": false, "distance": 0.0})];
        assert!(
            !check_along_fits_ring(&mut tucked, "SYS-B", &["Pod".into()], &small)
                .await
                .unwrap()
        );
    }

    #[tokio::test(start_paused = true)]
    async fn laid_cast_comes_down_aborts_uncounted_charge_only_when_positive_and_abortable() {
        let goal = Goal { label: "SYS-B".into(), to: Place::System { id: SYS_B, size_m: Some(1.0e12) } };
        let opts = RunOptions { poll_interval: Duration::from_secs(1), ..RunOptions::default() };
        let along = vec!["Partner".to_owned()];

        let make_client = |phase: &str, payload_kg: f64, abort_ok: bool| {
            let mut c = gmind_client::MockClient::new();
            gmind_testgame::seed_safe_space(&mut c);
            c.set_default(
                "get_ship_stats",
                json!({"sections": [{"stats": [{"label": "Mass", "value": 4_000_000.0}]}]}),
            );
            // 1 initial snapshot poll + enough charging polls (comes_down + watch_cast) to pass LAID_WEIGH_WAIT before landing.
            for _ in 0..16 {
                c.push_reply(
                    "get_ship_state",
                    json!({"ball_id": "10", "solar_system_id": SYS_A, "position": HERE, "speed": 0.0}),
                );
            }
            c.set_default(
                "get_ship_state",
                json!({"ball_id": "99", "solar_system_id": SYS_B, "position": [0.0, 0.0, 0.0], "speed": 0.0}),
            );
            c.set_default(
                "get_cast_status",
                json!({
                    "charging": true,
                    "phase": {"name": phase, "left_s": 5.0},
                    "plot": {"quote": {"payload_kg": payload_kg}}
                }),
            );
            if abort_ok {
                c.set_default("cast_abort", json!({"aborted": true}));
            } else {
                c.push_error(
                    "cast_abort",
                    gmind_client::GameError::new(-32000, "game_error", "too late to abort"),
                );
            }
            c
        };

        // Wrapper client that advances the paused tokio clock on wait_event.
        struct ClockMock(gmind_client::MockClient);
        impl gmind_client::GhostClient for ClockMock {
            type Beside = Self;
            async fn beside(&self) -> Result<Self> {
                bail!("ClockMock has one connection")
            }
            fn holds_lease(&self) -> bool {
                self.0.holds_lease()
            }
            async fn try_claim(&mut self, id: &str, ttl: u32) -> Result<Value> {
                self.0.try_claim(id, ttl).await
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
            async fn call(&mut self, command: &str, arguments: Value) -> Result<Value> {
                self.0.call(command, arguments).await
            }
            async fn wait_event(&mut self, events: &[&str], timeout: Duration) -> Result<Option<Value>> {
                tokio::time::advance(timeout).await;
                self.0.wait_event(events, timeout).await
            }
        }

        // 1. Positive uncounted payload_kg during "charge" -> aborts cleanly before jump.
        let mut cm1 = ClockMock(make_client("charge", 3_950_000.0, true));
        let from1 = gmind_mission::safety::read_safety_snapshot(&mut cm1, &opts.limits).await.unwrap();
        let mut ctx1 = ExecContext::new(0.0, &opts);
        let err1 = comes_down(&mut cm1, &goal, &from1, &Value::Null, 20, &along, true, None, &mut ctx1)
            .await
            .unwrap_err()
            .to_string();
        assert!(err1.contains("aborted before jump") && err1.contains("3950000"), "{err1}");
        assert!(cm1.0.history().iter().any(|c| c.command == "cast_abort"));

        // 2. payload_kg == 0.0 (unpopulated) during "charge" -> must NOT abort, lands cleanly.
        let mut cm2 = ClockMock(make_client("charge", 0.0, true));
        let from2 = gmind_mission::safety::read_safety_snapshot(&mut cm2, &opts.limits).await.unwrap();
        let mut ctx2 = ExecContext::new(0.0, &opts);
        assert!(comes_down(&mut cm2, &goal, &from2, &Value::Null, 20, &along, true, None, &mut ctx2).await.unwrap());
        assert!(!cm2.0.history().iter().any(|c| c.command == "cast_abort"));

        // 3. phase == "formation" -> must NOT call cast_abort, lands cleanly.
        let mut cm3 = ClockMock(make_client("formation", 3_950_000.0, true));
        let from3 = gmind_mission::safety::read_safety_snapshot(&mut cm3, &opts.limits).await.unwrap();
        let mut ctx3 = ExecContext::new(0.0, &opts);
        assert!(comes_down(&mut cm3, &goal, &from3, &Value::Null, 20, &along, true, None, &mut ctx3).await.unwrap());
        assert!(!cm3.0.history().iter().any(|c| c.command == "cast_abort"));

        // 4. cast_abort fails during "charge" -> does NOT falsely report aborted, finishes tracking jump.
        let mut cm4 = ClockMock(make_client("charge", 3_950_000.0, false));
        let from4 = gmind_mission::safety::read_safety_snapshot(&mut cm4, &opts.limits).await.unwrap();
        let mut ctx4 = ExecContext::new(0.0, &opts);
        assert!(comes_down(&mut cm4, &goal, &from4, &Value::Null, 20, &along, true, None, &mut ctx4).await.unwrap());
        assert_eq!(cm4.0.history().iter().filter(|c| c.command == "cast_abort").count(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn laid_cast_min_chance_and_spare_torches_behavior() {
        // SYS-B default size in LeapGame is 50,000.5 LS (~1.499e13 m). Pick scatter giving ~67% chance.
        let size_m = 50_000.5 * LIGHT_SECOND_M;
        let scatter_67 = size_m * 0.237;
        let c = laid_cast_chance(size_m, scatter_67);
        assert!(c > 0.65 && c < 0.69, "expected ~67% chance, got {c:.3}");

        // 1. Without min_chance and without spare Torches (3 total), a 67% throw casts and reports
        //    the chance and lack of spare Torches in the step result, decision log, and alert.
        let dir = tempfile::tempdir().unwrap();
        let log_path = dir.path().join("laid.ndjson");
        let sink = gmind_mission::telemetry::LogSink::spawn(&log_path, "test").unwrap();
        let mut opts_logged = options();
        opts_logged.log = Some(sink.clone());
        let mut no_spare = ship();
        no_spare.laid.torches = 3;
        no_spare.laid.scatter_m = scatter_67;
        let mut ctx = ExecContext::new(0.0, &opts_logged);
        let done = execute_laid_cast(&mut no_spare, NEXT.0, None, None, &[], true, None, &mut ctx)
            .await
            .expect("laid_cast without min_chance or spare Torches must cast");
        assert_eq!(no_spare.system_id(), SYS_B);
        assert_eq!(no_spare.laid.torches, 0);
        assert_eq!(done["torches_left"], json!(0.0));
        assert_eq!(done["spare_torches"], json!(false));
        let reported_chance = done["chance"].as_f64().expect("step result must report chance");
        assert!((reported_chance - c).abs() < 1e-6, "reported {reported_chance}, expected {c}");
        sink.flush();
        let rows: Vec<Value> = std::fs::read_to_string(&log_path)
            .unwrap_or_default()
            .lines()
            .filter_map(|line| serde_json::from_str::<Value>(line).ok())
            .collect();
        let decision = rows
            .iter()
            .find(|v| v["kind"] == "decision" && v["name"] == "laid_cast")
            .expect("laid_cast decision must be logged");
        assert!((decision["payload"]["chance"].as_f64().unwrap() - c).abs() < 1e-6);
        assert_eq!(decision["payload"]["spare_torches"], json!(false));
        assert!(decision["payload"]["min_chance"].is_null());
        let alert = rows
            .iter()
            .find(|v| v["kind"] == "decision" && v["name"] == "laid_cast_alert")
            .expect("laid_cast_alert must be logged when no spare set is aboard");
        assert!((alert["payload"]["chance"].as_f64().unwrap() - c).abs() < 1e-6);
        assert_eq!(alert["payload"]["spare_torches"], json!(false));

        // 1b. With explicit min_chance = 0.65 and still no spare Torches (3 total), a 67% throw also casts.
        let mut explicit_no_spare = ship();
        explicit_no_spare.laid.torches = 3;
        explicit_no_spare.laid.scatter_m = scatter_67;
        let mut ctx = ExecContext::new(0.0, &opts_logged);
        let done_explicit =
            execute_laid_cast(&mut explicit_no_spare, NEXT.0, None, None, &[], true, Some(0.65), &mut ctx)
                .await
                .expect("laid_cast meeting min_chance without spare Torches must cast");
        assert_eq!(explicit_no_spare.system_id(), SYS_B);
        assert_eq!(explicit_no_spare.laid.torches, 0);
        assert_eq!(done_explicit["spare_torches"], json!(false));

        // 2. With min_chance = 0.95, the same 67% cast is refused before laying Torches.
        let opts = options();
        let mut refused_floor = ship();
        refused_floor.laid.torches = 6;
        refused_floor.laid.scatter_m = scatter_67;
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = execute_laid_cast(&mut refused_floor, NEXT.0, None, None, &[], true, Some(0.95), &mut ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("below min_chance 95%"), "{err}");
        assert_eq!(refused_floor.laid.torches, 6);

        // 2b. Non-one_way without a gate route back cannot double-count the 3 miss-recovery Torches
        //     as return Torches (6 total leaves 0 for way back after reserving 3 spare for a miss).
        let mut two_way = ship();
        two_way.laid.torches = 6;
        two_way.laid.by_gates = false;
        two_way.laid.scatter_m = scatter_67;
        let mut ctx = ExecContext::new(0.0, &opts);
        let err_back = execute_laid_cast(&mut two_way, NEXT.0, None, None, &[], false, Some(0.65), &mut ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(err_back.contains("no way back is known"), "{err_back}");
        assert_eq!(two_way.laid.torches, 6);

        // 3. Lowered min_chance=0.65 with 6 Torches (3 spare) and one_way lays Torches; when Throw 1
        //    misses into BEYOND (between stars), Throw 2 from BEYOND with the remaining 3 Torches
        //    lands in SYS-B even when get_map_info is unavailable there (atlas resolves the system name).
        let mut opts_with_atlas = options();
        let mut atlas = ghost_world::atlas::Atlas::default();
        atlas.system_mut(SYS_B).system_name = "SYS-B".into();
        opts_with_atlas.atlas = Some(atlas);

        let mut miss_then_hit = ship();
        miss_then_hit.laid.torches = 6;
        miss_then_hit.laid.by_gates = false;
        miss_then_hit.laid.out_there = OUT_THERE[0].1;
        miss_then_hit.laid.scatter_m = scatter_67;
        miss_then_hit.laid.misses = 1;
        let mut ctx = ExecContext::new(0.0, &opts_with_atlas);
        let err_miss = execute_laid_cast(
            &mut miss_then_hit,
            NEXT.0,
            None,
            Some(50_000.0),
            &[],
            true,
            Some(0.65),
            &mut ctx,
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(err_miss.contains("missed: the ship came down elsewhere"), "{err_miss}");
        assert_eq!(miss_then_hit.system_id(), BEYOND);
        assert_eq!(miss_then_hit.laid.torches, 3);

        // Follow-up short cast from BEYOND (0.001 ly out -> small scatter, ~100% chance) works with
        // the 3 remaining Torches (0 spare left after Throw 2) and lands cleanly in SYS-B.
        miss_then_hit.laid.misses = 0;
        miss_then_hit.laid.scatter_m = 100_000.0;
        let mut ctx2 = ExecContext::new(0.0, &opts_with_atlas);
        let done = execute_laid_cast(
            &mut miss_then_hit,
            NEXT.0,
            None,
            Some(50_000.0),
            &[],
            false,
            Some(0.65),
            &mut ctx2,
        )
        .await
        .expect("follow-up laid_cast from between stars must succeed with the 3 spare Torches");
        assert_eq!(miss_then_hit.system_id(), SYS_B);
        assert_eq!(done["torches_left"], json!(0.0));

        // 4. JSON round-trip + lint accept valid min_chance and reject out-of-range.
        let text = r#"{"name": "Far", "steps": [{"do": "laid_cast", "system": "SYS-B", "size_ls": 50000.0, "one_way": true, "min_chance": 0.65}]}"#;
        let doc = gmind_mission::mission::parse_mission_doc_str(text).unwrap();
        let lint = gmind_mission::lint::lint_single_order(&doc);
        assert!(!lint.has_errors(), "valid min_chance must pass lint: {:?}", lint.diagnostics);

        let bad_text = r#"{"name": "Bad", "steps": [{"do": "laid_cast", "system": "SYS-B", "min_chance": 0.0}]}"#;
        let bad_doc = gmind_mission::mission::parse_mission_doc_str(bad_text).unwrap();
        let bad_lint = gmind_mission::lint::lint_single_order(&bad_doc);
        assert!(
            bad_lint.diagnostics.iter().any(|d| d.code == "laid_cast_min_chance"),
            "{:?}",
            bad_lint.diagnostics
        );
    }

    #[tokio::test(start_paused = true)]
    async fn laid_cast_refuses_in_caustic_quote_and_flags_same_system_landing() {
        // 1. After missing into a 50,000 LS (~1.5e13 m) Caustic cell, if the game quotes the
        //    destination system at 1.2e13 m (inside the Caustic's 2.5-size edge), ready_to_lay
        //    must refuse BEFORE laying any Torches so the ship keeps its remaining Torches to leave.
        let mut game = ship();
        game.laid.torches = 15;
        game.laid.by_gates = false;
        game.laid.misses = 1;
        game.laid.scatter_m = 50_000.0 * LIGHT_SECOND_M * 0.212;
        game.laid.out_there = |command, args| match command {
            "get_ship_state" => Some(json!(BEYOND)),
            "get_map_info" if args["system"] == "" => Some(json!({
                "system_id": BEYOND,
                "title": "Caustic 1234567",
                "header": [{"text": "PRISTINE"}, {"text": "50,000 LS"}],
                "celestials": []
            })),
            "get_map_info" if args["system"] == "SYS-B" => Some(json!({
                "system_id": SYS_B,
                "title": "SYS-B",
                "header": [{"text": "PRISTINE"}, {"text": "32,000 LS"}],
                "celestials": []
            })),
            _ => Some(json!({"systems": []})),
        };
        let opts = options();
        let mut ctx = ExecContext::new(0.0, &opts);
        let err1 = execute_laid_cast(&mut game, NEXT.0, None, Some(32_000.0), &[], true, Some(0.70), &mut ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(err1.contains("missed: the ship came down elsewhere"), "{err1}");
        assert_eq!(game.system_id(), BEYOND);
        assert_eq!(game.laid.torches, 12);

        // Now in BEYOND at [1.2e12, 5.0e11, 0] (~1.3e12 m from Caustic origin), game quotes
        // SYS-B at 1.2e13 m (within Caustic 50,000 LS cell -> 2.5 * 1.5e13 m edge). Must refuse
        // without spending any of the 12 Torches.
        game.position = [1.2e12, 5.0e11, 0.0];
        game.laid.misses = 0;
        game.laid.scatter_m = 600_000.0;
        game.laid.distance_m = Some(1.2e13);
        let mut ctx2 = ExecContext::new(0.0, &opts);
        let err2 = execute_laid_cast(&mut game, NEXT.0, None, Some(32_000.0), &[], true, Some(0.70), &mut ctx2)
            .await
            .unwrap_err()
            .to_string();
        assert!(err2.contains("would stay inside the current"), "{err2}");
        assert_eq!(game.laid.torches, 12, "must not spend Torches on an in-Caustic quote");

        // Even if get_map_info returns no Caustic size, a quote within one target-system radius
        // (1.1e12 m <= 32,000 LS = 9.6e12 m) is still refused before laying Torches.
        game.laid.out_there = OUT_THERE[0].1;
        game.laid.distance_m = Some(1.1e12);
        let mut opts_atlas = options();
        let mut atlas = ghost_world::atlas::Atlas::default();
        atlas.system_mut(SYS_B).system_name = "SYS-B".into();
        opts_atlas.atlas = Some(atlas);
        let mut ctx3 = ExecContext::new(0.0, &opts_atlas);
        let err3 = execute_laid_cast(&mut game, NEXT.0, None, Some(32_000.0), &[], true, Some(0.70), &mut ctx3)
            .await
            .unwrap_err()
            .to_string();
        assert!(err3.contains("would stay inside the current"), "{err3}");
        assert_eq!(game.laid.torches, 12);

        // 2. If a cast to another system nonetheless lands back in the exact same solar_system_id
        //    (e.g. game server kept transit within_system=true), comes_down reports the fatal
        //    "stayed in system" error instead of generic miss so Session never repeats it.
        let mut mock = gmind_client::MockClient::new();
        gmind_testgame::seed_safe_space(&mut mock);
        mock.push_reply(
            "get_ship_state",
            json!({
                "in_space": true,
                "solar_system_id": BEYOND,
                "ball_id": "ship-101",
                "position": [1.2e12, 5.0e11, 0.0],
                "velocity": [0.0, 0.0, 0.0],
                "speed": 0.0
            }),
        );
        mock.set_default(
            "get_ship_state",
            json!({
                "in_space": true,
                "solar_system_id": BEYOND,
                "ball_id": "ship-101",
                "position": [-3.0e12, 1.0e13, 4.0e12],
                "velocity": [0.0, 0.0, 0.0],
                "speed": 0.0
            }),
        );
        mock.set_default(
            "get_cast_status",
            json!({
                "plotted": false,
                "charging": false,
                "phase": {"name": "landing", "left_s": 0.0, "within_system": true},
                "arrival": {"outcome": "arrived", "solar_system_id": SYS_B}
            }),
        );
        let from = gmind_mission::safety::read_safety_snapshot(&mut mock, &opts.limits).await.unwrap();
        let goal = Goal { label: "SYS-B".into(), to: Place::System { id: SYS_B, size_m: Some(9.6e12) } };
        let mut ctx4 = ExecContext::new(0.0, &opts);
        let err_same = comes_down(&mut mock, &goal, &from, &Value::Null, 5, &[], false, None, &mut ctx4)
            .await
            .unwrap_err()
            .to_string();
        assert!(err_same.contains("stayed in system"), "{err_same}");
    }

    #[tokio::test(start_paused = true)]
    async fn laid_cast_waits_for_active_landing_left_s_and_fails_immediately_on_fizzle() {
        // 1. wait_for_landing_done polls while phase.name == "landing" && phase.left_s > 0.0,
        //    and returns once left_s drops to 0.0 (idle steady state).
        let mut mock = gmind_client::MockClient::new();
        gmind_testgame::seed_safe_space(&mut mock);
        mock.push_reply(
            "get_cast_status",
            json!({"charging": false, "phase": {"name": "landing", "left_s": 2.8, "within_system": false}}),
        );
        mock.push_reply(
            "get_cast_status",
            json!({"charging": false, "phase": {"name": "landing", "left_s": 0.6, "within_system": false}}),
        );
        mock.set_default(
            "get_cast_status",
            json!({"charging": false, "phase": {"name": "landing", "left_s": 0.0, "within_system": false}}),
        );
        let opts = RunOptions { poll_interval: Duration::from_secs(1), ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &opts);
        wait_for_landing_done(&mut mock, &mut ctx).await.unwrap();
        let status_polls = mock
            .history()
            .iter()
            .filter(|c| c.command == "get_cast_status")
            .count();
        assert_eq!(status_polls, 3, "must wait until landing left_s hits 0.0, got {status_polls}");

        // 2. When left_s is already 0.0 (idle steady state), wait_for_landing_done returns in 1 poll.
        let mut idle = gmind_client::MockClient::new();
        gmind_testgame::seed_safe_space(&mut idle);
        idle.set_default(
            "get_cast_status",
            json!({"charging": false, "phase": {"name": "landing", "left_s": 0.0, "within_system": false}}),
        );
        let mut ctx_idle = ExecContext::new(0.0, &opts);
        wait_for_landing_done(&mut idle, &mut ctx_idle).await.unwrap();
        let idle_polls = idle
            .history()
            .iter()
            .filter(|c| c.command == "get_cast_status")
            .count();
        assert_eq!(idle_polls, 1, "steady-state left_s == 0.0 must not block");

        // 3. comes_down fails immediately when a Cast Torch formation fizzle game_message arrives,
        //    instead of polling for minutes on charging=false + phase=landing left_s=0.0.
        struct FizzleMock {
            inner: gmind_client::MockClient,
            fizzle: &'static str,
        }
        impl GhostClient for FizzleMock {
            type Beside = gmind_client::MockClient;
            async fn call(&mut self, command: &str, arguments: Value) -> Result<Value> {
                self.inner.call(command, arguments).await
            }
            async fn beside(&self) -> Result<Self::Beside> {
                self.inner.beside().await
            }
            fn holds_lease(&self) -> bool { true }
            async fn try_claim(&mut self, id: &str, ttl: u32) -> Result<Value> {
                self.inner.try_claim(id, ttl).await
            }
            async fn release(&mut self) -> Result<()> { self.inner.release().await }
            async fn wait_event(&mut self, names: &[&str], timeout: Duration) -> Result<Option<Value>> {
                self.inner.wait_event(names, timeout).await
            }
            fn recent_events(&self, name: &str, _within: Duration) -> Option<Vec<Value>> {
                if name == "game_message" {
                    Some(vec![json!({"payload": {"kind": "notify", "text": self.fizzle}})])
                } else {
                    Some(Vec::new())
                }
            }
            fn kept(&mut self) -> Option<gmind_client::KeptGuard<'_>> { None }
            fn since_landing(&self) -> Option<Duration> { None }
            fn set_harmless(&self, _: std::collections::HashSet<String>) {}
            fn is_in_front(&self) -> Option<bool> { None }
        }

        let mut inner = gmind_client::MockClient::new();
        gmind_testgame::seed_safe_space(&mut inner);
        inner.set_default(
            "get_ship_state",
            json!({
                "in_space": true,
                "solar_system_id": BEYOND,
                "ball_id": "ship-202",
                "position": [1.0e12, 0.0, 0.0],
                "velocity": [0.0, 0.0, 0.0],
                "speed": 0.0
            }),
        );
        inner.set_default(
            "get_cast_status",
            json!({
                "plotted": false,
                "charging": false,
                "phase": {"name": "landing", "left_s": 0.0, "within_system": false},
                "arrival": {"outcome": "arrived", "solar_system_id": SYS_A}
            }),
        );
        let mut fm = FizzleMock {
            inner,
            fizzle: "The Cast Torch formation fizzled: This ship is still landing from its last cast",
        };
        let from = gmind_mission::safety::read_safety_snapshot(&mut fm, &opts.limits).await.unwrap();
        let goal = Goal { label: "SYS-B".into(), to: Place::System { id: SYS_B, size_m: Some(9.6e12) } };
        let mut ctx_f = ExecContext::new(0.0, &opts);
        let err = comes_down(&mut fm, &goal, &from, &Value::Null, 200, &[], false, Some(Instant::now()), &mut ctx_f)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("fizzled") && err.contains("still landing"), "{err}");
        let status_calls = fm
            .inner
            .history()
            .iter()
            .filter(|c| c.command == "get_cast_status")
            .count();
        assert_eq!(status_calls, 0, "fizzle must abort before entering get_cast_status wait loop");
    }

    #[tokio::test(start_paused = true)]
    async fn laid_cast_refuses_point_predicted_above_800k_by_atlas_before_laying_torches() {
        let mut atlas = ghost_world::Atlas::default();
        let sys = atlas.system_mut(100);
        sys.record_stars(&[[0.0, 0.0, 0.0]], 1_000);
        sys.frostline_m = Some(1.0e11);

        let mut client = gmind_client::MockClient::new();
        gmind_testgame::seed_safe_space(&mut client);
        client.set_default(
            "get_ship_state",
            json!({
                "in_space": true,
                "solar_system_id": 100,
                "ball_id": "self",
                "position": [1.0e11, 0.0, 0.0],
                "velocity": [0.0, 0.0, 0.0],
                "speed": 0.0
            }),
        );
        client.set_default("get_temperature", json!({"external": 15.0, "internal": 60.0, "overheat_at": 500.0}));
        client.set_default(
            "get_map_info",
            json!({
                "system_id": 100,
                "title": "TEST-SYS",
                "header": [{"text": "1000 LS"}],
                "celestials": [{"name": "Star"}]
            }),
        );
        client.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 1, "type_name": "Cast Torch", "quantity": 6.0}]}),
        );
        client.set_default(
            "get_cast_status",
            json!({"plotted": false, "charging": false, "arrival": {}}),
        );
        client.set_default(
            "get_cast_quote",
            json!({
                "castable": true,
                "arrival": 1.0,
                "landing_spread": 2.0e8,
                "distance": 9.855e10,
                "temperature_k": 60.0,
                "heat_k": 90.0,
                "heat_limit_k": 800.0
            }),
        );

        let opts = RunOptions {
            atlas: Some(atlas),
            ..RunOptions::default()
        };
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = execute_laid_cast(
            &mut client,
            None,
            Some([1.45e9, 0.0, 0.0]),
            None,
            &[],
            true,
            None,
            &mut ctx,
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("extreme star heat"),
            "expected star-heat refusal before laying torches, got: {err}"
        );
        assert!(
            client.history().iter().all(|c| c.command != "deploy_cast"),
            "must never deploy Cast Torches into star heat"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn laid_cast_refuses_charge_need_above_torch_capacity_before_deploy_and_allows_below() {
        use ghost_world::cast::LIGHT_YEAR_M;

        // 1. Castable quote with charge_need (2,739 MJ at 84 ly) above 3 Torches' capacity
        //    (3 x 138 MJ = 414 MJ): refuses before any deploy_cast, names the reach (~12.1 ly),
        //    required casts (7) and Torches (21), and classifies as way_blocked (not low_capacitor).
        let mut heavy = ship();
        heavy.laid.distance_m = Some(84.0 * LIGHT_YEAR_M);
        heavy.laid.quote_charge_need_mj = Some(2_739.0);
        heavy.laid.torch_capacity_mj = 138.0;
        let opts = options();
        let mut ctx = ExecContext::new(0.0, &opts);
        let err = execute_laid_cast(&mut heavy, NEXT.0, NEXT.1, None, &[], true, None, &mut ctx)
            .await
            .unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains(LAID_CAST_TORCH_REACH_PREFIX), "{msg}");
        assert!(msg.contains("2739.0 MJ"), "{msg}");
        assert!(msg.contains("414.0 MJ"), "{msg}");
        assert!(msg.contains("12.1 ly"), "expected single-cast reach ~12.1 ly: {msg}");
        assert!(msg.contains("7 casts"), "expected ~7 casts: {msg}");
        assert!(msg.contains("21 Torches"), "expected 21 Torches: {msg}");
        assert_eq!(heavy.calls.get("charge_torches").copied().unwrap_or(0), 1);
        assert_eq!(heavy.calls.get("deploy_cast").copied().unwrap_or(0), 0);
        assert!(heavy.laid.laid.is_empty());
        assert_eq!(
            gmind_spec::script_ipc::classify_reason(&msg),
            "way_blocked",
            "Torch capacity refusal must not classify as low_capacitor: {msg}"
        );

        // 2. Torch capacity comes from charge_torches, not a constant: with 200 MJ Torches
        //    (600 MJ across 3), a 550 MJ cast is laid as before while a 650 MJ cast is refused.
        let mut fits = ship();
        fits.laid.distance_m = Some(30.0 * LIGHT_YEAR_M);
        fits.laid.quote_charge_need_mj = Some(550.0);
        fits.laid.torch_capacity_mj = 200.0;
        let mut ctx_fits = ExecContext::new(0.0, &opts);
        let out = execute_laid_cast(&mut fits, NEXT.0, NEXT.1, None, &[], true, None, &mut ctx_fits)
            .await
            .expect("550 MJ cast must succeed with 3 x 200 MJ Torches");
        assert_eq!(out["legs"], json!(1));
        assert_eq!(fits.calls.get("deploy_cast").copied().unwrap_or(0), 1);
        assert_eq!(fits.laid.laid.len(), 1);

        let mut over = ship();
        over.laid.distance_m = Some(30.0 * LIGHT_YEAR_M);
        over.laid.quote_charge_need_mj = Some(650.0);
        over.laid.torch_capacity_mj = 200.0;
        let mut ctx_over = ExecContext::new(0.0, &opts);
        let err_over =
            execute_laid_cast(&mut over, NEXT.0, NEXT.1, None, &[], true, None, &mut ctx_over)
                .await
                .unwrap_err();
        assert!(format!("{err_over:#}").contains("600.0 MJ"), "{err_over:#}");
        assert_eq!(over.calls.get("deploy_cast").copied().unwrap_or(0), 0);

        // 3. Raw RefuseReachCistern from deploy_cast refuses immediately and does not classify
        //    as low_capacitor.
        let mut cistern = ship();
        cistern.laid.deploy_error = Some(
            "Your Capacitors cannot hold enough energy for this cast (RefuseReachCistern)".into(),
        );
        let mut ctx_cistern = ExecContext::new(0.0, &opts);
        let err_cistern = execute_laid_cast(
            &mut cistern,
            NEXT.0,
            NEXT.1,
            None,
            &[],
            true,
            None,
            &mut ctx_cistern,
        )
        .await
        .unwrap_err();
        let cistern_msg = format!("{err_cistern:#}");
        assert!(cistern_msg.contains("RefuseReachCistern"), "{cistern_msg}");
        assert_eq!(cistern.calls.get("deploy_cast").copied().unwrap_or(0), 1);
        assert_eq!(
            gmind_spec::script_ipc::classify_reason(&cistern_msg),
            "way_blocked",
            "RefuseReachCistern must not classify as low_capacitor: {cistern_msg}"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn laid_cast_from_caustic_checks_star_map_and_known_star_heat() {
        use gmind_client::MockClient;

        const LY_M: f64 = gmind_mission::daemon::LIGHT_YEAR_M;
        const SYS_HOT: u64 = 30_000_009;
        const CAUSTIC_FROM: u64 = 39_000_101;
        const CAUSTIC_TO: u64 = 39_000_102;

        struct CausticClient {
            mock: MockClient,
            landed: bool,
            plot_replies: std::collections::BTreeMap<u64, Result<Value, String>>,
            quote_distances: std::collections::BTreeMap<u64, f64>,
            hop_spread_m: f64,
            known_systems_reply: Result<Value, String>,
            calls: Vec<(String, Value)>,
        }

        impl CausticClient {
            fn new(
                hop_spread_m: f64,
                known_systems_reply: Result<Value, String>,
            ) -> Self {
                let mut mock = MockClient::new();
                mock.set_default(
                    "get_temperature",
                    json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
                );
                mock.set_default(
                    "get_vitals",
                    json!({"hull_hp": 2100.0, "hull_damage": 0.0, "capacitor": 4114.0, "capacitor_capacity": 4114.0, "fuel": 9000.0}),
                );
                mock.set_default(
                    "get_shell_status",
                    json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
                );
                mock.set_default("list_abilities", json!({"ship_powered": true, "modules": []}));
                mock.set_default("list_modules", json!({"modules": []}));
                mock.set_default("get_flight_input", json!({"throttle": 0.0}));
                mock.set_default("list_ships", json!({"ships": []}));
                mock.set_default("list_landmarks", json!({"landmarks": []}));
                mock.set_default("list_nearby", json!({"objects": []}));
                mock.set_default(
                    "list_cargo",
                    json!({"items": [{"item_id": 5001, "type_name": "Cast Torch", "quantity": 9.0, "volume": 20.0}]}),
                );
                mock.set_default(
                    "get_map_info",
                    json!({
                        "system_id": CAUSTIC_FROM,
                        "title": "Caustic 39000101",
                        "header": [{"text": "PRISTINE"}, {"text": "50,000 LS"}],
                        "celestials": []
                    }),
                );
                mock.set_default("cast_abort", json!({"aborted": "plot"}));
                mock.set_default(
                    "charge_torches",
                    json!({"torches": [
                        {"item_id": 1, "capacity": 138.0, "charge": 138.0},
                        {"item_id": 2, "capacity": 138.0, "charge": 138.0},
                        {"item_id": 3, "capacity": 138.0, "charge": 138.0}
                    ]}),
                );
                Self {
                    mock,
                    landed: false,
                    plot_replies: std::collections::BTreeMap::new(),
                    quote_distances: std::collections::BTreeMap::new(),
                    hop_spread_m,
                    known_systems_reply,
                    calls: Vec::new(),
                }
            }
        }

        impl GhostClient for CausticClient {
            type Beside = <MockClient as GhostClient>::Beside;
            async fn beside(&self) -> anyhow::Result<Self::Beside> {
                self.mock.beside().await
            }
            fn holds_lease(&self) -> bool {
                self.mock.holds_lease()
            }
            async fn try_claim(&mut self, goal_id: &str, priority: u32) -> anyhow::Result<Value> {
                self.mock.try_claim(goal_id, priority).await
            }
            async fn release(&mut self) -> anyhow::Result<()> {
                self.mock.release().await
            }
            async fn wait_event(&mut self, names: &[&str], timeout: Duration) -> anyhow::Result<Option<Value>> {
                self.mock.wait_event(names, timeout).await
            }
            fn kept(&mut self) -> Option<gmind_client::KeptGuard<'_>> {
                self.mock.kept()
            }
            fn since_landing(&self) -> Option<Duration> {
                self.mock.since_landing()
            }
            fn recent_events(&self, name: &str, within: Duration) -> Option<Vec<Value>> {
                self.mock.recent_events(name, within)
            }
            fn set_harmless(&self, ids: std::collections::HashSet<String>) {
                self.mock.set_harmless(ids);
            }
            fn is_in_front(&self) -> Option<bool> {
                self.mock.is_in_front()
            }
            async fn call(&mut self, command: &str, arguments: Value) -> anyhow::Result<Value> {
                self.calls.push((command.to_owned(), arguments.clone()));
                match command {
                    "get_ship_state" => Ok(if self.landed {
                        json!({
                            "in_space": true, "docked": false,
                            "ball_id": "self-2", "ship_item_id": 100,
                            "solar_system_id": CAUSTIC_TO,
                            "position": [1.0e11, 2.0e11, 3.0e11],
                            "speed": 0.0, "max_speed": 100.0
                        })
                    } else {
                        json!({
                            "in_space": true, "docked": false,
                            "ball_id": "self-1", "ship_item_id": 100,
                            "solar_system_id": CAUSTIC_FROM,
                            "position": [0.0, 0.0, 0.0],
                            "speed": 0.0, "max_speed": 100.0
                        })
                    }),
                    "list_known_systems" => {
                        if arguments["max_jumps"].as_u64().is_some_and(|j| j > 0) {
                            return Ok(json!({"here": {"id": CAUSTIC_FROM}, "systems": []}));
                        }
                        match &self.known_systems_reply {
                            Ok(v) => Ok(v.clone()),
                            Err(msg) => anyhow::bail!("{msg}"),
                        }
                    }
                    "get_cast_quote" => {
                        let tid = arguments["target_id"].as_u64().unwrap_or(0);
                        let dist = if tid == 0 {
                            arguments["distance"].as_f64().unwrap_or(13.0 * LY_M)
                        } else {
                            self.quote_distances.get(&tid).copied().unwrap_or(13.0 * LY_M)
                        };
                        Ok(json!({
                            "castable": true,
                            "arrival": 1.0,
                            "landing_spread": self.hop_spread_m,
                            "distance": dist,
                            "charge_need": 400.0,
                            "temperature_k": 40.0,
                            "heat_k": 80.0,
                            "heat_limit_k": 800.0
                        }))
                    }
                    "cast_plot" => {
                        let tid = arguments["target_id"].as_u64().unwrap_or(0);
                        match self.plot_replies.get(&tid) {
                            Some(Ok(v)) => Ok(v.clone()),
                            Some(Err(msg)) => anyhow::bail!("{msg}"),
                            None => anyhow::bail!("RefuseNoCastingVector"),
                        }
                    }
                    "deploy_cast" => {
                        self.landed = true;
                        Ok(json!({"laid": true, "lanterns": [1, 2, 3]}))
                    }
                    "get_cast_status" => Ok(if self.landed {
                        json!({
                            "plotted": false, "charging": false,
                            "phase": {"name": "landing", "left_s": 0.0, "within_system": false},
                            "arrival": {"outcome": "arrived", "solar_system_id": CAUSTIC_TO}
                        })
                    } else {
                        json!({"plotted": false, "charging": false, "arrival": null})
                    }),
                    _ => self.mock.call(command, arguments).await,
                }
            }
        }

        let point_13_ly = [13.0 * LY_M, 0.0, 0.0];

        // 1. From a Caustic where every star on the map is far away (nearest 25 ly), a 13 ly
        //    point cast counts as cold and is laid without plotting any star.
        let mut far_stars = CausticClient::new(
            3.7e11,
            Ok(json!({
                "here": {"id": CAUSTIC_FROM, "name": "Caustic 39000101"},
                "total_matching": 2,
                "systems": [
                    {"id": SYS_A, "name": "SYS-A", "distance_ly": 25.0, "stargate_jumps": null},
                    {"id": SYS_B, "name": "SYS-B", "distance_ly": 78.0, "stargate_jumps": null}
                ]
            })),
        );
        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let mut ctx = ExecContext::new(0.0, &opts);
        let done = execute_laid_cast(&mut far_stars, None, Some(point_13_ly), None, &[], false, None, &mut ctx)
            .await
            .expect("13 ly Caustic hop clear of all mapped stars must lay");
        assert_eq!(done["legs"], json!(1));
        assert_eq!(far_stars.calls.iter().filter(|(c, _)| c == "deploy_cast").count(), 1);
        assert!(
            far_stars.calls.iter().all(|(c, _)| c != "cast_plot"),
            "stars ruled out by distance must not call cast_plot"
        );

        // 2. Origin star SYS-A is 13.0 ly BEHIND the ship (direction [-1, 0, 0]), while aim point
        //    is 13.0 ly ahead ([+1, 0, 0], 26 ly from SYS-A): plot + abort settles direction and lays.
        let mut behind_star = CausticClient::new(
            3.7e11,
            Ok(json!({
                "here": {"id": CAUSTIC_FROM, "name": "Caustic 39000101"},
                "total_matching": 2,
                "systems": [
                    {"id": SYS_A, "name": "SYS-A", "distance_ly": 13.0, "stargate_jumps": null},
                    {"id": SYS_B, "name": "SYS-B", "distance_ly": 76.0, "stargate_jumps": null}
                ]
            })),
        );
        behind_star.quote_distances.insert(SYS_A, 13.0 * LY_M);
        behind_star.plot_replies.insert(
            SYS_A,
            Ok(json!({
                "plotted": true,
                "plot": {
                    "direction": [-1.0, 0.0, 0.0],
                    "quote": {"distance": 13.0 * LY_M}
                }
            })),
        );
        let mut ctx2 = ExecContext::new(0.0, &opts);
        let done2 = execute_laid_cast(&mut behind_star, None, Some(point_13_ly), None, &[], false, None, &mut ctx2)
            .await
            .expect("13 ly hop away from origin star 13 ly behind must lay");
        assert_eq!(done2["legs"], json!(1));
        assert_eq!(behind_star.calls.iter().filter(|(c, _)| c == "deploy_cast").count(), 1);
        assert!(behind_star.calls.iter().any(|(c, a)| c == "cast_plot" && a["target_id"] == json!(SYS_A) && a["align"] == json!(false)));
        assert!(behind_star.calls.iter().any(|(c, _)| c == "cast_abort"));

        // 3. Point 13 ly away BESIDE hot star SYS-HOT (direction [+1, 0, 0], 1e10 m off star,
        //    spread 1e9 m, frostline 3e11 m -> ~866 K > 800 K): refused with that star's heat.
        let mut hot_atlas = ghost_world::Atlas::default();
        let hsys = hot_atlas.system_mut(SYS_HOT);
        hsys.system_name = "SYS-HOT".into();
        hsys.stars = vec![[0.0, 0.0, 0.0]];
        hsys.frostline_m = Some(3.0e11);
        let hot_opts = RunOptions {
            atlas: Some(hot_atlas),
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        };
        let mut beside_hot = CausticClient::new(
            1.0e9,
            Ok(json!({
                "here": {"id": CAUSTIC_FROM, "name": "Caustic 39000101"},
                "total_matching": 1,
                "systems": [
                    {"id": SYS_HOT, "name": "SYS-HOT", "distance_ly": 13.0, "stargate_jumps": null}
                ]
            })),
        );
        beside_hot.quote_distances.insert(SYS_HOT, 13.0 * LY_M);
        beside_hot.plot_replies.insert(
            SYS_HOT,
            Ok(json!({
                "plotted": true,
                "plot": {
                    "direction": [1.0, 0.0, 0.0],
                    "quote": {"distance": 13.0 * LY_M}
                }
            })),
        );
        let point_beside_hot = [13.0 * LY_M + 1.0e10, 0.0, 0.0];
        let mut ctx3 = ExecContext::new(0.0, &hot_opts);
        let err3 = execute_laid_cast(&mut beside_hot, None, Some(point_beside_hot), None, &[], false, None, &mut ctx3)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err3.contains("SYS-HOT") && err3.contains("866 K") && err3.contains("star heat"),
            "expected refusal naming SYS-HOT and its heat (~866 K), got: {err3}"
        );
        assert!(beside_hot.calls.iter().all(|(c, _)| c != "deploy_cast"));
        assert!(beside_hot.calls.iter().any(|(c, _)| c == "cast_abort"));

        // 4. Star in the 13 ly shell cannot be plotted -> refused naming that star.
        let mut unplottable = CausticClient::new(
            3.7e11,
            Ok(json!({
                "here": {"id": CAUSTIC_FROM, "name": "Caustic 39000101"},
                "total_matching": 1,
                "systems": [
                    {"id": SYS_A, "name": "SYS-A", "distance_ly": 13.0, "stargate_jumps": null}
                ]
            })),
        );
        unplottable.quote_distances.insert(SYS_A, 13.0 * LY_M);
        let mut ctx4 = ExecContext::new(0.0, &opts);
        let err4 = execute_laid_cast(&mut unplottable, None, Some(point_13_ly), None, &[], false, None, &mut ctx4)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err4.contains("arrival external temperature is unknown") && err4.contains("SYS-A"),
            "expected unplottable shell refusal naming SYS-A, got: {err4}"
        );
        assert!(unplottable.calls.iter().all(|(c, _)| c != "deploy_cast"));

        // 5. Star in the 13 ly shell is beside aim point, but its frostline is unknown in atlas -> refused.
        let mut uncalibrated = CausticClient::new(
            1.0e9,
            Ok(json!({
                "here": {"id": CAUSTIC_FROM, "name": "Caustic 39000101"},
                "total_matching": 1,
                "systems": [
                    {"id": SYS_HOT, "name": "SYS-HOT", "distance_ly": 13.0, "stargate_jumps": null}
                ]
            })),
        );
        uncalibrated.quote_distances.insert(SYS_HOT, 13.0 * LY_M);
        uncalibrated.plot_replies.insert(
            SYS_HOT,
            Ok(json!({
                "plotted": true,
                "plot": {
                    "direction": [1.0, 0.0, 0.0],
                    "quote": {"distance": 13.0 * LY_M}
                }
            })),
        );
        let mut ctx5 = ExecContext::new(0.0, &opts);
        let err5 = execute_laid_cast(&mut uncalibrated, None, Some(point_beside_hot), None, &[], false, None, &mut ctx5)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err5.contains("arrival external temperature is unknown") && err5.contains("SYS-HOT"),
            "expected unknown-frostline refusal naming SYS-HOT, got: {err5}"
        );
        assert!(uncalibrated.calls.iter().all(|(c, _)| c != "deploy_cast"));

        // 6. Without any star map (list_known_systems fails OR empty), the old refusal stays.
        for no_map_reply in [
            Err("not_on_map".to_owned()),
            Ok(json!({"here": {"id": CAUSTIC_FROM}, "systems": []})),
        ] {
            let mut no_map = CausticClient::new(3.7e11, no_map_reply);
            let mut ctx6 = ExecContext::new(0.0, &opts);
            let err6 = execute_laid_cast(&mut no_map, None, Some(point_13_ly), None, &[], false, None, &mut ctx6)
                .await
                .unwrap_err()
                .to_string();
            assert!(
                err6.contains("arrival external temperature is unknown (no star frostline in atlas/landmarks or map info)"),
                "without star map, old refusal must stay, got: {err6}"
            );
            assert!(no_map.calls.iter().all(|(c, _)| c != "deploy_cast"));
        }

        // 7. Truncated star map that stops short of cast reach -> refused fail-closed.
        let mut truncated = CausticClient::new(
            3.7e11,
            Ok(json!({
                "here": {"id": CAUSTIC_FROM, "name": "Caustic 39000101"},
                "total_matching": 100,
                "systems": [
                    {"id": SYS_A, "name": "SYS-A", "distance_ly": 10.0, "stargate_jumps": null}
                ]
            })),
        );
        let mut ctx7 = ExecContext::new(0.0, &opts);
        let err7 = execute_laid_cast(&mut truncated, None, Some(point_13_ly), None, &[], false, None, &mut ctx7)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err7.contains("arrival external temperature is unknown") && err7.contains("short of"),
            "truncated star map short of cast reach must refuse, got: {err7}"
        );
        assert!(truncated.calls.iter().all(|(c, _)| c != "deploy_cast"));
    }
}

mod home_tests {
    use anyhow::{Result, bail};
    use ghost_world::shapes::{Vec3, dot, norm, normalize, scale, sub};
    use gmind_client::GhostClient;
    use gmind_mission::exec::ExecContext;
    use gmind_mission::exec::escape::Interrupted;
    use gmind_mission::exec::nav::NoWay;
    use gmind_mission::fuel::FuelHeadroom;
    use gmind_mission::runner::RunOptions;
    use gmind_mission::safety::{SafetyLimits, SafetySnapshot, read_safety_snapshot};
    use gmind_mission::step::{MissionStep, Step};
    use serde_json::{Value, json};
    use std::sync::Arc;
    use std::time::Duration;
    use tokio::time::Instant;
    use gmind_mission::exec::home::*;
    use gmind_testgame::leap_game::LeapGame;
    use gmind_mission::overlay::{AvoidZone, LocalOverlay};
    use gmind_mission::resolve::add;
    use gmind_mission::runner::run_mission;
    use gmind_mission::step::parse_mission_str;
    use gmind_client::MockClient;

    #[tokio::test(start_paused = true)]
    async fn no_step_goes_into_an_avoid_zone_of_this_system_but_the_way_home_does() {
        let den = [900_000.0, 0.0, 0.0];
        let to_den = r#""point": [900000.0, 0.0, 0.0]"#;
        for (step, from_m, more) in [
            ("flight", 400_000.0, format!(r#""to": "point", {to_den}"#)),
            ("flight", 8_000.0, format!(r#""to": "point", {to_den}"#)),
            ("cast", 400_000.0, format!(r#"{to_den}, "refuel": false"#)),
            ("wreck_round", 90_000.0, format!(r#""lookouts": [{{{to_den}, "beacons": []}}]"#)),
        ] {
            let here = [900_000.0 - from_m, 0.0, 0.0];
            for (system, home, goes) in
                [(30_000_001, false, false), (30_000_001, true, true), (30_000_002, false, true)]
            {
                let zone = AvoidZone {
                    name: "Den".into(),
                    solar_system_id: Some(system),
                    position: add(den, [0.0, 30_000.0, 0.0]),
                    radius_m: 35_000.0,
                };
                let options = RunOptions { exempt_from_bingo: home, ..RunOptions::out_of(vec![zone]) };
                let steps = parse_mission_str(&format!(r#"[{{"do": "{step}", {more}}}]"#)).unwrap();
                let mut game = LeapGame::new(here, den, 40.0);
                let ended = Box::pin(run_mission(&mut game, &steps, &options)).await;
                if goes {
                    ended.unwrap();
                    let left_m = norm(sub(den, game.position));
                    assert!(left_m < 2_100.0, "{step} ended {left_m:.0} m from its destination");
                } else {
                    let why = format!("{:#}", ended.unwrap_err());
                    assert!(why.contains("30.0 km from local avoid zone \"Den\""), "{step}: {why}");
                    assert_eq!((game.position, game.casts.len()), (here, 0), "{step}");
                }
            }
        }
    }

    /// Scripted trip home for `go_home`: two Stargate hops, then a cast to `home_point`.
    fn two_hop_trip_home() -> (MockClient, RunOptions) {
        let mut client = MockClient::new();
        client.set_default(
            "get_temperature",
            json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
        );
        client.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
        client.set_default(
            "get_vitals",
            json!({"hull_hp": 2100.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 257.0, "fuel": 650.0}),
        );
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default("list_cargo", json!({"items": []}));
        client.set_default("get_flight_input", json!({"guided": {"flight": null}}));
        client.set_default("get_direction", json!({"direction": [1.0, 0.0, 0.0], "distance": 500.0, "centre_distance": 500.0}));
        client.set_default("get_cast_quote", json!({"castable": true, "arrival": 1.0, "fuel_kg": 170.0, "landing_spread": 40.0, "external_k": 2.7}));
        client.set_default("cast_plot", json!({"ok": true}));
        client.set_default("cast_commit", json!({"ok": true}));
        client.set_default("jump", json!({"ok": true}));
        client.set_default("fly_to", json!({"ok": true}));
        client.set_default("stop", json!({"ok": true}));
        client.set_default(
            "list_cast_targets",
            json!({"targets": [
                {"kind": "site", "name": "SYS-MID", "target_id": 60000010, "distance": 1.0e11},
                {"kind": "site", "name": "SYS-HOME", "target_id": 60000020, "distance": 1.0e11}
            ]}),
        );
        client.set_default(
            "list_overview",
            json!({"objects": [
                {"ball_id": "gate-mid", "type_name": "Stargate", "name": "Stargate (SYS-MID)", "distance": 500.0},
                {"ball_id": "gate-home", "type_name": "Stargate", "name": "Stargate (SYS-HOME)", "distance": 500.0}
            ]}),
        );
        client.set_default(
            "list_nearby",
            json!({"objects": [
                {"ball_id": "gate-mid", "type_name": "Stargate", "name": "Stargate (SYS-MID)", "distance": 500.0},
                {"ball_id": "gate-home", "type_name": "Stargate", "name": "Stargate (SYS-HOME)", "distance": 500.0}
            ]}),
        );
        for _ in 0..3 {
            client.push_reply(
                "get_cast_status",
                json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": true, "off_rad": 0.0001}}),
            );
            client.push_reply(
                "get_cast_status",
                json!({"arrival": {"outcome": "arrived"}, "charging": false, "phase": null, "plot": null}),
            );
        }
        client.set_default(
            "get_cast_status",
            json!({"arrival": {"outcome": "arrived"}, "charging": false, "phase": null, "plot": null}),
        );
        client.push_reply(
            "list_known_systems",
            json!({
                "here": {"id": 30_000_003, "name": "SYS-FAR"},
                "systems": [{"id": 30_000_001, "name": "SYS-HOME", "stargate_jumps": 2, "via": ["SYS-MID"]}]
            }),
        );
        client.set_default(
            "list_known_systems",
            json!({
                "here": {"id": 30_000_002, "name": "SYS-MID"},
                "systems": [{"id": 30_000_001, "name": "SYS-HOME", "stargate_jumps": 1, "via": []}]
            }),
        );

        let sys3 = json!({"in_space": true, "ball_id": "self-3", "solar_system_id": 30_000_003, "position": [0.0, 0.0, 0.0], "speed": 0.0});
        let sys2 = json!({"in_space": true, "ball_id": "self-2", "solar_system_id": 30_000_002, "position": [0.0, 0.0, 0.0], "speed": 0.0});
        let sys1_far = json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 30_000_001, "position": [500_000.0, 0.0, 0.0], "speed": 0.0});
        let sys1_home = json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 30_000_001, "position": [10_000.0, 0.0, 0.0], "speed": 0.0});
        // Ship reads per leg: each jump moves the ship one system on, and the last cast takes it home.
        for (state, reads) in [(sys3, 5), (sys2, 6), (sys1_far, 4)] {
            for _ in 0..reads {
                client.push_reply("get_ship_state", state.clone());
            }
        }
        client.set_default("get_ship_state", sys1_home);

        let mut overlay = LocalOverlay::default();
        overlay.fuel.home_system_id = Some(30_000_001);
        overlay.fuel.home_system_name = Some("SYS-HOME".into());
        overlay.fuel.home_point = Some([10_000.0, 0.0, 0.0]);
        overlay.fuel.bingo_enforce = Some(true);
        (client, RunOptions { poll_interval: Duration::ZERO, ..RunOptions::by(overlay) })
    }

    #[tokio::test]
    async fn go_home_routes_two_gate_hops_via_list_known_systems_and_casts_to_home_point() {
        let (mut client, opts) = two_hop_trip_home();

        let out = execute_go_home(&mut client, None, None, None, false, true, 0.0, &opts)
            .await
            .expect("go_home must plan 2 gate hops and cast to home_point without self-blocking on bingo");
        assert_eq!(out["hops_jumped"], json!(2));
        assert_eq!(out["route_taken"], json!(["SYS-MID", "SYS-HOME"]));
        assert_eq!(out["final_system_id"], json!(30_000_001));
        assert_eq!(out["shaded"], json!(true));
        let jumps: Vec<_> = client
            .history()
            .iter()
            .filter(|c| c.command == "jump")
            .map(|c| c.arguments["ball_id"].as_str().unwrap_or(""))
            .collect();
        assert_eq!(jumps, vec!["gate-mid", "gate-home"]);
        let last_plot = client.history().iter().rfind(|c| c.command == "cast_plot").unwrap();
        assert_eq!(last_plot.arguments["x"], json!(10_000.0), "the last cast must aim at home_point");
    }

    #[tokio::test]
    async fn go_home_in_a_stack_mission_casts_home_while_listed_and_stops_once_removed() {
        let dir = tempfile::tempdir().unwrap();
        let stack_path = dir.path().join("stack.toml");
        let list_only = |id: &str| {
            gmind_mission::stack::save_stack_file(
                &stack_path,
                &gmind_mission::stack::StackFile {
                    format: 1,
                    missions: vec![gmind_mission::stack::StackFileEntry {
                        assignment_id: None,
                        id: id.into(),
                        priority: 1,
                        path: "trip.json".into(),
                        params: std::collections::BTreeMap::new(),
                    }],
                },
            )
            .unwrap();
        };
        let calls = |client: &MockClient, command: &str| {
            client.history().iter().filter(|c| c.command == command).count()
        };

        // The manifest lists the mission that is running go_home: every cast must go through.
        list_only("home-run");
        let (mut client, mut opts) = two_hop_trip_home();
        opts.stack_file = Some(stack_path.clone());
        opts.active_goal_id = Some("home-run".into());
        let out = execute_go_home(&mut client, None, None, None, false, true, 0.0, &opts)
            .await
            .expect("go_home must finish while its mission is in the manifest");
        assert_eq!(out["final_system_id"], json!(30_000_001));
        assert_eq!(calls(&client, "cast_commit"), 3, "two gate casts and one to home_point");
        assert_eq!(calls(&client, "cast_abort"), 0);

        // Once that mission leaves the manifest, the first cast is dropped before it commits.
        list_only("another-mission");
        let (mut client, mut opts) = two_hop_trip_home();
        opts.stack_file = Some(stack_path.clone());
        opts.active_goal_id = Some("home-run".into());
        let err = execute_go_home(&mut client, None, None, None, false, true, 0.0, &opts)
            .await
            .expect_err("removing the running mission must interrupt go_home");
        assert!(
            format!("{err:#}").contains("mission \"home-run\" removed from stack manifest"),
            "{err:#}"
        );
        assert_eq!(calls(&client, "cast_commit"), 0);
        assert_eq!(calls(&client, "cast_abort"), 1);
        assert_eq!(calls(&client, "stop"), 1);
    }

    #[tokio::test]
    async fn plan_home_route_hops_falls_back_to_waypoint_route_and_atlas_bfs() {
        // Tier 2: list_known_systems omits home, add_waypoint + get_route resolves it and clears route.
        let mut client = MockClient::new();
        client.set_default("list_known_systems", json!({"here": {"id": 30_000_003}, "systems": []}));
        client.set_default("clear_route", json!({"ok": true}));
        client.set_default("add_waypoint", json!({"pending": true}));
        client.push_reply("get_route", json!({"jumps": []}));
        client.push_reply(
            "get_route",
            json!({"jumps": [
                {"id": 30_000_002, "name": "SYS-MID"},
                {"id": 30_000_001, "name": "SYS-HOME"}
            ]}),
        );
        let hops = plan_home_route_hops(
            &mut client,
            30_000_003,
            Some(30_000_001),
            None,
            None,
            Duration::ZERO,
        )
        .await
        .expect("tier 2 waypoint route must resolve home_system_id");
        assert_eq!(hops, vec!["SYS-MID", "SYS-HOME"]);
        assert_eq!(
            client
                .history()
                .iter()
                .filter(|c| c.command == "clear_route")
                .count(),
            2
        );

        // Tier 3: both star-map queries fail/empty -> local Atlas BFS provides the route.
        let mut offline_client = MockClient::new();
        offline_client.set_default("list_known_systems", json!({"systems": []}));
        offline_client.set_default("clear_route", json!({"ok": true}));
        offline_client.set_default("add_waypoint", json!({"pending": false}));
        offline_client.set_default("get_route", json!({"jumps": []}));
        let mut atlas = ghost_world::Atlas::default();
        atlas.record_gate_link(30_000_003, Some("SYS-FAR"), 30_000_002, Some("SYS-MID"), 1000);
        atlas.record_gate_link(30_000_002, Some("SYS-MID"), 30_000_001, Some("SYS-HOME"), 2000);
        let hops = plan_home_route_hops(
            &mut offline_client,
            30_000_003,
            Some(30_000_001),
            None,
            Some(&atlas),
            Duration::ZERO,
        )
        .await
        .expect("tier 3 atlas BFS must resolve multi-hop route");
        assert_eq!(hops, vec!["SYS-MID", "SYS-HOME"]);
    }

    #[tokio::test(start_paused = true)]
    async fn go_home_already_at_home_returns_immediately_and_rejects_removed_if_below_kg() {
        const HOME: [f64; 3] = [10_000.0, 0.0, 0.0];
        let steps = parse_mission_str(&json!([{"do": "flight", "to": "home", "point": HOME, "shade": true}]).to_string()).unwrap();
        let mut game = LeapGame::new(HOME, [500_000.0, 0.0, 0.0], 0.0);
        let report = run_mission(&mut game, &steps, &RunOptions::default()).await.unwrap();
        assert_eq!(report.steps.len(), 1);
        assert_eq!(report.steps[0].detail["already_home"], true);
        assert!(game.casts.is_empty());
        assert_eq!(game.position, HOME);

        assert!(
            parse_mission_str(&json!([{"do": "flight", "to": "home", "if_below_kg": 800.0, "point": HOME}]).to_string()).is_err(),
            "removed if_below_kg must be rejected as an unknown field"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn go_home_explicit_system_id_does_not_mix_overlay_home_name_or_point() {
        let mut overlay = LocalOverlay::default();
        overlay.fuel.home_system_name = Some("HOME-SYS".to_owned());
        overlay.fuel.home_point = Some([10_000.0, 0.0, 0.0]);
        let opts = RunOptions {
            overlay: std::sync::Arc::new(overlay),
            ..RunOptions::default()
        };
        let mut client = MockClient::new();
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "solar_system_id": 30_000_009, "position": [0.0, 0.0, 0.0], "speed": 0.0}),
        );
        client.set_default("get_shell_status", json!({"destroyed": false}));
        client.set_default("get_vitals", json!({"hull_hp": 1000.0, "hull_damage": 0.0, "capacitor": 200.0, "capacitor_capacity": 200.0, "fuel": 800.0}));
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default("get_temperature", json!({"internal": 40.0, "external": 40.0}));
        client.set_default("list_known_systems", json!({"systems": []}));
        client.set_default("clear_route", json!({"ok": true}));
        client.set_default("add_waypoint", json!({"pending": false}));
        client.set_default("get_route", json!({"jumps": []}));

        let err = execute_go_home(&mut client, Some(30_000_005), None, None, false, false, 0.0, &opts)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("id=30000005"), "must name requested system id: {err}");
        assert!(
            !err.contains("HOME-SYS"),
            "must not mix overlay home_system_name into explicit system_id target: {err}"
        );
        assert!(err.contains("laid_cast"), "must explain unbridged Stargate gap: {err}");
    }

    #[tokio::test(start_paused = true)]
    async fn go_home_waits_for_charging_cast_and_does_not_claim_already_home() {
        const HOME: [f64; 3] = [10_000.0, 0.0, 0.0];
        const FAR_AWAY: [f64; 3] = [250_000_000.0, 0.0, 0.0];
        let mut client = MockClient::new();
        gmind_testgame::seed_safe_space(&mut client);
        // First two cast_status reads show an active charging cast; third shows it has landed.
        client.push_reply(
            "get_cast_status",
            json!({"plotted": false, "charging": true, "phase": {"name": "charge", "left_s": 2.0}}),
        );
        client.push_reply(
            "get_cast_status",
            json!({"plotted": false, "charging": false, "phase": {"name": "transit", "left_s": 1.0}}),
        );
        client.set_default(
            "get_cast_status",
            json!({"plotted": false, "charging": false, "phase": null, "arrival": {"outcome": "off_target", "off_m": 200_000_000.0}}),
        );
        // First ship_state read shows the ship still at HOME while the cast is charging/transiting;
        // once the cast finishes, get_ship_state reports FAR_AWAY so go_home must NOT falsely
        // return already_home: true.
        client.push_reply(
            "get_ship_state",
            json!({"in_space": true, "solar_system_id": 30_000_001, "position": HOME, "speed": 0.0}),
        );
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "solar_system_id": 30_000_001, "position": FAR_AWAY, "speed": 0.0}),
        );
        client.set_default("list_abilities", json!({"modules": []}));
        client.set_default("list_modules", json!({"modules": []}));
        let opts = RunOptions {
            poll_interval: Duration::from_secs(1),
            ..RunOptions::default()
        };
        let res = execute_go_home(
            &mut client,
            Some(30_000_001),
            None,
            Some(HOME),
            false,
            false,
            0.0,
            &opts,
        )
        .await;
        let cast_status_polls = client
            .history()
            .iter()
            .filter(|c| c.command == "get_cast_status")
            .count();
        assert!(
            cast_status_polls >= 3,
            "go_home must wait until charging/transit cast finishes, saw {cast_status_polls} polls"
        );
        assert!(
            res.as_ref().is_err() || res.as_ref().unwrap()["already_home"] != true,
            "go_home must not claim already_home after cast carried ship away: {res:?}"
        );
    }
}

mod jump_tests {
    use gmind_mission::exec::cast::CAST_UNREACHABLE;
    use anyhow::{Result, bail};
    use ghost_world::shapes::{Vec3, dot, norm, normalize, scale, sub};
    use gmind_client::GhostClient;
    use gmind_mission::exec::ExecContext;
    use gmind_mission::exec::escape::Interrupted;
    use gmind_mission::exec::nav::NoWay;
    use gmind_mission::runner::RunOptions;
    use gmind_mission::safety::{SafetyLimits, SafetySnapshot, read_safety_snapshot};
    use gmind_mission::step::{MissionStep, Step};
    use serde_json::{Value, json};
    use std::sync::Arc;
    use std::time::Duration;
    use tokio::time::Instant;
    use gmind_mission::exec::jump::*;
    use gmind_testgame::leap_game::LeapGame;
    use gmind_mission::resolve::add;
    use gmind_mission::runner::run_mission;
    use gmind_mission::step::parse_mission_str;
    #[cfg(unix)]
    use gmind_mission::{exec::nav::WaypointDetourHook, overlay::AvoidZone};
    use gmind_client::MockClient;

    #[tokio::test(start_paused = true)]
    async fn a_jump_takes_at_most_one_flight_after_the_leap_and_ends_with_the_ship_in_the_next_system() {
        let gate = [500_000.0, 0.0, 0.0];
        let mut game = LeapGame::new([500_000.0, 0.0, 76_200.0], gate, 140.0);
        game.gate = Some((gate, 18_200.0));
        let jump = parse_mission_str(r#"[{"do": "jump", "gate_to": "SYS-B"}]"#).unwrap();
        run_mission(&mut game, &jump, &RunOptions::default()).await.unwrap();
        assert!(game.engaged.len() == 1 && game.flown_from.len() <= 2, "{:?}, {:?}", game.engaged, game.flown_from);
        assert_eq!(game.jump_stage(), 3, "ended {:.1} s after the order", game.time_s - game.jumped_s.unwrap());
    }

    #[test]
    fn a_jump_takes_a_cast_of_its_own_after_a_cast_to_another_gate() {
        let casts_after = |cast: Value, gate_to: Option<&str>| {
            let cast = parse_mission_str(&json!([cast]).to_string()).unwrap();
            casts_to_gate(gate_to, true, cast.iter().map(|before| &before.step))
        };
        let after_gate = |at: &str| casts_after(json!({"do": "cast", "gate_to": at}), Some("SYS-C"));
        assert_eq!(["SYS-C", "sys-c", "SYS-B"].map(after_gate), [false, false, true]);
        // The game casts to a gate, not to a ball.
        let to_point = json!({"do": "cast", "point": [9.0e9, 0.0, 0.0]});
        assert_eq!([Some("SYS-C"), None].map(|gate_to| casts_after(to_point.clone(), gate_to)), [true, false]);
    }

    #[test]
    fn a_way_through_gates_takes_one_cast_for_each() {
        let [jump, cast] = ["jump", "cast"].map(|what| move |gate: &str| json!({"do": what, "gate_to": gate}));
        for (steps, casts) in [
            (json!([jump("SYS-B"), jump("SYS-C")]), 2),
            (json!([cast("SYS-B"), {"do": "recharge", "to": 250}, jump("SYS-B"), jump("SYS-C")]), 2),
            (json!([{"do": "cast", "target_id": 9}, jump("SYS-B")]), 1),
            (json!([{"do": "cast", "point": [9.0e9, 0.0, 0.0]}, jump("SYS-B")]), 2),
            (json!([{"do": "jump", "target": "7001"}]), 0),
            (json!([cast("SYS-B"), {"do": "flight", "to": "home"}, jump("SYS-B")]), 5),
            (json!([{"do": "extract"}, {"do": "extract", "cast_away": false}, {"do": "wait", "seconds": 5}]), 1),
        ] {
            assert_eq!(most_casts(&parse_mission_str(&steps.to_string()).unwrap(), 3), casts, "{steps}");
        }
    }

    #[tokio::test]
    async fn a_gate_that_only_the_cast_targets_name_is_far() {
        let mut client = MockClient::new();
        client.set_default("list_overview", json!({"objects": []}));
        client.set_default(
            "list_cast_targets",
            json!({"targets": [{"kind": "site", "target_id": 9, "name": "Stargate (SYS-B)"}]}),
        );
        let gate = Gate::find(&mut client, Some("SYS-B"), None).await.unwrap();
        assert_eq!((gate.ball_id.clone(), gate.takes_cast().unwrap()), (None, true));
    }

    #[tokio::test(start_paused = true)]
    async fn a_jump_casts_once_to_a_gate_that_is_too_far_to_fly_to() {
        const NEAR_M: f64 = 400_000.0;
        const FAR_M: f64 = 2.0e9;
        const LANDS_M: f64 = 60_000.0;
        let gate = [500_000.0, 0.0, 0.0];
        let by_name = json!({"do": "jump", "gate_to": "SYS-B"});
        // The game casts to a gate, not to a ball.
        let by_ball = json!({"do": "jump", "target": "7001"});
        for (case, away_m, landing_m, short_m, jump, fuel_kg, casts, why) in [
            ("near", NEAR_M, LANDS_M, 0.0, &by_name, 900.0, 0, None),
            ("far", FAR_M, LANDS_M, 0.0, &by_name, 900.0, 1, None),
            ("far, and the cast breaks near its goal", FAR_M, LANDS_M, 282_000.0, &by_name, 900.0, 1, None),
            ("far, with the fuel in the hold", FAR_M, LANDS_M, 0.0, &by_name, 100.0, 1, None),
            ("far, and the cast ends far off", FAR_M, 700_000.0, 0.0, &by_name, 900.0, 1, Some(CAST_UNREACHABLE)),
            ("far, by its ball", FAR_M, LANDS_M, 0.0, &by_ball, 900.0, 0, Some("cast closer first")),
        ] {
            let mut game = LeapGame::new(add(gate, [0.0, 0.0, away_m]), gate, 140.0);
            (game.gate, game.gate_landing_m) = (Some((gate, 18_200.0)), landing_m);
            game.breaks_short_m = [short_m].into();
            (game.fuel_kg, game.tank_kg, game.hold_kg) = (fuel_kg, 999.0, 1_000.0 - fuel_kg);
            let jump = parse_mission_str(&json!([jump]).to_string()).unwrap();
            let done = run_mission(&mut game, &jump, &RunOptions::default()).await;
            assert_eq!(game.casts.len(), casts, "{case}");
            assert!(game.fuel_kg > 700.0, "{case}: {} kg left in the tank", game.fuel_kg);
            assert_eq!(game.jump_stage(), if why.is_none() { 3 } else { 0 }, "{case}");
            match (done, why) {
                (Ok(done), None) => assert_eq!(done.steps[0].detail["cast"].is_null(), casts == 0, "{case}"),
                (done, why) => {
                    let error = format!("{:#}", done.expect_err(case));
                    assert!(why.is_some_and(|why| error.contains(why)), "{case}: {error}");
                }
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_flight_across_the_system_is_refused_for_its_length_and_not_for_the_heat_on_it() {
        for system in [None, Some("SYS-A"), Some("30000001")] {
            let start = [500_000.0, 0.0, 0.0];
            let mut game = LeapGame::new(start, [500_000.0, 3_000.0, 0.0], 140.0);
            // (hot, and without the charge for a Leap, so that the whole way counts as flown on the engines)
            (game.sun_k, game.ship.internal_k, game.capacitor_mj) = (666.0, 400.0, 0.0);
            let mut step = json!({"do": "flight", "to": "point", "point": [1.4e12, 0.0, 0.0], "cast": false});
            if let Some(system) = system {
                step["system"] = json!(system);
            }
            let mission = parse_mission_str(&json!([step]).to_string()).unwrap();
            let refused = run_mission(&mut game, &mission, &RunOptions::default()).await;
            let error = format!("{:#}", refused.expect_err("nothing flies that far"));
            assert!(error.contains("cast closer first"), "{system:?}: {error}");
            assert!(game.flown_from.is_empty() && game.casts.is_empty(), "{system:?}: the ship set off");
        }
    }

    #[cfg(unix)]
    const CLEAR: &str = r#"echo {"kind":"clear"}"#;

    /// Jumps through a gate whose ball has this radius and is so far away, with a detour hook that runs `hook`.
    #[cfg(unix)]
    async fn jump_with(
        hook: &str,
        radius_m: f64,
        away_m: f64,
        set: impl FnOnce(&mut LeapGame, &mut RunOptions),
    ) -> LeapGame {
        let gate = [500_000.0, 0.0, 0.0];
        let mut game = LeapGame::new(add(gate, [0.0, 0.0, radius_m + away_m]), gate, 140.0);
        game.gate = Some((gate, radius_m));
        let detour_hook = Some(WaypointDetourHook::parse_spec(hook).unwrap());
        let mut options = RunOptions { detour_hook, ..RunOptions::default() };
        set(&mut game, &mut options);
        let jump = parse_mission_str(r#"[{"do": "jump", "gate_to": "SYS-B"}]"#).unwrap();
        run_mission(&mut game, &jump, &options).await.unwrap();
        assert_eq!(game.jump_stage(), 3, "{away_m} m from a ball of {radius_m} m");
        game
    }

    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn a_leap_to_a_gate_passes_beside_its_ball_and_the_ship_jumps_while_it_coasts() {
        for radius_m in [18_200.0, 6_000.0] {
            // A ship that slows down slowly brakes with a second Leap, for which it turns round.
            for (away_m, mass_kg, leaps) in
                [(14e3, 1.75e6, 1), (76e3, 1.75e6, 1), (330e3, 1.75e6, 1), (76e3, 2.5e6, 2), (330e3, 2.5e6, 2)]
            {
                let game = jump_with(CLEAR, radius_m, away_m, |game, _| game.mass_kg = mass_kg).await;
                let case = format!("{mass_kg} kg {away_m} m from a ball of {radius_m} m");
                assert_eq!((game.flown_from.len(), game.engaged.len()), (leaps, leaps), "{case}: turned for each Leap");
                let after_s = game.jumped_s.unwrap() - game.released[0].0;
                assert!(after_s < 12.0, "{case}: jumped {after_s:.1} s after the Leap");
                assert!((1_900.0..2_450.0).contains(&game.closest_m), "{case}: passed at {:.0} m", game.closest_m);
            }
        }
    }

    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn a_leap_that_runs_far_past_the_gate_never_comes_nearer_and_the_ship_flies_back() {
        // Also when the hook has no answer. (After the latest one the guided flight back ends 1.5 km from the ball.)
        for hook in [CLEAR, "false"] {
            for (order_s, nearest_m) in [(0.5, 1_900.0), (1.2, 1_900.0), (2.5, 1_490.0)] {
                let game = jump_with(hook, 18_200.0, 76_000.0, |game, _| game.order_s = order_s).await;
                let case = format!("hook {hook}, let go after {order_s} s");
                assert!(game.closest_m > nearest_m, "{case}: passed at {:.0} m", game.closest_m);
                assert_eq!(game.engaged.len(), 1, "{case}: a second Leap would run past it as well");
            }
        }
    }

    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn a_leap_ends_short_of_a_gate_when_the_ship_cannot_go_or_stay_beside_it() {
        let gate = [500_000.0, 0.0, 0.0];
        let dir = tempfile::tempdir().unwrap();
        // The way beside the gate leads to a place some 20 km aside, x 520,000, the straight one does not.
        let hook = dir.path().join("hook.sh");
        let script = r#"case "$(cat)" in *'"to":[52'*) echo '{"kind":"shut"}';; *) echo '{"kind":"clear"}';; esac"#;
        std::fs::write(&hook, script).unwrap();
        let only_straight = format!("sh {}", hook.display());
        let beside = add(gate, [20_200.0, 0.0, 4_000.0]);
        let zone = AvoidZone { name: "Den".into(), solar_system_id: None, position: beside, radius_m: 9_000.0 };
        let still = |name, out_m| (name, add(beside, [out_m, 0.0, 0.0]), [0.0; 3]);
        let players = vec![still("First", 4_500.0), still("Second", 5_000.0)];
        for (case, hook, zones, players) in [
            ("the way is not clear", only_straight.as_str(), vec![], vec![]),
            ("the place is one to avoid", CLEAR, vec![zone], vec![]),
            ("players are beside the place", CLEAR, vec![], players),
        ] {
            let game = jump_with(hook, 18_200.0, 76_000.0, |game, options| {
                (game.players, options.overlay) = (players, RunOptions::out_of(zones).overlay);
            })
            .await;
            // It goes straight at the gate and ends well before it. From there it goes on.
            let (_, from) = game.flown_from[1];
            let short_m = norm(sub(from, gate)) - 18_200.0;
            assert!((3_000.0..6_500.0).contains(&short_m), "{case}: the first Leap ended {short_m:.0} m short");
            assert!(game.closest_m > 1_000.0, "{case}: came to {:.0} m", game.closest_m);
        }
    }

    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn a_leap_to_a_gate_passes_beside_it_as_well_when_the_hook_does_not_answer() {
        let game = jump_with("false", 18_200.0, 76_000.0, |_, _| {}).await;
        assert_eq!((game.flown_from.len(), game.engaged.len()), (1, 1), "flew on after the Leap");
        assert!((1_900.0..2_450.0).contains(&game.closest_m), "passed at {:.0} m", game.closest_m);
        let after_s = game.jumped_s.unwrap() - game.released[0].0;
        assert!(after_s < 20.0, "jumped {after_s:.1} s after the Leap");
    }

    #[tokio::test(start_paused = true)]
    async fn a_jump_waits_for_the_system_behind_the_gate_and_steps_aside_for_a_group() {
        let (here, gate) = ([500_000.0, 0.0, 20_200.0], [500_000.0, 0.0, 0.0]);
        let jump = parse_mission_str(r#"[{"do": "jump", "gate_to": "SYS-B"}]"#).unwrap();
        // Three ships, which are too near only when the second order has been refused, after 16 s.
        let come = [("First", 334_000.0), ("Second", 334_500.0), ("Third", 335_000.0)]
            .map(|(name, away_m)| (name, add(here, [away_m, 0.0, 0.0]), [-20_000.0, 0.0, 0.0]));
        // How long each order is held until it is refused, who comes, how many orders there are, and how it ends.
        for (holds_s, players, orders, ends) in [
            (vec![8.0, 6.6, 0.1], vec![], 4, None),
            (vec![8.0; 2], come.to_vec(), 3, None),
            // A run tries it five times.
            (vec![8.0; 120], vec![], 115, Some("SystemCheck_JumpFailed_Loading")),
        ] {
            let mut game = LeapGame::new(here, gate, 0.0);
            game.gate = Some((gate, 18_200.0));
            (game.gate_loads_s, game.players) = (holds_s.into(), players);
            let done = run_mission(&mut game, &jump, &RunOptions::default()).await;
            // It leaves for the group before the last order.
            let left_s = game.flown_from.first().map(|flight| flight.0);
            assert_eq!(left_s.is_none(), game.players.is_empty());
            assert!(left_s.is_none_or(|s| s > 16.0 && s < game.jumped_s.unwrap()), "{left_s:?}");
            assert_eq!(game.calls["jump"], orders, "{ends:?} at {:.1} s", game.time_s);
            assert_eq!(game.jump_stage(), if ends.is_none() { 3 } else { 0 });
            match ends {
                // The last order comes 2 s after the one that was refused at once.
                None => assert!(done.is_ok() && game.jumped_s.unwrap() > 16.6, "{:?}", game.jumped_s),
                Some(why) => {
                    let err = format!("{:#}", done.unwrap_err());
                    assert!(err.contains(why), "{err}");
                }
            }
        }
    }

    #[tokio::test]
    async fn execute_jump_keeps_approaching_across_early_fly_to_ends_until_within_2500m() {
        let mut client = MockClient::new();
        client.set_default(
            "get_temperature",
            json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
        );
        client.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
        client.set_default(
            "get_vitals",
            json!({"hull_hp": 2100.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 257.0, "fuel": 650.0}),
        );
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default("list_cargo", json!({"items": []}));
        client.set_default("list_nearby", json!({"objects": []}));
        client.set_default(
            "list_overview",
            json!({"objects": [{
                "ball_id": "7001",
                "type_name": "Stargate",
                "name": "Stargate (SYS-HOME)",
                "distance": 5409.5
            }]}),
        );
        client.set_default(
            "get_flight_input",
            json!({"suppressed": false, "guided": {"flight": null, "last_end": "pilot took control"}}),
        );
        client.set_default("fly_to", json!({"issued": true}));
        client.set_default("jump", json!({"issued": true, "gate": "npc"}));
        // Simulate 3 partial fly_to closes before entering 2,300 m range. The distance is read before and
        // after each flight.
        for distance in [5409.5, 5409.5, 4877.5, 4877.5, 3400.0, 3400.0] {
            client.push_reply("get_direction", json!({"direction": [1.0, 0.0, 0.0], "distance": distance}));
        }
        client.set_default("get_direction", json!({"direction": [1.0, 0.0, 0.0], "distance": 1950.0}));

        let sys_origin = json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 30_000_002, "position": [0.0, 0.0, 0.0], "speed": 77.7});
        let sys_dest = json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 30_000_001, "position": [0.0, 0.0, 0.0], "speed": 0.0});
        for _ in 0..5 {
            client.push_reply("get_ship_state", sys_origin.clone());
        }
        client.set_default("get_ship_state", sys_dest);

        let opts = RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        };
        let out = execute_jump(&mut client, Some("SYS-HOME"), None, 0.0, &opts)
            .await
            .expect("execute_jump must keep approaching until within 2,500 m");
        assert_eq!(out["to_system"], json!(30_000_001));
        assert_eq!(
            client.history().iter().filter(|c| c.command == "fly_to").count(),
            3
        );
        assert_eq!(
            client.history().iter().filter(|c| c.command == "jump").count(),
            1
        );
    }

    #[tokio::test]
    async fn execute_jump_recovers_from_within_2500m_error_by_closing_and_retrying_jump() {
        let mut client = MockClient::new();
        client.set_default(
            "get_temperature",
            json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
        );
        client.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
        client.set_default(
            "get_vitals",
            json!({"hull_hp": 2100.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 257.0, "fuel": 650.0}),
        );
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default("list_cargo", json!({"items": []}));
        client.set_default("list_nearby", json!({"objects": []}));
        client.set_default(
            "list_overview",
            json!({"objects": [{
                "ball_id": "7001",
                "type_name": "Stargate",
                "name": "Stargate (SYS-HOME)",
                "distance": 2250.0
            }]}),
        );
        client.set_default(
            "get_direction",
            json!({"direction": [1.0, 0.0, 0.0], "distance": 2250.0}),
        );
        client.set_default(
            "get_flight_input",
            json!({"suppressed": false, "guided": {"flight": null, "last_end": "arrived"}}),
        );
        client.set_default("fly_to", json!({"issued": true}));
        client.push_error(
            "jump",
            gmind_client::GameError::new(
                -32000,
                "TooFar",
                "Get within 2500 m of the gate first (cast_plot to a site near it, then fly_to)",
            ),
        );
        client.set_default("jump", json!({"issued": true, "gate": "npc"}));

        let sys_origin = json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 30_000_002, "position": [0.0, 0.0, 0.0], "speed": 5.0});
        let sys_dest = json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 30_000_001, "position": [0.0, 0.0, 0.0], "speed": 0.0});
        for _ in 0..4 {
            client.push_reply("get_ship_state", sys_origin.clone());
        }
        client.set_default("get_ship_state", sys_dest);

        let opts = RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        };
        let out = execute_jump(&mut client, Some("SYS-HOME"), None, 0.0, &opts)
            .await
            .expect("execute_jump must recover from out-of-range jump error by flying closer");
        assert_eq!(out["to_system"], json!(30_000_001));
        let fly_calls: Vec<_> = client
            .history()
            .iter()
            .filter(|c| c.command == "fly_to")
            .collect();
        assert_eq!(fly_calls.len(), 1);
        assert_eq!(fly_calls[0].arguments["distance"], json!(1000.0));
        assert_eq!(
            client.history().iter().filter(|c| c.command == "jump").count(),
            2
        );
    }

    #[tokio::test]
    async fn rebalance_overloaded_holds_moves_excess_out_of_overloaded_ore_hold_before_jump() {
        let mut client = MockClient::new();
        client.set_default(
            "list_cargo",
            json!({
                "containers": [
                    {"container_id": 10, "name": "Ore Hold", "capacity": 352.9, "free": -0.1, "dedicated": true},
                    {"container_id": 11, "name": "Cargo Hold", "capacity": 200.0, "free": 50.0, "dedicated": false}
                ],
                "items": [
                    {"item_id": 1001, "container_id": 10, "type_name": "Pyroxenite", "quantity": 353.0, "volume": 353.0}
                ]
            }),
        );
        client.set_default("move_to_container", json!({"pending": false}));

        let opts = RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        };
        let moves = rebalance_overloaded_holds(&mut client, &opts).await.unwrap();
        assert_eq!(moves, 1);
        let mv = client
            .history()
            .iter()
            .find(|c| c.command == "move_to_container")
            .unwrap();
        assert_eq!(mv.arguments["item_id"], json!(1001));
        assert_eq!(mv.arguments["container_id"], json!(11));
        assert_eq!(mv.arguments["quantity"], json!(1.0));
    }

    #[tokio::test(start_paused = true)]
    async fn mission_fuel_overrides_apply_to_cast_laid_cast_and_split_cast_with_tank_guard_and_fuel_report() {
        use gmind_mission::exec::ExecContext;
        use gmind_mission::exec::cast::execute_cast;
        use gmind_mission::exec::laid_cast::execute_laid_cast;
        use gmind_mission::fuel::BINGO_FUEL;
        use gmind_mission::overlay::LocalOverlay;
        use gmind_mission::runner::RunOptions;
        use gmind_mission::telemetry::LogSink;
        use gmind_testgame::leap_game::{LeapGame, SYS_A, SYS_B};
        const CAST_KG: f64 = 165.0;

        // Shared overlay: home is away (30000099), default 4 return casts * 165 + 200 = 860 kg floor.
        let mut overlay = LocalOverlay::default();
        overlay.fuel.home_system_id = Some(30_000_099);
        overlay.fuel.return_casts_from_away = Some(4);
        overlay.fuel.escape_reserve_kg = Some(200.0);
        overlay.fuel.per_cast_fuel_kg = Some(CAST_KG);
        overlay.fuel.bingo_enforce = Some(true);

        let read_decisions = |path: &std::path::Path| -> Vec<Value> {
            std::fs::read_to_string(path)
                .unwrap_or_default()
                .lines()
                .filter_map(|line| serde_json::from_str::<Value>(line).ok())
                .filter(|v| v["kind"] == "decision" && v["name"] == "cast_fuel_plan")
                .collect()
        };

        // --- 1. Normal cast ---
        let here = [500_000.0, 0.0, 0.0];
        let dest = [500_000.0, 0.0, 50_000_000.0];
        let make_cast_game = |fuel_kg: f64, hold_kg: f64| {
            let mut g = LeapGame::new(here, dest, 0.0);
            g.fuel_kg = fuel_kg;
            g.hold_kg = hold_kg;
            g
        };

        // 1a. Default mission (no overrides) with 250 kg in bays: refused against 860 kg floor.
        let default_opts = RunOptions { poll_interval: Duration::from_secs(1), ..RunOptions::by(overlay.clone()) };
        let mut g_def = make_cast_game(250.0, 0.0);
        let err_def = execute_cast(&mut g_def, None, Some(dest), None, false, 0.0, &default_opts)
            .await
            .unwrap_err();
        assert!(format!("{err_def:#}").contains(BINGO_FUEL), "{err_def:#}");

        // 1b. Custom override (fuel_reserve_kg=100, return_casts=0): 250 - 165 = 85 < 100 -> refused.
        let mut custom_opts = default_opts.clone();
        custom_opts.fuel_reserve_kg = Some(100.0);
        custom_opts.return_casts = Some(0);
        let mut g_cust = make_cast_game(250.0, 0.0);
        let err_cust = execute_cast(&mut g_cust, None, Some(dest), None, false, 0.0, &custom_opts)
            .await
            .unwrap_err();
        assert!(format!("{err_cust:#}").contains(BINGO_FUEL), "{err_cust:#}");
        assert!(format!("{err_cust:#}").contains("100 kg"), "{err_cust:#}");

        // 1c. Zero override (fuel_reserve_kg=0, return_casts=0): 250 kg succeeds and reports 85 kg left before leaving.
        let dir_cast = tempfile::tempdir().unwrap();
        let cast_log_path = dir_cast.path().join("cast.ndjson");
        let cast_sink = LogSink::spawn(&cast_log_path, "test").unwrap();
        {
            let mut zero_opts = default_opts.clone();
            zero_opts.fuel_reserve_kg = Some(0.0);
            zero_opts.return_casts = Some(0);
            zero_opts.log = Some(cast_sink.clone());
            let mut g_zero = make_cast_game(250.0, 0.0);
            execute_cast(&mut g_zero, None, Some(dest), None, false, 0.0, &zero_opts)
                .await
                .expect("zero override must allow cast with 250 kg in bays");
        }
        cast_sink.flush();
        let cast_plans = read_decisions(&cast_log_path);
        assert!(!cast_plans.is_empty(), "cast must report expected fuel left before leaving");
        let plan = &cast_plans[0]["payload"];
        assert_eq!(plan["kind"], "cast");
        assert!((plan["expected_bay_left_kg"].as_f64().unwrap() - (250.0 - CAST_KG)).abs() < 1e-3, "{plan}");
        assert!((plan["expected_total_left_kg"].as_f64().unwrap() - (250.0 - CAST_KG)).abs() < 1e-3, "{plan}");

        // 1d. Tank cannot cover the cast (120 kg in bays < 165 kg cast), EVEN with zero overrides and 500 kg in cargo!
        let mut zero_opts_tank = default_opts.clone();
        zero_opts_tank.fuel_reserve_kg = Some(0.0);
        zero_opts_tank.return_casts = Some(0);
        let mut g_short = make_cast_game(120.0, 500.0);
        let err_short = execute_cast(&mut g_short, None, Some(dest), None, false, 0.0, &zero_opts_tank)
            .await
            .unwrap_err();
        assert!(format!("{err_short:#}").contains("fuel bays only hold 120 kg"), "{err_short:#}");

        // 1e. Way-home mission (`is_way_home = true`): without overrides keeps 0 return casts +
        //     200 kg escape reserve; with explicit overrides, mission values win over way-home.
        let mut way_home_opts = default_opts.clone();
        way_home_opts.is_way_home = true;
        let mut g_wh_refused = make_cast_game(250.0, 0.0);
        let err_wh = execute_cast(&mut g_wh_refused, None, Some(dest), None, false, 0.0, &way_home_opts)
            .await
            .unwrap_err();
        assert!(format!("{err_wh:#}").contains(BINGO_FUEL) && format!("{err_wh:#}").contains("200 kg"), "{err_wh:#}");
        let mut g_wh_ok = make_cast_game(400.0, 0.0);
        execute_cast(&mut g_wh_ok, None, Some(dest), None, false, 0.0, &way_home_opts)
            .await
            .expect("way-home without overrides keeps only 200 kg escape reserve (400 - 165 = 235 >= 200)");
        let mut way_home_zero = way_home_opts.clone();
        way_home_zero.fuel_reserve_kg = Some(0.0);
        let mut g_wh_zero = make_cast_game(250.0, 0.0);
        execute_cast(&mut g_wh_zero, None, Some(dest), None, false, 0.0, &way_home_zero)
            .await
            .expect("way-home with mission fuel_reserve_kg=0 allows 250 kg");
        let mut way_home_casts = way_home_opts.clone();
        way_home_casts.return_casts = Some(2);
        let mut g_wh_casts = make_cast_game(400.0, 0.0);
        let err_wh_casts = execute_cast(&mut g_wh_casts, None, Some(dest), None, false, 0.0, &way_home_casts)
            .await
            .unwrap_err();
        assert!(format!("{err_wh_casts:#}").contains(BINGO_FUEL), "mission return_casts=2 must override is_way_home=true: {err_wh_casts:#}");

        // --- 2. Laid cast ---
        let make_laid_game = |fuel_kg: f64| {
            let mut g = LeapGame::new([2.0e12, 0.0, 0.0], [0.0; 3], 0.0);
            g.fuel_kg = fuel_kg;
            g.laid.torches = 6;
            g.laid.by_gates = true;
            g
        };
        let mut laid_atlas = ghost_world::Atlas::default();
        laid_atlas.record_gate_link(SYS_B, Some("SYS-B"), 30_000_099, Some("HOME"), 1_000);
        let mut laid_base_opts = default_opts.clone();
        laid_base_opts.poll_interval = Duration::from_secs(1);
        laid_base_opts.atlas = Some(laid_atlas);

        // 2a. Default mission with 100 kg fuel: refused against 880 kg floor.
        let mut g_laid_def = make_laid_game(100.0);
        let mut ctx_def = ExecContext::new(0.0, &laid_base_opts);
        let err_laid_def = execute_laid_cast(&mut g_laid_def, Some("SYS-B"), None, None, &[], false, None, &mut ctx_def)
            .await
            .unwrap_err();
        assert!(format!("{err_laid_def:#}").contains(BINGO_FUEL), "{err_laid_def:#}");

        // 2b. Custom override (fuel_reserve_kg=150, return_casts=0): 100 < 150 -> refused.
        let mut laid_cust_opts = laid_base_opts.clone();
        laid_cust_opts.fuel_reserve_kg = Some(150.0);
        laid_cust_opts.return_casts = Some(0);
        let mut g_laid_cust = make_laid_game(100.0);
        let mut ctx_cust = ExecContext::new(0.0, &laid_cust_opts);
        let err_laid_cust = execute_laid_cast(&mut g_laid_cust, Some("SYS-B"), None, None, &[], false, None, &mut ctx_cust)
            .await
            .unwrap_err();
        assert!(format!("{err_laid_cust:#}").contains(BINGO_FUEL), "{err_laid_cust:#}");

        // 2c. Zero override (fuel_reserve_kg=0, return_casts=0): succeeds and reports 100 kg left before leaving.
        let dir_laid = tempfile::tempdir().unwrap();
        let laid_log_path = dir_laid.path().join("laid.ndjson");
        let laid_sink = LogSink::spawn(&laid_log_path, "test").unwrap();
        {
            let mut laid_zero_opts = laid_base_opts.clone();
            laid_zero_opts.fuel_reserve_kg = Some(0.0);
            laid_zero_opts.return_casts = Some(0);
            laid_zero_opts.log = Some(laid_sink.clone());
            let mut g_laid_zero = make_laid_game(100.0);
            let mut ctx_zero = ExecContext::new(0.0, &laid_zero_opts);
            execute_laid_cast(&mut g_laid_zero, Some("SYS-B"), None, None, &[], false, None, &mut ctx_zero)
                .await
                .expect("zero override must allow laid_cast with 100 kg fuel");
            assert_eq!((g_laid_zero.system_id(), g_laid_zero.laid.torches), (SYS_B, 3));
        }
        laid_sink.flush();
        let laid_plans = read_decisions(&laid_log_path);
        assert!(!laid_plans.is_empty(), "laid_cast must report expected fuel left before leaving");
        assert_eq!(laid_plans[0]["payload"]["kind"], "laid_cast");
        assert!((laid_plans[0]["payload"]["expected_bay_left_kg"].as_f64().unwrap() - 100.0).abs() < 1e-3);

        // --- 3. Split cast ---
        struct SplitFuelState {
            pos: Vec3,
            fuel_kg: f64,
            hold_kg: f64,
            leg_kg: f64,
            plotted_to: Option<Vec3>,
            casts: usize,
        }
        #[derive(Clone)]
        struct SplitFuelClient(Arc<std::sync::Mutex<SplitFuelState>>);
        impl SplitFuelClient {
            fn new(pos: Vec3, fuel_kg: f64, hold_kg: f64, leg_kg: f64) -> Self {
                Self(Arc::new(std::sync::Mutex::new(SplitFuelState {
                    pos,
                    fuel_kg,
                    hold_kg,
                    leg_kg,
                    plotted_to: None,
                    casts: 0,
                })))
            }
            fn casts(&self) -> usize {
                self.0.lock().unwrap().casts
            }
            fn fuel_kg(&self) -> f64 {
                self.0.lock().unwrap().fuel_kg
            }
            fn quote_for(st: &SplitFuelState, to: Vec3) -> Value {
                let d = ghost_world::shapes::norm(ghost_world::shapes::sub(to, st.pos));
                let arrival = if d > 150.0e9 { 0.40 } else { 1.0 };
                json!({
                    "arrival": arrival, "castable": true, "cooldown_s": 0.0, "distance": d,
                    "fuel_kg": st.leg_kg, "fuel_held_kg": st.fuel_kg, "fuel_short": false,
                    "heat_k": 0.1, "heat_limit_k": 800.0, "landing_spread": 2_000.0,
                    "limit": "charge", "reaches": {"charge": 3.0e17, "fathom": 348_000_000.0},
                    "temperature_k": 40.0, "external_k": 2.7
                })
            }
        }
        impl gmind_client::GhostClient for SplitFuelClient {
            type Beside = Self;
            async fn beside(&self) -> anyhow::Result<Self> { Ok(self.clone()) }
            fn holds_lease(&self) -> bool { true }
            async fn try_claim(&mut self, _controller_id: &str, _ttl_seconds: u32) -> anyhow::Result<Value> {
                Ok(json!({"claimed": true}))
            }
            async fn release(&mut self) -> anyhow::Result<()> { Ok(()) }
            async fn wait_event(&mut self, _names: &[&str], _timeout: Duration) -> anyhow::Result<Option<Value>> {
                Ok(None)
            }
            fn kept(&mut self) -> Option<gmind_client::KeptGuard<'_>> { None }
            fn since_landing(&self) -> Option<Duration> { None }
            fn recent_events(&self, _name: &str, _within: Duration) -> Option<Vec<Value>> { None }
            fn set_harmless(&self, _ids: std::collections::HashSet<String>) {}
            fn is_in_front(&self) -> Option<bool> { Some(true) }
            async fn call(&mut self, command: &str, args: Value) -> anyhow::Result<Value> {
                let mut st = self.0.lock().unwrap();
                match command {
                    "get_ship_state" => Ok(json!({
                        "in_space": true, "solar_system_id": SYS_A, "position": st.pos,
                        "velocity": [0.0, 0.0, 0.0], "speed": 0.0, "ball_id": "100", "radius": 28.0
                    })),
                    "get_vitals" => Ok(json!({
                        "hull_hp": 5000.0, "hull_damage": 0.0,
                        "capacitor": 600.0, "capacitor_capacity": 600.0,
                        "fuel": st.fuel_kg, "fuel_capacity": 1400.0
                    })),
                    "get_temperature" => Ok(json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0})),
                    "get_shell_status" => Ok(json!({"condition": "Nominal", "effects": []})),
                    "list_ships" => Ok(json!({"ships": []})),
                    "list_cargo" => {
                        let mut items = vec![json!({"type_name": "Thermal Salve", "quantity": 6.0})];
                        if st.hold_kg >= 1.0 {
                            items.push(json!({
                                "item_id": 77, "type_id": 98667, "type_name": "D-Fuel",
                                "is_fuel": true, "quantity": st.hold_kg, "container_id": 1
                            }));
                        }
                        Ok(json!({"items": items}))
                    }
                    "refuel" => {
                        let room = (1400.0 - st.fuel_kg).max(0.0);
                        let req = args["amount"].as_f64().filter(|&a| a > 0.0).unwrap_or(room);
                        let take = st.hold_kg.min(room).min(req);
                        st.fuel_kg += take;
                        st.hold_kg -= take;
                        Ok(json!({"loaded_kg": take, "fuel": st.fuel_kg, "pending": false}))
                    }
                    "get_ship_stats" => Ok(json!({"mass": 3_000_000.0, "max_speed": 80.0, "agility": 1.0})),
                    "list_abilities" => Ok(json!({"ship_powered": true, "modules": []})),
                    "get_cast_quote" => {
                        let to = [args["x"].as_f64().unwrap_or(0.0), args["y"].as_f64().unwrap_or(0.0), args["z"].as_f64().unwrap_or(0.0)];
                        Ok(Self::quote_for(&st, to))
                    }
                    "cast_plot" => {
                        let to = [args["x"].as_f64().unwrap_or(0.0), args["y"].as_f64().unwrap_or(0.0), args["z"].as_f64().unwrap_or(0.0)];
                        st.plotted_to = Some(to);
                        let q = Self::quote_for(&st, to);
                        let dir = ghost_world::shapes::normalize(ghost_world::shapes::sub(to, st.pos)).unwrap_or([1.0, 0.0, 0.0]);
                        Ok(json!({"plotted": true, "aligning": true, "plot": {"direction": dir, "circle_rad": 0.26, "quote": q}}))
                    }
                    "cast_abort" => { st.plotted_to = None; Ok(json!({"aborted": true})) }
                    "get_cast_status" => {
                        if let Some(to) = st.plotted_to {
                            let q = Self::quote_for(&st, to);
                            let dir = ghost_world::shapes::normalize(ghost_world::shapes::sub(to, st.pos)).unwrap_or([1.0, 0.0, 0.0]);
                            Ok(json!({"plotted": true, "charging": false, "plot": {"aligned": true, "off_rad": 0.0, "direction": dir, "quote": q}, "arrival": null}))
                        } else {
                            Ok(json!({"plotted": false, "charging": false, "plot": null, "arrival": {"outcome": "arrived", "off_m": 0.0}}))
                        }
                    }
                    "cast_commit" => {
                        let to = st.plotted_to.take().expect("commit without plot");
                        st.pos = to;
                        st.fuel_kg = (st.fuel_kg - st.leg_kg).max(0.0);
                        st.casts += 1;
                        Ok(json!({"committed": true, "pending": false, "charge_s": 1.0}))
                    }
                    other => anyhow::bail!("unexpected command {other}"),
                }
            }
        }
        let split_start = [0.0, 0.0, 0.0];
        let split_dest = [200.0e9, 0.0, 0.0];

        // 3a. Default mission with 400 kg: refused by default 200 kg split escape reserve (400 - 330 = 70 < 200).
        let mut sc_def = SplitFuelClient::new(split_start, 400.0, 0.0, CAST_KG);
        let err_sc_def = execute_cast(&mut sc_def, None, Some(split_dest), None, false, 0.0, &default_opts)
            .await
            .unwrap_err();
        assert!(format!("{err_sc_def:#}").contains("200 kg escape reserve"), "{err_sc_def:#}");
        assert_eq!(sc_def.casts(), 0);

        // 3b. Custom override (fuel_reserve_kg=100, return_casts=0): 400 - 330 = 70 < 100 -> refused.
        let mut sc_cust_res = SplitFuelClient::new(split_start, 400.0, 0.0, CAST_KG);
        let err_sc_res = execute_cast(&mut sc_cust_res, None, Some(split_dest), None, false, 0.0, &custom_opts)
            .await
            .unwrap_err();
        assert!(format!("{err_sc_res:#}").contains("100 kg escape reserve"), "{err_sc_res:#}");
        assert_eq!(sc_cust_res.casts(), 0);

        // 3c. Custom return_casts=1 with fuel_reserve_kg=0: 400 - 330 = 70 < 165 -> refused before leg 1 leaves!
        let mut rc1_opts = default_opts.clone();
        rc1_opts.fuel_reserve_kg = Some(0.0);
        rc1_opts.return_casts = Some(1);
        let mut sc_rc1 = SplitFuelClient::new(split_start, 400.0, 0.0, CAST_KG);
        let err_sc_rc1 = execute_cast(&mut sc_rc1, None, Some(split_dest), None, false, 0.0, &rc1_opts)
            .await
            .unwrap_err();
        assert!(format!("{err_sc_rc1:#}").contains(BINGO_FUEL), "{err_sc_rc1:#}");
        assert_eq!(sc_rc1.casts(), 0);

        // 3d. Tank cannot cover 2 legs (300 kg < 330 kg), even with zero overrides: refused!
        let mut sc_short = SplitFuelClient::new(split_start, 300.0, 0.0, CAST_KG);
        let err_sc_short = execute_cast(&mut sc_short, None, Some(split_dest), None, false, 0.0, &zero_opts_tank)
            .await
            .unwrap_err();
        assert!(format!("{err_sc_short:#}").contains("exceeds held 300 kg"), "{err_sc_short:#}");
        assert_eq!(sc_short.casts(), 0);

        // 3e. Zero overrides (fuel_reserve_kg=0, return_casts=0) with 400 kg: completes both legs and reports 70 kg left before leaving!
        let dir_split = tempfile::tempdir().unwrap();
        let split_log_path = dir_split.path().join("split.ndjson");
        let split_sink = LogSink::spawn(&split_log_path, "test").unwrap();
        {
            let mut split_zero_opts = default_opts.clone();
            split_zero_opts.fuel_reserve_kg = Some(0.0);
            split_zero_opts.return_casts = Some(0);
            split_zero_opts.log = Some(split_sink.clone());
            let mut sc_ok = SplitFuelClient::new(split_start, 400.0, 0.0, CAST_KG);
            execute_cast(&mut sc_ok, None, Some(split_dest), None, false, 0.0, &split_zero_opts)
                .await
                .expect("zero overrides must allow 2-leg split cast with 400 kg in bays");
            assert_eq!(sc_ok.casts(), 2);
            assert!((sc_ok.fuel_kg() - (400.0 - 2.0 * CAST_KG)).abs() < 1e-3);
        }
        split_sink.flush();
        let split_plans = read_decisions(&split_log_path);
        assert!(
            split_plans.iter().any(|d| {
                d["payload"]["kind"] == "split_cast"
                    && (d["payload"]["expected_bay_left_kg"].as_f64().unwrap_or(-1.0)
                        - (400.0 - 2.0 * CAST_KG))
                        .abs()
                        < 1e-3
            }),
            "split cast must report expected 70 kg left before leaving: {split_plans:?}"
        );

        // 3f. Default mission with cheaper quoted legs (100 kg each < policy 165 kg) and 1,000 kg in bays:
        //     quoted live_per_cast gives floor 4*100+200=600 kg (1000 - 200 = 800 >= 600), matching base behavior.
        let mut sc_cheap = SplitFuelClient::new(split_start, 1_000.0, 0.0, 100.0);
        execute_cast(&mut sc_cheap, None, Some(split_dest), None, false, 0.0, &default_opts)
            .await
            .expect("default mission split cast with 100 kg legs and 1,000 kg in bays must land both legs");
        assert_eq!(sc_cheap.casts(), 2);

        // 3g. Override mission (reserve=0, return_casts=0) with 300 kg in bays and 1,100 kg D-Fuel in hold,
        //     do_refuel=true: pre-cast refuel tops up to >= 2*leg+reserve so the split succeeds.
        let mut sc_refuel = SplitFuelClient::new(split_start, 300.0, 1_100.0, CAST_KG);
        execute_cast(&mut sc_refuel, None, Some(split_dest), None, true, 0.0, &zero_opts_tank)
            .await
            .expect("override mission with hold fuel and do_refuel=true must top up and land both split legs");
        assert_eq!(sc_refuel.casts(), 2);
    }

    #[tokio::test(start_paused = true)]
    async fn high_spread_hot_cast_splits_on_cap_shortfall_and_refuses_when_minimal_spread_cannot_fit() {
        const HERE: Vec3 = [2.0e10, 0.0, 0.0];
        const DEST: Vec3 = [2.0e10, 1.6e10, 0.0]; // 16 Gm cast, all sunlit in 560..640 K

        let mut atlas = ghost_world::Atlas::default();
        {
            let sys = atlas.system_mut(gmind_testgame::leap_game::SYS_A);
            sys.stars.push([0.0, 0.0, 0.0]);
            sys.frostline_m = Some(3.6e11);
        }

        // 1. 497 MJ ship at 2,078 m/s casting 16 Gm with 30.4375 km/Gm spread (~487 km direct ->
        //    687 km blind arrival > 497 MJ; 8 Gm midpoint -> ~243.5 km spread -> 443.5 km < 497 MJ):
        //    execute_cast auto-splits into 2 shorter hops and lands at DEST.
        let mut game = LeapGame::new(HERE, DEST, 40.0);
        game.set_leap_speed(2_078.0);
        game.fit_cast_gear();
        game.ship.internal_k = 40.0;
        game.rock = Some(([1.9999e10, 0.0, 0.0], 1_000.0));
        game.landing_k = Some(565.0);
        game.capacitor_capacity_mj = 497.0;
        game.capacitor_mj = 497.0;
        game.fuel_kg = 900.0;
        game.spread_per_gm_m = Some(30_437.5);
        game.mock.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 901, "type_name": "Thermal Salve", "quantity": 30.0}]}),
        );
        let opts = RunOptions {
            atlas: Some(atlas.clone()),
            ..RunOptions::default()
        };
        let out = gmind_nav::exec::cast::execute_cast(&mut game, None, Some(DEST), None, false, 0.0, &opts)
            .await
            .expect("high-spread hot cast must auto-split into shorter hops that fit 497 MJ cap");
        assert_eq!(out["split"], json!(true), "{out}");
        assert_eq!(out["legs"], json!(2), "{out}");
        assert_eq!(
            game.calls.get("cast_commit").copied().unwrap_or(0),
            2,
            "must commit 2 split hops instead of the infeasible 16 Gm cast"
        );
        assert!(norm(sub(game.position, DEST)) < 1_000.0);

        // 2. Tiny 180 MJ cap cannot even cover 200 km zero-spread blind arrival (~222 MJ at 2,078 m/s):
        //    must refuse cleanly without committing any cast and include actionable remediation.
        let mut tiny = LeapGame::new(HERE, DEST, 40.0);
        tiny.set_leap_speed(2_078.0);
        tiny.fit_cast_gear();
        tiny.ship.internal_k = 40.0;
        tiny.rock = Some(([1.9999e10, 0.0, 0.0], 1_000.0));
        tiny.landing_k = Some(565.0);
        tiny.capacitor_capacity_mj = 180.0;
        tiny.capacitor_mj = 180.0;
        tiny.fuel_kg = 900.0;
        tiny.spread_per_gm_m = Some(30_437.5);
        tiny.mock.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 901, "type_name": "Thermal Salve", "quantity": 30.0}]}),
        );
        let err = gmind_nav::exec::cast::execute_cast(&mut tiny, None, Some(DEST), None, false, 0.0, &opts)
            .await
            .expect_err("even minimal spread cannot fit 180 MJ cap");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("blind-arrival cast cap shortfall") && msg.contains("remediation:"),
            "expected shortfall + remediation: {msg}"
        );
        assert_eq!(
            tiny.calls.get("cast_commit").copied().unwrap_or(0),
            0,
            "must never commit a cast when even minimal spread cannot fit"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn flight_to_far_point_casts_automatically() {
        const HERE: Vec3 = [500_000.0, 0.0, 0.0];
        // ~9 AU away (well beyond TRAVEL_MAX_M = 2,000 km).
        const DEST: Vec3 = [500_000.0, 0.0, 1.35e12];
        let mut game = LeapGame::new(HERE, DEST, 40.0);
        game.fit_cast_gear();
        game.fuel_kg = 900.0;
        let step = json!([{"do": "flight", "to": "point", "point": DEST, "gap": 100.0}]).to_string();
        let mission = parse_mission_str(&step).unwrap();
        run_mission(&mut game, &mission, &RunOptions::default()).await.unwrap();
        assert_eq!(game.casts.len(), 1, "far point must be reached by a cast");
        let left_m = norm(sub(DEST, game.position));
        assert!(left_m < 700.0, "ship should settle near target, {left_m:.0} m left");
    }

    #[tokio::test(start_paused = true)]
    async fn flight_to_near_point_stays_on_engines() {
        let here: Vec3 = [500_000.0, 0.0, 0.0];
        let dest = add(here, [0.0, 0.0, 50_000.0]);
        let mut game = LeapGame::new(here, dest, 40.0);
        game.fit_cast_gear();
        game.fuel_kg = 900.0;
        let step = json!([{"do": "flight", "to": "point", "point": dest, "gap": 100.0}]).to_string();
        let mission = parse_mission_str(&step).unwrap();
        run_mission(&mut game, &mission, &RunOptions::default()).await.unwrap();
        assert!(game.casts.is_empty(), "near point must use engines/Leap without casting");
        let left_m = norm(sub(dest, game.position));
        assert!(left_m < 700.0, "ship should reach near point, {left_m:.0} m left");
    }

    #[tokio::test(start_paused = true)]
    async fn flight_with_cast_false_keeps_to_engines() {
        let here: Vec3 = [500_000.0, 0.0, 0.0];
        // Near point with cast: false flies on engines without casting.
        let near = add(here, [0.0, 0.0, 50_000.0]);
        let mut game_near = LeapGame::new(here, near, 40.0);
        game_near.fit_cast_gear();
        game_near.fuel_kg = 900.0;
        let near_step = json!([{"do": "flight", "to": "point", "point": near, "gap": 100.0, "cast": false}]).to_string();
        let near_mission = parse_mission_str(&near_step).unwrap();
        run_mission(&mut game_near, &near_mission, &RunOptions::default()).await.unwrap();
        assert!(game_near.casts.is_empty(), "cast: false must never cast");

        // Far point (9 AU) with cast: false refuses instead of casting.
        let far: Vec3 = [500_000.0, 0.0, 1.35e12];
        let mut game_far = LeapGame::new(here, far, 40.0);
        game_far.fit_cast_gear();
        game_far.fuel_kg = 900.0;
        let far_step = json!([{"do": "flight", "to": "point", "point": far, "gap": 100.0, "cast": false}]).to_string();
        let far_mission = parse_mission_str(&far_step).unwrap();
        let err = run_mission(&mut game_far, &far_mission, &RunOptions::default())
            .await
            .expect_err("cast: false must refuse a point beyond engine range");
        assert!(game_far.casts.is_empty(), "cast: false must not commit a cast");
        let msg = format!("{err:#}");
        assert!(msg.contains("travel covers"), "expected travel-limit refusal: {msg}");
    }

    #[tokio::test(start_paused = true)]
    async fn flight_to_far_point_without_cast_gear_refuses_and_names_it() {
        const HERE: Vec3 = [500_000.0, 0.0, 0.0];
        const DEST: Vec3 = [500_000.0, 0.0, 1.35e12];
        let mut game = LeapGame::new(HERE, DEST, 40.0);
        game.fuel_kg = 900.0;
        let step = json!([{"do": "flight", "to": "point", "point": DEST, "gap": 100.0}]).to_string();
        let mission = parse_mission_str(&step).unwrap();
        let err = run_mission(&mut game, &mission, &RunOptions::default())
            .await
            .expect_err("far point without cast gear must refuse at once");
        assert!(game.casts.is_empty(), "must not attempt a cast without cast gear");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("Torchlighter") && msg.contains("Cast Torch"),
            "refusal must name missing cast gear: {msg}"
        );
    }

    #[derive(Clone)]
    struct StructureCastState {
        pos: Vec3,
        inside_radius_m: f64,
        structure_name: &'static str,
        has_hull_boxes: bool,
        sun_k: f64,
        shade_pt: Option<Vec3>,
        flown_to: Vec<Vec3>,
        cast_commits: Vec<(Vec3, Vec3)>,
        cast_status_ready: bool,
        last_plot_target: Option<Vec3>,
    }

    #[derive(Clone)]
    struct StructureCastClient(Arc<std::sync::Mutex<StructureCastState>>);

    impl StructureCastClient {
        fn new(
            start: Vec3,
            inside_radius_m: f64,
            structure_name: &'static str,
            has_hull_boxes: bool,
            sun_k: f64,
            shade_pt: Option<Vec3>,
        ) -> Self {
            Self(Arc::new(std::sync::Mutex::new(StructureCastState {
                pos: start,
                inside_radius_m,
                structure_name,
                has_hull_boxes,
                sun_k,
                shade_pt,
                flown_to: Vec::new(),
                cast_commits: Vec::new(),
                cast_status_ready: false,
                last_plot_target: None,
            })))
        }

        fn is_inside(st: &StructureCastState) -> bool {
            norm(st.pos) < st.inside_radius_m
        }

        fn external_k(st: &StructureCastState) -> f64 {
            if Self::is_inside(st)
                || st.shade_pt.is_some_and(|sh| norm(sub(st.pos, sh)) <= 200.0)
            {
                2.7
            } else {
                st.sun_k
            }
        }

        fn quote_json(st: &StructureCastState, dist_m: f64) -> Value {
            let blocked = Self::is_inside(st);
            json!({
                "castable": true,
                "distance": dist_m,
                "arrival": if blocked { 0.0 } else { 1.0 },
                "break_chance": if blocked { 1.0 } else { 0.0 },
                "miss_chance": 0.0,
                "charge_need": 100.0,
                "fuel_kg": 100.0,
                "fuel_held_kg": 5_000.0,
                "fuel_short": false,
                "heat_k": 0.1,
                "heat_limit_k": 800.0,
                "landing_spread": 8.0,
                "limit": "charge",
                "reaches": {"charge": 3.0e17, "fathom": 1.0e12},
                "temperature_k": 40.0,
                "external_k": Self::external_k(st),
            })
        }
    }

    impl gmind_client::GhostClient for StructureCastClient {
        type Beside = Self;
        async fn beside(&self) -> anyhow::Result<Self> { Ok(self.clone()) }
        fn holds_lease(&self) -> bool { true }
        async fn try_claim(&mut self, _controller_id: &str, _ttl_seconds: u32) -> anyhow::Result<Value> {
            Ok(json!({"claimed": true}))
        }
        async fn release(&mut self) -> anyhow::Result<()> { Ok(()) }
        async fn wait_event(&mut self, _names: &[&str], _timeout: Duration) -> anyhow::Result<Option<Value>> {
            Ok(None)
        }
        fn kept(&mut self) -> Option<gmind_client::KeptGuard<'_>> { None }
        fn since_landing(&self) -> Option<Duration> { None }
        fn recent_events(&self, _name: &str, _within: Duration) -> Option<Vec<Value>> { None }
        fn set_harmless(&self, _ids: std::collections::HashSet<String>) {}
        fn is_in_front(&self) -> Option<bool> { Some(true) }

        async fn call(&mut self, command: &str, args: Value) -> anyhow::Result<Value> {
            let mut st = self.0.lock().unwrap();
            match command {
                "get_ship_state" => Ok(json!({
                    "in_space": true, "solar_system_id": 1, "position": st.pos,
                    "velocity": [0.0, 0.0, 0.0], "speed": 0.0, "max_speed": 60.0,
                    "ball_id": "100", "radius": 28.0
                })),
                "get_temperature" => Ok(json!({
                    "external": Self::external_k(&st),
                    "internal": 40.0,
                    "overheat_at": 500.0
                })),
                "get_vitals" => Ok(json!({
                    "hull_hp": 1000.0, "hull_damage": 0.0,
                    "capacitor": 500.0, "capacitor_capacity": 500.0,
                    "fuel": 5_000.0, "fuel_capacity": 10_000.0
                })),
                "get_shell_status" => Ok(json!({"shell_points": 0.0, "shell_points_cap": 100.0})),
                "get_ship_stats" => Ok(json!({
                    "mass_kg": 100_000.0, "max_speed": 60.0, "fuel_capacity": 10_000.0
                })),
                "list_modules" => Ok(json!({"modules": [
                    {"module_id": 1, "type_name": "Cast Vector Controller", "online": true},
                    {"module_id": 2, "type_name": "Thruster", "online": true}
                ]})),
                "list_abilities" => Ok(json!({"abilities": []})),
                "list_ships" => Ok(json!({"ships": []})),
                "list_nearby" => Ok(json!({"objects": []})),
                "list_markers" => Ok(json!({"markers": []})),
                "list_cargo" => Ok(json!({"items": []})),
                "list_collision_objects" => {
                    if Self::is_inside(&st) {
                        Ok(json!({"objects": [{
                            "ball_id": "10", "type_name": st.structure_name,
                            "boxes": if st.has_hull_boxes { 3 } else { 0 },
                            "pieces": 100, "radius": st.inside_radius_m, "gap": 0.0
                        }]}))
                    } else {
                        Ok(json!({"objects": []}))
                    }
                }
                "get_collision_shapes" => {
                    let here = st.pos;
                    let rel = |p: Vec3| [p[0] - here[0], p[1] - here[1], p[2] - here[2]];
                    let boxes = if st.has_hull_boxes {
                        json!([
                            [rel([100.0, 0.0, 0.0]), [10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
                            [rel([0.0, 100.0, 0.0]), [10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
                            [rel([0.0, 0.0, 100.0]), [10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
                        ])
                    } else {
                        json!([])
                    };
                    Ok(json!({"objects": [{
                        "ball_id": "10", "type_name": st.structure_name, "boxes": boxes
                    }]}))
                }
                "get_cast_quote" => {
                    let dest = [
                        args["x"].as_f64().unwrap_or(st.pos[0]),
                        args["y"].as_f64().unwrap_or(st.pos[1]),
                        args["z"].as_f64().unwrap_or(st.pos[2]),
                    ];
                    let dist = args["distance"].as_f64().unwrap_or_else(|| norm(sub(dest, st.pos)));
                    Ok(Self::quote_json(&st, dist))
                }
                "cast_plot" => {
                    let dest = [
                        args["x"].as_f64().unwrap_or(st.pos[0]),
                        args["y"].as_f64().unwrap_or(st.pos[1]),
                        args["z"].as_f64().unwrap_or(st.pos[2]),
                    ];
                    let dist = args["distance"].as_f64().unwrap_or_else(|| norm(sub(dest, st.pos)));
                    st.last_plot_target = Some(dest);
                    let q = Self::quote_json(&st, dist);
                    let blocked = Self::is_inside(&st);
                    Ok(json!({
                        "aligned": !blocked,
                        "plot": {"aligned": !blocked, "quote": q}
                    }))
                }
                "cast_commit" => {
                    let from = st.pos;
                    let to = st.last_plot_target.take().unwrap_or(from);
                    st.pos = to;
                    st.cast_commits.push((from, to));
                    st.cast_status_ready = true;
                    Ok(json!({"committed": true, "pending": false, "charge_s": 1.0}))
                }
                "cast_abort" => {
                    st.last_plot_target = None;
                    Ok(json!({"aborted": true}))
                }
                "get_cast_status" => {
                    if let Some(dest) = st.last_plot_target {
                        let q = Self::quote_json(&st, norm(sub(dest, st.pos)));
                        let dir = normalize(sub(dest, st.pos)).unwrap_or([1.0, 0.0, 0.0]);
                        Ok(json!({
                            "plotted": true,
                            "charging": false,
                            "plot": {"aligned": !Self::is_inside(&st), "off_rad": 0.0, "direction": dir, "quote": q},
                            "arrival": Value::Null
                        }))
                    } else if st.cast_status_ready {
                        Ok(json!({
                            "plotted": false,
                            "charging": false,
                            "plot": Value::Null,
                            "arrival": {"outcome": "arrived", "off_m": 0.0, "solar_system_id": 1, "position": st.pos}
                        }))
                    } else {
                        Ok(json!({"plotted": false, "charging": false, "plot": Value::Null, "arrival": Value::Null}))
                    }
                }
                "fly_to" => {
                    let to = [
                        args["x"].as_f64().unwrap_or(st.pos[0]),
                        args["y"].as_f64().unwrap_or(st.pos[1]),
                        args["z"].as_f64().unwrap_or(st.pos[2]),
                    ];
                    st.pos = to;
                    st.flown_to.push(to);
                    Ok(json!({"flying": true}))
                }
                "stop_ship" => Ok(json!({"stopped": true})),
                "get_flight_state" => Ok(json!({"flying": false, "last_end": "arrived"})),
                "get_map_info" => Ok(json!({"system_id": 1, "title": "TestSys", "celestials": []})),
                "list_known_systems" => Ok(json!({"systems": []})),
                _ => Ok(json!({})),
            }
        }
    }

    fn test_structure_options(shade_pt: Option<Vec3>, home_point: Option<Vec3>) -> RunOptions {
        let mut overlay = gmind_mission::overlay::LocalOverlay::default();
        overlay.creches.insert(
            "Test Structure".to_owned(),
            gmind_mission::overlay::CrechePlan {
                hull: [
                    gmind_mission::overlay::HullBox { number: 0, centre: [100.0, 0.0, 0.0] },
                    gmind_mission::overlay::HullBox { number: 1, centre: [0.0, 100.0, 0.0] },
                    gmind_mission::overlay::HullBox { number: 2, centre: [0.0, 0.0, 100.0] },
                ],
                way_in: vec![[50.0, 0.0, 0.0]],
                way_out: vec![[500.0, 0.0, 0.0], [10_500.0, 0.0, 0.0]],
            },
        );
        if let Some(hp) = home_point {
            overlay.fuel.home_system_id = Some(1);
            overlay.fuel.home_point = Some(hp);
        }
        let mut opts = RunOptions {
            poll_interval: Duration::from_millis(1),
            overlay: Arc::new(overlay),
            ..RunOptions::default()
        };
        let mut atlas = ghost_world::Atlas::default();
        let sys = atlas.system_mut(1);
        sys.record_stars(&[[0.0, 0.0, 0.0]], 1_000);
        sys.frostline_m = Some(1.971e10);
        if let Some(pt) = shade_pt {
            sys.shades.push(ghost_world::atlas::AtlasShade {
                point: pt,
                occluder_ball_id: "shade-1".into(),
                occluder_type_name: "Asteroid".into(),
                external_k: 2.7,
                verified_ms: 1_000,
                notes: String::new(),
            });
        }
        opts.atlas = Some(atlas);
        opts
    }

    #[tokio::test(start_paused = true)]
    async fn flight_home_inside_structure_with_blocked_casts_exits_on_engines_then_casts_and_arrives() {
        let home = [50_000_000_000.0, 0.0, 0.0];
        let mut client = StructureCastClient::new([0.0, 0.0, 0.0], 5_000.0, "Test Structure", true, 670.0, None);
        let opts = test_structure_options(None, Some(home));
        gmind_nav::exec::home::execute_go_home(&mut client, Some(1), None, Some(home), false, false, 0.0, &opts)
            .await
            .expect("flight home should exit structure on engines, then cast home");
        let st = client.0.lock().unwrap();
        assert!(
            st.flown_to.iter().any(|p| norm(sub(*p, [10_500.0, 0.0, 0.0])) < 1.0),
            "expected ship to fly out to exit point on engines, got {:?}",
            st.flown_to
        );
        assert_eq!(st.cast_commits.len(), 1, "expected one cast commit after leaving structure");
        assert!(norm(sub(st.cast_commits[0].1, home)) < 1.0, "expected cast to arrive home");
    }

    #[tokio::test(start_paused = true)]
    async fn cast_to_far_point_inside_structure_exits_on_engines_then_casts_and_arrives() {
        let dest = [50_000_000_000.0, 0.0, 0.0];
        let mut client = StructureCastClient::new([0.0, 0.0, 0.0], 5_000.0, "Test Structure", true, 670.0, None);
        let opts = test_structure_options(None, None);
        gmind_nav::exec::cast::execute_cast(&mut client, None, Some(dest), None, false, 0.0, &opts)
            .await
            .expect("cast to far point should exit structure on engines, then cast and arrive");
        let st = client.0.lock().unwrap();
        assert!(
            st.flown_to.iter().any(|p| norm(sub(*p, [10_500.0, 0.0, 0.0])) < 1.0),
            "expected ship to fly out to exit point on engines, got {:?}",
            st.flown_to
        );
        assert_eq!(st.cast_commits.len(), 1, "expected one cast commit after leaving structure");
        assert!(norm(sub(st.cast_commits[0].1, dest)) < 1.0, "expected cast to arrive at far point");
    }

    #[tokio::test(start_paused = true)]
    async fn cast_from_structure_with_known_shade_beside_exit_waits_in_shade_not_sun() {
        let dest = [50_000_000_000.0, 0.0, 0.0];
        let shade = [11_000.0, 500.0, 0.0];
        let mut client = StructureCastClient::new(
            [0.0, 0.0, 0.0],
            5_000.0,
            "Test Structure",
            true,
            670.0,
            Some(shade),
        );
        let mut opts = test_structure_options(Some(shade), None);
        // Add an interior shade (inside the hull AABB) and a distant shade (500 km away);
        // nearest_exit_shade must skip both and pick `shade` beside the exit.
        if let Some(atlas) = opts.atlas.as_mut() {
            let sys = atlas.system_mut(1);
            for pt in [[50.0, 50.0, 50.0], [500_000.0, 0.0, 0.0]] {
                sys.shades.push(ghost_world::atlas::AtlasShade {
                    point: pt,
                    occluder_ball_id: "other-shade".into(),
                    occluder_type_name: "Asteroid".into(),
                    external_k: 2.7,
                    verified_ms: 1_000,
                    notes: String::new(),
                });
            }
        }
        gmind_nav::exec::cast::execute_cast(&mut client, None, Some(dest), None, false, 0.0, &opts)
            .await
            .expect("cast should exit structure, wait in nearest known shade, then cast");
        let st = client.0.lock().unwrap();
        assert!(
            st.flown_to.iter().any(|p| norm(sub(*p, shade)) < 1.0),
            "expected ship to fly into shade beside exit, got {:?}",
            st.flown_to
        );
        assert_eq!(st.cast_commits.len(), 1);
        assert!(
            norm(sub(st.cast_commits[0].0, shade)) < 1.0,
            "expected cast to launch from shade {:?}, launched from {:?}",
            shade,
            st.cast_commits[0].0
        );
    }

    #[tokio::test(start_paused = true)]
    async fn escape_cast_away_inside_structure_exits_on_engines_then_casts_away() {
        let mut client = StructureCastClient::new([0.0, 0.0, 0.0], 5_000.0, "Test Structure", true, 670.0, None);
        let opts = test_structure_options(None, None);
        let state = ghost_world::safety_filter::WorldState {
            pos: [0.0, 0.0, 0.0],
            external_k: 2.7,
            internal_k: 40.0,
            overheat_at_k: 500.0,
            cap_mj: 500.0,
            ..Default::default()
        };
        let out = gmind_nav::guard::cast_away(&mut client, &state, &opts)
            .await
            .expect("cast_away inside structure should exit on engines then cast away");
        assert!(out.contains("CastToColdSpace"), "unexpected cast_away result: {out}");
        let st = client.0.lock().unwrap();
        assert!(
            st.flown_to.iter().any(|p| norm(sub(*p, [10_500.0, 0.0, 0.0])) < 1.0),
            "expected escape to fly out of structure on engines first, got {:?}",
            st.flown_to
        );
        assert_eq!(st.cast_commits.len(), 1, "expected one escape cast after leaving structure");
    }

    #[tokio::test(start_paused = true)]
    async fn cast_in_open_with_one_rock_in_the_way_still_goes_round_as_before() {
        const HERE: Vec3 = [1.0e11, 0.0, 0.0];
        const DEST: Vec3 = [1.0e11, 0.0, 5.0e10];
        let mut game = LeapGame::new(HERE, DEST, 40.0);
        game.rock = Some(([1.0e11, 0.0, 5_000.0], 500.0));
        let log_file = tempfile::NamedTempFile::new().unwrap();
        let opts = RunOptions {
            log: Some(gmind_mission::telemetry::LogSink::spawn(log_file.path(), "test").unwrap()),
            ..RunOptions::default()
        };
        let out = gmind_nav::exec::cast::execute_cast(&mut game, None, Some(DEST), None, false, 0.0, &opts)
            .await
            .expect("open-space cast blocked by one rock should still go round");
        assert!(
            out["via"].is_array() || game.calls.get("cast_commit").copied().unwrap_or(0) >= 1,
            "expected open-space cast to go round and arrive: {out}"
        );
        drop(opts);
        let log_text = std::fs::read_to_string(log_file.path()).unwrap();
        assert!(
            !log_text.contains("\"structure_exit\""),
            "open-space rock must not trigger structure_exit: {log_text}"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn cast_inside_unknown_structure_with_no_way_out_fails_and_names_structure() {
        let dest = [500_000_000.0, 0.0, 0.0];
        let mut client = StructureCastClient::new([0.0, 0.0, 0.0], 5_000.0, "Vault 99", false, 670.0, None);
        let opts = RunOptions {
            poll_interval: Duration::from_millis(1),
            ..RunOptions::default()
        };
        let err = gmind_nav::exec::cast::execute_cast(&mut client, None, Some(dest), None, false, 0.0, &opts)
            .await
            .expect_err("unknown structure with no way out must fail");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("Vault 99"),
            "expected error to name enclosing structure Vault 99, got: {msg}"
        );
        let st = client.0.lock().unwrap();
        assert!(st.cast_commits.is_empty(), "must not commit any cast when no way out exists");
    }
}

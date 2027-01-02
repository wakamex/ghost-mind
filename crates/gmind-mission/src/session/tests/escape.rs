use super::*;
use gmind_testgame::leap_game::LISTS_WITHIN_M;

#[tokio::test(start_paused = true)]
async fn an_escape_finds_the_shade_of_what_it_first_saw_at_the_speed_of_a_leap() {
    for speed_mps in [500.0, 2_000.0, 6_000.0] {
        let mut game = LeapGame::with_small_rock();
        (game.velocity, game.reply_gap_s) = ([0.0, 0.0, speed_mps], 0.02);
        // It comes to rest beside the rock, whose outline the game may tell.
        game.position = [499_000.0, 0.0, 2_000.0 - 3.7 * speed_mps];
        game.rock_hull = game.rock_hull.filter(|_| speed_mps > 1_000.0);
        let (_, log) = watch_game(&mut game, "seen_fast", 120, None).await;
        assert!(game.shaded(), "{speed_mps} m/s: {:?} {:?}", game.position, game.flown_from);
        assert_eq!(named(&log, "no_shade").len(), 0, "{speed_mps} m/s");
        // Not for every correction of the place.
        let orders = named(&log, "arbiter");
        assert!(orders.len() <= 3, "{speed_mps} m/s: {orders:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_flight_into_a_small_shade_is_not_given_up_before_the_ship_stands() {
    for start_m in 0..8 {
        let mut game = LeapGame::with_small_rock();
        game.arrives_mps = 27.0;
        game.position[2] = 10.0 * f64::from(start_m);
        let (_, log) = watch_game(&mut game, "small_shade", 90, None).await;
        assert!(game.shaded(), "{start_m}: {:?}", game.position);
        assert_eq!(named(&log, "no_shade").len(), 0, "{start_m}: {:?}", game.flown_from);
    }
}

#[tokio::test(start_paused = true)]
async fn an_escape_goes_on_to_the_next_shade_when_it_finds_no_way_to_one() {
    let mut game = LeapGame::with_small_rock();
    // So near the ship goes there by sublight.
    game.rock = Some(([500_000.0, 0.0, 500.0], 60.0));
    game.wall = |from, to| (from[2] < 250.0) != (to[2] < 250.0);
    game.others = vec![("rock-2", [500_000.0, 0.0, -6_000.0], 60.0)];
    let (_, log) = watch_game(&mut game, "blocked_shade", 200, None).await;
    assert_eq!(named(&log, "no_shade").len(), 1, "{:?}", game.flown_from);
    assert!(game.shaded(), "{:?} {:?}", game.position, game.flown_from);
}

#[tokio::test(start_paused = true)]
async fn an_escape_ends_in_the_sun_only_when_there_is_no_shade_away_from_those_it_left() {
    let beside = |name, y: f64| (name, [503_000.0, y, 0.0], [10.0, 0.0, 0.0]);
    // The shade of a large rock reaches far beyond those beside it.
    for (tag, radius_m, hits) in [
        ("no_shade_at_all", 1.0, vec![]),
        ("hit_without_shade", 1.0, vec![(1.0, 16.0)]),
        ("shade_beside_them", 1_000.0, vec![]),
    ] {
        let mut game = LeapGame::new([501_100.0, 0.0, 0.0], [0.0; 3], 0.0);
        (game.rock, game.sunny_k) = (Some(([500_000.0, 0.0, 0.0], radius_m)), 300.0);
        game.players = vec![beside("First", 0.0), beside("Second", 500.0), beside("Third", 1_000.0)];
        game.hits = hits;
        let (_, log) = watch_game(&mut game, tag, 150, None).await;
        let modes = named(&log, "mode");
        let modes: Vec<_> = modes.iter().map(|mode| mode["to"].as_str().unwrap()).collect();
        assert_eq!(modes, ["Rest", "Escape", "Rest"], "{tag}: {:?}", game.flown_from);
        assert_eq!(game.shaded(), radius_m > 1.0, "{tag}: {:?}", game.position);
        assert!(norm(sub(game.position, [503_000.0, 0.0, 0.0])) > 25_000.0, "{tag}: {:?}", game.position);
    }
}

#[tokio::test(start_paused = true)]
async fn an_escape_flies_straight_to_the_shade_of_the_outline_a_body_has() {
    // The outline is beside the centre, or too thin for a ship, which then goes to the next body.
    for (tag, outline) in [("beside", ([0.0, 300.0, 0.0], 60.0)), ("thin", ([0.0, 30.0, 0.0], 5.0))] {
        let mut game = LeapGame::with_small_rock();
        game.rock_hull = Some(outline);
        game.others = vec![("rock-2", [500_000.0, 0.0, -6_000.0], 60.0)];
        let (_, log) = watch_game(&mut game, tag, 200, None).await;
        assert!(game.shaded(), "{tag}: {:?}", game.position);
        assert_eq!((game.engaged.len(), named(&log, "no_shade").len()), (1, 0), "{tag}: {:?}", game.flown_from);
    }
}

#[tokio::test(start_paused = true)]
async fn an_escape_goes_on_from_a_place_that_is_in_the_sun_after_all() {
    // Another rock, or a place where the ship once rested in the cold.
    let (centre, cold) = ([500_000.0, 0.0, -6_000.0], [500_148.0, 0.0, -6_000.0]);
    for (tag, id) in [("next_rock", "rock-2"), ("last_cold_place", "hidden")] {
        let mut game = LeapGame::with_deceptive_rock();
        game.others = vec![(id, centre, 60.0)];
        let dir = temp_dir(tag);
        if id == "hidden" {
            let mut atlas = Atlas::default();
            let shade = json!({"point": cold, "external_k": 2.7, "verified_ms": 1});
            let shade = serde_json::from_value(shade).unwrap();
            atlas.system_mut(game.system_id()).record_verified_shade(shade);
            atlas.save(&dir.join("atlas.json")).unwrap();
        }
        let (_, log) = Box::pin(watch_session(&mut game, &dir, 200, None)).await.unwrap();
        let tried = named(&log, "no_shade");
        assert!(game.shaded(), "{tag}: {:?} {tried:?}", game.position);
        assert_eq!(tried.len(), 1, "{tag}: {tried:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[tokio::test(start_paused = true)]
async fn in_shade_the_ship_knows_how_hot_the_sun_outside_is_even_after_a_restart() {
    let dir = temp_dir("sunlight");
    let mut game = LeapGame::with_small_rock();
    for start in ["in the sun", "in shade"] {
        let (_, log) = Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap();
        let states = named(&log, "psf_snapshot");
        let state = &states.last().unwrap()["state"];
        assert_eq!(state["external_k"], 2.7, "started {start}");
        let sunlit_k = state["sunlit_external_k"].as_f64().unwrap();
        assert!((sunlit_k - game.sun_k).abs() < 1.0, "started {start}: {sunlit_k}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn a_shade_goal_goes_on_from_a_place_that_is_in_the_sun_after_all() {
    for (tag, mut game, tried) in [("small", LeapGame::with_small_rock(), 0), ("next", LeapGame::with_deceptive_rock(), 1)] {
        game.sunny_k = 200.0;
        if tried > 0 {
            game.others = vec![("rock-2", [500_000.0, 0.0, -6_000.0], 60.0)];
        }
        let (_, log) = watch_game(&mut game, tag, 200, Some(r#"[{"do": "flight", "to": "shade"}]"#)).await;
        assert_eq!(named(&log, "mission_done").len(), 1, "{tag}: {:?}", named(&log, "arbiter"));
        assert!(game.shaded(), "{tag}: {:?}", game.position);
        assert_eq!(named(&log, "no_shade").len(), tried, "{tag}: {:?}", game.flown_from);
    }
}

#[tokio::test(start_paused = true)]
async fn a_ship_that_found_no_shade_casts_away_when_the_next_one_is_far() {
    // It has more injuries than a goal may cast with.
    for (tag, next_m, casts) in [("near", 3_000.0, 0), ("far", -200_000.0, 1)] {
        let mut game = LeapGame::with_deceptive_rock();
        game.fit_cast_gear();
        game.mock.set_default("get_shell_status", json!({"shell_points": 65.0, "shell_points_cap": 100.0}));
        game.others = vec![("rock-2", [500_000.0, 0.0, next_m], 60.0)];
        let (_, log) = watch_game(&mut game, tag, 150, None).await;
        assert_eq!(named(&log, "no_shade").len(), 1, "{tag}");
        assert_eq!(game.casts.len(), casts, "{tag}: {:?}", named(&log, "arbiter"));
        assert!(game.shaded(), "{tag}: {:?}", game.position);
    }
}

#[tokio::test(start_paused = true)]
async fn an_escape_from_company_ends_in_shade_unless_a_goal_flies_on() {
    // The ship leaves the shade of one rock, and is in the sun when they are out of reach.
    let (rock, other) = ([500_000.0, 0.0, 68_000.0], [500_000.0, 0.0, 0.0]);
    let beside = |name, y: f64| (name, [503_000.0, y, 0.0], [10.0, 0.0, 0.0]);
    let goal = r#"[{"do": "flight", "to": "point", "point": [500000.0, 100000.0, 0.0]}]"#;
    for (tag, mission, ends) in [
        ("no_goal", None, (vec!["Rest", "Escape", "Rest"], true)),
        // (the flight begins before a second look tells that they move)
        ("goal", Some(goal), (vec!["Rest", "Mission", "Escape", "Mission", "Rest"], false)),
        // This one has flown its round before they come, and the next is not due yet.
        ("next_round", Some(ROUNDS), (vec!["Rest", "Mission", "Rest", "Rest", "Escape", "Rest"], true)),
    ] {
        let mut game = LeapGame::new([501_100.0, 0.0, 0.0], [0.0; 3], 0.0);
        (game.rock, game.others) = (Some((rock, 1_000.0)), vec![("rock-2", other, 1_000.0)]);
        // Keep the ship cool enough that a 100 km goal Leap in 560 K sun (with Leap engine heat
        // and residual tail counted) stays below the 450 K warning line while testing company escape.
        game.sunny_k = 200.0;
        let dir = temp_dir(tag);
        mission.inspect(|steps| put_on_stack(&dir, steps));
        if tag == "next_round" {
            Box::pin(watch_session(&mut game, &dir, 5, None)).await.unwrap();
        }
        game.players = vec![beside("First", 0.0), beside("Second", 500.0), beside("Third", 1_000.0)];
        // (the two looks at whether the three of them move take requests that the Leap wants right after)
        game.may_wait_s = 3.0;
        // It leaves in a direction of its own each time, and the longest way back into shade takes 130 s
        // plus Escape->Rest settle ticks.
        let (_, log) = Box::pin(watch_session(&mut game, &dir, 200, None)).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let modes = named(&log, "mode");
        let modes: Vec<_> = modes.iter().map(|mode| mode["to"].as_str().unwrap()).collect();
        assert_eq!((modes, game.shaded()), ends, "{tag}: {:?} {:?}", game.position, game.flown_from);
    }
}

#[tokio::test(start_paused = true)]
async fn an_escape_of_a_ship_that_cannot_move_ends_when_the_fight_is_over() {
    let mut game = LeapGame::new([501_000.0, 0.0, 0.0], [0.0; 3], 0.0);
    (game.rock, game.sunny_k) = (Some(([500_000.0, 0.0, 1_500.0], 1_000.0)), 300.0);
    (game.cruise_mps, game.leap_mps, game.hits) = (0.0, 0.0, vec![(5.0, 16.0)]);
    let (_, log) = watch_game(&mut game, "held", 90, None).await;
    let modes = named(&log, "mode");
    let modes: Vec<_> = modes.iter().map(|mode| mode["to"].as_str().unwrap()).collect();
    assert_eq!(modes, ["Rest", "Escape", "Rest"], "{:?} {:?}", game.position, game.flown_from);
}

#[tokio::test(start_paused = true)]
async fn the_atlas_forgets_a_shade_that_is_gone() {
    let mut game = LeapGame::with_small_rock();
    (game.rock, game.others) = (Some(([9e8, 0.0, 0.0], 60.0)), Vec::new());
    let dir = temp_dir("shade_gone");
    let path = dir.join("atlas.json");
    let mut atlas = Atlas::default();
    for z in [2_000.0, 1e8] {
        let shade = json!({"point": [500_000.0, 0.0, z], "external_k": 2.7, "verified_ms": 1});
        atlas.system_mut(game.system_id()).record_verified_shade(serde_json::from_value(shade).unwrap());
    }
    atlas.save(&path).unwrap();
    Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap();
    let left = &Atlas::load(&path).unwrap().systems[&game.system_id()].shades;
    assert_eq!(left.iter().map(|shade| shade.point[2]).collect::<Vec<_>>(), [1e8]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn the_atlas_keeps_no_shade_that_the_ship_only_flew_through() {
    for (speed_mps, kept) in [(0.0, 1), (400.0, 0)] {
        let mut game = LeapGame::new([510_000.0, 0.0, -400.0], [0.0; 3], 0.0);
        (game.rock, game.velocity) = (Some(([500_000.0, 0.0, 0.0], 1_000.0)), [0.0, 0.0, speed_mps]);
        (game.sunny_k, game.sun_k) = (200.0, 250.0);
        let dir = temp_dir("flown_through");
        Box::pin(watch_session(&mut game, &dir, 20, None)).await.unwrap();
        let atlas = Atlas::load(&dir.join("atlas.json")).unwrap_or_default();
        let shades = atlas.systems.values().map(|system| system.shades.len()).sum::<usize>();
        assert_eq!(shades, kept, "{speed_mps} m/s: {:?}", game.position);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[tokio::test(start_paused = true)]
async fn daemon_escape_after_a_landing_starts_the_moment_the_game_gives_the_ship_back() {
    for hold_s in [6.13, 17.41] {
        let (mut game, _) = game_with_far_shade();
        (game.landed_s, game.hold_s) = (0.0, hold_s);
        watch_game(&mut game, "escape_after_landing", 26, None).await;
        assert_eq!(game.too_early, 1, "the escape did not begin while the game had the ship");
        let (flown_s, engaged_s) = (game.flown_from[0].0, game.engaged[0].0);
        assert!(flown_s - hold_s < 0.7, "free at {hold_s} s, off at {flown_s:.2} s");
        // The nose is 102 degrees off the line to the shade, and comes to rest on it after 3 s.
        assert!(engaged_s - flown_s < 3.7, "off at {flown_s:.2} s, Leap at {engaged_s:.2} s");
    }
}

#[tokio::test(start_paused = true)]
async fn an_escape_cast_that_arrives_ends_the_contact_it_answered() {
    // Hit by raiders the game does not list, a second time while the cast charges. The last hit
    // finds the ship long after its landing.
    let before = [(10.0, 16.1), (20.0, 49.2)];
    for (tag, after, casts) in [("escape_cast", None, 1), ("escape_again", Some((120.0, 30.0)), 2)] {
        let mut game = LeapGame::new([4.0e9, 0.0, 0.0], [0.0; 3], 0.0);
        game.fit_cast_gear();
        // The client lost the server during an earlier cast.
        game.phase = Some("formation");
        game.hits = before.into_iter().chain(after).collect();
        let (_, log) = watch_game(&mut game, tag, 240, None).await;
        assert!(game.time_s > 200.0, "{tag}: watched for only {:.0} s", game.time_s);
        let landed_s = game.landed_s - after.map_or(0.0, |hit| hit.0);
        assert!((10.0..60.0).contains(&landed_s), "{tag}: landed {landed_s:.1} s after the hit");
        assert_eq!(game.casts.len(), casts, "{tag}: {:?}", named(&log, "arbiter"));
    }
}

#[tokio::test(start_paused = true)]
async fn a_ship_with_nothing_to_get_away_with_goes_on_among_strangers() {
    let place = |z: f64| [4.0e9, 0.0, z];
    let route = json!([{"do": "flight", "to": "point", "point": place(2_000.0), "gap": 100.0}]).to_string();
    for (tag, attackers, done) in [("strangers", vec![], 1), ("robber", vec!["Robber"], 0)] {
        let mut game = LeapGame::new(place(0.0), place(2_000.0), 0.0);
        game.strip();
        game.players = vec![("Robber", place(1_000.0), [0.0; 3])];
        game.attackers = attackers;
        let (_, log) = watch_game(&mut game, tag, 60, Some(&route)).await;
        assert_eq!(named(&log, "mission_done").len(), done, "{tag}: {log:#?}");
    }
}

/// Raiders who hit the ship less often from farther away are left by Leap before the cast, unless the ship would live
/// through that as well. The cast begins as soon as the Leap is let go of. The list of ships does not tell of their first
/// shot who fired it.
#[tokio::test(start_paused = true)]
async fn a_ship_leaps_away_from_raiders_before_it_casts_when_it_would_hardly_live_through_the_cast() {
    const HERE: Vec3 = [600_000.0, 0.0, 0.0];
    let place = add(HERE, [0.0, 2_000.0, 0.0]);
    for (tag, raiders, hull_damage, leaps) in [
        ("few", vec![("Wright", place, [0.0; 3]); 2], 1_950.0, 0),
        ("pack", vec![("Shambler", place, [0.0; 3]); 12], 0.0, 1),
        // These would still be likely to destroy it from where the Leap is let go of, but by then it is fastest to cast.
        ("far_guns", vec![("Wright", place, [0.0; 3]); 4], 600.0, 1),
    ] {
        let mut game = LeapGame::new(HERE, [500_000.0, 0.0, 0.0], 0.0);
        game.fit_cast_gear();
        (game.raiders, game.ship.hull_damage) = (raiders, hull_damage);
        game.hits = vec![(5.0, 41.0)];
        let (_, log) = watch_game(&mut game, tag, 90, Some(r#"[{"do": "wait", "seconds": 60}]"#)).await;
        assert_eq!((game.engaged.len(), game.casts.len()), (leaps, 1), "{tag}: {:?}", named(&log, "arbiter"));
        let Some((released_s, at)) = game.released.first() else { continue };
        let (flown, from_them) = (sub(*at, HERE), sub(HERE, place));
        let ahead = dot(flown, from_them) / norm(flown) / norm(from_them);
        assert!(norm(flown) > 20_000.0 && ahead > 0.7, "{tag}: {:.0} m away, {ahead:.2} straight", norm(flown));
        let cast_s = game.set_out_s - released_s;
        assert!((0.0..8.0).contains(&cast_s), "{tag}: cast {cast_s:.1} s after the release");
    }
}

/// Raiders do not follow a ship. Where the sun hardly heats it, a cast that charges for a few seconds is enough, but
/// right after a landing the game does not tell yet how strong the sun is.
#[tokio::test(start_paused = true)]
async fn a_ship_casts_only_a_short_way_from_raiders_where_it_may_stay_in_the_light() {
    const HERE: Vec3 = [600_000.0, 0.0, 0.0];
    let raider = |game: &mut LeapGame| {
        game.raiders = vec![("Wright", add(HERE, [0.0, 2_000.0, 0.0]), [0.0; 3]); 2];
        game.ship.hull_damage = 1_950.0;
    };
    let player = |game: &mut LeapGame| {
        game.players = vec![("Stranger", add(HERE, [0.0, 18_000.0, 0.0]), [0.0; 3])];
        game.later = vec![(5.0, |game| game.tell_of_hit("9 from Stranger [TAG] - Cutting Laser - Hits"))];
    };
    // Who hits it, the light outside, whether something is ahead of it, and how straight ahead it casts if not far away.
    type Case<'a> = (&'a str, &'a dyn Fn(&mut LeapGame), f64, bool, Option<f64>);
    let cases: [Case; 5] = [
        ("raider", &raider, 100.0, false, Some(1.0)),
        ("raider_behind_a_rock", &raider, 100.0, true, Some(0.0)),
        ("raider_in_a_hot_sun", &raider, 480.0, false, None),
        ("raider_after_a_landing", &raider, 295.0, false, None),
        ("player", &player, 100.0, false, None),
    ];
    for (tag, comes, sun_k, is_blocked, straight) in cases {
        let mut game = LeapGame::new(HERE, [500_000.0, 0.0, 0.0], 0.0);
        game.fit_cast_gear();
        // The only rock is too far away for its shade.
        game.rock = Some((add(HERE, [0.0, 0.0, 1.0e9]), 500.0));
        (game.sun_k, game.sunny_k) = (sun_k, sun_k.min(120.0));
        game.hits = vec![(5.0, 41.0)];
        comes(&mut game);
        let nose = game.nose;
        game.snag = is_blocked.then(|| (add(HERE, scale(nose, 3_000.0)), 1_000.0));
        let (_, log) = watch_game(&mut game, tag, 90, Some(r#"[{"do": "wait", "seconds": 60}]"#)).await;
        let leaps = usize::from(tag == "player");
        assert_eq!((game.casts.len(), game.engaged.len()), (1, leaps), "{tag}: {:?}", named(&log, "arbiter"));
        let way = sub(game.casts[0], HERE);
        let Some(straight) = straight else {
            assert!(norm(way) > 1.0e10, "{tag}: {:.0} km", norm(way) / 1_000.0);
            continue;
        };
        assert!((norm(way) - 2_500_000.0).abs() < 1.0, "{tag}: {:.0} km", norm(way) / 1_000.0);
        assert!((dot(way, nose) / norm(way) - straight).abs() < 1e-6, "{tag}: {way:?} for {nose:?}");
        // It stays there.
        assert!(norm(sub(game.position, game.casts[0])) < 1.0, "{tag}: {:?}", game.flown_from);
    }
}

/// Raiders lock a ship again some seconds after its landing and shoot from thousands of kilometers away. Neither the list
/// of ships nor the events tell that they hit nothing from there.
#[tokio::test(start_paused = true)]
async fn raiders_who_shoot_end_a_mission_only_when_they_could_kill_the_ship_or_could_be_players() {
    const HERE: Vec3 = [600_000.0, 0.0, 0.0];
    // The list of ships names an attacker only after its first shot.
    let first_shot: Change = |game| game.tell_of_attack("Shambler");
    let listed: Change = |game| game.attackers = vec!["Shambler"];
    let pack: Change = |game| game.raiders = vec![("Shambler", add(game.position, [0.0, 5_000.0, 0.0]), [0.0; 3]); 15];
    let hit: Change = |game| {
        game.ship.hull_damage += 26.0;
        game.tell_of_hit("26 from Some object - Hits");
    };
    // The game leaves out what some ships are, and so they could be players'.
    let (told, untold) = (None, Some("Shambler"));
    for (tag, details, many, km, shots, leaves) in [
        ("far_shots", told, 8, 2_567.0, vec![(5.0, listed), (5.0, first_shot), (25.0, first_shot)], None),
        ("near_shots", told, 1, 30.0, vec![(5.0, listed), (5.0, first_shot), (25.0, first_shot)], None),
        ("near_hit", told, 1, 30.0, vec![(5.0, listed), (5.0, first_shot), (8.0, hit)], None),
        ("pack_shots", told, 0, 0.0, vec![(5.0, pack), (5.0, listed), (5.0, first_shot)], Some(5.0..7.0)),
        ("pack_first_shot", told, 0, 0.0, vec![(5.0, pack), (5.0, first_shot)], Some(5.0..7.0)),
        ("untold_far_shots", untold, 1, 178.5, vec![(5.0, listed), (5.0, first_shot), (25.0, first_shot)], None),
        ("untold_far_hit", untold, 1, 178.5, vec![(5.0, listed), (5.0, first_shot), (8.0, hit)], Some(8.0..10.0)),
        ("untold_near_shots", untold, 1, 90.0, vec![(5.0, listed), (5.0, first_shot)], Some(5.0..7.0)),
        ("untold_near_first_shot", untold, 1, 90.0, vec![(5.0, first_shot)], Some(5.0..7.0)),
    ] {
        let mut game = LeapGame::new(HERE, [500_000.0, 0.0, 0.0], 0.0);
        game.fit_cast_gear();
        game.raiders = vec![("Shambler", add(HERE, [0.0, km * 1_000.0, 0.0]), [0.0; 3]); many];
        (game.later, game.untold) = (shots, details);
        let flight = json!([{"do": "flight", "to": "point", "point": add(HERE, [3_000.0, 0.0, 0.0]), "gap": 100}]).to_string();
        let (_, log) = watch_game(&mut game, tag, 90, Some(&flight)).await;
        let left_s: Vec<f64> = escapes(&log).iter().map(|span| span.start).collect();
        let (errors, failed) = (named(&log, "goal_error"), named(&log, "goal_failed"));
        let done = named(&log, "mission_done").len();
        let Some(due_s) = leaves else {
            assert!(left_s.is_empty() && game.casts.is_empty(), "{tag}: left at {left_s:?}");
            assert!(errors.is_empty() && done == 1, "{tag}: {errors:?}");
            continue;
        };
        assert!(left_s.len() == 1 && due_s.contains(&left_s[0]), "{tag}: left at {left_s:?}, not in {due_s:?}");
        // From those who do not go on attacking a Leap is enough.
        let is_gone = game.casts.len() == 1 || game.attackers.is_empty() && !game.engaged.is_empty();
        assert!(is_gone && done == 0, "{tag}: {failed:?} {:?}", named(&log, "arbiter"));
    }
}

/// Three raiders come from 9.6 km away, whose first hit would fall after 74 s, to a ship with 2,100 hull points and no gun.
#[tokio::test(start_paused = true)]
async fn an_unarmed_ship_is_on_its_way_out_before_the_first_hit_of_raiders_who_close_in() {
    const HERE: Vec3 = [600_000.0, 0.0, 0.0];
    type Settings = &'static [(&'static str, f64)];
    let cases: [(&str, f64, Settings, bool); 6] = [
        ("close_in", -55.0, &[], true),
        ("move_away", 55.0, &[], false),
        // The mission decides otherwise.
        ("outlook_off", -55.0, &[("raider_outlook_s", 0.0)], false),
        ("risks_taken", -55.0, &[("max_death_chance", 1.0), ("max_gear_loss_chance", 1.0)], false),
        // Each of the two risks is a reason of its own.
        ("gear_at_risk", -55.0, &[("max_death_chance", 1.0)], true),
        ("ship_at_risk", -55.0, &[("max_gear_loss_chance", 1.0)], true),
    ];
    for (tag, mps, settings, leaves) in cases {
        let mut mission = json!({"format": 1, "steps": [{"do": "wait", "seconds": 90}]});
        for (name, value) in settings {
            mission[*name] = json!(value);
        }
        let mut game = LeapGame::new(HERE, [500_000.0, 0.0, 0.0], 0.0);
        game.fit_cast_gear();
        game.raiders = vec![("Grave Caird", add(HERE, [0.0, 9_600.0, 0.0]), [0.0, mps, 0.0]); 3];
        let (_, log) = watch_game(&mut game, tag, 60, Some(&mission.to_string())).await;
        let left_s: Vec<f64> = escapes(&log).iter().map(|span| span.start).collect();
        assert_eq!(left_s.first().is_some_and(|at_s| *at_s < 15.0), leaves, "{tag}: left at {left_s:?}");
        let gets_away = !(game.casts.is_empty() && game.engaged.is_empty());
        assert_eq!(gets_away, leaves, "{tag}: {:?}", named(&log, "arbiter"));
    }
}

/// Three raiders shoot at a ship while they come nearer, from where they hit it hardly ever to right beside it.
#[tokio::test(start_paused = true)]
async fn a_ship_leaves_the_same_raiders_the_later_the_more_risk_its_mission_accepts() {
    const HERE: Vec3 = [600_000.0, 0.0, 0.0];
    // It flies all the while, because a ship at rest with so little hull left leaves whoever attacks it at once.
    let flight = json!({"do": "flight", "to": "point", "point": add(HERE, [-6_400.0, 0.0, 0.0]), "gap": 100, "economy": 1.0});
    let mut left_s = Vec::new();
    for (tag, limit) in [("careful", Some(0.02)), ("usual", None), ("bold", Some(0.5))] {
        // Here it is not to leave before they open fire.
        let mut mission = json!({"format": 1, "raider_outlook_s": 0.0, "steps": [flight]});
        if let Some(limit) = limit {
            mission["max_death_chance"] = json!(limit);
        }
        let mut game = LeapGame::new(HERE, [500_000.0, 0.0, 0.0], 0.0);
        game.fit_cast_gear();
        game.rock = Some((add(HERE, [0.0, 0.0, 1.0e9]), 500.0));
        (game.sun_k, game.sunny_k) = (100.0, 100.0);
        game.raiders = vec![("Wright", add(HERE, [0.0, 120_000.0, 0.0]), [0.0, -2_000.0, 0.0]); 3];
        (game.attackers, game.ship.hull_damage) = (vec!["Wright"], 1_600.0);
        let (_, log) = watch_game(&mut game, tag, 70, Some(&mission.to_string())).await;
        let first = escapes(&log).first().map(|span| span.start);
        left_s.push(first.unwrap_or_else(|| panic!("{tag}: {:?}", named(&log, "arbiter"))));
    }
    assert!(left_s[0] < left_s[1] && left_s[1] < left_s[2], "{left_s:?}");
}

/// What `on_escape` names comes first, and gmind's own way out where it names nothing or its cast does not work.
#[tokio::test(start_paused = true)]
async fn a_mission_says_where_it_escapes_to_from_raiders_and_whether_it_goes_on_then() {
    const HERE: Vec3 = [600_000.0, 0.0, 0.0];
    let home = add(HERE, [0.0, -2.0e9, 0.0]);
    let works: Change = |_| ();
    let refused: Change = |game| game.reach_m = 1.0e9;
    // Only the plotted cast tells of what is in its way.
    let blocked: Change = |game| game.snag = Some((add(HERE, [0.0, -3_000.0, 0.0]), 1_000.0));
    for (tag, says, change, gets_home, goes_on) in [
        // No escape ends a mission that only waits and says nothing of them, because it does not need the ship.
        ("says_nothing", None, works, false, true),
        ("default", Some(r#""default""#), works, false, false),
        ("home", Some(r#"{"action": "default", "to": "home"}"#), works, true, false),
        ("point", Some(r#"{"action": "default", "to": [600000.0, -2.0e9, 0.0]}"#), works, true, false),
        ("go_on", Some(r#"{"action": "default", "go_on": True}"#), works, false, true),
        ("home_and_go_on", Some(r#"{"action": "default", "to": "home", "go_on": True}"#), works, true, true),
        ("home_refused", Some(r#"{"action": "default", "to": "home"}"#), refused, false, false),
        ("home_blocked", Some(r#"{"action": "default", "to": "home"}"#), blocked, false, false),
    ] {
        let mut mission = json!({"format": 1, "steps": [{"do": "wait", "seconds": 60}]});
        if let Some(says) = says {
            mission["on_escape"] = json!(format!("def away(ctx):\n    return {says}\n"));
        }
        let mut overlay = LocalOverlay::default();
        overlay.fuel.home_point = Some(home);
        let mut game = LeapGame::new(HERE, [500_000.0, 0.0, 0.0], 0.0);
        game.fit_cast_gear();
        game.rock = Some((add(HERE, [0.0, 0.0, 1.0e9]), 500.0));
        (game.sun_k, game.sunny_k) = (100.0, 100.0);
        game.raiders = vec![("Wright", add(HERE, [0.0, 2_000.0, 0.0]), [0.0; 3]); 2];
        (game.ship.hull_damage, game.hits) = (1_950.0, vec![(5.0, 41.0)]);
        change(&mut game);
        let dir = temp_dir(tag);
        put_on_stack(&dir, &mission.to_string());
        let (_, log) = Box::pin(watch_session_from(&mut game, &dir, 200, None, overlay)).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(game.casts.len(), 1, "{tag}: {:?}", named(&log, "arbiter"));
        let (way_m, from_home_m) = (norm(sub(game.casts[0], HERE)), norm(sub(game.casts[0], home)));
        assert_eq!(from_home_m < 1_000.0, gets_home, "{tag}: {way_m:.0} m away");
        assert!(gets_home || (way_m - 2_500_000.0).abs() < 1.0, "{tag}: {way_m:.0} m away");
        let ends = (named(&log, "mission_done").len(), named(&log, "goal_failed").len());
        assert_eq!(ends, if goes_on { (1, 0) } else { (0, 1) }, "{tag}: {:?}", named(&log, "escape_start"));
    }
}

/// Three raiders at rest do not attack, so gmind itself would stay. A rule of the mission's own goes by what it is told of
/// them, and the ship goes where it says.
#[tokio::test(start_paused = true)]
async fn a_mission_leaves_raiders_by_a_rule_of_its_own_before_they_attack() {
    const HERE: Vec3 = [600_000.0, 0.0, 0.0];
    const BY_CHANCE: &str = r#"
def away(ctx):
    raiders = ctx["raiders"]
    if raiders["death_chance_if_it_stays"] > 0.5 and raiders["death_chance_if_it_leaves"] < 0.1:
        return {"action": "escape", "to": "home", "go_on": True}
    return "default"
"#;
    const BY_KIND: &str = r#"
def away(ctx):
    for ship in ctx["raiders"]["ships"]:
        if ship["type_name"] == "Wright" and ship["distance_m"] < 60000:
            return {"action": "escape", "to": "home", "go_on": True}
    return "default"
"#;
    const ACCEPTS_BEING_SEEN: &str = r#"
def away(ctx):
    if ctx["raiders"]["ships"]:
        return {"action": "escape", "to": "home", "may_reveal": True}
    return "default"
"#;
    let home = add(HERE, [0.0, -2.0e9, 0.0]);
    // Whether a player who does nothing looks on, how often the ship casts, and whether it does so to its home.
    for (tag, rule, kind, km, is_seen, casts, gets_home) in [
        ("chance_deadly", BY_CHANCE, "Wright", 9.6, false, 1, true),
        ("chance_harmless", BY_CHANCE, "Dowser", 9.6, false, 0, false),
        ("kind_near", BY_KIND, "Wright", 9.6, false, 1, true),
        ("kind_far", BY_KIND, "Wright", 90.0, false, 0, false),
        ("kind_other", BY_KIND, "Dowser", 9.6, false, 0, false),
        ("seen", BY_KIND, "Wright", 9.6, true, 1, false),
        ("seen_and_accepted", ACCEPTS_BEING_SEEN, "Wright", 9.6, true, 1, true),
    ] {
        let mission = json!({"format": 1, "steps": [{"do": "wait", "seconds": 60}], "on_escape": rule});
        let mut overlay = LocalOverlay::default();
        overlay.fuel.home_point = Some(home);
        let mut game = LeapGame::new(HERE, [500_000.0, 0.0, 0.0], 0.0);
        game.fit_cast_gear();
        game.rock = Some((add(HERE, [0.0, 0.0, 1.0e9]), 500.0));
        (game.sun_k, game.sunny_k) = (100.0, 100.0);
        game.raiders = vec![(kind, add(HERE, [0.0, km * 1_000.0, 0.0]), [0.0; 3]); 3];
        if is_seen {
            game.players = vec![("Stranger", add(HERE, [0.0, 0.0, -200_000.0]), [0.0; 3])];
        }
        let dir = temp_dir(tag);
        put_on_stack(&dir, &mission.to_string());
        let (_, log) = Box::pin(watch_session_from(&mut game, &dir, 200, None, overlay)).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let errors = named(&log, "policy_fn_error");
        assert!(errors.is_empty(), "{tag}: {errors:?}");
        assert_eq!(game.casts.len(), casts, "{tag}: {:?}", named(&log, "arbiter"));
        let is_home = game.casts.iter().any(|to| norm(sub(*to, home)) < 1_000.0);
        assert_eq!(is_home, gets_home, "{tag}: {:?}", game.casts);
        assert_eq!(named(&log, "mission_done").len(), 1, "{tag}: {:?}", named(&log, "goal_failed"));
    }
}

/// An `on_stranger` that leaves no player.
const STANDS_STRANGERS: &str = "def stand(ctx):\n    return \"stay\"\n";

/// Whether the player is still in view from where the first cast ends. Only there does `on_stranger` have a say in how the
/// escape ends.
fn sees_the_player_after_its_cast(game: &LeapGame) -> bool {
    game.casts.first().is_some_and(|to| norm(sub(*to, game.players[0].1)) < LISTS_WITHIN_M)
}

/// A rule that only says `"escape"` ends the order as soon as a player is in view, as it did before a mission could say more.
#[tokio::test(start_paused = true)]
async fn an_escape_by_a_rule_of_the_mission_ends_its_order_when_a_player_looks_on_or_the_mission_says_so() {
    const HERE: Vec3 = [600_000.0, 0.0, 0.0];
    const STOPS: &str = r#"{"action": "escape", "go_on": False}"#;
    const STOPS_NEARER: &str = r#"{"action": "escape", "to": [600000.0, -4.0e6, 0.0], "go_on": False}"#;
    for (tag, says, kind, is_seen, stands_them, goes_on) in [
        ("plain_alone", r#""escape""#, "Wright", false, false, true),
        ("plain_seen", r#""escape""#, "Dowser", true, false, false),
        ("stops_alone", STOPS, "Wright", false, false, false),
        ("stops_seen", STOPS, "Wright", true, false, false),
        // Also when the mission does not mind the player, who is still in view after the cast.
        ("stops_seen_and_stood", STOPS_NEARER, "Wright", true, true, false),
    ] {
        let rule = format!(
            "def away(ctx):\n    for ship in ctx[\"raiders\"][\"ships\"]:\n        if ship[\"distance_m\"] < 60000:\n            return {says}\n    return \"default\"\n"
        );
        let mut mission = json!({"format": 1, "steps": [{"do": "wait", "seconds": 60}], "on_escape": rule});
        if stands_them {
            mission["on_stranger"] = json!(STANDS_STRANGERS);
        }
        let mut game = LeapGame::new(HERE, [500_000.0, 0.0, 0.0], 0.0);
        game.fit_cast_gear();
        game.rock = Some((add(HERE, [0.0, 0.0, 1.0e9]), 500.0));
        (game.sun_k, game.sunny_k) = (100.0, 100.0);
        game.raiders = vec![(kind, add(HERE, [0.0, 9_600.0, 0.0]), [0.0; 3]); 3];
        if is_seen {
            game.players = vec![("Stranger", add(HERE, [0.0, 0.0, -200_000.0]), [0.0; 3])];
        }
        let (_, log) = watch_game(&mut game, tag, 200, Some(&mission.to_string())).await;
        let errors = named(&log, "policy_fn_error");
        assert!(errors.is_empty(), "{tag}: {errors:?}");
        let ends = (named(&log, "mission_done").len(), named(&log, "goal_failed").len());
        assert_eq!(ends, if goes_on { (1, 0) } else { (0, 1) }, "{tag}: {:?}", named(&log, "arbiter"));
        assert!(!stands_them || sees_the_player_after_its_cast(&game), "{tag}: {:?}", game.casts);
    }
}

/// A cast takes the ship far beyond where it looks for rocks. It comes back to them once the raiders are gone, and not
/// before, also from a home where it cannot see whether they are, and when only a Leap took it away. When they stay too
/// long, the script decides.
#[tokio::test(start_paused = true)]
async fn a_harvest_that_goes_on_after_it_left_raiders_comes_back_to_its_rock() {
    const GOES_ON: &str = "def away(ctx):\n    return {\"action\": \"default\", \"go_on\": True}\n";
    const HOME_AND_ON: &str = "def away(ctx):\n    return {\"action\": \"default\", \"to\": \"home\", \"go_on\": True}\n";
    const WAITS_SHORTLY: &str =
        "def away(ctx):\n    return {\"action\": \"default\", \"to\": \"home\", \"go_on\": True, \"wait_s\": 60}\n";
    // As in the docs.
    const LEAVES_EARLY: &str = r#"
def away(ctx):
    raiders = ctx["raiders"]
    near = [ship for ship in raiders["ships"] if (ship["distance_m"] or 0) < 60000]
    if near and raiders["death_chance_if_it_stays"] > 0.05:
        return {"action": "escape", "to": "home"}
    return "default"
"#;
    let come: Change = |game| game.raiders = vec![("Wright", add(game.position, [0.0, 10_000.0, 0.0]), [0.0; 3]); 8];
    let leave: Change = |game| {
        let rock = game.rock.unwrap().0;
        let off_m = |place: Vec3| norm(sub(place, rock));
        // Out of reach of the rock at the least.
        let least_m = if game.casts.is_empty() { 5_000.0 } else { 2.0e6 };
        assert!(off_m(game.position) > least_m, "it is beside them at {:?}", game.position);
        assert!(game.casts.iter().all(|to| off_m(*to) > 2.0e6), "it has cast to them: {:?}", game.casts);
        game.raiders.clear();
    };
    // To 4,000 km from the rock, from where it casts nearer before it sees whether they are still there.
    let leaves_and_goes_on =
        LEAVES_EARLY.replace(r#""to": "home""#, r#""to": [500000.0, -4.0e6, 0.0], "go_on": True"#);
    // Who is there from the start and does nothing, or nobody until eight attack while it cuts. A ship that leaves at once
    // gets away from three, but not one that works beside them. Then the casts before the one back, and none at all where
    // a Leap is enough.
    for (tag, rule, at_rest, they_leave, casts_out) in [
        ("goes_on", GOES_ON, None, true, 1),
        ("home_and_on", HOME_AND_ON, None, true, 2),
        ("leaves_early", LEAVES_EARLY, Some(("Wright", 9_600.0, 3)), true, 2),
        ("leaps_away", GOES_ON, Some(("Shambler", 2_000.0, 12)), true, 0),
        ("waits_shortly", WAITS_SHORTLY, None, false, 2),
        ("stands_strangers", leaves_and_goes_on.as_str(), Some(("Wright", 9_600.0, 3)), true, 2),
    ] {
        let mut mission = json!({"format": 1, "on_escape": rule});
        mission["steps"] =
            json!([{"do": "harvest", "kind": "Silicate", "stock": 12, "yields": {"Silicate Ore": 1}, "max_cuts": 9}]);
        let mut game = game_beside_a_rock();
        let begins = game.position;
        let mut overlay = LocalOverlay::default();
        overlay.fuel.home_point = Some(add(begins, [0.0, -2.0e9, 0.0]));
        game.fit_cast_gear();
        (game.sun_k, game.fuel_kg) = (22.7, 5_000.0);
        if let Some((kind, off_m, count)) = at_rest {
            game.raiders = vec![(kind, add(begins, [0.0, off_m, 0.0]), [0.0; 3]); count];
        } else {
            let has_begun: Change = |game| assert!((5.0..12.0).contains(&game.aboard), "{} aboard", game.aboard);
            (game.hits, game.later) = (vec![(110.0, 41.0)], vec![(110.0, has_begun), (110.0, come)]);
        }
        if they_leave {
            game.later.push((400.0, leave));
        }
        if tag == "stands_strangers" {
            // A player who does nothing is in view all the while, also from where the cast ends.
            mission["on_stranger"] = json!(STANDS_STRANGERS);
            game.players = vec![("Stranger", add(begins, [0.0, 0.0, -5.0e6]), [0.0; 3])];
        }
        let dir = temp_dir(tag);
        put_on_stack(&dir, &mission.to_string());
        let (state, log) = Box::pin(watch_session_from(&mut game, &dir, 1_000, None, overlay)).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let failed = named(&log, "goal_failed");
        let why = (named(&log, "policy_fn_error"), named(&log, "goal_error"), &failed, escapes(&log));
        let ends = (named(&log, "mission_done").len(), failed.len(), state.goals.len());
        assert_eq!(ends, if they_leave { (1, 0, 0) } else { (0, 1, 0) }, "{tag}: {why:?}");
        let from_rock_m: Vec<f64> = game.casts.iter().map(|to| norm(sub(*to, begins))).collect();
        assert!(tag != "stands_strangers" || sees_the_player_after_its_cast(&game), "{tag}: {from_rock_m:?}");
        let (out, back) = from_rock_m.split_at(casts_out.min(from_rock_m.len()));
        assert!(out.len() == casts_out && out.iter().all(|m| *m > 2.0e6), "{tag}: {from_rock_m:?}: {why:?}");
        if they_leave {
            let is_back = back.len() == casts_out.min(1) && back.iter().all(|m| *m < 5_000.0);
            assert!(is_back, "{tag}: {from_rock_m:?}: {why:?}");
            assert!((12.0..17.0).contains(&game.aboard), "{tag}: {} aboard after {:?}", game.aboard, game.cuts_s);
        } else {
            assert!(back.is_empty() && format!("{failed:?}").contains("in_danger"), "{tag}: {from_rock_m:?}: {why:?}");
        }
    }
}

/// An extractor reaches its rift only from near by, so the ship goes back there, whether it has cast away or only Leapt.
#[tokio::test(start_paused = true)]
async fn an_extract_that_goes_on_after_it_left_raiders_comes_back_to_its_rift() {
    let attack: Change = |game| {
        assert!((1.0..30.0).contains(&game.crude), "{} extracted", game.crude);
        game.raiders = vec![("Wright", add(game.position, [0.0, 10_000.0, 0.0]), [0.0; 3]); 8];
    };
    let come: Change = |game| {
        assert!((1.0..30.0).contains(&game.crude), "{} extracted", game.crude);
        game.raiders = vec![("Shambler", add(game.position, [0.0, 2_000.0, 0.0]), [0.0; 3]); 12];
    };
    let leave: Change = |game| {
        let off_m = norm(sub(game.position, game.rift.unwrap()));
        assert!(off_m > 15_000.0 && game.crude < 30.0, "{off_m} m away with {} extracted", game.crude);
        game.raiders.clear();
    };
    for (tag, raiders, hits, casts) in
        [("extract_attacked", attack, vec![(30.0, 41.0)], 2), ("extract_leaps_away", come, vec![], 0)]
    {
        let mut mission = json!({"format": 1, "steps": [{"do": "extract", "want": 30, "cast_away": false}]});
        mission["on_escape"] = json!("def away(ctx):\n    return {\"action\": \"default\", \"go_on\": True}\n");
        let mut game = game_beside_a_rock();
        let begins = game.position;
        game.fit_cast_gear();
        game.fit_extractor(add(begins, [0.0, 0.0, 14_000.0]));
        (game.sun_k, game.fuel_kg) = (22.7, 5_000.0);
        (game.hits, game.later) = (hits, vec![(30.0, raiders), (300.0, leave)]);
        let (state, log) = watch_game(&mut game, tag, 800, Some(&mission.to_string())).await;
        let why = (named(&log, "goal_error"), named(&log, "goal_failed"), escapes(&log));
        assert_eq!((named(&log, "mission_done").len(), state.goals.len()), (1, 0), "{tag}: {why:?}");
        let from_m: Vec<f64> = game.casts.iter().map(|to| norm(sub(*to, begins))).collect();
        assert_eq!(from_m.len(), casts, "{tag}: {from_m:?}: {why:?}");
        assert!(from_m.last().is_none_or(|back| *back < 1_000.0), "{tag}: {from_m:?}");
        assert!(game.crude >= 30.0, "{tag}: {} extracted", game.crude);
    }
}

/// The ship Leaps away from a pack before it casts. By then the mission's rule matches no more, but what it said still holds.
#[tokio::test(start_paused = true)]
async fn what_a_mission_says_of_an_escape_holds_until_it_ends() {
    const HERE: Vec3 = [600_000.0, 0.0, 0.0];
    const WHILE_NEAR: &str = r#"
def away(ctx):
    for ship in ctx["raiders"]["ships"]:
        if ship["distance_m"] < 20000:
            return {"action": "default", "to": "home", "go_on": True}
    return "default"
"#;
    let home = add(HERE, [0.0, -2.0e9, 0.0]);
    let mission = json!({"format": 1, "steps": [{"do": "wait", "seconds": 60}], "on_escape": WHILE_NEAR});
    let mut overlay = LocalOverlay::default();
    overlay.fuel.home_point = Some(home);
    let mut game = LeapGame::new(HERE, [500_000.0, 0.0, 0.0], 0.0);
    game.fit_cast_gear();
    game.rock = Some((add(HERE, [0.0, 0.0, 1.0e9]), 500.0));
    (game.sun_k, game.sunny_k) = (100.0, 100.0);
    game.raiders = vec![("Shambler", add(HERE, [0.0, 2_000.0, 0.0]), [0.0; 3]); 12];
    game.hits = vec![(5.0, 41.0)];
    let dir = temp_dir("says_until_it_ends");
    put_on_stack(&dir, &mission.to_string());
    let (_, log) = Box::pin(watch_session_from(&mut game, &dir, 200, None, overlay)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!((game.engaged.len(), game.casts.len()), (1, 1), "{:?}", named(&log, "arbiter"));
    assert!(norm(sub(game.released[0].1, HERE)) > 20_000.0, "{:?}", game.released);
    assert!(norm(sub(game.casts[0], home)) < 1_000.0, "{:?}", game.casts);
    assert_eq!(named(&log, "mission_done").len(), 1, "{:?}", named(&log, "goal_failed"));
}

/// Until the next look the game's word of its first shot is all that gmind knows of a ship that has just come into view.
#[tokio::test(start_paused = true)]
async fn a_shot_by_a_ship_that_no_look_has_shown_yet_counts_by_what_the_next_one_tells_of_it() {
    fn comes(game: &mut LeapGame, km: f64) {
        game.raiders = vec![("Shambler", add(game.position, [0.0, km * 1_000.0, 0.0]), [0.0; 3])];
        game.tell_of_attack("Shambler");
    }
    let (far, near): (Change, Change) = (|game| comes(game, 178.5), |game| comes(game, 90.0));
    let wait = json!([{"do": "wait", "seconds": 15}]);
    let flight = json!([{"do": "flight", "to": "point", "point": [597_000.0, 0.0, 0.0], "gap": 100, "economy": 1.0}]);
    for (what, steps) in [("waits", &wait), ("flies", &flight)] {
        for (from, change, stays) in [("far", far, true), ("near", near, false)] {
            for at_s in [2.0, 5.3, 8.1] {
                let tag = format!("comes_{from}_{what}_{at_s}");
                let mut game = LeapGame::new([600_000.0, 0.0, 0.0], [500_000.0, 0.0, 0.0], 0.0);
                game.fit_cast_gear();
                // Its shot could be a player's, since the game does not tell what the ship is.
                (game.later, game.untold) = (vec![(at_s, change)], Some("Shambler"));
                let (_, log) = watch_game(&mut game, &tag, 40, Some(&steps.to_string())).await;
                let (left_s, errors) = (escapes(&log), named(&log, "goal_error"));
                assert_eq!(left_s.is_empty() && errors.is_empty(), stays, "{tag}: left at {left_s:?}, {errors:?}");
            }
        }
    }
}

/// A ship in a wide shadow with a gun, not fully charged, and a raider 14 km away that attacks it from 5 s on and hits it
/// three times.
pub(super) fn game_beside_a_raider() -> LeapGame {
    let ship = [500_000.0, 0.0, 0.0];
    let mut game = LeapGame::new(ship, [0.0; 3], 0.0);
    game.rock = Some(([410_000.0, 0.0, 0.0], 60_000.0));
    (game.gun, game.capacitor_mj) = (Some(Gun::default()), 100.0);
    game.npcs = vec![Npc::new("npc-1", "Frail Mycena", add(ship, [0.0, 14_000.0, 0.0]))];
    (game.npcs[0].locks_s, game.hits) = (5.0, vec![(8.0, 40.0), (20.0, 40.0), (40.0, 40.0)]);
    game
}

/// A ship at rest in that shadow, 2.4 km from an Armilla. That hits it every 4 s while it is near, and brings Corruption.
fn game_beside_an_armilla() -> LeapGame {
    let mut game = game_beside_a_raider();
    (game.gun, game.npcs, game.hits, game.capacitor_mj) = (None, vec![], vec![], 250.0);
    game.raiders = vec![("Armilla", add(game.position, [0.0, 2_400.0, 0.0]), [0.0; 3])];
    (game.attackers, game.corruption) = (vec!["Armilla"], Some(Corruption::default()));
    game
}

#[tokio::test(start_paused = true)]
async fn a_ship_leaps_away_at_the_first_sign_of_corruption_and_stays_there_while_it_drains() {
    let mut game = game_beside_an_armilla();
    game.fit_cast_gear();
    let begins = game.position;
    let (_, log) = watch_game(&mut game, "corruption", 120, None).await;
    let (flights, far_m) = ((game.engaged.len(), game.casts.len()), norm(sub(game.position, begins)));
    assert_eq!((escapes(&log).len(), flights), (1, (1, 1)), "{:?}", named(&log, "arbiter"));
    assert!(game.engaged[0].0 < 10.0 && far_m > 45_000.0, "off at {:.1} s, {far_m:.0} m away", game.engaged[0].0);
    let shell = game.corruption.as_ref().unwrap();
    assert_eq!((shell.risen, shell.points), (0.0, 0.0));

    // Those who brought it go on attacking from where a cast has left them.
    let mut game = game_beside_an_armilla();
    game.raiders = vec![("Mycena", add(begins, [0.0, 2_505_000.0, 0.0]), [0.0; 3])];
    (game.attackers, game.corruption.as_mut().unwrap().risen) = (vec!["Mycena"], 0.34);
    let (_, log) = watch_game(&mut game, "corruption_drains", 40, None).await;
    assert_eq!((escapes(&log).len(), game.flown_from.len()), (0, 0), "{:?}", named(&log, "arbiter"));
}

#[tokio::test(start_paused = true)]
async fn a_pilot_whose_ship_cannot_get_away_takes_one_inoculation_after_the_other() {
    let mut game = game_beside_an_armilla();
    game.cruise_mps = 0.0;
    game.corruption.as_mut().unwrap().inoculations = 2;
    watch_game(&mut game, "corruption_stays", 130, None).await;
    // Corruption is full after 44 s, and each of them keeps it off until 32 s after its use.
    let shell = game.corruption.as_ref().unwrap();
    let used_s = &shell.inoculated_s;
    assert!(used_s.len() == 2 && (44.0..46.5).contains(&used_s[0]), "{used_s:?}");
    assert!((32.0..33.6).contains(&(used_s[1] - used_s[0])), "{used_s:?}");
    assert!(shell.points <= 30.0, "{} points", shell.points);
}

/// A step looks after the pilot's shell by itself.
#[tokio::test(start_paused = true)]
async fn a_pilot_takes_an_inoculation_during_a_step_and_the_step_goes_on() {
    let (far, loot) = (json!({"do": "flight", "to": "point", "point": [561_505.0, 0.0, 0.0]}), json!({"do": "loot_nearby"}));
    for (tag, step, from_s) in [("in_flight", flight_for(40.0), 10.0), ("in_a_leap", far, 10.0), ("looting", loot, 3.0)] {
        let (mut game, _) = game_at_rest();
        game.wrecks = vec![("wreck", "Wreck", add(game.position, [0.0, 1_000.0, 0.0]))];
        (game.hold_slow_s, game.holds_back) = (10.0, false);
        game.later = vec![(from_s, |game| {
            let takes_s = Some(game.time_s + 1.0);
            game.corruption = Some(Corruption { risen: 0.3, takes_s, inoculations: 2, ..Corruption::default() });
        })];
        let (_, log) = watch_game(&mut game, tag, 60, Some(&json!([step]).to_string())).await;
        let found = [named(&log, "inoculation").len(), named(&log, "mission_done").len(), escapes(&log).len()];
        assert_eq!(found, [1, 1, 0], "{tag}: {:?}", named(&log, "goal_failed"));
        let shell = game.corruption.as_ref().unwrap();
        let is_soon = shell.inoculated_s[0] < from_s + 3.5;
        assert!(is_soon && shell.points <= 10.0, "{tag}: {:?}, {} points", shell.inoculated_s, shell.points);
    }
}

/// A mission's cast is committed 3 s after the start, and one that gets the ship away from raiders 9 s after it. Both charge
/// for 14 s and form for 19 s.
#[tokio::test(start_paused = true)]
async fn a_player_who_attacks_during_any_cast_is_left_by_leap_while_the_game_still_stops_the_cast() {
    const HERE: Vec3 = [600_000.0, 0.0, 0.0];
    let to = [82e9, 0.0, 0.0];
    // (the flight after it stays on the engines, so that every Leap is one away from the player)
    let on = json!({"do": "flight", "to": "point", "point": add(to, [0.0, 0.0, 4_100.0]), "economy": 1.0});
    let flight = json!([{"do": "cast", "point": to, "refuel": false}, on]);
    let shoots: fn(&mut LeapGame) = |game| {
        game.ship.hull_damage += 26.0;
        game.tell_of_hit("26 from Stranger [TAG] - Cutting Laser - Hits");
    };
    let flees: fn(&mut LeapGame) = |game| {
        game.gun = Some(Gun::default());
        game.raiders = vec![("Frail Mycena", add(HERE, [0.0, -20_000.0, 0.0]), [0.0; 3])];
        game.hits = vec![(5.0, 41.0)];
    };
    let break_on_lock = json!([{"do": "kite_drill", "break_on_lock": true, "max_shots": 1, "max_range_m": 10_000, "move_up_m": 0, "watch_s": 60}]);
    for (tag, prepare, mission, hit_s, leaps) in [
        ("cast_charges", (|_| ()) as fn(&mut LeapGame), &flight, 9.0, true),
        ("cast_forms", |_| (), &flight, 20.0, false),
        ("escape_charges", flees, &break_on_lock, 14.0, true),
        ("escape_forms", flees, &break_on_lock, 28.0, false),
    ] {
        let mut game = LeapGame::new(HERE, [500_000.0, 0.0, 0.0], 0.0);
        game.fit_cast_gear();
        prepare(&mut game);
        game.later = vec![(7.0, |game| game.players = vec![("Stranger", add(HERE, [0.0, 8_000.0, 0.0]), [0.0; 3])]), (hit_s, shoots)];
        watch_game(&mut game, tag, 90, Some(&mission.to_string())).await;
        let off_s: Vec<f64> = game.engaged.iter().map(|leap| leap.0 - hit_s).collect();
        assert_eq!((game.aborts, game.casts.len()), (usize::from(leaps), 1 + usize::from(leaps)), "{tag}");
        assert!(off_s.len() == usize::from(leaps) && off_s.iter().all(|off_s| *off_s < 7.0), "{tag}: {off_s:?}");
        assert!(game.unread_s < 2.5, "{tag}: {:.1} s without a look", game.unread_s);
    }
}

/// The player's hit comes while the escape cast charges, which breaks it off, or while it forms, when nothing stops it.
#[tokio::test(start_paused = true)]
async fn the_log_tells_why_an_escape_cast_failed_and_how_far_it_came() {
    const HERE: Vec3 = [600_000.0, 0.0, 0.0];
    let shoots: Change = |game| {
        game.ship.hull_damage += 26.0;
        game.tell_of_hit("26 from Stranger [TAG] - Cutting Laser - Hits");
    };
    let comes: Change = |game| game.players = vec![("Stranger", add(HERE, [0.0, 8_000.0, 0.0]), [0.0; 3])];
    let drill = json!([{"do": "kite_drill", "break_on_lock": true, "max_shots": 1, "max_range_m": 10_000, "move_up_m": 0, "watch_s": 60}]);
    for (tag, hit_s, fails) in [("failed_cast_is_told", 14.0, true), ("good_cast_is_not_told", 28.0, false)] {
        let mut game = LeapGame::new(HERE, [500_000.0, 0.0, 0.0], 0.0);
        game.fit_cast_gear();
        game.gun = Some(Gun::default());
        game.raiders = vec![("Frail Mycena", add(HERE, [0.0, -20_000.0, 0.0]), [0.0; 3])];
        game.hits = vec![(5.0, 41.0)];
        game.later = vec![(7.0, comes), (hit_s, shoots)];
        let (_, log) = watch_game(&mut game, tag, 90, Some(&drill.to_string())).await;
        let mut failed = named(&log, "order_failed");
        failed.retain(|order| order["command"] == "escape_cast");
        assert_eq!(!failed.is_empty(), fails, "{tag}: {failed:?}");
        let Some(order) = failed.first() else { continue };
        assert_eq!(order["goal_id"], "P0:safety", "{order}");
        assert!(order["error"].as_str().unwrap().contains("broke off"), "{order}");
        assert!((3.0..15.0).contains(&order["seconds"].as_f64().unwrap()), "{order}");
        assert_eq!(order["cast"]["stage"], "charge", "{order}");
        assert!((0.1..14.0).contains(&order["cast"]["left_s"].as_f64().unwrap()), "{order}");
        assert_eq!(order["quote"]["arrival"], 1.0, "{order}");
        assert!(order["quote"]["payload_kg"].is_number(), "{order}");
    }
}

#[tokio::test(start_paused = true)]
async fn the_log_tells_the_last_quote_of_an_escape_cast_that_could_go_nowhere() {
    const HERE: Vec3 = [600_000.0, 0.0, 0.0];
    let mut quote = json!({"why_not": "over capacity", "payload_kg": 3.0e6, "capacity_kg": 2.0e6, "arrival": 1.0});
    let drill = json!([{"do": "kite_drill", "break_on_lock": true, "max_shots": 1, "max_range_m": 10_000, "move_up_m": 0, "watch_s": 60}]);
    let mut game = LeapGame::new(HERE, [500_000.0, 0.0, 0.0], 0.0);
    game.fit_cast_gear();
    game.gun = Some(Gun::default());
    game.raiders = vec![("Frail Mycena", add(HERE, [0.0, -20_000.0, 0.0]), [0.0; 3])];
    game.hits = vec![(5.0, 41.0)];
    game.mock.set_default("list_cast_targets", json!({"targets": []}));
    quote["castable"] = json!(false);
    game.cast_quote_override = Some(quote.clone());
    let (_, log) = watch_game(&mut game, "no_quote_is_clean", 60, Some(&drill.to_string())).await;
    let failed = named(&log, "order_failed");
    let order = failed.iter().find(|order| order["command"] == "escape_cast").expect("a line for the cast");
    assert!(order["error"].as_str().unwrap().contains("the cast to cold space failed"), "{order}");
    quote.as_object_mut().unwrap().remove("castable");
    assert_eq!(order["quote"], quote, "{order}");
}

#[tokio::test(start_paused = true)]
async fn from_its_drill_on_a_mission_leaves_raiders_only_when_they_could_kill_the_ship() {
    // Through the shadow. The raider hits the ship twice while it charges up for the first Leap.
    let fly = |x: f64| json!({"do": "flight", "to": "point", "point": [x, 0.0, 0.0], "gap": 100});
    let (wait, drill) = (json!({"do": "wait", "seconds": 20}), json!({"do": "kite_drill", "max_shots": 2}));
    let ends_with_a_lock = json!({"do": "kite_drill", "max_shots": 2, "break_on_lock": true});
    let add_stranger = |game: &mut LeapGame| {
        game.players = vec![("Stranger", [500_000.0, -200_000.0, 0.0], [0.0; 3])];
    };
    let add_lock = |game: &mut LeapGame| {
        game.players = vec![("Stranger", [500_000.0, -90_000.0, 0.0], [0.0; 3])];
        game.later = vec![(8.0, |game| game.attackers = vec!["Stranger"])];
    };
    // The list of ships tells of no lock that is gone again.
    let add_brief_lock = |game: &mut LeapGame| {
        game.players = vec![("Stranger", [500_000.0, -90_000.0, 0.0], [0.0; 3])];
        let lock: Change =
            |game| game.signals.ingest(&json!({"event": "locked_by", "payload": {"ball_id": "Stranger"}}), None);
        game.later = vec![(6.0, lock)];
    };
    let add_far_lock = |game: &mut LeapGame| {
        game.players = vec![("Stranger", [500_000.0, -200_000.0, 0.0], [0.0; 3])];
        game.later = vec![(8.0, |game| game.attackers = vec!["Stranger"])];
    };
    // Hits that leave no mark on the hull. The game cannot always name who it was.
    let add_laser_hit = |game: &mut LeapGame| {
        game.players = vec![("Stranger", [500_000.0, -200_000.0, 0.0], [0.0; 3])];
        game.later = vec![(6.0, |game| game.tell_of_hit("9 from Stranger [TAG] - Cutting Laser - Hits"))];
    };
    let add_unnamed_hit = |game: &mut LeapGame| {
        game.players = vec![("Stranger", [500_000.0, -200_000.0, 0.0], [0.0; 3])];
        game.later = vec![(6.0, |game| game.tell_of_hit("9 from Some object - Grazes"))];
    };
    let unnamed_hit_alone = |game: &mut LeapGame| {
        game.later = vec![(6.0, |game| game.tell_of_hit("9 from Some object - Grazes"))];
    };
    // They could kill the ship from up to 32 km away, but do not attack it.
    let add_strong_raiders = |game: &mut LeapGame| {
        game.raiders = vec![("Wright", [500_000.0, 10_000.0, 0.0], [0.0; 3]); 6];
    };
    // These do, also once a Leap has brought it farther away.
    let add_strong_attackers = |game: &mut LeapGame| {
        game.raiders = vec![("Wright", [500_000.0, 10_000.0, 0.0], [0.0; 3]); 6];
        (game.attackers, game.npcs, game.hits) = (vec!["Wright"], vec![], vec![]);
    };
    // It could not kill the ship, but its hits bring Corruption.
    let add_armilla = |game: &mut LeapGame| {
        game.raiders = vec![("Armilla", [500_000.0, 2_400.0, 0.0], [0.0; 3])];
        game.corruption = Some(Corruption::default());
    };
    // From the middle of the drill until the flight after it the game lists the raider without details.
    let lose_its_details = |game: &mut LeapGame| {
        game.later = vec![(6.0, |game| game.untold = Some("npc-1")), (30.0, |game| game.untold = None)];
    };
    let alone = json!({"do": "kite_drill", "max_shots": 2, "abort_other_m": 60_000});
    let as_it_is = |_: &mut LeapGame| {};
    for (tag, first, beside, leaves) in [
        ("raider", &drill, as_it_is as fn(&mut LeapGame), None),
        ("raider_without_details", &alone, lose_its_details, None),
        ("raider_and_player", &drill, add_stranger, None),
        ("raider_and_player_who_locks", &drill, add_lock, Some(8.0..10.0)),
        ("raider_and_player_who_locks_briefly", &drill, add_brief_lock, Some(6.0..8.0)),
        ("raider_and_player_who_locks_from_afar", &drill, add_far_lock, None),
        ("raider_and_player_who_hits", &drill, add_laser_hit, Some(6.0..8.0)),
        ("raider_and_player_and_unnamed_hit", &drill, add_unnamed_hit, Some(6.0..8.0)),
        ("unnamed_hit", &drill, unnamed_hit_alone, None),
        ("strong_raiders", &drill, add_strong_raiders, Some(5.0..7.0)),
        ("strong_attackers", &drill, add_strong_attackers, Some(0.0..2.0)),
        ("armilla", &drill, add_armilla, Some(0.0..2.0)),
        ("raider_who_ends_the_drill", &ends_with_a_lock, as_it_is, Some(5.0..7.0)),
        // Harmless feral hits do not force an escape on non-drill steps either.
        ("raider_without_drill", &wait, as_it_is, None),
    ] {
        let mut game = game_beside_a_raider();
        beside(&mut game);
        let mission = json!([first, fly(600_000.0), fly(503_000.0)]).to_string();
        let ticks = if leaves.is_some() { 30 } else { 160 };
        let (_, log) = watch_game(&mut game, tag, ticks, Some(&mission)).await;
        let done = named(&log, "mission_done").len();
        assert_eq!(done, usize::from(leaves.is_none()), "{tag}: {:?}", named(&log, "goal_failed"));
        let left_s: Vec<f64> = escapes(&log).iter().map(|span| span.start).collect();
        let Some(due_s) = leaves else {
            let (errors, summary) = (named(&log, "goal_error"), named(&log, "drill_summary"));
            assert!(errors.is_empty(), "{tag}: {errors:?}");
            if tag != "raider_without_drill" {
                assert_eq!(summary[0]["shots_fired"], 2, "{tag}: {summary:?}");
            }
            // The raider still attacks the ship when the mission is over, but hits it no more.
            assert!(left_s.is_empty(), "{tag}: left at {left_s:?}");
            continue;
        };
        assert!(left_s.len() == 1 && due_s.contains(&left_s[0]), "{tag}: left at {left_s:?}, not in {due_s:?}");
        // It gets away from someone who attacks it, not only from who might.
        let orders = named(&log, "arbiter");
        let escape = orders.iter().find(|order| order["goal_id"] == "P0:safety").unwrap();
        assert!(escape["reason"].as_str().unwrap().contains("Hit"), "{tag}: {escape}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_hit_is_a_reason_to_leave_once_the_player_shows_up_who_may_have_fired_it() {
    let mut game = game_beside_a_raider();
    game.later = vec![
        (55.0, |game| game.npcs.clear()),
        (60.0, |game| game.tell_of_hit("9 from Stranger [TAG] - Cutting Laser - Hits")),
        (70.0, |game| game.players = vec![("Stranger", [500_000.0, -200_000.0, 0.0], [0.0; 3])]),
    ];
    let mission = json!([{"do": "kite_drill", "max_shots": 2}, {"do": "wait", "seconds": 100}]).to_string();
    let (_, log) = watch_game(&mut game, "shows_up_later", 80, Some(&mission)).await;
    let left_s = escapes(&log)[0].start;
    assert!((70.0..72.0).contains(&left_s), "left after {left_s} s");
}

#[tokio::test(start_paused = true)]
async fn a_drill_that_breaks_off_by_its_moves_leaps_away_from_its_target_before_it_casts_and_drops_the_rest_of_its_mission() {
    // A feral 10 km away that neither locks the ship nor hits it, so that it could do little harm, and which the drill
    // leaves by a line of its moves after 4 s.
    let mut game = game_beside_a_raider();
    game.fit_cast_gear();
    let feral = Npc { seen_s: Some(-10.0), ..Npc::new("npc-1", "Frail Mycena", add(game.position, [0.0, 10_000.0, 0.0])) };
    (game.npcs, game.hits) = (vec![feral], vec![]);
    let stats = json!({"sections": [{"stats": [{"label": "Mass", "value": game.mass_kg}, {"label": "Inertia Modifier", "value": 2.1}]}]});
    game.flyer = crate::exec::combat::helm::flyer(&stats, game.leap_mps);
    let drill = json!({"do": "kite_drill", "max_shots": 6, "moves": ["when time > 4 s: leave", "otherwise: hold"]});
    let mission = json!([drill, {"do": "wait", "seconds": 100}]).to_string();
    let (_, log) = watch_game(&mut game, "breaks_off", 90, Some(&mission)).await;
    let at_s = |record: &Value| (record["ts_ms"].as_f64().unwrap() - log[0]["ts_ms"].as_f64().unwrap()) / 1e3;
    let broke: Vec<f64> = log.iter().filter(|record| record["name"] == "drill_break_off").map(at_s).collect();
    let [broke_s] = broke[..] else { panic!("{broke:?}") };
    let escape = escapes(&log).first().cloned().expect("an escape");
    assert!((broke_s..broke_s + 2.0).contains(&escape.start), "broke off at {broke_s:.1} s, escape from {:.1} s", escape.start);
    // A Leap first, and a cast only once the feral is more than 13 km away.
    let leapt_s = game.engaged.iter().map(|(at_s, _)| *at_s).find(|at_s| *at_s >= broke_s).expect("a Leap");
    assert!(!game.casts.is_empty() && game.set_out_s > leapt_s, "Leap at {leapt_s:.1} s, cast at {:.1} s", game.set_out_s);
    let dropped = named(&log, "goal_failed");
    assert!(dropped.iter().any(|failed| failed["displaced_by_escape"] == true), "{dropped:?}");
}

#[tokio::test(start_paused = true)]
async fn a_drill_break_off_survives_a_missing_look_and_starts_no_duel_when_the_target_returns() {
    // 1. Before escape starts: target drops out of one list_ships look right after break-off, then returns.
    let mut game = game_beside_a_raider();
    game.fit_cast_gear();
    let place = add(game.position, [0.0, 10_000.0, 0.0]);
    let feral = Npc { seen_s: Some(-10.0), ..Npc::new("npc-1", "Frail Mycena", place) };
    (game.npcs, game.hits) = (vec![feral], vec![]);
    let stats = json!({"sections": [{"stats": [{"label": "Mass", "value": game.mass_kg}, {"label": "Inertia Modifier", "value": 2.1}]}]});
    game.flyer = crate::exec::combat::helm::flyer(&stats, game.leap_mps);
    // Drop npc-1 for one tick right after the drill breaks off at ~4 s, then put it back.
    let drop_once: Change = |game| game.npcs.clear();
    let restore: Change = |game| {
        let place = add([500_000.0, 0.0, 0.0], [0.0, 10_000.0, 0.0]);
        game.npcs = vec![Npc { seen_s: Some(-10.0), ..Npc::new("npc-1", "Frail Mycena", place) }];
    };
    game.later = vec![(4.3, drop_once), (5.5, restore)];
    let drill = json!({"do": "kite_drill", "max_shots": 6, "moves": ["when time > 4 s: leave", "otherwise: hold"]});
    let mission = json!([drill, {"do": "wait", "seconds": 100}]).to_string();
    let (_, log) = watch_game(&mut game, "breaks_off_blip", 90, Some(&mission)).await;
    assert!(!escapes(&log).is_empty(), "blip cancelled escape: {:?}", named(&log, "mode"));
    assert!(!game.casts.is_empty(), "did not cast away after target returned");
    assert!(named(&log, "goal_failed").iter().any(|failed| failed["displaced_by_escape"] == true));

    // 2. During an active escape: player target who already hit the ship drops out of one list_ships look and returns.
    // Even with when_attacked = "defend" and a favourable duel policy, no duel or fire-back starts against it.
    let mut game = attacked("fire_weapon", [0.0; 3]);
    game.fit_cast_gear();
    let drop_player: Change = |game| {
        game.players.clear();
        game.attackers.clear();
    };
    let return_player: Change = |game| {
        game.players = vec![("Raider", [500_000.0, 0.0, 22_000.0], [0.0; 3])];
        game.attackers = vec!["Raider"];
    };
    game.later = vec![(0.0, RAIDER_HITS), (1.5, drop_player), (2.5, return_player)];
    let dir = temp_dir("breaks_off_blip_duel");
    let policy_path = dir.join("policy.json");
    std::fs::write(&policy_path, fight_policy(0.05, 3_600)).unwrap();
    let overlay_path = dir.join("overlay.toml");
    std::fs::write(&overlay_path, format!("when_attacked = \"defend\"\nduel_policy_path = {policy_path:?}\n")).unwrap();
    let state_file = dir.join("daemon_state.json");
    let mut saved = ArbiterState { file: Some(state_file), breaks_off_from: Some("Raider".into()), ..ArbiterState::default() };
    saved.save().unwrap();
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 60, Some(overlay_path))).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let during_escape: Vec<_> = named(&log, "duel_gate").into_iter().filter(|gate| !gate["attacker_ball_id"].is_null()).collect();
    assert!(during_escape.is_empty(), "duel started against broken-off target: {during_escape:?}");
    assert!(game.gun.as_ref().unwrap().shots.is_empty(), "fired back at broken-off target");
    assert!(!game.casts.is_empty(), "did not escape from broken-off player");
}

#[tokio::test(start_paused = true)]
async fn a_drill_break_off_survives_a_daemon_restart_between_break_off_and_escape() {
    let mut game = game_beside_a_raider();
    game.fit_cast_gear();
    let feral = Npc { seen_s: Some(-10.0), ..Npc::new("npc-1", "Frail Mycena", add(game.position, [0.0, 10_000.0, 0.0])) };
    (game.npcs, game.hits) = (vec![feral], vec![]);
    let stats = json!({"sections": [{"stats": [{"label": "Mass", "value": game.mass_kg}, {"label": "Inertia Modifier", "value": 2.1}]}]});
    game.flyer = crate::exec::combat::helm::flyer(&stats, game.leap_mps);
    let drill = json!({"do": "kite_drill", "max_shots": 6, "moves": ["when time > 4 s: leave", "otherwise: hold"]});
    let mission = json!([drill, {"do": "wait", "seconds": 100}]).to_string();
    let dir = temp_dir("breaks_off_restart");
    put_on_stack(&dir, &mission);
    // Session 1 ends right after tick 1 books the break-off, before tick 2 observes and escapes.
    let (state1, log1) = Box::pin(watch_session(&mut game, &dir, 1, None)).await.unwrap();
    assert_eq!(named(&log1, "drill_break_off").len(), 1);
    assert_eq!(state1.breaks_off_from.as_deref(), Some("npc-1"));
    let persisted = ArbiterState::load(&dir.join("daemon_state.json")).unwrap();
    assert_eq!(persisted.breaks_off_from.as_deref(), Some("npc-1"));

    // Session 2 starts anew from the saved state and escapes immediately.
    let (state2, log2) = Box::pin(watch_session(&mut game, &dir, 90, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(!escapes(&log2).is_empty(), "restarted daemon did not escape: {:?}", named(&log2, "mode"));
    assert!(!game.casts.is_empty(), "restarted daemon did not cast away");
    assert!(named(&log2, "goal_failed").iter().any(|failed| failed["displaced_by_escape"] == true));
    assert_eq!(state2.breaks_off_from, None);
}

#[tokio::test(start_paused = true)]
async fn a_drill_break_off_without_cast_gear_leaps_once_and_ends_when_the_fight_is_over() {
    // Without cast gear, in a weak sun, target stays listed within 100 km after the Leap and neither locks nor hits.
    for (tag, is_player) in [("feral", false), ("player", true)] {
        let mut game = LeapGame::new([4.0e9, 0.0, 0.0], [0.0; 3], 0.0);
        game.rock = Some(([4.0e9, 0.0, 9.0e9], 1_000.0));
        (game.sun_k, game.sunny_k) = (40.0, 120.0);
        let dir = temp_dir(&format!("breaks_off_no_cast_{tag}"));
        let state_file = dir.join("daemon_state.json");
        let target_pos = add(game.position, [0.0, 10_000.0, 0.0]);
        let left_id = if is_player {
            game.players = vec![("Wanderer", target_pos, [0.0; 3])];
            "Wanderer"
        } else {
            game.npcs = vec![Npc { seen_s: Some(-10.0), ..Npc::new("npc-1", "Frail Mycena", target_pos) }];
            "npc-1"
        };
        let mut saved = ArbiterState { file: Some(state_file), breaks_off_from: Some(left_id.into()), ..ArbiterState::default() };
        saved.save().unwrap();
        let (state, log) = Box::pin(watch_session(&mut game, &dir, 140, None)).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let modes: Vec<_> = named(&log, "mode").iter().map(|m| m["to"].clone()).collect();
        assert_eq!(modes, [json!("Rest"), json!("Escape"), json!("Rest")], "{tag}: {modes:?}");
        assert_eq!(game.engaged.len(), 1, "{tag}: kept leaping instead of resting after one Leap: {:?}", game.engaged);
        assert_eq!(state.breaks_off_from, None, "{tag}");
        // Target was still within 100 km after the 60 km Leap.
        let dist_m = norm(sub(game.position, target_pos));
        assert!(dist_m > 30_000.0 && dist_m < 95_000.0, "{tag}: ended {dist_m:.0} m from target");
    }
}

#[tokio::test(start_paused = true)]
async fn a_broken_off_target_out_of_reach_keeps_nobody_from_anything_and_other_players_are_judged_as_ever() {
    // 1. Target listed beyond 100 km (out of reach) clears the mark and triggers no escape.
    let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
    game.players = vec![("Far", add(game.position, [0.0, 120_000.0, 0.0]), [0.0; 3])];
    let dir = temp_dir("breaks_off_far");
    let state_file = dir.join("daemon_state.json");
    let mut saved = ArbiterState { file: Some(state_file), breaks_off_from: Some("Far".into()), ..ArbiterState::default() };
    saved.save().unwrap();
    let (state, log) = Box::pin(watch_session(&mut game, &dir, 5, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(escapes(&log).is_empty(), "out-of-reach target started escape: {:?}", escapes(&log));
    assert_eq!(state.breaks_off_from, None);

    // 2. While a broken-off mark names one ship, another player who hits the ship is still judged by assess_duel as ever.
    let mut game = attacked("fire_weapon", [0.0; 3]);
    game.npcs = vec![Npc { seen_s: Some(-10.0), ..Npc::new("npc-1", "Frail Mycena", add(game.position, [0.0, 20_000.0, 0.0])) }];
    let dir = temp_dir("breaks_off_other_player");
    let policy_path = dir.join("policy.json");
    std::fs::write(&policy_path, fight_policy(0.05, 3_600)).unwrap();
    let overlay_path = dir.join("overlay.toml");
    std::fs::write(&overlay_path, format!("when_attacked = \"defend\"\nduel_policy_path = {policy_path:?}\n")).unwrap();
    let state_file = dir.join("daemon_state.json");
    let mut saved = ArbiterState { file: Some(state_file), breaks_off_from: Some("npc-1".into()), ..ArbiterState::default() };
    saved.save().unwrap();
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 30, Some(overlay_path))).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let gates = named(&log, "duel_gate");
    assert!(!gates.is_empty(), "other player was not judged by assess_duel");
    assert_eq!((&gates[0]["attacker_name"], &gates[0]["gate_pass"]), (&json!("Raider"), &json!(true)), "{}", gates[0]);
    assert!(!game.gun.as_ref().unwrap().shots.is_empty(), "did not fire back at other player");
}

#[tokio::test(start_paused = true)]
async fn a_drill_that_breaks_off_drops_a_mission_whose_last_step_repeats() {
    let mut game = game_beside_a_raider();
    game.fit_cast_gear();
    let feral = Npc { seen_s: Some(-10.0), ..Npc::new("npc-1", "Frail Mycena", add(game.position, [0.0, 10_000.0, 0.0])) };
    (game.npcs, game.hits) = (vec![feral], vec![]);
    game.wrecks = vec![("w-1", "Spawn Container", add(game.position, [0.0, 300.0, 0.0]))];
    let stats = json!({"sections": [{"stats": [{"label": "Mass", "value": game.mass_kg}, {"label": "Inertia Modifier", "value": 2.1}]}]});
    game.flyer = crate::exec::combat::helm::flyer(&stats, game.leap_mps);
    let drill = json!({"do": "kite_drill", "max_shots": 6, "moves": ["when time > 4 s: leave", "otherwise: hold"]});
    let round = json!({"do": "wreck_round", "refuel": false, "repeat": true});
    let mission = json!([drill, round]).to_string();
    let dir = temp_dir("breaks_off_repeat");
    put_on_stack(&dir, &mission);
    let (state, log) = Box::pin(watch_session(&mut game, &dir, 90, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(!escapes(&log).is_empty(), "did not escape");
    assert!(named(&log, "goal_failed").iter().any(|failed| failed["displaced_by_escape"] == true), "{:?}", named(&log, "goal_failed"));
    assert!(state.goals.is_empty(), "repeating mission was not dropped: {:?}", state.goals);
    assert!(named(&log, "round_done").is_empty(), "wreck_round ran after break-off");
    assert!(game.looted.is_empty(), "wreck_round looted after break-off: {:?}", game.looted);
}

#[tokio::test(start_paused = true)]
async fn a_pilot_drill_after_break_off_has_the_escape_see_the_target_as_an_attacker() {
    let mut game = game_beside_a_raider();
    game.fit_cast_gear();
    let mut target = Npc::player("p-1", "Raider", 42001, add(game.position, [0.0, 10_000.0, 0.0]));
    // Starts locking us once the drill is under way; spars_with keeps the drill going until break-off, then escape takes over.
    target.locks_s = 2.0;
    (game.npcs, game.hits) = (vec![target], vec![]);
    let stats = json!({"sections": [{"stats": [{"label": "Mass", "value": game.mass_kg}, {"label": "Inertia Modifier", "value": 2.1}]}]});
    game.flyer = crate::exec::combat::helm::flyer(&stats, game.leap_mps);
    let drill = json!({"do": "kite_drill", "pilot": 42001, "max_shots": 6, "moves": ["when time > 4 s: leave", "otherwise: hold"]});
    let mission = json!({
        "format": 1,
        "steps": [drill, {"do": "wait", "seconds": 100}]
    })
    .to_string();
    let beside = temp_dir("pilot_break_off_policy");
    let policy_path = beside.join("policy.json");
    std::fs::write(&policy_path, fight_policy(0.05, 3_600)).unwrap();
    let overlay_path = beside.join("overlay.toml");
    std::fs::write(&overlay_path, format!("never_attack = []\nduel_policy_path = {policy_path:?}\n")).unwrap();
    let (_, log) = watch_game_with(&mut game, "pilot_break_off", 90, Some(&mission), Some(overlay_path)).await;
    let _ = std::fs::remove_dir_all(&beside);
    let at_s = |record: &Value| (record["ts_ms"].as_f64().unwrap() - log[0]["ts_ms"].as_f64().unwrap()) / 1e3;
    let broke: Vec<f64> = log.iter().filter(|record| record["name"] == "drill_break_off").map(at_s).collect();
    let [broke_s] = broke[..] else { panic!("{broke:?}") };
    assert!(broke_s >= 4.0, "target lock ended drill before break-off: {broke_s:.1} s");
    let escape = escapes(&log).first().cloned().expect("an escape after break-off");
    assert!((broke_s..broke_s + 2.0).contains(&escape.start), "broke off at {broke_s:.1} s, escape from {:.1} s", escape.start);
    let leapt_s = game.engaged.iter().map(|(at_s, _)| *at_s).find(|at_s| *at_s >= broke_s).expect("a Leap");
    assert!(!game.casts.is_empty() && game.set_out_s > leapt_s, "Leap at {leapt_s:.1} s, cast at {:.1} s", game.set_out_s);
    let dropped = named(&log, "goal_failed");
    assert!(dropped.iter().any(|failed| failed["displaced_by_escape"] == true), "{dropped:?}");

    // Another end (max_shots reached while the target is still alive in view and not locking us) also escapes.
    let mut game = game_beside_a_raider();
    game.fit_cast_gear();
    let target = Npc::player("p-1", "Raider", 42001, add(game.position, [0.0, 14_000.0, 0.0]));
    (game.npcs, game.hits) = (vec![target], vec![]);
    let drill = json!({"do": "kite_drill", "pilot": 42001, "max_shots": 1});
    let mission = json!({
        "format": 1,
        "steps": [drill, {"do": "wait", "seconds": 100}]
    })
    .to_string();
    let beside = temp_dir("pilot_other_end_policy");
    let policy_path = beside.join("policy.json");
    std::fs::write(&policy_path, fight_policy(0.05, 3_600)).unwrap();
    let overlay_path = beside.join("overlay.toml");
    std::fs::write(&overlay_path, format!("never_attack = []\nduel_policy_path = {policy_path:?}\n")).unwrap();
    let (_, log) = watch_game_with(&mut game, "pilot_other_end", 90, Some(&mission), Some(overlay_path)).await;
    let _ = std::fs::remove_dir_all(&beside);
    assert_eq!(game.gun.as_ref().unwrap().shots.len(), 1);
    assert!(!escapes(&log).is_empty(), "expected escape after pilot drill ended with target still alive");
    assert!(!game.casts.is_empty(), "expected escape cast after pilot drill ended");
}

#[tokio::test(start_paused = true)]
async fn a_pilot_or_unarmed_drill_does_not_switch_guns_on_before_checks_pass() {
    // Armed pilot drill whose target is not in list_ships, or unarmed drill, with gun offline under defend:
    // watch_gun must not switch the gun on before preflight_pilot runs.
    for (case, drill, overlay_toml, has_target) in [
        (
            "armed_missing_target",
            json!({"do": "kite_drill", "pilot": 42001, "max_shots": 1}),
            "when_attacked = \"defend\"\nnever_attack = []\n",
            false,
        ),
        (
            "unarmed",
            json!({"do": "kite_drill", "pilot": 42001, "unarmed": true, "max_shots": 1}),
            "when_attacked = \"defend\"\n",
            true,
        ),
    ] {
        let mut game = game_beside_a_raider();
        game.gun.as_mut().unwrap().online_s = f64::INFINITY;
        game.npcs = if has_target {
            vec![Npc::player("p-1", "Raider", 42001, add(game.position, [0.0, 14_000.0, 0.0]))]
        } else {
            vec![]
        };
        game.hits = vec![];
        let mission = json!({
            "format": 1,
            "steps": [drill]
        })
        .to_string();
        let beside = temp_dir(&format!("pilot_gun_{case}"));
        let overlay_path = beside.join("overlay.toml");
        std::fs::write(&overlay_path, overlay_toml).unwrap();
        let _ = watch_game_with(&mut game, &format!("gun_{case}"), 1, Some(&mission), Some(overlay_path)).await;
        let _ = std::fs::remove_dir_all(&beside);
        assert_eq!(game.calls.get("set_module_online"), None, "{case}: switched gun on");
    }
}

#[tokio::test(start_paused = true)]
async fn a_pilot_drill_refusal_or_ship_change_is_not_retried() {
    // Case 1a: absent pilot target ends the kite_drill step cleanly so subsequent steps still run.
    let mut game = game_beside_a_raider();
    (game.npcs, game.hits) = (vec![], vec![]);
    let multi = json!({
        "format": 1,
        "steps": [
            {"do": "kite_drill", "pilot": 42001, "max_shots": 2},
            {"do": "wait", "seconds": 1}
        ]
    })
    .to_string();
    let beside = temp_dir("pilot_absent_continues");
    let overlay_path = beside.join("overlay.toml");
    std::fs::write(&overlay_path, "never_attack = []\n").unwrap();
    let (_, log) = watch_game_with(&mut game, "absent_continues", 20, Some(&multi), Some(overlay_path)).await;
    let _ = std::fs::remove_dir_all(&beside);
    assert_eq!(named(&log, "goal_error").len(), 0, "absent pilot must not fail mission: {:?}", named(&log, "goal_error"));
    assert_eq!(named(&log, "mission_done").len(), 1, "mission must continue past absent pilot step");
    assert!(game.gun.as_ref().unwrap().shots.is_empty());

    // Case 1b: genuine preflight refusal (pilot is a tribe member) fails fatally on attempt 1 without retries.
    let mut tribe_game = game_beside_a_raider();
    tribe_game.tribe = Some(vec!["Ally"]);
    (tribe_game.npcs, tribe_game.hits) = (vec![], vec![]);
    let ally_id = crate::exec::leap_game::pilot_id("Ally");
    let mission = json!({
        "format": 1,
        "steps": [{"do": "kite_drill", "pilot": ally_id, "max_shots": 2}]
    })
    .to_string();
    let beside = temp_dir("pilot_fatal_refusal");
    let overlay_path = beside.join("overlay.toml");
    std::fs::write(&overlay_path, "never_attack = []\n").unwrap();
    let (_, log) = watch_game_with(&mut tribe_game, "fatal_refusal", 20, Some(&mission), Some(overlay_path)).await;
    let _ = std::fs::remove_dir_all(&beside);
    assert_eq!(named(&log, "goal_error").len(), 1, "refusal must not be retried: {:?}", named(&log, "goal_error"));

    let mission = json!({
        "format": 1,
        "steps": [{"do": "kite_drill", "pilot": 42001, "max_shots": 2}]
    })
    .to_string();

    // Case 2: pilot changes ship before shot 1 fires (0 shots -> error with "changed ship"); must not retry on p-new.
    let swap_early: Change = |game| {
        if game.time_s >= 1.2 && game.npcs.iter().any(|n| n.id == "p-1") {
            game.npcs.clear();
            game.npcs.push(Npc::player("p-new", "Raider", 42001, add(game.position, [0.0, 15_000.0, 0.0])));
        }
    };
    let mut game = game_beside_a_raider();
    game.fit_cast_gear();
    game.gun.as_mut().unwrap().online_s = f64::INFINITY;
    let target = Npc::player("p-1", "Raider", 42001, add(game.position, [0.0, 14_000.0, 0.0]));
    (game.npcs, game.hits) = (vec![target], vec![]);
    game.later = (1..200).map(|step| (f64::from(step) * 0.2, swap_early)).collect();
    let beside = temp_dir("pilot_fatal_swap");
    let policy_path = beside.join("policy.json");
    std::fs::write(&policy_path, fight_policy(0.05, 3_600)).unwrap();
    let overlay_path = beside.join("overlay.toml");
    std::fs::write(&overlay_path, format!("never_attack = []\nduel_policy_path = {policy_path:?}\n")).unwrap();
    let (_, log) = watch_game_with(&mut game, "fatal_swap", 40, Some(&mission), Some(overlay_path)).await;
    let _ = std::fs::remove_dir_all(&beside);
    let errors = named(&log, "goal_error");
    assert_eq!(errors.len(), 1, "ship change must not be retried: {errors:?}");
    assert!(errors[0]["error"].as_str().unwrap().contains("changed ship"), "{errors:?}");
    assert!(game.gun.as_ref().unwrap().shots.is_empty(), "must not fire at p-new on retry");
    assert!(!escapes(&log).is_empty(), "must escape from p-new after ship change");
}

#[tokio::test(start_paused = true)]
async fn a_pilot_drill_target_that_already_locks_or_is_avoided_does_not_stop_the_mission_before_checks() {
    let drill = json!({"do": "kite_drill", "pilot": 42001, "max_shots": 1});
    let mission = json!({
        "format": 1,
        "steps": [drill.clone()]
    })
    .to_string();

    // Case A (daemon): target locks us from t = 0 and is in avoid_pilots + hunter profile + keep_distance.
    // The drill must start, fire its shot, and then escape after ending.
    let mut game = game_beside_a_raider();
    game.fit_cast_gear();
    let mut target = Npc::player("p-1", "Raider", 42001, add(game.position, [0.0, 14_000.0, 0.0]));
    target.locks_s = 0.0;
    (game.npcs, game.hits) = (vec![target], vec![]);
    let beside = temp_dir("pilot_prelock_daemon");
    let policy_path = beside.join("policy.json");
    std::fs::write(&policy_path, fight_policy(0.05, 3_600)).unwrap();
    let overlay_path = beside.join("overlay.toml");
    std::fs::write(
        &overlay_path,
        format!(
            "never_attack = []\nmin_player_clearance_m = 50000\navoid_pilots = [\"Raider\"]\nduel_policy_path = {policy_path:?}\n[[pilot_profiles]]\nname = \"Raider\"\ntier = \"hunter\"\n"
        ),
    )
    .unwrap();
    let (_, log) = watch_game_with(&mut game, "prelock_daemon", 90, Some(&mission), Some(overlay_path.clone())).await;
    assert_eq!(game.gun.as_ref().unwrap().shots.len(), 1, "drill should have fired despite initial lock/avoid: {log:?}");
    assert!(!escapes(&log).is_empty(), "must still escape after drill ends");

    // Case B (gmind run / look_before): target locks us at t = 0 and is avoided; run_mission starts the drill.
    let mut game = game_beside_a_raider();
    game.fit_cast_gear();
    let mut target = Npc::player("p-1", "Raider", 42001, add(game.position, [0.0, 14_000.0, 0.0]));
    target.locks_s = 0.0;
    (game.npcs, game.hits) = (vec![target], vec![]);
    let overlay: crate::overlay::LocalOverlay = toml::from_str(&std::fs::read_to_string(&overlay_path).unwrap()).unwrap();
    let mut options = RunOptions::by(overlay);
    options.limits.duel_policy = Some(Arc::new(DuelPolicy::load(&policy_path).unwrap()));
    options.limits.self_character_id = Some(crate::exec::leap_game::OUR_PILOT);
    options.signals = Some(Arc::clone(&game.signals));
    let step: Step = serde_json::from_value(drill.clone()).unwrap();
    let report = game
        .share(async |mut link| crate::runner::run_mission(&mut link, &[MissionStep::new(step)], &options).await)
        .await;
    assert!(report.is_ok(), "run_mission must not be refused by look_before: {report:?}");
    assert_eq!(game.gun.as_ref().unwrap().shots.len(), 1);

    // Case C: when another step comes before kite_drill, the target is NOT marked during that earlier step.
    let mut game = game_beside_a_raider();
    let mut target = Npc::player("p-1", "Raider", 42001, add(game.position, [0.0, 14_000.0, 0.0]));
    target.locks_s = 0.0;
    (game.npcs, game.hits) = (vec![target], vec![]);
    let wait_step: Step = serde_json::from_value(json!({"do": "wait", "seconds": 5, "reason": "hold_in_shade", "until": "timer_elapsed"})).unwrap();
    let drill_step: Step = serde_json::from_value(drill).unwrap();
    let err = game
        .share(async |mut link| {
            crate::runner::run_mission(&mut link, &[MissionStep::new(wait_step), MissionStep::new(drill_step)], &options).await
        })
        .await
        .unwrap_err();
    assert!(format!("{err:#}").contains("safety preflight"), "earlier step must still refuse lock: {err:#}");

    // Case D (daemon with NO duel policy and NO never_attack): ordered attack opens fire with advisory warning.
    let mut game = game_beside_a_raider();
    game.fit_cast_gear();
    let mut target = Npc::player("p-1", "Raider", 42001, add(game.position, [0.0, 14_000.0, 0.0]));
    target.locks_s = 0.0;
    (game.npcs, game.hits) = (vec![target], vec![]);
    let (_, log) = watch_game(&mut game, "prelock_no_policy", 90, Some(&mission)).await;
    assert_eq!(
        game.gun.as_ref().unwrap().shots.len(),
        1,
        "ordered pilot drill must fire without duel policy/never_attack"
    );
    assert!(!named(&log, "pilot_attack_advisory").is_empty(), "expected advisory warning in log");
    assert!(!escapes(&log).is_empty(), "must still escape after drill ends");
    let _ = std::fs::remove_dir_all(&beside);
}

#[tokio::test(start_paused = true)]
async fn the_daemon_leaves_instead_of_firing_back_at_a_pilot_on_never_attack() {
    let raider_id = crate::exec::leap_game::pilot_id("Raider");
    for rule in ["defend", "fight"] {
        let mut game = attacked("fire_weapon", [0.0; 3]);
        game.fit_cast_gear();
        let beside = temp_dir(&format!("never_attack_{rule}"));
        let policy_path = beside.join("policy.json");
        std::fs::write(&policy_path, fight_policy(0.05, 3_600)).unwrap();
        let overlay_path = beside.join("overlay.toml");
        std::fs::write(
            &overlay_path,
            format!("when_attacked = {rule:?}\nnever_attack = [{raider_id}]\nduel_policy_path = {policy_path:?}\n"),
        )
        .unwrap();
        let (_, log) = watch_game_with(&mut game, &format!("na_{rule}"), 60, None, Some(overlay_path)).await;
        let _ = std::fs::remove_dir_all(&beside);
        assert!(game.gun.as_ref().unwrap().shots.is_empty(), "{rule}: fired at never_attack pilot");
        assert!(!game.casts.is_empty() || norm(sub(game.position, game.players[0].1)) > 25_000.0, "{rule}: did not leave");
        assert!(named(&log, "duel_gate").iter().all(|gate| gate["gate_pass"] == false), "{rule}: {:?}", named(&log, "duel_gate"));
    }
}

#[tokio::test(start_paused = true)]
async fn a_fight_ends_without_a_cast_when_nobody_hits_the_resting_ship_any_more() {
    // Without cast gear, in the light of a weak sun. Two hits 30 s apart belong to one fight.
    for (tag, more, escapes) in [("one_fight", None, 1), ("two_fights", Some((160.0, 16.0)), 2)] {
        let mut game = LeapGame::new([4.0e9, 0.0, 0.0], [0.0; 3], 0.0);
        game.rock = Some(([4.0e9, 0.0, 9.0e9], 1_000.0));
        (game.sun_k, game.sunny_k) = (40.0, 120.0);
        game.hits = [(10.0, 16.0), (40.0, 16.0)].into_iter().chain(more).collect();
        let (_, log) = watch_game(&mut game, tag, 300, None).await;
        let modes: Vec<_> = named(&log, "mode").iter().map(|m| m["to"].clone()).collect();
        let expected = ["Rest"].into_iter().chain([["Escape", "Rest"]; 2].concat());
        let expected: Vec<_> = expected.take(1 + 2 * escapes).collect();
        assert_eq!(modes, expected, "{tag}");
        // It stays where its Leap has taken it, out of reach of whoever hit it.
        assert_eq!(game.engaged.len(), escapes, "{tag}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_ship_that_lands_beside_a_group_is_off_the_moment_the_game_gives_it_back() {
    let hold_s = 17.41;
    let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
    (game.landed_s, game.hold_s) = (0.0, hold_s);
    // Right before its nose.
    let place = |km: f64| [500_000.0 - km * 1_000.0, 0.0, 0.0];
    game.players = [("First", 3.0), ("Second", 4.0), ("Third", 5.0)]
        .map(|(name, km)| (name, place(km), [10.0, 0.0, 0.0]))
        .into();
    let (_, log) = watch_game(&mut game, "landing_beside_a_group", 26, None).await;
    let verdict = &named(&log, "group_fire")[0];
    assert_eq!(verdict["verdict"], "leave");
    assert!(verdict["held_s"].as_f64().unwrap() > 6.0, "{verdict}");
    let (flown_s, engaged_s) = (game.flown_from[0].0, game.engaged[0].0);
    assert!(flown_s - hold_s < 0.7, "free at {hold_s} s, off at {flown_s:.2} s");
    // The way out is drawn from 14 to 34 degrees off the line away from them. The Leap may start 60
    // degrees off it, so the ship turns by up to 106 degrees first, which takes it 2.6 s.
    assert!(engaged_s - flown_s < 3.1, "off at {flown_s:.2} s, Leap at {engaged_s:.2} s");
}

#[tokio::test(start_paused = true)]
async fn a_ship_the_sun_would_kill_stays_in_shade_beside_a_group_until_it_has_cooled_down_or_is_hit() {
    // How fast the strangers fly is known after a second look, at 4.3 s. Turning takes up to 2 s more.
    for (tag, injuries, hits, in_shade, leaves_s) in [
        ("few_injuries", 2.0, vec![], true, 0.0..6.5),
        ("few_injuries", 2.0, vec![], true, 0.0..6.5),
        ("few_injuries", 2.0, vec![], true, 0.0..6.5),
        ("few_injuries", 2.0, vec![], true, 0.0..6.5),
        ("few_injuries", 2.0, vec![], true, 0.0..6.5),
        ("few_injuries", 2.0, vec![], true, 0.0..6.5),
        ("few_injuries", 2.0, vec![], true, 0.0..6.5),
        ("few_injuries", 2.0, vec![], true, 0.0..6.5),
        ("few_injuries", 2.0, vec![], true, 0.0..6.5),
        ("few_injuries", 2.0, vec![], true, 0.0..6.5),
        ("few_injuries", 2.0, vec![], true, 0.0..6.5),
        ("few_injuries", 2.0, vec![], true, 0.0..6.5),
        ("cools_down", 97.0, vec![], true, 10.0..14.0),
        ("is_hit", 97.0, vec![(5.0, 26.0)], true, 5.0..8.0),
        ("in_the_sun", 97.0, vec![], false, 0.0..6.5),
    ] {
        let (mut game, _) = if in_shade { game_at_rest() } else { (game_in_sunlight(77.7), [0.0; 3]) };
        game.players = [("First", 3_000.0), ("Second", 4_000.0), ("Third", 5_000.0)]
            .map(|(name, y)| (name, add(game.position, [0.0, y, 0.0]), [10.0, 0.0, 0.0]))
            .into();
        game.hits = hits;
        game.ship.internal_k = 300.0;
        let shell = |heat| json!({"shell_points": injuries, "shell_points_cap": 100.0, "effects": [{"key": "heat", "grace": heat}]});
        for _ in 0..10 {
            game.mock.push_reply("get_shell_status", shell(0.95));
        }
        game.mock.set_default("get_shell_status", shell(0.0));
        let (_, log) = watch_game(&mut game, tag, 30, None).await;
        assert_eq!(named(&log, "group_fire")[0]["verdict"], "leave");
        // Before that it may be sent to the shade where it already is.
        let leapt_s = game.engaged[0].0;
        let t0 = log.iter().filter_map(|r| r["ts_ms"].as_f64()).fold(f64::INFINITY, f64::min);
        let starts: Vec<f64> = named(&log, "escape_start").iter().map(|r| (r["ts_ms"].as_f64().unwrap_or(t0) - t0) / 1e3).collect();
        let verdicts: Vec<_> = named(&log, "group_fire").iter().map(|r| ((r["ts_ms"].as_f64().unwrap_or(t0) - t0) / 1e3, r["verdict"].to_string())).collect();
        eprintln!("=== CASE verdicts {verdicts:?}");
        eprintln!("=== CASE {tag}: Leap at {leapt_s:.1} s, escapes {starts:?}, flown {:?}", game.flown_from.iter().map(|f| f.0).collect::<Vec<_>>());
    }
}

#[tokio::test(start_paused = true)]
async fn a_hot_ship_stays_in_shade_beside_two_idle_strangers() {
    let (mut game, _) = game_at_rest();
    game.players = [("First", 1_600.0), ("Second", 6_900.0)].map(|(name, y)| (name, add(game.position, [0.0, y, 0.0]), [0.0; 3])).into();
    // So the sun injures the Shell on any way out.
    game.ship.internal_k = 495.0;
    let wait = r#"[{"do": "wait", "seconds": 40, "reason": "hold_on_site", "until": "timer_elapsed"}]"#;
    let (_, log) = watch_game(&mut game, "two_idle_strangers", 60, Some(wait)).await;
    assert!(game.engaged.is_empty() && named(&log, "escape_start").is_empty(), "{:?}", named(&log, "escape_start"));
    assert_eq!(named(&log, "mission_done").len(), 1, "{:?}", named(&log, "goal_error"));
}

#[tokio::test(start_paused = true)]
async fn what_is_known_of_one_ship_does_not_hold_for_another_but_a_hit_on_it_counts() {
    // The last case is that of a pilot who has died and wakes up in a new ship somewhere else.
    for (hit, elsewhere) in [(false, false), (true, false), (false, true)] {
        let mut game = LeapGame::with_two_ships().await;
        game.boards_s = vec![2.5, 12.5];
        if hit {
            game.hits = vec![(16.0, 30.0)];
        }
        if elsewhere {
            game.other_ship.as_mut().unwrap().solar_system_id += 1;
        }
        let tag = format!("two_ships_{hit}_{elsewhere}");
        let (_, log) = watch_game(&mut game, &tag, 20, None).await;
        assert_eq!((game.ship.item_id, game.boards_s.len()), (1, 0));
        let modes = named(&log, "mode");
        assert_eq!(modes.iter().any(|mode| mode["to"] == "Escape"), hit, "{modes:?}");
        for never in ["repair", "gate_jump"] {
            assert_eq!(named(&log, never), Vec::<Value>::new(), "{never}");
        }
        assert_eq!(named(&log, "fuel_headroom").len(), 3, "once for each ship boarded");
        assert!(!game.calls.contains_key("refuel"), "both ships have fuel");
        // The batch of reads that first shows the other ship can still ask for it.
        assert!(game.strange_modules <= 1, "{} reads of a beam that is not there", game.strange_modules);
    }
}

#[tokio::test(start_paused = true)]
async fn a_group_in_the_creche_does_not_stop_the_way_out_though_the_ship_has_a_leap() {
    for (step, begun) in [(r#"{"do": "creche_exit"}"#, true), (r#"{"do": "flight", "to": "shade"}"#, false)] {
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        let beside = |z: f64| [500_000.0, 0.0, z];
        game.players = [("First", 3_000.0), ("Second", 4_000.0), ("Third", 5_000.0)]
            .map(|(name, z)| (name, beside(z), [10.0, 0.0, 0.0]))
            .into();
        let tag = format!("indoors_{begun}");
        let (_, log) = watch_game(&mut game, &tag, 2, Some(&format!("[{step}]"))).await;
        let modes: Vec<_> = named(&log, "mode").iter().map(|mode| mode["to"].clone()).collect();
        assert_eq!(modes.contains(&json!("Escape")), !begun, "{step}: {modes:?}");
        assert_eq!(game.calls.contains_key("set_ship_power"), begun, "{step}");
        let verdicts = named(&log, "group_fire");
        assert_eq!(verdicts.last().unwrap()["verdict"], if begun { "stranded" } else { "leave" });
    }
}

#[tokio::test(start_paused = true)]
async fn the_hold_after_a_landing_is_no_reason_to_leave_a_single_stranger() {
    let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
    game.landed_s = 0.0;
    game.players = vec![("Stranger", [500_000.0, 3_000.0, 0.0], [0.0; 3])];
    let (_, log) = watch_game(&mut game, "landing_beside_a_stranger", 12, None).await;
    let verdicts = named(&log, "group_fire");
    assert!(verdicts.iter().all(|verdict| verdict["verdict"] == "stay"), "{verdicts:?}");
    assert!(verdicts[0]["held_s"].as_f64().unwrap() > 6.0, "{verdicts:?}");
}

#[tokio::test(start_paused = true)]
async fn the_writer_lease_is_held_just_while_the_ship_is_under_way() {
    let (_, there) = game_at_rest();
    // The game would end the flight that a mission leaves behind together with the lease.
    let steps = json!([{"do": "flight", "to": "point", "point": there, "gap": 100}]);
    let (mut game, _) = game_at_rest();
    let log = watch_mission_at_10_s(&mut game, "leased", steps).await;
    assert_eq!(named(&log, "mission_done").len(), 1, "{:?}", named(&log, "goal_error"));
    let [(from_s, true), (until_s, false)] = game.leases[..] else { panic!("{:?}", game.leases) };
    assert!((10.0..12.0).contains(&from_s), "held from {from_s} s on");
    assert!((30.0..45.0).contains(&until_s), "held until {until_s} s");
    let left_m = norm(sub(there, game.position));
    assert!(left_m < 160.0, "ended {left_m:.0} m short");
    // It is still under way when the test ends.
    let wait = json!({"do": "wait", "seconds": 600});
    let (mut game, _) = game_at_rest();
    watch_mission_at_10_s(&mut game, "leased_wait", json!([{"do": "flight", "to": "point", "point": there, "gap": 100}, wait])).await;
    assert!(matches!(game.leases[..], [(_, true)]), "a mission on its way: {:?}", game.leases);
    let (mut game, _) = game_at_rest();
    run_low_on_fuel(&mut game);
    watch_game(&mut game, "unleased_wait", 9, Some(&json!([wait]).to_string())).await;
    let only_refuels = matches!(game.leases[..], [(_, true), (_, false)]);
    assert!(only_refuels, "a mission that only waits keeps no one from acting: {:?}", game.leases);
}

#[tokio::test(start_paused = true)]
async fn a_mission_begins_when_another_program_gives_the_lease_back() {
    let (mut game, there) = game_at_rest();
    game.other_writer_s = (5.0, 20.0);
    let log = watch_mission_at_10_s(&mut game, "lease_taken", json!([{"do": "flight", "to": "point", "point": there, "gap": 100}])).await;
    let [(from_s, true), (_, false)] = game.leases[..] else { panic!("{:?}", game.leases) };
    assert!((20.0..21.5).contains(&from_s), "held from {from_s} s on");
    let told = named(&log, "lease");
    assert!(told[0]["error"].as_str().unwrap().contains("held by \"other\""), "{told:?}");
    assert_eq!(told[1..], [json!({"claimed": true, "error": ""})]);
    assert_eq!((named(&log, "goal_error").len(), named(&log, "mission_done").len()), (0, 1));
    assert_eq!(game.flown_from.len(), 1, "one flight, ordered when the ship was free: {:?}", game.flown_from);
}

#[tokio::test(start_paused = true)]
async fn an_escape_flies_off_as_soon_as_another_program_gives_the_lease_back() {
    let mut game = game_in_sunlight(77.7);
    game.other_writer_s = (5.0, 16.0);
    game.raiders = vec![("Wright", [501_505.0, 9_000.0, 0.0], [0.0; 3]); 6];
    game.hits = vec![(12.0, 26.0)];
    watch_game(&mut game, "escape_lease", 25, None).await;
    let off_s = game.flown_from.first().map(|flight| flight.0);
    assert!(off_s.is_some_and(|at| (16.0..17.5).contains(&at)), "{:?}, leases {:?}", game.flown_from, game.leases);
}

#[tokio::test(start_paused = true)]
async fn an_act_in_between_neither_ends_nor_waits_for_the_flight_of_another() {
    let (mut game, there) = game_at_rest();
    game.mock.set_holds_lease(false);
    // Someone flies by hand.
    game.call("fly_to", json!({"x": there[0], "y": 0.0, "z": 0.0, "distance": 100})).await.unwrap();
    run_low_on_fuel(&mut game);
    watch_game(&mut game, "flown_by_hand", 9, None).await;
    let [(from_s, true), (until_s, false)] = game.leases[..] else { panic!("{:?}", game.leases) };
    let left_m = norm(sub(there, game.position));
    assert!(until_s < 10.0 && left_m > 500.0, "held from {from_s} s until {until_s} s, {left_m:.0} m left");
    game.advance(30.0);
    assert!(norm(sub(there, game.position)) < 160.0, "stopped at {:?}", game.position);
}

/// A ship at rest 5 m inside the edge of a shade, its nose toward the sunlight, which does not heat it too much. The
/// game's window is not in front.
fn game_at_the_edge_of_shade() -> LeapGame {
    let (mut game, _) = game_at_rest();
    (game.position, game.nose) = ([501_505.0, 320.0, 0.0], [0.0, 1.0, 0.0]);
    (game.sun_k, game.sunny_k, game.in_front) = (350.0, 200.0, Some(false));
    game
}

#[tokio::test(start_paused = true)]
async fn a_ship_is_stopped_when_its_throttle_opens_and_nobody_flies_it() {
    let opens: Change = |game| game.open_throttle(1.0);
    let front: Change = |game| game.in_front = Some(true);
    let away: Change = |game| game.in_front = Some(false);
    let cases: [(&str, Changes, bool); 11] = [
        ("full", vec![(5.0, opens)], true),
        ("a_little", vec![(5.0, |game| game.open_throttle(0.0024))], true),
        ("backwards", vec![(5.0, |game| game.open_throttle(-0.25))], true),
        ("in_the_game", vec![(4.0, front), (5.0, opens)], false),
        ("nothing_tells", vec![(4.0, |game| game.in_front = None), (5.0, opens)], false),
        ("between_two_windows", vec![(4.0, |game| game.in_front = None), (5.0, opens), (8.0, away)], true),
        // The pilot looks at another window while the ship flies on.
        ("still_by_hand", vec![(4.0, front), (5.0, opens), (8.0, away)], false),
        ("by_hand_before", vec![(4.0, front), (5.0, opens), (8.0, away), (12.0, |game| game.open_throttle(0.0)), (25.0, opens)], true),
        ("a_leap", vec![(5.0, |game| game.engaged.push((game.time_s - 2.0, game.position)))], false),
        ("cannot_move", vec![(4.0, |game| game.cruise_mps = 0.0), (5.0, opens)], false),
        ("held_by_another", vec![(5.0, opens), (5.0, |game| game.other_writer_s = (5.0, 1e9))], false),
    ];
    for (case, changes, is_stopped) in cases {
        let mut game = game_at_the_edge_of_shade();
        game.later = changes;
        let (_, log) = watch_game(&mut game, case, 30, None).await;
        let own: Vec<_> = named(&log, "arbiter").iter().map(|order| order["goal_id"].clone()).collect();
        assert_eq!((own.contains(&json!("P1:hold")), game.stops > 0), (is_stopped, is_stopped), "{case}: {own:?}");
        assert!(is_stopped || own.is_empty(), "{case}: {own:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_mission_cannot_open_the_throttle_with_a_raw_call() {
    let mut game = game_at_the_edge_of_shade();
    let from = game.position;
    let steps = json!([{"do": "call", "command": "set_throttle", "arguments": {"fraction": 1.0}}, {"do": "wait", "seconds": 20}]);
    let (_, log) = watch_game(&mut game, "raw_throttle", 60, Some(&steps.to_string())).await;
    assert_eq!((game.position, named(&log, "mission_done").len()), (from, 0));
}

#[tokio::test(start_paused = true)]
async fn a_flight_that_another_program_orders_goes_on_until_something_ends_it() {
    let order: Change = |game| {
        game.reply("fly_to", &json!({"x": 501_505.0, "y": 2_300.0, "z": 0.0, "distance": 100})).unwrap().unwrap();
    };
    for (ended_s, ends_at_m) in [(1e9, 2_200.0), (15.0, 1_100.0)] {
        let mut game = game_at_the_edge_of_shade();
        game.later = vec![(5.0, order), (ended_s, |game| game.open_throttle(1.0))];
        let (_, log) = watch_game(&mut game, "flown_by_another", 60, None).await;
        assert!((game.position[1] - ends_at_m).abs() < 300.0, "ended at {:?}", game.position);
        assert_eq!(game.stops > 0, ended_s < 1e9);
        assert!(!named(&log, "arbiter").iter().any(|order| order["goal_id"] == "P1:park"), "it was flown out of its shade");
    }
}

#[tokio::test(start_paused = true)]
async fn a_ship_that_loses_its_shade_goes_back_in_unless_someone_took_it_elsewhere() {
    const WAIT: &str = r#"[{"do": "wait", "seconds": 600}]"#;
    // Its Leap ends near enough, so nothing flies the ship any more when the step is over.
    const ELSEWHERE: &str = r#"[
        {"do": "wait", "seconds": 5}, {"do": "flight", "to": "point", "point": [501505, 60000, 0], "gap": 8000}, {"do": "wait", "seconds": 600}
    ]"#;
    let opens: Change = |game| game.open_throttle(1.0);
    let cast_away: Change = |game| {
        game.reply("cast_plot", &json!({"x": 501_505.0, "y": 9.0e9, "z": 0.0})).unwrap().unwrap();
    };
    let commit: Change = |game| {
        game.reply("cast_commit", &json!({})).unwrap().unwrap();
    };
    // The game says 295 K for a while after a landing, also in the sun.
    let landed: Change = |game| (game.position[1], game.sun_k) = (900.0, 295.0);
    const HOLD: &str = "P1:hold";
    const PARK: &str = "P1:park";
    let cases: [(&str, Option<&str>, Changes, &[&str]); 8] = [
        ("opens", None, vec![(5.0, opens)], &[HOLD, PARK]),
        ("pushed", None, vec![(5.0, |game| game.position[1] = 400.0)], &[PARK]),
        ("while_waiting", Some(WAIT), vec![(5.0, opens)], &[HOLD, PARK]),
        ("by_hand", None, vec![(4.0, |game| game.in_front = Some(true)), (5.0, opens), (9.0, |game| game.open_throttle(0.0))], &[]),
        ("cast", None, vec![(5.0, cast_away), (9.0, commit)], &[]),
        ("a_mission", Some(ELSEWHERE), vec![], &[]),
        ("passing", None, vec![(0.0, |game| game.velocity = [0.0, 60.0, 0.0])], &[]),
        ("just_landed", None, vec![(0.0, landed), (10.0, |game| game.sun_k = 350.0)], &[]),
    ];
    for (case, mission, changes, orders) in cases {
        let mut game = game_at_the_edge_of_shade();
        game.fit_cast_gear();
        game.later = changes;
        let (state, log) = watch_game(&mut game, case, 90, mission).await;
        let mut own: Vec<_> = named(&log, "arbiter").iter().map(|order| order["goal_id"].clone()).collect();
        own.retain(|goal| goal != "flight");
        own.dedup();
        assert_eq!(own, orders, "{case}: at {:?}", game.position);
        assert_eq!(game.shaded(), !orders.is_empty(), "{case}: at {:?}", game.position);
        assert_eq!((norm(game.velocity) < 1.0, state.goals.len()), (true, usize::from(mission.is_some())), "{case}");
    }
    // `gmind run` flies in the same loop.
    let mut game = game_at_the_edge_of_shade();
    game.later = vec![(5.0, opens)];
    run_mission(&mut game, &parse_mission_str(r#"[{"do": "wait", "seconds": 60, "reason": "hold_in_shade", "until": "timer_elapsed"}]"#).unwrap(), &RunOptions::default()).await.unwrap();
    assert_eq!((game.stops > 0, game.shaded()), (true, true), "at {:?}", game.position);
}

#[tokio::test(start_paused = true)]
async fn a_ship_that_a_pilot_has_cast_or_taken_through_a_gate_is_not_flown_into_shade() {
    let jumped = json!({"from_solar_system_id": 30_000_001, "to_solar_system_id": 30_000_002});
    let landed = json!({"outcome": "arrived", "solar_system_id": 30_000_001});
    for (event, payload) in [("jumped", jumped), ("cast_arrived", landed)] {
        let (dir, config) = in_folder(event);
        let (mut game, _) = game_at_rest();
        let mut session = begin(&mut game, &config, &LocalOverlay::default()).await;
        session.ship.rested_in_shade = true;
        session.signals.ingest(&json!({"event": event, "payload": payload}), None);
        session.observe().await.unwrap();
        assert!(!session.ship.rested_in_shade, "{event}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[tokio::test(start_paused = true)]
async fn a_mission_takes_a_ship_whose_throttle_is_open() {
    let dir = temp_dir("open_before_a_mission");
    let mut game = game_at_the_edge_of_shade();
    let (stack, steps) = (dir.clone(), json!([{"do": "flight", "to": "point", "point": [501_505.0, 0.0, 0.0], "gap": 100}]).to_string());
    game.then = Some((5.0, Box::new(move || put_on_stack(&stack, &steps))));
    game.later = vec![(5.0, |game| game.open_throttle(1.0))];
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let orders: Vec<_> = named(&log, "arbiter").iter().map(|order| order["goal_id"].clone()).collect();
    assert_eq!((orders, named(&log, "mission_done").len()), (vec![json!("flight")], 1));
}

#[tokio::test(start_paused = true)]
async fn a_mission_goes_on_when_the_shade_it_waited_in_is_gone() {
    let mut game = game_at_the_edge_of_shade();
    // What is left of the rock is too small to give any.
    game.later = vec![(10.0, |game| game.rock = Some(([500_000.0, 0.0, 9_000.0], 5.0)))];
    let there = [501_505.0, 3_300.0, 0.0];
    let steps = json!([{"do": "wait", "seconds": 30}, {"do": "flight", "to": "point", "point": there, "gap": 100}]);
    let (_, log) = watch_game(&mut game, "shade_gone_for_good", 200, Some(&steps.to_string())).await;
    assert_eq!(named(&log, "mission_done").len(), 1, "{:?}", named(&log, "arbiter"));
}

#[tokio::test(start_paused = true)]
async fn a_daemon_told_to_stop_before_it_starts_begins_nothing() {
    let dir = temp_dir("stopped_first");
    let (mut game, there) = game_at_rest();
    put_on_stack(&dir, &json!([{"do": "flight", "to": "point", "point": there, "gap": 100}]).to_string());
    let control = dir.join("daemon.control.json");
    crate::daemon::write_stop_request(&control, "test").unwrap();
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 10, None)).await.unwrap();
    assert!(game.flown_from.is_empty() && game.time_s < 1.0, "{:?} until {} s", game.flown_from, game.time_s);
    assert!(!control.exists(), "the request would stop the next daemon too");
    assert_eq!(
        named(&log, "daemon_stopped"),
        vec![json!({"reason": "test"})],
        "clean daemon stop must emit daemon_stopped decision"
    );
    let status = crate::daemon::read_daemon_status(&dir.join("daemon.status.json")).unwrap().unwrap();
    assert_eq!((status.state.as_str(), status.last_event.as_deref()), ("stopped", Some("stop: test")));
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn a_daemon_told_to_stop_stops_its_own_flight_and_no_other() {
    type Ask = fn(&Path, &str) -> Result<()>;
    let asks: [Ask; 2] = [crate::daemon::write_stop_request, crate::daemon::write_swap_request];
    for (ask, own) in asks.into_iter().flat_map(|ask| [(ask, false), (ask, true)]) {
        let dir = temp_dir("told_to_stop");
        let (mut game, there) = game_at_rest();
        if own {
            put_on_stack(&dir, &json!([{"do": "flight", "to": "point", "point": there, "gap": 100}]).to_string());
        } else {
            game.mock.set_holds_lease(false);
            game.call("fly_to", json!({"x": there[0], "y": 0.0, "z": 0.0, "distance": 100})).await.unwrap();
        }
        let control = dir.join("daemon.control.json");
        game.then = Some((5.0, Box::new(move || ask(&control, "test").unwrap())));
        Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap();
        assert!((5.0..8.0).contains(&game.time_s), "ended at {} s", game.time_s);
        assert_eq!(game.stops > 0, own);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[tokio::test(start_paused = true)]
async fn a_ship_that_cannot_move_gives_the_lease_back_in_danger() {
    let mut game = game_in_sunlight(0.0);
    run_low_on_fuel(&mut game);
    game.raiders = vec![("Wright", [501_505.0, 9_000.0, 0.0], [0.0; 3]); 6];
    game.hits = vec![(5.0, 26.0)];
    let (_, log) = watch_game(&mut game, "sealed_refuel", 30, None).await;
    assert_eq!(named(&log, "mode").last().unwrap()["to"], "Escape");
    let [(_, true), (until_s, false)] = game.leases[..] else { panic!("{:?}", game.leases) };
    assert!(until_s < 12.0, "held until {until_s} s");
}

#[tokio::test(start_paused = true)]
async fn a_ship_that_cannot_move_stays_behind_its_shield_and_leaves_the_lease_free() {
    // Shot at in sunlight, where a ship that can move flies or casts off.
    let shield: fn(&mut LeapGame) = |game| {
        game.shield = Some(Shield::up());
        game.fit_cast_gear();
    };
    for (cruise_mps, prepare, flies) in [(77.7, None, true), (0.0, None, false), (77.7, Some(shield), false)] {
        let mut game = game_in_sunlight(cruise_mps);
        prepare.iter().for_each(|prepare| prepare(&mut game));
        game.raiders = vec![("Wright", [501_505.0, 9_000.0, 0.0], [0.0, 1_000.0, 0.0]); 6];
        game.hits = vec![(12.0, 26.0), (15.0, 26.0)];
        let (_, log) = watch_game(&mut game, "sealed", 90, None).await;
        let told: Vec<Value> = named(&log, "held_still").iter().map(|what| what["reason"].clone()).collect();
        let ordered = game.flown_from.len() + game.refused_flights;
        assert_eq!((ordered > 0, !game.leases.is_empty()), (flies, flies), "{told:?}");
        let stays = json!(["the ship cannot move and stays where it is", ""]);
        assert_eq!(json!(told), if flies { json!([]) } else { stays });
        let modes: Vec<Value> = named(&log, "mode").iter().map(|mode| mode["to"].clone()).collect();
        assert!(flies || modes == ["Rest", "Escape", "Rest"], "{modes:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn after_a_failure_in_the_sun_the_next_cast_waits_until_the_ship_is_in_shade() {
    let dir = temp_dir("shade_first");
    let (fails, casts) = (
        r#"[{"do": "call", "command": "jump", "arguments": {}}]"#,
        r#"[{"do": "cast", "point": [82e9, 0.0, 0.0], "refuel": false}]"#,
    );
    put_all_on_stack(&dir, &[("fails", fails), ("casts", casts)]);
    let mut game = game_in_sunlight(777.0);
    game.gate = Some(([0.0; 3], 18_000.0));
    game.fit_cast_gear();
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 200, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(named(&log, "goal_failed")[0]["goal_id"], "fails", "{:?}", named(&log, "goal_failed"));
    let orders = told(&log, "arbiter");
    let first = |goal: &str| orders.iter().find(|order| order.0 == goal).map(|order| order.1).unwrap();
    let last = |goal: &str| orders.iter().rfind(|order| order.0 == goal).map(|order| order.1).unwrap();
    assert!(
        last("fails") < first("P1:park")
            && last("P1:park") < first("casts")
            && first("P1:park") + 5.0 < first("casts"),
        "{orders:?}"
    );
    assert_eq!(told(&log, "mission_done").len(), 1);
}

#[tokio::test(start_paused = true)]
async fn a_cast_waits_for_the_flight_of_a_more_urgent_mission() {
    let dir = temp_dir("cast_later");
    let (mut game, there) = game_at_rest();
    let flies = json!([{"do": "flight", "to": "point", "point": there, "gap": 100.0}]).to_string();
    let casts = r#"[{"do": "cast", "point": [82e9, 0.0, 0.0], "refuel": false}]"#;
    put_all_on_stack(&dir, &[("flies", flies.as_str()), ("casts", casts)]);
    game.fit_cast_gear();
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 200, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let done: Vec<String> = told(&log, "mission_done").into_iter().map(|(goal, _)| goal).collect();
    assert_eq!(done, ["flies", "casts"], "{:?}", named(&log, "goal_error"));
    let orders: Vec<String> = told(&log, "arbiter").into_iter().map(|(goal, _)| goal).collect();
    assert_eq!((orders, game.casts.len()), (vec!["flies".into(), "casts".into()], 1));
}

#[tokio::test(start_paused = true)]
async fn the_escape_goes_by_the_overlay_as_it_is_now() {
    // At 300 K the ship is 200 K short of overheating, and it has 60 km to the next shade.
    let (dir, long_ago) = (temp_dir("overlay_now"), std::time::UNIX_EPOCH + Duration::from_secs(1_000_000_000));
    let path = dir.join("overlay.toml");
    let write_first = || {
        std::fs::write(&path, "parked_ok = true\n").unwrap();
        std::fs::File::options().write(true).open(&path).unwrap().set_modified(long_ago).unwrap();
    };
    let write_hostile = {
        let path = path.clone();
        move || {
            std::fs::write(&path, "parked_ok = false\nmin_player_clearance_m = 30000.0\n")
                .unwrap()
        }
    };
    // It changes during a session, or between two: the second begins with what the first one was given.
    for (between, earliest_s) in [(false, 10.0), (true, 0.0)] {
        write_first();
        let given = load_overlay_from(&path).unwrap();
        let mut game = game_in_sunlight(77.7);
        game.players = vec![("Neighbour", [501_505.0, 12_000.0, 0.0], [0.0; 3])];
        if between {
            write_hostile();
        } else {
            game.then = Some((earliest_s, Box::new(write_hostile.clone())));
        }
        let _ = std::fs::remove_file(dir.join("watch.ndjson"));
        let run = watch_session_from(&mut game, &dir, 30, Some(path.clone()), given);
        let (_, log) = Box::pin(run).await.unwrap();
        let begun: Vec<f64> = escapes(&log).iter().map(|escape| escape.start).collect();
        assert!(matches!(begun[..], [at_s] if (earliest_s..earliest_s + 2.0).contains(&at_s)), "{between}: {begun:?}");
    }
    let _ = std::fs::remove_dir_all(&dir);

    // A limit that it no longer asks for is given up.
    let (dir, config) = in_folder("overlay_now");
    let mut game = game_in_sunlight(77.7);
    let tight = LocalOverlay { max_shell_injuries: Some(5.0), ..LocalOverlay::default() };
    let mut session = begin(&mut game, &config, &tight).await;
    let before_shell = session.options.limits.max_shell_injuries;
    session.options.overlay = Arc::default();
    session.apply_overlay();
    let usual_shell = SafetyLimits::default().max_shell_injuries;
    assert_eq!((before_shell, session.options.limits.max_shell_injuries), (5.0, usual_shell));
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn a_mission_that_failed_aboard_a_ship_that_cannot_move_holds_up_no_other() {
    let dir = temp_dir("sealed_twice");
    put_on_stack(&dir, r#"[{"do": "call", "command": "jump", "arguments": {}}]"#);
    let mut game = game_in_sunlight(0.0);
    game.gate = Some(([0.0; 3], 18_000.0));
    let (stack, next) = (dir.join("stack.toml"), dir.join("next.json"));
    std::fs::write(&next, declared(r#"[{"do": "call", "command": "stop"}]"#)).unwrap();
    let path = next.display().to_string();
    let entry = crate::stack::StackFileEntry { assignment_id: None, id: "next".into(), priority: 1, path, params: BTreeMap::new() };
    let second = crate::stack::StackFile { format: 1, missions: vec![entry] };
    game.then = Some((20.0, Box::new(move || crate::stack::save_stack_file(&stack, &second).unwrap())));
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 40, None)).await.unwrap();
    assert_eq!((named(&log, "goal_failed").len(), named(&log, "mission_done").len()), (1, 1));
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn a_travel_to_a_point_in_shade_goes_there_from_other_shade() {
    let point = [500_000.0, 1_500.0, 0.0];
    let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
    let mission = r#"[{"do": "flight", "to": "point", "point": [500000.0, 1500.0, 0.0]}]"#;
    let (_, log) = watch_game(&mut game, "to_shade", 60, Some(mission)).await;
    assert_eq!(named(&log, "mission_done").len(), 1, "{:?}", named(&log, "goal_error"));
    let left_m = norm(sub(point, game.position));
    assert!(left_m < 110.0, "{left_m:.0} m left");
}

#[tokio::test(start_paused = true)]
async fn a_travel_to_the_shade_of_an_object_goes_there_from_other_shade() {
    let mut game = LeapGame::new([508_000.0, 0.0, 0.0], [0.0; 3], 0.0);
    game.rock = Some(([500_000.0, 0.0, 0.0], 1_000.0));
    let mission = r#"[{"do": "flight", "to": "object", "target": {"category": "Asteroid"}, "shade": true}]"#;
    let (_, log) = watch_game(&mut game, "to_its_shade", 60, Some(mission)).await;
    assert_eq!(named(&log, "mission_done").len(), 1, "{:?}", named(&log, "goal_error"));
    let left_m = norm(sub([501_300.0, 0.0, 0.0], game.position));
    assert!(left_m < 110.0, "{left_m:.0} m left");
}

#[tokio::test(start_paused = true)]
async fn a_goal_goes_on_elsewhere_after_a_group_came_by() {
    let among_players = r#"[{"do": "wait", "seconds": 90, "parked_ok": 12}]"#;
    let own = r#"[{"do": "wait", "seconds": 90}, {"do": "flight", "to": "shade"}]"#;
    let back_to_them = r#"[{"do": "flight", "to": "point", "point": [500000.0, 11000.0, 0.0]}]"#;
    let hit = vec![(9.0, 26.0)];
    for (mission, hits, ends) in [
        (among_players, vec![], [1, 0, 0, 0]),
        (among_players, hit.clone(), [0, 1, 0, 1]),
        (own, vec![], [1, 0, 0, 0]),
        (own, hit, [0, 1, 0, 1]),
        // Without damage, while it turns to leave them. Whoever shot could come after it.
        (own, vec![(7.5, 0.0)], [0, 1, 0, 1]),
        (back_to_them, vec![], [0, 1, 0, 0]),
    ] {
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        let coming = ([500_000.0, 3_000.0, 20_000.0], [0.0, 0.0, -500.0]);
        game.players = ["First", "Second", "Third"].map(|name| (name, coming.0, coming.1)).into();
        game.fit_cast_gear();
        game.hits = hits.clone();
        let (state, log) = watch_game(&mut game, "a_group", 150, Some(mission)).await;
        let ended = |name| named(&log, name).len();
        let failed = named(&log, "goal_failed");
        let seen = [ended("mission_done"), failed.len(), state.goals.len(), game.plots.len()];
        assert_eq!(seen, ends, "[done, failed, under way, casts] of {mission}, hits {hits:?}: {failed:?}");
        assert!(!game.engaged.is_empty(), "{mission} stayed beside them");
    }
}

#[tokio::test(start_paused = true)]
async fn a_flight_goes_on_after_players_came_by_while_the_ship_turned() {
    let goal = [500_000.0, 0.0, 300_000.0];
    let mut game = LeapGame::new([500_000.0, 0.0, 0.0], goal, 175.0);
    // They come from there.
    let coming = ([500_000.0, 3_000.0, 42_000.0], [0.0, 0.0, -2_000.0]);
    game.players = ["First", "Second", "Third"].map(|name| (name, coming.0, coming.1)).into();
    let fly = json!([{"do": "flight", "to": "point", "point": goal}]).to_string();
    let (_, log) = watch_game(&mut game, "came_by_in_the_turn", 150, Some(&fly)).await;
    let is_interrupted = !named(&log, "goal_error").is_empty() && !escapes(&log).is_empty();
    assert!(is_interrupted, "{:?}", named(&log, "goal_error"));
    assert_eq!(named(&log, "mission_done").len(), 1, "{:?}", named(&log, "goal_failed"));
    assert!(norm(sub(game.position, goal)) < 300.0, "at {:?}", game.position);
}

#[tokio::test(start_paused = true)]
async fn in_danger_a_step_only_stops_and_the_loop_gets_the_ship_away() {
    const INTO_SHADE: &str = r#"[{"do": "flight", "to": "point", "point": [501500.0, 0.0, 60000.0]}]"#;
    const DOWN_THE_SHADE: &str = r#"[{"do": "flight", "to": "point", "point": [503005.0, 0.0, 0.0]}]"#;
    const MINE: &str = r#"[{"do": "harvest", "kind": "Silicate", "stock": 1, "yields": {"Silicate Ore": 1.0}}]"#;
    const BESIDE: Vec3 = [440_000.0, 10_000.0, 0.0];
    const COMING: Vec3 = [465_000.0, 30_000.0, 0.0];
    fn shell(game: &mut LeapGame, injuries: f64, heat: f64) {
        let effects = json!([{"key": "heat", "grace": heat}]);
        let shell = json!({"shell_points": injuries, "shell_points_cap": 100.0, "effects": effects});
        game.mock.set_default("get_shell_status", shell);
    }
    fn mine(from: Vec3, velocity: Vec3, casts: bool) -> LeapGame {
        let mut game = LeapGame::new([440_000.0, 0.0, 0.0], [500_000.0, 0.0, 0.0], 60.0);
        (game.rock, game.sunny_k, game.sun_k) = (Some(([500_000.0, 0.0, 0.0], 500.0)), 200.0, 22.7);
        // They could kill a ship with 2,100 hull points from some 32 km, and it gets away best by a cast at once.
        game.raiders = vec![("Wright", from, velocity); 8];
        if casts {
            game.fit_cast_gear();
        }
        game
    }
    type Case = (&'static str, &'static str, fn() -> LeapGame, Vec<(f64, Change)>, [usize; 5]);
    let cases: [Case; 7] = [
        // Below overheat (470 K, 0 grace) must NOT interrupt (the fixed 450 K cutoff is gone).
        ("below_overheat", INTO_SHADE, || game_in_sunlight(777.0), vec![(8.0, |game| game.sunny_k = 470.0)], [0, 0, 1, 0, 0]),
        (
            "heat",
            INTO_SHADE,
            || game_in_sunlight(777.0),
            vec![
                (8.0, |game| (game.sunny_k, _) = (505.0, shell(game, 2.0, 0.92))),
                (40.0, |game| shell(game, 2.0, 0.0)),
            ],
            [1, 1, 1, 0, 0],
        ),
        // A flight in the cold adds none.
        ("injuries", DOWN_THE_SHADE, || game_at_rest().0, vec![(8.0, |game| shell(game, 65.0, 0.0))], [0, 0, 1, 0, 0]),
        ("raiders", MINE, || mine(BESIDE, [0.0; 3], true), vec![], [1, 1, 0, 1, 1]),
        ("raiders_come", MINE, || mine(COMING, [0.0, -3_000.0, 0.0], true), vec![], [1, 1, 0, 1, 1]),
        ("raiders_no_gear", MINE, || mine(BESIDE, [0.0; 3], false), vec![], [1, 1, 0, 1, 0]),
        ("nobody", DOWN_THE_SHADE, || game_at_rest().0, vec![], [0, 0, 1, 0, 0]),
    ];
    for (tag, mission, begin, later, ends) in cases {
        let mut game = begin();
        game.later = later;
        let (_, log) = watch_game(&mut game, tag, 120, Some(mission)).await;
        let count = |name| named(&log, name).len();
        let seen = [count("goal_error"), escapes(&log).len(), count("mission_done"), count("goal_failed"), game.casts.len()];
        let why = (named(&log, "goal_error"), named(&log, "goal_failed"), named(&log, "arbiter"));
        assert_eq!(seen, ends, "{tag}: [interrupted, escapes, done, failed, casts]: {why:#?}");
        assert!(game.cuts_s.is_empty(), "{tag}");
        assert!(game.stops >= ends[0], "{tag}: {} stops", game.stops);
    }
}

#[tokio::test(start_paused = true)]
async fn a_cast_that_a_group_interrupts_half_way_goes_on_from_beside_them() {
    // Too far for one cast, so that it goes in two legs.
    let half_way = [127e9, 0.0, 0.0];
    let mut game = LeapGame::new([172e9, 0.0, 0.0], [82e9, 0.0, 0.0], 40.0);
    game.fit_cast_gear();
    game.reach_m = 60e9;
    game.players = [("First", 3e3), ("Second", 4e3), ("Third", 5e3)]
        .map(|(name, y)| (name, add(half_way, [0.0, y, 0.0]), [10.0, 0.0, 0.0]))
        .into();
    let cast = r#"[{"do": "cast", "point": [82e9, 0.0, 0.0], "refuel": false}]"#;
    let (_, log) = watch_game(&mut game, "half_way", 200, Some(cast)).await;
    let ends = ["goal_error", "goal_failed", "mission_done"].map(|name| named(&log, name));
    assert_eq!(ends.each_ref().map(Vec::len), [1, 0, 1], "{ends:#?}");
    // The second leg is broken off while it charges, and goes out once more from beside them.
    let mut legs: Vec<f64> = game.casts.iter().map(|to| (norm(sub(*to, half_way)) / 1e9).round()).collect();
    legs.dedup();
    assert_eq!(legs, [0.0, 45.0], "Gm from half way");
}

#[tokio::test(start_paused = true)]
async fn after_a_step_the_loop_looks_again_at_what_is_around_the_ship() {
    let step = r#"{"do": "call", "command": "stop"}"#;
    let mut looks = Vec::new();
    for steps in [1, 4] {
        let (mut game, _) = game_at_rest();
        let mission = format!("[{}]", vec![step; steps].join(", "));
        let (_, log) = watch_game(&mut game, "looks_again", 9, Some(&mission)).await;
        assert_eq!(named(&log, "mission_done").len(), 1);
        looks.push(["list_nearby", "list_cargo", "list_abilities", "get_dock_status"].map(|command| game.calls[command]));
    }
    // The last two it reads every five seconds as well.
    assert_eq!([0, 1, 2, 3].map(|n| looks[1][n] - looks[0][n]), [3, 3, 3, 2], "{looks:?}");
}

#[tokio::test(start_paused = true)]
async fn a_mission_recharges_where_it_is_also_in_the_sun() {
    let mut game = LeapGame::with_small_rock();
    (game.sunny_k, game.capacitor_mj) = (200.0, 100.0);
    let mission = r#"[{"do": "undock"}, {"do": "recharge", "to": 200}]"#;
    let (_, log) = watch_game(&mut game, "recharge", 90, Some(mission)).await;
    assert_eq!((named(&log, "mission_done").len(), game.flown_from.len()), (1, 0));
}

#[tokio::test(start_paused = true)]
async fn no_goal_goes_into_shade_beside_players() {
    let rock = [520_000.0, 0.0, 0.0];
    let beside_it = |name, y: f64| (name, [521_000.0, y, 0.0], [10.0, 0.0, 0.0]);
    for players in [vec![], vec![beside_it("First", 1_500.0), beside_it("Second", -1_500.0)]] {
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], rock, 0.0);
        (game.rock, game.sunny_k) = (Some((rock, 1_000.0)), 200.0);
        let is_free = players.is_empty();
        game.players = players;
        let (_, log) = watch_game(&mut game, "shade", 60, Some(r#"[{"do": "flight", "to": "shade"}]"#)).await;
        let ends = ["mission_done", "goal_failed"].map(|name| named(&log, name).len());
        assert_eq!((ends, game.flown_from.is_empty()), if is_free { ([1, 0], false) } else { ([0, 1], true) });
    }
}

#[tokio::test(start_paused = true)]
async fn a_ship_drifting_by_does_not_end_a_step_the_leap_could_leave() {
    let here = [500_000.0, 0.0, 0.0];
    let mission = format!("[{}]", [r#"{"do": "call", "command": "stop", "parked_ok": 12}"#; 8].join(", "));
    for (tag, leap_online, done) in [("drifter", true, 1), ("drifter_no_leap", false, 0)] {
        let mut game = LeapGame::new(here, [0.0; 3], 0.0);
        game.players = vec![("Drifter", [500_000.0, 22_900.0, 0.0], [0.0, -14.2, 0.0])];
        if !leap_online {
            let offline = json!({"ship_powered": true, "modules": [
                {"module_id": 102, "name": "Leap", "online": false, "abilities": [
                    {"ability": "activate_effect", "usable": false, "reason": "offline"}
                ]}
            ]});
            game.mock.set_default("list_abilities", offline);
        }
        let (_, log) = watch_game(&mut game, tag, 30, Some(&mission)).await;
        assert_eq!(named(&log, "mission_done").len(), done, "{tag}: {:?}", named(&log, "contact"));
        assert_eq!(game.position == here, leap_online, "{tag}: the ship left or stayed");
    }
}

#[tokio::test(start_paused = true)]
async fn a_step_that_says_so_goes_on_beside_parked_players_whom_the_overlay_would_leave() {
    let joins: Change = |game| game.players.push(("Second", [501_505.0, 16_000.0, 0.0], [0.0; 3]));
    for (parked_ok, is_joined, done) in
        [(None, false, 0), (Some(1), false, 1), (Some(1), true, 0), (Some(2), true, 1)]
    {
        let dir = temp_dir("parked");
        let overlay = dir.join("overlay.toml");
        std::fs::write(&overlay, "parked_ok = false\n").unwrap();
        let (mut game, _) = game_at_rest();
        game.players = vec![("First", [501_505.0, 15_000.0, 0.0], [0.0; 3])];
        if is_joined {
            // In the middle of the flight, when only the step looks around.
            game.later = vec![(20.0, joins)];
        }
        let mission = |parked_ok: Option<usize>| {
            let mut flight = flight_for(20.0);
            flight["parked_ok"] = json!(parked_ok);
            json!([{"do": "wait", "seconds": 8, "parked_ok": 1}, flight]).to_string()
        };
        // What the next mission allows does not count for the one that flies.
        let missions = [("flies", mission(parked_ok)), ("next", mission(Some(2)))];
        put_all_on_stack(&dir, if parked_ok.is_none() { &missions } else { &missions[..1] });
        // The daemon starts again before the flight.
        Box::pin(watch_session(&mut game, &dir, 4, Some(overlay.clone()))).await.unwrap();
        let (_, log) = Box::pin(watch_session(&mut game, &dir, 40, Some(overlay))).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let flown = named(&log, "mission_done").iter().filter(|mission| mission["goal_id"] == "flies").count();
        assert_eq!(flown, done, "{parked_ok:?} {is_joined}: {:?}", named(&log, "goal_error"));
    }
}

#[tokio::test(start_paused = true)]
async fn the_daemon_leaps_out_of_a_group_it_could_not_leave_in_time_and_logs_the_verdicts() {
    let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
    game.players = vec![
        ("First", [500_000.0, 3_000.0, 0.0], [10.0, 0.0, 0.0]),
        ("Second", [500_000.0, 4_000.0, 0.0], [10.0, 0.0, 0.0]),
        ("Third", [500_000.0, 5_000.0, 0.0], [10.0, 0.0, 0.0]),
    ];
    let (_, log) = watch_game(&mut game, "group", 60, None).await;
    assert_eq!(game.engaged.len(), 1);
    let left = norm(sub(game.position, game.players[0].1));
    assert!(left > 25_000.0, "stopped {left:.0} m from them");
    let verdicts = named(&log, "group_fire");
    let told: Vec<_> = verdicts
        .iter()
        .map(|v| (v["verdict"].as_str().unwrap(), v["could_fire"].as_array().unwrap().len()))
        .collect();
    assert_eq!((told[0], told[told.len() - 1]), (("leave", 3), ("stay", 0)), "{told:?}");
    assert_eq!(verdicts[0]["estimate"], json!(true));
    assert!(verdicts[0]["death_chance"].as_f64().unwrap() > 0.5);
    assert!(verdicts[0]["expected_damage_if_attacked"].as_f64().unwrap() > 2_100.0);
    assert!(verdicts[0]["seconds_to_safety"].as_f64().unwrap() > 9.0);
}

#[tokio::test(start_paused = true)]
async fn the_daemon_leaps_past_others_who_stand_on_its_way_out() {
    // It picks a way of its own each time.
    for _ in 0..5 {
        let here = [500_000.0, 0.0, 0.0];
        let beside = |names: [&'static str; 3], y: f64| names.map(|name| (name, add(here, [0.0, y, 0.0]), [10.0, 0.0, 0.0]));
        let mut game = LeapGame::new(here, [0.0; 3], 0.0);
        let groups = [beside(["First", "Second", "Third"], 3e3), beside(["Fourth", "Fifth", "Sixth"], -60e3)];
        game.players = groups.concat();
        watch_game(&mut game, "two_groups", 40, None).await;
        let left_m = game.players.iter().map(|player| norm(sub(player.1, game.position)));
        let left_m = left_m.fold(f64::INFINITY, f64::min);
        assert_eq!(game.engaged.len(), 1, "{:?}", game.engaged);
        assert!(left_m > 34_000.0, "stopped {left_m:.0} m from them");
    }
}

#[tokio::test(start_paused = true)]
async fn the_daemon_leaves_a_neighbour_once_the_weapons_file_shows_linked_lasers() {
    const KNOWN: &str = r#"{"pilots": {"Neighbour": {"Cutting Laser": 4}}}"#;
    for (tag, written, leaves) in [("weapons", KNOWN, true), ("half_a_file", &KNOWN[..20], false)] {
        let beside = temp_dir("weapons_file");
        std::fs::write(beside.join("overlay.toml"), "avoid_pilots = []\n").unwrap();
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.players = vec![("Neighbour", [500_000.0, 3_000.0, 0.0], [0.0; 3])];
        let weapons = beside.join(crate::overlay::WEAPONS_FILE);
        game.then = Some((10.0, Box::new(move || std::fs::write(weapons, written).unwrap())));
        let overlay_path = Some(beside.join("overlay.toml"));
        let (_, log) = watch_game_with(&mut game, tag, 40, None, overlay_path).await;
        let _ = std::fs::remove_dir_all(&beside);

        let verdicts = named(&log, "group_fire");
        let told = |i: usize| (&verdicts[i]["verdict"], &verdicts[i]["could_fire"][0]["together"]);
        assert_eq!(told(0), (&json!("stay"), &Value::Null), "{tag}");
        assert_eq!(verdicts[0]["could_fire"][0]["weapon_assumed"], json!(true));
        if leaves {
            assert_eq!(told(1), (&json!("leave"), &json!(4.0)));
            assert_eq!(verdicts[1]["could_fire"][0]["weapon_assumed"], json!(false));
            assert_eq!(named(&log, "overlay_reloaded")[0]["known_weapons"], 1);
            let left_s = game.engaged[0].0;
            assert!((10.0..20.0).contains(&left_s), "left after {left_s:.1} s");
        } else {
            assert_eq!((verdicts.len(), game.engaged.len()), (1, 0));
            assert_eq!(named(&log, "overlay_refused").len(), 1);
        }
    }
}

#[tokio::test(start_paused = true)]
async fn a_mission_goes_on_beside_friends_until_one_of_them_hits_the_ship() {
    let hits: Change = |game| {
        game.ship.hull_damage += 41.0;
        game.tell_of_hit("41 from Mate [TAG] - Cutting Laser - Hits");
    };
    for (tag, tribe, later, leaves_s) in [
        ("friends", Some(vec!["Mate"]), None, None),
        ("strangers", None, None, Some(10.0..20.0)),
        ("a_mate_who_shoots", Some(vec!["Mate"]), Some((40.0, hits)), Some(40.0..50.0)),
    ] {
        let beside = temp_dir("friends_overlay");
        let overlay = beside.join("overlay.toml");
        std::fs::write(&overlay, "[[pilot_profiles]]\nname = \"Pal\"\ntier = \"friend\"\n").unwrap();
        let (mut game, _) = game_at_rest();
        game.tribe = tribe;
        let come: Change = |game| {
            let place = |name, y| (name, [501_505.0, y, 0.0], [10.0, 0.0, 0.0]);
            game.players = vec![place("Mate", 2_000.0), place("Pal", -3_000.0), place("Drifter", 9_000.0)];
        };
        game.later = std::iter::once((10.0, come)).chain(later).collect();
        let mission = Some(r#"[{"do": "wait", "seconds": 60}]"#);
        let (_, log) = watch_game_with(&mut game, tag, 90, mission, Some(overlay)).await;
        let _ = std::fs::remove_dir_all(&beside);
        let left_s = game.engaged.first().map(|(at_s, _)| *at_s);
        let is_right = leaves_s.as_ref().map_or(left_s.is_none(), |due| left_s.is_some_and(|at_s| due.contains(&at_s)));
        assert!(is_right, "{tag}: left after {left_s:?} s, not {leaves_s:?}");
        assert_eq!(named(&log, "mission_done").len(), 1, "{tag}");
    }
}

/// A hit by Partner, whose lock the game lists.
const PARTNER_HITS: Change = |game| {
    game.attackers = vec!["Partner"];
    game.ship.hull_damage += 90.0;
    game.tell_of_hit("90 from Partner [TAG] - Railgun - Hits");
};

#[tokio::test(start_paused = true)]
async fn a_step_that_spars_goes_on_under_the_fire_of_its_partner_and_of_nobody_else() {
    let stranger_hits: Change = |game| {
        game.players.push(("Stranger", add(game.position, [0.0, 0.0, 9_000.0]), [0.0; 3]));
        game.ship.hull_damage += 90.0;
        game.tell_of_hit("90 from Stranger - Railgun - Hits");
    };
    for (tag, partner, other, leaves_s) in [
        ("spars", Some("Partner"), None, None),
        ("spars_with_nobody", None, None, Some(0.0..6.0)),
        ("another_joins", Some("Partner"), Some((60.0, stranger_hits)), Some(60.0..66.0)),
    ] {
        let (dir, config) = in_folder(tag);
        put_on_stack(&dir, &json!([flight_for(90.0)]).to_string());
        let (mut game, _) = game_at_rest();
        game.players = vec![("Partner", add(game.position, [0.0, 0.0, 9_000.0]), [0.0; 3])];
        // The daemon begins in the middle of a step that has written its partner down, and under that one's fire.
        let mut session = begin(&mut game, &config, &LocalOverlay::default()).await;
        session.observe().await.unwrap();
        let goal_id = session.state.goals[0].id.clone();
        *progress_of(&mut session.state.goals, &goal_id).unwrap() = json!({"spars_with": partner});
        session.save();
        PARTNER_HITS(&mut game);
        let lets_go: Change = |game| game.attackers.clear();
        let begun_s = game.time_s;
        let changes = [(40.0, PARTNER_HITS), (80.0, lets_go)].into_iter().chain(other);
        game.later = changes.map(|(at_s, change)| (begun_s + at_s, change)).collect();

        let (state, log) = Box::pin(watch_session(&mut game, &dir, 200, None)).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let left_s = game.engaged.first().map(|(at_s, _)| at_s - begun_s);
        let is_right = leaves_s.as_ref().map_or(left_s.is_none(), |due| left_s.is_some_and(|at_s| due.contains(&at_s)));
        assert!(is_right, "{tag}: left after {left_s:?} s, not {leaves_s:?}");
        if leaves_s.is_none() {
            assert_eq!(named(&log, "mission_done").len(), 1, "{tag}: {:?}", state.goals);
            assert!(named(&log, "goal_error").is_empty(), "{tag}: {:?}", named(&log, "goal_error"));
        }
    }
}

#[tokio::test(start_paused = true)]
async fn what_a_partner_did_until_the_first_look_after_the_spar_is_no_attack_and_what_comes_then_is() {
    // Whether the ship is attacked, whom the game lists as attackers, and whether a defence would fight Partner.
    let look = async |session: &mut Session<'_, LeapGame>| {
        let Tick { world, is_attacked, .. } = session.observe().await.unwrap().unwrap();
        let is_struck = world.ws.threats.under_active_fire || world.ws.threats.hull_damage_rose;
        (is_attacked || is_struck, world.snap.aggressors.len(), session.lens_tracker.was_hit_by("Partner"))
    };
    const CALM: (bool, usize, bool) = (false, 0, false);
    // A round goes on under the fire of raiders, unless somebody else has hit the ship in the last minute.
    for (tag, next) in [("after_a_spar", "[]"), ("round_after_a_spar", ROUNDS)] {
        let (dir, config) = in_folder(tag);
        put_on_stack(&dir, next);
        let (mut game, _) = game_at_rest();
        game.players = vec![("Partner", add(game.position, [0.0, 0.0, 9_000.0]), [0.0; 3])];
        let mut session = begin(&mut game, &config, &LocalOverlay::default()).await;
        assert_eq!(look(&mut session).await, CALM, "{tag}");

        // The step ends in its first run, so that no goal tells whom it was with.
        let win = CommandProposal {
            priority: 2,
            goal_id: "spar".into(),
            resource: ResourceSlot::HullMotion,
            command: ShipCommand::Stop,
            reason: String::new(),
        };
        let order = Order::new(win, RunOptions::default(), None);
        let world = session.observe().await.unwrap().unwrap().world;
        PARTNER_HITS(session.client);
        order.options.progress.set(&json!({"spars_with": "Partner"}));
        session.book(&order, &world, Ok(Value::Null)).await;
        assert_eq!(look(&mut session).await, CALM, "{tag}: the first look after the spar");
        session.client.attackers.clear();
        for _ in 0..2 {
            assert_eq!(look(&mut session).await, CALM, "{tag}: what the partner did before");
        }
        PARTNER_HITS(session.client);
        assert_eq!(look(&mut session).await, (true, 1, true), "{tag}: an attack after the spar");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[tokio::test(start_paused = true)]
async fn a_passenger_stays_beside_the_ship_that_takes_it_along_and_its_name_tells_when_it_is_there() {
    const SIGNAL: &str = "READY TO GO";
    let mission = format!(
        r#"[{{"do": "flight", "to": "object", "target": {{"assembly": "Barge"}}, "gap": 30}}, {{"do": "rename_ship", "name": "{SIGNAL}"}},
            {{"do": "wait", "seconds": 60}}, {{"do": "rename_ship", "name": "Old Name"}}]"#
    );
    let (mut game, _) = game_at_rest();
    (game.tribe, game.called) = (Some(vec!["Mate"]), vec![("Mate", "Barge")]);
    game.players = vec![("Mate", add(game.position, [2_000.0, 0.0, 0.0]), [0.0; 3])];
    // The other one's cast takes both away into weak sunlight while this one waits.
    game.later = vec![(80.0, |game| {
        assert_eq!(game.names.last().map(|(_, name)| name.as_str()), Some(SIGNAL));
        (game.position[2], game.players[0].1[2]) = (5.0e10, 5.0e10);
        (game.landed_s, game.sun_k, game.sunny_k) = (game.time_s, 100.0, 120.0);
    })];
    let (_, log) = watch_game(&mut game, "passenger", 150, Some(&mission)).await;
    assert_eq!(named(&log, "mission_done").len(), 1, "{:?}", named(&log, "goal_error"));
    let gap_m = norm(sub(game.position, game.players[0].1));
    assert!((20.0..60.0).contains(&gap_m), "{gap_m:.0} m away");
    let [(there_s, signal), (over_s, old)] = game.names.as_slice() else { panic!("{:?}", game.names) };
    assert_eq!((signal.as_str(), old.as_str()), (SIGNAL, "Old Name"));
    assert!((60.0..64.0).contains(&(over_s - there_s)), "from {there_s:.0} to {over_s:.0} s");
    assert_eq!((game.engaged.len(), game.casts.len()), (0, 0));
}

#[tokio::test(start_paused = true)]
async fn a_mission_keeps_out_of_an_avoid_zone_the_overlay_names_while_the_daemon_runs() {
    const DEN: &str = "[[avoid_zones]]\nname = \"Den\"\nposition = [900000.0, 0.0, 0.0]\nradius_m = 5000.0\n";
    let here = [500_000.0, 0.0, 0.0];
    for (step, how) in [("flight", r#""do": "flight", "to": "point""#), ("cast", r#""do": "cast""#)] {
        for (written, goes) in [(DEN, false), ("avoid_pilots = []\n\n", true)] {
            let beside = temp_dir("den");
            let overlay = beside.join("overlay.toml");
            std::fs::write(&overlay, "avoid_pilots = []\n").unwrap();
            let mut game = LeapGame::new(here, [0.0; 3], 0.0);
            let path = overlay.clone();
            game.then = Some((2.0, Box::new(move || std::fs::write(path, written).unwrap())));
            let mission = format!(
                r#"[{{"do": "wait", "seconds": 4}}, {{{how}, "point": [900000.0, 0.0, 0.0]}}]"#
            );
            let (_, log) = watch_game_with(&mut game, step, 130, Some(&mission), Some(overlay)).await;
            let _ = std::fs::remove_dir_all(&beside);
            assert_eq!(named(&log, "overlay_reloaded").len(), 1, "{step}");
            if goes {
                assert_eq!(named(&log, "mission_done").len(), 1, "{step}: {:?}", named(&log, "goal_error"));
            } else {
                let why = named(&log, "goal_failed")[0]["error"].to_string();
                assert!(why.contains("avoid zone"), "{step}: {why}");
                assert_eq!(game.position, here, "{step}");
            }
        }
    }
}

#[tokio::test(start_paused = true)]
async fn the_daemon_counts_a_catch_by_our_own_locus_as_arrival_and_ends_a_mission_at_a_strange_one() {
    let (here, home) = ([172.0e9, 0.0, 0.0], [82.0e9, 0.0, 0.0]);
    let mission = r#"[{"do": "cast", "point": [82e9, 0.0, 0.0], "refuel": false}]"#;
    for (tag, ours, ended) in [("our_locus", true, "mission_done"), ("trap", false, "goal_failed")] {
        let mut game = LeapGame::new(here, home, 0.0);
        game.locus = Some((home, ours));
        let (_, log) = watch_game(&mut game, tag, 20, Some(mission)).await;
        let ends = |name: &str| named(&log, name).len();
        assert_eq!((ends("mission_done"), ends("goal_failed")), (usize::from(ours), usize::from(!ours)));
        assert_eq!((ends("goal_error"), ends(ended)), (usize::from(!ours), 1), "{tag}");
        assert_eq!((game.casts.len(), game.flown_from.len()), (1, 0), "{tag}");
    }
}

#[tokio::test(start_paused = true)]
async fn the_daemon_casts_to_another_star_and_ends_the_mission_when_a_hull_stays_behind() {
    for (tag, distance_m, drifts_out, fails, lays, there, end) in [
        ("star", 15.0, false, None, 1, 4, "mission_done"),
        ("too_wide", 44.0, false, None, 0, 0, "goal_failed"),
        ("left_behind", 15.0, true, None, 1, 4, "goal_failed"),
        ("nowhere", 15.0, false, Some("nowhere"), 2, 0, "goal_failed"),
    ] {
        let mut game = LeapGame::new([2.0e12, 0.0, 0.0], [0.0; 3], 0.0);
        (game.laid.torches, game.laid.hulls, game.laid.fails) = (6, vec![("Barge", distance_m)], fails);
        if drifts_out {
            game.later = vec![(5.0, |game| game.laid.hulls[0].1 = 44.0)];
        }
        let dir = temp_dir(tag);
        put_on_stack(&dir, r#"[{"do": "laid_cast", "system": "SYS-B", "along": ["Barge"]}]"#);
        let (_, log) = Box::pin(watch_session(&mut game, &dir, 20, None)).await.unwrap();
        let atlas = ghost_world::atlas::Atlas::load(&dir.join("atlas.json")).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let count = |name: &str| named(&log, name).len();
        assert_eq!((count("mission_done") + count("goal_failed"), count(end)), (1, 1), "{tag}");
        assert_eq!((game.laid.laid.len(), game.jump_stage()), (lays, there), "{tag}");
        assert_eq!(atlas.shortest_gate_route(30_000_001, 30_000_002), None, "a cast is no gate");
        assert_eq!(count("gate_jump"), 0);
        let landed = named(&log, "cast_completed");
        assert!(landed.iter().all(|cast| cast["dest_system_id"] == 30_000_002), "{landed:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn the_daemon_comes_home_from_beyond_a_systems_edge_though_a_cast_misses() {
    for (tag, misses) in [("home", 0), ("home_at_last", 1)] {
        let mut game = LeapGame::new([2.0e12, 0.0, 0.0], [0.0; 3], 0.0);
        (game.laid.torches, game.laid.scatter_m, game.laid.misses) = (9, 9.9e9, misses);
        let dir = temp_dir(tag);
        put_on_stack(&dir, r#"[
            {"do": "laid_cast", "point": [1.0e14, 0, 0]},
            {"do": "laid_cast", "system": "30000002", "size_ls": 50000}
        ]"#);
        let (_, log) = Box::pin(watch_session(&mut game, &dir, 40, None)).await.unwrap();
        let atlas = ghost_world::atlas::Atlas::load(&dir.join("atlas.json")).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let errors = named(&log, "goal_error");
        assert_eq!((named(&log, "mission_done").len(), errors.len()), (1, misses), "{tag}: {errors:?}");
        assert_eq!((game.system_id(), game.laid.laid.len()), (30_000_002, 2 + misses), "{tag}");
        assert_eq!(atlas.shortest_gate_route(30_000_001, 30_000_002), None, "a cast is no gate");
        let between = game.laid.laid.windows(2).map(|lays| lays[1].0 - lays[0].0);
        let slowest_s = between.fold(0.0, f64::max);
        assert!(slowest_s < 42.0, "{tag}: {slowest_s:.1} s from one lay to the next");
    }
}

#[tokio::test(start_paused = true)]
async fn harmless_feral_hits_stay_on_travel_and_at_rest_while_players_and_unlisted_hits_escape() {
    const HERE: Vec3 = [600_000.0, 0.0, 0.0];
    let feral = |game: &mut LeapGame| {
        game.raiders = vec![("Frail Mycena", add(HERE, [0.0, 30_000.0, 0.0]), [0.0; 3])];
        game.hits = vec![(5.0, 34.9)];
    };

    // 1. Travel taking a 34.9 HP hit from a harmless feral stays and finishes even after the feral leaves view.
    let mut game = LeapGame::new(HERE, [500_000.0, 0.0, 0.0], 0.0);
    game.fit_cast_gear();
    (game.sun_k, game.sunny_k) = (100.0, 100.0);
    feral(&mut game);
    game.later = vec![(8.0, |game| game.raiders.clear())];
    let flight = json!([{"do": "flight", "to": "point", "point": add(HERE, [5_000.0, 0.0, 0.0]), "gap": 100}]).to_string();
    let (_, log) = watch_game(&mut game, "travel_harmless_feral", 90, Some(&flight)).await;
    assert!(escapes(&log).is_empty(), "travel escaped: {:?}", escapes(&log));
    assert_eq!(named(&log, "mission_done").len(), 1, "{:?}", named(&log, "goal_error"));

    // 2. At rest taking a 34.9 HP hit from a harmless feral stays with zero escapes.
    let mut game = LeapGame::new(HERE, [500_000.0, 0.0, 0.0], 0.0);
    game.fit_cast_gear();
    (game.sun_k, game.sunny_k) = (100.0, 100.0);
    feral(&mut game);
    let (_, log) = watch_game(&mut game, "rest_harmless_feral", 40, None).await;
    assert!(escapes(&log).is_empty(), "rest escaped: {:?}", escapes(&log));

    // 3. At rest beside a harmless feral, a non-friend player lock or hit still forces an escape.
    for (tag, action) in [
        ("rest_player_lock", (|game: &mut LeapGame| game.attackers = vec!["Stranger"]) as Change),
        (
            "rest_player_hit",
            (|game: &mut LeapGame| {
                game.ship.hull_damage += 26.0;
                game.tell_of_hit("26 from Stranger [TAG] - Cutting Laser - Hits");
            }) as Change,
        ),
    ] {
        let mut game = LeapGame::new(HERE, [500_000.0, 0.0, 0.0], 0.0);
        game.fit_cast_gear();
        (game.sun_k, game.sunny_k) = (100.0, 100.0);
        feral(&mut game);
        game.players = vec![("Stranger", add(HERE, [0.0, 80_000.0, 0.0]), [0.0; 3])];
        game.later = vec![(8.0, action)];
        let (_, log) = watch_game(&mut game, tag, 40, None).await;
        assert_eq!(escapes(&log).len(), 1, "{tag}: expected escape, got {:?}", escapes(&log));
    }

    // 4. After casting to empty space (raider seen only before landing), an unlisted hit still forces an escape.
    let mut game = LeapGame::new(HERE, [500_000.0, 0.0, 0.0], 0.0);
    game.fit_cast_gear();
    (game.sun_k, game.sunny_k) = (100.0, 100.0);
    game.raiders = vec![("Frail Mycena", add(HERE, [0.0, 30_000.0, 0.0]), [0.0; 3])];
    game.later = vec![
        (2.0, |game| {
            game.raiders.clear();
            game.landed_s = game.time_s;
        }),
    ];
    game.hits = vec![(10.0, 34.9)];
    let (_, log) = watch_game(&mut game, "post_cast_unlisted_hit", 60, None).await;
    assert_eq!(escapes(&log).len(), 1, "expected escape on unlisted post-cast hit: {:?}", escapes(&log));

    // 5. After a Stargate jump or a >250 km displacement away from a raider, an unlisted hit forces an escape.
    for (tag, move_away) in [
        (
            "post_jump_unlisted_hit",
            (|game: &mut LeapGame| {
                game.raiders.clear();
                game.ship.solar_system_id += 1;
            }) as Change,
        ),
        (
            "post_long_leap_unlisted_hit",
            (|game: &mut LeapGame| {
                game.raiders.clear();
                game.position = add(game.position, [400_000.0, 0.0, 0.0]);
            }) as Change,
        ),
    ] {
        let mut game = LeapGame::new(HERE, [500_000.0, 0.0, 0.0], 0.0);
        game.fit_cast_gear();
        (game.sun_k, game.sunny_k) = (100.0, 100.0);
        game.raiders = vec![("Frail Mycena", add(HERE, [0.0, 30_000.0, 0.0]), [0.0; 3])];
        game.later = vec![(2.0, move_away)];
        game.hits = vec![(10.0, 34.9)];
        let (_, log) = watch_game(&mut game, tag, 60, None).await;
        assert_eq!(escapes(&log).len(), 1, "{tag}: expected escape, got {:?}", escapes(&log));
    }
}

#[tokio::test(start_paused = true)]
async fn a_hot_ship_near_shade_with_rock_in_the_way_flies_sublight_and_settles_without_leap_ping_pong() {
    // Reproduce hot sunlit ship ~2.9 km from binary-star cooling shade (178.2 K behind a 200 m rock,
    // 457.8 K in direct sun) with the rock directly between the ship and its shade point.
    // Previously, dist >= 2,500 m engaged a short Leap (go_around=false) straight into the rock,
    // aborting with leap_ends_elsewhere and ping-ponging across the 2.5 km boundary.
    let ship_pos = [497_300.0, 0.0, 0.0];
    let rock_pos = [500_000.0, 0.0, 0.0];
    let mut game = LeapGame::new(ship_pos, [500_000.0, 0.0, 9e4], 0.0);
    (game.rock, game.rock_hull) = (Some((rock_pos, 200.0)), None);
    (game.sun_k, game.sunny_k, game.shade_k) = (520.0, 505.0, 178.2);
    game.ship.internal_k = 200.0;
    let (_, log) = watch_game(&mut game, "hot_near_shade_sublight", 90, None).await;
    assert_eq!(escapes(&log).len(), 1, "expected one clean shade escape, got {:?}", escapes(&log));
    assert!(game.engaged.is_empty(), "short pure shade escape must stay sublight (0 Leaps), engaged: {:?}", game.engaged);
    assert!(named(&log, "leap_ends_elsewhere").is_empty(), "must not trigger blocked Leap: {:?}", named(&log, "leap_ends_elsewhere"));
    assert!(game.shaded(), "ship must end stopped in shade, ended at {:?}", game.position);
    assert!(norm(game.velocity) < 1.0, "ship must come to rest in shade, vel={:?}", game.velocity);
    let modes: Vec<_> = named(&log, "mode").iter().map(|m| m["to"].clone()).collect();
    assert_eq!(modes.last(), Some(&json!("Rest")), "escape must resolve once cooled in shade: {modes:?}");

    // Also verify > 6 km blocked-Leap backoff: if a long shade Leap hits an obstacle in front of the
    // rock, Escape backs off Leaps for 60 s and completes the approach sublight instead of looping.
    let far_ship = [492_000.0, 0.0, 0.0];
    let mut far = LeapGame::new(far_ship, [500_000.0, 0.0, 9e4], 0.0);
    (far.rock, far.rock_hull) = (Some((rock_pos, 200.0)), None);
    (far.sun_k, far.sunny_k, far.shade_k) = (520.0, 505.0, 178.2);
    far.ship.internal_k = 200.0;
    let (_, far_log) = watch_game(&mut far, "hot_far_shade_blocked_leap_backoff", 180, None).await;
    if far.engaged.len() >= 2 {
        assert!(
            far.engaged[1].0 - far.engaged[0].0 >= 60.0,
            "must back off Leap for 60 s after blocked shade Leap, got {:?}",
            far.engaged
        );
    }
    assert!(far.shaded(), "ship must still settle in shade sublight after blocked Leap, ended at {:?}", far.position);
    assert!(norm(far.velocity) < 1.0, "ship must rest in shade, vel={:?}", far.velocity);
    let far_modes: Vec<_> = named(&far_log, "mode").iter().map(|m| m["to"].clone()).collect();
    assert_eq!(far_modes.last(), Some(&json!("Rest")), "far escape must resolve in shade: {far_modes:?}");
}

#[tokio::test(start_paused = true)]
async fn a_ship_held_in_the_sun_near_shades_reaches_shade_at_rest_without_injury() {
    use ghost_world::atlas::AtlasShade;
    use gmind_testgame::Sunlight;

    const STAR_AWAY_M: f64 = 1.5e10;
    let start = [STAR_AWAY_M, 0.0, 0.0];
    let goal = add(start, [0.0, 3_800.0, 0.0]);
    let wait = || Some(json!([{"do": "wait", "seconds": 1200}]));

    struct HeldInSunCase {
        name: &'static str,
        wall: fn(Vec3, Vec3) -> bool,
        from_m: f64,
        inside_k: f64,
        steps: Option<Value>,
        released_s: Option<f64>,
    }

    let cases = [
        HeldInSunCase {
            name: "free way",
            wall: |_, _| false,
            from_m: 0.0,
            inside_k: 10.0,
            steps: None,
            released_s: None,
        },
        HeldInSunCase {
            name: "held 0.8 km before the shade",
            wall: |_, to| to[1] > 2_700.0,
            from_m: 0.0,
            inside_k: 10.0,
            steps: None,
            released_s: None,
        },
        // (no Leap is so short, and one would have to see the wall, which no look shows here)
        HeldInSunCase {
            name: "held 1.95 km before the shade",
            wall: |_, to| to[1] > 1_850.0,
            from_m: 0.0,
            inside_k: 10.0,
            steps: None,
            released_s: None,
        },
        HeldInSunCase {
            name: "rests in the sun 2.7 km from one shade and 1.1 km from the other",
            wall: |_, _| false,
            from_m: 2_700.0,
            inside_k: 480.0,
            steps: wait(),
            released_s: None,
        },
        HeldInSunCase {
            name: "same, the near shade behind a wall",
            wall: |_, to| to[1] > 2_750.0,
            from_m: 2_700.0,
            inside_k: 480.0,
            steps: wait(),
            released_s: None,
        },
        HeldInSunCase {
            name: "same with slow 0.25 s release delay",
            wall: |_, to| to[1] > 2_750.0,
            from_m: 2_700.0,
            inside_k: 480.0,
            steps: wait(),
            released_s: Some(0.25),
        },
    ];

    for HeldInSunCase { name, wall, from_m, inside_k, steps, released_s } in cases {
        let dir = temp_dir(&format!("held_{}", name.replace(|c: char| !c.is_alphanumeric(), "_")));
        let mut sunlight = Sunlight::of(681.0, start, 10.0);
        sunlight.shades = vec![(start, 300.0), (goal, 300.0)];
        let mut atlas = ghost_world::Atlas::default();
        let system = atlas.system_mut(SYS_A);
        system.record_stars(&[[0.0; 3]], 1_000);
        system.frostline_m = Some(sunlight.frostline_m);
        system.shades = [start, goal]
            .iter()
            .enumerate()
            .map(|(i, &point)| AtlasShade {
                point,
                occluder_ball_id: format!("rock-{i}"),
                occluder_type_name: "Asteroid".into(),
                external_k: 2.7,
                verified_ms: 1_000,
                notes: String::new(),
            })
            .collect();
        atlas.save(&dir.join("atlas.json")).unwrap();

        let mut game = LeapGame::new(add(start, [0.0, from_m, 0.0]), goal, 0.0);
        if let Some(rel) = released_s {
            game.release_reply_s = Some(rel);
        }
        sunlight.internal_k = inside_k;
        (game.ship.internal_k, game.sunlight) = (inside_k, Some(sunlight));
        game.may_wait_s = f64::INFINITY;
        (game.wall, game.wanders, game.goes_around) = (wall, true, true);
        put_on_stack(
            &dir,
            // (on the engines, as the walls hold only those)
            &steps
                .unwrap_or_else(|| json!([{"do": "flight", "to": "point", "point": goal, "gap": 150.0, "economy": 1.0}]))
                .to_string(),
        );
        let (_, log) = Box::pin(watch_session(&mut game, &dir, 1500, None)).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);

        let s = game.sunlight.as_ref().unwrap();
        let modes: Vec<String> = named(&log, "mode")
            .iter()
            .filter_map(|m| m["to"].as_str().map(str::to_owned))
            .collect();
        assert_eq!(
            s.injuries, 0.0,
            "{name}: expected 0 injuries, got {:.1} (peak {:.0} K, in_shade={}, pos={:?}, modes={modes:?})",
            s.injuries, s.peak_k, s.shaded(game.position), game.position
        );
        assert!(
            s.shaded(game.position),
            "{name}: must end in shade, ended at {:?} (peak {:.0} K, modes={modes:?})",
            game.position, s.peak_k
        );
        assert!(
            norm(game.velocity) < 5.0,
            "{name}: must end at rest in shade, speed={:.1} m/s",
            norm(game.velocity)
        );
        assert_eq!(
            modes.last().map(String::as_str),
            Some("Rest"),
            "{name}: must settle in Rest mode, got {modes:?}"
        );
    }
}

#[cfg(unix)]
#[tokio::test(start_paused = true)]
async fn sublight_shade_escape_inside_enclosing_structure_uses_detour_hook_and_blacklists_shut() {
    use crate::exec::nav::WaypointDetourHook;

    // Hot sublight-only ship inside an enclosing structure (gap=0, parts>20) with two verified
    // atlas shade points: shade_shut (blocked by interior wall -> hook returns Shut) and
    // shade_open (reachable around a girder via 2-waypoint RockPath -> ship reaches shade).
    let start = [500_000.0, 0.0, 0.0];
    let shade_shut = [503_000.0, 0.0, 0.0];
    let bend = [500_000.0, 1_500.0, 0.0];
    let shade_open = [500_000.0, 3_500.0, 0.0];

    let mut game = LeapGame::new(start, [500_000.0, 0.0, 9e4], 0.0);
    // Tiny distant rock keeps LeapGame::shaded() active without offering a visible shade candidate.
    (game.rock, game.rock_hull) = (Some(([500_000.0, 0.0, 90_000.0], 1.0)), None);
    // Sublight-only ship (no Leap fitted) inside an enclosing structure.
    game.strip();
    game.most_leaps = 0;
    (game.sun_k, game.sunny_k, game.shade_k) = (660.0, 660.0, 2.7);
    game.ship.internal_k = 460.0;
    // "hidden" occluder casts real shade at shade_open without appearing in list_objects,
    // matching Creche II where shade comes from verified atlas_shades.
    game.others = vec![("hidden", [499_850.0, 3_500.0, 0.0], 200.0)];
    game.mock.set_default(
        "list_collision_objects",
        json!({
            "objects": [{
                "ball_id": "struct-enclosing-1",
                "type_name": "Test Enclosing Hull",
                "gap": 0.0,
                "boxes": 30,
                "pieces": 30,
                "triangles": 400,
            }]
        }),
    );
    game.mock.set_default(
        "get_collision_shapes",
        json!({
            "objects": [{
                "ball_id": "struct-enclosing-1",
                "boxes": [[[0.0, 0.0, 0.0], [10.0, 10.0, 10.0]]],
                "spheres": [],
                "faces": [],
            }]
        }),
    );

    let (dir, mut cfg) = in_folder("enclosing_shade_detour");
    let mut atlas = Atlas::default();
    for pt in [shade_shut, shade_open] {
        let shade = serde_json::from_value(json!({
            "point": pt,
            "external_k": 2.7,
            "verified_ms": 1,
        }))
        .unwrap();
        atlas.system_mut(game.system_id()).record_verified_shade(shade);
    }
    atlas.save(&dir.join("atlas.json")).unwrap();

    // Indoors, escape_shade_uses_leap is false so way_into_shade aims straight at shade_shut
    // (503,000) rather than adding a 2 km Leap standoff. Hook returns Shut for shade_shut and a
    // 2-waypoint RockPath for shade_open.
    let hook_script = format!(
        r#"line=$(cat); case "$line" in *'"to":[503000.0,'*|*'"to":[505000.0,'*) echo '{{"kind":"shut","reason":"interior wall"}}';; *) echo '{{"kind":"rock_path","waypoints":[[{},{},{}],[{},{},{}]],"turn_radii_m":[5.0,0.0]}}';; esac"#,
        bend[0], bend[1], bend[2], shade_open[0], shade_open[1], shade_open[2]
    );
    let hook = WaypointDetourHook::from_command(
        vec!["sh".into(), "-c".into(), hook_script],
        Duration::from_secs(5),
    );

    cfg.tick_interval = Duration::from_secs(1);
    cfg.max_ticks = 220;
    cfg.atlas_path = Some(dir.join("atlas.json"));
    cfg.detour_hook = Some(hook.clone());

    let log_path = dir.join("watch.ndjson");
    let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-daemon").unwrap();
    let signals = Arc::clone(&game.signals);
    game.mock.set_holds_lease(false);
    let heartbeat = LeaseHeartbeat::new();
    let options = RunOptions {
        allow_raw_call: true,
        log: Some(sink.clone()),
        detour_hook: Some(hook),
        ..RunOptions::by(LocalOverlay::default())
    };
    let _ = game
        .share(async |link| {
            let mut client = LoggingClient::new(link, sink.clone());
            Box::pin(run_arbiter_daemon_session(
                &mut client,
                &cfg,
                &options,
                0,
                signals,
                heartbeat,
            ))
            .await
        })
        .await;
    sink.flush();
    let log = decisions(&log_path);

    let no_shades = named(&log, "no_shade");
    assert!(
        !no_shades.is_empty(),
        "blocked shade_shut must be blacklisted via no_shade on DetourReply::Shut; log={log:?}"
    );
    assert!(
        no_shades.iter().all(|shade| shade["end"].as_str().is_some_and(|end| end.contains("interior wall"))),
        "a way that first leads away from the shade is no stall: {no_shades:?}"
    );
    let routes = named(&log, "escape_route");
    assert_eq!(routes.len(), 1, "one way leads to shade_open: {routes:?}");
    let turned_at = game.flown_from[1].1;
    assert!(norm(sub(turned_at, bend)) <= 5.0, "turned at {turned_at:?}, and the hook allows 5 m");
    assert!(
        game.shaded(),
        "ship must reach shade_open via detour_hook waypoints, ended at {:?}",
        game.position
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn the_log_tells_why_a_flight_on_a_planned_way_into_shade_failed() {
    let (dir, config) = in_folder("refused_leg");
    let log_path = dir.join("watch.ndjson");
    let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-daemon").unwrap();
    let mut game = game_in_sunlight(150.0);
    let leg = Turn { point: add(game.position, [0.0, 1_500.0, 0.0]), near_m: 5.0 };
    let mut session = begin(&mut game, &config, &LocalOverlay::default()).await;
    session.options.log = Some(sink.clone());
    let mut world = session.observe().await.unwrap().unwrap().world;
    world.snap.external_k = 400.0;
    let cases: [(&'static [&'static str], usize); 2] = [(&[], 0), (&["fly_to"], 1)];
    for (refuses, lines) in cases {
        session.client.refuses = refuses;
        session.escape_route = Some(EscapeRoute { target: leg.point, waypoints: [leg].into(), current: None, replans: 0 });
        session.advance_escape_route(&world).await;
        assert_eq!(session.escape_route.as_ref().unwrap().current.is_none(), lines > 0, "{refuses:?}");
        sink.flush();
        let failed = named(&decisions(&log_path), "order_failed");
        assert_eq!(failed.len(), lines, "{refuses:?}: {failed:?}");
        for order in failed {
            assert_eq!((&order["goal_id"], &order["command"]), (&json!("P0:safety"), &json!("fly_to_point")), "{order}");
            assert!(order["error"].as_str().unwrap().contains("Breaker tripped"), "{order}");
            assert!(order["seconds"].is_number(), "{order}");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn boosterless_leap_and_enclosing_structure_do_not_loop_company_leap_escape() {
    let here = [500_000.0, 0.0, 0.0];
    let mission = r#"[{"do": "call", "command": "stop"}]"#;

    // 1. Ship has an online Leap but NO Leap Booster (`reason: "no_booster"`), with 3 nearby
    //    neutral players: must not enter a looping Company Leap escape and must let the mission run.
    let mut no_booster = LeapGame::new(here, [500_000.0, 0.0, 60_000.0], 200.0);
    no_booster.players = vec![
        ("Stranger A", [500_000.0, 12_000.0, 0.0], [0.0; 3]),
        ("Stranger B", [500_000.0, 14_000.0, 0.0], [0.0; 3]),
        ("Stranger C", [500_000.0, 16_000.0, 0.0], [0.0; 3]),
    ];
    no_booster.mock.set_default(
        "list_modules",
        json!({"modules": [
            {"module_id": 102, "type_name": "Leap", "online": true},
            {"module_id": 105, "type_name": "Thruster", "online": true}
        ]}),
    );
    no_booster.mock.set_default(
        "list_abilities",
        json!({"ship_powered": true, "modules": [
            {"module_id": 102, "name": "Leap", "online": true, "abilities": [
                {"ability": "activate_effect", "usable": false, "reason": "no_booster"}
            ]}
        ]}),
    );
    let (_, log1) = watch_game(&mut no_booster, "boosterless_leap_company", 30, Some(mission)).await;
    assert_eq!(named(&log1, "mission_done").len(), 1, "boosterless Leap must not block mission: {log1:?}");
    assert!(named(&log1, "leap_activate_error").is_empty(), "must never try activating boosterless Leap");
    assert!(no_booster.engaged.is_empty(), "must not engage Leap without boosters");

    // 2. Ship WITH online Leap + 2 Leap Twin Boosters physically inside an enclosing structure
    //    (gap=0, parts>20, e.g. a Creche) with 3 nearby neutral players: must stay stranded indoors
    //    and never fire a 60 km Company Leap into the structure walls.
    let mut indoors = LeapGame::new(here, [500_000.0, 0.0, 60_000.0], 200.0);
    indoors.players = vec![
        ("Stranger A", [500_000.0, 12_000.0, 0.0], [0.0; 3]),
        ("Stranger B", [500_000.0, 14_000.0, 0.0], [0.0; 3]),
        ("Stranger C", [500_000.0, 16_000.0, 0.0], [0.0; 3]),
    ];
    indoors.mock.set_default(
        "list_collision_objects",
        json!({
            "objects": [{
                "ball_id": "struct-creche-99",
                "type_name": "Test Enclosing Hull",
                "gap": 0.0,
                "boxes": 30,
                "pieces": 30,
                "triangles": 400,
            }]
        }),
    );
    let (_, log2) = watch_game(&mut indoors, "enclosing_structure_no_company_leap", 30, Some(mission)).await;
    assert_eq!(named(&log2, "mission_done").len(), 1, "ship inside enclosing structure must not block mission with Company escape: {log2:?}");
    assert!(indoors.engaged.is_empty(), "ship inside enclosing structure must never fire a Company Leap into walls");
}

fn sun_without_shade(sunny_k: f64) -> LeapGame {
    let mut game = game_in_sunlight(777.0);
    (game.rock, game.sunny_k) = (Some(([501_505.0, 0.0, 9e9], 325.0)), sunny_k);
    game
}

#[tokio::test(start_paused = true)]
async fn heat_escape_with_raised_shield_lowers_shield_before_salves_and_casts_away() {
    // Ship in 1,247 K sunlight at 650 K internal (below 800 K cast limit) with Shield::up(),
    // Thermal Salves aboard, Cast gear fitted, and NO hostile players/raiders:
    // lowering the shield must be the first P0 act (before wrapping Salves), followed by EscapeCast.
    let mut game = sun_without_shade(650.0);
    game.sun_k = 1_247.0;
    game.shield = Some(Shield::up());
    game.fit_cast_gear();
    game.mock.set_default(
        "list_cargo",
        json!({"items": [{"item_id": 77, "type_name": "Thermal Salve", "quantity": 5.0}]}),
    );
    let (_, log) = watch_game(&mut game, "heat_shield_drop_first", 60, None).await;
    let arbiter_orders: Vec<(String, String)> = named(&log, "arbiter")
        .iter()
        .map(|p| {
            (
                p["goal_id"].as_str().unwrap_or("").to_owned(),
                p["reason"].as_str().unwrap_or("").to_owned(),
            )
        })
        .collect();
    let drop_idx = arbiter_orders
        .iter()
        .position(|(g, r)| g == "P0:safety" && r.contains("lower Displacement Shield"))
        .unwrap_or_else(|| panic!("expected P0:safety to lower shield for heat escape: {arbiter_orders:?}"));
    if let Some(salve_idx) = arbiter_orders
        .iter()
        .position(|(g, r)| g == "P0:safety" && r.contains("Thermal Salve"))
    {
        assert!(
            drop_idx < salve_idx,
            "lowering shield must come BEFORE Thermal Salves while below 800 K cast limit: {arbiter_orders:?}"
        );
    }
    assert!(
        !game.casts.is_empty(),
        "after lowering shield below 800 K, ship must EscapeCast out of 1,247 K sun: {arbiter_orders:?}"
    );
}

#[tokio::test(start_paused = true)]
async fn above_cast_limit_heat_escape_wraps_salves_without_blocking_craft_or_helpful_steps() {
    // Ship at 1,050 K internal (above 800 K cast limit) in 1,247 K open sunlight with no shade:
    // EscapeMode wraps Thermal Salves but must NOT block Thermal Salve crafting, jettison, or
    // short flights.
    let mut game = sun_without_shade(1_050.0);
    game.sun_k = 1_247.0;
    game.fit_cast_gear();
    game.mock.set_default(
        "list_cargo",
        json!({"items": [{"item_id": 77, "type_name": "Thermal Salve", "quantity": 5.0}]}),
    );
    game.mock.set_default(
        "list_industry",
        json!({"modules": [{"module_id": 91, "name": "Emergency Printer", "online": true, "job": null}]}),
    );
    game.mock.set_default(
        "list_recipes",
        json!({"recipes": [{"recipe_id": 42, "inputs_per_run": [], "outputs_per_run": []}]}),
    );
    game.mock.set_default("start_job", json!({"started": true, "runs": 5}));
    game.mock.set_default("use_item", json!({"ok": true}));
    let nearby = add(game.position, [0.0, 500.0, 0.0]);
    let mission = json!([
        {"do": "craft", "module": "Emergency Printer", "recipe_id": 42, "runs": 5, "leave": true},
        {"do": "flight", "to": "point", "point": nearby}
    ])
    .to_string();
    let (_, log) = watch_game(&mut game, "hot_salves_only_allows_craft", 40, Some(&mission)).await;
    assert!(
        named(&log, "arbiter")
            .iter()
            .any(|p| p["reason"].as_str().is_some_and(|r| r.contains("Thermal Salve"))),
        "P0:safety must keep wrapping Thermal Salves above 800 K"
    );
    assert!(
        named(&log, "arbiter")
            .iter()
            .any(|p| p["reason"].as_str().is_some_and(|r| r.contains("start craft recipe 42"))),
        "above 800 K with no shade, Escape must not block crafting Thermal Salves: {:?}",
        named(&log, "arbiter")
    );
    assert_eq!(
        named(&log, "mission_done").len(),
        1,
        "both Thermal Salve craft and short flight must complete above 800 K while Salves wrap: {:?}",
        named(&log, "arbiter")
    );
}

#[tokio::test(start_paused = true)]
async fn orphaned_cast_on_reconnect_is_aborted_and_holds_steps_until_gone() {
    // 1. Daemon starts/reconnects while an unowned cast is charging (simulated directly in
    //    LeapGame via cast_plot + align + cast_commit before Session::begin): daemon must call
    //    cast_abort so the ship never teleports away and go_home completes cleanly at home.
    let (mut game, _) = game_at_rest();
    game.fit_cast_gear();
    let home = game.position;
    let far = add(home, [200_000_000.0, 0.0, 0.0]);
    game.call(
        "cast_plot",
        json!({"target_id": 0, "x": far[0], "y": far[1], "z": far[2], "distance": 200_000_000.0}),
    )
    .await
    .unwrap();
    game.pass(4.0).await;
    game.call("cast_commit", json!({})).await.unwrap();
    let status_before = game.call("get_cast_status", json!({})).await.unwrap();
    assert_eq!(status_before["charging"], true, "cast must be charging before reconnect: {status_before}");

    let mission = json!([{"do": "flight", "to": "home", "point": home, "shade": false}]).to_string();
    let (_, log) = watch_game(&mut game, "orphan_cast_abort_reconnect", 20, Some(&mission)).await;
    assert!(
        !named(&log, "orphan_cast_aborted").is_empty(),
        "reconnect must abort an unowned charging cast: {:?}",
        named(&log, "arbiter")
    );
    assert!(
        norm(sub(game.position, home)) < 1.0,
        "aborted orphan cast must not carry ship away from home: ended {:?}",
        game.position
    );
    assert_eq!(
        named(&log, "mission_done").len(),
        1,
        "after unowned cast is confirmed aborted, go_home must complete cleanly"
    );

    // 2. When the unowned cast is already past charge (in formation/transit, where cast_abort
    //    is refused by the game), the daemon holds off starting go_home until the cast lands;
    //    then go_home sees the ship is no longer at home and flies/casts it back instead of
    //    falsely reporting already_home.
    let (mut transit, _) = game_at_rest();
    transit.fit_cast_gear();
    let home2 = transit.position;
    let far2 = add(home2, [200_000_000.0, 0.0, 0.0]);
    transit
        .call(
            "cast_plot",
            json!({"target_id": 0, "x": far2[0], "y": far2[1], "z": far2[2], "distance": 200_000_000.0}),
        )
        .await
        .unwrap();
    transit.pass(4.0).await;
    let committed = transit.call("cast_commit", json!({})).await.unwrap();
    let charge_s = committed["charge_s"].as_f64().unwrap_or(8.0);
    transit.pass(charge_s + 0.5).await;
    let st_transit = transit.call("get_cast_status", json!({})).await.unwrap();
    assert!(
        matches!(st_transit["phase"]["name"].as_str(), Some("formation" | "transit")),
        "expected formation/transit phase before reconnect: {st_transit}"
    );
    let mission2 = json!([{"do": "flight", "to": "home", "point": home2, "shade": false}]).to_string();
    let (_, log2) = watch_game(&mut transit, "orphan_cast_transit_wait", 45, Some(&mission2)).await;
    assert!(
        !named(&log2, "orphan_cast_aborted").is_empty(),
        "must detect and attempt abort on unowned in-flight cast"
    );
    let go_home_done = named(&log2, "go_home_completed");
    assert!(
        go_home_done.iter().all(|p| p["already_home"] != true),
        "go_home must never claim already_home while an unowned cast is carrying the ship away: {go_home_done:?}"
    );

    // 3. When the owner holds manual control (`owner_held == true` with `"flown_by_hand"` in
    //    persisted daemon_state.json), even with a queued goal in daemon_state.json, the daemon
    //    must never claim the writer lease or abort the human pilot's charging cast.
    let (mut manual, _) = game_at_rest();
    manual.fit_cast_gear();
    let home3 = manual.position;
    let far3 = add(home3, [200_000_000.0, 0.0, 0.0]);
    manual
        .call(
            "cast_plot",
            json!({"target_id": 0, "x": far3[0], "y": far3[1], "z": far3[2], "distance": 200_000_000.0}),
        )
        .await
        .unwrap();
    manual.pass(4.0).await;
    manual.call("cast_commit", json!({})).await.unwrap();
    let dir3 = temp_dir("orphan_cast_owner_held");
    let mut persisted = crate::arbiter::ArbiterState::default();
    persisted.set_owner_held("flown_by_hand");
    persisted.goals.push(crate::arbiter::ActiveGoal {
        execution_id: None,
        assignment_id: None,
        order_id: Some("remote-script-order".into()),
        script_id: Some("remote-script".into()),
        id: "remote-script-order".into(),
        priority: 2,
        mission_sha256: None,
        background: false,
        requires: crate::mission::Requirements::default(),
        parked_ok: std::collections::BTreeMap::new(),
        allowed_scopes: Vec::new(),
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
        pending_switch: None,
        allow_attack_player: false,
        cancelling: false,
        was_home: false,
        last_can_ball_id: None,
        merged_section_ids: Vec::new(),
        delivered_section_id: None,
        goal: crate::arbiter::GoalKind::Sequence {
            steps: vec![crate::arbiter::GoalKind::DelegatedStep {
                step: Box::new(crate::step::Step::Flight(crate::step::FlightTo::Home {
                    system_id: None,
                    system_name: None,
                    point: Some(home3),
                    refuel: false,
                    shade: false,
                })),
                completed: false,
                in_flight: false,
                recovered_in_flight: false,
                progress: Value::Null,
                next: None,
            }],
            cursor: 0,
        },
    });
    std::fs::write(
        dir3.join("daemon_state.json"),
        serde_json::to_string(&persisted).unwrap(),
    )
    .unwrap();
    let (_, log3) = Box::pin(watch_session(&mut manual, &dir3, 10, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir3);
    assert!(
        named(&log3, "orphan_cast_aborted").is_empty(),
        "owner_held ship must never abort the human pilot's charging cast: {log3:?}"
    );
    assert_eq!(manual.aborts, 0, "must not call cast_abort when owner_held");

    // 4. Persisted own_cast_active == true in daemon_state.json with an EMPTY goal stack:
    //    reconnect must still abort the daemon's own orphaned cast immediately without waiting
    //    for any new mission to arrive, and clear own_cast_active once gone.
    let (mut persisted_own, _) = game_at_rest();
    persisted_own.fit_cast_gear();
    let home4 = persisted_own.position;
    let far4 = add(home4, [200_000_000.0, 0.0, 0.0]);
    persisted_own
        .call(
            "cast_plot",
            json!({"target_id": 0, "x": far4[0], "y": far4[1], "z": far4[2], "distance": 200_000_000.0}),
        )
        .await
        .unwrap();
    persisted_own.pass(4.0).await;
    persisted_own.call("cast_commit", json!({})).await.unwrap();
    let dir4 = temp_dir("orphan_cast_persisted_own_empty_stack");
    let own_state = crate::arbiter::ArbiterState {
        own_cast_active: true,
        ..Default::default()
    };
    std::fs::write(
        dir4.join("daemon_state.json"),
        serde_json::to_string(&own_state).unwrap(),
    )
    .unwrap();
    let (_, log4) = Box::pin(watch_session(&mut persisted_own, &dir4, 10, None)).await.unwrap();
    let saved4 = crate::arbiter::ArbiterState::load(&dir4.join("daemon_state.json")).unwrap();
    let _ = std::fs::remove_dir_all(&dir4);
    assert!(
        !named(&log4, "orphan_cast_aborted").is_empty(),
        "persisted own_cast_active with empty stack must abort orphaned cast on reconnect: {log4:?}"
    );
    assert!(persisted_own.aborts >= 1, "expected cast_abort on persisted own_cast_active");
    assert!(
        !saved4.own_cast_active,
        "own_cast_active must clear after orphaned cast is aborted"
    );

    // 5. Control: empty goal stack and own_cast_active == false must NOT abort an un-noted cast.
    let (mut external_cast, _) = game_at_rest();
    external_cast.fit_cast_gear();
    let home5 = external_cast.position;
    let far5 = add(home5, [200_000_000.0, 0.0, 0.0]);
    external_cast
        .call(
            "cast_plot",
            json!({"target_id": 0, "x": far5[0], "y": far5[1], "z": far5[2], "distance": 200_000_000.0}),
        )
        .await
        .unwrap();
    external_cast.pass(4.0).await;
    external_cast.call("cast_commit", json!({})).await.unwrap();
    let dir5 = temp_dir("orphan_cast_unnoted_empty_stack");
    let (_, log5) = Box::pin(watch_session(&mut external_cast, &dir5, 10, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir5);
    assert!(
        named(&log5, "orphan_cast_aborted").is_empty(),
        "empty stack with own_cast_active == false must leave un-noted cast untouched: {log5:?}"
    );
    assert_eq!(external_cast.aborts, 0, "must not abort un-noted cast");
}

#[tokio::test(start_paused = true)]
async fn shielded_extreme_heat_drops_shield_prioritizes_escape_cast_over_salve_and_emits_loss_forecast() {
    // Replays a shielded star-heat arrival: 603.2 K internal, 1,246.6 K external, no shade in
    // reach, Displacement Shield already UP, Thermal Salves aboard, and a queued `shield up` on
    // the stack. Must drop shield immediately, emit loss_forecast (heat, temperature basis,
    // lower_shield_then_cast), prioritize EscapeCast ahead of Thermal Salve once unshielded,
    // cast to cold space, and emit the clearing loss_forecast (left_s: null).
    let mut game = game_in_sunlight(45.0);
    // Keep rock far outside shade-search reach so LeapGame reports sunlight (rock == None means shaded).
    game.rock = Some(([0.0, 10.0e9, 0.0], 325.0));
    game.sun_k = 1_246.6;
    game.sunny_k = 603.2;
    game.fit_cast_gear();
    game.shield = Some(crate::exec::leap_game::Shield::up());
    game.mock.set_default(
        "list_cargo",
        json!({"items": [{"item_id": 91, "type_name": "Thermal Salve", "quantity": 5.0}]}),
    );
    let queued = json!([{"do": "shield", "up": true}]).to_string();
    let (_, log) = watch_game(&mut game, "shield_heat_escape_and_forecast", 45, Some(&queued)).await;

    assert!(
        game.calls.get("deactivate_module").copied().unwrap_or(0) >= 1,
        "must lower Displacement Shield during heat escape even when queued mission has shield up; calls={:?} log={log:?}",
        game.calls
    );
    assert!(
        !game.casts.is_empty(),
        "must cast out to cold space as soon as the Displacement Shield finishes dropping"
    );
    assert_eq!(
        game.calls.get("use_item").copied().unwrap_or(0),
        0,
        "EscapeCast should run ahead of Thermal Salve below 800 K and skip salve once cast succeeds"
    );
    let forecasts = named(&log, "loss_forecast");
    assert!(
        forecasts.iter().any(|p| {
            p["cause"] == "heat"
                && p["basis"] == "temperature"
                && p["left_s"].as_f64().is_some_and(|s| s >= 0.0)
                && p["death_s"].as_f64().is_some_and(|s| s > 0.0)
                && p["escape"] == "lower_shield_then_cast"
        }),
        "expected initial heat loss_forecast while shielded: {forecasts:?}"
    );
    assert!(
        forecasts.iter().any(|p| p["cause"] == "heat" && p["left_s"].is_null() && p["escape"].is_null()),
        "expected clearing loss_forecast (left_s: null) after escaping to cold space: {forecasts:?}"
    );
}

#[tokio::test(start_paused = true)]
async fn position_based_star_heat_forecast_starts_escape_before_temperature_updates() {
    // Replays arriving beside a star (1.45e9 m from star at [0, 0, 0] with calibrated
    // frostline_m = 1e11 m -> 1,245.7 K by star_external_temp_k) while get_temperature still
    // reports 0 K (unavailable/lagged) and internal is cool (153 K). Must forecast from position
    // on tick 1, emit loss_forecast with basis="position", open Heat escape immediately, and cast out.
    let mut game = game_in_sunlight(45.0);
    game.rock = Some(([0.0, 10.0e9, 0.0], 325.0));
    game.position = [1.45e9, 0.0, 0.0];
    game.sun_k = 0.0;
    game.sunny_k = 153.0;
    game.fit_cast_gear();
    let dir = temp_dir("position_star_heat_forecast");
    let mut atlas = ghost_world::Atlas::default();
    let sys = atlas.system_mut(crate::exec::leap_game::SYS_A);
    sys.record_stars(&[[0.0, 0.0, 0.0]], 1_000);
    sys.frostline_m = Some(1.0e11);
    atlas.save(&dir.join("atlas.json")).unwrap();
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 25, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);

    let forecasts = named(&log, "loss_forecast");
    assert!(
        forecasts.iter().any(|p| {
            p["cause"] == "heat"
                && p["basis"] == "position"
                && p["left_s"].as_f64().is_some_and(|s| (30.0..=50.0).contains(&s))
                && p["death_s"].as_f64().is_some_and(|s| s > 0.0)
        }),
        "expected position-based loss_forecast from first reading: {forecasts:?}"
    );
    assert!(
        !game.casts.is_empty(),
        "must start escape cast immediately from position forecast before overheating"
    );
}

#[tokio::test(start_paused = true)]
async fn stale_position_after_system_change_does_not_trigger_false_star_heat_escape() {
    // Replays a mixed post-jump report where solar_system_id changes from SYS_A to SYS_B while
    // get_ship_state still carries SYS_A's position ([1.45e9, 0, 0]) for 3 s before reporting the
    // real SYS_B position ([1.0e12, 0, 0], cold outer space). SYS_B has frostline_m = 1e11 m so
    // [1.45e9, 0, 0] would read 1,246 K if not ignored until position updates in the new system.
    let (mut game, _) = game_at_rest();
    game.position = [1.45e9, 0.0, 0.0];
    game.fit_cast_gear();
    game.later = vec![
        (2.0, |g| {
            g.ship.solar_system_id = crate::exec::leap_game::SYS_B;
            // Position stays identical to SYS_A for 3 s (mixed report).
        }),
        (5.0, |g| {
            // Real SYS_B position arrives in cold outer space.
            g.position = [1.0e12, 0.0, 0.0];
        }),
    ];
    let dir = temp_dir("stale_pos_after_system_change");
    let mut atlas = ghost_world::Atlas::default();
    let sys_b = atlas.system_mut(crate::exec::leap_game::SYS_B);
    sys_b.record_stars(&[[0.0, 0.0, 0.0]], 1_000);
    sys_b.frostline_m = Some(1.0e11);
    atlas.save(&dir.join("atlas.json")).unwrap();
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 15, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);

    assert!(
        escapes(&log).is_empty(),
        "stale position from prior system must not trigger a false star-heat escape: {:?}",
        escapes(&log)
    );
    assert!(
        named(&log, "loss_forecast").is_empty(),
        "stale position from prior system must not emit a false loss_forecast: {:?}",
        named(&log, "loss_forecast")
    );
    assert!(
        game.casts.is_empty(),
        "stale position from prior system must not trigger an escape cast"
    );
}

#[tokio::test(start_paused = true)]
async fn override_escape_clears_escape_mode_and_pre_departure_heat_refuses_too_hot() {
    // 1. Stale post-respawn heat.triggered=true with armed=false and grace=0.0 is filtered until
    //    real grace >= 0.99 fills again.
    let mut stale = false;
    assert!(!ghost_world::thermal::filter_stale_heat_triggered(&mut stale, true, false, 0.0));
    assert!(stale);
    assert!(!ghost_world::thermal::filter_stale_heat_triggered(&mut stale, true, true, 0.4));
    assert!(ghost_world::thermal::filter_stale_heat_triggered(&mut stale, true, true, 0.99));
    assert!(!stale);

    // 2. Pre-departure multi-step heat check refuses an unshielded/no-salve/no-Leap 8.5 km
    //    sublight trip in 666 K sunlight before leaving shade, with actionable distance + salves.
    let refusal = crate::exec::route::evaluate_sublight_heat_exposure(
        8_500.0, 118.0, 666.0, 500.0, 0.0, false, false, 61.0, 0,
    )
    .expect("8.5 km sublight in 666 K without salves must refuse too_hot");
    let msg = refusal.format_error("creche exit sunlit leg");
    assert!(msg.contains("too_hot") && msg.contains("max safe sunlit leg") && msg.contains("Thermal Salve"), "{msg}");
    // With enough salves aboard, allowed.
    assert!(
        crate::exec::route::evaluate_sublight_heat_exposure(
            8_500.0, 118.0, 666.0, 500.0, 0.0, false, false, 61.0, refusal.needed_salves,
        )
        .is_none()
    );

    // 3. A mission with `override_escape: true` clears active EscapeMode, still wraps Thermal
    //    Salve while hot in sunlight, and completes even when hot in sunlight.
    let dir = temp_dir("override_escape_clears");
    let mission = json!({
        "format": 1,
        "override_escape": true,
        "steps": [{"do": "wait", "seconds": 1, "reason": "rescue_hold", "until": "timer_elapsed"}]
    });
    put_all_on_stack(&dir, &[("rescue", serde_json::to_string(&mission).unwrap())]);
    let mut game = sun_without_shade(505.0);
    game.sun_k = 666.0;
    game.mock.set_default(
        "list_cargo",
        json!({"items": [{"item_id": 9001, "type_name": "Thermal Salve", "quantity": 2.0}]}),
    );
    game.mock.set_default("use_item", json!({"ok": true}));
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 12, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        !named(&log, "mission_done").is_empty(),
        "override_escape rescue mission must run and complete even when hot in sunlight: {log:?}"
    );
    assert!(
        !named(&log, "salve").is_empty()
            || named(&log, "arbiter")
                .iter()
                .any(|p| p["reason"].as_str().is_some_and(|r| r.contains("Thermal Salve"))),
        "override_escape must still wrap Thermal Salve while hot in sunlight: {log:?}"
    );

    // 4. Shared LossForecastTracker between ExecContext and Session emits a clearing record
    //    (`left_s: null`) when a blocking step heats up and then returns to shade.
    let log_dir = temp_dir("shared_loss_forecast");
    let log_path = log_dir.join("watch.ndjson");
    let sink = crate::telemetry::LogSink::spawn(&log_path, "test").unwrap();
    let opts = RunOptions { log: Some(sink.clone()), ..RunOptions::default() };
    let mut hot_snap = crate::safety::snapshot_from_values(
        &json!({"in_space": true, "solar_system_id": 1, "position": [0.0, 0.0, 0.0], "speed": 0.0}),
        &json!({"external": 666.0, "internal": 505.0, "overheat_at": 500.0}),
        &json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
        &json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
        &json!({"ships": []}),
        &SafetyLimits::default(),
    );
    opts.loss_forecast.lock().unwrap().update_step_heat(&hot_snap, &opts);
    // Step finishes back in shade; Session clears through the exact same Arc<Mutex<LossForecastTracker>>.
    hot_snap.external_k = 2.7;
    hot_snap.internal_k = 200.0;
    let clear = opts
        .loss_forecast
        .lock()
        .unwrap()
        .update(None, tokio::time::Instant::now())
        .expect("shared tracker must emit clearing left_s=null record");
    opts.log_decision("loss_forecast", clear);
    sink.flush();
    let lf_records = named(&decisions(&log_path), "loss_forecast");
    let _ = std::fs::remove_dir_all(&log_dir);
    assert_eq!(lf_records.len(), 2, "expected alert + clearing record: {lf_records:?}");
    assert!(lf_records[0]["left_s"].is_number());
    assert!(lf_records[1]["left_s"].is_null());
}

#[tokio::test(start_paused = true)]
async fn shaded_creche_corridor_is_allowed_in_hot_system_with_known_sunlit_and_frostline() {
    // Inside a 2.7 K shaded Creche hall in a 666 K system (both known_sunlit_k and atlas
    // frostline_m predict 666 K outside), a 6 km sublight corridor flight must NOT be refused as
    // too_hot by Session::check_requirements or nav::fly_point.
    let mut atlas = ghost_world::Atlas::default();
    let sys = atlas.system_mut(1);
    sys.record_stars(&[[0.0, 0.0, 0.0]], 1_000);
    // At 1e9 m from star, frostline = 1.971e10 m -> 150 * sqrt(19.71) = ~666 K.
    sys.frostline_m = Some(1.971e10);
    let here = [1.0e9, 0.0, 0.0];
    let dest = [1.0e9 + 6_000.0, 0.0, 0.0];

    // 1. nav::fly_point allows a 6 km shaded corridor flight inside an enclosing Creche structure.
    let mut client = MockClient::new();
    client.set_default(
        "get_ship_state",
        json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 1, "position": here, "speed": 0.0, "max_speed": 61.0}),
    );
    client.set_default(
        "get_temperature",
        json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
    );
    client.set_default(
        "list_collision_objects",
        json!({"objects": [{"ball_id": "creche-1", "type_name": "Creche 01", "boxes": 120, "pieces": 800, "radius": 20000.0, "gap": 0.0}]}),
    );
    let opts = RunOptions { atlas: Some(atlas.clone()), ..RunOptions::default() };
    opts.note_sunlit_temp(1, Some(here), 666.0);
    let mut ctx = crate::exec::ExecContext::new(0.0, &opts);
    crate::exec::route::check_short_sunlit_flight_heat(&mut client, here, dest, "shaded corridor", &mut ctx)
        .await
        .expect("6 km shaded Creche corridor must not be refused as too_hot");

    // 2. Session::check_requirements allows a 6 km shaded Route inside an enclosing Creche.
    let (dir, config) = in_folder("shaded_creche_corridor");
    atlas.save(&dir.join("atlas.json")).unwrap();
    let mission = json!([{"do": "flight", "to": "point", "point": dest}]);
    put_all_on_stack(&dir, &[("corridor", serde_json::to_string(&mission).unwrap())]);
    let mut game = LeapGame::new(here, [1.0e9, 0.0, 9e4], 0.0);
    (game.sun_k, game.sunny_k, game.shade_k) = (666.0, 2.7, 2.7);
    game.ship.internal_k = 40.0;
    let sys_id = game.system_id();
    let overlay = LocalOverlay::default();
    let mut session = begin(&mut game, &config, &overlay).await;
    session.options.note_sunlit_temp(sys_id, Some(here), 666.0);
    let mut tick = session.observe().await.unwrap().expect("tick");
    tick.world.ws.indoors = true;
    session.check_requirements(&tick.world).await;
    assert!(
        session.state.goals.iter().any(|g| g.id == "corridor"),
        "shaded 6 km Creche corridor mission must survive Session::check_requirements"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn pending_raise_shield_persists_across_daemon_restart_and_raises_after_cooldown() {
    let (dir, config) = in_folder("persisted_raise_shield");
    let persisted = ArbiterState {
        raise_shield: Some("pending shield raise from prior-mission".to_owned()),
        ..Default::default()
    };
    std::fs::write(
        dir.join("daemon_state.json"),
        serde_json::to_string(&persisted).unwrap(),
    )
    .unwrap();

    let mut game = LeapGame::new([50_000.0, 0.0, 0.0], [100_000.0, 0.0, 0.0], 0.0);
    (game.sun_k, game.sunny_k, game.shade_k) = (200.0, 2.7, 2.7);
    game.shield = Some(crate::exec::leap_game::Shield::down());

    let overlay = LocalOverlay { shield_at_rest: false, ..LocalOverlay::default() };
    let mut session = begin(&mut game, &config, &overlay).await;
    assert_eq!(
        session.state.raise_shield.as_deref(),
        Some("pending shield raise from prior-mission"),
        "restart must reload persisted raise_shield from daemon_state.json"
    );
    let mut tick = session.observe().await.unwrap().expect("tick");
    session.watch_shield(&mut tick);
    let ordered_up = tick.orders.iter().any(|o| {
        matches!(
            &o.command,
            crate::arbiter::ShipCommand::ExecuteStep { step, .. }
                if matches!(**step, Step::Shield { up: true, .. })
        )
    });
    assert!(
        ordered_up,
        "restarted daemon must propose Step::Shield up: true from persisted raise_shield even with shield_at_rest=false"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn two_leg_pilot_order_leaving_shaded_creche_into_hot_sunlight_is_refused_pre_flight_by_trip_heat() {
    // Replays the two-leg pilot order leaving a shaded Creche into 666 K sunlight without a Leap
    // or Thermal Salves (1.2 km to mouth + 8.5 km exterior = 9.7 km total at 61 m/s -> ~159 s).
    let (dir, config) = in_folder("two_leg_pilot_creche_exit");
    let mut atlas = ghost_world::Atlas::default();
    let sys = atlas.system_mut(1);
    sys.record_stars(&[[0.0, 0.0, 0.0]], 1_000);
    sys.frostline_m = Some(1.971e10);
    atlas.save(&dir.join("atlas.json")).unwrap();

    let here = [1.0e9, 0.0, 0.0];
    let mouth = [1.0e9 + 1_200.0, 0.0, 0.0];
    let exterior = [1.0e9 + 9_700.0, 0.0, 0.0];
    let strict_mission = json!({
        "format": 1,
        "max_shell_injuries": 0.0,
        "steps": [
            {"do": "flight", "to": "point", "point": mouth},
            {"do": "flight", "to": "point", "point": exterior}
        ]
    });
    put_all_on_stack(&dir, &[("pilot-exit", serde_json::to_string(&strict_mission).unwrap())]);

    let mut game = LeapGame::new(here, [1.0e9, 0.0, 9e4], 0.0);
    (game.sun_k, game.sunny_k, game.shade_k) = (666.0, 2.7, 2.7);
    game.ship.internal_k = 118.0;
    game.cruise_mps = 61.0;
    game.leap_mps = 0.0;
    game.mock.set_default("list_modules", json!({"modules": []}));
    game.mock.set_default("list_abilities", json!({"ship_powered": true, "modules": []}));
    game.mock.set_default("list_cargo", json!({"items": []}));
    let sys_id = game.system_id();
    let overlay = LocalOverlay::default();
    let mut session = begin(&mut game, &config, &overlay).await;
    session.options.note_sunlit_temp(sys_id, Some(here), 666.0);
    let tick = session.observe().await.unwrap().expect("tick");
    session.check_requirements(&tick.world).await;
    assert!(
        !session.state.goals.iter().any(|g| g.id == "pilot-exit"),
        "two-leg sunlit exit order with max_shell_injuries=0 must be refused pre-flight by trip_heat before moving"
    );
    let err = session
        .state
        .failed_missions
        .iter()
        .find(|(k, _)| k.starts_with("pilot-exit:"))
        .map(|(_, v)| v.clone())
        .unwrap_or_default();
    assert!(err.contains("too_hot"), "expected too_hot refusal, got: {err}");
    let _ = std::fs::remove_dir_all(&dir);

    // Without a Shell injury limit, the same survivable two-leg exit is allowed while a fatal
    // starting Shell injury load (98/100) is still refused pre-flight.
    for (tag, shell_pts, expect_kept) in [("unbounded_survives", 0.0, true), ("unbounded_fatal", 98.0, false)] {
        let (dir2, config2) = in_folder(&format!("two_leg_pilot_creche_exit_{tag}"));
        atlas.save(&dir2.join("atlas.json")).unwrap();
        let unbounded_mission = json!([
            {"do": "flight", "to": "point", "point": mouth},
            {"do": "flight", "to": "point", "point": exterior}
        ]);
        put_all_on_stack(&dir2, &[("pilot-exit", serde_json::to_string(&unbounded_mission).unwrap())]);
        let mut game2 = LeapGame::new(here, [1.0e9, 0.0, 9e4], 0.0);
        (game2.sun_k, game2.sunny_k, game2.shade_k) = (666.0, 2.7, 2.7);
        game2.ship.internal_k = 118.0;
        game2.cruise_mps = 61.0;
        game2.leap_mps = 0.0;
        game2.mock.set_default("list_modules", json!({"modules": []}));
        game2.mock.set_default("list_abilities", json!({"ship_powered": true, "modules": []}));
        game2.mock.set_default("list_cargo", json!({"items": []}));
        game2.mock.set_default("get_shell_status", json!({"shell_points": shell_pts, "shell_cap": 100.0}));
        let mut session2 = begin(&mut game2, &config2, &overlay).await;
        session2.options.note_sunlit_temp(sys_id, Some(here), 666.0);
        let tick2 = session2.observe().await.unwrap().expect("tick");
        session2.check_requirements(&tick2.world).await;
        assert_eq!(
            session2.state.goals.iter().any(|g| g.id == "pilot-exit"),
            expect_kept,
            "{tag}: goals={:?} failed={:?}",
            session2.state.goals.len(),
            session2.state.failed_missions
        );
        let _ = std::fs::remove_dir_all(&dir2);
    }
}

#[test]
fn large_ship_thermal_tau_from_get_ship_stats_allows_sunlit_route_that_45s_refused() {
    // 130 s sunlit leg at 666 K from 75 K internal:
    // - Starter 45 s tau model exceeds SAFE_PEAK_GRACE (refused without salves).
    // - Large ship (~82.7 s tau from get_ship_stats) stays within SAFE_PEAK_GRACE (allowed).
    let dist_m = 130.0 * 60.0;
    let starter_refusal = crate::exec::route::evaluate_sublight_heat_exposure(
        dist_m, 75.0, 666.0, 500.0, 0.0, false, false, 60.0, 0,
    );
    assert!(starter_refusal.is_some(), "45 s starter model should refuse 130 s at 666 K");

    let stats = json!({
        "sections": [{
            "name": "Ship",
            "stats": [
                {"label": "Mass", "value": 8_800_000.0},
                {"label": "Specific Heat", "value": 2.5},
                {"label": "Heat conductance", "value": 266.0}
            ]
        }]
    });
    let prof = ghost_world::thermal::ShipThermalProfile::from_ship_stats_json(&stats).unwrap();
    let large_tm = ghost_world::thermal::ThermalModel::for_ship(
        Some(&prof),
        &ghost_world::thermal::ShipFuelBurns::default(),
        666.0,
    );
    assert!(large_tm.tau_heat_s > 80.0);
    let large_refusal = crate::exec::route::evaluate_sublight_heat_exposure_with_model(
        dist_m, 75.0, &large_tm, 500.0, 0.0, false, false, 60.0, 0,
    );
    assert!(
        large_refusal.is_none(),
        "large ship with ~83 s tau from get_ship_stats must allow 130 s leg at 666 K, got {large_refusal:?}"
    );
}

#[tokio::test(start_paused = true)]
async fn overheating_ship_casting_to_saved_home_shade_bookmark_is_allowed_by_check_requirements() {
    // Ship is already overheating/triggered in 666 K sunlight with 0 salves and casts to a saved
    // atlas shade bookmark in the same 666 K system (runs with options.is_fleeing == false, e.g.
    // coordinator escape or go_home). Must NOT be refused by trip_heat on sunk drain-tail injury.
    let (dir, config) = in_folder("overheated_cast_home_shade");
    let here = [1.0e9, 0.0, 0.0];
    let home_shade = [1.0e9, 0.0, 500_000.0];
    let mut atlas = ghost_world::Atlas::default();
    let sys = atlas.system_mut(1);
    sys.record_stars(&[[0.0, 0.0, 0.0]], 1_000);
    sys.frostline_m = Some(1.971e10);
    sys.record_verified_shade(ghost_world::AtlasShade {
        point: home_shade,
        occluder_ball_id: "home-rock".into(),
        occluder_type_name: "Asteroid".into(),
        external_k: 2.7,
        verified_ms: 1_000,
        notes: "home".into(),
    });
    atlas.save(&dir.join("atlas.json")).unwrap();

    let mission = json!([{"do": "cast", "point": home_shade}]);
    put_all_on_stack(&dir, &[("go-home-shade", serde_json::to_string(&mission).unwrap())]);

    let mut game = LeapGame::new(here, [1.0e9, 0.0, 9e4], 0.0);
    game.fit_cast_gear();
    (game.sun_k, game.sunny_k, game.shade_k) = (666.0, 666.0, 2.7);
    game.ship.internal_k = 540.0;
    game.mock.set_default("list_cargo", json!({"items": []}));
    game.mock.set_default(
        "get_shell_status",
        json!({
            "shell_points": 5.0,
            "shell_points_cap": 100.0,
            "effects": [{"key": "heat", "armed": true, "grace": 1.0, "triggered": true, "immune": false}]
        }),
    );
    let overlay = LocalOverlay::default();
    let mut session = begin(&mut game, &config, &overlay).await;
    let tick = session.observe().await.unwrap().expect("tick");
    session.check_requirements(&tick.world).await;
    assert!(
        session.state.goals.iter().any(|g| g.id == "go-home-shade"),
        "overheated/triggered ship casting to saved home shade bookmark must not be refused: {:?}",
        session.state.failed_missions
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn session_logs_and_serves_trip_heat_ship_and_leap_ship_params_consistently() {
    let (dir, config) = in_folder("trip_heat_ship_shared");
    let log_path = dir.join("ship.ndjson");
    let sink = crate::telemetry::LogSink::spawn(&log_path, "test").unwrap();

    struct StatsOverrideGame(LeapGame);
    impl GhostClient for StatsOverrideGame {
        type Beside = <LeapGame as GhostClient>::Beside;
        async fn beside(&self) -> Result<Self::Beside> {
            self.0.beside().await
        }
        fn holds_lease(&self) -> bool {
            self.0.holds_lease()
        }
        async fn try_claim(&mut self, holder: &str, lease_s: u32) -> Result<Value> {
            self.0.try_claim(holder, lease_s).await
        }
        async fn release(&mut self) -> Result<()> {
            self.0.release().await
        }
        async fn call(&mut self, command: &str, arguments: Value) -> Result<Value> {
            if command == "get_ship_stats" {
                return Ok(json!({
                    "sections": [{
                        "stats": [
                            {"label": "Mass", "value": 8_000_000.0, "unit": "kg"},
                            {"label": "Inertia Modifier", "value": 2.4},
                            {"label": "Specific Heat", "value": 2.5},
                            {"label": "Heat conductance", "value": 250.0},
                            {"label": "Fuel Thermal Inefficiency", "value": 25.0, "unit": "%"}
                        ]
                    }]
                }));
            }
            self.0.call(command, arguments).await
        }
        async fn wait_event(&mut self, events: &[&str], timeout: Duration) -> Result<Option<Value>> {
            self.0.wait_event(events, timeout).await
        }
        fn kept(&mut self) -> Option<gmind_client::KeptGuard<'_>> {
            self.0.kept()
        }
        fn since_landing(&self) -> Option<Duration> {
            self.0.since_landing()
        }
        fn set_harmless(&self, ids: std::collections::HashSet<String>) {
            self.0.set_harmless(ids);
        }
        fn is_in_front(&self) -> Option<bool> {
            self.0.is_in_front()
        }
        fn recent_events(&self, event: &str, within: Duration) -> Option<Vec<Value>> {
            self.0.recent_events(event, within)
        }
    }

    let here = [2.0e9, 0.0, 0.0];
    let mut inner = LeapGame::new(here, [2.0e9, 0.0, 9e4], 0.0);
    inner.fit_cast_gear();
    (inner.sun_k, inner.sunny_k, inner.shade_k) = (666.0, 666.0, 2.7);
    inner.ship.internal_k = 315.0;
    inner.mock.set_default(
        "get_shell_status",
        json!({
            "shell_points": 92.0,
            "shell_points_cap": 100.0,
            "effects": [{"key": "heat", "armed": true, "grace": 0.25, "triggered": false, "immune": false}]
        }),
    );
    let mut game = StatsOverrideGame(inner);

    let overlay = LocalOverlay::default();
    let options = RunOptions { log: Some(sink.clone()), ..RunOptions::by(overlay) };
    let signals = Arc::clone(&game.0.signals);
    let stack = StackWatch::new(config.stack_file.clone());
    let mut session =
        Session::begin(&mut game, Some(&config), stack, &options, 0, signals, LeaseHeartbeat::new())
            .await;
    let tick = session.observe().await.unwrap().expect("tick");
    let see_ship = session.build_script_see_ship(&tick.world);

    let seen_trip: ghost_world::thermal::TripHeatShip =
        serde_json::from_value(see_ship["trip_heat_ship"].clone())
            .expect("see('ship').trip_heat_ship must deserialize to TripHeatShip");
    let seen_leap: ghost_world::leap::LeapShipParams =
        serde_json::from_value(see_ship["leap_ship_params"].clone())
            .expect("see('ship').leap_ship_params must deserialize to LeapShipParams");
    // tau = 2.5 * 8000 / 250 = 80.0 s
    assert!((seen_trip.thermal.tau_heat_s - 80.0).abs() < 0.5, "tau={}", seen_trip.thermal.tau_heat_s);
    assert!((seen_trip.heat_grace - 0.25).abs() < 1e-6);
    assert!(seen_trip.has_cast_gear);
    assert!((seen_leap.mass_kg - 8_000_000.0).abs() < 1.0);
    assert!((seen_leap.agility - 2.4).abs() < 1e-3);

    sink.flush();
    let lines: Vec<Value> = std::fs::read_to_string(&log_path)
        .unwrap()
        .lines()
        .filter_map(|l| serde_json::from_str(l).ok())
        .collect();
    let rec = lines
        .iter()
        .find(|v| v["kind"] == "decision" && v["name"] == "trip_heat_ship")
        .expect("trip_heat_ship decision record must be emitted");
    let logged_trip: ghost_world::thermal::TripHeatShip =
        serde_json::from_value(rec["payload"]["ship"].clone())
            .expect("logged payload.ship must deserialize to TripHeatShip");
    let logged_leap: ghost_world::leap::LeapShipParams =
        serde_json::from_value(rec["payload"]["leap_ship_params"].clone())
            .expect("logged payload.leap_ship_params must deserialize to LeapShipParams");
    assert_eq!(logged_trip, seen_trip, "log and see('ship') TripHeatShip must match exactly");
    assert_eq!(logged_leap, seen_leap, "log and see('ship') LeapShipParams must match exactly");
    assert_eq!(rec["payload"]["solar_system_id"], tick.world.snap.solar_system_id);
    assert_eq!(rec["payload"]["shaded"], tick.world.snap.is_shaded(session.options.limits.sunlit_k));
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn replay_lookback_656_shade_departure_rescue_to_shade_and_escape_leap_agreement() {
    // Replays the 2:26-2:28 PM EST 666 K sunlit travel incident (Look-back 656 Fixes 1-4 & 6):
    // 1. Open-space 11.1 km travel from 20 K shade in a 666 K system without Leap is refused
    //    before departing (never crawls 11 km into sun).
    let here = [1.0e9, 0.0, 0.0];
    let far_sun = [1.0e9, 0.0, 11_100.0];
    let home_shade = [1.0e9, 0.0, -2_805.0];
    let mut atlas = ghost_world::Atlas::default();
    let sys = atlas.system_mut(1);
    sys.record_stars(&[[0.0, 0.0, 0.0]], 1_000);
    sys.frostline_m = Some(1.971e10); // ~666 K at 1e9 m
    sys.record_verified_shade(ghost_world::AtlasShade {
        point: home_shade,
        occluder_ball_id: "shade-rock".into(),
        occluder_type_name: "Asteroid".into(),
        external_k: 2.7,
        verified_ms: 1_000,
        notes: "prev shade".into(),
    });

    let opts = RunOptions { atlas: Some(atlas.clone()), ..RunOptions::default() };
    let mut no_leap = MockClient::new();
    no_leap.set_default(
        "get_ship_state",
        json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 1, "position": here, "speed": 0.0, "max_speed": 61.35}),
    );
    no_leap.set_default(
        "get_temperature",
        json!({"external": 2.7, "internal": 20.2, "overheat_at": 500.0}),
    );
    no_leap.set_default("list_collision_objects", json!({"objects": []}));
    no_leap.set_default("list_cargo", json!({"items": []}));
    let mut ctx = crate::exec::ExecContext::new(0.0, &opts);
    let err = crate::exec::route::check_short_sunlit_flight_heat_with_leap_hint(
        &mut no_leap,
        here,
        far_sun,
        "sunlit point flight",
        false,
        &mut ctx,
    )
    .await
    .expect_err("11.1 km open-space flight leaving shade into 666 K sun must be refused");
    assert!(err.to_string().contains("too_hot:"), "{err:#}");

    // 2. With an online Leap fitted, `fly_point` on a hot 5 km sunlit leg REALLY Leaps instead of
    //    falling through to slow sublight engines (when shade cover exists for backup), and NEVER
    //    falls back to slow sublight when cover is absent (refuses cleanly before moving).
    let mut leap_game = LeapGame::new(here, [1.0e9, 0.0, 60_000.0], 0.0);
    let lg_sys = leap_game.system_id();
    let mut lg_atlas = ghost_world::Atlas::default();
    let lsys = lg_atlas.system_mut(lg_sys);
    lsys.record_stars(&[[0.0, 0.0, 0.0]], 1_000);
    lsys.frostline_m = Some(1.971e10);
    lsys.record_verified_shade(ghost_world::AtlasShade {
        point: [1.0e9, 400.0, 5_000.0],
        occluder_ball_id: "cover-rock-1".into(),
        occluder_type_name: "Asteroid".into(),
        external_k: 2.7,
        verified_ms: 1_000,
        notes: "cover near target".into(),
    });
    lsys.record_verified_shade(ghost_world::AtlasShade {
        point: [1.0e9, 0.0, 11_200.0],
        occluder_ball_id: "cover-rock-2".into(),
        occluder_type_name: "Asteroid".into(),
        external_k: 2.7,
        verified_ms: 1_000,
        notes: "cover near 11km target".into(),
    });
    let lg_opts = RunOptions { atlas: Some(lg_atlas), ..RunOptions::default() };
    leap_game.rock = Some(([0.0, 1.0e9, 0.0], 10.0)); // live 666 K sunlight
    (leap_game.sun_k, leap_game.sunny_k, leap_game.shade_k) = (666.0, 300.0, 2.7);
    leap_game.ship.internal_k = 300.0;
    let target_5km = [1.0e9, 0.0, 5_000.0];
    let mut ctx_leap = crate::exec::ExecContext::new(0.0, &lg_opts);
    let out = crate::exec::nav::fly_point(&mut leap_game, target_5km, 100.0, &mut ctx_leap)
        .await
        .expect("5 km hot sunlit hop with online Leap and nearby shade must succeed by Leaping");
    assert!(
        !leap_game.engaged.is_empty(),
        "hot 5 km hop must actually engage Leap instead of flying sublight: {out}"
    );

    // 2b. Same 11.1 km departure from 2.7 K shade in a 666 K atlas system with online Leap ALSO Leaps.
    let mut shade_leap = LeapGame::new(here, [1.0e9, 0.0, 60_000.0], 0.0);
    shade_leap.rock = Some(([here[0] - 500.0, here[1], here[2]], 300.0)); // starts in 2.7 K shade
    (shade_leap.sun_k, shade_leap.sunny_k, shade_leap.shade_k) = (666.0, 200.0, 2.7);
    shade_leap.ship.internal_k = 20.2;
    let mut ctx_shade_leap = crate::exec::ExecContext::new(0.0, &lg_opts);
    let out_shade = crate::exec::nav::fly_point(&mut shade_leap, far_sun, 100.0, &mut ctx_shade_leap)
        .await
        .expect("11.1 km hot hop from shade with online Leap must succeed by Leaping");
    assert!(
        !shade_leap.engaged.is_empty(),
        "11.1 km hop leaving shade into 666 K sun must actually engage Leap: {out_shade}"
    );

    // 2c. Fix 1: in-flight SunEdgeGuard inside `fly_point_guarded` turns back after 5 s in 666 K
    //     sunlight when leaving shade without a Leap, returns to shade, logs loss_forecast +
    //     flight_too_hot, and fails `too_hot` well below 450 K.
    let guard_dir = tempfile::tempdir().unwrap();
    let guard_log = guard_dir.path().join("guard.ndjson");
    let guard_sink = crate::telemetry::LogSink::spawn(&guard_log, "test").unwrap();
    let guard_opts = RunOptions { log: Some(guard_sink.clone()), ..RunOptions::default() };
    let mut guided_game = LeapGame::new(here, [1.0e9, 0.0, 60_000.0], 0.0);
    guided_game.rock = Some(([here[0] - 500.0, here[1], here[2]], 300.0));
    (guided_game.sun_k, guided_game.sunny_k, guided_game.shade_k) = (666.0, 120.0, 2.7);
    guided_game.ship.internal_k = 25.0;
    let err_guided = crate::exec::flight::fly_point_guarded(
        &mut guided_game,
        far_sun,
        100.0,
        0.0,
        &guard_opts,
    )
    .await
    .expect_err("in-flight guided SunEdgeGuard must turn back into shade on infeasible 11.1 km sunlit leg");
    assert!(err_guided.to_string().contains("too_hot:"), "{err_guided:#}");
    guard_sink.flush();
    let guard_lines: Vec<Value> = std::fs::read_to_string(&guard_log)
        .unwrap()
        .lines()
        .filter_map(|l| serde_json::from_str(l).ok())
        .collect();
    assert!(
        guard_lines.iter().any(|v| v["kind"] == "decision" && v["name"] == "loss_forecast"),
        "in-flight SunEdgeGuard must emit loss_forecast when remaining leg is too hot: {guard_lines:?}"
    );
    assert!(
        guard_lines.iter().any(|v| v["kind"] == "decision" && v["name"] == "flight_too_hot"),
        "in-flight SunEdgeGuard must emit flight_too_hot: {guard_lines:?}"
    );

    // 3. Rescue 2,805 m flight BACK TO KNOWN SHADE from 427 K in 666 K sun is ALLOWED, while the
    //    same 2,805 m flight toward a sunlit non-shade point is REFUSED (and omits 'fit an online Leap'
    //    when has_online_leap is true).
    let mut hot_client = MockClient::new();
    hot_client.set_default(
        "get_ship_state",
        json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 1, "position": here, "speed": 0.0, "max_speed": 61.35}),
    );
    hot_client.set_default(
        "get_temperature",
        json!({"external": 666.2, "internal": 427.0, "overheat_at": 500.0}),
    );
    hot_client.set_default("list_cargo", json!({"items": []}));
    let mut ctx_rescue = crate::exec::ExecContext::new(0.0, &opts);
    crate::exec::route::check_short_sunlit_flight_heat_with_leap_hint(
        &mut hot_client,
        here,
        home_shade,
        "sunlit point flight",
        true,
        &mut ctx_rescue,
    )
    .await
    .expect("2,805 m rescue back to known atlas shade from 427 K in 666 K sun must be allowed");

    let hot_non_shade = [1.0e9, 0.0, 5_500.0];
    let err_sun = crate::exec::route::check_short_sunlit_flight_heat_with_leap_hint(
        &mut hot_client,
        here,
        hot_non_shade,
        "sunlit point flight",
        true,
        &mut ctx_rescue,
    )
    .await
    .expect_err("5,500 m flight toward non-shade from 427 K in 666 K sun must still be refused");
    let msg = err_sun.to_string();
    assert!(msg.contains("too_hot:"), "{msg}");
    assert!(
        !msg.contains("fit an online Leap"),
        "must not tell a Leap-fitted ship to fit an online Leap: {msg}"
    );

    // 4. Shared `escape_shade_uses_leap` agrees across `way_into_shade`, `backup.rs`, and `arbiter.rs`
    //    for the 5,343 m hot escape at 430 K in 666 K sun (uses Leap instead of crawling 69 s).
    let mut ws = WorldState {
        pos: [1.0e9 + 200.0, 2_156.0, 0.0],
        sun_pos: [0.0, 0.0, 0.0],
        external_k: 666.2,
        sunlit_external_k: 666.2,
        internal_k: 430.1,
        overheat_at_k: 500.0,
        cap_mj: 257.0,
        cap_max_mj: 257.0,
        ..WorldState::default()
    };
    ws.ship_params.has_online_leap = true;
    ws.ship_params.cruise_speed_mps = 61.35;
    ws.ship_params.leap_speed_mps = 2_061.0;
    let occ = ghost_world::safety_filter::LiveOccluder {
        ball_id: "rock-shade".into(),
        name: "Rock".into(),
        pos: [1.0e9, 0.0, 0.0],
        radius_m: 150.0,
        despawnable: false,
        is_decor: false,
        exact_shade_point: None,
    };
    let shade_pt = [1.0e9 + 300.0, 0.0, 0.0];
    let aimed = ws.way_into_shade(shade_pt, Some(&occ));
    let aimed_dist = norm(sub(aimed, ws.rests()));
    assert!(
        ghost_world::safety_filter::escape_shade_uses_leap(&ws, aimed_dist, true, false, Some(ws.cap_mj)),
        "hot 5.3 km escape must agree on Leap across aim, planner, and arbiter (aimed_dist={aimed_dist:.0})"
    );
}

#[tokio::test(start_paused = true)]
async fn lookback_699_shaded_leap_suppresses_false_mortal_forecast_but_emits_when_unshaded_or_aborted() {
    let dir = tempfile::tempdir().unwrap();
    let log_path = dir.path().join("lb699.ndjson");
    let sink = crate::telemetry::LogSink::spawn(&log_path, "test").unwrap();
    let opts = RunOptions { log: Some(sink.clone()), ..RunOptions::default() };

    let mut snap_mock = MockClient::new();
    crate::runner::tests::seed_safe_space(&mut snap_mock);
    snap_mock.set_default(
        "get_ship_state",
        json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 1, "position": [1.0e9, 0.0, 0.0], "speed": 2000.0, "max_speed": 2078.0}),
    );
    snap_mock.set_default(
        "get_temperature",
        json!({"external": 666.2, "internal": 20.9, "overheat_at": 500.0}),
    );
    snap_mock.set_default(
        "get_shell_status",
        json!({"shell_points": 27.0, "shell_points_cap": 100.0}),
    );
    let snap = crate::safety::read_safety_snapshot(&mut snap_mock, &SafetyLimits::default())
        .await
        .unwrap();

    // 1. Active Leap to verified atlas shade (~22 s left from 20.9 K in 666.2 K sun -> peak ~320 K
    //    < 450 K warning): must NOT emit a false mortal loss_forecast.
    let mut lf = crate::session::LossForecastTracker::default();
    lf.update_step_heat_with_plan(&snap, &opts, Some(22.0));
    sink.flush();
    assert!(
        named(&decisions(&log_path), "loss_forecast").is_empty(),
        "planned Leap to verified shade must not emit false mortal loss_forecast"
    );

    // 2. Same readings with NO known shade target (or after Leap aborts / ETA passes -> None):
    //    MUST emit loss_forecast.
    lf.update_step_heat_with_plan(&snap, &opts, None);
    sink.flush();
    let emitted = named(&decisions(&log_path), "loss_forecast");
    assert!(
        !emitted.is_empty() && emitted[0]["cause"] == "heat",
        "unshaded or aborted Leap in 666 K sun must still emit loss_forecast: {emitted:?}"
    );

    // 3. End-to-end 42 km Leap in travel_point_multihop from one shaded spot through 666.2 K sun
    //    to another verified atlas shade emits zero loss_forecast records while on schedule.
    let log2 = dir.path().join("lb699_leap.ndjson");
    let sink2 = crate::telemetry::LogSink::spawn(&log2, "test").unwrap();
    let start = [1.0e9, 0.0, 0.0];
    let dest = [1.0e9, 42_000.0, 0.0];
    let mut game = LeapGame::new(start, dest, 0.0);
    game.rock = Some(([start[0] - 500.0, start[1], start[2]], 300.0)); // start in shade (9.3 K)
    game.others.push(("shade-dest", [dest[0] - 3_000.0, dest[1], dest[2]], 2_500.0)); // dest in shade
    (game.sun_k, game.sunny_k, game.shade_k) = (666.2, 20.9, 2.7);
    game.ship.internal_k = 9.3;
    let mut atlas = Atlas::default();
    atlas.system_mut(game.system_id()).record_verified_shade(ghost_world::AtlasShade {
        point: dest,
        occluder_ball_id: "shade-dest".into(),
        occluder_type_name: "Asteroid".into(),
        external_k: 2.7,
        verified_ms: 1_000,
        notes: "verified destination shade".into(),
    });
    let opts2 = RunOptions { log: Some(sink2.clone()), atlas: Some(atlas.clone()), ..RunOptions::default() };
    let mut ctx = crate::exec::ExecContext::new(0.0, &opts2);
    crate::exec::nav::travel_point_multihop(&mut game, dest, 100.0, &mut ctx)
        .await
        .expect("42 km Leap to verified shade must succeed");
    sink2.flush();
    let lf2 = named(&decisions(&log2), "loss_forecast");
    assert!(
        lf2.is_empty(),
        "42 km Leap to verified atlas shade must emit zero loss_forecast records: {lf2:?}"
    );

    // 4. Same 42 km flight when Leap is refused (falls back to slow sublight in 666.2 K sun):
    //    MUST still emit loss_forecast.
    let log3 = dir.path().join("lb699_refused.ndjson");
    let sink3 = crate::telemetry::LogSink::spawn(&log3, "test").unwrap();
    let mut game_refused = LeapGame::new(start, dest, 0.0);
    game_refused.rock = Some(([start[0] - 500.0, start[1], start[2]], 300.0));
    game_refused.others.push(("shade-dest", [dest[0] - 500.0, dest[1], dest[2]], 300.0));
    (game_refused.sun_k, game_refused.sunny_k, game_refused.shade_k) = (666.2, 20.9, 2.7);
    game_refused.ship.internal_k = 9.3;
    game_refused.most_leaps = 0; // refuse Leap immediately
    let opts3 = RunOptions { log: Some(sink3.clone()), atlas: Some(atlas), ..RunOptions::default() };
    let mut ctx3 = crate::exec::ExecContext::new(0.0, &opts3);
    let _ = crate::exec::nav::travel_point_multihop(&mut game_refused, dest, 100.0, &mut ctx3).await;
    sink3.flush();
    let lf3 = named(&decisions(&log3), "loss_forecast");
    assert!(
        lf3.iter().any(|r| r["cause"] == "heat" && !r["left_s"].is_null()),
        "refused Leap falling back to sunlight must still emit loss_forecast: {lf3:?}"
    );
}

#[tokio::test(start_paused = true)]
async fn rejoin_after_drop_restores_online_modules_stops_coasting_raises_shield_and_fails_in_flight_non_idempotent() {
    let (dir, mut cfg) = in_folder("rejoin_recovery");
    cfg.tick_interval = Duration::from_secs(1);
    cfg.max_ticks = 6;
    let state_path = cfg.status_file.with_file_name("daemon_state.json");

    // 1. Verify current_in_flight_step_name detects a non-idempotent in-flight `laid_cast` cleanly.
    let cast_step: crate::step::Step = serde_json::from_value(json!({
        "do": "laid_cast",
        "system": "SYS-X"
    }))
    .unwrap();
    let in_flight_kind = crate::arbiter::GoalKind::DelegatedStep {
        step: Box::new(cast_step),
        completed: false,
        next: None,
        progress: Value::Null,
        in_flight: true,
        recovered_in_flight: false,
    };
    assert_eq!(
        crate::arbiter::current_in_flight_step_name(&in_flight_kind).as_deref(),
        Some("laid_cast")
    );

    // 2. Rejoin session on ship 7777 where modules 101 and 102 came back offline, ship is coasting
    //    at 150 m/s with shield down in cool 18 K space: daemon must restore 101 & 102, stop
    //    coasting, and raise the shield first.
    let mut persisted_clean = crate::arbiter::ArbiterState {
        was_disconnected: true,
        file: Some(state_path.clone()),
        ..crate::arbiter::ArbiterState::default()
    };
    persisted_clean.online_modules_by_ship.insert(7777, vec![101, 102]);
    persisted_clean.save().unwrap();

    let log_path = dir.join("rejoin.ndjson");
    let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-daemon").unwrap();
    let mut mock = MockClient::new();
    crate::runner::tests::seed_safe_space(&mut mock);
    mock.push_reply(
        "get_ship_state",
        json!({"in_space": true, "ball_id": "self-1", "ship_item_id": 7777, "solar_system_id": 1, "position": [0.0, 0.0, 0.0], "speed": 150.0, "max_speed": 77.7}),
    );
    for _ in 0..4 {
        mock.push_reply(
            "get_ship_state",
            json!({"in_space": true, "ball_id": "self-1", "ship_item_id": 7777, "solar_system_id": 1, "position": [0.0, 0.0, 0.0], "speed": 0.0, "max_speed": 77.7}),
        );
    }
    mock.set_default(
        "get_ship_state",
        json!({"in_space": true, "ball_id": "self-1", "ship_item_id": 7777, "solar_system_id": 1, "position": [0.0, 0.0, 0.0], "speed": 0.0, "max_speed": 0.0}),
    );
    mock.set_default(
        "get_temperature",
        json!({"external": 18.0, "internal": 25.0, "overheat_at": 500.0}),
    );
    mock.set_default(
        "list_modules",
        json!({"modules": [
            {"module_id": 101, "type_name": "Torchlighter", "online": false},
            {"module_id": 102, "type_name": "Cast Torch", "online": false},
            {"module_id": 200, "type_name": "Displacement Shield", "online": true}
        ]}),
    );
    for _ in 0..4 {
        mock.push_reply(
            "list_abilities",
            json!({"ship_powered": true, "modules": [
                {"module_id": 200, "type_name": "Displacement Shield", "active": false, "cooldown": false}
            ]}),
        );
    }
    mock.set_default(
        "list_abilities",
        json!({"ship_powered": true, "modules": [
            {"module_id": 200, "type_name": "Displacement Shield", "active": true, "cooldown": false}
        ]}),
    );
    mock.set_default("set_module_online", json!({"ok": true}));
    mock.set_default("stop", json!({"ok": true}));
    mock.set_default("activate_module", json!({"ok": true}));

    let signals = Arc::new(EventSignals::default());
    let heartbeat = LeaseHeartbeat::new();
    let opts = RunOptions {
        log: Some(sink.clone()),
        poll_interval: Duration::from_millis(50),
        ..RunOptions::by(LocalOverlay { shield_at_rest: false, ..LocalOverlay::default() })
    };
    let _ = Box::pin(run_arbiter_daemon_session(
        &mut mock,
        &cfg,
        &opts,
        1,
        signals,
        heartbeat,
    ))
    .await;
    sink.flush();

    let restored_events = named(&decisions(&log_path), "rejoin_modules_restored");
    assert!(
        !restored_events.is_empty(),
        "must log rejoin_modules_restored when pre-drop online modules come back offline"
    );
    assert_eq!(restored_events[0]["restored"], json!([101, 102]));
    assert!(
        mock.history().iter().any(|c| c.command == "stop"),
        "coasting ship on rejoin must be stopped before raising shield"
    );
    assert!(
        mock.history().iter().any(|c| c.command == "activate_module" && c.arguments["module_id"] == 200),
        "unshielded ship on rejoin must raise Displacement Shield first"
    );
}

#[tokio::test(start_paused = true)]
async fn replay_1715_hot_leap_into_and_leap_required_and_detour_abort_without_stop() {
    // 1. Replay of the 19.9 km sunlit hop from 11.4 K in 666.2 K sun (61.4 m/s engines, ~2 km/s
    //    Leap): with LeapLeg::into enabled for point Leaps, the ship lands close to the target
    //    instead of crawling 2.6-3.6 km on engines and finishes well below the 450 K warning line.
    let start = [1.0e9, 0.0, 0.0];
    let dest = [1.0e9, 19_900.0, 0.0];
    let mut game = LeapGame::new(start, dest, 0.0);
    game.rock = Some(([start[0] - 500.0, start[1], start[2]], 300.0));
    game.others.push(("dest-shade", [dest[0] - 1_200.0, dest[1], dest[2]], 800.0));
    (game.sun_k, game.sunny_k, game.shade_k) = (666.2, 220.0, 2.7);
    game.ship.internal_k = 11.4;
    let opts = RunOptions::default();
    let mut ctx = crate::exec::ExecContext::new(0.0, &opts);
    let out = crate::exec::nav::fly_point_with_leap(&mut game, dest, 20.0, true, &mut ctx)
        .await
        .expect("19.9 km LeapLeg::into hop with clear lane must succeed below 450 K");
    assert!(
        out["multihop"]["leaps_used"].as_u64().unwrap_or(0) >= 1,
        "19.9 km hop must use Leap: {out:?}"
    );
    assert!(
        game.engaged.len() == 1 && !game.released.is_empty(),
        "expected a single clean Leap engagement and release"
    );
    // Any post-Leap sublight correction (after coasting to rest) must be short (< 1.5 km),
    // not the old 2.6-3.6 km engine crawl left by LeapLeg::toward.
    if game.flown_from.len() > 1 {
        let post_coast_tail_m = norm(sub(dest, game.flown_from[1].1));
        assert!(
            post_coast_tail_m < 1_500.0,
            "LeapLeg::into must leave a short residual tail (< 1.5 km), got {post_coast_tail_m:.0} m"
        );
    }

    // 2. A flight with `leap: true` parses cleanly, refuses in shade before moving when the
    //    ship has no Leap/boosters or is < 4 km away, and aborts instead of crawling on engines
    //    when Leap engagement is refused (`most_leaps = 0`).
    let step: crate::step::Step = serde_json::from_value(json!({
        "do": "flight", "to": "point",
        "point": dest,
        "gap": 20.0,
        "leap": true
    }))
    .unwrap();
    assert!(matches!(step, crate::step::Step::Flight(crate::step::FlightTo::Point { leap: Some(true), .. })));

    let mut no_leap = MockClient::new();
    crate::runner::tests::seed_safe_space(&mut no_leap);
    no_leap.set_default(
        "get_ship_state",
        json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 1, "position": start, "speed": 0.0, "max_speed": 61.4}),
    );
    no_leap.set_default("list_modules", json!({"modules": []}));
    let mut ctx_no_leap = crate::exec::ExecContext::new(0.0, &opts);
    let err_no_leap = crate::exec::nav::fly_point_with_leap(&mut no_leap, dest, 20.0, true, &mut ctx_no_leap)
        .await
        .expect_err("leap: true without online Leap/booster must refuse in shade");
    assert!(
        format!("{err_no_leap:#}").contains("leap_required"),
        "expected leap_required error, got {err_no_leap:#}"
    );
    assert!(
        no_leap.history().iter().all(|c| c.command != "fly_to"),
        "must refuse leap_required before sending any fly_to"
    );

    let mut refused_game = LeapGame::new(start, dest, 0.0);
    refused_game.rock = Some(([start[0] - 500.0, start[1], start[2]], 300.0));
    (refused_game.sun_k, refused_game.sunny_k, refused_game.shade_k) = (666.2, 220.0, 2.7);
    refused_game.most_leaps = 0;
    let mut ctx_refused = crate::exec::ExecContext::new(0.0, &opts);
    let err_refused =
        crate::exec::nav::fly_point_with_leap(&mut refused_game, dest, 20.0, true, &mut ctx_refused)
            .await
            .expect_err("leap: true must abort on LegState::Refused instead of crawling on engines");
    assert!(
        format!("{err_refused:#}").contains("leap_required"),
        "expected leap_required on Leap refusal, got {err_refused:#}"
    );

    // 3. Sublight fly_to(go_around: true) detouring away from target in 666.2 K sunlight aborts
    //    immediately and steers straight toward the shade just left WITHOUT calling `stop`.
    let shade_pt = [1.0e9, 0.0, 0.0];
    let target_pt = [1.0e9, 700.0, 0.0];
    let mut detour_mock = MockClient::new();
    crate::runner::tests::seed_safe_space(&mut detour_mock);
    detour_mock.set_default("fly_to", json!({"ok": true}));
    detour_mock.set_default("stop", json!({"ok": true}));
    detour_mock.set_default("list_modules", json!({"modules": []}));
    detour_mock.set_default("list_collision_objects", json!({"objects": []}));
    // Initial read at shade_pt (2.7 K), then ship flies away to y = -300 m (1,000 m from target,
    // > 200 m farther than min_left_m = 700 m) in 666.2 K sun with `detours: 1`.
    detour_mock.push_reply(
        "get_ship_state",
        json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 1, "position": shade_pt, "speed": 0.0, "max_speed": 61.4}),
    );
    detour_mock.set_default(
        "get_ship_state",
        json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 1, "position": [1.0e9, -300.0, 0.0], "speed": 61.4, "max_speed": 61.4}),
    );
    detour_mock.push_reply(
        "get_temperature",
        json!({"external": 2.7, "internal": 290.0, "overheat_at": 500.0}),
    );
    detour_mock.set_default(
        "get_temperature",
        json!({"external": 666.2, "internal": 310.0, "overheat_at": 500.0}),
    );
    detour_mock.set_default(
        "get_flight_input",
        json!({"forward": [0.0, -1.0, 0.0], "guided": {"flight": "fly_to", "detours": 1}}),
    );
    let mut ctx_detour = crate::exec::ExecContext::new(0.0, &opts);
    let err_detour =
        crate::exec::nav::travel_point_multihop(&mut detour_mock, target_pt, 20.0, &mut ctx_detour)
            .await
            .expect_err("detour wandering away in 666.2 K sun must abort immediately");
    assert!(
        format!("{err_detour:#}").contains("detoured away"),
        "expected detour-away abort, got {err_detour:#}"
    );
    assert!(
        detour_mock.history().iter().all(|c| c.command != "stop"),
        "heat detour retreat to known shade must hand straight over to fly_to without braking via stop"
    );
    let last_fly = detour_mock
        .history()
        .iter()
        .rev()
        .find(|c| c.command == "fly_to")
        .expect("must issue retreat fly_to toward shade_pt");
    assert_eq!(last_fly.arguments["y"].as_f64(), Some(shade_pt[1]));

    // 4. Return-to-shade grace guard turns back before exhausting the 80% Shell heat grace budget
    //    and steers straight back to shade without calling `stop`.
    let mut margin_mock = MockClient::new();
    crate::runner::tests::seed_safe_space(&mut margin_mock);
    margin_mock.set_default("fly_to", json!({"ok": true}));
    margin_mock.set_default("stop", json!({"ok": true}));
    margin_mock.set_default("list_modules", json!({"modules": []}));
    margin_mock.set_default("list_collision_objects", json!({"objects": []}));
    margin_mock.push_reply(
        "get_ship_state",
        json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 1, "position": shade_pt, "speed": 0.0, "max_speed": 61.4}),
    );
    margin_mock.set_default(
        "get_ship_state",
        json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 1, "position": [1.0e9, 600.0, 0.0], "speed": 61.4, "max_speed": 61.4}),
    );
    margin_mock.push_reply(
        "get_temperature",
        json!({"external": 2.7, "internal": 290.0, "overheat_at": 500.0}),
    );
    margin_mock.set_default(
        "get_temperature",
        json!({"external": 666.2, "internal": 520.0, "overheat_at": 500.0}),
    );
    margin_mock.set_default(
        "get_shell_status",
        json!({"shell_points": 2.0, "shell_points_cap": 100.0, "heat": {"grace": 0.65, "triggered": false}}),
    );
    margin_mock.set_default(
        "get_flight_input",
        json!({"forward": [0.0, 1.0, 0.0], "guided": {"flight": "fly_to", "detours": 0}}),
    );
    let mut ctx_margin = crate::exec::ExecContext::new(0.0, &opts);
    let err_margin = crate::exec::nav::travel_point_multihop(
        &mut margin_mock,
        [1.0e9, 2_500.0, 0.0],
        20.0,
        &mut ctx_margin,
    )
    .await
    .expect_err("return-to-shade grace guard must turn back before exhausting Shell grace budget");
    assert!(
        format!("{err_margin:#}").contains("retreating to shade"),
        "expected return-to-shade grace retreat, got {err_margin:#}"
    );
    assert!(
        margin_mock.history().iter().all(|c| c.command != "stop"),
        "return-to-shade margin retreat must hand straight over without braking via stop"
    );

    // 5. Look-back 768 Fix 1: two-step order (19.9 km travel + 4,272 m route) in 666 K sun with
    //    0 Salves is refused in shade even when the final point is a known atlas shade, whereas a
    //    single 17.1 km Leap leg from 9.3 K stays below 450 K.
    let params = ghost_world::leap::LeapShipParams {
        mass_kg: 1_750_000.0,
        agility: 2.1,
        cruise_speed_mps: 61.35,
        leap_speed_mps: 2_061.4,
        cap_mj: 257.0,
        cap_max_mj: 257.0,
        leap_cap_drain_mw: 2.0,
        fuel_units: 740.0,
        leap_fuel_rate_per_s: 0.03,
        brake_decel_mps2: 0.0,
        has_online_leap: true,
        online_boosters: 2,
    };
    let thermal = ghost_world::thermal::ThermalModel {
        sunlit_external_k: 666.2,
        ..ghost_world::thermal::ThermalModel::default()
    };
    let mut two_step_legs = ghost_world::thermal::point_flight_heat_legs(
        &params,
        19_900.0,
        20.0,
        Some(666.2),
        true,
        ghost_world::thermal::LEAP_INTO_RESIDUAL_TAIL_M,
        Some("step 1 travel".into()),
    );
    two_step_legs.extend(ghost_world::thermal::point_flight_heat_legs(
        &params,
        4_272.0,
        20.0,
        Some(666.2),
        false,
        0.0,
        Some("step 2 route".into()),
    ));
    let th_ship = ghost_world::thermal::TripHeatShip {
        internal_k: 9.3,
        thermal,
        ..ghost_world::thermal::TripHeatShip::default()
    };
    let th_two = ghost_world::thermal::trip_heat(&th_ship, &two_step_legs).unwrap();
    assert!(
        th_two.peak_k >= 550.0,
        "19.9 km Leap + 4,272 m engine route must predict >= 550 K peak: {th_two:?}"
    );
    let one_step_17km = ghost_world::thermal::point_flight_heat_legs(
        &params,
        17_100.0,
        20.0,
        Some(666.2),
        true,
        ghost_world::thermal::LEAP_INTO_RESIDUAL_TAIL_M,
        Some("17.1 km hop".into()),
    );
    let th_one = ghost_world::thermal::trip_heat(&th_ship, &one_step_17km).unwrap();
    assert!(
        th_one.peak_k < 450.0,
        "17.1 km LeapLeg::into hop from 9.3 K must stay below 450 K: {th_one:?}"
    );

    // 6. Post-Leap final sublight approach (400 m from unrecorded point B, 320 K in 666.2 K sun)
    //    when options.atlas holds departure Shade A 19.9 km away must NOT abort or fly backward
    //    toward Shade A.
    let mut atlas_dep_only = Atlas::default();
    atlas_dep_only.system_mut(1).record_verified_shade(ghost_world::AtlasShade {
        point: start,
        occluder_ball_id: "dep-shade".into(),
        occluder_type_name: "Asteroid".into(),
        external_k: 2.7,
        verified_ms: 1_000,
        notes: "departure shade 19.9 km away".into(),
    });
    let opts_atlas = RunOptions { atlas: Some(atlas_dep_only), ..RunOptions::default() };
    let mut post_leap_mock = MockClient::new();
    crate::runner::tests::seed_safe_space(&mut post_leap_mock);
    post_leap_mock.set_default("fly_to", json!({"ok": true}));
    post_leap_mock.set_default("stop", json!({"ok": true}));
    post_leap_mock.set_default("list_modules", json!({"modules": []}));
    post_leap_mock.set_default("list_collision_objects", json!({"objects": []}));
    post_leap_mock.push_reply(
        "get_ship_state",
        json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 1, "position": [1.0e9, 19_500.0, 0.0], "speed": 61.4, "max_speed": 61.4}),
    );
    post_leap_mock.set_default(
        "get_ship_state",
        json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 1, "position": dest, "speed": 0.0, "max_speed": 61.4}),
    );
    post_leap_mock.set_default(
        "get_temperature",
        json!({"external": 666.2, "internal": 320.0, "overheat_at": 500.0}),
    );
    post_leap_mock.set_default(
        "get_flight_input",
        json!({"forward": [0.0, 1.0, 0.0], "guided": {"flight": null}}),
    );
    let mut ctx_post = crate::exec::ExecContext::new(0.0, &opts_atlas);
    crate::exec::nav::travel_point_multihop(&mut post_leap_mock, dest, 20.0, &mut ctx_post)
        .await
        .expect("400 m post-Leap glide into unrecorded dest must not abort toward 19.9 km departure shade");
    assert!(
        post_leap_mock
            .history()
            .iter()
            .filter(|c| c.command == "fly_to")
            .all(|c| c.arguments["y"].as_f64().is_some_and(|y| y > 10_000.0)),
        "must never steer sublight backward to 19.9 km departure shade"
    );

    // 7. Multi-step goal [route(outside_door), travel(next_shade, leap=true)] starting inside an
    //    enclosing structure must NOT falsely refuse step 2 as `leap_required: inside an enclosing
    //    structure` because step 1 exits the structure first.
    let (dir_ind, mut cfg_ind) = in_folder("indoors_then_leap");
    cfg_ind.tick_interval = Duration::from_secs(1);
    cfg_ind.max_ticks = 2;
    let two_step_exit = json!([
        {"do": "flight", "to": "point", "point": [1.0e9, 500.0, 0.0], "gap": 50.0},
        {"do": "flight", "to": "point", "point": [1.0e9, 20_500.0, 0.0], "gap": 50.0, "leap": true}
    ]);
    put_on_stack(&dir_ind, &two_step_exit.to_string());
    let log_ind = dir_ind.join("indoors_leap.ndjson");
    let sink_ind = crate::telemetry::LogSink::spawn(&log_ind, "gmind-daemon").unwrap();
    let mut ind_mock = MockClient::new();
    crate::runner::tests::seed_safe_space(&mut ind_mock);
    ind_mock.set_default(
        "get_ship_state",
        json!({"in_space": true, "ball_id": "self-1", "ship_item_id": 8888, "solar_system_id": 1, "position": start, "speed": 0.0, "max_speed": 61.4}),
    );
    ind_mock.set_default(
        "get_temperature",
        json!({"external": 2.7, "internal": 20.0, "overheat_at": 500.0}),
    );
    ind_mock.set_default(
        "list_modules",
        json!({"modules": [
            {"module_id": 10, "type_name": "Leap", "online": true},
            {"module_id": 11, "type_name": "Leap Booster", "online": true}
        ]}),
    );
    ind_mock.set_default(
        "list_collision_objects",
        json!({"objects": [{"ball_id": "9001", "type_name": "Creche Structure", "gap": 0.0, "radius": 2000.0, "boxes": 10}]}),
    );
    ind_mock.set_default("fly_to", json!({"ok": true}));
    ind_mock.set_default("stop", json!({"ok": true}));
    let opts_ind = RunOptions {
        log: Some(sink_ind.clone()),
        poll_interval: Duration::from_millis(50),
        ..RunOptions::default()
    };
    let _ = Box::pin(run_arbiter_daemon_session(
        &mut ind_mock,
        &cfg_ind,
        &opts_ind,
        0,
        Arc::new(EventSignals::default()),
        LeaseHeartbeat::new(),
    ))
    .await;
    sink_ind.flush();
    let failed_ind = named(&decisions(&log_ind), "goal_failed");
    assert!(
        failed_ind.iter().all(|f| {
            !f["error"]
                .as_str()
                .unwrap_or_default()
                .contains("inside an enclosing structure")
        }),
        "a flight outside followed by one with leap must not refuse step 2 for starting indoors: {failed_ind:?}"
    );
}

#[tokio::test(start_paused = true)]
async fn a_ship_resting_in_full_sun_escapes_before_shell_injury_without_450k_cutoff() {
    // A ship left resting in 681 K full sun with shade 20 km away must still escape in time
    // and take 0 Shell injuries after the fixed 450 K cutoff is removed.
    let start = [1.5e10, 0.0, 0.0];
    let shade = [1.5e10, 20_000.0, 0.0];
    let dir = temp_dir("resting_sun_no_450k");
    let mut sunlight = gmind_testgame::Sunlight::of(681.0, start, 300.0);
    sunlight.shades = vec![(shade, 700.0)];
    let mut atlas = ghost_world::Atlas::default();
    let sys = atlas.system_mut(SYS_A);
    sys.record_stars(&[[0.0; 3]], 1_000);
    sys.frostline_m = Some(sunlight.frostline_m);
    sys.shades.push(ghost_world::atlas::AtlasShade {
        point: shade,
        occluder_ball_id: "rock-shade".into(),
        occluder_type_name: "Asteroid".into(),
        external_k: 2.7,
        verified_ms: 1_000,
        notes: String::new(),
    });
    atlas.save(&dir.join("atlas.json")).unwrap();

    let mut game = LeapGame::new(start, shade, 0.0);
    game.sunlight = Some(sunlight);
    game.may_wait_s = f64::INFINITY;
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 300, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let sun_end = game.sunlight.unwrap();
    assert!(
        !escapes(&log).is_empty(),
        "resting ship in 681 K sun must escape to shade: {:?}",
        escapes(&log)
    );
    assert!(
        sun_end.shaded(game.position),
        "resting ship must end in shade; dist={:.0} m",
        norm(sub(game.position, shade))
    );
    assert_eq!(
        sun_end.injuries.floor(),
        0.0,
        "resting ship must escape before taking Shell injuries (peak {:.1} K)",
        sun_end.peak_k
    );
}

#[tokio::test(start_paused = true)]
async fn a_ship_that_turns_slowly_escapes_into_far_shade_with_one_leap() {
    let start = [1.5e10, 0.0, 0.0];
    let shade = [1.5e10, 70_000.0, 0.0];
    let dir = temp_dir("slow_turn_far_shade");
    let mut sunlight = gmind_testgame::Sunlight::of(681.0, start, 350.0);
    sunlight.shades = vec![(shade, 800.0)];
    let mut atlas = ghost_world::Atlas::default();
    let sys = atlas.system_mut(SYS_A);
    sys.record_stars(&[[0.0; 3]], 1_000);
    sys.frostline_m = Some(sunlight.frostline_m);
    sys.shades.push(ghost_world::atlas::AtlasShade {
        point: shade,
        occluder_ball_id: "rock-shade".into(),
        occluder_type_name: "Asteroid".into(),
        external_k: 2.7,
        verified_ms: 1_000,
        notes: String::new(),
    });
    atlas.save(&dir.join("atlas.json")).unwrap();

    // The turn takes some 11 s.
    let mut game = LeapGame::new(start, shade, 150.0);
    (game.turn_share, game.ship.internal_k) = (0.25, 350.0);
    game.sunlight = Some(sunlight);
    game.may_wait_s = f64::INFINITY;
    let _ = Box::pin(watch_session(&mut game, &dir, 300, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let sun = game.sunlight.as_ref().unwrap();
    assert!(sun.shaded(game.position), "ended {:.0} m from the shade", norm(sub(game.position, shade)));
    assert_eq!(sun.injuries, 0.0, "peak {:.0} K", sun.peak_k);
    assert_eq!(game.engaged.len(), 1, "{:?}", game.engaged);
    // The Leap starts as soon as the nose is round, not after a first one was given up.
    let turned_s = game.engaged[0].0 - game.flown_from[0].0;
    assert!((8.0..16.0).contains(&turned_s), "engaged {turned_s:.1} s after the flight that turns the ship");
}

#[tokio::test(start_paused = true)]
async fn open_sunlight_near_enclosing_structure_counts_as_outdoors_while_shaded_inside_counts_as_indoors() {
    // 1. Ship in 666 K open sunlight inside a large structure's outer bounding sphere
    //    (gap=0, pieces=50) with an online Leap fitted and verified shade 5,230 m away (exceeding
    //    SAFE_PEAK_GRACE on sublight engines) must NOT be treated as indoors and MUST engage an
    //    emergency Leap to shade.
    let start = [500_000.0, 0.0, 0.0];
    let shade_5km = [505_230.0, 0.0, 0.0];
    let mut game = LeapGame::new(start, [500_000.0, 0.0, 9e4], 0.0);
    (game.rock, game.rock_hull) = (Some(([500_000.0, 0.0, 90_000.0], 1.0)), None);
    game.others = vec![("hidden-shade", [505_080.0, 0.0, 0.0], 200.0)];
    (game.sun_k, game.sunny_k, game.shade_k) = (666.2, 505.0, 2.7);
    game.cruise_mps = 61.35;
    game.set_leap_speed(2_061.0);
    let enclosing = json!({
        "objects": [{
            "ball_id": "struct-outer-1",
            "type_name": "Test Enclosing Hull",
            "gap": 0.0,
            "boxes": 50,
            "pieces": 50,
            "triangles": 400,
        }]
    });
    game.mock.set_default("list_collision_objects", enclosing.clone());
    let (dir, mut cfg) = in_folder("creche_outdoors_open_sun");
    let mut atlas = Atlas::default();
    atlas.system_mut(game.system_id()).record_verified_shade(
        serde_json::from_value(json!({
            "point": shade_5km,
            "external_k": 2.7,
            "verified_ms": 1,
        }))
        .unwrap(),
    );
    atlas.save(&dir.join("atlas.json")).unwrap();
    cfg.tick_interval = Duration::from_secs(1);
    cfg.max_ticks = 45;
    cfg.atlas_path = Some(dir.join("atlas.json"));
    let log_path = dir.join("watch.ndjson");
    let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-daemon").unwrap();
    let signals = Arc::clone(&game.signals);
    game.mock.set_holds_lease(false);
    let options = RunOptions {
        log: Some(sink.clone()),
        ..RunOptions::by(LocalOverlay::default())
    };
    let _ = game
        .share(async |link| {
            let mut client = LoggingClient::new(link, sink.clone());
            Box::pin(run_arbiter_daemon_session(
                &mut client,
                &cfg,
                &options,
                0,
                signals,
                LeaseHeartbeat::new(),
            ))
            .await
        })
        .await;
    sink.flush();
    let log = decisions(&log_path);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        !game.engaged.is_empty()
            || named(&log, "escape_shade_choice")
                .iter()
                .any(|c| c["leap"] == json!(true)),
        "open-sunlight escape inside large bounding sphere with online Leap must count as outdoors and engage Leap: choices={:?}",
        named(&log, "escape_shade_choice")
    );
    let starts = named(&log, "escape_start");
    assert!(
        starts.first().is_some_and(|start| start["expected_shell_injuries"].is_number()),
        "an escape must log the Shell injuries it expects when it begins: {starts:?}"
    );

    // 2. Ship shaded between the structure's walls (inside the same bounding sphere, with an
    //    online Leap fitted and another player nearby) MUST still count as indoors so the daemon
    //    never fires a Company escape Leap into the walls.
    let mut indoors_game = LeapGame::new(start, [500_000.0, 0.0, 9e4], 0.0);
    // Rock directly sunward (500 m away, radius 200 m) places the ship in real shade between the walls.
    (indoors_game.rock, indoors_game.rock_hull) = (Some(([499_500.0, 0.0, 0.0], 200.0)), None);
    (indoors_game.sun_k, indoors_game.sunny_k, indoors_game.shade_k) = (666.2, 505.0, 2.7);
    indoors_game.ship.internal_k = 120.0;
    indoors_game.set_leap_speed(2_061.0);
    indoors_game.players = vec![("Raider", [500_000.0, 2_000.0, 0.0], [0.0; 3])];
    indoors_game.mock.set_default("list_collision_objects", enclosing);
    let (dir2, _) = in_folder("creche_indoors_between_walls");
    let (_, _) = Box::pin(watch_session(&mut indoors_game, &dir2, 15, None))
        .await
        .unwrap();
    let _ = std::fs::remove_dir_all(&dir2);
    assert!(
        indoors_game.engaged.is_empty(),
        "shaded ship between walls inside enclosing structure must count as indoors and never fire an escape Leap: {:?}",
        indoors_game.engaged
    );
}

#[tokio::test(start_paused = true)]
async fn shaded_ship_far_outside_creche_leaps_through_session_while_between_walls_refuses() {
    let start = [1.0e9, 0.0, 0.0];
    let dest = [1.0e9, 20_000.0, 0.0];
    let creche_bbox = json!({"objects": [{
        "ball_id": "9001",
        "type_name": "Creche 01",
        "gap": 0.0,
        "radius": 47_000.0,
        "boxes": 30,
        "pieces": 30,
        "triangles": 400
    }]});
    let mission = json!([
        {"do": "flight", "to": "point", "point": dest, "gap": 50.0, "leap": true}
    ])
    .to_string();

    // 1. Ship resting in shade far outside Creche walls (nothing within look_around reach,
    //    Creche bounding sphere reports gap == 0 and parts > 20, distant player triggers
    //    detect_inside_enclosing_structure): session must allow the Leap and reach dest.
    let mut outside = LeapGame::new(start, dest, 0.0);
    outside.set_leap_speed(2_061.0);
    outside.players = vec![("Bystander", [start[0], 0.0, 100_000.0], [0.0; 3])];
    outside.mock.set_default("list_collision_objects", creche_bbox.clone());
    let (_, log1) = watch_game(&mut outside, "shaded_outside_creche_leap", 40, Some(&mission)).await;
    assert!(
        named(&log1, "goal_failed").is_empty(),
        "shaded ship far outside Creche walls must not fail leap_required in session: {:?}",
        named(&log1, "goal_failed")
    );
    assert_eq!(
        named(&log1, "mission_done").len(),
        1,
        "shaded ship far outside Creche walls must complete Leap mission: {log1:?}"
    );
    assert!(
        !outside.engaged.is_empty(),
        "expected Leap engagement for ship far outside Creche walls"
    );
    assert!(
        norm(sub(outside.position, dest)) <= 100.0,
        "expected arrival at dest, ended at {:?}",
        outside.position
    );

    // 2. Same shaded session setup, but ship sits between opposing structure walls (150 m left
    //    and right): session must refuse with leap_required before moving.
    let mut between = LeapGame::new(start, dest, 0.0);
    between.set_leap_speed(2_061.0);
    between.players = vec![("Bystander", [start[0], 0.0, 100_000.0], [0.0; 3])];
    between.mock.set_default("list_collision_objects", creche_bbox);
    between.rubble = vec![
        ([start[0] + 250.0, 0.0, 0.0], 100.0),
        ([start[0] - 250.0, 0.0, 0.0], 100.0),
    ];
    let (_, log2) = watch_game(&mut between, "shaded_between_walls_refuses", 10, Some(&mission)).await;
    let failed2 = named(&log2, "goal_failed");
    assert!(
        failed2.iter().any(|f| {
            f["error"]
                .as_str()
                .unwrap_or_default()
                .contains("inside an enclosing structure")
        }),
        "shaded ship between walls must fail leap_required in session: {failed2:?}"
    );
    assert!(
        between.engaged.is_empty() && between.flown_from.is_empty(),
        "shaded ship between walls must refuse before moving"
    );
}

#[tokio::test(start_paused = true)]
async fn escape_while_docked_undocks_first_and_flies_away() {
    use gmind_testgame::creche_game::{CrecheGame, Dock};

    fn failed_codes(log_path: &Path) -> Vec<String> {
        std::fs::read_to_string(log_path)
            .unwrap_or_default()
            .lines()
            .filter_map(|line| serde_json::from_str::<Value>(line).ok())
            .filter(|ev| ev["kind"] == "operation" && ev["name"] == "action_failed")
            .filter_map(|ev| ev["payload"]["failure_code"].as_str().map(str::to_owned))
            .collect()
    }

    let start = [500_000.0, 0.0, 0.0];
    let shade_rock = [500_000.0, 0.0, 61_000.0];
    let make_dock_game = |lane: &'static str, inside: bool, hostile_now: bool| -> CrecheGame {
        let mut ship = LeapGame::new(start, shade_rock, 0.0);
        ship.rock = Some((shade_rock, 200.0));
        ship.sunny_k = 300.0;
        ship.sun_k = 300.0;
        ship.cruise_mps = 120.0;
        ship.set_leap_speed(6_500.0);
        if hostile_now {
            ship.players = vec![("Hostile", [500_000.0, 5_000.0, 0.0], [0.0, -50.0, 0.0])];
            ship.attackers.push("Hostile");
        }
        let dock = Dock {
            id: "assembly-1",
            place: start,
            lane,
            ready: [1, 1],
            closes: |_| true,
            hold: Vec::new(),
        };
        let mut game = CrecheGame::new(ship, vec![dock]);
        game.inside = inside;
        game
    };

    // 1. Escape while already docked at an Assembly's connector, a port, or a Creche berth
    //    must undock first, never fail with `docked`, and move away within seconds.
    for (tag, lane, inside, min_dist_m) in [
        ("assembly_connector", "connect", false, 25_000.0),
        ("dock_port", "dock", false, 25_000.0),
        ("creche_berth", "dock", true, 500.0),
    ] {
        let mut game = make_dock_game(lane, inside, true);
        game.set_docked(Some(0));
        let (dir, mut cfg) = in_folder(&format!("docked_escape_{tag}"));
        cfg.tick_interval = Duration::from_secs(1);
        cfg.max_ticks = 25;
        let log_path = dir.join("watch.ndjson");
        let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-daemon").unwrap();
        let signals = Arc::clone(&game.ship.signals);
        let options = RunOptions {
            log: Some(sink.clone()),
            ..RunOptions::by(LocalOverlay::default())
        };
        let mut client = LoggingClient::new(game, sink.clone());
        Box::pin(run_arbiter_daemon_session(
            &mut client,
            &cfg,
            &options,
            0,
            signals,
            LeaseHeartbeat::new(),
        ))
        .await
        .unwrap();
        let game = client.into_inner();
        sink.flush();
        let codes = failed_codes(&log_path);
        let _ = std::fs::remove_dir_all(&dir);
        let moved_m = norm(sub(game.ship.position, start));
        assert!(!game.is_docked(), "{tag}: ship remained docked during escape");
        assert!(
            moved_m >= min_dist_m,
            "{tag}: ship moved only {moved_m:.0} m (expected >= {min_dist_m:.0} m)"
        );
        assert!(
            !codes.iter().any(|c| c == "docked"),
            "{tag}: fresh dock status must incur zero `docked` failures, got {codes:?}"
        );
    }

    // 2. Silent Assembly connector docking (no `dock_changed` event) while `get_dock_status`
    //    is cached as `docked: false`: even if the first order hits `docked`, the cache
    //    invalidates immediately, the next tick undocks, and no two orders fail with `docked`
    //    in a row.
    struct SilentAssemblyDock {
        inner: CrecheGame,
        batch_calls: usize,
        docked_once: bool,
    }
    impl GhostClient for SilentAssemblyDock {
        type Beside = <CrecheGame as GhostClient>::Beside;
        async fn beside(&self) -> Result<Self::Beside> {
            self.inner.beside().await
        }
        async fn call(&mut self, command: &str, arguments: Value) -> Result<Value> {
            self.inner.call(command, arguments).await
        }
        async fn call_batch(&mut self, calls: &[(&str, Value)]) -> Result<Vec<Result<Value>>> {
            if !self.docked_once
                && self.batch_calls >= 1
                && calls.iter().any(|(cmd, _)| *cmd == "get_ship_state")
            {
                self.docked_once = true;
                self.inner.set_docked(Some(0));
                self.inner.ship.players =
                    vec![("Hostile", [500_000.0, 5_000.0, 0.0], [0.0, -50.0, 0.0])];
                self.inner.ship.attackers.push("Hostile");
            }
            if calls.iter().any(|(cmd, _)| *cmd == "get_dock_status") {
                self.batch_calls += 1;
            }
            self.inner.call_batch(calls).await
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
        fn set_harmless(&self, ships: HashSet<String>) {
            self.inner.set_harmless(ships);
        }
        fn is_in_front(&self) -> Option<bool> {
            self.inner.is_in_front()
        }
        fn holds_lease(&self) -> bool {
            self.inner.holds_lease()
        }
        async fn try_claim(&mut self, controller_id: &str, ttl_seconds: u32) -> Result<Value> {
            self.inner.try_claim(controller_id, ttl_seconds).await
        }
        async fn release(&mut self) -> Result<()> {
            self.inner.release().await
        }
        async fn wait_event(&mut self, names: &[&str], timeout: Duration) -> Result<Option<Value>> {
            self.inner.wait_event(names, timeout).await
        }
    }

    let silent = SilentAssemblyDock {
        inner: make_dock_game("connect", false, false),
        batch_calls: 0,
        docked_once: false,
    };
    let (dir, mut cfg) = in_folder("docked_escape_silent_assembly");
    cfg.tick_interval = Duration::from_secs(1);
    cfg.max_ticks = 25;
    let log_path = dir.join("watch.ndjson");
    let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-daemon").unwrap();
    let signals = Arc::clone(&silent.inner.ship.signals);
    let options = RunOptions {
        log: Some(sink.clone()),
        ..RunOptions::by(LocalOverlay::default())
    };
    let mut client = LoggingClient::new(silent, sink.clone());
    Box::pin(run_arbiter_daemon_session(
        &mut client,
        &cfg,
        &options,
        0,
        signals,
        LeaseHeartbeat::new(),
    ))
    .await
    .unwrap();
    let silent = client.into_inner();
    sink.flush();
    let codes = failed_codes(&log_path);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(silent.docked_once, "test must trigger silent Assembly docking");
    assert!(!silent.inner.is_docked(), "silent Assembly dock must undock and escape");
    let moved_m = norm(sub(silent.inner.ship.position, start));
    assert!(
        moved_m >= 25_000.0,
        "silent Assembly dock ship moved only {moved_m:.0} m (expected >= 25 km)"
    );
    assert!(
        !codes.windows(2).any(|w| w[0] == "docked" && w[1] == "docked"),
        "no two orders may fail with `docked` in a row, got {codes:?}"
    );
    assert!(
        codes.iter().filter(|c| c.as_str() == "docked").count() <= 1,
        "at most one stale-cache `docked` failure is allowed before undocking, got {codes:?}"
    );
}

#[tokio::test(start_paused = true)]
async fn escape_with_three_untrimmed_leaps_activates_without_trim_rpcs() {
    // Regression test for #75: with 3 online Leaps and nothing trimmed yet, an escape must
    // engage Leap immediately without awaiting list_module_links or set_module_online first.
    struct RecordRpcCalls {
        inner: LeapGame,
        calls: Vec<String>,
    }
    impl GhostClient for RecordRpcCalls {
        type Beside = <LeapGame as GhostClient>::Beside;
        async fn beside(&self) -> Result<Self::Beside> {
            self.inner.beside().await
        }
        async fn call(&mut self, command: &str, arguments: Value) -> Result<Value> {
            self.calls.push(command.to_owned());
            self.inner.call(command, arguments).await
        }
        async fn call_batch(&mut self, calls: &[(&str, Value)]) -> Result<Vec<Result<Value>>> {
            for (cmd, _) in calls {
                self.calls.push((*cmd).to_owned());
            }
            self.inner.call_batch(calls).await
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
        fn set_harmless(&self, ships: HashSet<String>) {
            self.inner.set_harmless(ships);
        }
        fn is_in_front(&self) -> Option<bool> {
            self.inner.is_in_front()
        }
        fn holds_lease(&self) -> bool {
            self.inner.holds_lease()
        }
        async fn try_claim(&mut self, controller_id: &str, ttl_seconds: u32) -> Result<Value> {
            self.inner.try_claim(controller_id, ttl_seconds).await
        }
        async fn release(&mut self) -> Result<()> {
            self.inner.release().await
        }
        async fn wait_event(&mut self, names: &[&str], timeout: Duration) -> Result<Option<Value>> {
            self.inner.wait_event(names, timeout).await
        }
    }

    let mut game = game_beside_an_armilla();
    let mut modules = game.fitted();
    modules.push(json!({"module_id": 901, "name": "Leap", "type_name": "Leap", "online": true}));
    modules.push(json!({"module_id": 902, "name": "Leap", "type_name": "Leap", "online": true}));
    game.mock.set_default("list_modules", json!({"modules": modules}));

    let signals = Arc::clone(&game.signals);
    let mut client = RecordRpcCalls { inner: game, calls: Vec::new() };
    let (dir, mut cfg) = in_folder("escape_three_untrimmed_leaps");
    cfg.tick_interval = Duration::from_secs(1);
    cfg.max_ticks = 15;
    let options = RunOptions::by(LocalOverlay::default());
    Box::pin(run_arbiter_daemon_session(
        &mut client,
        &cfg,
        &options,
        0,
        signals,
        LeaseHeartbeat::new(),
    ))
    .await
    .unwrap();
    let _ = std::fs::remove_dir_all(&dir);

    assert_eq!(
        client
            .inner
            .kept()
            .and_then(|k| k.online_leaps.as_ref().map(|(_, ids)| ids.len())),
        Some(3),
        "session must have observed all 3 online Leaps"
    );
    assert!(
        client
            .inner
            .kept()
            .is_some_and(|k| k.leaps_trimmed.is_none()),
        "escape must leave leaps_trimmed untouched"
    );
    let activate_idx = client
        .calls
        .iter()
        .position(|c| c == "activate_module")
        .expect("escape must activate Leap");
    let before = &client.calls[..activate_idx];
    assert!(
        !before.iter().any(|c| c == "list_module_links"),
        "escape must not call list_module_links before activate_module: {before:?}"
    );
    assert!(
        !before.iter().any(|c| c == "set_module_online"),
        "escape must not call set_module_online before activate_module: {before:?}"
    );
    assert!(
        !client.inner.engaged.is_empty(),
        "escape Leap must actually engage"
    );
}

#[tokio::test(start_paused = true)]
async fn escape_after_trim_and_after_detached_leap_uses_online_leap_immediately() {
    // Regression tests for #75:
    // 1) Attacked right after travel trims spare Leaps 901/902 off (keeping linked 102) while the
    //    session's 60-tick module cache still holds 902 as fitted_leap_id: escape must immediately
    //    activate 102 and never try offlined 901/902.
    // 2) Remembered leaps_trimmed points at a Leap (901) whose Section was detached while only
    //    Leap 102 is fitted and online: escape must immediately activate 102 and never try 901.
    // 3) Live game error wording ("The module is offline: set_module_online first") counts as a
    //    permanent refusal so stale caches refresh on the first refusal.
    assert!(is_permanent_leap_refusal(&anyhow::anyhow!(
        "The module is offline: set_module_online first"
    )));

    struct SpareLeapsClient {
        inner: LeapGame,
        modules: Vec<Value>,
        activated: Vec<u64>,
        offlined: Vec<u64>,
        raid_on_trim: bool,
    }
    impl GhostClient for SpareLeapsClient {
        type Beside = <LeapGame as GhostClient>::Beside;
        async fn beside(&self) -> Result<Self::Beside> {
            self.inner.beside().await
        }
        async fn call(&mut self, command: &str, arguments: Value) -> Result<Value> {
            let id = arguments["module_id"].as_u64();
            if command == "set_module_online" {
                if let Some(mid) = id {
                    for m in &mut self.modules {
                        if m["module_id"].as_u64() == Some(mid) {
                            m["online"] = arguments["online"].clone();
                        }
                    }
                    if arguments["online"] == json!(false) {
                        self.offlined.push(mid);
                    }
                }
                self.inner
                    .mock
                    .set_default("list_modules", json!({"modules": self.modules}));
                self.inner
                    .mock
                    .set_default("set_module_online", json!({"ok": true}));
                if self.raid_on_trim {
                    self.inner.attackers = vec!["Armilla"];
                    self.inner.corruption = Some(Corruption::default());
                }
            }
            if command == "list_module_links" {
                let role = if arguments["source_id"] == json!(102) {
                    "linked"
                } else {
                    "full"
                };
                let links: Vec<Value> = self
                    .modules
                    .iter()
                    .filter(|m| {
                        m["type_name"]
                            .as_str()
                            .is_some_and(|n| n.contains("Booster"))
                    })
                    .map(|m| json!({"module_id": m["module_id"], "role": role}))
                    .collect();
                return Ok(json!({"modules": links}));
            }
            if command == "activate_module" {
                if let Some(mid) = id {
                    self.activated.push(mid);
                }
                if !self
                    .modules
                    .iter()
                    .any(|m| m["module_id"].as_u64() == id && m["online"] == json!(true))
                {
                    return Err(anyhow::anyhow!(GameError::new(
                        -32000,
                        "game_error",
                        "The module is offline: set_module_online first"
                    )));
                }
            }
            self.inner.call(command, arguments).await
        }
        async fn call_batch(&mut self, calls: &[(&str, Value)]) -> Result<Vec<Result<Value>>> {
            self.inner.call_batch(calls).await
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
        fn set_harmless(&self, ships: HashSet<String>) {
            self.inner.set_harmless(ships);
        }
        fn is_in_front(&self) -> Option<bool> {
            self.inner.is_in_front()
        }
        fn holds_lease(&self) -> bool {
            self.inner.holds_lease()
        }
        async fn try_claim(&mut self, controller_id: &str, ttl_seconds: u32) -> Result<Value> {
            self.inner.try_claim(controller_id, ttl_seconds).await
        }
        async fn release(&mut self) -> Result<()> {
            self.inner.release().await
        }
        async fn wait_event(&mut self, names: &[&str], timeout: Duration) -> Result<Option<Value>> {
            self.inner.wait_event(names, timeout).await
        }
    }

    // Case 1: travel trims 901 & 902 off (keeping linked 102), attack starts immediately while
    // session module cache still lists 901 first.
    {
        let mut game = game_beside_an_armilla();
        let begins = game.position;
        let mut modules = game.fitted();
        let at = modules
            .iter()
            .position(|m| m["module_id"] == json!(102))
            .unwrap();
        modules.insert(
            at,
            json!({"module_id": 902, "type_name": "Leap", "online": true, "slot_online": true}),
        );
        modules.insert(
            at,
            json!({"module_id": 901, "type_name": "Leap", "online": true, "slot_online": true}),
        );
        game.attackers = vec![];
        game.corruption = None;
        game.mock
            .set_default("list_modules", json!({"modules": modules}));
        let signals = Arc::clone(&game.signals);
        let mut client = SpareLeapsClient {
            inner: game,
            modules,
            activated: Vec::new(),
            offlined: Vec::new(),
            raid_on_trim: true,
        };
        let (dir, mut cfg) = in_folder("escape_right_after_trim");
        cfg.tick_interval = Duration::from_secs(1);
        cfg.max_ticks = 35;
        put_on_stack(
            &dir,
            &json!([{"do": "flight", "to": "point", "point": add(begins, [0.0, 0.0, 40_000.0]), "gap": 200.0}])
                .to_string(),
        );
        let options = RunOptions::by(LocalOverlay::default());
        Box::pin(run_arbiter_daemon_session(
            &mut client,
            &cfg,
            &options,
            0,
            signals,
            LeaseHeartbeat::new(),
        ))
        .await
        .unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(
            client.offlined,
            vec![901, 902],
            "travel trim must switch off unlinked spares 901 and 902"
        );
        assert!(
            !client.activated.iter().any(|&id| id == 901 || id == 902),
            "escape right after trim must never try offlined Leaps: {:?}",
            client.activated
        );
        assert!(
            client.activated.contains(&102),
            "escape right after trim must activate linked Leap 102: {:?}",
            client.activated
        );
        assert!(
            client.inner.engaged.first().is_some_and(|(t, _)| *t < 20.0),
            "escape right after trim must engage promptly, engaged={:?}",
            client.inner.engaged
        );
        assert!(
            norm(sub(client.inner.position, begins)) > 25_000.0,
            "escape right after trim must get away (> 25 km)"
        );
    }

    // Case 2: only Leap 102 is fitted and online, but Kept::leaps_trimmed remembers a detached
    // Section's Leap 901.
    {
        let mut game = game_beside_an_armilla();
        let begins = game.position;
        let modules = game.fitted();
        game.mock
            .set_default("list_modules", json!({"modules": modules}));
        game.kept().unwrap().leaps_trimmed =
            Some(("self-1".to_owned(), vec![901], Some(901), 1));
        let signals = Arc::clone(&game.signals);
        let mut client = SpareLeapsClient {
            inner: game,
            modules,
            activated: Vec::new(),
            offlined: Vec::new(),
            raid_on_trim: false,
        };
        let (dir, mut cfg) = in_folder("escape_stale_detached_leap");
        cfg.tick_interval = Duration::from_secs(1);
        cfg.max_ticks = 25;
        let options = RunOptions::by(LocalOverlay::default());
        Box::pin(run_arbiter_daemon_session(
            &mut client,
            &cfg,
            &options,
            0,
            signals,
            LeaseHeartbeat::new(),
        ))
        .await
        .unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            !client.activated.contains(&901),
            "escape must ignore stale detached Leap 901: {:?}",
            client.activated
        );
        assert!(
            client.activated.contains(&102),
            "escape must activate online Leap 102: {:?}",
            client.activated
        );
        assert!(
            client.inner.engaged.first().is_some_and(|(t, _)| *t < 15.0),
            "escape with stale detached memory must engage promptly, engaged={:?}",
            client.inner.engaged
        );
        assert!(
            norm(sub(client.inner.position, begins)) > 25_000.0,
            "escape with stale detached memory must get away (> 25 km)"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn shaded_ship_20km_outside_hollow_structure_leaps_toward_entrance_through_session() {
    let start = [1.0e9, 0.0, 0.0];
    let diag_dir = normalize([0.748, 0.354, -0.562]).unwrap();
    let entrance_pt = add(start, scale(diag_dir, 19_400.0));
    let ray_a = normalize([1.0, 1.0, -1.0]).unwrap();
    let ray_b = normalize([1.0, 0.0, -1.0]).unwrap();
    let creche_bbox = json!({"objects": [{
        "ball_id": "9001",
        "type_name": "Creche 01",
        "gap": 0.0,
        "radius": 47_673.0,
        "boxes": 30,
        "pieces": 30,
        "triangles": 400
    }]});

    // 1. Shaded ship 20 km outside hollow structure (inside its 47.7 km bounding ball), with
    //    flanking structure walls at 16-22 deg off-axis at 16 km and entrance wall 500 m behind
    //    target: both `leap: true` and normal `travel` through the session must Leap cleanly.
    for leap_flag in [Some(true), None] {
        let mut step = json!({"do": "flight", "to": "point", "point": entrance_pt, "gap": 100.0});
        if let Some(flag) = leap_flag {
            step["leap"] = json!(flag);
        }
        let mission = json!([step]).to_string();
        let mut game = LeapGame::new(start, entrance_pt, 0.0);
        game.set_leap_speed(4_000.0);
        game.players = vec![("Bystander", [start[0], 0.0, 100_000.0], [0.0; 3])];
        game.mock.set_default("list_collision_objects", creche_bbox.clone());
        game.rubble = vec![
            (add(start, scale(ray_a, 16_000.0)), 2_000.0),
            (add(start, scale(ray_b, 16_000.0)), 2_000.0),
            (add(start, scale(diag_dir, 20_500.0)), 600.0),
        ];
        let (_, log) = watch_game(&mut game, "outside_creche_approach_leap", 45, Some(&mission)).await;
        assert!(
            named(&log, "goal_failed").is_empty(),
            "leap={leap_flag:?}: shaded ship 20 km outside Creche must not fail: {:?}",
            named(&log, "goal_failed")
        );
        assert_eq!(
            named(&log, "mission_done").len(),
            1,
            "leap={leap_flag:?}: shaded ship 20 km outside Creche must finish travel"
        );
        assert!(
            !game.engaged.is_empty(),
            "leap={leap_flag:?}: expected Leap engagement toward structure entrance"
        );
        assert!(
            norm(sub(game.position, entrance_pt)) <= 200.0,
            "leap={leap_flag:?}: expected arrival 500 m before entrance, ended {:.0} m off",
            norm(sub(game.position, entrance_pt))
        );
    }

    // 2. Ship actually inside the bay between opposing walls (150 m left & right) still refuses.
    let mission = json!([{"do": "flight", "to": "point", "point": entrance_pt, "gap": 100.0, "leap": true}]).to_string();
    let mut inside = LeapGame::new(start, entrance_pt, 0.0);
    inside.set_leap_speed(4_000.0);
    inside.players = vec![("Bystander", [start[0], 0.0, 100_000.0], [0.0; 3])];
    inside.mock.set_default("list_collision_objects", creche_bbox);
    inside.rubble = vec![
        ([start[0] + 250.0, 0.0, 0.0], 100.0),
        ([start[0] - 250.0, 0.0, 0.0], 100.0),
    ];
    let (_, log_in) = watch_game(&mut inside, "inside_bay_refuses_leap", 10, Some(&mission)).await;
    let failed = named(&log_in, "goal_failed");
    assert!(
        failed.iter().any(|f| {
            f["error"]
                .as_str()
                .unwrap_or_default()
                .contains("inside an enclosing structure")
        }),
        "ship between bay walls must still refuse with leap_required: {failed:?}"
    );
    assert!(
        inside.engaged.is_empty() && inside.flown_from.is_empty(),
        "ship between bay walls must refuse before moving"
    );
}

#[tokio::test(start_paused = true)]
async fn replay_dec30_planned_flight_continuation_and_loss_forecast() {
    use ghost_world::safety_filter::{
        ProposedAction, SafetyCalibration, SafetyDecision, WorldState, evaluate_safety_filter,
    };

    let mut sublight_ship = WorldState::default().ship_params;
    sublight_ship.cruise_speed_mps = 78.0;
    sublight_ship.has_online_leap = false;

    // 1. 6:12 PM & 7:34 PM replays: continuing on a known path toward shade ahead (2,208 m at
    //    451.9 K vs 8,118 m shade behind, and 4,700 m raw fly_to at 490 K vs 4,700 m shade behind)
    //    is allowed by the Predictive Safety Filter instead of turning around.
    let cal = SafetyCalibration::default();
    let ws_612 = WorldState {
        pos: [1.0e9, 0.0, 0.0],
        vel: [0.0, 78.0, 0.0],
        speed_mps: 78.0,
        sun_pos: [0.0, 0.0, 0.0],
        external_k: 666.0,
        sunlit_external_k: 666.0,
        internal_k: 451.9,
        overheat_at_k: 500.0,
        atlas_shades: vec![[1.0e9, -8_118.0, 0.0]],
        ship_params: sublight_ship.clone(),
        planned_flight: Some(ghost_world::PlannedFlightPath {
            goal: [1.0e9, 2_208.0, 0.0],
            goal_in_shade: true,
            remaining_s: 2_208.0 / 78.0,
            peak_internal_k: 560.0,
            peak_grace: 0.25,
            expected_shell_injuries: 0.0,
            survives: true,
            leap_speed_mps: 0.0,
            max_shell_injuries: 0.0,
            initial_shell_points: 0.0,
            cap_recharge_mw: 0.0,
        }),
        ..WorldState::default()
    };
    let dec_612 = evaluate_safety_filter(
        &ws_612,
        &ProposedAction::PreemptibleStep {
            target_pos: Some([1.0e9, 2_208.0, 0.0]),
        },
        &cal,
    );
    assert!(
        matches!(dec_612, SafetyDecision::Allow { .. }),
        "6:12 PM replay (451.9 K, 2.2 km to shade vs 8.1 km behind) must continue: {dec_612:?}"
    );

    let ws_734 = WorldState {
        pos: [1.0e9, 0.0, 0.0],
        vel: [0.0, 78.0, 0.0],
        speed_mps: 78.0,
        sun_pos: [0.0, 0.0, 0.0],
        external_k: 666.0,
        sunlit_external_k: 666.0,
        internal_k: 490.0,
        overheat_at_k: 500.0,
        atlas_shades: vec![[1.0e9, -4_700.0, 0.0]],
        ship_params: sublight_ship,
        planned_flight: Some(ghost_world::PlannedFlightPath {
            goal: [1.0e9, 4_700.0, 0.0],
            goal_in_shade: true,
            remaining_s: 4_700.0 / 78.0,
            peak_internal_k: 625.0,
            peak_grace: 0.72,
            expected_shell_injuries: 0.0,
            survives: true,
            leap_speed_mps: 0.0,
            max_shell_injuries: 0.0,
            initial_shell_points: 0.0,
            cap_recharge_mw: 0.0,
        }),
        ..WorldState::default()
    };
    let dec_734 = evaluate_safety_filter(
        &ws_734,
        &ProposedAction::PreemptibleStep {
            target_pos: Some([1.0e9, 4_700.0, 0.0]),
        },
        &cal,
    );
    assert!(
        matches!(dec_734, SafetyDecision::Allow { .. }),
        "7:34 PM replay (490 K raw fly_to, 4.7 km to shade vs 4.7 km behind) must continue: {dec_734:?}"
    );

    // 2. Look-back 845 (7:00 PM) + loss_forecast fields (injury_s, shade_s, planned_arrival_s,
    //    predicted_peak_k): holds back alarm when scheduled shaded Leap has left_s > shade_s + 60 s,
    //    reports injury_s + shade_s + unified left_s when an unscheduled hot ship needs an alert,
    //    and emits planned_arrival_s ONLY when goal_in_shade is true.
    let lf_dir = temp_dir("dec30_loss_forecast");
    let lf_path = lf_dir.join("lf.ndjson");
    let lf_sink = crate::telemetry::LogSink::spawn(&lf_path, "test").unwrap();
    let mut lf_atlas = Atlas::default();
    lf_atlas.system_mut(1).record_verified_shade(
        serde_json::from_value(json!({
            "point": [1.0e9, 1_500.0, 0.0],
            "external_k": 2.7,
            "verified_ms": 1,
        }))
        .unwrap(),
    );
    let lf_opts = RunOptions {
        atlas: Some(lf_atlas),
        log: Some(lf_sink.clone()),
        ..RunOptions::default()
    };
    let hot_snap = crate::safety::snapshot_from_values(
        &json!({"in_space": true, "solar_system_id": 1, "position": [1.0e9, 0.0, 0.0], "speed": 61.35, "max_speed": 61.35}),
        &json!({"external": 666.0, "internal": 505.0, "overheat_at": 500.0}),
        &json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
        &json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 800.0}),
        &json!({"ships": []}),
        &SafetyLimits::default(),
    );
    // 2a. With an active on-schedule shaded Leap plan whose left_s > shade_s + 60 s, held back.
    *lf_opts.planned_flight.lock().unwrap() = Some(ghost_world::PlannedFlightPath {
        goal: [1.0e9, 20_000.0, 0.0],
        goal_in_shade: true,
        remaining_s: 15.0,
        peak_internal_k: 515.0,
        peak_grace: 0.15,
        expected_shell_injuries: 0.0,
        survives: true,
        leap_speed_mps: 2_000.0,
        max_shell_injuries: 0.0,
        initial_shell_points: 0.0,
        cap_recharge_mw: 0.0,
    });
    lf_opts.loss_forecast.lock().unwrap().update_step_heat(&hot_snap, &lf_opts);
    lf_sink.flush();
    assert!(
        named(&decisions(&lf_path), "loss_forecast").is_empty(),
        "Look-back 845: safe on-schedule shaded flight must not emit a false mortal alarm"
    );

    // 2b. With a sunny goal (goal_in_shade == false), planned_arrival_s MUST be omitted (None).
    *lf_opts.planned_flight.lock().unwrap() = Some(ghost_world::PlannedFlightPath {
        goal: [1.0e9, 20_000.0, 0.0],
        goal_in_shade: false,
        remaining_s: 15.0,
        peak_internal_k: 540.0,
        peak_grace: 0.25,
        expected_shell_injuries: 0.0,
        survives: true,
        leap_speed_mps: 2_000.0,
        max_shell_injuries: 0.0,
        initial_shell_points: 0.0,
        cap_recharge_mw: 0.0,
    });
    let mut sunny_snap = hot_snap.clone();
    sunny_snap.heat_grace = 0.82;
    lf_opts.loss_forecast.lock().unwrap().update_step_heat(&sunny_snap, &lf_opts);
    lf_sink.flush();
    let sunny_recs = named(&decisions(&lf_path), "loss_forecast");
    assert_eq!(sunny_recs.len(), 1, "expected 1 heat loss_forecast for sunny goal: {sunny_recs:?}");
    assert!(
        sunny_recs[0].get("planned_arrival_s").is_none() || sunny_recs[0]["planned_arrival_s"].is_null(),
        "planned_arrival_s must be omitted when goal_in_shade is false: {:?}",
        sunny_recs[0]
    );
    assert!(sunny_recs[0]["injury_s"].is_number(), "injury_s missing: {:?}", sunny_recs[0]);
    assert!(sunny_recs[0]["shade_s"].is_number(), "shade_s missing: {:?}", sunny_recs[0]);
    assert!(sunny_recs[0]["left_s"].is_number(), "left_s missing: {:?}", sunny_recs[0]);

    // 2c. With a shaded goal that is NOT within grace budget (so alert fires), planned_arrival_s is populated.
    let lf_dir2 = temp_dir("dec30_loss_forecast_shaded");
    let lf_path2 = lf_dir2.join("lf2.ndjson");
    let lf_sink2 = crate::telemetry::LogSink::spawn(&lf_path2, "test").unwrap();
    let lf_opts2 = RunOptions {
        log: Some(lf_sink2.clone()),
        ..RunOptions::default()
    };
    *lf_opts2.planned_flight.lock().unwrap() = Some(ghost_world::PlannedFlightPath {
        goal: [1.0e9, 20_000.0, 0.0],
        goal_in_shade: true,
        remaining_s: 15.0,
        peak_internal_k: 540.0,
        peak_grace: 0.25,
        expected_shell_injuries: 0.0,
        survives: true,
        leap_speed_mps: 2_000.0,
        max_shell_injuries: 0.0,
        initial_shell_points: 0.0,
        cap_recharge_mw: 0.0,
    });
    lf_opts2.loss_forecast.lock().unwrap().update_step_heat(&sunny_snap, &lf_opts2);
    lf_sink2.flush();
    let shaded_recs = named(&decisions(&lf_path2), "loss_forecast");
    let _ = std::fs::remove_dir_all(&lf_dir);
    let _ = std::fs::remove_dir_all(&lf_dir2);
    assert_eq!(shaded_recs.len(), 1, "expected 1 heat loss_forecast for hot shaded flight: {shaded_recs:?}");
    assert!(
        shaded_recs[0]["planned_arrival_s"].is_number(),
        "planned_arrival_s must be reported when goal_in_shade is true: {:?}",
        shaded_recs[0]
    );
    assert!(shaded_recs[0]["injury_s"].is_number(), "injury_s missing: {:?}", shaded_recs[0]);
    assert!(shaded_recs[0]["left_s"].is_number(), "left_s missing: {:?}", shaded_recs[0]);
}

#[tokio::test(start_paused = true)]
async fn planned_flight_clears_after_direct_travel_and_rejects_stale_or_unsafe_plans() {
    use ghost_world::safety_filter::{
        BackupPlan, BackupPrimitive, ChainState, ProposedAction, RolloutOutcome, SafetyCalibration,
        SafetyDecision, WorldState, evaluate_safety_filter,
    };

    // 1. After a 1-hop direct sunlit travel completes Ok, RunOptions::planned_flight must be
    //    cleared back to None (via PlannedFlightGuard) so later sunlit heat escapes & alarms fire.
    let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [500_000.0, 0.0, 9e4], 0.0);
    game.rock = Some(([500_000.0, 0.0, 20_000.0], 200.0));
    (game.sun_k, game.sunny_k, game.shade_k) = (560.0, 200.0, 2.7);
    let opts = RunOptions::default();
    let mut ctx = crate::exec::ExecContext::new(0.0, &opts);
    let goal = [500_000.0, 0.0, 15_000.0];
    crate::exec::nav::travel_point_multihop(&mut game, goal, 500.0, &mut ctx)
        .await
        .expect("1-hop direct sunlit travel must succeed");
    assert!(
        opts.planned_flight.lock().unwrap().is_none(),
        "options.planned_flight must be None after 1-hop direct sunlit travel completes"
    );

    // 2. A stale PlannedFlightPath (peak_grace 0.25) MUST NOT bypass safety checks when live
    //    heat_grace >= 0.85 or heat_triggered == true (backup.rs, gate.rs, arbiter.rs, loss_forecast),
    //    and a ship stalled against a wall at 0 m/s breaks off while a ship 400 m (6 s) before its
    //    shaded goal at 78 m/s continues straight into shade.
    let stale_plan = ghost_world::PlannedFlightPath {
        goal: [1.0e9, 10_000.0, 0.0],
        goal_in_shade: true,
        remaining_s: 15.0,
        peak_internal_k: 540.0,
        peak_grace: 0.25,
        expected_shell_injuries: 0.0,
        survives: true,
        leap_speed_mps: 0.0,
        max_shell_injuries: 0.0,
        initial_shell_points: 0.0,
        cap_recharge_mw: 0.0,
    };
    let cal = SafetyCalibration::default();
    for (label, grace, triggered) in [("high_grace", 0.85, false), ("triggered", 1.0, true)] {
        let mut ws = WorldState {
            pos: [1.0e9, 0.0, 0.0],
            sun_pos: [0.0, 0.0, 0.0],
            external_k: 666.0,
            sunlit_external_k: 666.0,
            internal_k: 520.0,
            overheat_at_k: 500.0,
            heat_grace: grace,
            heat_triggered: triggered,
            atlas_shades: vec![[1.0e9, -1_500.0, 0.0]],
            planned_flight: Some(stale_plan.clone()),
            ..WorldState::default()
        };
        ws.ship_params.has_online_leap = false;
        let dec = evaluate_safety_filter(
            &ws,
            &ProposedAction::PreemptibleStep {
                target_pos: Some(stale_plan.goal),
            },
            &cal,
        );
        assert!(
            !matches!(dec, SafetyDecision::Allow { .. }),
            "{label}: stalled/stale planned_flight 10 km from goal must not Allow when 1.5 km shade is safer: {dec:?}"
        );

        let mut snap = crate::safety::snapshot_from_values(
            &json!({"in_space": true, "solar_system_id": 1, "position": [1.0e9, 0.0, 0.0], "speed": 61.35}),
            &json!({"external": 666.0, "internal": 520.0, "overheat_at": 500.0}),
            &json!({"shell_points": 0.0, "shell_points_cap": 100.0, "heat": {"grace": grace, "triggered": triggered}}),
            &json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 800.0}),
            &json!({"ships": []}),
            &SafetyLimits::default(),
        );
        snap.heat_grace = grace;
        snap.heat_triggered = triggered;
        let verdict = crate::exec::gate::evaluate_step_safety_with_plan(
            &snap,
            0.0,
            &SafetyLimits::default(),
            None,
            None,
            Some(&stale_plan),
        );
        assert!(
            !verdict.is_safe(),
            "{label}: gate must not trust stale planned_flight when live heat diverged: {verdict:?}"
        );

        let lf_dir = temp_dir(&format!("stale_plan_lf_{label}"));
        let lf_path = lf_dir.join("lf.ndjson");
        let lf_sink = crate::telemetry::LogSink::spawn(&lf_path, "test").unwrap();
        let lf_opts = RunOptions {
            log: Some(lf_sink.clone()),
            ..RunOptions::default()
        };
        *lf_opts.planned_flight.lock().unwrap() = Some(stale_plan.clone());
        lf_opts.loss_forecast.lock().unwrap().update_step_heat(&snap, &lf_opts);
        lf_sink.flush();
        let lf_recs = named(&decisions(&lf_path), "loss_forecast");
        let _ = std::fs::remove_dir_all(&lf_dir);
        assert_eq!(
            lf_recs.len(),
            1,
            "{label}: loss_forecast must fire when live heat diverged from stale plan: {lf_recs:?}"
        );
    }

    // 2b. 400 m (6 s) before shaded goal at 0.65 grace while flying at 78 m/s, live remaining
    //     forecast continues into shade instead of turning around to a distant shade 180 km away
    //     (routes 0/116/137), while a ship pinned at 0 m/s against a wall (even 200 m or 3 km from
    //     goal) breaks off to nearby shade.
    let mut near_shade_ws = WorldState {
        pos: [1.0e9, 9_600.0, 0.0],
        vel: [0.0, 78.0, 0.0],
        speed_mps: 78.0,
        sun_pos: [0.0, 0.0, 0.0],
        external_k: 673.0,
        sunlit_external_k: 673.0,
        internal_k: 610.0,
        overheat_at_k: 500.0,
        heat_grace: 0.65,
        heat_triggered: false,
        atlas_shades: vec![[1.0e9, -180_000.0, 0.0]],
        planned_flight: Some(stale_plan.clone()),
        ..WorldState::default()
    };
    near_shade_ws.ship_params.has_online_leap = true;
    let dec_near = evaluate_safety_filter(
        &near_shade_ws,
        &ProposedAction::PreemptibleStep {
            target_pos: Some(stale_plan.goal),
        },
        &cal,
    );
    assert!(
        matches!(dec_near, SafetyDecision::Allow { .. }),
        "ship 400 m before its shaded goal at 78 m/s must continue into shade instead of turning around: {dec_near:?}"
    );

    for (label, pos_y, shade_y) in [
        ("wall_stuck_3km", 7_000.0, 6_000.0),
        ("wall_stuck_200m", 9_800.0, 8_800.0),
    ] {
        let mut wall_stuck_ws = WorldState {
            pos: [1.0e9, pos_y, 0.0],
            vel: [0.0, 0.0, 0.0],
            speed_mps: 0.0,
            sun_pos: [0.0, 0.0, 0.0],
            external_k: 673.0,
            sunlit_external_k: 673.0,
            internal_k: 610.0,
            overheat_at_k: 500.0,
            heat_grace: 0.65,
            heat_triggered: false,
            atlas_shades: vec![[1.0e9, shade_y, 0.0]],
            planned_flight: Some(stale_plan.clone()),
            ..WorldState::default()
        };
        wall_stuck_ws.ship_params.has_online_leap = false;
        let dec_stuck = evaluate_safety_filter(
            &wall_stuck_ws,
            &ProposedAction::PreemptibleStep {
                target_pos: Some(stale_plan.goal),
            },
            &cal,
        );
        assert!(
            matches!(dec_stuck, SafetyDecision::PreemptForBackup { .. }),
            "{label}: ship pinned at 0 m/s against a wall must break off to 1 km shade: {dec_stuck:?}"
        );
    }

    // 2c. A ship accelerating into a planned 120 km Leap at 200 m/s (between 1.5x cruise and the
    //     500 m/s `leaping` threshold) must be judged by the planned Leap, not as coasting down
    //     to sublight engines over 120 km.
    let accel_leap_plan = ghost_world::PlannedFlightPath {
        goal: [1.0e9, 120_000.0, 0.0],
        goal_in_shade: true,
        remaining_s: 60.0,
        peak_internal_k: 560.0,
        peak_grace: 0.35,
        expected_shell_injuries: 0.0,
        survives: true,
        leap_speed_mps: 2_100.0,
        max_shell_injuries: 0.0,
        initial_shell_points: 0.0,
        cap_recharge_mw: 0.0,
    };
    let mut accel_leap_ws = WorldState {
        pos: [1.0e9, 0.0, 0.0],
        vel: [0.0, 200.0, 0.0],
        speed_mps: 200.0,
        leaping: false,
        sun_pos: [0.0, 0.0, 0.0],
        external_k: 666.0,
        sunlit_external_k: 666.0,
        internal_k: 350.0,
        overheat_at_k: 500.0,
        heat_grace: 0.0,
        heat_triggered: false,
        cap_mj: 250.0,
        cap_max_mj: 250.0,
        atlas_shades: vec![[1.0e9, -2_000.0, 0.0]],
        planned_flight: Some(accel_leap_plan.clone()),
        ..WorldState::default()
    };
    accel_leap_ws.ship_params.has_online_leap = true;
    accel_leap_ws.ship_params.leap_speed_mps = 2_100.0;
    let live_accel = accel_leap_plan.live_remaining(&accel_leap_ws, &cal);
    assert!(
        live_accel.remaining_s < 120.0 && live_accel.new_shell_injuries == 0.0,
        "200 m/s accelerating Leap must be judged by the Leap, not 1500+ s sublight crawl: {live_accel:?}"
    );
    let dec_accel = evaluate_safety_filter(
        &accel_leap_ws,
        &ProposedAction::PreemptibleStep {
            target_pos: Some(accel_leap_plan.goal),
        },
        &cal,
    );
    assert!(
        matches!(dec_accel, SafetyDecision::Allow { .. }),
        "200 m/s accelerating Leap to shade must Allow instead of breaking off: {dec_accel:?}"
    );

    // 3. An unsafe/fatal PlannedFlightPath (survives=false, expected_shell_injuries=100) MUST NOT
    //    suppress heat escape in arbiter::escape_needed on ChainState::Closed.
    let fatal_snap = crate::safety::snapshot_from_values(
        &json!({"in_space": true, "solar_system_id": 1, "position": [1.0e9, 0.0, 0.0], "speed": 61.35}),
        &json!({"external": 666.0, "internal": 510.0, "overheat_at": 500.0}),
        &json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
        &json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 800.0}),
        &json!({"ships": []}),
        &SafetyLimits::default(),
    );
    let mut fatal_ws = fatal_snap.to_world_state(&[]);
    fatal_ws.planned_flight = Some(ghost_world::PlannedFlightPath {
        goal: [1.0e9, 50_000.0, 0.0],
        goal_in_shade: false,
        remaining_s: 800.0,
        peak_internal_k: 690.0,
        peak_grace: 1.0,
        expected_shell_injuries: 100.0,
        survives: false,
        leap_speed_mps: 0.0,
        max_shell_injuries: 0.0,
        initial_shell_points: 0.0,
        cap_recharge_mw: 0.0,
    });
    let closed_world = crate::arbiter::ArbiterWorld {
        tick: 1,
        now_ms: 1_000,
        snap: fatal_snap,
        ws: fatal_ws,
        chain_state: ChainState::Closed {
            best_backup: BackupPlan {
                primitive: BackupPrimitive::Hold,
                use_thermal_salve: false,
                recharge_to_mj: None,
                outcome: RolloutOutcome {
                    survived_to_safe: true,
                    arrives_alive: true,
                    survival_time_s: 300.0,
                    is_hold: true,
                    new_shell_injuries: 0.0,
                    hull_lost_frac: 0.0,
                    salves_used: 0,
                    time_to_safe_s: 0.0,
                    peak_heat_grace: 0.0,
                    peak_internal_k: 510.0,
                    end_cap_mj: 250.0,
                    certified: true,
                    in_kill_zone: false,
                    from_atlas_fallback: false,
                },
            },
            reason: "closed".into(),
        },
        industry: Default::default(),
        fitted_leap_id: None,
        fitted_weapon_id: None,
        fitted_weapon_range_m: 0.0,
        fitted_weapon_aimed: false,
        has_cast_gear: false,
        craft_held_reason: None,
        ship_is_busy: true,
        active_duel_assessment: None,
        active_feral_fight: None,
        feral_must_escape: false,
    };
    assert!(
        crate::arbiter::escape_needed(&closed_world, 0.0, &SafetyLimits::default()),
        "unsafe/fatal planned_flight must not suppress heat escape on ChainState::Closed"
    );
}

#[tokio::test(start_paused = true)]
async fn closed_hall_580m_inside_giant_hollow_is_detected_indoors_while_far_outside_stays_outdoors() {
    // Proof for #92: is_enclosed_by_walls_near_structure probes out to DEPARTURE_LANE_LOOK_M (2 km)
    // so a closed hall with walls 580 m off on all 26 rays inside a giant hollow bounding sphere is
    // detected as indoors by detect_inside_enclosing_structure, while a ship 20 km outside remains
    // outdoors.
    struct HallLookClient {
        inner: MockClient,
        wall_m: Option<f64>,
        reaches: Vec<f64>,
    }
    impl GhostClient for HallLookClient {
        type Beside = <MockClient as GhostClient>::Beside;
        async fn beside(&self) -> Result<Self::Beside> {
            self.inner.beside().await
        }
        async fn call(&mut self, command: &str, arguments: Value) -> Result<Value> {
            if command == "look_around" {
                let reach = arguments["reach"].as_f64().unwrap_or(0.0);
                self.reaches.push(reach);
                let mut looks = Vec::with_capacity(26);
                for dx in [-1, 0, 1] {
                    for dy in [-1, 0, 1] {
                        for dz in [-1, 0, 1] {
                            if dx == 0 && dy == 0 && dz == 0 {
                                continue;
                            }
                            let dir = normalize([dx as f64, dy as f64, dz as f64]).unwrap();
                            let dist = self
                                .wall_m
                                .filter(|&w| reach >= w)
                                .map(Value::from)
                                .unwrap_or(Value::Null);
                            looks.push(json!({
                                "direction": dir,
                                "distance": dist,
                            }));
                        }
                    }
                }
                return Ok(json!({"looks": looks}));
            }
            self.inner.call(command, arguments).await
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
        fn set_harmless(&self, ships: HashSet<String>) {
            self.inner.set_harmless(ships);
        }
        fn is_in_front(&self) -> Option<bool> {
            self.inner.is_in_front()
        }
        fn holds_lease(&self) -> bool {
            self.inner.holds_lease()
        }
        async fn try_claim(&mut self, controller_id: &str, ttl_seconds: u32) -> Result<Value> {
            self.inner.try_claim(controller_id, ttl_seconds).await
        }
        async fn release(&mut self) -> Result<()> {
            self.inner.release().await
        }
        async fn wait_event(&mut self, names: &[&str], timeout: Duration) -> Result<Option<Value>> {
            self.inner.wait_event(names, timeout).await
        }
    }

    let creche_bbox = json!({"objects": [{
        "ball_id": "9001",
        "type_name": "Creche 01",
        "gap": 0.0,
        "radius": 47_000.0,
        "boxes": 30,
        "pieces": 30,
    }]});

    let snap = SafetySnapshot {
        in_space: true,
        solar_system_id: 1,
        position: Some([1.0e9, 0.0, 0.0]),
        external_k: 2.7,
        speed: 0.0,
        ..crate::arbiter::tests::ship_at_rest()
    };

    // 1. Closed hall with walls 580 m off on all 26 rays inside the 47 km bounding ball -> indoors.
    let mut hall_inner = MockClient::new();
    hall_inner.set_default("list_collision_objects", creche_bbox.clone());
    let mut hall_client = HallLookClient {
        inner: hall_inner,
        wall_m: Some(580.0),
        reaches: Vec::new(),
    };
    let (dir1, cfg1) = in_folder("closed_hall_580m");
    let options = RunOptions::by(LocalOverlay::default());
    let stack1 = StackWatch::new(cfg1.stack_file.clone());
    let mut session1 = Session::begin(
        &mut hall_client,
        Some(&cfg1),
        stack1,
        &options,
        0,
        Arc::new(EventSignals::default()),
        LeaseHeartbeat::new(),
    )
    .await;
    session1.escape.active = true;
    let indoors = session1
        .detect_inside_enclosing_structure(&snap, false, true)
        .await;
    drop(session1);
    let _ = std::fs::remove_dir_all(&dir1);
    assert!(
        indoors,
        "closed hall with walls 580 m off on all 26 rays must be detected as indoors"
    );
    assert!(
        hall_client.reaches.iter().any(|&r| r >= 2_000.0),
        "is_enclosed_by_walls_near_structure must probe at least 2 km, got {:?}",
        hall_client.reaches
    );

    // 2. Ship 20 km outside all walls inside the 47 km bounding ball (all 26 rays free within 2 km)
    //    -> outdoors.
    let mut open_inner = MockClient::new();
    open_inner.set_default("list_collision_objects", creche_bbox);
    let mut open_client = HallLookClient {
        inner: open_inner,
        wall_m: None,
        reaches: Vec::new(),
    };
    let (dir2, cfg2) = in_folder("far_outside_giant_hollow");
    let stack2 = StackWatch::new(cfg2.stack_file.clone());
    let mut session2 = Session::begin(
        &mut open_client,
        Some(&cfg2),
        stack2,
        &options,
        0,
        Arc::new(EventSignals::default()),
        LeaseHeartbeat::new(),
    )
    .await;
    session2.escape.active = true;
    let outside_indoors = session2
        .detect_inside_enclosing_structure(&snap, false, true)
        .await;
    drop(session2);
    let _ = std::fs::remove_dir_all(&dir2);
    assert!(
        !outside_indoors,
        "ship 20 km outside all walls inside giant hollow ball must remain outdoors"
    );
}

#[tokio::test(start_paused = true)]
async fn heat_escape_resumes_non_flight_step_when_shell_heat_clears_and_sunlit_flight_still_checks_heat() {
    // 1. A ship that fled from heat into shade resumes a non-flying step as soon as
    //    heat_triggered is false, heat_grace is 0, and internal_k < overheat_at_k, without
    //    waiting to deep-cool down to 50 K.
    let start = [1.5e10, 0.0, 0.0];
    let shade = [1.5e10, 20_000.0, 0.0];
    let dir = temp_dir("heat_escape_shell_clear");
    let mut sunlight = gmind_testgame::Sunlight::of(681.0, start, 540.0);
    sunlight.grace = 0.50;
    sunlight.injures = true;
    sunlight.shades = vec![(shade, 700.0)];

    let mut atlas = ghost_world::Atlas::default();
    let sys = atlas.system_mut(SYS_A);
    sys.record_stars(&[[0.0; 3]], 1_000);
    sys.frostline_m = Some(sunlight.frostline_m);
    sys.shades.push(ghost_world::atlas::AtlasShade {
        point: shade,
        occluder_ball_id: "rock-shade".into(),
        occluder_type_name: "Asteroid".into(),
        external_k: 2.7,
        verified_ms: 1_000,
        notes: String::new(),
    });
    atlas.save(&dir.join("atlas.json")).unwrap();

    let non_flight = json!([{"do": "set_module_online", "module": "Leap", "online": true}]).to_string();
    put_all_on_stack(&dir, &[("non_flight", non_flight)]);
    let mut game = LeapGame::new(start, shade, 0.0);
    game.sunlight = Some(sunlight);
    game.mock.set_default("set_module_online", json!({"ok": true}));
    game.may_wait_s = f64::INFINITY;
    // 70 s is long enough to Leap to shade (~12 s), cool below 500 K (~6 s), drain heat_grace
    // from ~0.69 to 0 (~31 s), and finish the non-flight step while still well above 100 K,
    // whereas deep-cooling to 50 K (tau=48 s, ~128 s total) would still be held in Cooldown.
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 70, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);

    let sun_end = game.sunlight.unwrap();
    assert!(
        !escapes(&log).is_empty(),
        "hot sunlit ship must enter heat escape: {:?}",
        escapes(&log)
    );
    assert!(sun_end.shaded(game.position), "ship must end in shade: {:?}", game.position);
    assert!(
        !sun_end.injures && sun_end.grace <= 0.0 && sun_end.internal_k < 500.0,
        "Shell heat effect must be over below overheat: k={:.1} grace={:.2} injures={}",
        sun_end.internal_k,
        sun_end.grace,
        sun_end.injures
    );
    assert!(
        sun_end.internal_k > 100.0,
        "non-flight step must complete while still warm (above 100 K), not after deep-cooling to 50 K: {:.1} K",
        sun_end.internal_k
    );
    assert_eq!(
        named(&log, "mission_done").len(),
        1,
        "non-flight step must complete once Shell heat effect ends: {log:?}"
    );
    let mode_events = named(&log, "mode");
    assert!(
        mode_events.iter().any(|m| m["from"] == "Escape" && m["to"] != "Escape"),
        "expected Escape to resolve back to normal mode: {mode_events:?}"
    );

    // 2. A hot ship without Leap that escapes into shade and then has an 8.2 km engine route
    //    through 681 K sun waits in shade to cool enough for the route, flies through the sun,
    //    finishes the mission, and takes 0 Shell injuries.
    let near_shade = [1.5e10, 1_000.0, 0.0];
    let route_dest = [1.5e10, 9_200.0, 0.0];
    let dir_route = temp_dir("heat_escape_then_engine_route");
    let mut sun_route = gmind_testgame::Sunlight::of(681.0, start, 520.0);
    sun_route.grace = 0.40;
    // Shade at route_dest keeps the ship cool during trailing session ticks after mission_done,
    // while leaving route_dest out of atlas_route so pre-flight checks treat the leg as sunlit.
    sun_route.shades = vec![(near_shade, 700.0), (route_dest, 700.0)];
    let mut atlas_route = ghost_world::Atlas::default();
    let sys_route = atlas_route.system_mut(SYS_A);
    sys_route.record_stars(&[[0.0; 3]], 1_000);
    sys_route.frostline_m = Some(sun_route.frostline_m);
    sys_route.record_verified_shade(
        serde_json::from_value(json!({"point": near_shade, "external_k": 2.7, "verified_ms": 1_000}))
            .unwrap(),
    );
    atlas_route.save(&dir_route.join("atlas.json")).unwrap();
    let route_mission = json!([{"do": "flight", "to": "point", "point": route_dest, "gap": 50}]).to_string();
    put_all_on_stack(&dir_route, &[("sunlit_route", route_mission)]);
    let mut game_route = LeapGame::new(start, route_dest, 0.0);
    game_route.sunlight = Some(sun_route);
    let bare = json!({"ship_powered": true, "modules": []});
    game_route.mock.set_default("list_modules", bare.clone());
    game_route.mock.set_default("list_abilities", bare.clone());
    game_route.may_wait_s = f64::INFINITY;
    let (_, log_route) = Box::pin(watch_session(&mut game_route, &dir_route, 260, None))
        .await
        .unwrap();
    let _ = std::fs::remove_dir_all(&dir_route);
    assert!(
        !escapes(&log_route).is_empty(),
        "hot sunlit ship must escape into shade first: {:?}",
        escapes(&log_route)
    );
    assert!(
        named(&log_route, "goal_failed").is_empty(),
        "post-escape engine route feasible after shade cooling must not fail too_hot: {:?}",
        named(&log_route, "goal_failed")
    );
    assert_eq!(
        named(&log_route, "mission_done").len(),
        1,
        "post-escape engine route must cool in shade and complete: {log_route:?}"
    );
    assert!(
        norm(sub(game_route.position, route_dest)) <= 100.0,
        "ship must arrive at engine route destination, ended at {:?}",
        game_route.position
    );
    assert_eq!(
        game_route.sunlight.unwrap().injuries.floor(),
        0.0,
        "post-escape engine route must cool enough to take 0 Shell injuries"
    );

    // 3. Starting from shade while still warm (460 K, heat_triggered=false, heat_grace=0.0):
    //    (a) a 12 km sublight flight into 681 K sun without Leap (infeasible even from cold) is
    //        still refused too_hot by its own pre-flight check before leaving shade;
    let dir2 = temp_dir("warm_shade_sunlit_sublight");
    atlas.save(&dir2.join("atlas.json")).unwrap();
    let sunlit_sublight_dest = [1.5e10, 32_000.0, 0.0];
    let sublight_mission = json!({
        "format": 1,
        "max_shell_injuries": 0.0,
        "steps": [{"do": "flight", "to": "point", "point": sunlit_sublight_dest, "gap": 50}]
    })
    .to_string();
    put_all_on_stack(&dir2, &[("sunlit_sublight", sublight_mission)]);
    let mut sun2 = gmind_testgame::Sunlight::of(681.0, start, 460.0);
    sun2.shades = vec![(shade, 700.0)];
    let mut game2 = LeapGame::new(shade, sunlit_sublight_dest, 0.0);
    game2.sunlight = Some(sun2);
    game2.mock.set_default("list_modules", bare.clone());
    game2.mock.set_default("list_abilities", bare);
    game2.may_wait_s = f64::INFINITY;
    let (_, log2) = Box::pin(watch_session(&mut game2, &dir2, 20, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir2);
    let failed2 = named(&log2, "goal_failed");
    assert!(
        failed2.iter().any(|f| {
            let err = f["error"].as_str().unwrap_or_default();
            err.contains("too_hot") || err.contains("no safe shade chain")
        }),
        "infeasible warm-in-shade sublight flight into 681 K sun must be refused by its heat check: {failed2:?}"
    );
    assert!(
        game2.flown_from.is_empty(),
        "refused warm-in-shade sublight flight must not leave shade"
    );

    //    (b) a Leap flight into 681 K sun from warm shade (460 K, grace=0, triggered=false) plans
    //        a cooling dwell in shade (`start_dwell_s > 0.5`) before leaving.
    let sunlit_leap_dest = [1.5e10, 20_000.0 + 190_000.0, 0.0];
    let mut ship_params = ghost_world::safety_filter::WorldState::default().ship_params;
    ship_params.leap_speed_mps = 2_078.0;
    let thermal = ghost_world::thermal::ThermalModel {
        sunlit_external_k: 681.0,
        tau_heat_s: 48.0,
        tau_cool_s: 48.0,
        ..ghost_world::thermal::ThermalModel::default()
    };
    let plan = ghost_world::route_opt::plan_flight(&ghost_world::route_opt::FlightPlanRequest {
        start: shade,
        goal: sunlit_leap_dest,
        goal_label: "sunlit_dest",
        goal_in_shade: false,
        start_in_shade: true,
        candidate_shades: &[shade],
        shadows: None,
        ship: &ship_params,
        thermal: &thermal,
        initial_internal_k: 460.0,
        initial_grace: 0.0,
        initial_heat_triggered: false,
        initial_shell_points: 0.0,
        shell_points_cap: 100.0,
        overheat_at_k: 500.0,
        max_total_salves: 0,
        max_peak_grace: ghost_world::thermal::SAFE_PEAK_GRACE,
        max_shell_injuries: 0.0,
        desired_gap_m: 1_000.0,
        allow_leap: true,
        min_leap_m: ghost_world::safety_filter::BACKUP_LEAP_MIN_DISTANCE_M,
        escape_cap_reserve_mj: Some(ship_params.cap_max_mj * 0.08),
    });
    assert!(
        plan.reachable && plan.start_dwell_s > 0.5,
        "warm-in-shade sunlit Leap must plan a pre-departure cooling dwell in shade: {plan:?}"
    );
}

#[tokio::test(start_paused = true)]
async fn fast_leap_14kmps_heat_escapes_settle_in_shade_without_ping_pong_or_injury() {
    use ghost_world::atlas::AtlasShade;
    use gmind_testgame::Sunlight;

    thread_local! {
        static WALL_Y: std::cell::Cell<f64> = const { std::cell::Cell::new(f64::INFINITY) };
    }
    fn next(seed: &mut u64) -> f64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed % 1_000_003) as f64 / 1_000_003.0
    }
    fn pick(seed: &mut u64, of: &[f64]) -> f64 {
        of[((next(seed) * of.len() as f64) as usize).min(of.len() - 1)]
    }

    // Proof cases for #74 (74, 104, 134, 152), wall-panic cases (9, 41, 150, 221), review
    // regression cases (34, 46, 70, 161, 170, 190), #183 sublight-vs-Leap refinement cases
    // (142, 296, 376, 421, 425, 448), additional 14 km/s cases, and 2/6 km/s cases.
    // Case 130 has a wall blocking its closer shade under 681 K sun (15 injuries, 1 Leap, resting
    // in shade, down from 185 injuries / 125 Leaps); all other listed cases settle with 0 injuries.
    for case in [
        74u64, 104, 134, 152, 9, 27, 28, 34, 41, 46, 70, 87, 123, 130, 132, 142, 150, 161, 170,
        190, 205, 221, 296, 376, 421, 425, 448, 0, 6, 15,
    ] {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64.wrapping_mul(case + 1) | 1;
        for _ in 0..5 {
            next(&mut seed);
        }
        let s = &mut seed;
        let apart = pick(s, &[2_600.0, 3_800.0, 5_200.0, 7_000.0, 11_000.0]);
        let radius = pick(s, &[120.0, 300.0, 800.0]);
        let part = 0.15 + 0.7 * next(s);
        let inside_k = pick(s, &[300.0, 420.0, 480.0, 495.0]);
        let grace = pick(s, &[0.0, 0.0, 0.4]);
        let leap = pick(s, &[2_061.0, 6_000.0, 14_000.0]);
        let cruise = pick(s, &[45.0, 61.35, 77.7]);
        let released = pick(s, &[0.0, 0.12, 0.25]);
        let sun = pick(s, &[560.0, 666.0, 681.0]);
        let wall_at = pick(s, &[0.0, 0.0, 0.5, 0.9]);
        let slant = pick(s, &[0.0, 0.0, 2_000.0]);
        let start = [1.5e10, 0.0, 0.0];
        let goal = add(start, [slant, apart, 0.0]);
        let from = add(start, [slant * part, apart * part, 0.0]);
        let dir = temp_dir(&format!("fast_leap_74_{case}"));
        let mut sunlight = Sunlight::of(sun, start, inside_k);
        sunlight.shades = vec![(start, radius), (goal, radius)];
        sunlight.grace = grace;
        let mut atlas = ghost_world::Atlas::default();
        let system = atlas.system_mut(SYS_A);
        system.record_stars(&[[0.0; 3]], 1_000);
        system.frostline_m = Some(sunlight.frostline_m);
        system.shades = [start, goal]
            .iter()
            .enumerate()
            .map(|(i, &point)| AtlasShade {
                point,
                occluder_ball_id: format!("rock-{i}"),
                occluder_type_name: "Asteroid".into(),
                external_k: 2.7,
                verified_ms: 1_000,
                notes: String::new(),
            })
            .collect();
        atlas.save(&dir.join("atlas.json")).unwrap();
        let mut game = LeapGame::new(from, goal, 0.0);
        game.cruise_mps = cruise;
        game.set_leap_speed(leap);
        if released > 0.0 {
            game.release_reply_s = Some(released);
        }
        (game.ship.internal_k, game.sunlight) = (inside_k, Some(sunlight));
        game.may_wait_s = f64::INFINITY;
        (game.wanders, game.goes_around) = (true, true);
        if wall_at > 0.0 {
            let y = apart * (part + (1.0 - part) * wall_at);
            WALL_Y.with(|w| w.set(y));
            game.wall = |_, to| to[1] > WALL_Y.with(|w| w.get());
        }
        put_on_stack(&dir, &json!([{"do": "wait", "seconds": 1200}]).to_string());
        let _ = Box::pin(watch_session(&mut game, &dir, 1500, None)).await;
        let sl = game.sunlight.as_ref().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let max_injuries = if case == 130 { 20.0 } else { 0.0 };
        assert!(
            sl.injuries <= max_injuries,
            "case {case}: expected <= {max_injuries} injuries, got {} (leap={leap}, rel={released}, apart={apart}, wall={wall_at}, leaps={}, shade={}, mps={:.1})",
            sl.injuries,
            game.engaged.len(),
            sl.shaded(game.position),
            norm(game.velocity)
        );
        assert!(
            sl.shaded(game.position),
            "case {case}: ship must end in shade (leaps={}, pos={:?})",
            game.engaged.len(),
            game.position
        );
        assert!(
            norm(game.velocity) < 1.0,
            "case {case}: ship must rest in shade, mps={:.1}",
            norm(game.velocity)
        );
        assert!(
            game.engaged.len() <= 4,
            "case {case}: must not ping-pong Leaps (got {} Leaps)",
            game.engaged.len()
        );
    }
}

#[tokio::test(start_paused = true)]
async fn unarmed_player_at_rest_does_not_start_escape_or_end_step_until_closing_or_attacking() {
    let closes_in: Change = |game| {
        let t = game.time_s;
        game.players[0] = ("Rookie", [501_505.0, 5_748.0 + 80.0 * t, 0.0], [0.0, -80.0, 0.0]);
    };
    let fires: Change = |game| {
        game.attackers = vec!["Rookie"];
        game.ship.hull_damage += 26.0;
        game.tell_of_hit("26 from Rookie [TAG] - Cutting Laser - Hits");
    };

    for (tag, weapons_json, later, leaves_s, expect_done) in [
        (
            "unarmed_at_rest_empty_map",
            Some(r#"{"pilots": {"Rookie": {}}}"#),
            None,
            None,
            true,
        ),
        (
            "unknown_at_rest",
            None,
            None,
            None,
            true,
        ),
        (
            "unarmed_closes_in",
            Some(r#"{"unarmed": ["Rookie"]}"#),
            Some((10.0, closes_in)),
            Some(10.0..20.0),
            false,
        ),
        (
            "unarmed_fires",
            Some(r#"{"pilots": {"Rookie": {}}}"#),
            Some((10.0, fires)),
            Some(10.0..20.0),
            false,
        ),
    ] {
        let beside = temp_dir(&format!("{tag}_overlay"));
        let overlay_path = beside.join("overlay.toml");
        std::fs::write(&overlay_path, "avoid_pilots = []\n").unwrap();
        if let Some(weapons) = weapons_json {
            std::fs::write(beside.join(crate::overlay::WEAPONS_FILE), weapons).unwrap();
        }
        let (mut game, _) = game_at_rest();
        // Low remaining hull (1,000 HP) so a single unknown/assumed Cutting Laser at 5,748 m
        // exceeds 10% death chance under group_fire when not excluded as resting unarmed.
        game.ship.hull_damage = 1_100.0;
        game.players = vec![("Rookie", [501_505.0, 5_748.0, 0.0], [0.0; 3])];
        if let Some((at_s, change)) = later {
            game.later = vec![(at_s, change)];
        }
        let mission = Some(r#"[{"do": "wait", "seconds": 25, "reason": "hold_on_site", "until": "timer_elapsed"}]"#);
        let (_, log) = watch_game_with(&mut game, tag, 40, mission, Some(overlay_path)).await;
        let _ = std::fs::remove_dir_all(&beside);

        let left_s = game.engaged.first().map(|(at_s, _)| *at_s);
        let is_right = leaves_s
            .as_ref()
            .map_or(left_s.is_none(), |due| left_s.is_some_and(|at_s| due.contains(&at_s)));
        assert!(is_right, "{tag}: left after {left_s:?} s, expected {leaves_s:?}");
        if expect_done {
            assert_eq!(
                named(&log, "mission_done").len(),
                1,
                "{tag}: resting unarmed player must not end the mission step"
            );
        }
    }
}

#[tokio::test(start_paused = true)]
async fn travel_past_resting_unarmed_player_completes_without_phantom_speed_escape() {
    let fly_12km =
        json!([{"do": "flight", "to": "point", "point": [501_505.0, 0.0, 12_000.0], "gap": 100}]).to_string();
    let fly_300m =
        json!([{"do": "flight", "to": "point", "point": [501_805.0, 0.0, 0.0], "gap": 20}]).to_string();
    let fly_1200m =
        json!([{"do": "flight", "to": "point", "point": [502_705.0, 0.0, 0.0], "gap": 20}]).to_string();
    let unarmed = r#"{"pilots": {}, "unarmed": ["Rookie"]}"#;
    let unknown = r#"{"pilots": {}}"#;

    for (tag, weapons, player_pos, player_vel, mission, expect_done) in [
        ("fly_12km_unarmed_1500m_beside", unarmed, [501_505.0, 1_500.0, 6_000.0], [0.0; 3], &fly_12km, true),
        ("fly_12km_unarmed_5000m_beside", unarmed, [501_505.0, 5_000.0, 6_000.0], [0.0; 3], &fly_12km, true),
        ("fly_12km_unarmed_9000m_beside", unarmed, [501_505.0, 9_000.0, 6_000.0], [0.0; 3], &fly_12km, true),
        ("fly_12km_unarmed_3000m_behind", unarmed, [501_505.0, 3_000.0, -3_000.0], [0.0; 3], &fly_12km, true),
        ("fly_300m_unarmed_5000m_aside", unarmed, [501_505.0, 5_000.0, 0.0], [0.0; 3], &fly_300m, true),
        ("fly_1200m_unarmed_5000m_aside", unarmed, [501_505.0, 5_000.0, 0.0], [0.0; 3], &fly_1200m, true),
        ("fly_12km_unknown_5000m_beside", unknown, [501_505.0, 5_000.0, 6_000.0], [0.0; 3], &fly_12km, true),
        ("fly_1200m_unarmed_moving_6mps_aborts", unarmed, [501_505.0, 5_000.0, 0.0], [0.0, -6.0, 0.0], &fly_1200m, false),
    ] {
        let beside = temp_dir(&format!("{tag}_overlay"));
        let overlay_path = beside.join("overlay.toml");
        std::fs::write(&overlay_path, "avoid_pilots = []\n").unwrap();
        std::fs::write(beside.join(crate::overlay::WEAPONS_FILE), weapons).unwrap();
        let (mut game, _) = game_at_rest();
        game.ship.hull_damage = 1_100.0;
        game.players = vec![("Rookie", player_pos, player_vel)];
        let (_, log) = watch_game_with(&mut game, tag, 90, Some(mission), Some(overlay_path)).await;
        let _ = std::fs::remove_dir_all(&beside);
        let done = named(&log, "mission_done").len();
        let events: Vec<String> = log
            .iter()
            .filter(|l| {
                ["escape", "goal_failed", "contact", "evade", "interrupt", "aborted", "left", "danger", "refus"]
                    .iter()
                    .any(|w| l["name"].as_str().is_some_and(|n| n.contains(w)))
            })
            .take(6)
            .map(|l| format!("{} {}", l["name"], l["payload"]))
            .collect();
        if expect_done {
            assert_eq!(
                done, 1,
                "{tag}: travel past a resting player must complete; events={events:#?}"
            );
            // Somebody who may be armed is no reason to leave either, before it is told that they stay in place.
            let left_them = named(&log, "escape_start").iter().any(|escape| escape["contact"] == "Company");
            assert!(!left_them, "{tag}: events={events:#?}");
        } else {
            assert_eq!(
                done, 0,
                "{tag}: a moving player must still abort/escape travel; events={events:#?}"
            );
        }
    }
}

#[tokio::test(start_paused = true)]
async fn unarmed_players_do_not_delay_crowd_escape_or_rate_limit_leaps() {
    let wait_step =
        r#"[{"do": "wait", "seconds": 40, "reason": "hold_on_site", "until": "timer_elapsed"}]"#;
    let fly_12km =
        json!([{"do": "flight", "to": "point", "point": [501_505.0, 0.0, 12_000.0], "gap": 100}]).to_string();
    let unknown = r#"{"pilots": {}}"#;
    let rookie_unarmed = r#"{"pilots": {}, "unarmed": ["Rookie"]}"#;
    let six_unarmed = r#"{"pilots": {}, "unarmed": ["Rookie", "R1", "R2", "R3", "R4", "R5"]}"#;

    async fn run_scene(
        tag: &str,
        weapons: &str,
        players: Vec<(&'static str, Vec3, Vec3)>,
        mission: &str,
        open_cool_space: bool,
    ) -> (Option<f64>, usize) {
        let beside = temp_dir(&format!("{tag}_overlay"));
        let overlay_path = beside.join("overlay.toml");
        std::fs::write(&overlay_path, "avoid_pilots = []\n").unwrap();
        std::fs::write(beside.join(crate::overlay::WEAPONS_FILE), weapons).unwrap();
        let (mut game, _) = game_at_rest();
        if open_cool_space {
            // Keep open space clear of rocks so randomized escape headings never detour around
            // the shade rock before Leaping (pure turning stays ~1.6-2.3 s deterministically).
            game.rock = None;
            game.sunny_k = 300.0;
        }
        game.ship.hull_damage = 1_100.0;
        game.players = players;
        let (_, log) = watch_game_with(&mut game, tag, 90, Some(mission), Some(overlay_path)).await;
        let _ = std::fs::remove_dir_all(&beside);
        (game.engaged.first().map(|(at, _)| *at), named(&log, "mission_done").len())
    }

    // 1. Crowd scene: Rookie (listed unarmed at 5 km) + 1, 3, 5 armed-unknown strangers at
    //    5.4+ km, who move. Those alone require leaving, so the escape Leap fires as soon as a second look
    //    has told that, without another 1 s to verify Rookie or tripping LeapGame's rate-limit wait.
    let crowd = |strangers: usize, far: f64, z: f64| -> Vec<(&'static str, Vec3, Vec3)> {
        ["Rookie", "R1", "R2", "R3", "R4", "R5", "R6", "R7"]
            .into_iter()
            .take(strangers + 1)
            .enumerate()
            .map(|(i, name)| {
                let pos = if i == 0 {
                    [501_505.0, 5_000.0, z]
                } else {
                    [501_505.0, far + 400.0 * i as f64, z]
                };
                (name, pos, [if i == 0 { 0.0 } else { 10.0 }, 0.0, 0.0])
            })
            .collect()
    };
    for strangers in [1usize, 3, 5] {
        let (base_at, _) = run_scene(
            &format!("crowd_wait_unknown_{strangers}"),
            unknown,
            crowd(strangers, 5_000.0, 0.0),
            wait_step,
            true,
        )
        .await;
        let (unarmed_at, _) = run_scene(
            &format!("crowd_wait_unarmed_{strangers}"),
            rookie_unarmed,
            crowd(strangers, 5_000.0, 0.0),
            wait_step,
            true,
        )
        .await;
        let (b, u) = (
            base_at.expect("unknown crowd must escape"),
            unarmed_at.expect("unarmed+strangers crowd must escape"),
        );
        // Escape picks a randomized direction so pure turning takes ~1.6-2.4 s, after the second look.
        assert!(
            u < 3.8,
            "crowd with {strangers} strangers: listing Rookie unarmed slowed escape ({u:.2} s vs {b:.2} s)"
        );
    }

    // 2. Travel 12 km past Rookie (listed unarmed) + 5 far strangers at 40 km: only Rookie is
    //    probed and the flight finishes without tripping LeapGame's rate-limit assertion.
    let (_, done_far) = run_scene(
        "crowd_fly_far_strangers",
        rookie_unarmed,
        crowd(5, 40_000.0, 6_000.0),
        &fly_12km,
        false,
    )
    .await;
    assert_eq!(done_far, 1, "12 km travel with Rookie + 5 far strangers must finish cleanly");

    // 3. Travel 12 km past 3 and 6 resting unarmed players: finishes cleanly with LeapGame's
    //    request-budget assertion enabled (no Leap waiting for room even through late thermal Leaps).
    for n in [3usize, 6] {
        let players: Vec<(&'static str, Vec3, Vec3)> = ["Rookie", "R1", "R2", "R3", "R4", "R5"]
            .into_iter()
            .take(n)
            .enumerate()
            .map(|(i, name)| (name, [501_505.0, 5_000.0 + 400.0 * i as f64, 6_000.0], [0.0; 3]))
            .collect();
        let (_, done) = run_scene(&format!("fly_12km_{n}_unarmed"), six_unarmed, players, &fly_12km, false).await;
        assert_eq!(done, 1, "12 km travel past {n} resting unarmed players must finish cleanly");
    }
}

#[tokio::test(start_paused = true)]
async fn active_escape_label_and_loss_forecast_report_escape_failed_until_accepted_and_closing() {
    let (dir, config) = in_folder("escape_failed_label");
    let log_path = dir.join("watch.ndjson");
    let sink = gmind_spec::telemetry::LogSink::spawn(&log_path, "test").unwrap();
    let mut game = LeapGame::new([10_000.0, 0.0, 0.0], [50_000.0, 0.0, 0.0], 0.0);
    let mut session = begin(&mut game, &config, &LocalOverlay::default()).await;
    session.options.log = Some(sink.clone());

    let mut tick = session.observe().await.unwrap().unwrap();
    tick.world.ws.pos = [10_000.0, 0.0, 0.0];
    tick.world.ws.vel = [0.0, 0.0, 0.0];
    tick.world.ws.external_k = 640.0;
    tick.world.ws.internal_k = 510.0;
    tick.world.ws.overheat_at_k = 500.0;
    tick.world.snap.position = Some([10_000.0, 0.0, 0.0]);
    tick.orders.clear();

    // After a FlyToPoint failure, even if EscapeMode proposes a fresh FlyToPoint on the next tick,
    // active_escape_label and loss_forecast must report "escape_failed" with escape_error.
    session.escape.active = true;
    session.escape.from_heat = true;
    session.escape.last_escape_fly = Some(([50_000.0, 0.0, 0.0], 1_000));
    session.escape.escape_fly_accepted = false;
    session.escape.last_escape_error = Some("fly_to_refused".into());
    tick.orders.push(CommandProposal {
        priority: 0,
        goal_id: "P0:safety".into(),
        resource: ResourceSlot::HullMotion,
        command: ShipCommand::FlyToPoint {
            point: [50_000.0, 0.0, 0.0],
            distance: 50.0,
            go_around: true,
            activate_leap: false,
            into_shade: true,
        },
        reason: "retry shade escape".into(),
    });

    assert_eq!(session.active_escape_label(&tick), Some("escape_failed"));
    session.watch_loss_forecast(&tick);
    sink.flush();
    let rows: Vec<Value> = std::fs::read_to_string(&log_path)
        .unwrap_or_default()
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .filter(|row| row["kind"] == "decision" && row["name"] == "loss_forecast")
        .map(|row| row["payload"].clone())
        .collect();
    assert_eq!(rows.len(), 1, "expected 1 loss_forecast row: {rows:?}");
    assert_eq!(rows[0]["escape"], json!("escape_failed"));
    assert_eq!(rows[0]["escape_error"], json!("fly_to_refused"));

    // Once accepted and closing toward the target, active_escape_label reports "escape".
    tick.orders.clear();
    session.escape.escape_fly_accepted = true;
    session.escape.last_escape_error = None;
    tick.world.ws.vel = [50.0, 0.0, 0.0];
    assert_eq!(session.active_escape_label(&tick), Some("escape"));

    let _ = std::fs::remove_dir_all(&dir);
}








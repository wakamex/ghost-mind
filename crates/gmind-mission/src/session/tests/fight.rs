use super::*;

/// Watches the game for `ticks` with the ship defending itself by a duel policy that holds for `holds_s` more, by which
/// fighting Raider is better than leaving it.
async fn watch_fight(game: &mut LeapGame, tag: &str, holds_s: i64, ticks: u64) -> Vec<Value> {
    watch_fight_by(game, tag, "defend", 0.05, holds_s, ticks, None).await
}

/// Watches the game for `ticks`, with a `mission` if any, and `when_attacked = rule`, by a [`fight_policy`].
async fn watch_fight_by(
    game: &mut LeapGame,
    tag: &str,
    rule: &str,
    fight_lose: f64,
    holds_s: i64,
    ticks: u64,
    mission: Option<&str>,
) -> Vec<Value> {
    watch_by_policy(game, tag, rule, &fight_policy(fight_lose, holds_s), ticks, mission).await
}

/// Watches the game for `ticks`, with a `mission` if any, and `when_attacked = rule`, by the duel policy `policy`.
pub(super) async fn watch_by_policy(game: &mut LeapGame, tag: &str, rule: &str, policy: &str, ticks: u64, mission: Option<&str>) -> Vec<Value> {
    let beside = temp_dir(&format!("{tag}_policy"));
    let path = beside.join("policy.json");
    std::fs::write(&path, policy).unwrap();
    let overlay = beside.join("overlay.toml");
    std::fs::write(&overlay, format!("when_attacked = {rule:?}\nduel_policy_path = {path:?}\n")).unwrap();
    let (_, log) = watch_game_with(game, tag, ticks, mission, Some(overlay)).await;
    let _ = std::fs::remove_dir_all(&beside);
    log
}

/// A duel policy that holds for `holds_s` more, by which the bad case of fighting Raider from up to 50 km is
/// `fight_lose`, and that of leaving 30%. It knows one way to attack Raider's ship, which stands and never loses.
pub(super) fn fight_policy(fight_lose: f64, holds_s: i64) -> String {
    let until_s = (now_ms() / 1_000).saturating_add_signed(holds_s);
    let range = json!({"max_range_m": 50_000.0, "action": "hold_fire", "lose_p90": fight_lose, "leave_lose_p90": 0.30});
    let way = json!({"way": "stand", "retreat_hp_frac": 0.8, "kills": [1.0], "dies": [0.0]});
    let policy = json!({
        "schema": "ghost.duel_policy.v1",
        "valid_until_utc": format!("unix:{until_s}"),
        "pilots": {"Raider": {"range_policy": [range]}},
        "strategies": {"stand": ["otherwise: hold"]},
        "openings": {"Raider": {"pilot": "Raider", "opens": [{"max_range_m": 50_000.0, "ways": [way]}]}}
    });
    policy.to_string()
}

/// Raider of [`attacked`], who hunts the ship by `strategy` with a Railgun and has `hull_hp` left, while the ship flies by the
/// rules of flight in manual flight, as Raider's does.
fn hunted(strategy: &str, hull_hp: f64) -> LeapGame {
    let mut game = attacked("fire_weapon", [0.0; 3]);
    let stats = json!({"sections": [{"stats": [{"label": "Mass", "value": game.mass_kg}, {"label": "Inertia Modifier", "value": 2.1}]}]});
    let flyer = helm::flyer(&stats, game.leap_mps).unwrap();
    let ship = HunterShip { leap_mps: flyer.leap_mps, leap_mw: 2.0, tau_s: flyer.tau_s, reach_m: 45_000.0, slug_mps: 8_000.0, shot_mj: 30.0 };
    let mut them = GameHunter::new("Raider", game.players[0].1, [0.0, 0.0, -1.0], flyer, ship, strategy, 1);
    (them.hull_hp, them.hull_left, game.flyer) = (hull_hp, hull_hp, Some(flyer));
    game.hunter = Some(Box::new(them));
    game
}

/// A ship with a Railgun that fires with `command`, and Raider 22 km away with this velocity, who has just hit it.
pub(super) fn attacked(command: &str, velocity: Vec3) -> LeapGame {
    let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
    game.fit_railgun(command);
    game.players = vec![("Raider", [500_000.0, 0.0, 22_000.0], velocity)];
    game.later = vec![(0.0, RAIDER_HITS)];
    game
}

/// Raider attacks the ship, and the game tells of the hit.
pub(super) const RAIDER_HITS: Change = |game| {
    game.attackers = vec!["Raider"];
    game.ship.hull_damage += 26.0;
    game.tell_of_hit("26 from Raider [TAG] - Cutting Laser - Hits");
};

/// The hits of the game's Railgun on `ship`, those told and those still on their way.
fn hits_on(game: &LeapGame, ship: &str) -> usize {
    let gun = game.gun.as_ref().unwrap();
    let told = gun.told.iter().filter(|(_, text)| text.contains(&format!("to {ship} - Railgun - Hits")));
    told.count() + gun.hits.iter().filter(|hit| hit.1 == ship).count()
}

#[tokio::test(start_paused = true)]
async fn the_daemon_fights_by_a_duel_policy_until_its_end_with_a_gun_it_activates_or_aims() {
    for (tag, holds_s, fires_with, passes, leaves) in [
        ("policy", 3_600, "activate_module", true, false),
        ("old_policy", -1, "activate_module", false, true),
        ("aimed", 3_600, "fire_weapon", true, false),
    ] {
        let mut game = attacked(fires_with, [0.0; 3]);
        let log = watch_fight(&mut game, tag, holds_s, 60).await;
        let gate = &named(&log, "duel_gate")[0];
        assert_eq!((&gate["attacker_name"], &gate["gate_pass"]), (&json!("Raider"), &json!(passes)), "{gate}");
        let left_m = norm(sub(game.position, game.players[0].1));
        assert_eq!(left_m > 25_000.0, leaves, "{tag}: {left_m:.0} m from the attacker");
        if let Some(gun) = &game.gun {
            assert!(!gun.shots.is_empty() && hits_on(&game, "Raider") == gun.shots.len(), "{tag}: {:?}", gun.told);
        }
    }
}

#[tokio::test(start_paused = true)]
async fn fight_back_moves_by_the_pilots_strategy_against_a_hunter_and_lets_go_for_the_escape() {
    // Raider closes in weaving, as the simulator's hunters do. The test game panics at a slug that leaves during a Leap. The
    // last is the rule that the simulator found best for a new ship.
    let raider = "otherwise: close to 8 km, weave 10 degrees every 3 s";
    let side = vec!["otherwise: keep 10 km, jump 0.25 s every 1 s"];
    let circle = vec!["otherwise: keep 2 km, circle"];
    let closes = vec!["when distance > 4.5 km: close to 3 km, weave 20 degrees every 3 s", "otherwise: hold, jump 0.25 s every 1 s"];
    let (mut leaps_read, mut leaps_seen) = (0, 0);
    for (moves, distances_m) in [(side, 7_000.0..16_000.0), (circle, 1_500.0..9_000.0), (closes, 2_500.0..12_000.0)] {
        // Until the run ends, and until the hull is below the policy's line, when the escape takes the ship.
        for retreats in [false, true] {
            let mut game = hunted(raider, 2_100.0);
            // The game answers an order as fast as it does an order to fire, so that the slug leaves as soon after the aim
            // as in the game.
            game.order_s = 0.02;
            let mut policy: Value = serde_json::from_str(&fight_policy(0.05, 3_600)).unwrap();
            policy["strategies"] = json!({"test": moves});
            policy["pilots"]["Raider"]["moves"] = json!([["test", 1.0]]);
            if retreats {
                // Raider's first hit leaves 98.8%, and each of their slugs takes 1.2% more.
                policy["pilots"]["Raider"]["retreat_hp_frac"] = json!(0.98);
            }
            let log = watch_by_policy(&mut game, "fight_moves", "defend", &policy.to_string(), 45, None).await;
            let (them, gun) = (game.hunter.as_ref().unwrap(), game.gun.as_ref().unwrap());
            let summary = format!(
                "{moves:?}, retreats {retreats}: {} shots, {} hits, Raider {} of {} hit",
                gun.shots.len(), hits_on(&game, "Raider"), them.hit, them.fired
            );
            let moved = named(&log, "fight_moved");
            // The fight begins with the hit that the game tells at its start. The ship moves by the strategy from its first
            // second and fires from its second, before Raider's first slug gets there.
            let moves_s = game.keyed_s.into_iter().chain(game.engaged.first().map(|(at, _)| *at)).fold(f64::INFINITY, f64::min);
            let (fires_s, hit_s) = (gun.shots[0].0, them.first_hit_s.unwrap_or(f64::INFINITY));
            assert!(moves_s < 1.0 && fires_s < 2.0 && fires_s < hit_s, "{summary}: moves at {moves_s:.2} s, fires at {fires_s:.2} s, hit at {hit_s:.2} s");
            // Each slug that got to Raider tells whether a Leap drove them as it left and as it got there, but for one fired
            // so late that the run ends before the look that follows it.
            let slugs = named(&log, "fight_slug");
            let late = gun.shots.last().is_some_and(|shot| shot.0 > game.time_s - 2.0);
            assert!(slugs.len() == them.taken.len() || late && slugs.len() + 1 == them.taken.len(), "{summary}: {slugs:?}");
            for (slug, (launch, arrival, _)) in slugs.iter().zip(&them.taken) {
                let read = [&slug["leaping_at_launch"], &slug["leaping_at_arrival"]].map(Value::as_bool);
                assert!(read.iter().all(Option::is_some), "{summary}: {slug}");
                leaps_read += [(*launch, read[0]), (*arrival, read[1])].iter().filter(|(leapt, read)| Some(*leapt) == *read).count();
                leaps_seen += 2;
            }
            assert_eq!(moved.len(), 1, "{summary}");
            // It has let go of the keys, and of its Leap where the escape does not fly on by one.
            assert!(game.assisted && (game.pitch, game.yaw) == (0.0, 0.0), "{summary}");
            let flown_s = moved[0]["flown_s"].as_f64().unwrap();
            if retreats {
                // The escape flies off.
                assert!(flown_s < 40.0 && them.hit >= 1 && game.calls.get("fly_to") > Some(&0), "{summary}: flown {flown_s:.0} s");
            } else {
                let lines = moves.len();
                let rule_looks: Vec<u64> = moved[0]["rule_looks"].as_array().unwrap().iter().filter_map(Value::as_u64).collect();
                assert!(rule_looks[..lines].iter().all(|looks| *looks > 4), "{summary}: {rule_looks:?}");
                assert!(moved[0]["leaps"].as_u64() > Some(2) && gun.shots.len() >= 2, "{summary}: {}", moved[0]);
                let median_m = moved[0]["distance_m"]["median"].as_f64().unwrap();
                let cap_escaped = game.calls.get("fly_to") > Some(&0) && game.capacitor_mj < crate::exec::combat::SHOT_MIN_CAP_MJ;
                assert!(distances_m.contains(&median_m) && (!game.leaping() || cap_escaped) && flown_s > 35.0, "{summary}: {}", moved[0]);
            }
        }
    }
    // The looks tell a Leap of the hunter's half a second late at most, so that few slugs leave or arrive by then.
    assert!(leaps_read * 5 >= leaps_seen * 4, "{leaps_read} of {leaps_seen} read right");
}

#[tokio::test(start_paused = true)]
async fn fight_helm_keeps_its_leap_on_at_45_mj_after_a_shot() {
    let mut game = hunted("otherwise: close to 8 km, weave 10 degrees every 3 s", 2_100.0);
    // Moving across the line with nose already turned aside so the circle engages its Leap right away.
    (game.order_s, game.capacitor_mj) = (0.02, 75.0);
    (game.velocity, game.nose) = ([1_000.0, 0.0, 0.0], [0.6, 0.0, 0.8]);
    let options = RunOptions::default();
    let strategy = helm::strategy(&["otherwise: keep 2 km, circle".into()]).unwrap();
    let signals = EventSignals::default();
    game.share(async |mut client| {
        let mut helm = helm_of(&mut client, strategy, 43_000.0).await.unwrap();
        let mut look_link = client.beside().await.unwrap();
        let mut orders_link = client.beside().await.unwrap();
        // Watch Raider and fire one 30 MJ slug from 75 MJ, leaving ~45 MJ.
        let _ = crate::exec::combat::shoot_back(&mut client, &json!(RAILGUN_ID), "Raider", None, 75.0, &options).await;
        client.call("fire_weapon", json!({"module_id": RAILGUN_ID, "x": 0.0, "y": 0.0, "z": 1.0})).await.unwrap();
        let tick_ends = Instant::now() + Duration::from_secs(3);
        wait_for_tick(
            tick_ends,
            None,
            Some((&options.fight_track, &mut look_link)),
            Some((&mut helm, &mut orders_link)),
            &signals,
            None,
            &mut client,
            &options,
        )
        .await;
        helm.release(&mut orders_link, false).await;
    })
    .await;
    let fired_s = game.gun.as_ref().unwrap().shots[0].0;
    // The ship holds ~45 MJ after the shot (below 70 MJ), yet the fight helm engages and holds its Leap down to 40 MJ.
    assert!(
        game.engaged.iter().any(|(at_s, _)| *at_s > fired_s)
            && (ESCAPE_LEAP_MIN_CAP_MJ..45.0).contains(&game.capacitor_mj),
        "expected fight helm to Leap at ~45 MJ after shot at {fired_s:.2} s (cap {:.1} MJ); engaged: {:?}",
        game.capacitor_mj,
        game.engaged,
    );
}

#[tokio::test(start_paused = true)]
async fn fight_back_moves_keep_more_than_1_km_from_a_friend_in_view() {
    let mut game = hunted("otherwise: close to 8 km, weave 10 degrees every 3 s", 2_100.0);
    game.order_s = 0.02;
    // A tribe mate starts 200 m sideways beside us at the start of the duel.
    let mate_at = add(game.position, [0.0, 200.0, 0.0]);
    game.players.push(("Mate", mate_at, [0.0; 3]));
    game.tribe = Some(vec!["Mate"]);
    let sample: Change = |game| {
        let mate = game.players.iter().find(|(who, ..)| *who == "Mate").unwrap();
        let at = add(mate.1, scale(mate.2, game.time_s));
        game.beside_m.push(norm(sub(at, game.position)));
    };
    game.later = (1..=300).map(|n| (f64::from(n) * 0.1, sample)).collect();
    let mut policy: Value = serde_json::from_str(&fight_policy(0.05, 3_600)).unwrap();
    policy["strategies"] = json!({"circle": ["otherwise: keep 2 km, circle"]});
    policy["pilots"]["Raider"]["moves"] = json!([["circle", 1.0]]);
    let log = watch_by_policy(&mut game, "fight_friend", "defend", &policy.to_string(), 25, None).await;
    assert_eq!(named(&log, "fight_moved").len(), 1);
    let opened = game.beside_m.iter().position(|d| *d > 1_000.0).expect("must open beyond 1 km from friend");
    let min_m = game.beside_m[opened..].iter().copied().fold(f64::INFINITY, f64::min);
    assert!(min_m > 1_000.0, "fight-back came {min_m:.0} m from friend after opening");
}

#[tokio::test(start_paused = true)]
async fn moves_that_cannot_be_flown_leave_the_rest_of_the_policy_and_the_fight_to_the_rules_without_moves() {
    // Raider's moves are flown by looks on a connection of their own, which the game does not open. A line that leaves is not
    // the moves' to fly, and costs only the moves of whoever names it.
    let mut game = hunted("otherwise: close to 8 km, weave 10 degrees every 3 s", 2_100.0);
    game.printer.borrow_mut().has_no_link = true;
    let mut policy: Value = serde_json::from_str(&fight_policy(0.05, 3_600)).unwrap();
    policy["strategies"] = json!({"side": ["otherwise: keep 10 km, jump 0.25 s every 1 s"], "gone": ["otherwise: leave"]});
    policy["pilots"]["Raider"]["moves"] = json!([["side", 1.0]]);
    policy["default_unknown"]["moves"] = json!([["gone", 1.0]]);
    let log = watch_by_policy(&mut game, "unflown_moves", "defend", &policy.to_string(), 20, None).await;
    let left_out = named(&log, "duel_moves_refused");
    assert_eq!(left_out.len(), 1, "{left_out:?}");
    assert!(left_out[0]["strategies"]["gone"].as_str().is_some_and(|why| why.contains("leaving")), "{}", left_out[0]);
    assert_eq!(left_out[0]["pilots"], json!({"default_unknown": "they name \"gone\", which the ship cannot fly"}));
    // Raider's fight draws their moves, which the helm cannot fly, once, and goes on as it would without them: away to 12 km.
    let refused = named(&log, "fight_moves_refused");
    assert_eq!(refused.len(), 1, "{refused:?}");
    assert_eq!(refused[0]["strategy"], "side");
    assert!(refused[0]["error"].as_str().is_some_and(|error| error.contains("no connection")), "{}", refused[0]);
    assert!(named(&log, "fight_moved").is_empty() && game.calls.get("fly_to") > Some(&0), "{:?}", game.calls);
}

#[tokio::test(start_paused = true)]
async fn a_ship_leaps_on_until_the_player_who_comes_after_it_is_too_far_behind_to_reach_it_during_its_cast() {
    let lets_go: Change = |game| game.attackers.clear();
    let is_gone: Change = |game| (game.attackers, game.players) = (vec![], vec![]);
    // Raider hits the ship from so far away, and comes after it at so many m/s from then on.
    for (tag, km, mps, then, casts, reaches) in [
        ("from_13_km", 13.0, 2_078.0, None, 1, false),
        ("from_22_km", 22.0, 2_078.0, None, 1, false),
        ("from_40_km", 40.0, 2_078.0, None, 1, false),
        ("lets_go", 22.0, 2_078.0, Some((8.0, lets_go)), 1, false),
        ("is_gone", 22.0, 2_078.0, Some((8.0, is_gone)), 0, false),
        // No Leap shakes off one as fast as the ship, which casts with the last of its charge.
        ("as_fast", 70.0, 6_996.0, None, 1, true),
    ] {
        let beside = temp_dir(&format!("{tag}_arms"));
        let overlay = beside.join("overlay.toml");
        std::fs::write(&overlay, "avoid_pilots = []\n").unwrap();
        let arms = json!({"pilots": {"Raider": {"Cutting Laser": 1}}, "leap_mps": {"Raider": mps}});
        std::fs::write(beside.join(crate::overlay::WEAPONS_FILE), arms.to_string()).unwrap();
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.fit_cast_gear();
        game.players = vec![("Raider", [500_000.0, 0.0, km * 1e3], [0.0, 0.0, -mps])];
        game.later = [Some((0.0, RAIDER_HITS)), then].into_iter().flatten().collect();
        let (_, log) = watch_game_with(&mut game, tag, 200, None, Some(overlay)).await;
        let _ = std::fs::remove_dir_all(&beside);
        let orders = told(&log, "arbiter");
        assert_eq!((game.engaged.len(), game.casts.len(), game.aborts), (1, casts, 0), "{tag}: {orders:?}");
        let held_s = game.released[0].0 - game.engaged[0].0;
        assert_eq!(held_s > 90.0, reaches, "{tag}: Leapt for {held_s:.1} s");
        assert_eq!(game.came_near_m < 12_000.0, reaches, "{tag}: within {:.0} m during the cast", game.came_near_m);
        assert!(norm(game.velocity) < 100.0 && game.capacitor_mj > 30.0, "{tag}: {:.0} MJ left", game.capacitor_mj);
    }
}

#[tokio::test(start_paused = true)]
async fn a_ship_whose_leap_does_not_start_casts_away_from_where_it_is() {
    let mut game = attacked("fire_weapon", [0.0; 3]);
    game.fit_cast_gear();
    game.most_leaps = 0;
    let (_, log) = watch_game(&mut game, "no_leap", 60, None).await;
    assert_eq!((game.engaged.len(), game.casts.len()), (0, 1), "{:?}", named(&log, "leap_activate_error"));
    assert!(game.set_out_s < 12.0, "cast after {:.1} s", game.set_out_s);
}

#[tokio::test(start_paused = true)]
async fn an_escape_tells_how_long_after_the_first_hit_its_first_order_went_out() {
    let attacks: Change = |game| {
        game.attackers = vec!["Raider"];
        game.tell_of_attack("Raider");
    };
    for (tag, begins, by) in [("hits", RAIDER_HITS, "after_hit_s"), ("attacks", attacks, "after_attack_s")] {
        let mut game = attacked("fire_weapon", [0.0; 3]);
        game.later = vec![(10.0, begins), (10.2, RAIDER_HITS), (11.0, RAIDER_HITS)];
        let (_, log) = watch_game(&mut game, &format!("{tag}_first"), 40, None).await;
        let told = named(&log, "first_order");
        assert_eq!(told.len(), 1, "{tag}: {told:?}");
        // The Leap itself waits until the nose has turned.
        let (after_s, flew_s) = (told[0][by].as_f64().unwrap(), game.flown_from[0].0 - 10.0);
        assert!(after_s > 0.0 && (0.0..1.0).contains(&(flew_s - after_s)), "{tag}: {} but {flew_s:.2} s", told[0]);
        assert_eq!((&told[0]["contact"], &told[0]["resource"]["slot"]), (&json!("Hit"), &json!("hull_motion")));
    }
}

#[tokio::test(start_paused = true)]
async fn a_ship_leaves_a_stronger_one_on_sight_and_does_not_fight_it() {
    const HERE: Vec3 = [501_505.0, 0.0, 0.0];
    let comes: Change = |game| game.players = vec![("Raider", add(HERE, [0.0, 0.0, 900_000.0]), [0.0; 3])];
    let attacks: Change = |game| {
        game.players = vec![("Raider", add(HERE, [0.0, 0.0, 22_000.0]), [0.0; 3])];
        RAIDER_HITS(game);
    };
    // By its odds the ship had better fight than leave once it is attacked.
    let mut odds: Value = serde_json::from_str(&fight_policy(0.05, 3_600)).unwrap();
    odds["us_hull_hp"] = json!(2_100.0);
    odds["ships"] = json!({"Hammer": {"pilot": "Raider", "loss_as_flown": 0.4}, "Feather": {"loss_as_flown": 0.02}});
    for (tag, ship, rule, change, leaves, fires) in [
        ("stronger_comes", "Hammer", "", comes, true, false),
        ("weaker_comes", "Feather", "", comes, false, false),
        ("stronger_may_stay", "Hammer", "leave_on_sight_above = 0.5", comes, false, false),
        ("stronger_attacks", "Hammer", "", attacks, true, false),
        ("weaker_attacks", "Feather", "", attacks, false, true),
    ] {
        let beside = temp_dir(&format!("{tag}_odds"));
        let (policy, overlay) = (beside.join("policy.json"), beside.join("overlay.toml"));
        std::fs::write(&policy, odds.to_string()).unwrap();
        let text = format!("when_attacked = \"defend\"\nduel_policy_path = {policy:?}\n{rule}\n");
        std::fs::write(&overlay, text).unwrap();
        let mut game = LeapGame::new(HERE, [0.0; 3], 0.0);
        game.fit_railgun("fire_weapon");
        game.fit_cast_gear();
        (game.called, game.later) = (vec![("Raider", ship)], vec![(5.0, change)]);
        let flight = json!([flight_for(30.0)]).to_string();
        let (_, log) = watch_game_with(&mut game, tag, 60, Some(&flight), Some(overlay)).await;
        let left_s: Vec<f64> = escapes(&log).iter().map(|span| span.start).collect();
        let shots = game.gun.as_ref().unwrap().shots.len();
        let casts = usize::from(leaves);
        assert_eq!((game.casts.len(), shots > 0), (casts, fires), "{tag}: left at {left_s:?}, {shots} shots");
        assert!(!leaves || matches!(left_s[..], [5.0..7.5]), "{tag}: left at {left_s:?}");
        assert_eq!(named(&log, "mission_done").is_empty(), leaves || fires, "{tag}: {:?}", named(&log, "goal_error"));
        let _ = std::fs::remove_dir_all(&beside);
    }
}

#[tokio::test(start_paused = true)]
async fn fight_back_leads_its_shots_at_a_moving_attacker_and_loads_the_gun() {
    let mut game = attacked("fire_weapon", [70.0, -40.0, 20.0]);
    // The game answers an order as fast as it does an order to fire, so that the slug leaves as soon after the aim as
    // in the game.
    (game.gun.as_mut().unwrap().loaded, game.order_s) = (2, 0.02);
    let log = watch_fight(&mut game, "moving_attacker", 3_600, 40).await;
    let gun = game.gun.as_ref().unwrap();
    assert!(gun.shots.len() >= 4 && gun.loads >= 1, "{} shots, {} loads", gun.shots.len(), gun.loads);
    assert_eq!((hits_on(&game, "Raider"), named(&log, "fight_shot").len()), (gun.shots.len(), gun.shots.len()));
}

#[tokio::test(start_paused = true)]
async fn fight_back_looks_at_its_target_between_the_ticks_on_a_connection_of_its_own() {
    // Five times a second, and the daemon's other looks at the attacker on top, some once a tick.
    for (has_no_link, looks_per_s) in [(false, 4.5..7.0), (true, 0.5..2.5)] {
        let mut game = attacked("fire_weapon", [70.0, -40.0, 20.0]);
        (game.gun.as_mut().unwrap().loaded, game.order_s) = (2, 0.02);
        game.printer.borrow_mut().has_no_link = has_no_link;
        let log = watch_fight(&mut game, "fight_looks", 3_600, 30).await;
        let rate = game.calls["get_direction"] as f64 / game.time_s;
        assert!(looks_per_s.contains(&rate), "{has_no_link}: {rate:.1} looks a second");
        let gun = game.gun.as_ref().unwrap();
        assert!(gun.shots.len() >= 3 && hits_on(&game, "Raider") == gun.shots.len(), "{has_no_link}: {:?}", gun.told);
        assert!(named(&log, "fight_track").len() as f64 > rate * 10.0, "{has_no_link}");
    }
}

#[tokio::test(start_paused = true)]
async fn fight_back_fires_a_second_gun_only_while_the_capacitor_holds_the_leap_away_after_its_slug() {
    // 95 MJ hold two slugs of 30 MJ, but not the 40 MJ of the Leap away after the second.
    let mut game = attacked("fire_weapon", [0.0; 3]);
    (game.order_s, game.capacitor_mj) = (0.02, 95.0);
    game.gun.as_mut().unwrap().loaded = 20;
    game.second_gun = Some(Gun { id: SECOND_RAILGUN_ID, online_s: 0.0, loaded: 20, ..Gun::default() });
    watch_fight(&mut game, "capacitor", 3_600, 30).await;
    let left = |gun: &Option<Gun>| gun.as_ref().unwrap().left_mj.clone();
    let left = [left(&game.gun), left(&game.second_gun)].concat();
    assert!(!left.is_empty() && left.iter().all(|mj| *mj >= 40.0), "{left:?}");
}

#[tokio::test(start_paused = true)]
async fn fight_back_fires_every_online_gun_of_the_aimed_ones_name_each_at_its_own_pace() {
    // Two guns that cycle in 3.8 and 4.5 s, as two Railguns did.
    let mut game = attacked("fire_weapon", [0.0; 3]);
    game.order_s = 0.02;
    let first = game.gun.as_mut().unwrap();
    (first.cycle_s, first.loaded) = (3.8, 20);
    game.second_gun = Some(Gun { id: SECOND_RAILGUN_ID, online_s: 0.0, cycle_s: 4.5, loaded: 20, ..Gun::default() });
    let log = watch_fight(&mut game, "two_guns", 3_600, 60).await;
    let fired = |gun: &Option<Gun>| gun.as_ref().unwrap().shots.iter().map(|shot| shot.0).collect::<Vec<f64>>();
    let (first, second) = (fired(&game.gun), fired(&game.second_gun));
    assert!(first.len() >= 3 && second.len() >= 3, "{first:?} {second:?}");
    // Each gun fires again soon after it can, as the daemon looks.
    for (fired, cycle_s) in [(&first, 3.8), (&second, 4.5)] {
        let gaps: Vec<f64> = fired.windows(2).map(|pair| pair[1] - pair[0]).collect();
        assert!(gaps.iter().all(|gap| (cycle_s..cycle_s + 1.0).contains(gap)), "{gaps:?}");
    }
    let told = |gun: &Option<Gun>| {
        let gun = gun.as_ref().unwrap();
        gun.told.iter().filter(|(_, text)| text.contains("to Raider - Railgun - Hits")).count() + gun.hits.len()
    };
    assert_eq!(told(&game.gun) + told(&game.second_gun), first.len() + second.len());
    assert_eq!(named(&log, "fight_shot").len(), first.len() + second.len());
    // Each slug aims by a look taken right before its order, also the second gun's after the first gun's questions.
    let ages: Vec<f64> = named(&log, "fight_shot").iter().map(|shot| shot["look_age_s"].as_f64().unwrap()).collect();
    assert!(ages.iter().all(|age_s| *age_s < 0.04), "{ages:?}");
}

#[tokio::test(start_paused = true)]
async fn fight_back_holds_fire_while_another_player_is_near_the_line() {
    let mut game = attacked("fire_weapon", [0.0; 3]);
    // Behind the attacker, and leaving the line at 60 m/s.
    game.players.push(("Bystander", [500_000.0, 0.0, 30_000.0], [60.0, 0.0, 0.0]));
    watch_fight(&mut game, "bystander", 3_600, 30).await;
    // A player has to be 25 m + 3 s at 80 m/s + 250 m from the line of a long shot.
    let clear_s = (25.0 + 3.0 * 80.0 + 250.0) / 60.0;
    let shots = &game.gun.as_ref().unwrap().shots;
    assert!(!shots.is_empty() && shots.iter().all(|shot| shot.0 >= clear_s), "{shots:?}");
    assert_eq!(hits_on(&game, "Bystander"), 0);
}

#[tokio::test(start_paused = true)]
async fn fight_back_holds_fire_while_a_rock_stands_between_and_not_for_one_behind_the_attacker() {
    // The rock is gone after 20 s.
    for (tag, centre, holds) in [("rock_between", [500_000.0, 0.0, 11_000.0], true), ("rock_behind", [500_000.0, 0.0, 30_000.0], false)] {
        let mut game = attacked("fire_weapon", [0.0; 3]);
        game.others = vec![("rock-2", centre, 3_000.0)];
        game.later.push((20.0, |game| game.others.clear()));
        watch_fight(&mut game, tag, 3_600, 40).await;
        let shots = &game.gun.as_ref().unwrap().shots;
        assert!(!shots.is_empty() && shots.iter().all(|shot| shot.0 >= 20.0) == holds, "{tag}: {shots:?}");
        assert_eq!(hits_on(&game, "Raider"), shots.len(), "{tag}");
    }
}

#[tokio::test(start_paused = true)]
async fn fight_back_holds_fire_while_a_slug_blocker_of_the_overlay_stands_between() {
    let mut game = attacked("fire_weapon", [0.0; 3]);
    let beside = temp_dir("slug_blocker_policy");
    let (policy, overlay) = (beside.join("policy.json"), beside.join("overlay.toml"));
    std::fs::write(&policy, fight_policy(0.05, 3_600)).unwrap();
    let wall = "[[slug_blockers]]\nname = \"Wall\"\nposition = [500000, 0, 11000]\nradius_m = 3000\n";
    std::fs::write(&overlay, format!("when_attacked = \"defend\"\nduel_policy_path = {policy:?}\n{wall}")).unwrap();
    let (_, log) = watch_game_with(&mut game, "slug_blocker", 30, None, Some(overlay)).await;
    let _ = std::fs::remove_dir_all(&beside);
    assert!(game.gun.as_ref().unwrap().shots.is_empty() && named(&log, "fight_shot").is_empty());
}

#[tokio::test(start_paused = true)]
async fn fight_back_fires_past_an_npc_that_the_game_lists_for_a_while_without_details() {
    let mut game = attacked("fire_weapon", [0.0; 3]);
    // Behind the attacker, on the line of fire.
    game.npcs = vec![Npc::new("npc-1", "Frail Mycena", [500_000.0, 0.0, 30_000.0])];
    game.later.push((6.0, |game| game.untold = Some("npc-1")));
    watch_fight(&mut game, "npc_without_details", 3_600, 30).await;
    let shots = &game.gun.as_ref().unwrap().shots;
    assert!(shots.iter().any(|shot| shot.0 > 6.0), "{shots:?}");
}

#[tokio::test(start_paused = true)]
async fn fight_back_gets_away_when_the_aimed_gun_cannot_fire() {
    for tag in ["out_of_slugs", "short_of_capacitor"] {
        let mut game = attacked("fire_weapon", [0.0; 3]);
        if tag == "out_of_slugs" {
            let gun = game.gun.as_mut().unwrap();
            (gun.loaded, gun.spare) = (0, 0);
        } else {
            game.capacitor_mj = 20.0;
        }
        watch_fight(&mut game, tag, 3_600, 60).await;
        let left_m = norm(sub(game.position, game.players[0].1));
        assert!(game.gun.as_ref().unwrap().shots.is_empty() && left_m > 25_000.0, "{tag}: {left_m:.0} m");
    }
}

#[tokio::test(start_paused = true)]
async fn each_rule_answers_an_attack_as_the_overlay_says() {
    // From 22 km fighting Raider is better than leaving with 5%, and worse with 40%. A policy of -1 s has ended.
    for (rule, fight_lose, holds_s, fights) in [
        ("leave", 0.05, 3_600, false),
        ("defend", 0.40, 3_600, false),
        ("fight", 0.40, -1, true),
    ] {
        let mut game = attacked("fire_weapon", [0.0; 3]);
        let log = watch_fight_by(&mut game, rule, rule, fight_lose, holds_s, 40, None).await;
        let shots = game.gun.as_ref().unwrap().shots.len();
        let left_m = norm(sub(game.position, game.players[0].1));
        assert_eq!((shots > 0, left_m > 25_000.0), (fights, !fights), "{rule}: {shots} shots, {left_m:.0} m away");
        let gates = named(&log, "duel_gate");
        // The ship that leaves weighs no fight, and one that defends itself tells why it leaves.
        match rule {
            "leave" => assert!(gates.is_empty(), "{gates:?}"),
            "defend" => assert!(gates[0]["reason"].to_string().contains("that of leaving 30.0%"), "{gates:?}"),
            _ => assert_eq!(gates[0]["gate_pass"], true, "{gates:?}"),
        }
    }
}

#[tokio::test(start_paused = true)]
async fn the_daemon_takes_a_changed_duel_policy_at_once_and_keeps_the_last_for_one_it_cannot_read() {
    // By the first policy fighting Raider is worse than leaving it. After 3 s another takes its place, and Raider
    // attacks after 6 s.
    for (tag, second, fights) in [("better", Some(0.05), true), ("unreadable", None, false)] {
        let beside = temp_dir(&format!("{tag}_policy"));
        let (path, overlay) = (beside.join("policy.json"), beside.join("overlay.toml"));
        std::fs::write(&path, fight_policy(0.40, 3_600)).unwrap();
        std::fs::write(&overlay, format!("when_attacked = \"defend\"\nduel_policy_path = {path:?}\n")).unwrap();
        let mut game = attacked("fire_weapon", [0.0; 3]);
        game.later = vec![(6.0, RAIDER_HITS)];
        let written = second.map_or_else(|| "{".to_owned(), |fight_lose| fight_policy(fight_lose, 3_600));
        let rewrite = move || {
            // Whole, as a writer should: a new file that takes the old one's name.
            let new = path.with_extension("new");
            std::fs::write(&new, written).unwrap();
            let file = std::fs::File::options().write(true).open(&new).unwrap();
            file.set_modified(std::time::SystemTime::now() + Duration::from_secs(5)).unwrap();
            std::fs::rename(new, path).unwrap();
        };
        game.then = Some((3.0, Box::new(rewrite)));
        let (_, log) = watch_game_with(&mut game, tag, 30, None, Some(overlay)).await;
        let _ = std::fs::remove_dir_all(&beside);
        let (taken, refused) = (named(&log, "duel_policy_reloaded").len(), named(&log, "duel_policy_refused").len());
        assert_eq!((taken, refused), if fights { (1, 0) } else { (0, 1) }, "{tag}");
        let shots = game.gun.as_ref().unwrap().shots.len();
        assert_eq!(shots > 0, fights, "{tag}: {shots} shots");
    }
}

/// A ship with a Railgun that is off, as a pilot keeps it for its power, and Raider 22 km away, who comes to attack it
/// after `attacks_s`.
fn gun_off(attacks_s: f64) -> LeapGame {
    let mut game = attacked("fire_weapon", [0.0; 3]);
    game.gun.as_mut().unwrap().online_s = f64::INFINITY;
    game.later = vec![(attacks_s, RAIDER_HITS)];
    game
}

#[tokio::test(start_paused = true)]
async fn a_defence_switches_the_gun_on_for_a_player_who_could_attack_and_fights_with_it() {
    // Before the attack, and during the escape from one that comes at once.
    for (tag, attacks_s) in [("gun_comes_on", 8.0), ("gun_comes_on_in_an_escape", 0.0)] {
        let mut game = gun_off(attacks_s);
        let log = watch_fight(&mut game, tag, 3_600, 40).await;
        let gun = game.gun.as_ref().unwrap();
        let switches = named(&log, "gun_power");
        assert_eq!(switches.len(), 1, "{tag}: {switches:?}");
        assert_eq!(switches[0]["online"], true);
        let reason = switches[0]["reason"].as_str().unwrap();
        assert!(reason.contains(r#""Raider" 22.0 km away could attack the ship"#), "{tag}: {reason}");
        assert!(gun.online_s < attacks_s.max(4.0), "{tag}: online after {:.1} s", gun.online_s);
        assert!(!gun.shots.is_empty() && gun.shots.iter().all(|shot| shot.0 > attacks_s), "{tag}: {:?}", gun.shots);
    }
}

#[tokio::test(start_paused = true)]
async fn a_defence_fights_nobody_whom_the_game_has_not_named_in_a_hit() {
    // Raider looks on while an NPC ship hits the ship, or while something that the game does not name does, or Raider
    // locks the ship without a hit.
    let npc_hits: Change = |game| {
        game.attackers = vec!["Frail Mycena"];
        game.ship.hull_damage += 30.0;
        game.tell_of_hit("30 from Frail Mycena - Cutting Laser - Hits");
    };
    let nameless_hits: Change = |game| {
        game.ship.hull_damage += 33.0;
        game.tell_of_hit("33 from Some object - Cutting Laser - Hits");
    };
    let locks: Change = |game| game.attackers = vec!["Raider"];
    for (tag, comes) in [("npc_hits", npc_hits), ("nameless_hits", nameless_hits), ("raider_locks", locks)] {
        let mut game = attacked("fire_weapon", [0.0; 3]);
        game.raiders = vec![("Frail Mycena", [500_000.0, 9_000.0, 0.0], [0.0; 3])];
        game.later = vec![(2.0, comes)];
        let log = watch_fight(&mut game, tag, 3_600, 40).await;
        assert!(game.gun.as_ref().unwrap().shots.is_empty(), "{tag}: {:?}", game.gun.as_ref().unwrap().shots);
        let gates = named(&log, "duel_gate");
        assert!(gates.iter().all(|gate| gate["attacker_ball_id"].is_null()), "{tag}: {gates:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_defence_leaves_two_pilots_who_have_hit_the_ship_as_its_odds_are_for_one_against_one() {
    // Second is 25 km away, off the line to Raider, and hits the ship just after Raider does, or not at all.
    let second_hits: Change = |game| {
        game.attackers.push("Second");
        game.ship.hull_damage += 26.0;
        game.tell_of_hit("26 from Second [TAG] - Cutting Laser - Hits");
    };
    for (tag, both) in [("one_hits", false), ("two_hit", true)] {
        let mut game = attacked("fire_weapon", [0.0; 3]);
        game.players.push(("Second", [500_000.0, 25_000.0, 0.0], [0.0; 3]));
        if both {
            game.later.push((0.0, second_hits));
        }
        let log = watch_fight(&mut game, tag, 3_600, 20).await;
        let shots = &game.gun.as_ref().unwrap().shots;
        assert_eq!(shots.is_empty(), both, "{tag}: {shots:?}");
        let why = "2 pilots have hit the ship, and the duel policy's odds are for one against one";
        let gates = named(&log, "duel_gate");
        assert_eq!(gates.iter().any(|gate| gate["reason"] == why && gate["gate_pass"] == false), both, "{tag}: {gates:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_fight_takes_the_lock_of_a_stranger_for_an_attack_and_never_shoots_a_tribe_mate() {
    let locks: Change = |game| game.attackers = vec!["Raider"];
    for (tag, tribe, comes, fights) in [
        ("stranger_locks", None, locks, true),
        ("mate_locks", Some(vec!["Raider"]), locks, false),
        ("mate_hits", Some(vec!["Raider"]), RAIDER_HITS, false),
    ] {
        let mut game = attacked("fire_weapon", [0.0; 3]);
        game.tribe = tribe;
        game.later = vec![(2.0, comes)];
        watch_fight_by(&mut game, tag, "fight", 0.40, 3_600, 30, None).await;
        let shots = &game.gun.as_ref().unwrap().shots;
        assert_eq!(!shots.is_empty(), fights, "{tag}: {shots:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn the_gun_goes_off_again_a_while_after_no_player_could_attack() {
    let mut game = gun_off(f64::INFINITY);
    let gone: Change = |game| game.players.clear();
    game.later = vec![(10.0, gone)];
    let log = watch_fight(&mut game, "gun_goes_off", 3_600, 60).await;
    let switches: Vec<_> = named(&log, "gun_power").iter().map(|switch| switch["online"].clone()).collect();
    assert_eq!(switches, [json!(true), json!(false)]);
    let gun = game.gun.as_ref().unwrap();
    assert!((40.0..52.0).contains(&gun.offline_s), "offline after {:.1} s", gun.offline_s);
}

#[tokio::test(start_paused = true)]
async fn every_gun_goes_off_once_the_ship_has_rested_and_those_come_on_again_together_for_a_player() {
    // Two Railguns that the pilot has left on, while the ship rests with nobody near it, until Raider comes at 60 s.
    let mut game = gun_off(f64::INFINITY);
    game.gun.as_mut().unwrap().online_s = 0.0;
    game.second_gun = Some(Gun { id: SECOND_RAILGUN_ID, online_s: 0.0, loaded: 20, ..Gun::default() });
    game.players.clear();
    let comes: Change = |game| {
        for gun in [&game.gun, &game.second_gun] {
            let offline_s = gun.as_ref().unwrap().offline_s;
            assert!((30.0..42.0).contains(&offline_s), "offline after {offline_s:.1} s");
        }
        game.players = vec![("Raider", [500_000.0, 0.0, 22_000.0], [10.0, 0.0, 0.0])];
    };
    game.later = vec![(60.0, comes)];
    let log = watch_fight(&mut game, "guns_rest", 3_600, 75).await;
    let switches = named(&log, "gun_power");
    let told: Vec<_> = switches.iter().map(|switch| (&switch["online"], &switch["guns"], switch["reason"].as_str().unwrap())).collect();
    let rested = "the ship has been calm for 30 s with no feral, fightable player, or drill";
    let comes = r#""Raider" 22.0 km away could attack the ship"#;
    assert_eq!(told, [(&json!(false), &json!(2), rested), (&json!(true), &json!(2), comes)], "{switches:?}");
    for gun in [&game.gun, &game.second_gun] {
        let gun = gun.as_ref().unwrap();
        assert!((60.0..64.0).contains(&gun.online_s) && gun.offline_s.is_infinite(), "online after {:.1} s", gun.online_s);
    }
}

#[tokio::test(start_paused = true)]
async fn a_mission_with_a_drill_to_fly_switches_on_the_guns_that_are_off() {
    let mut game = gun_off(f64::INFINITY);
    game.players.clear();
    game.second_gun = Some(Gun { id: SECOND_RAILGUN_ID, online_s: f64::INFINITY, loaded: 20, ..Gun::default() });
    let mission = json!([{"do": "wait", "seconds": 20}, {"do": "kite_drill", "max_shots": 2}]).to_string();
    let log = watch_fight_by(&mut game, "drill_guns", "defend", 0.05, 3_600, 10, Some(&mission)).await;
    let switches = named(&log, "gun_power");
    let first = switches.first().map(|switch| (&switch["online"], &switch["guns"], switch["reason"].as_str().unwrap()));
    assert_eq!(first, Some((&json!(true), &json!(2), "a mission flies a drill")), "{switches:?}");
    for gun in [&game.gun, &game.second_gun] {
        let online_s = gun.as_ref().unwrap().online_s;
        assert!(online_s < 5.0, "online after {online_s:.1} s");
    }
}

#[tokio::test(start_paused = true)]
async fn the_gun_stays_off_unloaded_short_of_power_or_when_the_ship_leaves() {
    for (tag, why) in [
        ("unloaded", Some("it holds no charges")),
        ("short_of_power", Some("it needs 2.61 MW, and 0.00 of the generator's 2.00 MW are in use")),
        ("leave", None),
    ] {
        let mut game = gun_off(f64::INFINITY);
        match tag {
            "unloaded" => game.gun.as_mut().unwrap().loaded = 0,
            "short_of_power" => game.generator_mw = 2.0,
            _ => {}
        }
        let rule = if tag == "leave" { "leave" } else { "defend" };
        let log = watch_fight_by(&mut game, tag, rule, 0.05, 3_600, 30, None).await;
        assert!(named(&log, "gun_power").is_empty() && game.gun.as_ref().unwrap().online_s.is_infinite(), "{tag}");
        let held = named(&log, "gun_stays_off");
        let told = held.iter().map(|held| held["reason"].as_str().unwrap()).collect::<Vec<_>>();
        assert_eq!(told.len(), usize::from(why.is_some()), "{tag}: {told:?}");
        assert!(why.is_none_or(|why| told[0].ends_with(why)), "{tag}: {told:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn the_daemon_leaves_a_gun_that_reaches_it_from_beyond_25_km() {
    const KNOWN: &str = r#"{
        "pilots": {"Gunner": {"Long Gun": 2}},
        "weapons": {"Long Gun": {"range_m": 40000, "damage_by_s": [600, 600, 1200]}}
    }"#;
    let beside = temp_dir("long_gun");
    std::fs::write(beside.join("overlay.toml"), "avoid_pilots = []\n").unwrap();
    let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
    game.players = vec![("Gunner", [500_000.0, 0.0, 30_000.0], [0.0; 3])];
    let weapons = beside.join(crate::overlay::WEAPONS_FILE);
    game.then = Some((5.0, Box::new(move || std::fs::write(weapons, KNOWN).unwrap())));
    let overlay_path = Some(beside.join("overlay.toml"));
    let (_, log) = watch_game_with(&mut game, "gunner", 60, None, overlay_path).await;
    let _ = std::fs::remove_dir_all(&beside);
    let left = norm(sub(game.position, game.players[0].1));
    assert!(left > 40_000.0, "stopped {left:.0} m from it: {:?}", named(&log, "contact"));
    assert_eq!(game.engaged.len(), 1);
}

#[tokio::test(start_paused = true)]
async fn mission_fight_settings_apply_while_flying_and_revert_on_end_failure_and_restart() {
    // 1. Active hunt mission overrides overlay `when_attacked = "leave"` and default `max_death_chance` (0.10):
    //    even with a high-danger bystander ("Gunner" at 28 km) and Raider attacking during a `wait` step,
    //    the ship stays and fights back instead of leaving.
    const KNOWN: &str = r#"{
        "pilots": {"Gunner": {"Long Gun": 2}},
        "weapons": {"Long Gun": {"range_m": 40000, "damage_by_s": [600, 600, 1200]}}
    }"#;
    let dir = temp_dir("mission_fight_active");
    let overlay_path = dir.join("overlay.toml");
    std::fs::write(&overlay_path, "when_attacked = \"leave\"\n").unwrap();
    std::fs::write(dir.join(crate::overlay::WEAPONS_FILE), KNOWN).unwrap();
    let hunt_json = json!({
        "format": 1,
        "name": "Hunt With Overrides",
        "when_attacked": "fight",
        "max_death_chance": 1.0,
        "steps": [{"do": "wait", "seconds": 30}]
    })
    .to_string();
    let mut game = attacked("fire_weapon", [0.0; 3]);
    game.players.push(("Gunner", [500_000.0, 28_000.0, 0.0], [0.0; 3]));
    game.later = vec![(2.0, RAIDER_HITS)];
    let (_, log) = watch_game_with(&mut game, "hunt_on", 20, Some(&hunt_json), Some(overlay_path.clone())).await;
    assert!(
        !game.gun.as_ref().unwrap().shots.is_empty(),
        "mission when_attacked=fight + max_death_chance=1.0 must fight back despite overlay=leave and Gunner: {:?}",
        named(&log, "duel_gate")
    );
    assert!(norm(sub(game.position, game.players[0].1)) < 25_000.0, "must hold station while hunt flies");

    // 2. Once the mission ends (short 1 s wait completes at t=1 s), Raider hits at t=5 s -> ship is back
    //    on overlay `when_attacked = "leave"` and leaves without firing a shot.
    let short_json = json!({
        "format": 1,
        "name": "Short Hunt",
        "when_attacked": "fight",
        "max_death_chance": 1.0,
        "steps": [{"do": "wait", "seconds": 1}]
    })
    .to_string();
    let mut game_after = attacked("fire_weapon", [0.0; 3]);
    game_after.later = vec![(5.0, RAIDER_HITS)];
    let (_, log_after) = watch_game_with(&mut game_after, "hunt_done", 25, Some(&short_json), Some(overlay_path.clone())).await;
    assert!(
        game_after.gun.as_ref().unwrap().shots.is_empty(),
        "after mission completes, overlay when_attacked=leave must apply: {:?}",
        named(&log_after, "duel_gate")
    );
    assert!(
        norm(sub(game_after.position, game_after.players[0].1)) > 25_000.0,
        "after mission completes, ship must leave when hit"
    );

    // 3. On fatal failure (unmet requirement / fatal step error), the goal is dropped and settings revert immediately.
    let fail_json = json!({
        "format": 1,
        "name": "Failing Hunt",
        "when_attacked": "fight",
        "max_death_chance": 1.0,
        "steps": [{"do": "uninstall", "type": "Nonexistent Module XYZ"}]
    })
    .to_string();
    let mut game_fail = attacked("fire_weapon", [0.0; 3]);
    game_fail.later = vec![(6.0, RAIDER_HITS)];
    let (_, log_fail) = watch_game_with(&mut game_fail, "hunt_fail", 25, Some(&fail_json), Some(overlay_path.clone())).await;
    assert!(
        game_fail.gun.as_ref().unwrap().shots.is_empty(),
        "after mission fails, overlay when_attacked=leave must apply: {:?}",
        named(&log_fail, "goal_failed")
    );
    assert!(
        norm(sub(game_fail.position, game_fail.players[0].1)) > 25_000.0,
        "after mission fails, ship must leave when hit"
    );

    // 4. On restart, daemon_state.json never persists mission fight overrides, so even if a prior goal
    //    lingered in daemon_state.json while stack.toml is empty, tick 1 starts on overlay defaults.
    let restart_state = dir.join("daemon_state.json");
    let mut saved = crate::arbiter::ArbiterState { file: Some(restart_state.clone()), ..Default::default() };
    let mut goal = crate::arbiter::mission_to_active_goal(
        "crashed-hunt",
        1,
        "deadbeef",
        &[crate::step::MissionStep::new(crate::step::Step::Wait {
            seconds: 60.0,
            reason: None,
            until: None,
            power_off: false,
        })],
    )
    .unwrap();
    goal.when_attacked = Some(crate::duel::WhenAttacked::Fight);
    goal.max_death_chance = Some(1.0);
    saved.goals.push(goal);
    saved.save().unwrap();
    let reloaded = crate::arbiter::ArbiterState::load(&restart_state).unwrap();
    assert_eq!(reloaded.goals[0].when_attacked, None, "when_attacked must never persist to daemon_state.json");
    assert_eq!(reloaded.goals[0].max_death_chance, None, "max_death_chance must never persist to daemon_state.json");

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn shield_up_disarms_online_guns_immediately_and_moving_ship_still_disarms_after_calm() {
    use crate::exec::leap_game::Shield;

    // 1. With Displacement Shield up and both Railguns online at start, the daemon switches both off right away
    //    (well before the 30 s calm timer) without lowering the shield.
    let mut game = gun_off(f64::INFINITY);
    game.gun.as_mut().unwrap().online_s = 0.0;
    game.second_gun = Some(Gun { id: SECOND_RAILGUN_ID, online_s: 0.0, loaded: 20, ..Gun::default() });
    game.shield = Some(Shield::up());
    game.players.clear();
    let dir = temp_dir("guns_shielded");
    let overlay_path = dir.join("overlay.toml");
    std::fs::write(&overlay_path, "shield_at_rest = true\n").unwrap();
    let (_, log) = watch_game_with(&mut game, "guns_shielded", 15, None, Some(overlay_path)).await;
    let _ = std::fs::remove_dir_all(&dir);
    let switches = named(&log, "gun_power");
    assert_eq!(switches.len(), 1, "{switches:?}");
    assert_eq!(switches[0]["online"], json!(false));
    assert_eq!(switches[0]["guns"], json!(2));
    assert_eq!(switches[0]["reason"], json!("the Displacement Shield is raised"));
    assert!(game.is_shielded(), "turning guns off must not lower the Displacement Shield");
    for gun in [&game.gun, &game.second_gun] {
        let offline_s = gun.as_ref().unwrap().offline_s;
        assert!(offline_s < 5.0, "expected immediate disarm behind shield, got {offline_s:.1} s");
    }

    // 2. A ship moving in calm space (above parked speed) still switches pre-existing online guns off after 30 s.
    let mut moving = gun_off(f64::INFINITY);
    moving.gun.as_mut().unwrap().online_s = 0.0;
    moving.second_gun = Some(Gun { id: SECOND_RAILGUN_ID, online_s: 0.0, loaded: 20, ..Gun::default() });
    moving.players.clear();
    moving.velocity = [200.0, 0.0, 0.0];
    let log = watch_fight(&mut moving, "guns_moving_calm", 3_600, 45).await;
    let switches = named(&log, "gun_power");
    assert_eq!(switches.len(), 1, "{switches:?}");
    assert_eq!(switches[0]["online"], json!(false));
    assert_eq!(switches[0]["guns"], json!(2));
    for gun in [&moving.gun, &moving.second_gun] {
        let offline_s = gun.as_ref().unwrap().offline_s;
        assert!((30.0..42.0).contains(&offline_s), "moving calm ship did not disarm at 30 s: {offline_s:.1} s");
    }
}

#[tokio::test(start_paused = true)]
async fn autonomous_feral_fight_engages_frail_mycena_and_leaves_cairds_reporting_choice() {
    // 1. Parked armed ship (even on overlay `when_attacked = "leave"` with guns initially offline):
    //    4 Frail Mycena close to 20 km -> guns come on, ship shoots back, and logs one-line `fight_or_leave`.
    let mut game = gun_off(f64::INFINITY);
    game.players.clear();
    game.gun.as_mut().unwrap().loaded = 4;
    game.gun.as_mut().unwrap().spare = 60;
    game.mock.set_default("list_cargo", json!({"items": [{"type_name": "Railgun Slug", "quantity": 60}]}));
    game.npcs = ["fm-0", "fm-1", "fm-2", "fm-3"]
        .into_iter()
        .enumerate()
        .map(|(i, id)| Npc {
            seen_s: Some(-10.0),
            ..Npc::new(id, "Frail Mycena", add(game.position, [0.0, 20_000.0 + 100.0 * i as f64, 0.0]))
        })
        .collect();
    let log = watch_fight_by(&mut game, "auto_feral_fight", "leave", 0.05, 3_600, 15, None).await;
    let decisions = named(&log, "fight_or_leave");
    assert!(
        decisions.iter().any(|d| d["kind"] == "feral" && d["choice"] == "fight" && d["summary"].as_str().unwrap_or("").starts_with("fight: 4 Frail Mycena")),
        "expected feral fight decision: {decisions:?}"
    );
    assert!(
        !game.gun.as_ref().unwrap().shots.is_empty(),
        "armed ship should power guns on and shoot back at 4 Frail Mycena: {:?}",
        named(&log, "gun_power")
    );
    assert!(
        escapes(&log).is_empty(),
        "ship should stay and fight 4 Frail Mycena instead of escaping: {:?}",
        escapes(&log)
    );

    // 2. Cairds pack closing to 15 km: `decide_ferals` chooses `leave` ("wait for plan"), logs `fight_or_leave`,
    //    and does not shoot them autonomously.
    let mut caird_game = gun_off(0.0);
    caird_game.players.clear();
    caird_game.gun.as_mut().unwrap().loaded = 4;
    caird_game.gun.as_mut().unwrap().spare = 60;
    caird_game.mock.set_default("list_cargo", json!({"items": [{"type_name": "Railgun Slug", "quantity": 60}]}));
    caird_game.npcs = ["c-0", "c-1", "c-2", "c-3", "c-4"]
        .into_iter()
        .enumerate()
        .map(|(i, id)| Npc {
            seen_s: Some(-10.0),
            ..Npc::new(id, "Caird", add(caird_game.position, [0.0, 15_000.0 + 100.0 * i as f64, 0.0]))
        })
        .collect();
    let caird_log = watch_fight_by(&mut caird_game, "auto_feral_cairds", "leave", 0.05, 3_600, 12, None).await;
    let caird_decisions = named(&caird_log, "fight_or_leave");
    assert!(
        caird_decisions.iter().any(|d| d["kind"] == "feral" && d["choice"] == "leave" && d["reason"].as_str().unwrap_or("").contains("wait for plan")),
        "expected feral leave decision for Cairds: {caird_decisions:?}"
    );
    assert!(
        caird_game.gun.as_ref().unwrap().shots.is_empty(),
        "must not autonomously shoot Cairds without a plan"
    );

    // 3. Mid-fight hull-drop break-off latches broken_off and escapes cleanly instead of oscillating
    //    back into fighting on tick N+1 when hull is still above the 55% floor.
    let mut break_game = gun_off(0.0);
    break_game.fit_cast_gear();
    break_game.players.clear();
    break_game.gun.as_mut().unwrap().loaded = 4;
    break_game.gun.as_mut().unwrap().spare = 60;
    break_game.mock.set_default("list_cargo", json!({"items": [{"type_name": "Railgun Slug", "quantity": 60}]}));
    break_game.npcs = ["fm-0", "fm-1", "fm-2", "fm-3"]
        .into_iter()
        .enumerate()
        .map(|(i, id)| Npc {
            seen_s: Some(-10.0),
            hull: 50_000.0,
            ..Npc::new(id, "Frail Mycena", add(break_game.position, [0.0, 20_000.0 + 100.0 * i as f64, 0.0]))
        })
        .collect();
    // At t=3 s (while mid-fight, 0 kills), deal 350 HP damage (hull still 1,750/2,100 = 83% > 55% floor,
    // projected remaining 4*350 = 1,400 HP >= 595 HP spendable above 55% floor) -> must break off & stay out.
    break_game.later = vec![(3.0, |g| g.ship.hull_damage = 350.0)];
    let break_log = watch_fight_by(&mut break_game, "auto_feral_break_off", "leave", 0.05, 3_600, 15, None).await;
    let break_decisions: Vec<_> = named(&break_log, "fight_or_leave")
        .into_iter()
        .filter(|d| d["kind"] == "feral")
        .collect();
    assert!(
        break_decisions.iter().any(|d| d["choice"] == "fight"),
        "expected initial fight before hull drop: {break_decisions:?}"
    );
    let leave_idx = break_decisions
        .iter()
        .position(|d| d["choice"] == "leave")
        .unwrap_or_else(|| panic!("expected mid-fight leave on hull drop: {break_decisions:?}"));
    assert!(
        !break_decisions[leave_idx..].iter().any(|d| d["choice"] == "fight"),
        "must not oscillate back into fight after breaking off: {break_decisions:?}"
    );
    assert!(
        !escapes(&break_log).is_empty(),
        "breaking off mid-fight above 55% floor must trigger escape: {:?}",
        named(&break_log, "mode")
    );
}

#[tokio::test(start_paused = true)]
async fn a_ship_that_rests_without_power_has_it_back_for_raiders_at_hand_and_fights_them() {
    let mut game = gun_off(0.0);
    game.players.clear();
    (game.gun.as_mut().unwrap().loaded, game.gun.as_mut().unwrap().spare) = (4, 60);
    game.mock.set_default("list_cargo", json!({"items": [{"type_name": "Railgun Slug", "quantity": 60}]}));
    let come: Change = |game| {
        assert!(game.is_dark, "it does not rest without power");
        let (place, seen_s) = (add(game.position, [0.0, 20_000.0, 0.0]), Some(game.time_s - 10.0));
        game.npcs = ["fm-0", "fm-1"].map(|id| Npc { seen_s, ..Npc::new(id, "Frail Mycena", place) }).into();
    };
    game.later = vec![(20.0, come)];
    let wait = r#"[{"do": "wait", "seconds": 3600, "reason": "fuel", "until": "fuel_arrives", "power_off": true}]"#;
    let log = watch_fight_by(&mut game, "dark_feral_fight", "leave", 0.05, 3_600, 50, Some(wait)).await;
    let orders = told(&log, "arbiter");
    let power_s: Vec<f64> = orders.iter().filter(|order| order.0 == "P1:power").map(|order| order.1).collect();
    assert!(power_s.len() >= 2 && (20.0..25.0).contains(&power_s[1]), "{orders:?}");
    let shots = &game.gun.as_ref().unwrap().shots;
    assert!(!shots.is_empty() && shots.iter().all(|shot| shot.0 > power_s[1]), "{shots:?}, {orders:?}");
    assert!(escapes(&log).is_empty(), "{:?}", escapes(&log));
}

#[tokio::test(start_paused = true)]
async fn wreck_round_without_combat_scope_yields_to_daemon_feral_fight_then_loots_and_respects_power() {
    // 1. Plain wreck_round (clear: None -> allowed_scopes has no "combat") encountering 3 Frail Mycenas
    //    at 20 km with offline Railgun + slugs + sufficient power yields cleanly to P0:feral_fight,
    //    kills all 3, and resumes wreck_round to loot the wreck with zero goal_errors and zero escapes.
    let mut game = gun_off(f64::INFINITY);
    game.players.clear();
    let gun = game.gun.as_mut().unwrap();
    gun.damage = 1_500.0;
    gun.loaded = 4;
    gun.spare = 36;
    game.mock.set_default("list_cargo", json!({"items": [{"type_name": "Railgun Slug", "quantity": 36}]}));
    let wreck_at = add(game.position, [0.0, 20_000.0, 0.0]);
    game.wrecks = vec![("guarded", "Spawn Container", wreck_at)];
    let offsets = [[-1_000.0, 0.0, 0.0], [1_000.0, 0.0, 0.0], [0.0, 0.0, 1_000.0]];
    game.npcs = ["fm-0", "fm-1", "fm-2"]
        .into_iter()
        .zip(offsets)
        .map(|(id, off)| Npc {
            seen_s: Some(-10.0),
            ..Npc::new(id, "Frail Mycena", add(wreck_at, off))
        })
        .collect();
    let mission = json!([{
        "do": "wreck_round",
        "lookouts": [],
        "return_to": game.position,
        "refuel": false,
        "nearby_m": 160_000.0
    }])
    .to_string();
    let log = watch_fight_by(&mut game, "wreck_round_feral_yield", "leave", 0.05, 3_600, 55, Some(&mission)).await;
    assert!(
        game.looted.contains(&"guarded"),
        "wreck_round must resume and loot after P0:feral_fight clears 3 Frail Mycenas; shots={:?}, looted={:?}, arbiter={:?}, decisions={:?}",
        game.gun.as_ref().unwrap().shots,
        game.looted,
        named(&log, "arbiter"),
        named(&log, "fight_or_leave")
    );
    assert!(
        named(&log, "goal_error").is_empty(),
        "feral yield must not book goal_error: {:?}",
        named(&log, "goal_error")
    );
    assert!(
        escapes(&log).is_empty(),
        "must fight 3 Frail Mycenas instead of escaping: {:?}",
        escapes(&log)
    );

    // 2. Mid-approach spawn during plain wreck_round (no combat scope):
    //    3 Frail Mycenas appear while Leaping to a wreck 100 km away -> wreck_round yields cleanly
    //    via wreck_feral_yield, P0:feral_fight kills all 3, and wreck_round resumes and loots it.
    let mut mid = gun_off(f64::INFINITY);
    mid.players.clear();
    let mid_gun = mid.gun.as_mut().unwrap();
    mid_gun.damage = 1_500.0;
    mid_gun.loaded = 4;
    mid_gun.spare = 36;
    mid.mock.set_default("list_cargo", json!({"items": [{"type_name": "Railgun Slug", "quantity": 36}]}));
    let far_wreck = add(mid.position, [0.0, 100_000.0, 0.0]);
    mid.wrecks = vec![("mid-guarded", "Spawn Container", far_wreck)];
    mid.later = vec![(14.0, |g| {
        let base = add([500_000.0, 0.0, 0.0], [0.0, 100_000.0, 0.0]);
        let offs = [[-1_000.0, 0.0, 0.0], [1_000.0, 0.0, 0.0], [0.0, 0.0, 1_000.0]];
        g.npcs = ["fm-m0", "fm-m1", "fm-m2"]
            .into_iter()
            .zip(offs)
            .map(|(id, off)| Npc { seen_s: Some(g.time_s - 5.0), ..Npc::new(id, "Frail Mycena", add(base, off)) })
            .collect();
    })];
    let mid_mission = json!([{
        "do": "wreck_round",
        "lookouts": [],
        "return_to": mid.position,
        "refuel": false,
        "nearby_m": 160_000.0
    }])
    .to_string();
    let mid_log = watch_fight_by(&mut mid, "wreck_round_mid_feral_yield", "leave", 0.05, 3_600, 110, Some(&mid_mission)).await;
    assert!(
        !named(&mid_log, "wreck_feral_yield").is_empty(),
        "expected wreck_round to yield mid-approach for P0:feral_fight: arbiter={:?}",
        named(&mid_log, "arbiter")
    );
    assert!(
        mid.looted.contains(&"mid-guarded"),
        "wreck_round must resume and loot mid-approach wreck after P0:feral_fight clears 3 Frail Mycenas; shots={:?}, looted={:?}",
        mid.gun.as_ref().unwrap().shots,
        mid.looted
    );
    assert!(
        named(&mid_log, "goal_error").is_empty(),
        "mid-approach feral yield must not book goal_error: {:?}",
        named(&mid_log, "goal_error")
    );
    assert!(escapes(&mid_log).is_empty(), "must stay and kill instead of escaping: {:?}", escapes(&mid_log));

    // 3. Same 3 Frail Mycenas at rest with offline Railgun and generator power too low (1.0 MW < 2.61 MW):
    //    assess_ferals must report generator power shortfall and refuse to fight.
    let mut no_pwr = gun_off(f64::INFINITY);
    no_pwr.generator_mw = 1.0;
    no_pwr.players.clear();
    no_pwr.gun.as_mut().unwrap().loaded = 4;
    no_pwr.gun.as_mut().unwrap().spare = 36;
    no_pwr.mock.set_default("list_cargo", json!({"items": [{"type_name": "Railgun Slug", "quantity": 36}]}));
    no_pwr.npcs = ["fm-0", "fm-1", "fm-2"]
        .into_iter()
        .enumerate()
        .map(|(i, id)| Npc {
            seen_s: Some(-10.0),
            ..Npc::new(id, "Frail Mycena", add(no_pwr.position, [0.0, 20_000.0 + 100.0 * i as f64, 0.0]))
        })
        .collect();
    let no_pwr_log = watch_fight_by(&mut no_pwr, "auto_feral_no_power", "leave", 0.05, 3_600, 10, None).await;
    let decisions = named(&no_pwr_log, "fight_or_leave");
    assert!(
        decisions
            .iter()
            .any(|d| d["kind"] == "feral" && d["choice"] == "leave" && d["reason"].as_str().unwrap_or("").contains("generator power")),
        "expected leave due to generator power headroom: {decisions:?}"
    );
    assert!(no_pwr.gun.as_ref().unwrap().shots.is_empty(), "must not fire when gun lacks power");
}

/// A ship at rest in the shade with a loaded Railgun, and a Frail Mycena so far away that one slug destroys.
fn beside_a_feral(off_m: f64) -> LeapGame {
    let mut game = attacked("fire_weapon", [0.0; 3]);
    (game.players, game.later) = (Vec::new(), Vec::new());
    let gun = game.gun.as_mut().unwrap();
    (gun.damage, gun.loaded, gun.spare) = (1_500.0, 4, 36);
    game.mock.set_default("list_cargo", json!({"items": [{"type_name": "Railgun Slug", "quantity": 36}]}));
    let at = add(game.position, [0.0, off_m, 0.0]);
    game.npcs = vec![Npc { seen_s: Some(-10.0), ..Npc::new("fm-0", "Frail Mycena", at) }];
    game
}

/// What a test of looting needs to know when it fails.
fn about_kills(log: &[Value]) -> String {
    let start_ms = log.first().and_then(|line| line["ts_ms"].as_f64()).unwrap_or_default();
    let tells = |line: &&Value| {
        let name = line["name"].as_str().unwrap_or_default();
        let of_note = ["arbiter", "mode", "park", "fight_or_leave", "goal_error", "mission_done", "held_still", "drill_kill"];
        name.contains("kill") || name.contains("loot") || name.contains("step") || of_note.contains(&name)
    };
    let told = log.iter().filter(tells).map(|line| {
        let at_s = (line["ts_ms"].as_f64().unwrap_or_default() - start_ms) / 1e3;
        let what: String = line["payload"].to_string().chars().take(400).collect();
        format!("{at_s:.1} s {}: {what}", line["name"])
    });
    told.take(60).collect::<Vec<_>>().join("\n")
}

/// Somebody else than gmind, such as the pilot by hand, hits the Frail Mycena now and destroys it a while later, which
/// leaves a wreck where it was.
fn shot_by_hand(game: &mut LeapGame, hit_s: f64) {
    game.later = vec![
        (hit_s, |game: &mut LeapGame| game.tell_of_hit("57 to Frail Mycena - Cutting Laser - Hits")),
        (hit_s + 5.0, |game: &mut LeapGame| {
            game.tell_of_hit("57 to Frail Mycena - Cutting Laser - Hits");
            let at = game.npcs[0].from;
            game.npcs.clear();
            game.wrecks.push(("wreck-of-fm-0", "Wreck", at));
        }),
    ];
}

async fn watch_with(game: &mut LeapGame, tag: &str, ticks: u64, mission: Option<&str>, overlay: &str) -> Vec<Value> {
    let beside = temp_dir(&format!("{tag}_overlay"));
    let path = beside.join("overlay.toml");
    std::fs::write(&path, overlay).unwrap();
    let (_, log) = watch_game_with(game, tag, ticks, mission, Some(path)).await;
    let _ = std::fs::remove_dir_all(&beside);
    log
}

#[tokio::test(start_paused = true)]
async fn what_a_drill_without_loot_kills_destroyed_is_looted_before_the_mission_goes_on() {
    let mut game = beside_a_feral(20_000.0);
    let end = add(game.position, [0.0, 0.0, 8_000.0]);
    let mission = json!([
        {"do": "kite_drill", "types": ["Frail Mycena"], "max_kills": 1, "max_shots": 4},
        {"do": "flight", "to": "point", "point": end}
    ]);
    let log = watch_with(&mut game, "drill_kill_looted", 150, Some(&mission.to_string()), "").await;
    assert_eq!(game.looted, ["wreck-of-fm-0"], "{}", about_kills(&log));
    assert_eq!(named(&log, "kill_looted").len(), 1);
    let left_m = norm(sub(game.position, end));
    assert!(left_m < 1_000.0, "the mission has to go on after that: {left_m} m from its end");
}

#[tokio::test(start_paused = true)]
async fn a_kill_that_a_drill_could_not_loot_is_looted_once_that_passes() {
    let mut game = beside_a_feral(20_000.0);
    game.veiled = vec!["wreck-of-fm-0"];
    game.later = vec![(60.0, |game: &mut LeapGame| game.veiled.clear())];
    let mission = json!([
        {"do": "kite_drill", "types": ["Frail Mycena"], "max_kills": 1, "max_shots": 4, "loot_kills": true},
        {"do": "wait", "seconds": 120, "reason": "hold_in_shade", "until": "timer_elapsed"}
    ]);
    let log = watch_with(&mut game, "drill_kill_retried", 200, Some(&mission.to_string()), "").await;
    let refused = named(&log, "kill_not_looted");
    assert!(refused.len() == 1 && refused[0]["why"] == "nothing lies where it was destroyed", "{}", about_kills(&log));
    assert_eq!(game.looted, ["wreck-of-fm-0"], "{}", about_kills(&log));
}

#[tokio::test(start_paused = true)]
async fn a_run_ends_only_after_its_last_kills_are_looted() {
    let mut game = beside_a_feral(6_000.0);
    game.gun = None;
    let at = add(game.position, [0.0, 0.0, 6_000.0]);
    game.npcs.push(Npc { seen_s: Some(-10.0), ..Npc::new("m-1", "Mycena", at) });
    game.later = vec![
        (5.0, |game: &mut LeapGame| {
            game.tell_of_hit("57 to Frail Mycena - Cutting Laser - Hits");
            game.tell_of_hit("57 to Mycena - Cutting Laser - Hits");
        }),
        (10.0, |game: &mut LeapGame| {
            game.tell_of_hit("57 to Frail Mycena - Cutting Laser - Hits");
            game.tell_of_hit("57 to Mycena - Cutting Laser - Hits");
            let places: Vec<_> = game.npcs.drain(..).map(|npc| npc.from).collect();
            game.wrecks = vec![("wreck-of-fm-0", "Wreck", places[0]), ("wreck-of-m-1", "Wreck", places[1])];
        }),
    ];
    let mission = json!([{"do": "wait", "seconds": 14, "reason": "hold_in_shade", "until": "timer_elapsed"}]);
    let log = watch_with(&mut game, "last_kills_looted", 200, Some(&mission.to_string()), "").await;
    game.looted.sort();
    assert_eq!(game.looted, ["wreck-of-fm-0", "wreck-of-m-1"], "{}", about_kills(&log));
}

#[tokio::test(start_paused = true)]
async fn a_kill_in_self_defence_is_looted_without_an_order() {
    let mut game = beside_a_feral(20_000.0);
    game.npcs[0].locks_s = 0.0;
    let log = watch_fight_by(&mut game, "defence_kill_looted", "defend", 0.05, 3_600, 120, None).await;
    assert!(!game.gun.as_ref().unwrap().shots.is_empty(), "{:?}", named(&log, "fight_or_leave"));
    assert_eq!(game.looted, ["wreck-of-fm-0"], "{}", about_kills(&log));
}

#[tokio::test(start_paused = true)]
async fn a_kill_by_hand_during_a_mission_is_looted_and_the_mission_goes_on() {
    let mut game = beside_a_feral(6_000.0);
    game.gun = None;
    shot_by_hand(&mut game, 5.0);
    // (neither somebody else's wreck beside it nor what lay there before is ours)
    let beside_m = |off_m| add(game.position, [0.0, 6_000.0, off_m]);
    game.wrecks = vec![("wreck-of-another", "Wreck", beside_m(600.0)), ("site-cache", "Exclave Cache", beside_m(10.0))];
    let end = add(game.position, [0.0, 0.0, 8_000.0]);
    let mission = json!([
        {"do": "wait", "seconds": 20, "reason": "hold_in_shade", "until": "timer_elapsed"},
        {"do": "flight", "to": "point", "point": end}
    ]);
    let log = watch_with(&mut game, "hand_kill_looted", 150, Some(&mission.to_string()), "").await;
    assert_eq!(game.looted, ["wreck-of-fm-0"], "{}", about_kills(&log));
    let left_m = norm(sub(game.position, end));
    assert!(left_m < 1_000.0, "the mission has to go on after that: {left_m} m from its end");
}

#[tokio::test(start_paused = true)]
async fn a_kill_is_left_and_the_log_says_why_when_the_setting_or_danger_forbids_it() {
    let off = "loot_kills = false\n";
    let near = "loot_kills = { within_m = 3000, within_s = 30 }\n";
    let soon = "loot_kills = { within_s = 30 }\n";
    let by_mission = json!({
        "format": 1, "loot_kills": false,
        "steps": [{"do": "wait", "seconds": 60, "reason": "hold_in_shade", "until": "timer_elapsed"}]
    });
    for (tag, overlay, mission, is_guarded, why) in [
        ("loot_off", off, None, false, "`loot_kills` is off"),
        ("loot_off_by_mission", "", Some(by_mission.to_string()), false, "`loot_kills` is off"),
        ("loot_too_far", near, None, false, "beyond the 3 km of `loot_kills`"),
        ("loot_guarded", soon, None, true, "raiders are too close to it"),
    ] {
        let mut game = beside_a_feral(30_000.0);
        game.gun = None;
        shot_by_hand(&mut game, 5.0);
        if is_guarded {
            // Too far from the ship to bring Corruption there.
            game.raiders = vec![("Armilla", add(game.position, [0.0, 33_000.0, 0.0]), [0.0; 3])];
        }
        let log = watch_with(&mut game, tag, 80, mission.as_deref(), overlay).await;
        assert!(game.looted.is_empty(), "{tag}: {:?}\n{}", game.looted, about_kills(&log));
        let left = named(&log, "kill_not_looted");
        assert_eq!(left.len(), 1, "{tag}: {left:?}\n{}", about_kills(&log));
        assert!(left[0]["why"].as_str().unwrap().contains(why), "{tag}: {left:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_ship_that_goes_away_after_a_hit_is_no_kill_to_fly_to() {
    let mut game = beside_a_feral(20_000.0);
    game.gun = None;
    shot_by_hand(&mut game, 5.0);
    game.later.truncate(1);
    game.later.push((10.0, |game: &mut LeapGame| game.npcs.clear()));
    let from = game.position;
    let log = watch_with(&mut game, "no_kill", 150, None, "").await;
    assert!(norm(sub(game.position, from)) < 1_000.0, "{:?}", named(&log, "arbiter"));
    let left = named(&log, "kill_not_looted");
    assert!(left.len() == 1 && left[0]["why"].as_str().unwrap().contains("nothing to loot"), "{left:?}");
}

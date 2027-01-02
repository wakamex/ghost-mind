#[cfg(test)]
mod tests {
    use crate::duel::DuelPolicy;
    use crate::overlay::LocalOverlay;
    use crate::raid::{Raid, Target};
    use crate::group_fire::{Arms, Exposure};
    use ghost_world::safety_filter::{RiskEnvelope, SafetyCalibration, WorldState};
    use crate::runner::RunOptions;
    use crate::safety::{SafetyLimits, SafetySnapshot};
    use crate::step::{MissionStep, Step, parse_mission_str};
    use crate::duel::WhenAttacked;
    use ghost_world::shapes::{Vec3, add, dot, norm, normalize, scale, sub};
    use gmind_client::GhostClient;
    use serde_json::{Value, json};
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::time::Duration;
    use crate::safety::*;
    use crate::exec::gate::evaluate_step_safety;
    use crate::exec::leap_game::LeapGame;
    use gmind_client::MockClient;

    fn evaluate_inflight(
        snapshot: &SafetySnapshot,
        baseline_hull_damage: f64,
        limits: &SafetyLimits,
    ) -> SafetyVerdict {
        evaluate_step_safety(snapshot, baseline_hull_damage, limits, None, None)
    }

    #[test]
    fn cargo_fuel_counts_only_stacks_the_game_can_load() {
        let fuel_in_cargo = |stacks_kg: &[f64]| {
            let items: Vec<Value> = stacks_kg
                .iter()
                .map(|kg| json!({"type_id": 98667, "type_name": "D-Fuel", "quantity": kg}))
                .collect();
            let mut cache = StaggeredPollCache::default();
            cache.record_cargo(json!({"items": items}));
            cache.cached_cargo_fuel_kg()
        };
        // Any amount above zero makes the daemon's low-fuel guard start a refuel.
        assert_eq!(fuel_in_cargo(&[0.9; 23]), Some(0.0));
        assert_eq!(fuel_in_cargo(&[0.9, 40.5]), Some(40.5));
        // Non-fuel items whose name happens to contain "fuel" (such as Fuel Bay modules) must
        // never count as loadable cargo fuel.
        let mut bays_only = StaggeredPollCache::default();
        bays_only.record_cargo(json!({"items": [
            {"type_name": "Fuel Bay", "quantity": 2.0, "is_fuel": false},
            {"type_name": "Fuel Bay", "quantity": 2.0},
        ]}));
        assert_eq!(bays_only.cached_cargo_fuel_kg(), Some(0.0));
    }

    #[test]
    fn only_a_reading_from_the_weak_sun_itself_says_that_the_sun_is_mild() {
        // In a shadow, in weak sunlight, inside a station or just after a landing, and in a hot sun.
        for (external_k, mild) in [(0.0, false), (2.7, false), (22.7, true), (295.0, false), (560.0, false)] {
            let snap = SafetySnapshot { external_k, ..safe_snapshot() };
            assert_eq!(snap.is_in_mild_sun(300.0), mild, "{external_k} K");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_stands_raiders_only_while_nobody_else_can_have_hit_it() {
        const RAIDERS: &str = "41 from Frail Mycena - Penetrates";
        const LASER: &str = "9 from Stranger [TAG] - Cutting Laser - Hits";
        const UNNAMED: &str = "9 from Some object - Grazes";
        const NAMESAKE: &str = "9 from Frail Mycena - Cutting Laser - Hits";
        const STRANGER: Option<&str> = Some("Stranger");
        const FRIEND: Option<&str> = Some("Mate");
        type Case = (&'static str, Option<&'static str>, &'static [&'static str], f64, fn(&mut LeapGame), bool);
        let as_it_is: fn(&mut LeapGame) = |_| ();
        let has_cast: fn(&mut LeapGame) = |game| game.landed_s = game.time_s - 1.0;
        let add_hull: fn(&mut LeapGame) = |game| game.laid.hulls.push(("hull", 9_000.0));
        let cases: [Case; 14] = [
            ("nobody hits it", STRANGER, &[], 2.0, as_it_is, true),
            ("a raider's hit", STRANGER, &[RAIDERS], 2.0, as_it_is, true),
            ("the ship's own hit", STRANGER, &["120 to Caird - Railgun - Hits"], 2.0, as_it_is, true),
            ("a player's hit too", STRANGER, &[RAIDERS, LASER], 59.0, as_it_is, false),
            ("a player's hit long ago", STRANGER, &[LASER], 61.0, as_it_is, true),
            ("a player's hit before the last cast", STRANGER, &[LASER], 2.0, has_cast, true),
            ("a player who is called like a raider", STRANGER, &[NAMESAKE], 2.0, as_it_is, false),
            ("a raider that is gone", STRANGER, &[RAIDERS], 2.0, |game| game.raiders.clear(), true),
            ("a kind that was never seen", STRANGER, &["41 from Caird - Hits"], 2.0, as_it_is, false),
            ("a ship that is no raider", STRANGER, &["9 from Assembly - Hits"], 2.0, add_hull, false),
            ("an unnamed hit", STRANGER, &[UNNAMED], 2.0, as_it_is, false),
            ("an unnamed hit with no player in view", None, &[UNNAMED], 2.0, as_it_is, true),
            ("an unnamed hit beside a friend", FRIEND, &[UNNAMED], 2.0, as_it_is, true),
            ("a friend's hit", FRIEND, &["9 from Mate [TAG] - Cutting Laser - Hits"], 2.0, as_it_is, false),
        ];
        let limits = SafetyLimits { stands_raiders: true, ..SafetyLimits::default() };
        for (case, player, hits, later_s, then, stands) in cases {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
            (game.rock, game.landed_s) = (Some(([499_000.0, 0.0, 0.0], 500.0)), -1_000.0);
            game.raiders = vec![("Frail Mycena", [520_000.0, 0.0, 0.0], [0.0; 3])];
            game.players = player.map(|name| (name, [700_000.0, 0.0, 0.0], [0.0; 3])).into_iter().collect();
            game.tribe = FRIEND.map(|name| vec![name]);
            read_safety_snapshot(&mut game, &limits).await.unwrap();
            game.attackers = vec!["Frail Mycena"];
            hits.iter().for_each(|text| game.tell_of_hit(text));
            game.pass(later_s).await;
            then(&mut game);
            let snap = read_safety_snapshot(&mut game, &limits).await.unwrap();
            assert_eq!((snap.stands_raiders, snap.hit_by_another), (stands, !stands), "{case}");
            let verdict = evaluate_inflight(&snap, 0.0, &limits);
            assert_eq!(verdict == SafetyVerdict::Safe, stands, "{case}: {verdict:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_player_who_locks_a_ship_that_stands_raiders_counts_also_after_letting_go_of_it() {
        const STRANGER: (&str, f64) = ("Stranger", 40.0);
        let as_it_is: fn(&mut LeapGame) = |_| ();
        let has_cast: fn(&mut LeapGame) = |game| game.landed_s = game.time_s - 1.0;
        let limits = SafetyLimits { stands_raiders: true, ..SafetyLimits::default() };
        for (case, (who, km), event, later_s, then, stands) in [
            ("a lock", STRANGER, "locked_by", 2.0, as_it_is, false),
            ("a shot", STRANGER, "attacked_by", 2.0, as_it_is, false),
            ("a lock long ago", STRANGER, "locked_by", 61.0, as_it_is, true),
            ("a lock before the last cast", STRANGER, "locked_by", 2.0, has_cast, true),
            ("a lock from out of reach", ("Stranger", 101.0), "locked_by", 2.0, as_it_is, true),
            ("a friend's lock", ("Mate", 40.0), "locked_by", 2.0, as_it_is, true),
            ("a raider's lock", ("Frail Mycena", 40.0), "locked_by", 2.0, as_it_is, true),
        ] {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
            (game.rock, game.landed_s) = (Some(([499_000.0, 0.0, 0.0], 500.0)), -1_000.0);
            let ship = (who, [500_000.0 + km * 1_000.0, 0.0, 0.0], [0.0; 3]);
            if who == "Frail Mycena" {
                game.raiders.push(ship);
            } else {
                game.raiders.push(("Frail Mycena", [540_000.0, 0.0, 0.0], [0.0; 3]));
                game.players.push(ship);
            }
            game.tribe = Some(vec!["Mate"]);
            read_safety_snapshot(&mut game, &limits).await.unwrap();
            game.signals.ingest(&json!({"event": event, "payload": {"ball_id": who}}), None);
            game.pass(later_s).await;
            then(&mut game);
            let snap = read_safety_snapshot(&mut game, &limits).await.unwrap();
            assert_eq!((snap.stands_raiders, snap.aggressors.len()), (stands, usize::from(!stands)), "{case}");
            let verdict = evaluate_inflight(&snap, 0.0, &limits);
            assert_eq!(verdict == SafetyVerdict::Safe, stands, "{case}: {verdict:?}");
        }
    }

    /// One of the ships attacks, on 2,100 hull points in the shade.
    #[test]
    fn an_attack_counts_by_what_the_ships_in_view_could_do() {
        let look = |ships: Vec<Value>, limits: &SafetyLimits| {
            let state = json!({"in_space": true, "ball_id": "self-1", "position": [0.0, 0.0, 0.0]});
            let vitals = json!({"hull_hp": 2_100.0, "hull_damage": 0.0});
            let temperature = json!({"external": 2.7, "internal": 100.0});
            snapshot_from_values(&state, &temperature, &json!({}), &vitals, &json!({"ships": ships}), limits)
        };
        const UNTOLD: &str = "";
        // How many there are, from where they attack, whether that counts, and whether it does for one that flees locks.
        for (who, npc, many, km, reach_km, counts, counts_then) in [
            ("Shambler", true, 4, Some(2.0), 100.0, false, true),
            ("Shambler", true, 5, Some(2.0), 100.0, true, true),
            ("Shambler", true, 1, Some(70.0), 100.0, false, true),
            ("Shambler", true, 12, Some(2_567.0), 100.0, false, false),
            ("Frail Mycena", true, 1, Some(15.0), 100.0, false, true),
            ("Frail Mycena", true, 1, Some(30.0), 100.0, false, false),
            // These bring Corruption with a hit, and the kind that nobody has seen could kill the ship as well.
            ("Armilla", true, 1, Some(10.0), 100.0, true, true),
            ("Armilla", true, 1, Some(50.0), 100.0, false, true),
            ("never seen", true, 1, Some(10.0), 100.0, true, true),
            ("never seen", true, 1, Some(99.0), 100.0, false, true),
            ("never seen", true, 1, Some(101.0), 100.0, false, false),
            ("told without a distance", true, 1, None, 100.0, true, true),
            ("Assembly", false, 1, Some(101.0), 100.0, false, false),
            ("Assembly", false, 1, Some(99.0), 100.0, true, true),
            (UNTOLD, false, 1, Some(178.5), 100.0, false, false),
            (UNTOLD, false, 1, Some(178.5), 200.0, true, true),
            (UNTOLD, false, 1, Some(99.0), 100.0, true, true),
            (UNTOLD, false, 1, None, 100.0, true, true),
        ] {
            for (flees_locks, counts) in [(false, counts), (true, counts_then)] {
                let limits = SafetyLimits { weapon_reach_m: reach_km * 1_000.0, flees_locks, ..SafetyLimits::default() };
                for does in ["attacking_me", "targeting_me"] {
                    let case = format!("{many} {who:?} at {km:?} km, one is {does}, flees locks: {flees_locks}");
                    let ship = |i: usize| {
                        json!({"ball_id": format!("p-{i}"), "type_name": who, "npc": npc, does: i == 0,
                            "distance": km.map(|km| km * 1_000.0)})
                    };
                    let snap = look((0..many).map(ship).collect(), &limits);
                    assert_eq!(snap.aggressors.len(), usize::from(counts), "{case}");
                    let verdict = evaluate_inflight(&snap, 0.0, &limits);
                    assert_eq!(verdict != SafetyVerdict::Safe, counts, "{case}: {verdict:?}");
                    assert_eq!(snap.harmless(&limits).contains("p-0"), !counts, "{case}");
                    // It stays in view, and the log tells what raiders could do as soon as somebody within reach attacks.
                    let told: Vec<_> = snap.all_players.iter().map(|ship| ship.attacks_from_afar).collect();
                    assert_eq!(told, if npc { vec![] } else { vec![!counts] }, "{case}");
                    assert_eq!(snap.raid.is_some(), km.is_none_or(|km| km <= reach_km), "{case}");
                }
            }
        }
    }

    /// The simulated game's ball id of a player is their name.
    #[tokio::test(start_paused = true)]
    async fn a_ship_that_spars_stands_its_partner_and_nobody_else() {
        const PARTNERS: &str = "90 from Partner [TAG] - Railgun - Hits";
        const UNNAMED: &str = "90 from Some object - Hits";
        const RAIDERS: &str = "90 from Frail Mycena - Penetrates";
        const STRANGERS: &str = "90 from Stranger - Railgun - Hits";
        const HERE: [f64; 3] = [500_000.0, 0.0, 0.0];
        type Case = (&'static str, &'static [&'static str], &'static [&'static str], fn(&mut LeapGame), bool);
        fn joins(game: &mut LeapGame, name: &'static str) {
            game.players.push((name, [590_000.0, 0.0, 0.0], [0.0; 3]));
        }
        fn raider(game: &mut LeapGame) {
            game.raiders.push(("Frail Mycena", [520_000.0, 0.0, 0.0], [0.0; 3]));
        }
        let goes: fn(&mut LeapGame) = |game| game.players.clear();
        let cases: [Case; 14] = [
            ("nobody hits it", &[], &[], |_| (), true),
            ("the partner locks it", &["Partner"], &[], |_| (), true),
            ("the partner hits it", &["Partner"], &[PARTNERS], |_| (), true),
            ("the partner's hit before it left", &[], &[PARTNERS], goes, true),
            ("the partner's hit beside others", &[], &[PARTNERS], |game| { joins(game, "Stranger"); raider(game) }, true),
            ("an unnamed hit", &[], &[UNNAMED], |_| (), true),
            ("an unnamed hit beside a friend", &[], &[UNNAMED], |game| joins(game, "Mate"), true),
            ("an unnamed hit beside a stranger", &[], &[UNNAMED], |game| joins(game, "Stranger"), false),
            ("an unnamed hit beside a raider", &[], &[UNNAMED], raider, false),
            ("a stranger's hit", &[], &[PARTNERS, STRANGERS], |game| joins(game, "Stranger"), false),
            ("a stranger's lock", &["Stranger"], &[], |game| joins(game, "Stranger"), false),
            ("a raider's hit", &[], &[RAIDERS], raider, false),
            ("a raider's lock", &["Armilla"], &[], |game| game.raiders = vec![("Armilla", HERE, [0.0; 3])], false),
            ("a friend's hit", &[], &["90 from Mate - Railgun - Hits"], |game| joins(game, "Mate"), false),
        ];
        let spars_with = |name: &str| SafetyLimits { spars_with: Some(name.into()), ..SafetyLimits::default() };
        for (case, attackers, hits, then, stands) in cases {
            for (limits, is_partner) in [(spars_with("Partner"), true), (spars_with("Mate"), false)] {
                let mut game = LeapGame::new(HERE, [0.0; 3], 0.0);
                (game.rock, game.landed_s) = (Some(([499_000.0, 0.0, 0.0], 500.0)), -1_000.0);
                (game.players, game.tribe) = (vec![("Partner", [500_000.0, 9_000.0, 0.0], [0.0; 3])], Some(vec!["Mate"]));
                read_safety_snapshot(&mut game, &limits).await.unwrap();
                game.attackers = attackers.to_vec();
                for text in hits {
                    game.ship.hull_damage += 90.0;
                    game.tell_of_hit(text);
                }
                then(&mut game);
                let snap = read_safety_snapshot(&mut game, &limits).await.unwrap();
                let verdict = evaluate_inflight(&snap, 0.0, &limits);
                let is_calm = attackers.is_empty() && hits.is_empty();
                if is_partner {
                    assert_eq!(verdict == SafetyVerdict::Safe, stands, "{case}: {verdict:?}");
                    assert_eq!(snap.stands_raiders, stands, "{case}");
                } else if !case.contains("friend") {
                    assert_eq!(verdict == SafetyVerdict::Safe, is_calm, "{case}, from another partner: {verdict:?}");
                }
            }
        }
    }

    #[tokio::test]
    async fn a_client_that_hears_of_no_events_stands_a_partner_only_while_nobody_else_is_near() {
        for (others, stands) in [(vec![], true), (vec![json!({"ball_id": "p-2", "pilot_name": "Stranger"})], false)] {
            let mut client = MockClient::new();
            let mut ships = vec![json!({"ball_id": "p-1", "pilot_name": "Partner", "targeting_me": true})];
            ships.extend(others);
            ships.iter_mut().for_each(|ship| (ship["npc"], ship["distance"]) = (json!(false), json!(2.0e5)));
            for (command, reply) in [
                ("get_ship_state", json!({"in_space": true, "ball_id": "self-1", "position": [0.0, 0.0, 0.0]})),
                ("get_shell_status", json!({})),
                ("get_vitals", json!({"hull_hp": 2_100.0, "hull_damage": 90.0})),
                ("get_temperature", json!({"external": 2.7, "internal": 100.0})),
                ("list_ships", json!({"ships": ships})),
            ] {
                client.set_default(command, reply);
            }
            let limits = SafetyLimits { spars_with: Some("p-1".into()), ..SafetyLimits::default() };
            let snap = read_safety_snapshot(&mut client, &limits).await.unwrap();
            assert_eq!((snap.stands_raiders, snap.hit_by_another), (stands, !stands));
        }
    }

    #[tokio::test]
    async fn a_client_that_hears_of_no_events_stands_no_raiders_beside_a_player() {
        let mut client = MockClient::new();
        for (command, reply) in [
            ("get_ship_state", json!({"in_space": true, "ball_id": "self-1", "position": [0.0, 0.0, 0.0]})),
            ("get_shell_status", json!({})),
            ("get_vitals", json!({"hull_hp": 2_100.0, "hull_damage": 0.0})),
            ("get_temperature", json!({"external": 2.7, "internal": 100.0})),
            (
                "list_ships",
                json!({"ships": [
                    {"ball_id": "p-1", "pilot_name": "Stranger", "npc": false, "distance": 2.0e5},
                    {"ball_id": "npc-1", "type_name": "Frail Mycena", "npc": true, "distance": 2.0e4},
                ]}),
            ),
        ] {
            client.set_default(command, reply);
        }
        let limits = SafetyLimits { stands_raiders: true, ..SafetyLimits::default() };
        let mut snap = read_safety_snapshot(&mut client, &limits).await.unwrap();
        // Without an event feed, a client cannot stand raiders beside a player, yet an unhit ship
        // beside a peaceful distant player is not falsely marked hit_by_another.
        assert!(!snap.stands_raiders && !snap.hit_by_another);
        assert_eq!(evaluate_inflight(&snap, 0.0, &limits), SafetyVerdict::Safe);
        snap.hull_damage = 10.0;
        assert!(!evaluate_inflight(&snap, 0.0, &limits).is_safe());
    }

    #[test]
    fn a_hit_counts_until_the_ship_has_got_away_also_after_a_repair() {
        let mut seen = None;
        let mut new_at = |damage, got_away| damage - hull_base(&mut seen, damage, got_away);
        assert_eq!([new_at(50.0, false), new_at(85.0, false), new_at(85.0, false)], [0.0, 35.0, 35.0]);
        assert_eq!([new_at(15.0, false), new_at(20.0, false)], [35.0, 40.0], "a repair makes no hit undone");
        assert_eq!([new_at(20.0, true), new_at(5.0, false), new_at(9.0, false)], [0.0, 0.0, 4.0], "after a cast");
    }

    #[test]
    fn a_fight_is_over_60_s_after_the_last_attack_once_the_ship_rests_in_shade() {
        let ends = |change: fn(&mut SafetySnapshot)| {
            let mut fight = Fight::default();
            let mut look = |at_s: u64, struck: bool, snap: &SafetySnapshot| {
                let may_rest = snap.is_shaded(300.0) || snap.cannot_move();
                fight.is_over(Duration::from_secs(at_s), struck, snap, may_rest)
            };
            let resting = safe_snapshot();
            assert!(!look(0, true, &resting) && !look(59, false, &resting), "too early");
            let mut changed = safe_snapshot();
            change(&mut changed);
            [look(60, false, &changed), look(61, false, &resting), look(120, false, &resting)]
        };
        assert_eq!(ends(|_| ()), [true, false, false], "over once");
        assert_eq!(ends(|snap| snap.speed = 80.0), [false, true, false], "in flight");
        assert_eq!(ends(|snap| snap.external_k = 560.0), [false, true, false], "in sunlight");
        let sealed = |snap: &mut SafetySnapshot| (snap.external_k, snap.max_speed) = (560.0, Some(0.0));
        assert_eq!(ends(sealed), [true, false, false], "in sunlight, which it cannot leave");
        assert_eq!(ends(|snap| snap.hull_damage = 30.0), [false, false, true], "a hit nobody told of");
        assert_eq!(ends(|snap| snap.aggressors = among(&[5.0]).all_players), [false, false, true], "listed");

        let (mut fight, mut worn) = (Fight::default(), safe_snapshot());
        worn.hull_damage = 65.3;
        let mut look = |at_s| fight.is_over(Duration::from_secs(at_s), false, &worn, true);
        assert!(!look(0) && !look(60), "nobody has attacked it");
    }

    #[tokio::test(start_paused = true)]
    async fn the_first_look_at_a_ship_just_boarded_tells_its_own_modules_and_temperature() {
        let mut game = LeapGame::with_two_ships().await;
        let (limits, mut cache) = (SafetyLimits::default(), StaggeredPollCache::default());
        for internal_k in [150.0, 40.0, 150.0] {
            let (look, extras) = read_live_tick_batch(&mut game, &limits, &mut cache).await.unwrap();
            let abilities = &game.ship.says[0].1;
            assert_eq!((look.internal_k, extras.abilities.as_ref()), (internal_k, Some(abilities)));
            game.change_ships();
        }
    }

    #[tokio::test(start_paused = true)]
    async fn plans_count_with_how_fast_the_ship_turns() {
        let mut game = LeapGame::with_two_ships().await;
        // Steered from a Section R02, and the other one from a Root 02.
        for type_id in [97_302, 98_357] {
            game.ship.says.push(("list_sections", json!({"sections": [{"root": true, "type_id": type_id}]})));
            game.change_ships();
        }
        game.share(async |mut link| {
            let (limits, overlay) = (SafetyLimits::default(), LocalOverlay::default());
            let mut cache = StaggeredPollCache::default();
            let slowest_m = ghost_world::wire::slowest_turn_radius();
            // A ship that was changed into counts as the slowest until its Sections are listed.
            for (at_first_m, radius_m) in [(8.03, 26.65), (slowest_m, 11.72), (slowest_m, 26.65)] {
                let mut seen = Vec::new();
                for _ in 0..8 {
                    let (look, extras) = read_live_tick_batch(&mut link, &limits, &mut cache).await.unwrap();
                    let told = build_live_world_state_from_tick(&mut link, &look, &extras, &overlay, &mut cache).await;
                    let in_a_step = build_live_world_state(&mut link, &look, &[]).await;
                    assert_eq!(told.turn_radius_m, in_a_step.turn_radius_m);
                    seen.push(told.turn_radius_m);
                    link.wait_event(&[], Duration::from_secs(1)).await.unwrap();
                }
                // The looks do not wait for the Sections, which are asked for on a connection of their own.
                assert_eq!([seen[0], seen[7]], [at_first_m, radius_m], "{seen:?}");
                link.game().borrow_mut().change_ships();
            }
        })
        .await;
    }

    #[tokio::test]
    async fn plans_count_with_what_every_online_leap_takes_of_the_capacitor() {
        // Online Leaps all run together, those without a booster too, which add no speed.
        for (online, offline, drain_mw) in [(1, 0, 2.0), (1, 8, 2.0), (9, 0, 18.0)] {
            let fitted = [("Leap", online, true), ("Leap", offline, false), ("Leap Booster", 2, true)];
            let modules: Vec<_> = fitted
                .iter()
                .flat_map(|&(kind, count, on)| (0..count).map(move |_| json!({"type_name": kind, "online": on})))
                .collect();
            let mut client = MockClient::new();
            client.set_default("list_modules", json!({"modules": modules}));
            let ws = build_live_world_state(&mut client, &safe_snapshot(), &[]).await;
            let before_takeoff = read_leap_ship_params(&mut client, &safe_snapshot()).await;
            assert!(ws.ship_params.has_online_leap && before_takeoff.has_online_leap);
            assert_eq!([ws.ship_params.leap_cap_drain_mw, before_takeoff.leap_cap_drain_mw], [drain_mw; 2]);
        }
    }

    fn safe_snapshot() -> SafetySnapshot {
        snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self-1", "ship_name": "Scout", "type_name": "Reflex", "solar_system_id": 1, "position": [0.0, 0.0, 0.0], "speed": 0.0}),
            &json!({"external": 120.0, "internal": 150.0, "overheat_at": 500.0}),
            &json!({"shell_points": 4.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 200.0, "capacitor_capacity": 250.0, "fuel": 500.0}),
            &json!({"ships": [{"ball_id": "self-1", "npc": false, "distance": 0.0}]}),
            &SafetyLimits::default(),
        )
    }

    #[tokio::test(start_paused = true)]
    async fn a_moving_ship_takes_nobody_for_parked_before_it_has_seen_them_stay_in_place() {
        // The ship flies along x or rests, and every look finds them by distance alone, or by direction as well.
        let look = |own_x: f64, own_mps: f64, place: Vec3, top_mps: f64| {
            let here = [own_x, 0.0, 0.0];
            let ships = json!({"ships": [
                {"ball_id": "7", "name": "Stranger", "npc": false, "distance": norm(sub(place, here)), "speed": null}
            ]});
            let state = json!({"in_space": true, "ball_id": "self-1", "position": here, "speed": own_mps, "max_speed": top_mps});
            let mut client = MockClient::new();
            client.set_default("get_ship_state", state.clone());
            let way = normalize(sub(place, here)).unwrap();
            client.set_default("get_direction", json!({"direction": way, "centre_distance": norm(sub(place, here))}));
            let temperature = json!({"external": 2.7, "internal": 100.0});
            let vitals = json!({"hull_hp": 2_100.0, "hull_damage": 0.0});
            let snap = snapshot_from_values(&state, &temperature, &json!({}), &vitals, &ships, &SafetyLimits::default());
            (client, snap)
        };
        let along = [100.0, 0.0, 0.0];
        // (at a right angle to the line between the two)
        let sideways = [1.5, 10.0, 0.0];
        // How fast the ship flies and how they move, whether directions may be asked for, and what is known in the end.
        for (tag, own_mps, theirs, top_mps, leaps, knows, parked) in [
            ("comes after a Leap", 100.0, along, 7_000.0, true, false, false),
            ("stays, seen from a Leap", 100.0, [0.0; 3], 7_000.0, true, false, false),
            ("comes after a flight", 100.0, along, 143.0, false, true, false),
            ("stays, seen from a flight", 100.0, [0.0; 3], 143.0, false, true, true),
            ("drifts sideways past a resting ship", 0.0, sideways, 143.0, false, true, false),
            ("drifts sideways, known by distance alone", 0.0, sideways, 143.0, true, false, false),
            ("stays beside a resting ship", 0.0, [0.0; 3], 143.0, false, true, true),
        ] {
            let options = RunOptions::default();
            let mut last = None;
            for at in 0..4 {
                let passed_s = f64::from(at);
                let place = add([-20_000.0, 3_000.0, 0.0], scale(theirs, passed_s));
                let (mut client, mut snap) = look(own_mps * passed_s, own_mps, place, top_mps);
                let mut samples = options.known_ship_speeds();
                observe_unknown_player_speeds(&mut client, &mut snap, &mut samples, &SafetyLimits::default(), leaps).await;
                options.keep_ship_speeds(samples);
                last = Some(snap.all_players[0].clone());
                tokio::time::advance(Duration::from_secs(1)).await;
            }
            let them = last.unwrap();
            assert_eq!(them.speed_known, knows, "{tag}");
            let chance = player_open_fire_chance(&them, &SafetyLimits::default(), 2_100.0);
            assert_eq!(chance < 1.0, parked, "{tag}: {} m/s, {chance}", them.speed_mps);
        }
    }

    #[test]
    fn accepts_clean_space_snapshot() {
        let snap = safe_snapshot();
        assert_eq!(evaluate_preflight(&snap, &SafetyLimits::default()), SafetyVerdict::Safe);
    }

    #[test]
    fn snapshot_parses_live_feralization_corruption_key_and_immunity() {
        let snap = snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self-1", "position": [0.0, 0.0, 0.0]}),
            &json!({"external": 2.7, "internal": 150.0, "overheat_at": 500.0}),
            &json!({
                "shell_points": 22.0,
                "shell_points_cap": 100.0,
                "effects": [
                    {"key": "heat", "name": "Heat", "armed": false, "grace": 0.0, "immune": false, "triggered": false},
                    {"key": "feralization", "name": "Corruption", "armed": true, "grace": 0.25, "immune": true, "triggered": false},
                    {"key": "temporal_drift", "name": "Strain", "armed": true, "grace": 0.1, "immune": false, "triggered": false}
                ]
            }),
            &json!({"hull_hp": 2100.0, "hull_damage": 0.0}),
            &json!({"ships": []}),
            &SafetyLimits::default(),
        );
        assert!(snap.corruption_armed);
        assert_eq!(snap.corruption_grace, 0.25);
        assert!(snap.corruption_immune);
        assert!(snap.strain_armed);
        assert_eq!(snap.strain_grace, 0.1);
        let ws = snap.to_world_state(&[]);
        assert!(ws.corruption_armed);
        assert!(ws.corruption_immune);
        assert!(ws.strain_armed);
    }

    #[test]
    fn corruption_counts_from_the_first_hit_until_it_has_drained_unless_an_inoculation_keeps_it_off() {
        for (armed, grace, triggered, immune, expected) in [
            (true, 0.0, false, false, Some(0.0)),
            (true, 0.34, false, false, Some(0.34)),
            (true, 0.7, true, false, Some(0.7)),
            (true, 0.7, true, true, None),
            (false, 0.0, false, false, None),
        ] {
            let shell = json!({"effects": [{
                "key": "feralization", "armed": armed, "grace": grace, "triggered": triggered, "immune": immune
            }]});
            let none = json!({});
            let snap = snapshot_from_values(&none, &none, &shell, &none, &none, &SafetyLimits::default());
            assert_eq!(snap.corruption(), expected, "{shell}");
        }
    }

    #[test]
    fn refuses_nearby_player_aggressor_and_more_injuries_than_the_pilot_wants() {
        let limits = SafetyLimits::default();
        let snap = snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self-1", "position": [0.0, 0.0, 0.0]}),
            &json!({"external": 600.0, "internal": 200.0, "overheat_at": 500.0}),
            &json!({"shell_points": 35.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 2000.0, "hull_damage": 0.0}),
            &json!({
                "ships": [
                    {"ball_id": "p-1", "npc": false, "pilot_name": "Stranger", "distance": 18_000.0},
                    {"ball_id": "n-1", "npc": true, "type_name": "Raider", "distance": 40_000.0, "targeting_me": true}
                ]
            }),
            &limits,
        );
        let verdict = evaluate_preflight(&snap, &limits);
        assert!(!verdict.is_safe());
        // The player, why distance decides, and the raider. Injuries are a reason only above the pilot's own limit.
        assert_eq!(verdict.reasons().len(), 3, "{:?}", verdict.reasons());
        let careful = SafetyLimits { max_shell_injuries: 30.0, ..limits };
        assert_eq!(evaluate_preflight(&snap, &careful).reasons().len(), 4);
    }

    fn abilities(leap_usable: bool, booster: &str) -> Value {
        json!({"ship_powered": true, "modules": [
            {"module_id": 1, "name": "Leap", "online": true, "abilities": [
                {"ability": "activate_effect", "usable": leap_usable}
            ]},
            {"module_id": 2, "name": booster, "online": true},
            {"module_id": 3, "name": booster, "online": true}
        ]})
    }

    fn judge(snap: &mut SafetySnapshot, limits: &SafetyLimits, leap_usable: bool) {
        let undocked = json!({"docked": false, "docking_mode": false});
        let abilities = abilities(leap_usable, "Leap Twin Booster");
        judge_company(snap, limits, &abilities, &undocked);
    }

    /// A ship with players at these distances, all of them drifting by.
    fn among(km: &[f64]) -> SafetySnapshot {
        let mut snap = safe_snapshot();
        snap.hull_hp = 2_100.0;
        snap.all_players = (km.iter().enumerate())
            .map(|(i, km)| NearbyShipSummary {
                pilot_id: None,
                ball_id: format!("p-{i}"),
                name: format!("Stranger {i}"),
                ship_name: String::new(),
                type_name: "Reflex".into(),
                npc: false,
                distance_m: km * 1_000.0,
                speed_mps: 14.2,
                speed_known: true,
                closing: false,
                targeting_me: false,
                attacking_me: false,
                attacks_from_afar: false,
                position: None,
                friend: false,
                tribe_member: false,
                empty_hull: false,
                target_shield: None,
            })
            .collect();
        let near = snap.all_players.iter().filter(|p| p.distance_m <= 25_000.0);
        snap.nearby_players = near.cloned().collect();
        snap
    }

    #[test]
    fn players_count_by_what_they_could_do_before_the_leap_gets_the_ship_away() {
        let hunters = SafetyLimits {
            avoid_pilots: vec!["Stranger 0".into()],
            parked_ok: true,
            parked_ok_limit: Some(12),
            ..SafetyLimits::default()
        };
        for limits in [SafetyLimits::default(), hunters] {
            for (km, safe) in [
                (&[22.9][..], true),
                (&[1.0], true),
                (&[3.0, 3.0], false),
                (&[12.1, 12.1, 12.1, 12.1, 12.1], false),
                (&[24.9, 24.9, 24.9, 24.9, 24.9], true),
            ] {
                let mut snap = among(km);
                judge(&mut snap, &limits, true);
                let verdict = evaluate_inflight(&snap, 0.0, &limits);
                assert_eq!(verdict.is_safe(), safe, "{km:?} km: {:?}", verdict.reasons());
                let held = craft_player_hold(&snap, false, &limits.avoid_pilots);
                assert_eq!(held.is_none(), safe, "{km:?} km: {held:?}");
            }
            let mut damaged = among(&[3.0]);
            damaged.hull_damage = 1_800.0;
            judge(&mut damaged, &limits, true);
            let verdict = evaluate_preflight(&damaged, &limits);
            assert!(!verdict.is_safe());
            let reason = &verdict.reasons()[0];
            assert!(reason.contains("\"Stranger 0\" 3.0 km (assumed Cutting Laser)"), "{reason}");
            assert!(reason.contains("on 300 hull points"), "{reason}");
            assert!(reason.contains("(100% estimated chance of dying)"), "{reason}");
        }
    }

    #[test]
    fn a_ship_that_would_win_a_fight_is_a_reason_to_leave_however_far_away_it_is() {
        let odds = json!({
            "schema": "ghost.duel_policy.v1",
            "us_hull_hp": 2_100.0,
            "ships": {
                "Hammer": {"pilot": "Smith", "hull": 15_000, "loss_as_flown": 0.4},
                "Feather": {"pilot": "Smith", "hull": 900, "loss_as_flown": 0.02}
            }
        });
        let policy = Some(Arc::new(DuelPolicy::from_json_str(&odds.to_string()).unwrap()));
        let limits = SafetyLimits { duel_policy: policy, ..SafetyLimits::default() };
        let seen = |ship: &str, change: fn(&mut SafetySnapshot)| {
            let mut snap = among(&[900.0]);
            (snap.all_players[0].name, snap.all_players[0].ship_name) = ("Smith".into(), ship.into());
            change(&mut snap);
            snap
        };
        for (case, snap, leaves) in [
            ("a stronger ship", seen("Hammer", |_| ()), true),
            ("a weaker one", seen("Feather", |_| ()), false),
            ("another one of the same pilot", seen("Anvil", |_| ()), true),
            ("one of another pilot", seen("Anvil", |snap| snap.all_players[0].name = "Stranger".into()), false),
            ("a friend's", seen("Hammer", |snap| snap.all_players[0].friend = true), false),
            ("odds for another hull", seen("Hammer", |snap| snap.hull_hp = 3_850.0), false),
            ("behind a shield", seen("Hammer", |snap| snap.max_speed = Some(0.0)), false),
        ] {
            for leap_usable in [true, false] {
                let mut snap = snap.clone();
                judge(&mut snap, &limits, leap_usable);
                for verdict in [evaluate_preflight(&snap, &limits), evaluate_inflight(&snap, 0.0, &limits)] {
                    assert_eq!(!verdict.is_safe(), leaves, "{case}: {:?}", verdict.reasons());
                    let why = r#""Smith" (900.0 km) would win a fight against the ship (40% likely)"#;
                    assert!(!leaves || verdict.reasons() == [why], "{case}: {:?}", verdict.reasons());
                }
                let alone = snap.without_opponent("p-0", &limits);
                assert!(company_refusals(&alone, &limits).is_empty(), "{case}, as the opponent in a duel");
            }
        }
    }

    #[test]
    fn a_ship_that_no_way_leads_out_of_the_heat_stays_among_others_only_in_shade() {
        let mut snap = among(&[3.0]);
        (snap.external_k, snap.internal_k, snap.heat_grace, snap.shell_points) = (2.7, 490.0, 0.95, 97.0);
        let mut world = snap.to_world_state(&[]);
        world.threats.known_hostile_evade = true;
        let chain = ghost_world::chain(&world, &Default::default(), &SafetyCalibration::default());
        assert!(stays_in_shade(&chain, &snap, &SafetyLimits::default()));
        snap.external_k = 560.0;
        assert!(!stays_in_shade(&chain, &snap, &SafetyLimits::default()));
    }

    #[test]
    fn a_ship_in_shade_does_not_take_its_temperature_for_that_of_open_space() {
        let mut snap = among(&[]);
        let unknown_k = WorldState::default().sunlit_external_k;
        for (external_k, sunlit_k) in [(2.7, unknown_k), (40.0, 40.0), (681.0, 681.0)] {
            snap.external_k = external_k;
            assert_eq!(snap.to_world_state(&[]).sunlit_external_k, sunlit_k);
        }
    }

    #[test]
    fn a_ship_with_nothing_to_get_away_with_leaves_attackers_only() {
        let bare = json!({"modules": [{"module_id": 1, "name": "Thruster", "online": true}]});
        let undocked = json!({"docked": false, "docking_mode": false});
        let limits = SafetyLimits::default();
        let mut snap = among(&[1.7, 3.0]);
        assert!(!evaluate_preflight(&snap, &limits).is_safe());
        judge_company(&mut snap, &limits, &bare, &undocked);
        assert!(evaluate_preflight(&snap, &limits).is_safe());
        snap.aggressors = snap.all_players[..1].to_vec();
        assert!(!evaluate_preflight(&snap, &limits).is_safe());
    }

    #[tokio::test(start_paused = true)]
    async fn the_ship_has_to_leave_a_player_who_reaches_it_before_a_nearer_one_who_does_not() {
        let here = [500_000.0, 0.0, 0.0];
        let mut game = LeapGame::new(here, [0.0; 3], 0.0);
        let gunner = [500_000.0, 0.0, 30_000.0];
        game.players = vec![("Neighbour", [500_000.0, 20_000.0, 0.0], [0.0; 3]), ("Gunner", gunner, [0.0; 3])];
        let arms = r#"{
            "pilots": {"Gunner": {"Long Gun": 2}},
            "weapons": {"Long Gun": {"range_m": 40000, "damage_by_s": [600, 600, 1200]}}
        }"#;
        let arms = Arc::new(serde_json::from_str(arms).unwrap());
        let limits = SafetyLimits { arms, ..SafetyLimits::default() };
        let snap = read_safety_snapshot(&mut game, &limits).await.unwrap();
        let verdict = evaluate_preflight(&snap, &limits);
        assert!(verdict.reasons()[0].contains("\"Gunner\" 30.0 km with 2 x Long Gun"), "{verdict:?}");
        let mut world = build_live_world_state(&mut game, &snap, &[]).await;
        mark_group_fire(&mut game, &mut world, &snap);
        assert!(world.threats.known_hostile_evade);
        assert!(norm(sub(world.threats.known_hostile_pos.unwrap(), gunner)) < 1.0);
    }

    #[test]
    fn raiders_are_marked_only_where_no_player_has_to_be_left_behind() {
        let ship = |name: &str, npc: bool| NearbyShipSummary {
            ball_id: name.into(),
            npc,
            distance_m: 3_000.0,
            ..NearbyShipSummary::default()
        };
        let group = ["First", "Second", "Third"].map(|name| ship(name, false));
        let group = Exposure::new(&group, &Arms::default(), 2_100.0, 4_000.0);
        let place = Some([500_000.0, 3_000.0, 0.0]);
        let (raider, player) = (NearbyShipSummary { position: place, ..ship("raider", true) }, ship("First", false));
        let raid = |hull| {
            let target = Target { hull_left: hull, hull, ..Target::default() };
            Some(Raid { leap_first: true, ..Raid::new(std::iter::once(raider.clone()), target) })
        };
        let attacks = || vec![raider.clone()];
        for (raid, danger, aggressors, hit_by_another, evade_only_raiders_leap_first) in [
            (raid(0.0), None, vec![], false, [true, true, true]),
            (raid(0.0), None, attacks(), false, [true, true, true]),
            // Raiders who could not kill the ship are no reason to leave by themselves.
            (raid(3_850.0), None, attacks(), false, [false, true, true]),
            (raid(0.0), None, vec![raider.clone(), player.clone()], false, [true, false, false]),
            (raid(0.0), None, attacks(), true, [true, false, false]),
            (raid(0.0), Some(group), attacks(), false, [true, false, true]),
            (None, None, attacks(), false, [false; 3]),
        ] {
            let mut snap = safe_snapshot();
            (snap.raid, snap.danger, snap.aggressors) = (raid, danger, aggressors);
            // This client hears of no events, so somebody else in view may have shot as well.
            snap.all_players = hit_by_another.then(|| player.clone()).into_iter().collect();
            let mut world = WorldState::default();
            mark_group_fire(&mut MockClient::new(), &mut world, &snap);
            let marks = &world.threats;
            let found = [marks.known_hostile_evade, marks.npc_fire_only, marks.leap_first];
            assert_eq!(found, evade_only_raiders_leap_first, "{:?} {hit_by_another}", snap.aggressors);
            assert_eq!(marks.known_hostile_pos, place.filter(|_| marks.npc_fire_only));
        }
    }

    #[test]
    fn the_escape_leaps_away_from_the_ship_that_a_drill_broke_off_from_while_that_is_within_13_km() {
        let limits = SafetyLimits { breaks_off_from: Some("left".into()), ..SafetyLimits::default() };
        let ship = |ball_id: &str, km: f64| NearbyShipSummary {
            ball_id: ball_id.into(),
            npc: true,
            distance_m: km * 1_000.0,
            targeting_me: true,
            ..NearbyShipSummary::default()
        };
        for (aggressors, leaps) in [
            (vec![ship("left", 12.9)], true),
            (vec![ship("other", 5.0), ship("left", 12.9)], true),
            (vec![ship("left", 13.1)], false),
            (vec![ship("other", 5.0)], false),
            (vec![], false),
        ] {
            let mut snap = safe_snapshot();
            snap.aggressors = aggressors;
            let mut world = WorldState::default();
            leap_from_left(&mut world, &snap, &limits);
            assert_eq!(world.threats.leap_first, leaps, "{:?}", snap.aggressors);
        }
    }

    #[tokio::test]
    async fn an_empty_breaks_off_from_marks_no_ship_and_left_only_ends_by_fight_is_over() {
        let empty = SafetyLimits { breaks_off_from: Some(String::new()), ..SafetyLimits::default() };
        let blank_ship = NearbyShipSummary { ball_id: String::new(), distance_m: 5_000.0, ..NearbyShipSummary::default() };
        assert!(!empty.is_left(&blank_ship));

        let mut mock = MockClient::new();
        mock.set_default("get_ship_state", json!({"ball_id": "self-1", "in_space": true, "position": [0.0, 0.0, 0.0], "speed": 0.0}));
        mock.set_default("get_shell_status", json!({"shell_points": 0.0, "shell_points_cap": 100.0}));
        mock.set_default("get_vitals", json!({"hull_hp": 2_100.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0}));
        mock.set_default("get_temperature", json!({"external": 2.7, "internal": 150.0, "overheat_at": 800.0}));
        mock.set_default("list_ships", json!({"ships": [{"ball_id": "", "npc": true, "type_name": "Frail Mycena", "distance": 5_000.0}]}));
        let snap = read_safety_snapshot(&mut mock, &empty).await.unwrap();
        assert!(snap.aggressors.is_empty(), "empty breaks_off_from marked a ship: {:?}", snap.aggressors);

        // A ship marked only by breaks_off_from starts the fight timer once and ends after FIGHT_OVER at rest.
        let mut fight = Fight::default();
        let mut marked = safe_snapshot();
        marked.left_only = true;
        marked.aggressors = vec![NearbyShipSummary { ball_id: "left".into(), npc: true, distance_m: 70_000.0, targeting_me: true, ..NearbyShipSummary::default() }];
        assert!(!fight.is_over(Duration::from_secs(5), false, &marked, true));
        assert!(!fight.is_over(Duration::from_secs(64), false, &marked, true));
        assert!(fight.is_over(Duration::from_secs(65), false, &marked, true));

        // A real aggressor keeps resetting the timer.
        let mut real = marked.clone();
        real.left_only = false;
        assert!(!fight.is_over(Duration::from_secs(100), false, &real, true));
        assert!(!fight.is_over(Duration::from_secs(159), false, &real, true));
        assert!(!fight.is_over(Duration::from_secs(160), false, &real, true));
    }

    #[test]
    fn an_attack_or_a_lock_counts_however_far_the_ship_could_get() {
        for (attacking_me, targeting_me) in [(true, false), (false, true)] {
            let mut snap = among(&[22.9]);
            snap.all_players[0].attacking_me = attacking_me;
            snap.all_players[0].targeting_me = targeting_me;
            snap.aggressors = snap.all_players.clone();
            let limits = SafetyLimits::default();
            judge(&mut snap, &limits, true);
            assert!(!evaluate_inflight(&snap, 0.0, &limits).is_safe());
            assert!(craft_player_hold(&snap, false, &[]).is_some());
        }
    }

    #[test]
    fn distance_decides_while_the_leap_is_not_ready_or_the_pilot_asks_for_it() {
        let limits = SafetyLimits::default();
        let mut not_ready = among(&[22.9]);
        judge(&mut not_ready, &limits, false);
        let verdict = evaluate_inflight(&not_ready, 0.0, &limits);
        assert!(verdict.reasons()[0].contains("(clearance 25 km)"), "{:?}", verdict.reasons());
        assert!(verdict.reasons()[1].contains("Leap is not ready"), "{:?}", verdict.reasons());
        assert!(craft_player_hold(&not_ready, false, &[]).is_some());

        for (overlay, refused) in [
            ("parked_ok = false", true),
            ("min_player_clearance_m = 30000.0", true),
            ("min_player_clearance_m = 25000.0", false),
            ("parked_ok = true", false),
        ] {
            let overlay: LocalOverlay = toml::from_str(overlay).unwrap();
            let limits = overlay.tighten_limits(SafetyLimits::default());
            let mut snap = among(&[22.9]);
            judge(&mut snap, &limits, true);
            let verdict = evaluate_inflight(&snap, 0.0, &limits);
            assert_eq!(!verdict.is_safe(), refused, "{overlay:?}: {:?}", verdict.reasons());
        }
    }

    #[test]
    fn the_leap_is_ready_when_it_can_start_and_has_the_charge_to_get_clear() {
        let dock = |docked: bool, docking: bool| json!({"docked": docked, "docking_mode": docking});
        let (ready, free) = (abilities(true, "Leap Twin Booster"), dock(false, false));
        assert_eq!(leap_out_now(&ready, &free, 40.0), Some(4_000.0));
        let slower = leap_out_now(&abilities(true, "Leap Booster"), &free, 40.0).unwrap();
        assert!((slower - 4_000.0 * 2.0 / 6.5).abs() < 1e-6, "{slower}");
        assert_eq!(leap_out_now(&ready, &free, 39.0), None);
        assert_eq!(leap_out_now(&ready, &dock(true, false), 250.0), None);
        assert_eq!(leap_out_now(&ready, &dock(false, true), 250.0), None);
        assert_eq!(leap_out_now(&abilities(false, "Leap Twin Booster"), &free, 250.0), None);
        assert_eq!(leap_out_now(&abilities(true, "Thruster"), &free, 250.0), None);
    }

    #[tokio::test(start_paused = true)]
    async fn a_look_asks_about_the_leap_only_beside_a_player_or_dangerous_raiders() {
        let default = SafetyLimits::default;
        let (stands, flees) =
            (SafetyLimits { stands_raiders: true, ..default() }, SafetyLimits { flee_raiders: true, ..default() });
        for (player_km, raiders, attack, limits, asked) in [
            (None, 0, false, default(), 0),
            (Some(140.0), 0, false, default(), 1),
            (Some(22.9), 0, false, default(), 1),
            // Raiders matter to a mission that goes by what they could do, and to each that they attack.
            (None, 8, false, default(), 0),
            (None, 8, true, default(), 1),
            (None, 8, false, stands.clone(), 1),
            (None, 8, false, flees, 1),
            (None, 1, true, stands, 0),
        ] {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
            let beside = |km: f64| [500_000.0, km * 1_000.0, 0.0];
            game.players = player_km.map(|km| ("Drifter", beside(km), [0.0; 3])).into_iter().collect();
            game.raiders = vec![("Shambler", beside(5.0), [0.0; 3]); raiders];
            game.attackers = if attack { vec!["Shambler"] } else { vec![] };
            let snap = read_safety_snapshot(&mut game, &limits).await.unwrap();
            let calls = game.calls.get("list_abilities").copied().unwrap_or_default();
            assert_eq!(calls, asked, "{player_km:?} km, {raiders} raiders, {attack}, {limits:?}");
            assert_eq!([snap.leap_out_mps.is_some(), snap.danger.is_some()], [asked > 0; 2]);
            assert_eq!(snap.raid.is_some_and(|raid| raid.leap_first), raiders == 8 && (attack || limits.flee_raiders));
        }
    }

    /// The first cast after a landing takes longer to come, and the ship has to live that long.
    #[tokio::test(start_paused = true)]
    async fn a_ship_that_has_just_landed_stands_fewer_raiders() {
        let limits = SafetyLimits { stands_raiders: true, ..SafetyLimits::default() };
        for (since_s, stands) in [(None, true), (Some(1.0), false), (Some(21.0), true)] {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
            game.strip();
            game.raiders = vec![("Shambler", [500_000.0, 5_000.0, 0.0], [0.0; 3]); 4];
            game.pass(100.0).await;
            game.landed_s = since_s.map_or(f64::NEG_INFINITY, |since_s| game.time_s - since_s);
            let snap = read_safety_snapshot(&mut game, &limits).await.unwrap();
            assert_eq!(snap.stands_raiders, stands, "{since_s:?} s after a landing, {:?}", snap.since_landing_s);
        }
    }

    /// Three raiders are listed 9.6 km away and come nearer at 55 m/s, 74 s before their first hit.
    #[tokio::test(start_paused = true)]
    async fn only_an_unarmed_ship_without_a_shield_leaves_raiders_that_close_in_before_their_first_hit() {
        for (what, velocity, is_unarmed, is_shielded, leaves) in [
            ("they close in", [0.0, -55.0, 0.0], true, false, true),
            ("behind a raised shield", [0.0, -55.0, 0.0], true, true, false),
            ("with guns", [0.0, -55.0, 0.0], false, false, false),
            ("they move away", [0.0, 55.0, 0.0], true, false, false),
            ("they pass by", [55.0, 0.0, 0.0], true, false, false),
            ("they stay where they are", [0.0; 3], true, false, false),
        ] {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
            game.raiders = vec![("Grave Caird", [500_000.0, 9_600.0, 0.0], velocity); 3];
            // No sun that would be a reason to leave as well.
            (game.sunny_k, game.sun_k) = (200.0, 22.7);
            game.shield = is_shielded.then(crate::exec::leap_game::Shield::up);
            // As during the cut of a harvest.
            let limits = SafetyLimits { stands_raiders: true, is_unarmed, turn_s: 12.0, ..SafetyLimits::default() };
            let first = read_safety_snapshot(&mut game, &limits).await.unwrap();
            assert!(evaluate_inflight(&first, 0.0, &limits).is_safe(), "{what}: one look tells of no motion");
            game.pass(3.0).await;
            let snap = read_safety_snapshot(&mut game, &limits).await.unwrap();
            let verdict = evaluate_inflight(&snap, 0.0, &limits);
            assert_eq!((!verdict.is_safe(), snap.hull_damage), (leaves, 0.0), "{what}: {:?}", verdict.reasons());
        }
    }

    /// Three raiders who stand still are 60 km away at one look and 9.1 km at the next.
    #[tokio::test(start_paused = true)]
    async fn raiders_who_stand_still_do_not_close_in_when_the_ship_comes_to_them_or_they_appear_beside_it() {
        type Case = (&'static str, fn(&mut LeapGame));
        let moves: [Case; 2] = [
            ("the ship has come to them", |game| game.position[1] += 50_900.0),
            ("they have appeared there", |game| game.raiders.iter_mut().for_each(|raider| raider.1[1] = 9_100.0)),
        ];
        for (what, comes_near) in moves {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
            game.raiders = vec![("Grave Caird", [500_000.0, 60_000.0, 0.0], [0.0; 3]); 3];
            (game.sunny_k, game.sun_k) = (200.0, 22.7);
            let limits = SafetyLimits { stands_raiders: true, is_unarmed: true, turn_s: 12.0, ..SafetyLimits::default() };
            read_safety_snapshot(&mut game, &limits).await.unwrap();
            comes_near(&mut game);
            for _ in 0..2 {
                game.pass(3.0).await;
                let snap = read_safety_snapshot(&mut game, &limits).await.unwrap();
                let verdict = evaluate_inflight(&snap, 0.0, &limits);
                assert!((snap.npcs[0].distance_m - 9_100.0).abs() < 10.0, "{what}: {:?}", snap.npcs);
                assert!(verdict.is_safe() && !snap.npcs[0].closing, "{what}: {:?}", verdict.reasons());
            }
        }
    }

    #[test]
    fn inflight_aborts_on_hull_damage_or_sunlit_heat() {
        let limits = SafetyLimits::default();
        let mut snap = safe_snapshot();
        snap.hull_damage = 42.0;
        snap.external_k = 620.0;
        // 460 K with 0 heat grace does NOT abort (no fixed 450 K cutoff); only hull damage triggers.
        snap.internal_k = 460.0;
        let below_grace = evaluate_inflight(&snap, 0.0, &limits);
        assert!(!below_grace.is_safe());
        assert_eq!(below_grace.reasons().len(), 1);
        // Reaching the 80% Shell heat grace budget adds the sunlit heat abort reason.
        snap.internal_k = 505.0;
        snap.heat_grace = 0.85;
        let verdict = evaluate_inflight(&snap, 0.0, &limits);
        assert!(!verdict.is_safe());
        assert_eq!(verdict.reasons().len(), 2);
    }

    #[test]
    fn craft_player_hold_shrinks_parked_neutral_clearance_in_verified_shade() {
        let mut shaded = safe_snapshot();
        shaded.external_k = 2.7;
        let neutral = |dist: f64, speed: f64| NearbyShipSummary {
            pilot_id: None,
            ball_id: "p-1".into(),
            name: "Neutral".into(),
            ship_name: String::new(),
            type_name: "Reflex".into(),
            npc: false,
            distance_m: dist,
            speed_mps: speed,
            speed_known: true,
            closing: false,
            targeting_me: false,
            attacking_me: false,
            attacks_from_afar: false,
            position: None,
            friend: false,
            tribe_member: false,
            empty_hull: false,
            target_shield: None,
        };

        // Parked neutral at 31.8 km in verified shade (< 50 K): allowed (> 25 km).
        shaded.nearby_players = vec![neutral(31_850.0, 0.0)];
        assert!(craft_player_hold(&shaded, false, &[]).is_none());

        // Parked neutral at 20 km in verified shade: held (<= 25 km).
        shaded.nearby_players = vec![neutral(20_000.0, 0.0)];
        assert!(craft_player_hold(&shaded, false, &[]).is_some());

        // Moving neutral at 60 km in verified shade: held (<= 100 km).
        shaded.nearby_players = vec![neutral(60_000.0, 45.0)];
        assert!(craft_player_hold(&shaded, false, &[]).is_some());

        // Parked neutral at 31.8 km in sunlight: held (100 km rule outside verified shade).
        let mut sunlit = shaded.clone();
        sunlit.external_k = 620.0;
        sunlit.nearby_players = vec![neutral(31_850.0, 0.0)];
        assert!(craft_player_hold(&sunlit, false, &[]).is_some());

        // Listed hostile at 200 km in verified shade: held at any range.
        shaded.nearby_players = vec![neutral(200_000.0, 0.0)];
        assert!(craft_player_hold(&shaded, false, &["Neutral".into()]).is_some());
    }

    #[test]
    fn craft_player_hold_and_company_refusals_allow_parked_harmless_pilot_by_duel_odds() {
        let policy = Arc::new(
            DuelPolicy::from_json_str(
                &json!({
                    "schema": "ghost.duel_policy.v1",
                    "us_hull_hp": 2_100.0,
                    "ships": {
                        "StarterHull": {"pilot": "HarmlessPilot", "loss_as_flown": 0.0},
                        "MinorRiskHull": {"pilot": "MinorRiskPilot", "loss_as_flown": 0.05},
                        "RiskyHull": {"pilot": "RiskyPilot", "loss_as_flown": 0.40}
                    }
                })
                .to_string(),
            )
            .unwrap(),
        );
        let limits = SafetyLimits {
            duel_policy: Some(policy),
            player_clearance_m: 25_000.0,
            ..SafetyLimits::default()
        };
        let player = |name: &str, ship_name: &str| NearbyShipSummary {
            pilot_id: None,
            ball_id: "p-1".into(),
            name: name.into(),
            ship_name: ship_name.into(),
            type_name: "Starter".into(),
            npc: false,
            distance_m: 700.0,
            speed_mps: 0.0,
            speed_known: true,
            closing: false,
            targeting_me: false,
            attacking_me: false,
            attacks_from_afar: false,
            position: None,
            friend: false,
            tribe_member: false,
            empty_hull: false,
            target_shield: None,
        };

        let mut snap = safe_snapshot();
        snap.external_k = 2.7;
        snap.hull_hp = 2_100.0;
        snap.danger = None;
        let harmless = player("HarmlessPilot", "StarterHull");
        snap.nearby_players = vec![harmless.clone()];
        snap.all_players = vec![harmless.clone()];
        assert!(craft_player_hold_with_limits(&snap, false, &[], Some(&limits)).is_none());
        assert!(company_refusals(&snap, &limits).is_empty());

        // Legacy call without limits still holds by distance.
        assert!(craft_player_hold(&snap, false, &[]).is_some());

        // Targeting or attacking still holds.
        let mut targeting = snap.clone();
        targeting.nearby_players[0].targeting_me = true;
        targeting.all_players[0].targeting_me = true;
        assert!(craft_player_hold_with_limits(&targeting, false, &[], Some(&limits)).is_some());
        assert!(!company_refusals(&targeting, &limits).is_empty());

        // Nonzero death chance or unknown pilot still holds.
        for (name, ship_name) in [
            ("MinorRiskPilot", "MinorRiskHull"),
            ("RiskyPilot", "RiskyHull"),
            ("UnknownPilot", "UnknownHull"),
        ] {
            let mut other = snap.clone();
            let ship = player(name, ship_name);
            other.nearby_players = vec![ship.clone()];
            other.all_players = vec![ship];
            assert!(
                craft_player_hold_with_limits(&other, false, &[], Some(&limits)).is_some(),
                "{name} must still hold crafting"
            );
            assert!(
                !company_refusals(&other, &limits).is_empty(),
                "{name} must still refuse company"
            );
        }

        // Different hull HP invalidates the duel odds.
        let mut other_hull = snap.clone();
        other_hull.hull_hp = 3_850.0;
        assert!(craft_player_hold_with_limits(&other_hull, false, &[], Some(&limits)).is_some());
        assert!(!company_refusals(&other_hull, &limits).is_empty());
    }

    #[test]
    fn staggered_poll_cache_backs_off_while_parked_and_wakes_on_object_event() {
        let mut cache = StaggeredPollCache::new();
        let mut nearby_polls = 0usize;
        let mut cargo_polls = 0usize;
        for _ in 0..20 {
            let (n, c) = cache.plan_refresh(0.0);
            if n {
                nearby_polls += 1;
                cache.record_nearby(json!({"objects": []}));
            }
            if c {
                cargo_polls += 1;
                cache.record_cargo(json!({"items": []}));
            }
        }
        assert!(nearby_polls <= 2, "parked nearby polls={nearby_polls}");
        assert!(cargo_polls <= 3, "parked cargo polls={cargo_polls}");

        cache.notify_object_event();
        let mut woke = false;
        for _ in 0..3 {
            let (n, _) = cache.plan_refresh(0.0);
            if n {
                woke = true;
                cache.record_nearby(json!({"objects": []}));
                break;
            }
        }
        assert!(woke, "object event must wake list_nearby within 3 ticks");
    }

    #[tokio::test(start_paused = true)]
    async fn the_temperature_is_read_again_only_when_it_can_have_changed() {
        /// Temperature readings in five looks, `every_s` apart.
        async fn readings(game: &mut LeapGame, every_s: f64) -> usize {
            let count = |game: &LeapGame| game.calls.get("get_temperature").copied().unwrap_or(0);
            let before = count(game);
            let mut cache = StaggeredPollCache::new();
            for _ in 0..5 {
                game.pass(every_s).await;
                read_live_tick_batch(game, &SafetyLimits::default(), &mut cache).await.unwrap();
            }
            count(game) - before
        }
        let ship = |ball_id: &str, attacking: bool| {
            json!({"ships": [{"ball_id": ball_id, "npc": true, "attacking_me": attacking}]})
        };

        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        assert_eq!(readings(&mut game, 0.95).await, 1, "at rest in the shade");
        assert_eq!(readings(&mut game, 0.95).await, 0, "still there");
        assert_eq!(readings(&mut game, 0.95).await, 1, "still there after 10 s");
        // A cast or a jump has brought the ship elsewhere.
        game.position[1] += 9e9;
        assert_eq!(readings(&mut game, 0.95).await, 1, "at rest somewhere else");
        game.mock.set_default("list_ships", ship("raider-1", false));
        assert_eq!(readings(&mut game, 0.95).await, 0, "watched");
        game.mock.set_default("list_ships", ship("raider-1", true));
        assert_eq!(readings(&mut game, 0.95).await, 5, "attacked");
        game.mock.set_default("list_ships", ship("raider-1", false));
        // The only rock is far away, so the ship is in sunlight.
        game.position[1] += 9e9;
        game.rock = Some(([400_000.0, 0.0, 0.0], 300.0));
        assert_eq!(readings(&mut game, 0.95).await, 5, "in sunlight");

        // A ship on its way has a reading a second, however often it looks.
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.call("fly_to", json!({"x": 0.0, "y": 0.0, "z": 0.0, "distance": 50.0})).await.unwrap();
        game.pass(5.0).await;
        assert_eq!(readings(&mut game, 0.25).await, 2, "under way");
        // Where it comes to rest, a reading from the way no longer counts.
        let on_the_way = game.calls["get_temperature"];
        game.call("stop", json!({})).await.unwrap();
        game.velocity = [0.0; 3];
        game.position[0] -= 100.0;
        read_safety_snapshot(&mut game, &SafetyLimits::default()).await.unwrap();
        assert_eq!(game.calls["get_temperature"], on_the_way + 1, "come to rest");

        // While internal temperature is actively cooling/changing at rest in shade, polls every ~2 s
        // instead of holding for 10 s, then settles back to 10 s once temperature stabilizes.
        let mut cooling = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        cooling.ship.internal_k = 120.0;
        let mut cache = StaggeredPollCache::new();
        read_live_tick_batch(&mut cooling, &SafetyLimits::default(), &mut cache).await.unwrap();
        cooling.pass(10.5).await;
        cooling.ship.internal_k = 115.0; // changed -> sets changing = true
        read_live_tick_batch(&mut cooling, &SafetyLimits::default(), &mut cache).await.unwrap();
        let before = cooling.calls["get_temperature"];
        cooling.pass(2.1).await;
        cooling.ship.internal_k = 112.0; // still changing after 2.1 s
        read_live_tick_batch(&mut cooling, &SafetyLimits::default(), &mut cache).await.unwrap();
        assert_eq!(cooling.calls["get_temperature"], before + 1, "polls every 2 s while changing");
        cooling.pass(2.1).await; // now steady at 112.0 -> reads once and clears changing
        read_live_tick_batch(&mut cooling, &SafetyLimits::default(), &mut cache).await.unwrap();
        let settled = cooling.calls["get_temperature"];
        cooling.pass(2.5).await; // settled -> holds for 10 s
        read_live_tick_batch(&mut cooling, &SafetyLimits::default(), &mut cache).await.unwrap();
        assert_eq!(cooling.calls["get_temperature"], settled, "returns to 10 s once steady");
    }

    #[tokio::test]
    async fn staggered_cache_caches_suns_modules_and_occluder_shapes_across_ticks() {
        let mut client = gmind_client::MockClient::new();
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
        client.set_default(
            "list_landmarks",
            json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}),
        );
        client.set_default("list_modules", json!({"modules": []}));
        client.set_default("list_cargo", json!({"items": []}));
        client.set_default(
            "list_nearby",
            json!({"objects": [
                {"ball_id": "ast-1", "category_name": "Asteroid", "type_name": "Silicate", "distance": 1_200.0},
                {"ball_id": "ast-2", "category_name": "Asteroid", "type_name": "Silicate", "distance": 2_400.0}
            ]}),
        );
        client.set_default(
            "get_direction",
            json!({"direction": [1.0, 0.0, 0.0], "centre_distance": 1_400.0, "distance": 1_200.0}),
        );
        client.set_default("get_collision_shapes", json!({"shapes": []}));

        let limits = SafetyLimits::default();
        let overlay = LocalOverlay::default();
        let mut cache = StaggeredPollCache::new();

        for _ in 0..10 {
            let (snap, extras) = read_live_tick_batch(&mut client, &limits, &mut cache)
                .await
                .unwrap();
            let ws = build_live_world_state_from_tick(&mut client, &snap, &extras, &overlay, &mut cache)
                .await;
            assert_eq!(ws.occluders.len(), 2);
            assert_eq!(ws.suns.len(), 1);
            assert!(extras.dock_status.is_some(), "cached dock_status must stay populated");
            assert!(cache.cached_flight_input.is_some(), "cached flight_input must stay populated");
            assert!(extras.abilities.is_some(), "cached abilities must stay populated");
        }

        let count = |cmd: &str| client.history().iter().filter(|c| c.command == cmd).count();
        assert_eq!(count("get_ship_state"), 11, "at every tick, and once where the covers were placed");
        assert_eq!(count("get_cast_status"), 0, "only an escape needs the cast status");
        assert!(
            (2..=4).contains(&count("get_flight_input")),
            "idle get_flight_input must stagger across 10 ticks, got {}",
            count("get_flight_input")
        );
        assert!(
            (2..=3).contains(&count("get_dock_status")),
            "idle get_dock_status must stagger across 10 ticks, got {}",
            count("get_dock_status")
        );
        assert!(
            (2..=3).contains(&count("list_abilities")),
            "idle list_abilities must stagger across 10 ticks, got {}",
            count("list_abilities")
        );
        assert_eq!(count("get_beam_state"), 0, "must skip get_beam_state when no laser is fitted");
        assert_eq!(count("list_landmarks"), 1, "suns must be cached per system");
        assert_eq!(count("list_modules"), 1, "modules must be cached across ticks");
        assert_eq!(count("get_direction"), 2, "static occluder directions must be cached by ball_id");
        assert_eq!(count("get_collision_shapes"), 2, "static occluder collision shapes must be queried once per ball_id");
        assert!(
            client.history().len() <= 80,
            "10 idle ticks must stay well under Ghost Protocol's 20 req/s cap (~7-8 req/s), got {}",
            client.history().len()
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_cover_seen_at_the_speed_of_a_leap_is_placed_from_where_the_ship_was_then() {
        let rock = [500_000.0, 0.0, 40_000.0];
        let mut game = LeapGame::new([500_000.0, 2_000.0, 0.0], [0.0; 3], 0.0);
        (game.rock, game.velocity, game.reply_gap_s) = (Some((rock, 60.0)), [0.0, 0.0, 6_000.0], 0.02);
        let mut cache = StaggeredPollCache::new();
        let limits = SafetyLimits::default();
        let (snap, extras) = read_live_tick_batch(&mut game, &limits, &mut cache).await.unwrap();
        let overlay = LocalOverlay::default();
        let ws = build_live_world_state_from_tick(&mut game, &snap, &extras, &overlay, &mut cache).await;
        // From one reply to the next the ship flies 120 m, and more than 400 m since the look before.
        let off_m = norm(sub(ws.occluders[0].pos, rock));
        assert!(off_m < 130.0, "{off_m:.0} m off");
    }

    #[tokio::test]
    async fn live_tick_batch_passes_cached_beam_module_id_when_laser_fitted() {
        let mut client = gmind_client::MockClient::new();
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [0.0, 0.0, 0.0], "speed": 0.0}),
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
        client.set_default("get_beam_state", json!({"firing": true}));
        client.set_default("list_landmarks", json!({"landmarks": []}));
        client.set_default("list_cargo", json!({"items": []}));
        client.set_default("list_nearby", json!({"objects": []}));
        client.set_default(
            "list_modules",
            json!({"modules": [{"module_id": 4242, "type_name": "Cutting Laser"}]}),
        );

        let limits = SafetyLimits::default();
        let overlay = LocalOverlay::default();
        let mut cache = StaggeredPollCache::new();

        // Tick 1 primes list_modules without calling empty get_beam_state; tick 2 polls module_id 4242.
        let (snap1, extras1) = read_live_tick_batch(&mut client, &limits, &mut cache)
            .await
            .unwrap();
        assert!(cache.cached_beam_state.is_none());
        let _ = build_live_world_state_from_tick(&mut client, &snap1, &extras1, &overlay, &mut cache)
            .await;
        assert_eq!(cache.cached_beam_module_id, Some(json!(4242)));

        read_live_tick_batch(&mut client, &limits, &mut cache).await.unwrap();
        assert_eq!(cache.cached_beam_state, Some(json!({"firing": true})));
        let beam_calls: Vec<_> = client
            .history()
            .iter()
            .filter(|c| c.command == "get_beam_state")
            .collect();
        assert_eq!(beam_calls.len(), 1);
        assert_eq!(beam_calls[0].arguments, json!({"module_id": 4242}));
    }

    #[tokio::test]
    async fn player_positions_resolved_from_get_direction_instead_of_own_ship_pos() {
        let mut client = gmind_client::MockClient::new();
        let ship_pos = [1_000_000.0, 2_000_000.0, 3_000_000.0];
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": ship_pos, "speed": 0.0}),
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
        client.set_default(
            "list_ships",
            json!({"ships": [
                {"ball_id": "p-near", "npc": false, "pilot_name": "UnknownPilot", "distance": 12_000.0, "speed": 250.0},
                {"ball_id": "p-far-hunter", "npc": false, "pilot_name": "KnownHunter", "distance": 80_000.0, "speed": 10.0}
            ]}),
        );
        client.push_reply(
            "get_direction",
            json!({"direction": [0.0, 1.0, 0.0], "centre_distance": 12_030.0, "distance": 12_000.0}),
        );
        client.push_reply(
            "get_direction",
            json!({"direction": [0.0, 0.0, -1.0], "centre_distance": 80_030.0, "distance": 80_000.0}),
        );
        client.set_default("list_landmarks", json!({"landmarks": []}));
        client.set_default("list_cargo", json!({"items": []}));
        client.set_default("list_nearby", json!({"objects": []}));
        client.set_default("list_modules", json!({"modules": []}));

        let overlay: LocalOverlay = toml::from_str(
            r#"
[[pilot_profiles]]
name = "KnownHunter"
tier = "hunter"
"#,
        )
        .unwrap();
        let limits = SafetyLimits::default();
        let mut cache = StaggeredPollCache::new();
        let (snap, extras) = read_live_tick_batch(&mut client, &limits, &mut cache)
            .await
            .unwrap();
        let ws = build_live_world_state_from_tick(&mut client, &snap, &extras, &overlay, &mut cache)
            .await;

        assert_eq!(ws.nearby_players.len(), 2);
        let near = ws.nearby_players.iter().find(|p| p.ball_id == "p-near").unwrap();
        assert_ne!(near.pos, ship_pos, "player pos must never collapse onto own ship pos");
        assert!((near.pos[1] - (ship_pos[1] + 12_030.0)).abs() < 1e-3);

        let hunter = ws
            .nearby_players
            .iter()
            .find(|p| p.ball_id == "p-far-hunter")
            .unwrap();
        assert!((hunter.pos[2] - (ship_pos[2] - 80_030.0)).abs() < 1e-3);
    }

    #[test]
    fn ignores_unpiloted_empty_hulls_while_keeping_piloted_ships_and_aggressors() {
        let limits = SafetyLimits::default();
        let snap = snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self-1", "position": [0.0, 0.0, 0.0]}),
            &json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
            &json!({"shell_points": 2.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 2000.0, "hull_damage": 0.0}),
            &json!({
                "ships": [
                    {"ball_id": "empty-1", "npc": false, "pilot_id": null, "name": "Empty Hull A", "type_name": "Assembly", "distance": 120.0, "speed": 0.0},
                    {"ball_id": "empty-2", "npc": false, "pilot_id": null, "name": "Empty Hull B", "type_name": "Assembly", "distance": 2_100.0, "speed": 0.0},
                    {"ball_id": "piloted-1", "npc": false, "pilot_id": 9001, "pilot_name": "LivePilot", "distance": 12_000.0, "speed": 0.0},
                    {"ball_id": "turret-1", "npc": false, "pilot_id": null, "name": "HostileDrone", "distance": 4_000.0, "attacking_me": true}
                ]
            }),
            &limits,
        );
        assert_eq!(snap.nearby_players.len(), 2);
        assert!(snap.nearby_players.iter().any(|p| p.ball_id == "piloted-1"));
        assert!(snap.nearby_players.iter().any(|p| p.ball_id == "turret-1"));
        assert!(!snap.all_players.iter().any(|p| p.ball_id == "empty-1"));
        assert!(!snap.all_players.iter().any(|p| p.ball_id == "empty-2"));
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_stays_what_it_was_when_its_details_drop_out() {
        // Two ways in which the game has listed a ship that it told nothing of.
        let untold = |ball_id: &str, distance: f64, attacks: bool| {
            json!({"ball_id": ball_id, "type_name": "", "name": "", "npc": false, "owner_id": 0, "owner_name": "",
                "pilot_id": null, "pilot_name": null, "resolved": true, "distance": distance, "attacking_me": attacks})
        };
        let unresolved = |ball_id: &str, distance: f64| {
            json!({"ball_id": ball_id, "type_name": null, "name": null, "npc": null, "owner_id": null,
                "owner_name": null, "pilot_id": null, "pilot_name": null, "resolved": false, "distance": distance})
        };
        let told = |ball_id: &str, kind: &str, pilot: Option<&str>| {
            json!({"ball_id": ball_id, "type_name": kind, "name": "", "npc": kind == "Husk", "owner_id": 9_002,
                "owner_name": "", "pilot_id": pilot.map(|_| 9_001), "pilot_name": pilot, "resolved": true,
                "distance": 90_000.0})
        };
        let looks = [
            vec![
                told("raider", "Husk", None),
                told("player", "Assembly", Some("Stranger")),
                told("hull", "Assembly", None),
                told("boarded", "Assembly", None),
            ],
            vec![told("boarded", "Assembly", Some("Boarder"))],
            vec![
                untold("raider", 8_600.0, true),
                untold("hull", 9_000.0, false),
                untold("boarded", 19_000.0, false),
                untold("player", 20_000.0, false),
                untold("new", 21_000.0, false),
                unresolved("newer", 22_000.0),
            ],
        ];
        let limits = SafetyLimits { flee_raiders: true, ..SafetyLimits::default() };
        for of_daemon in [false, true] {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
            let mut cache = StaggeredPollCache::new();
            let mut last = None;
            for ships in &looks {
                game.mock.set_default("list_ships", json!({"ships": ships}));
                game.pass(1.0).await;
                last = Some(if of_daemon {
                    read_live_tick_batch(&mut game, &limits, &mut cache).await.unwrap().0
                } else {
                    read_safety_snapshot(&mut game, &limits).await.unwrap()
                });
            }
            let snap = last.unwrap();
            let players: Vec<_> = snap.all_players.iter().map(|p| (p.ball_id.as_str(), p.name.as_str())).collect();
            let expected = [("boarded", "Boarder"), ("player", "Stranger"), ("new", ""), ("newer", "")];
            assert_eq!(players, expected, "{of_daemon}");
            let attacker = &snap.aggressors[0];
            assert_eq!((attacker.npc, attacker.label(), attacker.distance_m), (true, "Husk", 8_600.0), "{of_daemon}");
            assert_eq!(snap.raid.unwrap().raiders, snap.aggressors, "{of_daemon}");
        }
    }

    #[test]
    fn a_ship_counts_as_flown_by_somebody_else_until_the_game_tells_otherwise() {
        const ME: u64 = 777_001;
        for (what, entry, is_flown) in [
            ("a player", json!({"type_name": "Assembly", "npc": false, "pilot_id": 9_001, "owner_id": 9_001}), true),
            ("somebody in one of our hulls", json!({"type_name": "Assembly", "pilot_id": 9_001, "owner_id": ME}), true),
            ("an empty hull", json!({"type_name": "Assembly", "npc": false, "pilot_id": null, "owner_id": 9_001}), false),
            ("another hull of ours", json!({"type_name": "Assembly", "npc": false, "pilot_id": ME}), false),
            ("one of ours that the game says little of", json!({"npc": false, "owner_id": ME}), false),
            ("a raider", json!({"type_name": "Husk", "npc": true, "pilot_id": null}), false),
            ("a ship without details", json!({"type_name": "", "npc": false, "pilot_id": null, "owner_id": 0}), true),
            ("one of which nothing is known", json!({"type_name": null, "npc": null, "pilot_id": null}), true),
        ] {
            assert_eq!(is_flown_by_another(&entry, Some(ME)), is_flown, "{what}");
        }
    }

    #[test]
    fn ignores_own_character_parked_hulls_reporting_self_pilot_or_owner_id() {
        let limits = SafetyLimits {
            self_character_id: Some(777_001),
            ..SafetyLimits::default()
        };
        let snap = snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self-active", "position": [0.0, 0.0, 0.0]}),
            &json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
            &json!({"shell_points": 2.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 2000.0, "hull_damage": 0.0}),
            &json!({
                "ships": [
                    {"ball_id": "own-crowned-hull", "npc": false, "owner_id": 777_001, "pilot_id": 777_001, "pilot_name": "SelfPilot", "distance": 2_400.0, "speed": 0.0},
                    {"ball_id": "own-unpiloted", "npc": false, "owner_id": 777_001, "pilot_id": null, "name": "OwnDepot", "distance": 1_200.0, "speed": 0.0},
                    {"ball_id": "other-player", "npc": false, "owner_id": 888_002, "pilot_id": 888_002, "pilot_name": "OtherPilot", "distance": 15_000.0, "speed": 0.0}
                ]
            }),
            &limits,
        );
        assert_eq!(snap.nearby_players.len(), 1);
        assert_eq!(snap.nearby_players[0].ball_id, "other-player");
        assert!(!snap.all_players.iter().any(|p| p.ball_id == "own-crowned-hull"));
        assert!(!snap.all_players.iter().any(|p| p.ball_id == "own-unpiloted"));
    }

    #[test]
    fn weapon_overheating_under_raider_fire_in_cold_space_drops_stands_raiders_and_leaps_first() {
        let cairds: Vec<Value> = (0..25)
            .map(|i| {
                json!({
                    "ball_id": format!("caird-{i}"),
                    "type_name": "Caird",
                    "npc": true,
                    "distance": 3_500.0,
                    "targeting_me": true,
                    "attacking_me": true
                })
            })
            .collect();
        let limits = SafetyLimits { stands_raiders: true, ..SafetyLimits::default() };
        // Cold space (21.9 K), large hull (5,677 HP) where Raid death_chance is ~0%, but weapon fire cooked
        // internal_k above overheat_at (500 K) to 633.7 K.
        let mut snap = snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self", "position": [0.0, 0.0, 0.0]}),
            &json!({"external": 21.9, "internal": 633.7, "overheat_at": 500.0}),
            &json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 5_677.0, "hull_damage": 592.0, "capacitor": 250.0, "capacitor_capacity": 250.0}),
            &json!({"ships": cairds}),
            &limits,
        );
        assert!(snap.raiders_are_dangerous, "weapon overheat under raider fire must mark raiders dangerous");
        assert!(!snap.stands_raiders, "weapon overheat under raider fire must drop stands_raiders");
        assert_eq!(snap.aggressors.len(), 25, "attacking raiders must count as aggressors once overheated");

        // When a Leap is available, weapon overheating sets leap_first, must_leave, and mark_raid consistently.
        snap.leap_out_mps = Some(4_000.0);
        snap.judge_raiders(&limits);
        let raid = snap.raid.as_ref().expect("raid summary present");
        assert!(raid.weapon_overheated);
        assert!(raid.must_leave(), "weapon_overheated must make raid.must_leave() true for logs and mark_raid");
        assert!(raid.leap_first, "overheated raider escape must Leap clear first");
        let mut world = WorldState::default();
        mark_raid(&mut MockClient::new(), &mut world, &snap);
        assert!(world.threats.known_hostile_evade);
        assert!(world.threats.npc_fire_only);
        assert!(world.threats.leap_first);

        // An unarmed Dowser targeting an overheated ship (for example cooling after a hot cast) must not trigger
        // a weapon-overheat escape.
        let unarmed_only = snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self", "position": [0.0, 0.0, 0.0]}),
            &json!({"external": 21.9, "internal": 633.7, "overheat_at": 500.0}),
            &json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 5_677.0, "hull_damage": 0.0}),
            &json!({"ships": [
                {"ball_id": "dowser-1", "type_name": "Dowser", "npc": true, "distance": 3_500.0, "targeting_me": true, "attacking_me": true}
            ]}),
            &limits,
        );
        assert!(unarmed_only.stands_raiders);
        assert!(!unarmed_only.raiders_are_dangerous);
        assert!(unarmed_only.raid.as_ref().is_none_or(|r| !r.weapon_overheated && !r.must_leave()));

        // Below overheat_at (139.8 K) with no Heat triggered, hull-only Raid still decides.
        let cool = snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self", "position": [0.0, 0.0, 0.0]}),
            &json!({"external": 21.9, "internal": 139.8, "overheat_at": 500.0}),
            &json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 5_677.0, "hull_damage": 0.0}),
            &json!({"ships": cairds}),
            &limits,
        );
        assert!(cool.stands_raiders);
        assert!(cool.aggressors.is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn shielded_non_aggressor_rejects_moving_or_expired_power_and_see_who_attacks_marks_all_players() {
        use crate::shields::{ShieldState, TargetShieldReading};
        let raised = |power_left_s: Option<f64>| TargetShieldReading {
            state: ShieldState::Raised,
            age_s: Some(1.0),
            power_left_s,
            read_ms: Some(1_000),
            power_until_ms: None,
        };
        let mut ship = NearbyShipSummary::read(&json!({
            "ball_id": "200",
            "pilot_name": "Bystander",
            "npc": false,
            "distance": 45_000.0,
            "speed": 0.0
        }));
        ship.target_shield = Some(raised(Some(120.0)));
        assert!(ship.is_shielded_non_aggressor());

        // Moving (> 5 m/s) disproves a lagging Raised shield reading.
        ship.speed_mps = 12.0;
        assert!(!ship.is_shielded_non_aggressor());
        ship.speed_mps = 0.0;

        // Depleted shield power (<= 0 s) disproves a lagging Raised shield reading.
        ship.target_shield = Some(raised(Some(0.0)));
        assert!(!ship.is_shielded_non_aggressor());

        // see_who_attacks restores a let-go attacker onto BOTH snap.aggressors and snap.all_players,
        // clearing is_shielded_non_aggressor on snap.all_players and rejudging danger/stronger.
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.landed_s = -1_000.0;
        game.signals.ingest(&json!({"event": "attacked_by", "payload": {"ball_id": "200"}}), None);
        let limits = SafetyLimits { stands_raiders: true, ..SafetyLimits::default() };
        let mut snap = snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self", "position": [0.0, 0.0, 0.0]}),
            &json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
            &json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 2_000.0, "hull_damage": 0.0}),
            &json!({"ships": [
                {"ball_id": "200", "pilot_name": "Bystander", "npc": false, "distance": 20_000.0, "speed": 0.0}
            ]}),
            &limits,
        );
        snap.leap_out_mps = Some(4_000.0);
        snap.all_players[0].target_shield = Some(raised(Some(120.0)));
        rejudge_company(&mut snap, &limits);
        assert!(snap.danger.as_ref().is_some_and(|d| d.attackers.is_empty()));

        see_who_attacks(&mut game, &mut snap, &limits);
        assert!(snap.all_players[0].targeting_me, "let-go attacker must be marked on all_players");
        assert!(!snap.all_players[0].is_shielded_non_aggressor());
        assert!(snap.aggressors.iter().any(|a| a.ball_id == "200"));
        assert!(snap.danger.as_ref().is_some_and(|d| d.counts("200")), "rejudge_company must include restored attacker");

        // Tick-1 defensive duel promotion: rejudge_company with in_fight = true clears a 25% stronger opponent
        // while keeping a >50% stronger opponent.
        let duel_policy: Arc<DuelPolicy> = Arc::new(
            serde_json::from_value(json!({
                "schema": "ghost.duel_policy.v1",
                "us_hull_hp": 2000.0,
                "ships": {
                    "Moderate": { "pilot": "Moderate", "loss_as_flown": 0.25 },
                    "Heavy": { "pilot": "Heavy", "loss_as_flown": 0.70 }
                }
            }))
            .unwrap(),
        );
        let mut p_limits = SafetyLimits { duel_policy: Some(duel_policy), ..SafetyLimits::default() };
        let mut p_snap = snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self", "position": [0.0, 0.0, 0.0]}),
            &json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
            &json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 2_000.0, "hull_damage": 0.0}),
            &json!({"ships": [
                {"ball_id": "300", "pilot_name": "Moderate", "npc": false, "distance": 25_000.0, "speed": 0.0, "attacking_me": true}
            ]}),
            &p_limits,
        );
        p_snap.leap_out_mps = Some(4_000.0);
        rejudge_company(&mut p_snap, &p_limits);
        assert_eq!(p_snap.stronger.len(), 1, "peacetime 10% threshold flags 25% attacker");
        p_limits.in_fight = true;
        rejudge_company(&mut p_snap, &p_limits);
        assert!(p_snap.stronger.is_empty(), "in_fight 50% threshold clears 25% attacker");
    }

    #[tokio::test]
    async fn build_live_world_state_includes_supply_station_from_overview_as_occluder() {
        let mut client = MockClient::new();
        client.set_default("list_suns", json!({"suns": [{"position": [0.0, 0.0, 0.0]}]}));
        client.set_default("list_modules", json!({"modules": []}));
        client.set_default("list_abilities", json!({"modules": [], "ship_powered": true}));
        client.set_default("list_nearby", json!({"objects": []}));
        client.set_default(
            "list_overview",
            json!({"objects": [{
                "ball_id": "9001",
                "type_name": "Supply Station",
                "group_name": "Large Collidable Object",
                "distance": 4_200.0
            }]}),
        );
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "position": [500_000.0, 0.0, 0.0], "speed": 0.0}),
        );
        client.set_default(
            "get_direction",
            json!({
                "distance": 4_200.0,
                "centre_distance": 4_500.0,
                "direction": [0.0, 0.0, 1.0]
            }),
        );
        client.set_default("list_collision_shapes", json!({"shapes": []}));
        client.set_default("list_cargo", json!({"containers": []}));
        client.set_default("list_ships", json!({"ships": []}));

        let snap = snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self", "position": [500_000.0, 0.0, 0.0], "speed": 0.0}),
            &json!({"external": 457.8, "internal": 460.0, "overheat_at": 500.0}),
            &json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 2_000.0, "hull_damage": 0.0}),
            &json!({"ships": []}),
            &SafetyLimits::default(),
        );
        let ws = build_live_world_state(&mut client, &snap, &[]).await;
        let station = ws
            .occluders
            .iter()
            .find(|o| o.ball_id == "9001")
            .expect("Supply Station from list_overview must be included as a static occluder");
        assert_eq!(station.name, "Supply Station");
        assert!(!station.despawnable);
        assert!((station.radius_m - 300.0).abs() < 1.0, "expected ~300 m radius, got {}", station.radius_m);
    }

    #[tokio::test]
    async fn staggered_poll_calls_unfiltered_list_landmarks_once_and_filters_suns_locally() {
        let mut client = MockClient::new();
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "solar_system_id": 30_000_001, "position": [500_000.0, 0.0, 0.0], "speed": 0.0}),
        );
        client.set_default("get_temperature", json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}));
        client.set_default("get_shell_status", json!({"shell_points": 0.0, "shell_points_cap": 100.0}));
        client.set_default(
            "get_vitals",
            json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
        );
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
        client.set_default("get_flight_input", json!({"guided": {"flight": null}}));
        client.set_default("list_abilities", json!({"ship_powered": true, "abilities": []}));
        client.set_default("list_modules", json!({"modules": []}));
        client.set_default("list_cargo", json!({"items": []}));
        client.set_default("list_nearby", json!({"objects": []}));
        client.set_default(
            "list_landmarks",
            json!({
                "landmarks": [
                    {"kind": "Sun", "name": "Star A", "position": [0.0, 0.0, 0.0]},
                    {"kind": "Star", "name": "Star B", "position": [10_000_000.0, 0.0, 0.0]},
                    {"kind": "Planet", "name": "Planet I", "position": [1_000_000.0, 0.0, 0.0]},
                    {"kind": "Stargate", "name": "Stargate (SYS-B)", "position": [2_000_000.0, 0.0, 0.0]},
                    {"kind": "Station", "name": "Supply Station", "position": [200_000.0, 0.0, 0.0]},
                    {"kind": "Watcher", "name": "Watcher", "position": [0.0, 500_000.0, 0.0]}
                ]
            }),
        );

        let limits = SafetyLimits::default();
        let overlay = LocalOverlay::default();
        let mut cache = StaggeredPollCache::new();
        for _ in 0..3 {
            let (snap, extras) = read_live_tick_batch(&mut client, &limits, &mut cache).await.unwrap();
            let ws = build_live_world_state_from_tick(&mut client, &snap, &extras, &overlay, &mut cache).await;
            assert_eq!(ws.suns, vec![[0.0, 0.0, 0.0], [10_000_000.0, 0.0, 0.0]]);
        }
        let lm_calls: Vec<_> = client
            .history()
            .iter()
            .filter(|c| c.command == "list_landmarks")
            .collect();
        assert_eq!(lm_calls.len(), 1, "list_landmarks must be called once per solar system");
        assert_eq!(lm_calls[0].arguments, json!({}), "list_landmarks must be unfiltered {{}}");
    }

    #[tokio::test]
    async fn sunlit_ship_discovers_large_category2_ruin_slab_via_collision_without_station_name() {
        let mut client = MockClient::new();
        client.set_default(
            "list_landmarks",
            json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}),
        );
        client.set_default("list_modules", json!({"modules": []}));
        client.set_default("list_abilities", json!({"modules": [], "ship_powered": true}));
        client.set_default("list_nearby", json!({"objects": []}));
        client.set_default("list_overview", json!({"objects": []}));
        // Large monolith/ruin slab that is category 2 (skipped by skip_category_ids: [2]) and
        // NOT named Station, plus a Dungeon Decor object that must still be ignored.
        client.set_default(
            "list_collision_objects",
            json!({
                "objects": [
                    {"ball_id": "7701", "type_name": "Dungeon Decor", "boxes": 0, "pieces": 500, "gap": 50.0},
                    {"ball_id": "7702", "type_name": "Monolith Slab", "boxes": 12, "pieces": 180, "gap": 180.0}
                ]
            }),
        );
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "position": [500_000.0, 0.0, 0.0], "speed": 0.0}),
        );
        client.set_default(
            "get_direction",
            json!({
                "distance": 180.0,
                "centre_distance": 580.0,
                "direction": [0.0, 0.0, 1.0]
            }),
        );
        client.set_default("get_collision_shapes", json!({"shapes": []}));
        client.set_default("list_cargo", json!({"items": []}));
        client.set_default("list_ships", json!({"ships": []}));

        let snap = snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self", "position": [500_000.0, 0.0, 0.0], "speed": 0.0}),
            &json!({"external": 464.8, "internal": 470.0, "overheat_at": 500.0}),
            &json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 1_891.0, "hull_damage": 0.0}),
            &json!({"ships": []}),
            &SafetyLimits::default(),
        );
        let ws = build_live_world_state(&mut client, &snap, &[]).await;
        assert!(
            ws.occluders.iter().all(|o| o.ball_id != "7701"),
            "Dungeon Decor must remain excluded"
        );
        let slab = ws
            .occluders
            .iter()
            .find(|o| o.ball_id == "7702")
            .expect("large category-2 Monolith Slab from list_collision_objects must be discovered as cover");
        assert_eq!(slab.name, "Monolith Slab");
        assert!((slab.radius_m - 400.0).abs() < 1.0, "got {}", slab.radius_m);
        let ways = crate::exec::shade::ways_into_shade(&ws);
        assert!(!ways.is_empty(), "ship must compute a shade point behind the monolith slab");
    }

    #[tokio::test]
    async fn a_ship_in_the_sun_inside_a_large_structure_finds_its_shade_though_a_wreck_is_near() {
        let mut client = MockClient::new();
        client.set_default(
            "list_landmarks",
            json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}),
        );
        client.set_default("list_modules", json!({"modules": []}));
        client.set_default("list_abilities", json!({"modules": [], "ship_powered": true}));
        client.set_default(
            "list_nearby",
            json!({"objects": [{"ball_id": "31", "type_name": "Assembly Wreck", "group_name": "Wreck", "distance": 12.0}]}),
        );
        client.set_default("list_overview", json!({"objects": []}));
        client.set_default(
            "list_collision_objects",
            json!({"objects": [{"ball_id": "7", "type_name": "Creche 01", "pieces": 2, "gap": 0, "radius": 47_000}]}),
        );
        let ship = json!({"in_space": true, "ball_id": "self", "position": [1.0e10, 0.0, 0.0], "speed": 0.0});
        client.set_default("get_ship_state", ship.clone());
        client.set_default(
            "get_direction",
            json!({"distance": 0.0, "centre_distance": 1_000.0, "direction": [1.0, 0.0, 0.0]}),
        );
        // A wall 5 km sunward, 6 km wide, whose edge the ship looks past.
        let past_the_edge = json!([[-5_000, 3_600, 0], [100, 0, 0], [0, 3_000, 0], [0, 0, 3_000]]);
        client.set_default(
            "get_collision_shapes",
            json!({"objects": [
                {"ball_id": "7", "type_name": "Creche 01", "spheres": [], "boxes": [past_the_edge], "faces": []}
            ]}),
        );
        client.set_default("list_cargo", json!({"items": []}));
        client.set_default("list_ships", json!({"ships": []}));
        let snap = snapshot_from_values(
            &ship,
            &json!({"external": 464.8, "internal": 470.0, "overheat_at": 500.0}),
            &json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 1_891.0, "hull_damage": 0.0}),
            &json!({"ships": []}),
            &SafetyLimits::default(),
        );
        let ws = build_live_world_state(&mut client, &snap, &[]).await;
        let creche = ws.occluders.iter().find(|o| o.ball_id == "7").expect("the structure is a cover");
        let shade = creche.exact_shade_point.expect("a place between its walls");
        let (off_m, beside_m) = (shade[0] - 1.0e10, shade[1]);
        assert!(off_m.hypot(beside_m).hypot(shade[2]) < 2_500.0, "{off_m} {beside_m} {}", shade[2]);
        assert!(beside_m > 600.0 && off_m > -4_900.0, "behind the wall: {off_m} {beside_m}");
    }
    #[tokio::test(start_paused = true)]
    async fn the_list_of_solid_things_is_asked_again_only_later_or_elsewhere() {
        let mut client = MockClient::new();
        gmind_testgame::seed_safe_space(&mut client);
        client.set_default("get_temperature", json!({"external": 464.8, "internal": 300.0, "overheat_at": 500.0}));
        client.set_default("list_nearby", json!({"objects": []}));
        client.set_default("list_overview", json!({"objects": []}));
        client.set_default("get_collision_shapes", json!({"objects": []}));
        client.set_default(
            "get_direction",
            json!({"distance": 0.0, "centre_distance": 1_000.0, "direction": [1.0, 0.0, 0.0]}),
        );
        let ship_at = |x: f64| json!({"in_space": true, "ball_id": "self", "solar_system_id": 1, "position": [x, 0.0, 0.0], "speed": 0.0});
        let creche = json!({"ball_id": "7", "type_name": "Creche 01", "pieces": 2, "gap": 0, "radius": 47_000});
        let mut cache = StaggeredPollCache::new();
        let overlay = LocalOverlay::default();
        // The empty list right after a landing does not count.
        for (listed, x, later_s, asked) in [
            (json!([]), 1.0e10, 0, 1),
            (json!([creche]), 1.0e10, 1, 2),
            (json!([creche]), 1.0e10 + 400.0, 20, 2),
            (json!([creche]), 1.0e10 + 600.0, 1, 3),
            (json!([creche]), 1.0e10 + 600.0, 31, 4),
        ] {
            tokio::time::advance(Duration::from_secs(later_s)).await;
            client.set_default("list_collision_objects", json!({"objects": listed}));
            client.set_default("get_ship_state", ship_at(x));
            cache.cached_nearby = None;
            let (snap, extras) =
                read_live_tick_batch(&mut client, &SafetyLimits::default(), &mut cache).await.unwrap();
            build_live_world_state_from_tick(&mut client, &snap, &extras, &overlay, &mut cache).await;
            let lists = client.history().iter().filter(|call| call.command == "list_collision_objects").count();
            assert_eq!(lists, asked, "at {x} m, {later_s} s after the look before");
        }
    }


    #[test]
    fn sunlit_overheating_checks_actual_overheat_and_grace_not_450k() {
        let limits = SafetyLimits::default();
        // 456 K internal in 666 K sun with grace 0 is NOT overheating (no fixed 450 K cutoff).
        let mut snap = safe_snapshot();
        snap.external_k = 666.0;
        snap.internal_k = 456.0;
        snap.overheat_at_k = 500.0;
        assert!(!snap.is_sunlit_overheating(&limits));
        assert!(evaluate_inflight(&snap, 0.0, &limits).is_safe());

        // Crossing overheat_at_k (500 K) or building heat_grace marks the ship overheating.
        snap.internal_k = 505.0;
        assert!(snap.is_sunlit_overheating(&limits));
        snap.internal_k = 456.0;
        snap.heat_grace = 0.05;
        assert!(snap.is_sunlit_overheating(&limits));

        // Active Thermal Salve heat immunity suppresses overheating until hull-critical heat.
        snap.internal_k = 620.0;
        snap.heat_immune = true;
        assert!(!snap.is_sunlit_overheating(&limits));
        snap.internal_k = 1_050.0;
        assert!(snap.is_sunlit_overheating(&limits));
    }

    #[tokio::test]
    async fn wrap_salve_uses_cargo_salve_when_heat_grace_builds() {
        let mut client = LeapGame::new([0.0; 3], [1.0, 0.0, 0.0], 0.0);
        client.mock.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 77, "type_name": "Thermal Salve", "quantity": 4.0}]}),
        );
        client.mock.set_default("use_item", json!({"ok": true}));
        let limits = SafetyLimits::default();
        let options = gmind_spec::run_options::RunOptions::default();
        let mut snap = safe_snapshot();
        snap.external_k = 666.4;
        snap.internal_k = 540.0;
        snap.heat_grace = 0.55;
        snap.overheat_at_k = 500.0;
        assert!(snap.is_sunlit_overheating(&limits));
        assert!(crate::exec::shell::wrap_salve(&mut client, &snap, &limits, &options).await);
        assert!(crate::exec::shell::just_salved(&mut client));
        snap.heat_immune = true;
        assert!(!snap.is_sunlit_overheating(&limits));
        // Already immune -> does not burn a second salve.
        assert!(!crate::exec::shell::wrap_salve(&mut client, &snap, &limits, &options).await);
        let used_count = client.mock.history().iter().filter(|c| c.command == "use_item").count();
        assert_eq!(used_count, 1);
    }

    #[tokio::test]
    async fn trimmed_ship_keeps_single_leap_drain_in_world_state_while_module_cache_is_stale() {
        // Proof for #90 review finding: a ship initially observed with 9 online Leaps populates
        // StaggeredPollCache::cached_modules for 60 ticks. Once trim_extra_online_leaps switches
        // 8 spares off (updating Kept::online_leaps to 1 ID) while cached_modules still lists 9,
        // build_live_world_state_from_tick must report 1-Leap drain (2 MW, not 18 MW) so
        // evaluate_safety_filter continues a good mid-Leap flight instead of preempting it.
        let mut game = LeapGame::new([0.0; 3], [150_000.0, 0.0, 0.0], 0.0);
        let mut mods = game.fitted();
        for id in 901..=908 {
            mods.push(json!({"module_id": id, "type_name": "Leap", "online": true}));
        }
        game.mock.set_default("list_modules", json!({"modules": mods}));

        let snap = SafetySnapshot {
            ship_ball_id: Some("self-1".into()),
            solar_system_id: 1,
            position: Some([0.0, 0.0, 0.0]),
            velocity: [5_000.0, 0.0, 0.0],
            speed: 5_000.0,
            max_speed: Some(6_500.0),
            sublight_max_mps: Some(78.0),
            external_k: 700.0,
            internal_k: 300.0,
            overheat_at_k: 500.0,
            capacitor: 200.0,
            capacitor_capacity: 257.0,
            ..safe_snapshot()
        };
        let extras = LiveTickExtras::default();
        let overlay = LocalOverlay::default();
        let mut cache = StaggeredPollCache::new();
        let cal = SafetyCalibration::default();

        // Tick 1: fresh list_modules populates StaggeredPollCache with 9 online Leaps -> 18 MW.
        let mut ws_untrimmed =
            build_live_world_state_from_tick(&mut game, &snap, &extras, &overlay, &mut cache).await;
        assert!(
            (ws_untrimmed.ship_params.leap_cap_drain_mw - ghost_world::leap::leaps_drain_mw(9))
                .abs()
                < 1e-6,
            "untrimmed 9-Leap ship must report 18 MW drain, got {}",
            ws_untrimmed.ship_params.leap_cap_drain_mw
        );
        ws_untrimmed.leaping = true;
        ws_untrimmed.atlas_shades = vec![[150_000.0, 0.0, 0.0], [-20_000.0, 0.0, 0.0]];
        ws_untrimmed.planned_flight = Some(ghost_world::safety_filter::PlannedFlightPath {
            goal: [150_000.0, 0.0, 0.0],
            goal_in_shade: true,
            remaining_s: 30.0,
            peak_internal_k: 400.0,
            peak_grace: 0.0,
            expected_shell_injuries: 0.0,
            survives: true,
            leap_speed_mps: 6_500.0,
            max_shell_injuries: 0.0,
            initial_shell_points: 0.0,
            cap_recharge_mw: 0.0,
        });
        let dec_untrimmed = ghost_world::safety_filter::evaluate_safety_filter(
            &ws_untrimmed,
            &ghost_world::safety_filter::ProposedAction::PreemptibleStep { target_pos: None },
            &cal,
        );
        assert!(
            matches!(
                dec_untrimmed,
                ghost_world::safety_filter::SafetyDecision::PreemptForBackup { .. }
            ),
            "untrimmed 9-Leap ship with 200/257 MJ over 150 km in 700 K sun should preempt, got {dec_untrimmed:?}"
        );

        // Trim switches 8 spares off (updating Kept::online_leaps to [102]) while cached_modules
        // still holds all 9 Leaps for the remaining 59 ticks.
        {
            let mut kept = game.kept().expect("LeapGame has Kept");
            kept.online_leaps = Some(("self-1".into(), vec![102]));
        }
        assert!(
            cache.cached_modules().is_some(),
            "module cache must still hold the stale 9-Leap list"
        );

        // Tick 2: WorldState must use Kept::online_leaps (1 Leap = 2 MW) and allow the Leap to continue.
        let mut ws_trimmed =
            build_live_world_state_from_tick(&mut game, &snap, &extras, &overlay, &mut cache).await;
        assert!(
            (ws_trimmed.ship_params.leap_cap_drain_mw - ghost_world::leap::leaps_drain_mw(1))
                .abs()
                < 1e-6,
            "trimmed 1-Leap ship must report 2 MW drain despite stale cached_modules, got {}",
            ws_trimmed.ship_params.leap_cap_drain_mw
        );
        ws_trimmed.leaping = true;
        ws_trimmed.atlas_shades = vec![[150_000.0, 0.0, 0.0], [-20_000.0, 0.0, 0.0]];
        ws_trimmed.planned_flight = ws_untrimmed.planned_flight;
        let dec_trimmed = ghost_world::safety_filter::evaluate_safety_filter(
            &ws_trimmed,
            &ghost_world::safety_filter::ProposedAction::PreemptibleStep { target_pos: None },
            &cal,
        );
        assert!(
            matches!(
                dec_trimmed,
                ghost_world::safety_filter::SafetyDecision::Allow { .. }
            ),
            "trimmed 1-Leap ship must continue its planned Leap, got {dec_trimmed:?}"
        );
    }

    #[test]
    fn unarmed_player_at_rest_does_not_refuse_or_trigger_danger_until_closing_locking_or_firing() {
        let arms: Arc<crate::group_fire::Arms> = Arc::new(
            serde_json::from_str(r#"{"pilots": {"42001": {}}, "unarmed": ["UnarmedByName"]}"#)
                .unwrap(),
        );
        let limits = SafetyLimits {
            arms: Arc::clone(&arms),
            ..SafetyLimits::default()
        };

        let make_snap = |name: &str, pilot_id: u64, speed_mps: f64, targeting_me: bool, attacking_me: bool, closing: bool| {
            let mut snap = snapshot_from_values(
                &json!({"in_space": true, "ball_id": "self", "position": [0.0, 0.0, 0.0]}),
                &json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
                &json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
                &json!({"hull_hp": 2_100.0, "hull_damage": 1_100.0}),
                &json!({"ships": [{
                    "ball_id": "p-rookie",
                    "pilot_name": name,
                    "pilot_id": pilot_id,
                    "npc": false,
                    "distance": 5_748.0,
                    "speed": speed_mps,
                    "targeting_me": targeting_me,
                    "attacking_me": attacking_me,
                    "type_name": "Assembly"
                }]}),
                &limits,
            );
            for p in &mut snap.all_players {
                p.closing = closing;
            }
            for p in &mut snap.nearby_players {
                p.closing = closing;
            }
            snap
        };

        // 1. Unarmed player at rest at 5,748 m (no Leap ready -> distance clearance; and with Leap -> group_fire):
        //    must neither refuse preflight nor trigger danger.
        let mut resting = make_snap("Rookie", 42001, 0.0, false, false, false);
        assert!(company_refusals(&resting, &limits).is_empty(), "distance rule must allow resting unarmed player");
        assert!(matches!(evaluate_preflight(&resting, &limits), SafetyVerdict::Safe));
        resting.leap_out_mps = Some(4_000.0);
        rejudge_company(&mut resting, &limits);
        assert!(resting.danger.as_ref().is_some_and(|d| !d.must_leave() && d.attackers.is_empty()));

        // Same via `unarmed` list by name.
        let resting_by_name = make_snap("UnarmedByName", 99999, 0.0, false, false, false);
        assert!(company_refusals(&resting_by_name, &limits).is_empty());

        // 2. Unlisted player at rest at 5,748 m still triggers distance refusal when no Leap is
        //    ready, and gets parked-quiet odds when a Leap is ready (triggering leave once speed
        //    is unknown or moving).
        let mut unlisted = make_snap("Stranger", 55555, 0.0, false, false, false);
        assert!(!company_refusals(&unlisted, &limits).is_empty());
        unlisted.leap_out_mps = Some(4_000.0);
        rejudge_company(&mut unlisted, &limits);
        assert!(unlisted.danger.as_ref().is_some_and(|d| !d.must_leave()));
        unlisted.all_players[0].speed_known = false;
        rejudge_company(&mut unlisted, &limits);
        assert!(unlisted.danger.as_ref().is_some_and(|d| d.must_leave()));

        // 3. As soon as the unarmed player closes in, moves >= 5 m/s, locks, or fires, present rules apply.
        for (label, speed, lock, fire, closing) in [
            ("closing", 0.0, false, false, true),
            ("moving", 25.0, false, false, false),
            ("locking", 0.0, true, false, false),
            ("firing", 0.0, false, true, false),
        ] {
            let mut snap = make_snap("Rookie", 42001, speed, lock, fire, closing);
            assert!(
                !company_refusals(&snap, &limits).is_empty(),
                "distance rule must refuse unarmed player when {label}"
            );
            snap.leap_out_mps = Some(4_000.0);
            rejudge_company(&mut snap, &limits);
            assert!(
                snap.danger.as_ref().is_some_and(|d| d.must_leave()),
                "group_fire must trigger for unarmed player when {label}"
            );
        }

        // 4. Explicit overlay avoid_pilots still overrides unarmed even at rest.
        let hostile_limits = SafetyLimits {
            avoid_pilots: vec!["Rookie".into()],
            ..limits.clone()
        };
        let resting_hostile = make_snap("Rookie", 42001, 0.0, false, false, false);
        assert!(!company_refusals(&resting_hostile, &hostile_limits).is_empty());
    }

    #[tokio::test]
    async fn unarmed_verification_skips_get_direction_when_strangers_force_leave_and_probes_only_unarmed() {
        let arms: Arc<crate::group_fire::Arms> = Arc::new(
            serde_json::from_str(r#"{"pilots": {}, "unarmed": ["Rookie"]}"#).unwrap(),
        );
        let limits = SafetyLimits {
            arms,
            ..SafetyLimits::default()
        };

        let abilities = json!({
            "ship_powered": true,
            "modules": [
                {
                    "name": "Leap",
                    "type_name": "Leap",
                    "online": true,
                    "module_id": 1,
                    "abilities": [{"ability": "activate_effect", "usable": true}]
                },
                {
                    "name": "Twin Leap Booster",
                    "type_name": "Twin Leap Booster",
                    "online": true,
                    "module_id": 2
                }
            ]
        });

        // Case A: Rookie (unarmed at 5 km) + R1/R2 (unknown-armed at 5.4/5.8 km) with 1,000 hull
        // left. Strangers alone force leaving under group_fire, so read_safety_snapshot must make
        // zero get_direction calls and zero verification waits.
        let mut crowd = MockClient::new();
        crowd
            .set_default("get_ship_state", json!({
                "in_space": true, "ball_id": "self", "solar_system_id": 1,
                "position": [0.0, 0.0, 0.0], "speed": 0.0
            }))
            .set_default("get_shell_status", json!({"shell_points": 0.0, "shell_cap": 100.0}))
            .set_default("get_vitals", json!({"hull_hp": 2100.0, "hull_damage": 1100.0, "capacitor": 240.0, "capacitor_capacity": 250.0}))
            .set_default("get_temperature", json!({"internal": 250.0, "external": 100.0}))
            .set_default("list_ships", json!({"ships": [
                {"ball_id": "p_rookie", "pilot_name": "Rookie", "distance": 5_000.0, "speed": null, "is_npc": false},
                {"ball_id": "p_r1", "pilot_name": "R1", "distance": 5_400.0, "speed": null, "is_npc": false},
                {"ball_id": "p_r2", "pilot_name": "R2", "distance": 5_800.0, "speed": null, "is_npc": false}
            ]}))
            .set_default("list_abilities", abilities.clone())
            .set_default("get_dock_status", json!({"docked": false}));
        let snap = read_safety_snapshot(&mut crowd, &limits).await.unwrap();
        assert!(snap.danger.as_ref().is_some_and(|d| d.must_leave()));
        assert_eq!(
            crowd.history().iter().filter(|c| c.command == "get_direction").count(),
            0,
            "crowd where strangers already force leave must make zero get_direction calls"
        );
        assert!(
            crowd.wait_calls().is_empty(),
            "crowd where strangers already force leave must not sleep to verify Rookie"
        );

        // Case B: Rookie (unarmed at 5 km) + far strangers at 45 km (do not force leave).
        // Only Rookie's ball_id may be probed with get_direction, never the far armed strangers.
        let mut far = MockClient::new();
        far.set_default("get_ship_state", json!({
            "in_space": true, "ball_id": "self", "solar_system_id": 1,
            "position": [0.0, 0.0, 0.0], "speed": 0.0
        }))
        .set_default("get_shell_status", json!({"shell_points": 0.0, "shell_cap": 100.0}))
        .set_default("get_vitals", json!({"hull_hp": 2100.0, "hull_damage": 1100.0, "capacitor": 240.0, "capacitor_capacity": 250.0}))
        .set_default("get_temperature", json!({"internal": 250.0, "external": 100.0}))
        .set_default("list_ships", json!({"ships": [
            {"ball_id": "p_rookie", "pilot_name": "Rookie", "distance": 5_000.0, "speed": null, "is_npc": false},
            {"ball_id": "p_far1", "pilot_name": "Far1", "distance": 45_000.0, "speed": null, "is_npc": false},
            {"ball_id": "p_far2", "pilot_name": "Far2", "distance": 46_000.0, "speed": null, "is_npc": false}
        ]}))
        .set_default("list_abilities", abilities)
        .set_default("get_dock_status", json!({"docked": false}))
        .set_default("get_direction", json!({"direction": [0.0, 1.0, 0.0], "centre_distance": 5_000.0}));
        let snap_far = read_safety_snapshot(&mut far, &limits).await.unwrap();
        assert!(snap_far.danger.as_ref().is_some_and(|d| !d.must_leave()));
        let dir_calls: Vec<&Value> = far
            .history()
            .iter()
            .filter(|c| c.command == "get_direction")
            .map(|c| &c.arguments)
            .collect();
        assert!(
            !dir_calls.is_empty() && dir_calls.iter().all(|c| c["ball_id"] == "p_rookie"),
            "only listed unarmed player may be probed, got: {dir_calls:?}"
        );
    }

    #[test]
    fn parked_weak_group_near_goal_in_sunlight_does_not_turn_flight_back() {
        let arms: Arc<Arms> = Arc::new(
            serde_json::from_str(
                r#"{
                    "pilots": {
                        "BeginnerA": {"Cutting Laser": 1},
                        "BeginnerB": {"Cutting Laser": 1},
                        "BeginnerC": {"Cutting Laser": 1},
                        "BeginnerD": {"Cutting Laser": 1},
                        "BeginnerE": {"Cutting Laser": 1},
                        "KillerOne": {"Cutting Laser": 4}
                    }
                }"#,
            )
            .unwrap(),
        );
        let policy = Arc::new(
            DuelPolicy::from_json_str(
                r#"{
                    "schema": "ghost.duel_policy.v1",
                    "valid_until_utc": "2099-01-01T00:00:00Z",
                    "us_hull_hp": 4900.0,
                    "ships": {
                        "StarterA": {"pilot": "BeginnerA", "loss_as_flown": 0.0},
                        "StarterB": {"pilot": "BeginnerB", "loss_as_flown": 0.0},
                        "StarterC": {"pilot": "BeginnerC", "loss_as_flown": 0.0},
                        "StarterD": {"pilot": "BeginnerD", "loss_as_flown": 0.0},
                        "StarterE": {"pilot": "BeginnerE", "loss_as_flown": 0.0},
                        "HunterShip": {"pilot": "KillerOne", "loss_as_flown": 0.85}
                    }
                }"#,
            )
            .unwrap(),
        );
        let shade = [0.0, 0.0, 0.0];
        let goal = [65_000.0, 0.0, 0.0];
        let beginners: Vec<NearbyShipSummary> = [
            ("BeginnerA", "StarterA", 2_000.0),
            ("BeginnerB", "StarterB", 5_000.0),
            ("BeginnerC", "StarterC", 8_000.0),
            ("BeginnerD", "StarterD", 11_000.0),
            ("BeginnerE", "StarterE", 17_000.0),
        ]
        .into_iter()
        .map(|(name, ship, km_m)| NearbyShipSummary {
            ball_id: format!("ball-{name}"),
            name: name.into(),
            ship_name: ship.into(),
            distance_m: km_m,
            speed_mps: 0.0,
            speed_known: true,
            position: Some([goal[0] + km_m, 0.0, 0.0]),
            ..NearbyShipSummary::default()
        })
        .collect();

        let limits = SafetyLimits {
            arms,
            duel_policy: Some(policy),
            sunlit_k: 300.0,
            ..SafetyLimits::default()
        };
        let mut snap = safe_snapshot();
        snap.in_space = true;
        snap.position = Some(goal);
        snap.hull_hp = 4_900.0;
        snap.hull_damage = 0.0;
        snap.leap_out_mps = Some(4_000.0);
        snap.external_k = 511.0;
        snap.internal_k = 350.0;
        snap.overheat_at_k = 400.0;
        snap.shell_points = 10.0;
        snap.shell_points_cap = 100.0;
        snap.heat_grace = 0.25;
        snap.all_players = beginners.clone();
        snap.nearby_players = beginners.clone();
        assert!(escape_heat_harm(&snap, limits.sunlit_k) > 0.0);
        rejudge_company(&mut snap, &limits);
        let danger = snap.danger.as_ref().expect("group_fire exposure must exist");
        assert!(!danger.must_leave(), "parked weak beginners in sun must not abort flight: {danger:?}");
        assert!(company_refusals(&snap, &limits).is_empty());
        assert!(
            danger_meanwhile_detail(&snap.all_players, &snap, &limits, 11.1).is_none(),
            "danger_meanwhile_detail must agree with group_fire for the parked weak group"
        );

        // Starting in shade (2.7 K) 65 km from the goal with 511 K sunlight outside:
        // escape_heat_harm uses thermal_model.sunlit_external_k, and Company lets the flight go on.
        let mut world = WorldState::default();
        for p in &beginners {
            world.nearby_players.push(ghost_world::safety_filter::NearbyPlayer {
                ball_id: p.ball_id.clone(),
                name: p.name.clone(),
                pos: p.position.unwrap(),
                radius_m: 100.0,
                speed_mps: p.speed_mps,
            });
        }
        let mut at_shade = snap.clone();
        at_shade.position = Some(shade);
        at_shade.external_k = 2.7;
        at_shade.thermal_model = Some(at_shade.thermal_model_for(511.0));
        assert!(escape_heat_harm(&at_shade, limits.sunlit_k) > 0.0, "shade with hot sun outside must report heat harm");
        rejudge_company(&mut at_shade, &limits);
        let company = company_in(&world, &at_shade, &limits).expect("company must exist");
        assert!(!company.danger_up_to(goal).must_leave());
        assert!(!company.danger_at(goal).must_leave());

        // When live list_ships omits speed (speed_known = false), known beginners still qualify
        // for speed verification in ExecContext::read / Session::observe.
        let mut omitted_speed = beginners[0].clone();
        omitted_speed.speed_known = false;
        assert!(may_qualify_for_parked_odds(&omitted_speed, &limits, snap.hull_hp));

        // With one locking or firing, their open-fire chance is 1.0 and preflight refuses.
        let mut locking = snap.clone();
        locking.all_players[0].targeting_me = true;
        locking.nearby_players[0].targeting_me = true;
        locking.aggressors.push(locking.all_players[0].clone());
        assert_eq!(player_open_fire_chance(&locking.all_players[0], &limits, locking.hull_hp), 1.0);
        rejudge_company(&mut locking, &limits);
        assert!(
            !matches!(evaluate_preflight(&locking, &limits), SafetyVerdict::Safe),
            "locking player must refuse preflight"
        );

        // With one known killer among them, it leaves as today.
        let mut with_killer = snap.clone();
        with_killer.all_players[4].name = "KillerOne".into();
        with_killer.all_players[4].ship_name = "HunterShip".into();
        with_killer.nearby_players[4].name = "KillerOne".into();
        with_killer.nearby_players[4].ship_name = "HunterShip".into();
        assert_eq!(player_open_fire_chance(&with_killer.all_players[4], &limits, with_killer.hull_hp), 1.0);
        rejudge_company(&mut with_killer, &limits);
        assert!(!with_killer.stronger.is_empty());
        assert!(!company_refusals(&with_killer, &limits).is_empty());

        // With a mission max_death_chance below the estimate, leaving shade toward the goal turns back.
        let mut strict_limits = limits.clone();
        strict_limits.accept_death_chance(danger.death_chance * 0.5);
        let mut strict_shade = at_shade.clone();
        rejudge_company(&mut strict_shade, &strict_limits);
        let strict_company = company_in(&world, &strict_shade, &strict_limits).expect("company must exist");
        assert!(
            strict_company.danger_at(goal).must_leave(),
            "mission max_death_chance below estimate must turn back: {:?}",
            strict_company.danger_at(goal)
        );
    }
}

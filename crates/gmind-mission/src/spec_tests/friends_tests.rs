#[cfg(test)]
mod tests {
    use crate::safety::NearbyShipSummary;
    use crate::runner::RunOptions;
    use crate::safety::{SafetyLimits, SafetySnapshot};
    use crate::step::{MissionStep, Step, parse_mission_str};
    use crate::duel::WhenAttacked;
    use ghost_world::shapes::{Vec3, add, dot, norm, normalize, scale, sub};
    use gmind_client::{GhostClient, MockClient};
    use serde_json::{Value, json};
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::time::Duration;
    use crate::friends::*;
    use crate::exec::leap_game::{Change, LeapGame, OUR_PILOT, pilot_id};
    use crate::overlay::LocalOverlay;
    use crate::safety::{certify_start_mining_live, company_refusals, read_safety_snapshot, snapshot_from_values};
    use ghost_world::safety_filter::SafetyDecision;

    /// A ship at rest in shade, and beside it a member of its tribe and a pilot of another, who could kill it together.
    fn beside_two() -> LeapGame {
        let mut game = LeapGame::new([501_505.0, 0.0, 0.0], [600_000.0, 0.0, 0.0], 0.0);
        game.rock = Some(([500_000.0, 0.0, 0.0], 325.0));
        let beside = |(name, y)| (name, [501_505.0, y, 0.0], [0.0; 3]);
        game.players = [("Mate", 2_000.0), ("Pal", -3_000.0)].map(beside).into();
        game.tribe = Some(vec!["Mate"]);
        game
    }

    fn with(overlay: &str) -> SafetyLimits {
        toml::from_str::<LocalOverlay>(overlay).unwrap().tighten_limits(SafetyLimits::default())
    }

    fn profile(name: &str, tier: &str) -> SafetyLimits {
        with(&format!("[[pilot_profiles]]\nname = \"{name}\"\ntier = \"{tier}\"\n"))
    }

    /// Who of those around counts as a danger, and who as a friend.
    async fn sorts(game: &mut LeapGame, limits: &SafetyLimits) -> [Vec<String>; 2] {
        let snap = read_safety_snapshot(game, limits).await.unwrap();
        let near: Vec<_> = snap.nearby_players.iter().map(|ship| &ship.name).collect();
        assert_eq!(near, snap.all_players.iter().map(|ship| &ship.name).collect::<Vec<_>>());
        let leaves = snap.danger.as_ref().is_some_and(|danger| danger.must_leave());
        assert_eq!(leaves, snap.all_players.len() > 1, "two could kill the ship");
        [snap.all_players, snap.friends].map(|ships| ships.into_iter().map(|ship| ship.name).collect())
    }

    #[tokio::test(start_paused = true)]
    async fn members_of_the_tribe_and_whom_the_overlay_names_are_friends() {
        for (limits, others, friends) in [
            (SafetyLimits::default(), vec!["Pal"], vec!["Mate"]),
            (profile("pal", "friend"), vec![], vec!["Mate", "Pal"]),
            // What the overlay says of a member counts first.
            (profile("Mate", "friend"), vec!["Pal"], vec!["Mate"]),
            (profile("Mate", "neutral"), vec!["Mate", "Pal"], vec![]),
            (profile("Mate", "hunter"), vec!["Mate", "Pal"], vec![]),
            (with("avoid_pilots = [\"mate\"]"), vec!["Mate", "Pal"], vec![]),
        ] {
            let sorted = sorts(&mut beside_two(), &limits).await;
            assert_eq!(sorted, [others, friends], "{:?} {:?}", limits.pilot_profiles, limits.avoid_pilots);
        }
        let mut game = beside_two();
        game.tribe = None;
        assert_eq!(sorts(&mut game, &SafetyLimits::default()).await, [vec!["Mate", "Pal"], vec![]], "an NPC tribe");
    }

    #[tokio::test(start_paused = true)]
    async fn a_list_of_the_tribe_without_the_ships_own_pilot_counts_for_nothing() {
        let limits = SafetyLimits { self_character_id: Some(OUR_PILOT), ..SafetyLimits::default() };
        let mut game = beside_two();
        for (without_us, others, friends) in [(true, vec!["Mate", "Pal"], vec![]), (false, vec!["Pal"], vec!["Mate"])] {
            game.leaves_us_out = without_us;
            assert_eq!(sorts(&mut game, &limits).await, [others, friends], "{without_us}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn before_a_pilot_drill_its_target_may_lock_the_ship_only_if_the_drill_may_be_flown_against_them() {
        // Mate is of the ship's tribe, and Pal is not. Armed attacks refuse live tribe members; unarmed rehearsals
        // only target friends or tribe members.
        for (name, unarmed, allowed) in [
            ("Mate", true, true),
            ("Pal", true, false),
            ("Mate", false, false),
            ("Pal", false, true),
        ] {
            let mut game = beside_two();
            let mut limits = SafetyLimits::default();
            read_safety_snapshot(&mut game, &limits).await.unwrap();
            (game.attackers, limits.pilot_target) = (vec![name], Some((pilot_id(name), unarmed)));
            let snap = read_safety_snapshot(&mut game, &limits).await.unwrap();
            assert_eq!(snap.aggressors.is_empty(), allowed, "{name}, unarmed {unarmed}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_friend_who_locks_or_hits_the_ship_is_none_until_the_fight_is_over() {
        let locks: Change = |game| game.attackers = vec!["Mate"];
        let hits: Change = |game| game.tell_of_hit("41 from Mate [TAG] - Cutting Laser - Hits");
        let another_hits: Change = |game| game.tell_of_hit("41 from Pal [TAG] - Cutting Laser - Hits");
        let misses: Change = |game| game.tell_of_hit("Mate [TAG] misses you completely - Cutting Laser");
        let casts: Change = |game| {
            game.tell_of_hit("41 from Mate [TAG] - Cutting Laser - Hits");
            game.landed_s = game.time_s;
        };
        for (case, attack, later_s, is_friend) in [
            ("a lock", locks, 1.0, false),
            ("a hit", hits, 59.0, false),
            ("a hit long ago", hits, 61.0, true),
            ("a hit before the last cast", casts, 1.0, true),
            ("someone else's hit", another_hits, 1.0, true),
            ("a miss", misses, 1.0, true),
        ] {
            let mut game = beside_two();
            sorts(&mut game, &SafetyLimits::default()).await;
            attack(&mut game);
            game.pass(later_s).await;
            let [others, _] = sorts(&mut game, &SafetyLimits::default()).await;
            assert_eq!(!others.contains(&"Mate".to_owned()), is_friend, "{case}: {others:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_friend_who_locks_the_ship_from_farther_than_any_weapon_reaches_stays_one() {
        for (km, is_friend) in [(99.0, false), (101.0, true)] {
            let mut game = beside_two();
            game.players = vec![("Mate", [501_505.0, km * 1_000.0, 0.0], [0.0; 3])];
            game.attackers = vec!["Mate"];
            let snap = read_safety_snapshot(&mut game, &SafetyLimits::default()).await.unwrap();
            assert_eq!(snap.all_players.is_empty(), is_friend, "{km} km");
            assert_eq!(game.signals.feed.harmless().contains("Mate"), is_friend, "{km} km");
        }
    }

    #[test]
    fn a_ship_that_only_bears_the_name_of_a_friend_is_none() {
        let limits = profile("Pal", "friend");
        let (pilot, namesake) = (json!({"pilot_name": "Pal", "pilot_id": 7}), json!({"name": "Pal"}));
        for (pilot, friends) in [(pilot, 1), (namesake, 0)] {
            let mut ship = json!({"ball_id": "s-1", "npc": false, "distance": 2_000.0});
            ship.as_object_mut().unwrap().extend(pilot.as_object().unwrap().clone());
            let none = json!({});
            let mut snap = snapshot_from_values(&none, &none, &none, &none, &json!({"ships": [ship]}), &limits);
            set_friends_apart(&mut gmind_client::MockClient::new(), &mut snap, &limits);
            assert_eq!((snap.all_players.len(), snap.friends.len()), (1 - friends, friends), "{pilot}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn the_tribe_is_asked_for_every_minute_and_only_at_rest() {
        let limits = SafetyLimits::default();
        let mut game = beside_two();
        let mut asked = vec![];
        for (velocity, attackers, later_s) in [
            ([90.0, 0.0, 0.0], vec![], 1.0),
            ([0.0; 3], vec!["Pal"], 1.0),
            ([0.0; 3], vec![], 55.0),
            ([0.0; 3], vec![], 10.0),
            ([0.0; 3], vec![], 0.0),
        ] {
            (game.velocity, game.attackers) = (velocity, attackers);
            read_safety_snapshot(&mut game, &limits).await.unwrap();
            asked.push(game.calls.get("list_tribe_members").copied().unwrap_or_default());
            game.velocity = [0.0; 3];
            game.pass(later_s).await;
        }
        assert_eq!(asked, [0, 0, 1, 1, 2]);
    }

    #[tokio::test(start_paused = true)]
    async fn the_mining_beam_spares_a_friend() {
        let mut game = beside_two();
        let limits = profile("Pal", "friend");
        let snap = read_safety_snapshot(&mut game, &limits).await.unwrap();
        assert_eq!((snap.all_players.len(), snap.friends.len()), (0, 2));
        // Mate is on the line to the first, 2 km off.
        for (aim_y, is_free) in [(2_500.0, false), (-1_000.0, true)] {
            let aim = Some([501_505.0, aim_y, 0.0]);
            let verdict = certify_start_mining_live(&mut game, &snap, "ore", aim, &[]).await;
            assert_eq!(matches!(verdict, SafetyDecision::Allow { .. }), is_free, "{verdict:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_in_a_duel_leaves_when_the_others_in_view_could_kill_it() {
        // Two of them could, and one alone could not. Without the charge for a Leap away, distance decides.
        for (others, could_kill) in [(&[][..], false), (&["Pal"], false), (&["Pal", "Third"], true)] {
            for (charge_mj, leaves) in [(250.0, could_kill), (1.0, !others.is_empty())] {
                let mut game = beside_two();
                (game.tribe, game.capacitor_mj, game.attackers) = (None, charge_mj, vec!["Mate"]);
                game.players.truncate(1);
                game.players.extend(others.iter().map(|name| (*name, [501_505.0, -3_000.0, 0.0], [0.0; 3])));
                let limits = SafetyLimits::default();
                let mut snap = read_safety_snapshot(&mut game, &limits).await.unwrap();
                let rest = snap.without_opponent("Mate", &limits);
                let why = company_refusals(&rest, &limits).join("; ");
                assert_eq!((!why.is_empty(), why.contains("Mate")), (leaves, false), "{others:?}, {charge_mj} MJ: {why}");
                assert_eq!((snap.aggressors.len(), rest.aggressors.len()), (1, 0));
                snap.strand();
                assert_eq!(snap.without_opponent("Mate", &limits).danger, None);
            }
        }
    }

    #[test]
    fn harmless_tribe_graze_absorbs_minor_tribe_hit_and_escalates_on_sustained_damage_or_stranger() {
        let limits = SafetyLimits::default();
        let mut snap = crate::safety::snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self", "position": [0.0, 0.0, 0.0]}),
            &json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
            &json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 5_677.0, "hull_damage": 93.0}),
            &json!({"ships": []}),
            &limits,
        );
        let tribe_ship = NearbyShipSummary {
            ball_id: "tribe-1".into(),
            name: "TribeMate".into(),
            ship_name: "MateHull".into(),
            type_name: "Assembly".into(),
            npc: false,
            empty_hull: false,
            distance_m: 2_600.0,
            speed_mps: 20.0,
            speed_known: true,
            closing: false,
            attacking_me: true,
            targeting_me: true,
            pilot_id: Some(42),
            friend: true,
            tribe_member: true,
            attacks_from_afar: false,
            position: None,
            target_shield: None,
        };
        snap.aggressors.push(tribe_ship.clone());
        snap.all_players.push(tribe_ship);

        // 93 / 5,677 HP = 1.6% hull loss by a live tribe member -> harmless graze.
        let graze = harmless_tribe_graze(&snap, 0.0, &limits).expect("minor tribe graze must be tolerated");
        assert_eq!(graze.pilot, "TribeMate");
        assert!((graze.hull_loss_hp - 93.0).abs() < 0.1);

        // Sustained tribe fire crossing 5% cumulative hull loss (350 / 5,677 = 6.2%) -> escalates.
        let mut heavy = snap.clone();
        heavy.hull_damage = 350.0;
        assert!(harmless_tribe_graze(&heavy, 0.0, &limits).is_none());

        // Low remaining hull (< 70%) -> escalates even on small new hit.
        let mut battered = snap.clone();
        battered.hull_damage = 1_800.0;
        assert!(harmless_tribe_graze(&battered, 1_750.0, &limits).is_none());

        // Moving stranger in view alongside the hit -> fails closed and escalates.
        let mut with_moving_stranger = snap.clone();
        with_moving_stranger.all_players.push(NearbyShipSummary {
            ball_id: "stranger-1".into(),
            name: "Stranger".into(),
            ship_name: "Hostile".into(),
            type_name: "Assembly".into(),
            npc: false,
            empty_hull: false,
            distance_m: 20_000.0,
            speed_mps: 50.0,
            speed_known: true,
            closing: false,
            attacking_me: false,
            targeting_me: false,
            pilot_id: Some(99),
            friend: false,
            tribe_member: false,
            attacks_from_afar: false,
            position: None,
            target_shield: None,
        });
        assert!(harmless_tribe_graze(&with_moving_stranger, 0.0, &limits).is_none());

        // Real-log scenario: two peaceful shielded stationary strangers at 24.4 km and 33.1 km
        // (speed omitted by list_ships, neither attacking nor locking) with low group_fire danger
        // (0.46% death chance) do NOT disqualify a proven minor live-tribe graze.
        let shielded_stranger = |id: &str, name: &str, dist_m: f64, pid: u64| NearbyShipSummary {
            ball_id: id.into(),
            name: name.into(),
            ship_name: "Hull".into(),
            type_name: "Assembly".into(),
            npc: false,
            empty_hull: false,
            distance_m: dist_m,
            speed_mps: 0.0,
            speed_known: false,
            closing: false,
            attacking_me: false,
            targeting_me: false,
            pilot_id: Some(pid),
            friend: false,
            tribe_member: false,
            attacks_from_afar: false,
            position: None,
            target_shield: Some(crate::shields::TargetShieldReading {
                state: crate::shields::ShieldState::Raised,
                age_s: Some(4.9),
                read_ms: Some(1_000),
                power_until_ms: Some(1_000 + 100_000_000),
                power_left_s: Some(100_000.0),
            }),
        };
        let mut with_peaceful_strangers = snap.clone();
        with_peaceful_strangers
            .all_players
            .push(shielded_stranger("stranger-a", "QuietA", 33_153.0, 101));
        with_peaceful_strangers
            .all_players
            .push(shielded_stranger("stranger-b", "QuietB", 24_404.0, 102));
        with_peaceful_strangers.danger = Some(crate::group_fire::Exposure {
            death_chance: 0.00462,
            max_death_chance: 0.15,
            explicit_max_death_chance: false,
            heat_death_chance: 0.0,
            has_active_threat: true,
            damage_at_escape: 2_110.8,
            hull_left: 5_584.0,
            seconds_to_safety: 11.3,
            held_s: 0.0,
            leap_out_mps: 2_461.5,
            attackers: vec![],
        });
        assert!(
            harmless_tribe_graze(&with_peaceful_strangers, 0.0, &limits).is_some(),
            "peaceful shielded strangers at 24.4 km and 33.1 km must not disqualify a proven tribe graze"
        );

        // If an unshielded stranger is in view and group_fire says danger >= 5% (or must_leave),
        // the graze MUST fail closed and escalate.
        let mut with_dangerous_stranger = with_peaceful_strangers.clone();
        with_dangerous_stranger.all_players[1].target_shield = None;
        with_dangerous_stranger.danger.as_mut().unwrap().death_chance = 0.20;
        assert!(
            harmless_tribe_graze(&with_dangerous_stranger, 0.0, &limits).is_none(),
            "dangerous stranger estimate must still trigger escape"
        );

        // If an unshielded stranger is in view and no danger estimate is available, fail closed.
        let mut unestimated_stranger = with_peaceful_strangers;
        unestimated_stranger.all_players[1].target_shield = None;
        unestimated_stranger.danger = None;
        assert!(
            harmless_tribe_graze(&unestimated_stranger, 0.0, &limits).is_none(),
            "unshielded stranger without a danger estimate must fail closed"
        );

        // Peaceful tribe member in snap.friends with empty aggressors and +2% hull damage
        // (e.g. unseen sniper outside list_ships or unjudged raider) MUST fail closed (None).
        let mut peaceful_friend_snap = crate::safety::snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self", "position": [0.0, 0.0, 0.0]}),
            &json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
            &json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 5_677.0, "hull_damage": 113.0}),
            &json!({"ships": []}),
            &limits,
        );
        peaceful_friend_snap.friends.push(NearbyShipSummary {
            ball_id: "tribe-peaceful".into(),
            name: "PeacefulMate".into(),
            ship_name: "MateHull".into(),
            type_name: "Assembly".into(),
            npc: false,
            empty_hull: false,
            distance_m: 1_500.0,
            speed_mps: 0.0,
            speed_known: true,
            closing: false,
            attacking_me: false,
            targeting_me: false,
            pilot_id: Some(42),
            friend: true,
            tribe_member: true,
            attacks_from_afar: false,
            position: None,
            target_shield: None,
        });
        assert!(
            harmless_tribe_graze(&peaceful_friend_snap, 0.0, &limits).is_none(),
            "peaceful friend in snap.friends with empty aggressors must never mask an unseen shooter"
        );
    }

    #[tokio::test]
    async fn unlocked_tribe_cutting_laser_hit_with_peaceful_strangers_and_unclear_shooter_fail_closed() {
        use gmind_spec::daemon_core::EventSignals;
        use crate::exec::gate::check_step_snapshot;

        // Mirrors the live 7:58 PM EST log: unlocked Cutting Laser hits from a tribe mate at
        // 2.6 km (93 / 5,677 HP) with two peaceful stationary shielded strangers at 24.4 km and
        // 33.1 km (list_ships omits speed, attacking_me=false, targeting_me=false).
        let mut game = LeapGame::new([0.0; 3], [1.0, 0.0, 0.0], 0.0);
        game.ship.hull_damage = 93.0;
        game.tribe = Some(vec!["Mate"]);
        game.players = vec![
            ("Mate", [2_618.0, 0.0, 0.0], [0.0; 3]),
            ("QuietA", [33_153.0, 0.0, 0.0], [0.0; 3]),
            ("QuietB", [24_404.0, 0.0, 0.0], [0.0; 3]),
        ];
        game.tell_of_hit("30 from Mate [Assembly][TAG](Assembly) - Cutting Laser - Hits");
        game.tell_of_hit("32 from Mate [Assembly][TAG](Assembly) - Cutting Laser - Hits");
        let limits = SafetyLimits::default();
        let mut snap = read_safety_snapshot(&mut game, &limits).await.unwrap();
        snap.hull_hp = 5_677.0;
        snap.hull_damage = 93.0;
        // Mark the two distant strangers shielded and stationary, as observed in live shield feed.
        for p in &mut snap.all_players {
            if !p.tribe_member {
                p.speed_known = false;
                p.target_shield = Some(crate::shields::TargetShieldReading {
                    state: crate::shields::ShieldState::Raised,
                    age_s: Some(4.9),
                    read_ms: Some(1_000),
                    power_until_ms: Some(1_000 + 100_000_000),
                    power_left_s: Some(100_000.0),
                });
            }
        }
        snap.danger = Some(crate::group_fire::Exposure {
            death_chance: 0.00462,
            max_death_chance: 0.15,
            explicit_max_death_chance: false,
            heat_death_chance: 0.0,
            has_active_threat: true,
            damage_at_escape: 2_110.8,
            hull_left: 5_584.0,
            seconds_to_safety: 11.3,
            held_s: 0.0,
            leap_out_mps: 2_461.5,
            attackers: vec![],
        });
        assert_eq!(
            snap.aggressors.iter().map(|a| a.name.as_str()).collect::<Vec<_>>(),
            vec!["Mate"],
            "unlocked Cutting Laser game_message must populate Mate in snap.aggressors"
        );
        let signals = std::sync::Arc::new(EventSignals::default());
        signals.ingest(
            &json!({"event": "game_message", "payload": {"kind": "combat", "text": "30 from Mate [Assembly][TAG](Assembly) - Cutting Laser - Hits"}}),
            None,
        );
        let options = gmind_spec::run_options::RunOptions {
            signals: Some(std::sync::Arc::clone(&signals)),
            limits: limits.clone(),
            ..gmind_spec::run_options::RunOptions::default()
        };
        assert!(
            check_step_snapshot(&mut game, &snap, 0.0, &limits, &options).is_ok(),
            "unlocked tribe Cutting Laser graze with peaceful shielded strangers must not abort"
        );
        assert!(!signals.tells_of_hit());

        // An unclear shooter ("Some object") alongside the tribe mate MUST fail closed.
        game.tell_of_hit("31 from Some object - Hits");
        assert!(
            check_step_snapshot(&mut game, &snap, 0.0, &limits, &options).is_err(),
            "unclear shooter ('Some object') must count as a stranger and abort"
        );
    }
}

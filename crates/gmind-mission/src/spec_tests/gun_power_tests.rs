#[cfg(test)]
mod tests {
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
    use crate::exec::gun_power::*;
    use crate::exec::ExecContext;
    use crate::exec::leap_game::{Changes, LeapGame};
    use crate::overlay::LocalOverlay;

    /// When the gun was online and offline after a step had waited for a minute with the gun off, while Raider was
    /// 22 km away from 10 s to 20 s on, and how the wait ended.
    async fn step_waits(rule: WhenAttacked) -> (f64, f64, bool) {
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.fit_railgun("fire_weapon");
        game.gun.as_mut().unwrap().online_s = f64::INFINITY;
        let visit: Changes = vec![
            (10.0, |game| game.players = vec![("Raider", [500_000.0, 0.0, 22_000.0], [0.0; 3])]),
            (20.0, |game| game.players.clear()),
        ];
        game.later = visit;
        let overlay = Arc::new(LocalOverlay { when_attacked: rule, ..LocalOverlay::default() });
        let options = RunOptions { overlay, signals: Some(Arc::clone(&game.signals)), ..RunOptions::default() };
        let mut ctx = ExecContext::new(game.hull_damage(), &options);
        let ended = ctx.watch(&mut game, &[], Duration::from_secs(60), "waiting").await;
        let gun = game.gun.as_ref().unwrap();
        (gun.online_s, gun.offline_s, ended.is_ok())
    }

    #[tokio::test(start_paused = true)]
    async fn a_step_switches_the_gun_on_while_a_player_could_attack_and_off_after_the_calm() {
        // Off 30 s after the last look that saw Raider, and 0.2 s later in the game.
        let (online_s, offline_s, is_over) = step_waits(WhenAttacked::Defend).await;
        assert!(is_over && (10.0..15.0).contains(&online_s) && (48.0..53.0).contains(&offline_s), "{online_s} {offline_s}");
        let (online_s, _, is_over) = step_waits(WhenAttacked::Leave).await;
        assert!(is_over && online_s.is_infinite(), "{online_s}");
    }

    async fn apply_switch(game: &mut LeapGame, options: &RunOptions, duty: Duty) -> Option<GunSwitch> {
        let snap = crate::safety::read_safety_snapshot(game, &options.limits).await.unwrap();
        let switch = gun_switch(game, &snap, options, Some(duty)).await?;
        for module_id in &switch.module_ids {
            game.call("set_module_online", json!({"module_id": module_id, "online": switch.online})).await.unwrap();
        }
        options.gun_power.note(&switch.module_ids, switch.online);
        Some(switch)
    }

    #[tokio::test(start_paused = true)]
    async fn a_player_or_drill_right_after_rest_or_calm_switches_guns_on_without_waiting_recheck() {
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.fit_railgun("fire_weapon");
        game.gun.as_mut().unwrap().online_s = 0.0;
        let overlay = Arc::new(LocalOverlay { when_attacked: WhenAttacked::Defend, ..LocalOverlay::default() });
        let options = RunOptions { overlay, signals: Some(Arc::clone(&game.signals)), ..RunOptions::default() };
        let resting = Duty { rests: true, ..Duty::default() };

        // 1. After REST switches the gun off, a player arriving 1 s later switches it back on at once.
        assert_eq!(apply_switch(&mut game, &options, resting).await, None);
        tokio::time::advance(REST).await;
        let off = apply_switch(&mut game, &options, resting).await.expect("rest switches gun off");
        assert!(!off.online);

        tokio::time::advance(Duration::from_secs(1)).await;
        game.players = vec![("Raider", [500_000.0, 0.0, 22_000.0], [0.0; 3])];
        let on = apply_switch(&mut game, &options, resting).await.expect("threat right after rest switches gun on");
        assert!(on.online);

        // Repeated Plan::On checks within RECHECK stay throttled.
        tokio::time::advance(Duration::from_secs(1)).await;
        assert_eq!(apply_switch(&mut game, &options, resting).await, None);

        // 2. After CALM switches the gun off, a player arriving 1 s later switches it back on at once.
        game.players.clear();
        tokio::time::advance(CALM).await;
        let off = apply_switch(&mut game, &options, resting).await.expect("calm switches gun off");
        assert!(!off.online);

        tokio::time::advance(Duration::from_secs(1)).await;
        game.players = vec![("Raider", [500_000.0, 0.0, 22_000.0], [0.0; 3])];
        let on = apply_switch(&mut game, &options, resting).await.expect("threat right after calm switches gun on");
        assert!(on.online);

        // 3. After REST switches the gun off again, a drill starting 1 s later switches it on at once.
        game.players.clear();
        tokio::time::advance(CALM).await;
        assert!(apply_switch(&mut game, &options, resting).await.is_some_and(|s| !s.online));
        tokio::time::advance(Duration::from_secs(1)).await;
        let on = apply_switch(&mut game, &options, Duty { drills: true, ..Duty::default() })
            .await
            .expect("drill right after calm switches gun on");
        assert!(on.online);
    }

    #[tokio::test(start_paused = true)]
    async fn both_railguns_toggle_automatically_for_feral_or_fightable_player_and_respect_powergrid() {
        use crate::duel::{DUEL_POLICY_SCHEMA, DuelPolicy};
        use crate::exec::gun_game::Gun;
        use crate::exec::leap_game::{RAILGUN_ID, SECOND_RAILGUN_ID};
        use crate::safety::SafetyLimits;

        // 1. Both Railguns start off at rest. A Frail Mycena in view (no lock, no shot) switches BOTH on by module_id,
        // even under when_attacked = Leave, and both go off again after CALM once it leaves. Peaceful Silphids stay off.
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.fit_railgun("fire_weapon");
        game.gun.as_mut().unwrap().online_s = f64::INFINITY;
        game.second_gun = Some(Gun { id: SECOND_RAILGUN_ID, online_s: f64::INFINITY, loaded: 20, ..Gun::default() });
        let options = RunOptions { signals: Some(Arc::clone(&game.signals)), ..RunOptions::default() };
        let resting = Duty { rests: true, ..Duty::default() };

        // Peaceful Silphid alone does not switch guns on.
        game.raiders = vec![("Silphid Drone", [500_000.0, 0.0, 20_000.0], [0.0; 3])];
        assert_eq!(apply_switch(&mut game, &options, resting).await, None);

        // Frail Mycena in view (no lock or shot) brings BOTH Railguns online by module_id.
        game.raiders = vec![("Frail Mycena", [500_000.0, 0.0, 35_000.0], [0.0; 3])];
        let on = apply_switch(&mut game, &options, resting).await.expect("feral in view arms both Railguns");
        assert!(on.online);
        assert_eq!(on.module_ids, vec![json!(RAILGUN_ID), json!(SECOND_RAILGUN_ID)]);
        assert!(on.why.contains("Frail Mycena"), "{}", on.why);

        // Once the feral is gone and CALM elapses, both go back offline by module_id.
        game.raiders.clear();
        tokio::time::advance(CALM).await;
        let off = apply_switch(&mut game, &options, resting).await.expect("calm turns both Railguns off");
        assert!(!off.online);
        assert_eq!(off.module_ids, vec![json!(RAILGUN_ID), json!(SECOND_RAILGUN_ID)]);

        // 2. Powergrid cap: with only 3.0 MW available, only one 2.61 MW Railgun comes on so the breaker does not trip.
        tokio::time::advance(Duration::from_secs(1)).await;
        game.generator_mw = 3.0;
        game.raiders = vec![("Frail Mycena", [500_000.0, 0.0, 35_000.0], [0.0; 3])];
        let partial = apply_switch(&mut game, &options, resting).await.expect("one gun fits in 3.0 MW");
        assert!(partial.online);
        assert_eq!(partial.module_ids, vec![json!(RAILGUN_ID)]);

        // 3. A distant fightable player (60 km, outside danger/nearby_players) arms both Railguns when duel_policy has
        // a passing opening for them, and disarms after CALM once gone.
        game.generator_mw = 20.0;
        game.raiders.clear();
        tokio::time::advance(CALM).await;
        let _ = apply_switch(&mut game, &options, resting).await;
        tokio::time::advance(Duration::from_secs(1)).await;
        let policy_json = json!({
            "schema": DUEL_POLICY_SCHEMA,
            "valid_until_utc": "unix:9999999999",
            "us_hull_hp": 2100.0,
            "gate": {"min_p10_win": 0.90, "max_p90_lose": 0.05},
            "strategies": {"rush": ["otherwise: keep 4 km, circle"]},
            "openings": {
                "RivalShip": {
                    "pilot": "TargetPilot",
                    "opens": [{"max_range_m": 100000.0, "ways": [{"way": "rush", "kills": [0.95, 0.96], "dies": [0.01, 0.02], "retreat_hp_frac": 0.5}]}]
                }
            },
            "default_unknown": {"range_policy": []},
            "pilots": {}
        })
        .to_string();
        let policy = Arc::new(DuelPolicy::from_json_str(&policy_json).unwrap());
        let opts_fight = RunOptions {
            limits: SafetyLimits { duel_policy: Some(policy), ..SafetyLimits::default() },
            signals: Some(Arc::clone(&game.signals)),
            ..RunOptions::default()
        };
        game.players = vec![("TargetPilot", [500_000.0, 0.0, 60_000.0], [0.0; 3])];
        game.called.push(("TargetPilot", "RivalShip"));
        let on_player = apply_switch(&mut game, &opts_fight, resting)
            .await
            .expect("fightable player at 60 km arms both Railguns");
        assert!(on_player.online);
        assert_eq!(on_player.module_ids, vec![json!(RAILGUN_ID), json!(SECOND_RAILGUN_ID)]);
        assert!(on_player.why.contains("could fight"), "{}", on_player.why);
    }

    #[tokio::test(start_paused = true)]
    async fn fightable_player_exclusions_defend_gate_and_duty_guards_behave_as_configured() {
        use crate::duel::{DUEL_POLICY_SCHEMA, DuelPolicy};
        use crate::group_fire::Stronger;
        use crate::safety::{NearbyShipSummary, SafetyLimits};

        let policy_json = json!({
            "schema": DUEL_POLICY_SCHEMA,
            "valid_until_utc": "unix:9999999999",
            "us_hull_hp": 2100.0,
            "gate": {"min_p10_win": 0.90, "max_p90_lose": 0.05},
            "strategies": {"rush": ["otherwise: keep 4 km, circle"]},
            "openings": {
                "RivalShip": {
                    "pilot": "TargetPilot",
                    "opens": [{"max_range_m": 100000.0, "ways": [{"way": "rush", "kills": [0.95, 0.96], "dies": [0.01, 0.02], "retreat_hp_frac": 0.5}]}]
                }
            },
            "default_unknown": {"range_policy": []},
            "pilots": {
                "DefendFoe": {
                    "win_p10": 0.95,
                    "lose_p90": 0.02,
                    "retreat_hp_frac": 0.4,
                    "range_policy": [
                        {"max_range_m": 40000.0, "action": "hold_fire", "lose_p90": 0.02, "leave_lose_p90": 0.15},
                        {"max_range_m": 100000.0, "action": "leave", "lose_p90": 0.50, "leave_lose_p90": 0.01}
                    ]
                }
            }
        })
        .to_string();
        let policy = Arc::new(DuelPolicy::from_json_str(&policy_json).unwrap());

        let mut snap_game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        let empty_snap_base = crate::safety::read_safety_snapshot(&mut snap_game, &SafetyLimits::default()).await.unwrap();
        let base_ship = NearbyShipSummary {
            ball_id: "b1".to_owned(),
            name: "TargetPilot".to_owned(),
            ship_name: "RivalShip".to_owned(),
            pilot_id: Some(777),
            type_name: "Ship".to_owned(),
            distance_m: 60_000.0,
            ..NearbyShipSummary::default()
        };
        let base_snap = SafetySnapshot {
            hull_hp: 2100.0,
            hull_damage: 0.0,
            all_players: vec![base_ship.clone()],
            ..empty_snap_base.clone()
        };
        let base_opts = |rule| RunOptions {
            overlay: Arc::new(LocalOverlay { when_attacked: rule, ..LocalOverlay::default() }),
            limits: SafetyLimits { duel_policy: Some(Arc::clone(&policy)), ..SafetyLimits::default() },
            ..RunOptions::default()
        };

        // 1. Baseline opening passes, but hull_frac <= retreat_hp_frac (0.5) refuses to arm.
        assert!(fightable_player(&base_snap, &base_opts(WhenAttacked::Leave), None).is_some());
        let damaged = SafetySnapshot { hull_damage: 1100.0, ..base_snap.clone() };
        assert!(fightable_player(&damaged, &base_opts(WhenAttacked::Leave), None).is_none());

        // 2. Exclusions: friend, empty_hull, never_attack, stronger, spar partner, avoid_pilots.
        let mut friend_snap = base_snap.clone();
        friend_snap.all_players[0].friend = true;
        assert!(fightable_player(&friend_snap, &base_opts(WhenAttacked::Fight), None).is_none());

        let mut empty_snap = base_snap.clone();
        empty_snap.all_players[0].empty_hull = true;
        assert!(fightable_player(&empty_snap, &base_opts(WhenAttacked::Fight), None).is_none());

        let mut never_opts = base_opts(WhenAttacked::Fight);
        never_opts.overlay = Arc::new(LocalOverlay {
            when_attacked: WhenAttacked::Fight,
            never_attack: Some(vec![777]),
            ..LocalOverlay::default()
        });
        assert!(fightable_player(&base_snap, &never_opts, None).is_none());

        let mut stronger_snap = base_snap.clone();
        stronger_snap.stronger.push(Stronger {
            ball_id: "b1".to_owned(),
            name: "TargetPilot".to_owned(),
            distance_m: 60_000.0,
            loss: 0.5,
        });
        assert!(fightable_player(&stronger_snap, &base_opts(WhenAttacked::Fight), None).is_none());

        let mut partner_opts = base_opts(WhenAttacked::Fight);
        partner_opts.limits.spars_with = Some("b1".to_owned());
        assert!(fightable_player(&base_snap, &partner_opts, None).is_none());

        let mut avoid_opts = base_opts(WhenAttacked::Fight);
        avoid_opts.limits.avoid_pilots = vec!["targetpilot".to_owned()];
        assert!(fightable_player(&base_snap, &avoid_opts, None).is_none());

        // 3. WhenAttacked::Defend uses evaluate_duel_gate: passes at 30 km, fails at 80 km.
        let defend_ship = NearbyShipSummary {
            ball_id: "b2".to_owned(),
            name: "DefendFoe".to_owned(),
            ship_name: "OtherShip".to_owned(),
            pilot_id: Some(888),
            type_name: "Ship".to_owned(),
            distance_m: 30_000.0,
            ..NearbyShipSummary::default()
        };
        let near_defend = SafetySnapshot {
            hull_hp: 2100.0,
            all_players: vec![defend_ship.clone()],
            ..empty_snap_base.clone()
        };
        let far_defend = SafetySnapshot {
            hull_hp: 2100.0,
            all_players: vec![NearbyShipSummary { distance_m: 80_000.0, ..defend_ship }],
            ..empty_snap_base.clone()
        };
        assert!(fightable_player(&near_defend, &base_opts(WhenAttacked::Defend), None).is_some());
        assert!(fightable_player(&far_defend, &base_opts(WhenAttacked::Defend), None).is_none());

        // 4. duty.no_gun_on and duty.skip_pilot suppress feral and fightable_player arming.
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.fit_railgun("fire_weapon");
        game.gun.as_mut().unwrap().online_s = f64::INFINITY;
        game.raiders = vec![("Frail Mycena", [500_000.0, 0.0, 35_000.0], [0.0; 3])];
        let opts = RunOptions { signals: Some(Arc::clone(&game.signals)), ..RunOptions::default() };
        assert_eq!(apply_switch(&mut game, &opts, Duty { no_gun_on: true, ..Duty::default() }).await, None);

        // skip_pilot skips the targeted pilot in fightable_player.
        assert!(fightable_player(&base_snap, &base_opts(WhenAttacked::Leave), Some(777)).is_none());

        // 5. Out-of-reach targets (beyond weapon_reach_m, e.g. 589.9 km) do not arm guns under Fight or for ferals,
        // and guns previously armed go back off after CALM once the target moves out of reach.
        let mut far_player_snap = base_snap.clone();
        far_player_snap.all_players[0].distance_m = 589_900.0;
        assert!(fightable_player(&far_player_snap, &base_opts(WhenAttacked::Fight), None).is_none());
        let mut far_feral_snap = empty_snap_base.clone();
        far_feral_snap.npcs.push(NearbyShipSummary {
            ball_id: "npc-far".to_owned(),
            type_name: "Frail Mycena".to_owned(),
            npc: true,
            distance_m: 500_000.0,
            ..NearbyShipSummary::default()
        });
        assert!(feral(&far_feral_snap, &base_opts(WhenAttacked::Fight)).is_none());

        let mut reach_game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        reach_game.fit_railgun("fire_weapon");
        reach_game.gun.as_mut().unwrap().online_s = f64::INFINITY;
        let fight_opts = RunOptions {
            overlay: Arc::new(LocalOverlay { when_attacked: WhenAttacked::Fight, ..LocalOverlay::default() }),
            signals: Some(Arc::clone(&reach_game.signals)),
            ..RunOptions::default()
        };
        let resting = Duty { rests: true, ..Duty::default() };
        reach_game.players = vec![("TargetPilot", [500_000.0, 0.0, 40_000.0], [0.0; 3])];
        assert!(apply_switch(&mut reach_game, &fight_opts, resting).await.is_some_and(|s| s.online));
        // Target moves to 589.9 km (out of reach): after CALM, gun goes back off.
        reach_game.players = vec![("TargetPilot", [500_000.0, 0.0, 589_900.0], [0.0; 3])];
        tokio::time::advance(CALM).await;
        assert!(apply_switch(&mut reach_game, &fight_opts, resting).await.is_some_and(|s| !s.online));
    }

    #[tokio::test(start_paused = true)]
    async fn shielded_ship_disarms_immediately_suppresses_arming_and_rearms_when_lowered() {
        use crate::exec::gun_game::Gun;
        use crate::exec::leap_game::{RAILGUN_ID, SECOND_RAILGUN_ID};

        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.fit_railgun("fire_weapon");
        game.gun.as_mut().unwrap().online_s = 0.0;
        game.second_gun = Some(Gun { id: SECOND_RAILGUN_ID, online_s: 0.0, loaded: 20, ..Gun::default() });
        game.raiders = vec![("Frail Mycena", [500_000.0, 0.0, 35_000.0], [0.0; 3])];
        let overlay = Arc::new(LocalOverlay { when_attacked: WhenAttacked::Fight, ..LocalOverlay::default() });
        let options = RunOptions { overlay, signals: Some(Arc::clone(&game.signals)), ..RunOptions::default() };
        let shielded = Duty { rests: true, shielded: true, from_daemon: true, ..Duty::default() };

        // 1. Both online Railguns go off immediately (no 30 s wait) behind a raised shield, even with a feral in view.
        let off = apply_switch(&mut game, &options, shielded).await.expect("shielded ship disarms immediately");
        assert!(!off.online);
        assert_eq!(off.module_ids, vec![json!(RAILGUN_ID), json!(SECOND_RAILGUN_ID)]);
        assert_eq!(off.why, "the Displacement Shield is raised");

        // 2. After RECHECK, one list_modules confirms 0 online guns; subsequent shielded ticks skip list_modules until IDLE_RECHECK.
        tokio::time::advance(RECHECK).await;
        let before_confirm = game.calls.get("list_modules").copied().unwrap_or(0);
        assert_eq!(apply_switch(&mut game, &options, shielded).await, None);
        let after_confirm = game.calls.get("list_modules").copied().unwrap_or(0);
        assert_eq!(after_confirm, before_confirm + 1, "expected single confirmation list_modules");

        tokio::time::advance(IDLE_RECHECK - Duration::from_secs(5)).await;
        assert_eq!(apply_switch(&mut game, &options, shielded).await, None);
        assert_eq!(
            game.calls.get("list_modules").copied().unwrap_or(0),
            after_confirm,
            "confirmed-off shielded ticks must not poll list_modules before IDLE_RECHECK"
        );

        // 3. The moment the shield drops, both Railguns re-arm immediately without waiting RECHECK.
        tokio::time::advance(Duration::from_secs(1)).await;
        let unshielded = Duty { rests: true, shielded: false, from_daemon: true, ..Duty::default() };
        let on = apply_switch(&mut game, &options, unshielded).await.expect("unshielded ship re-arms at once");
        assert!(on.online);
        assert_eq!(on.module_ids, vec![json!(RAILGUN_ID), json!(SECOND_RAILGUN_ID)]);

        // 4. Shielded with a queued drill suppresses arming without immediately flapping, and still disarms after REST.
        tokio::time::advance(RECHECK).await;
        let shielded_drill = Duty { rests: true, drills: true, shielded: true, from_daemon: true, ..Duty::default() };
        assert_eq!(apply_switch(&mut game, &options, shielded_drill).await, None);
        tokio::time::advance(REST).await;
        let off_later = apply_switch(&mut game, &options, shielded_drill)
            .await
            .expect("held shield with queued drill still disarms after REST");
        assert!(!off_later.online);
        assert_eq!(off_later.why, "the Displacement Shield is raised");
    }

    #[tokio::test(start_paused = true)]
    async fn cloaked_ship_skips_gun_switches_until_uncloaked() {
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.fit_railgun("fire_weapon");
        game.gun.as_mut().unwrap().online_s = f64::INFINITY;
        game.raiders = vec![("Frail Mycena", [500_000.0, 0.0, 35_000.0], [0.0; 3])];
        let options = RunOptions { signals: Some(Arc::clone(&game.signals)), ..RunOptions::default() };

        // While cloaked, arming is skipped and no module RPC is issued.
        let cloaked = Duty { rests: true, cloaked: true, from_daemon: true, ..Duty::default() };
        assert_eq!(apply_switch(&mut game, &options, cloaked).await, None);
        assert_eq!(game.calls.get("set_module_online"), None);

        // Once uncloaked, arming runs immediately.
        let uncloaked = Duty { rests: true, cloaked: false, from_daemon: true, ..Duty::default() };
        let on = apply_switch(&mut game, &options, uncloaked).await.expect("uncloaked ship arms immediately");
        assert!(on.online);
    }

    #[tokio::test(start_paused = true)]
    async fn step_watch_disarms_preexisting_online_guns_after_rest_unless_drilling_and_daemon_retries_blocked_arm() {
        use crate::exec::gun_game::Gun;
        use crate::exec::leap_game::{RAILGUN_ID, SECOND_RAILGUN_ID};
        use crate::exec::gate::GuardedClient;

        // 1. Pre-existing online Railguns go off after REST (30 s) during a calm non-drill step watch.
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.fit_railgun("fire_weapon");
        game.gun.as_mut().unwrap().online_s = 0.0;
        game.second_gun = Some(Gun { id: SECOND_RAILGUN_ID, online_s: 0.0, loaded: 20, ..Gun::default() });
        let options = RunOptions { signals: Some(Arc::clone(&game.signals)), ..RunOptions::default() };
        let mut ctx = ExecContext::new(game.hull_damage(), &options);
        ctx.watch(&mut game, &[], Duration::from_secs(45), "transiting").await.unwrap();
        for gun in [&game.gun, &game.second_gun] {
            let offline_s = gun.as_ref().unwrap().offline_s;
            assert!((29.0..40.0).contains(&offline_s), "pre-existing gun did not go off after REST: {offline_s:.1} s");
        }

        // 2. With ctx.drills = true, guns stay online across a 45 s watch.
        let mut drill_game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        drill_game.fit_railgun("fire_weapon");
        drill_game.gun.as_mut().unwrap().online_s = 0.0;
        let drill_opts = RunOptions { signals: Some(Arc::clone(&drill_game.signals)), ..RunOptions::default() };
        let mut drill_ctx = ExecContext::new(drill_game.hull_damage(), &drill_opts);
        drill_ctx.drills = true;
        drill_ctx.watch(&mut drill_game, &[], Duration::from_secs(45), "drilling").await.unwrap();
        assert!(drill_game.gun.as_ref().unwrap().offline_s.is_infinite(), "drilling step must not disarm guns");

        // 3. If a non-ship-scoped step fails to switch guns on via GuardedClient, daemon watch_gun retries on the next tick.
        let mut scoped_game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        scoped_game.fit_railgun("fire_weapon");
        scoped_game.gun.as_mut().unwrap().online_s = f64::INFINITY;
        scoped_game.raiders = vec![("Frail Mycena", [500_000.0, 0.0, 35_000.0], [0.0; 3])];
        let scoped_opts = RunOptions {
            signals: Some(Arc::clone(&scoped_game.signals)),
            allowed_scopes: vec!["observe".into()],
            ..RunOptions::default()
        };
        let snap = crate::safety::read_safety_snapshot(&mut scoped_game, &scoped_opts.limits).await.unwrap();
        {
            let mut guarded = GuardedClient::new(&mut scoped_game, &scoped_opts, false);
            power_gun(&mut guarded, &snap, &scoped_opts, false).await;
        }
        assert!(scoped_game.gun.as_ref().unwrap().online_s.is_infinite(), "GuardedClient without ship must block online=true");
        tokio::time::advance(Duration::from_secs(1)).await;
        let daemon_duty = Duty { rests: true, from_daemon: true, ..Duty::default() };
        let on = apply_switch(&mut scoped_game, &scoped_opts, daemon_duty)
            .await
            .expect("daemon must bypass RECHECK after step arm was scope-blocked");
        assert!(on.online);
        assert_eq!(on.module_ids, vec![json!(RAILGUN_ID)]);
    }

    #[tokio::test(start_paused = true)]
    async fn arm_drill_weapons_brings_all_generator_safe_guns_online_and_tracks_them() {
        use crate::exec::gun_game::Gun;
        use crate::exec::leap_game::{RAILGUN_ID, SECOND_RAILGUN_ID};
        use crate::resolve::ResolvedModule;

        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.fit_railgun("fire_weapon");
        game.gun.as_mut().unwrap().online_s = f64::INFINITY;
        game.second_gun = Some(Gun { id: SECOND_RAILGUN_ID, online_s: f64::INFINITY, loaded: 20, ..Gun::default() });
        let options = RunOptions { signals: Some(Arc::clone(&game.signals)), ..RunOptions::default() };
        let wanted = vec![
            ResolvedModule { module_id: json!(RAILGUN_ID), type_name: "Railgun".into(), group_name: "Railgun".into(), online: false },
            ResolvedModule { module_id: json!(SECOND_RAILGUN_ID), type_name: "Railgun".into(), group_name: "Railgun".into(), online: false },
        ];

        // With 3.0 MW generator, only 1 Railgun comes on.
        game.generator_mw = 3.0;
        let partial = arm_drill_weapons(&mut game, &wanted, &options, "pilot drill passed checks").await;
        assert_eq!(partial, vec![json!(RAILGUN_ID)]);

        // With 20.0 MW generator, the remaining Railgun comes on too and both are tracked in gun_power.
        game.generator_mw = 20.0;
        let second = arm_drill_weapons(&mut game, &wanted[1..], &options, "pilot drill passed checks").await;
        assert_eq!(second, vec![json!(SECOND_RAILGUN_ID)]);
        assert_eq!(options.gun_power.state().switched_on, vec![json!(RAILGUN_ID), json!(SECOND_RAILGUN_ID)]);
    }

    #[tokio::test(start_paused = true)]
    async fn offline_after_and_step_behind_shield_keep_rearm_immediate_and_never_arm_shielded() {
        use crate::exec::leap_game::{RAILGUN_ID, Shield};

        // 1. After a drill armed guns (setting checked.was_on = true) and offline_after switched them off via
        //    gun_power.note(..., false), a threat 1 s later re-arms immediately without waiting RECHECK (10 s).
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.fit_railgun("fire_weapon");
        game.gun.as_mut().unwrap().online_s = f64::INFINITY;
        let overlay = Arc::new(LocalOverlay { when_attacked: WhenAttacked::Fight, ..LocalOverlay::default() });
        let options = RunOptions { overlay, signals: Some(Arc::clone(&game.signals)), ..RunOptions::default() };

        let drilling = Duty { rests: true, drills: true, from_daemon: true, ..Duty::default() };
        let on = apply_switch(&mut game, &options, drilling).await.expect("drill arms gun");
        assert!(on.online);
        // Simulate offline_after at the end of the drill 1 s later.
        tokio::time::advance(Duration::from_secs(1)).await;
        game.call("set_module_online", json!({"module_id": RAILGUN_ID, "online": false})).await.unwrap();
        options.gun_power.note(&[json!(RAILGUN_ID)], false);

        // 1 s after offline_after, a Raider arrives: must re-arm at once (not wait 8 s for RECHECK).
        tokio::time::advance(Duration::from_secs(1)).await;
        game.players = vec![("Raider", [500_000.0, 0.0, 22_000.0], [0.0; 3])];
        let resting = Duty { rests: true, from_daemon: true, ..Duty::default() };
        let rearmed = apply_switch(&mut game, &options, resting)
            .await
            .expect("threat right after offline_after must re-arm immediately");
        assert!(rearmed.online);
        assert_eq!(rearmed.module_ids, vec![json!(RAILGUN_ID)]);

        // 2. power_gun behind a raised Displacement Shield (snap.cannot_move() == true) does NOT arm weapons
        //    when a feral is in view, and disarms an already-online weapon immediately.
        let mut shielded_game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        shielded_game.fit_railgun("fire_weapon");
        shielded_game.gun.as_mut().unwrap().online_s = f64::INFINITY;
        shielded_game.shield = Some(Shield::up());
        shielded_game.raiders = vec![("Frail Mycena", [500_000.0, 0.0, 35_000.0], [0.0; 3])];
        let shielded_opts = RunOptions { signals: Some(Arc::clone(&shielded_game.signals)), ..RunOptions::default() };
        let snap = crate::safety::read_safety_snapshot(&mut shielded_game, &shielded_opts.limits).await.unwrap();
        assert!(snap.cannot_move(), "shielded ship must report cannot_move");
        power_gun(&mut shielded_game, &snap, &shielded_opts, false).await;
        assert!(
            shielded_game.gun.as_ref().unwrap().online_s.is_infinite(),
            "power_gun must not arm weapons behind a raised Displacement Shield"
        );

        let mut shielded_on = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        shielded_on.fit_railgun("fire_weapon");
        shielded_on.gun.as_mut().unwrap().online_s = 0.0;
        shielded_on.shield = Some(Shield::up());
        shielded_on.raiders = vec![("Frail Mycena", [500_000.0, 0.0, 35_000.0], [0.0; 3])];
        let shielded_on_opts = RunOptions { signals: Some(Arc::clone(&shielded_on.signals)), ..RunOptions::default() };
        let snap_on = crate::safety::read_safety_snapshot(&mut shielded_on, &shielded_on_opts.limits).await.unwrap();
        power_gun(&mut shielded_on, &snap_on, &shielded_on_opts, false).await;
        assert!(
            shielded_on.gun.as_ref().unwrap().offline_s.is_finite(),
            "power_gun must disarm online weapons behind a raised Displacement Shield"
        );
    }
}

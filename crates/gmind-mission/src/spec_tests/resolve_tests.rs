#[cfg(test)]
mod tests {
    use crate::step::{ModuleTarget, Target};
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
    use crate::resolve::*;
    use crate::step::CategoryTarget;
    use gmind_client::MockClient;

    #[test]
    fn anti_sun_point_sits_behind_asteroid_away_from_sun() {
        let sun = [0.0, 0.0, 0.0];
        let asteroid = [10_000.0, 0.0, 0.0];
        let pt = anti_sun_point(asteroid, 400.0, sun, 300.0).unwrap();
        assert!((pt[0] - 10_700.0).abs() < 1e-6);
        assert!(pt[1].abs() < 1e-6);
        assert!(pt[2].abs() < 1e-6);
    }

    #[tokio::test]
    async fn an_ability_comes_from_the_first_online_module_of_its_name() {
        let leap = |id: u64, online: bool| json!({"module_id": id, "name": "Leap", "online": online});
        for (modules, id, available) in [
            ([leap(1, false), leap(2, true), leap(3, true)], 2, true),
            ([leap(1, true), leap(2, false), leap(3, true)], 1, true),
            ([leap(1, false), leap(2, false), leap(3, false)], 1, false),
        ] {
            let mut client = MockClient::new();
            client.set_default("list_abilities", json!({"modules": modules}));
            let found = resolve_ability(&mut client, "Leap").await.unwrap();
            assert_eq!((found.module_id, found.available), (Some(json!(id)), available));
        }
    }

    #[tokio::test]
    async fn resolves_nearest_asteroid_and_module_by_type() {
        let mut client = MockClient::new();
        client.set_default("get_ship_state", json!({"ball_id": "self-1", "position": [0.0, 0.0, 0.0]}));
        client.set_default(
            "list_nearby",
            json!({
                "objects": [
                    {"ball_id": "far-rock", "category_name": "Asteroid", "type_name": "Carbonaceous", "distance": 12_000.0},
                    {"ball_id": "near-rock", "category_name": "Asteroid", "type_name": "Silicate", "distance": 2_400.0}
                ]
            }),
        );
        client.set_default(
            "list_modules",
            json!({
                "modules": [
                    {"module_id": 7, "type_name": "Emergency Printer", "group_name": "Printer", "online": true},
                    {"module_id": 9, "type_name": "Leap Booster", "group_name": "Propulsion", "online": true}
                ]
            }),
        );

        let target = resolve_target(
            &mut client,
            &Target::ByCategory(CategoryTarget {
                category: "Asteroid".into(),
                max_distance: None,
            }),
        )
        .await
        .unwrap();
        assert_eq!(target.ball_id, "near-rock");
        assert_eq!(target.distance_m, 2_400.0);

        let printer = resolve_module(&mut client, &ModuleTarget::ByName("Emergency Printer".into()))
            .await
            .unwrap();
        assert_eq!(printer.module_id, json!(7));

        let leap = resolve_ability(&mut client, "Leap").await.unwrap();
        assert_eq!(leap.name, "Leap Booster");
        assert!(leap.available);
    }

    #[tokio::test]
    async fn resolve_stargate_pages_truncated_cast_targets() {
        let mut client = MockClient::new();
        client.set_default("list_overview", json!({"objects": []}));
        client.push_reply(
            "list_cast_targets",
            json!({
                "truncated": true,
                "targets": [
                    {"target_id": 1001, "name": "Site Alpha"},
                    {"target_id": 1002, "name": "Site Beta"}
                ]
            }),
        );
        client.push_reply(
            "list_cast_targets",
            json!({
                "truncated": false,
                "targets": [
                    {"target_id": 2099, "name": "Stargate (SYS-FAR)"}
                ]
            }),
        );

        let gate = resolve_stargate(&mut client, "SYS-FAR").await.unwrap();
        assert_eq!(gate.target_id, Some(2099));
        let offsets: Vec<u64> = client
            .history()
            .iter()
            .filter(|c| c.command == "list_cast_targets")
            .filter_map(|c| c.arguments["offset"].as_u64())
            .collect();
        assert_eq!(offsets, vec![0, 2]);
    }

    #[tokio::test]
    async fn resolve_stargate_matches_bare_gate_name_skips_system_kind_and_parses_string_ids() {
        let mut client = MockClient::new();
        // First list_overview("Stargate") misses bare-named gate; second list_overview("SYS-NEXT") finds it
        // with positive Stargate group metadata.
        client.push_reply("list_overview", json!({"objects": []}));
        client.push_reply(
            "list_overview",
            json!({"objects": [{"ball_id": "9000000000000000501", "name": "SYS-NEXT", "group_name": "Stargate", "distance": 420_000.0}]}),
        );
        client.push_reply(
            "list_cast_targets",
            json!({
                "truncated": false,
                "targets": [
                    {"kind": "system", "target_id": 30000099, "name": "SYS-NEXT"},
                    {"kind": "site", "target_id": "9000000000000000502", "name": "SYS-NEXT"}
                ]
            }),
        );

        let gate = resolve_stargate(&mut client, "SYS-NEXT").await.unwrap();
        assert_eq!(gate.ball_id.as_deref(), Some("9000000000000000501"));
        assert_eq!(gate.target_id, Some(9_000_000_000_000_000_502u64));
    }

    #[tokio::test]
    async fn resolve_stargate_uses_positive_landmarks_and_rejects_untyped_site_stars() {
        // 1. list_landmarks({"kind": "stargate"}) positively identifies the gate and supplies its position.
        let mut client = MockClient::new();
        client.set_default(
            "list_landmarks",
            json!({
                "landmarks": [
                    {"kind": "stargate", "ball_id": "700010", "item_id": 600010, "name": "SYS-FAR", "distance": 5.0e11, "position": [5.0e11, 0.0, 0.0]}
                ]
            }),
        );
        let gate = resolve_stargate(&mut client, "SYS-FAR").await.unwrap();
        assert_eq!(gate.ball_id.as_deref(), Some("700010"));
        assert_eq!(gate.target_id, Some(600010));
        assert_eq!(gate.position, Some([5.0e11, 0.0, 0.0]));

        // 2. When list_landmarks returns stargates that do NOT include the requested system,
        //    a Star listed as kind "site" in list_cast_targets with the same name must be refused.
        let mut star_site = MockClient::new();
        star_site.set_default(
            "list_landmarks",
            json!({
                "landmarks": [
                    {"kind": "stargate", "ball_id": "700011", "item_id": 600011, "name": "SYS-OTHER", "distance": 5.0e11, "position": [5.0e11, 0.0, 0.0]}
                ]
            }),
        );
        star_site.set_default(
            "list_cast_targets",
            json!({
                "truncated": false,
                "targets": [
                    {"kind": "site", "target_id": 40000999, "name": "SYS-STAR"}
                ]
            }),
        );
        let err = resolve_stargate(&mut star_site, "SYS-STAR")
            .await
            .expect_err("unconfirmed site matching a star name must not resolve as a Stargate")
            .to_string();
        assert!(err.contains("no Stargate found"), "{err}");

        // 3. Even if list_landmarks is empty, a bare kind:"site" in list_cast_targets without
        //    positive Stargate metadata or prefix must be refused.
        let mut bare_site = MockClient::new();
        bare_site.set_default("list_landmarks", json!({"landmarks": []}));
        bare_site.set_default("list_overview", json!({"objects": []}));
        bare_site.set_default(
            "list_cast_targets",
            json!({
                "truncated": false,
                "targets": [
                    {"kind": "site", "target_id": 40000999, "name": "SYS-STAR"}
                ]
            }),
        );
        let err2 = resolve_stargate(&mut bare_site, "SYS-STAR")
            .await
            .expect_err("bare kind:site without positive gate identity must be refused")
            .to_string();
        assert!(err2.contains("no Stargate found"), "{err2}");

        // 4. Real wire shape of get_map_info uses "title" + "system_id" (no "name"), and
        //    list_landmarks({"kind":"sun"}) carries "solar_system_name". Both must recognize the
        //    current solar system with or without an Atlas entry.
        let mut title_only = MockClient::new();
        title_only.set_default("get_map_info", json!({"system_id": 30000001, "title": "SYS-HOME"}));
        title_only.set_default("list_landmarks", json!({"landmarks": []}));
        assert!(
            is_current_solar_system(&mut title_only, "SYS-HOME", Some(30000001), None).await,
            "get_map_info title must match current solar system without atlas"
        );
        let mut lm_only = MockClient::new();
        lm_only.set_default("get_map_info", json!({}));
        lm_only.set_default(
            "list_landmarks",
            json!({
                "solar_system_id": 30000001,
                "solar_system_name": "SYS-HOME",
                "landmarks": [{"kind": "sun", "ball_id": "40000100", "name": "SYS-HOME", "position": [0.0, 0.0, 0.0]}]
            }),
        );
        assert!(
            is_current_solar_system(&mut lm_only, "SYS-HOME", Some(30000001), None).await,
            "list_landmarks solar_system_name must match current solar system without atlas"
        );
        let mut with_atlas = ghost_world::Atlas::default();
        with_atlas.system_mut(30000001).system_name = "SYS-HOME".into();
        let mut empty_client = MockClient::new();
        assert!(
            is_current_solar_system(&mut empty_client, "SYS-HOME", Some(30000001), Some(&with_atlas)).await,
            "atlas system_name must match current solar system"
        );
    }

    #[tokio::test]
    async fn resolve_stargate_and_cast_plot_never_use_landmark_ball_id_as_target_id() {
        // Real live shape: list_landmarks({"kind":"stargate"}) has ball_id, distance, kind, name,
        // position, and NO item_id. target_id must come from list_overview item_id or
        // list_cast_targets target_id (never the 19-digit ball_id).
        let lm_reply = json!({
            "solar_system_id": 30000100,
            "solar_system_name": "SYS-HOME",
            "landmarks": [
                {
                    "ball_id": "9000000000000001304",
                    "distance": 1.0e12,
                    "kind": "Stargate",
                    "name": "Stargate (SYS-DEST)",
                    "position": [-8.0e11, 0.0, -6.0e11]
                }
            ]
        });

        // Case 1: target_id comes from list_overview item_id, position from list_landmarks.
        let mut ov_client = MockClient::new();
        ov_client.set_default("list_landmarks", lm_reply.clone());
        ov_client.set_default(
            "list_overview",
            json!({
                "objects": [{
                    "ball_id": "9000000000000001304",
                    "group_name": "Stargate",
                    "item_id": 60000288,
                    "name": "Stargate (SYS-DEST)",
                    "distance": 1.0e12
                }]
            }),
        );
        ov_client.set_default("list_cast_targets", json!({"truncated": false, "targets": []}));
        let gate_ov = resolve_stargate(&mut ov_client, "SYS-DEST").await.unwrap();
        assert_eq!(gate_ov.ball_id.as_deref(), Some("9000000000000001304"));
        assert_eq!(gate_ov.target_id, Some(60000288));
        assert_eq!(gate_ov.position, Some([-8.0e11, 0.0, -6.0e11]));

        // Case 2: list_overview is empty, target_id comes from list_cast_targets, and execute_cast
        // sends cast_plot with target_id 60000288 (never the landmark ball_id).
        let mut cast_client = MockClient::new();
        crate::runner::tests::seed_safe_space(&mut cast_client);
        cast_client.set_default(
            "get_ship_state",
            json!({
                "in_space": true,
                "solar_system_id": 30000100,
                "ball_id": "self",
                "position": [1.0e11, 0.0, 0.0],
                "velocity": [0.0, 0.0, 0.0],
                "speed": 0.0
            }),
        );
        cast_client.set_default(
            "get_temperature",
            json!({"external": 80.0, "internal": 60.0, "overheat_at": 500.0}),
        );
        cast_client.set_default("list_landmarks", lm_reply.clone());
        cast_client.set_default("list_overview", json!({"objects": []}));
        cast_client.set_default(
            "list_cast_targets",
            json!({
                "truncated": false,
                "targets": [
                    {"kind": "site", "target_id": 40000100, "name": "SYS-HOME", "distance": 1.0e11},
                    {"kind": "site", "target_id": 60000288, "name": "SYS-DEST", "distance": 1.0e12}
                ]
            }),
        );
        cast_client.set_default(
            "get_cast_quote",
            json!({
                "castable": true,
                "arrival": 1.0,
                "landing_spread": 2_000.0,
                "temperature_k": 60.0,
                "heat_k": 40.0,
                "heat_limit_k": 800.0,
                "fuel_kg": 150.0
            }),
        );
        cast_client.set_default(
            "cast_plot",
            json!({"plot": {"aligned": true, "direction": [-1.0, 0.0, 0.0], "quote": {"castable": true, "arrival": 1.0, "distance": 1.0e12}}}),
        );
        cast_client.set_default("cast_commit", json!({"ok": true}));
        cast_client.push_reply(
            "get_cast_status",
            json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": true, "aligning": true, "off_rad": 0.0001}}),
        );
        cast_client.set_default(
            "get_cast_status",
            json!({"arrival": {"outcome": "arrived"}, "charging": false, "phase": null, "plot": null}),
        );
        cast_client.set_default("list_cargo", json!({"items": []}));

        let opts = gmind_spec::run_options::RunOptions {
            poll_interval: Duration::ZERO,
            ..Default::default()
        };
        crate::exec::cast::execute_cast(&mut cast_client, Some("SYS-DEST"), None, None, false, 0.0, &opts)
            .await
            .expect("gate cast with landmark position + list_cast_targets target_id must succeed");
        let plot_call = cast_client
            .history()
            .iter()
            .find(|c| c.command == "cast_plot")
            .expect("cast_plot must be called");
        assert_eq!(
            plot_call.arguments["target_id"],
            json!(60000288),
            "cast_plot must use 8-digit target_id from list_cast_targets, never landmark ball_id"
        );

        // Case 3: if list_landmarks has no item_id and neither list_overview nor list_cast_targets
        // supplies target_id, target_id stays None (never falls back to ball_id).
        let mut no_tid = MockClient::new();
        no_tid.set_default("list_landmarks", lm_reply);
        no_tid.set_default("list_overview", json!({"objects": []}));
        no_tid.set_default("list_cast_targets", json!({"truncated": false, "targets": []}));
        let gate_no_tid = resolve_stargate(&mut no_tid, "SYS-DEST").await.unwrap();
        assert_eq!(gate_no_tid.ball_id.as_deref(), Some("9000000000000001304"));
        assert_eq!(gate_no_tid.target_id, None, "must never fall back to ball_id for target_id");
    }

    /// The replies as the game gives them (build 3862672 and later): the star is a `site` with
    /// the bare name of its system, just like a gate, and `get_map_info` has the system's name
    /// as `title`.
    fn beside_a_star(client: &mut MockClient) {
        client.set_default(
            "get_map_info",
            json!({"system_id": 30000100, "title": "TEST-ALPHA", "type_name": "", "item_id": null}),
        );
        client.set_default("list_overview", json!({"objects": [], "total": 0, "truncated": false}));
        client.set_default(
            "list_cast_targets",
            json!({"truncated": false, "targets": [
                {"kind": "site", "target_id": 40000100, "name": "TEST-ALPHA", "distance": 1.6e10},
                {"kind": "site", "target_id": 60000100, "name": "TEST-BETA", "distance": 1.4e12}
            ]}),
        );
    }

    #[tokio::test(start_paused = true)]
    async fn the_star_as_the_game_lists_it_is_no_gate() {
        let mut client = MockClient::new();
        beside_a_star(&mut client);
        let found = resolve_stargate(&mut client, "TEST-ALPHA").await;
        assert!(found.is_err(), "took the star for a gate: {:?}", found.map(|g| g.target_id));
    }

    async fn sent_beside_a_star(
        atlas: Option<ghost_world::Atlas>,
    ) -> Vec<(&'static str, Vec<String>, String)> {
        let mut out = Vec::new();
        for how in ["cast", "jump"] {
            let mut client = MockClient::new();
            crate::runner::tests::seed_safe_space(&mut client);
            beside_a_star(&mut client);
            client.set_default(
                "get_ship_state",
                json!({"in_space": true, "solar_system_id": 100, "ball_id": "self", "position": [1.0e12, 0.0, 0.0], "velocity": [0.0, 0.0, 0.0], "speed": 0.0}),
            );
            client.set_default(
                "get_temperature",
                json!({"external": 2.7, "internal": 60.0, "overheat_at": 500.0}),
            );
            client.set_default("list_cargo", json!({"items": []}));
            client.set_default(
                "get_cast_quote",
                json!({"castable": true, "arrival": 1.0, "landing_spread": 2.0e3, "temperature_k": 60.0, "heat_k": 40.0, "heat_limit_k": 800.0, "fuel_kg": 150.0}),
            );
            let opts = gmind_spec::run_options::RunOptions {
                atlas: atlas.clone(),
                ..Default::default()
            };
            let ended = if how == "cast" {
                crate::exec::cast::execute_cast(
                    &mut client,
                    Some("TEST-ALPHA"),
                    None,
                    None,
                    false,
                    0.0,
                    &opts,
                )
                .await
            } else {
                crate::exec::jump::execute_jump(
                    &mut client,
                    Some("TEST-ALPHA"),
                    None,
                    0.0,
                    &opts,
                )
                .await
            };
            let sent = client
                .history()
                .iter()
                .filter(|c| c.command.starts_with("cast_"))
                .map(|c| format!("{} {:?}", c.command, c.arguments))
                .collect();
            out.push((how, sent, ended.map_or_else(|e| e.to_string(), |v| v.to_string())));
        }
        out
    }

    #[tokio::test(start_paused = true)]
    async fn no_cast_goes_to_the_star_of_the_system_the_ship_is_in_without_atlas() {
        for (how, sent, ended) in sent_beside_a_star(None).await {
            assert!(sent.is_empty(), "{how} sent {sent:?} and ended with: {ended}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn no_cast_goes_to_the_star_of_the_system_the_ship_is_in_with_atlas() {
        let mut atlas = ghost_world::Atlas::default();
        let system = atlas.system_mut(100);
        system.system_name = "TEST-ALPHA".to_owned();
        system.record_stars(&[[0.0, 0.0, 0.0]], 1_000);
        system.frostline_m = Some(1.0e11);
        for (how, sent, ended) in sent_beside_a_star(Some(atlas)).await {
            assert!(sent.is_empty(), "{how} sent {sent:?} and ended with: {ended}");
        }
    }

    /// The heat where the cast arrives has to stop it also when nothing knows the name of the system.
    #[tokio::test(start_paused = true)]
    async fn the_heat_beside_the_star_stops_the_cast_by_itself() {
        let mut atlas = ghost_world::Atlas::default();
        let system = atlas.system_mut(100);
        system.record_stars(&[[0.0, 0.0, 0.0]], 1_000);
        system.frostline_m = Some(1.0e11);
        for (how, sent, ended) in sent_beside_a_star(Some(atlas)).await {
            assert!(sent.is_empty(), "{how} sent {sent:?} and ended with: {ended}");
        }
    }

    #[tokio::test]
    async fn resolve_target_skips_stars_and_refuses_ambiguous_name_only_matches() {
        // 1. Star and Structure sharing one name: star is skipped, structure is chosen.
        let mut client = MockClient::new();
        client.set_default("get_ship_state", json!({"ball_id": "self-1"}));
        client.set_default(
            "list_nearby",
            json!({
                "objects": [
                    {"ball_id": "star-1", "name": "SHARED-X", "type_name": "Star G2", "category_name": "Celestial", "distance": 500.0},
                    {"ball_id": "gate-1", "name": "SHARED-X", "type_name": "Stargate", "category_name": "Celestial", "distance": 5_000.0}
                ]
            }),
        );
        let hit = resolve_target(
            &mut client,
            &Target::ByType(crate::step::TypeTarget {
                type_name: "SHARED-X".into(),
                max_distance: None,
            }),
        )
        .await
        .unwrap();
        assert_eq!(hit.ball_id, "gate-1", "must skip closer star and choose the non-star match");

        // 2. Two non-star objects sharing the same name (neither matching type_name): refused with list.
        let mut amb = MockClient::new();
        amb.set_default("get_ship_state", json!({"ball_id": "self-1"}));
        amb.set_default(
            "list_nearby",
            json!({
                "objects": [
                    {"ball_id": "st-1", "name": "OUTPOST", "type_name": "Supply Station", "distance": 2_000.0},
                    {"ball_id": "st-2", "name": "OUTPOST", "type_name": "Access Dock", "distance": 4_000.0}
                ]
            }),
        );
        let err = resolve_target(
            &mut amb,
            &Target::ByType(crate::step::TypeTarget {
                type_name: "OUTPOST".into(),
                max_distance: None,
            }),
        )
        .await
        .expect_err("two objects matching only by name must be refused")
        .to_string();
        assert!(
            err.contains("ambiguous target") && err.contains("st-1") && err.contains("st-2"),
            "{err}"
        );

        // 3. Multiple objects matching type_name (e.g. mining rocks): still picks nearest.
        let mut rocks = MockClient::new();
        rocks.set_default("get_ship_state", json!({"ball_id": "self-1"}));
        rocks.set_default(
            "list_nearby",
            json!({
                "objects": [
                    {"ball_id": "rock-far", "name": "Ingot", "type_name": "Ingot", "distance": 9_000.0},
                    {"ball_id": "rock-near", "name": "Ingot", "type_name": "Ingot", "distance": 1_200.0}
                ]
            }),
        );
        let nearest = resolve_target(
            &mut rocks,
            &Target::ByType(crate::step::TypeTarget {
                type_name: "Ingot".into(),
                max_distance: None,
            }),
        )
        .await
        .unwrap();
        assert_eq!(nearest.ball_id, "rock-near");

        // 4. Direct ByBallId pointing at a star landmark is refused.
        let mut star_id = MockClient::new();
        star_id.set_default(
            "list_landmarks",
            json!({
                "landmarks": [
                    {"kind": "Sun", "ball_id": "40000100", "item_id": 40000100, "name": "SYS-A", "position": [0.0, 0.0, 0.0]}
                ]
            }),
        );
        let err3 = resolve_target(&mut star_id, &Target::ByBallId("40000100".into()))
            .await
            .expect_err("direct ball_id of a star must be refused")
            .to_string();
        assert!(err3.contains("star"), "{err3}");
    }

    #[tokio::test(start_paused = true)]
    async fn resolve_target_settling_waits_for_post_cast_grid_population() {
        let mut client = MockClient::new();
        client.set_default("get_ship_state", json!({"ball_id": "self-1"}));
        client.set_default("list_nearby", json!({"objects": []}));
        // Simulate 4 s post-cast grid load where list_ships is initially empty/unresolved,
        // then populates the target assembly on poll 5.
        for _ in 0..4 {
            client.push_reply("list_ships", json!({"ships": []}));
        }
        client.set_default(
            "list_ships",
            json!({"ships": [{
                "ball_id": "9000000000000000777",
                "name": "Assembly #PEER-1",
                "type_name": "Assembly",
                "distance": 90_591.2,
                "pilot_id": 1002
            }]}),
        );

        let target = Target::ByAssembly(crate::step::AssemblyTarget {
            assembly: "Assembly #PEER-1".into(),
            ship_item_id: None,
            max_distance: None,
        });
        let opts = gmind_spec::run_options::RunOptions {
            poll_interval: Duration::from_secs(1),
            ..gmind_spec::run_options::RunOptions::default()
        };
        let mut ctx = crate::exec::ExecContext::new(0.0, &opts);
        let found = resolve_target_settling(&mut client, &target, &mut ctx)
            .await
            .unwrap();
        assert_eq!(found.ball_id, "9000000000000000777");
        assert_eq!(found.name, "Assembly #PEER-1");

        // When the assembly never appears within 8 s, returns the normal missing-assembly error.
        let mut absent = MockClient::new();
        absent.set_default("get_ship_state", json!({"ball_id": "self-1"}));
        absent.set_default("list_ships", json!({"ships": []}));
        absent.set_default("list_nearby", json!({"objects": []}));
        let err = resolve_target_settling(&mut absent, &target, &mut ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.starts_with("no assembly \"Assembly #PEER-1\" in view."), "{err}");
    }

    #[tokio::test]
    async fn gate_to_current_solar_system_and_star_targets_are_refused_before_casting() {
        let mut client = MockClient::new();
        client.set_default("get_map_info", json!({"name": "TEST-ALPHA"}));
        client.set_default(
            "list_overview",
            json!({
                "objects": [
                    {"ball_id": "9000000000000000100", "item_id": 40000100, "name": "TEST-ALPHA", "type_name": "Star G2"}
                ]
            }),
        );
        client.set_default(
            "list_cast_targets",
            json!({
                "truncated": false,
                "targets": [
                    {"kind": "star", "target_id": 40000100, "name": "TEST-ALPHA"}
                ]
            }),
        );

        let err = resolve_stargate(&mut client, "TEST-ALPHA")
            .await
            .expect_err("gate_to matching current solar system must be refused")
            .to_string();
        assert!(err.contains("is the current solar system"), "{err}");

        // Even if get_map_info is absent, a star/celestial sharing the target name must never
        // resolve as a Stargate.
        let mut star_only = MockClient::new();
        star_only.set_default(
            "list_overview",
            json!({
                "objects": [
                    {"ball_id": "9000000000000000100", "item_id": 40000100, "name": "TEST-BETA", "type_name": "Star K5"}
                ]
            }),
        );
        star_only.set_default(
            "list_cast_targets",
            json!({
                "truncated": false,
                "targets": [
                    {"kind": "star", "target_id": 40000100, "name": "TEST-BETA"},
                    {"kind": "celestial", "target_id": 40000101, "name": "TEST-BETA"}
                ]
            }),
        );
        let err2 = resolve_stargate(&mut star_only, "TEST-BETA")
            .await
            .expect_err("star/celestial must never match as a Stargate")
            .to_string();
        assert!(err2.contains("no Stargate found"), "{err2}");

        // execute_cast and execute_jump must also refuse gate_to == current solar system before
        // plotting or charging any cast.
        let mut cast_client = MockClient::new();
        crate::runner::tests::seed_safe_space(&mut cast_client);
        cast_client.set_default("get_map_info", json!({"name": "TEST-ALPHA"}));
        let opts = gmind_spec::run_options::RunOptions::default();
        let cast_err = crate::exec::cast::execute_cast(
            &mut cast_client,
            Some("TEST-ALPHA"),
            None,
            None,
            false,
            0.0,
            &opts,
        )
        .await
        .expect_err("cast gate_to current system must fail before plotting")
        .to_string();
        assert!(cast_err.contains("is the current solar system"), "{cast_err}");
        assert!(
            cast_client
                .history()
                .iter()
                .all(|c| c.command != "cast_plot" && c.command != "cast_commit"),
            "must never plot or commit cast to current system"
        );

        let jump_err = crate::exec::jump::execute_jump(
            &mut cast_client,
            Some("TEST-ALPHA"),
            None,
            0.0,
            &opts,
        )
        .await
        .expect_err("jump gate_to current system must fail before casting")
        .to_string();
        assert!(jump_err.contains("is the current solar system"), "{jump_err}");
    }
}

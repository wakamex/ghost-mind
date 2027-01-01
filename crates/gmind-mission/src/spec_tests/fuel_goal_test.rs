#[cfg(test)]
mod tests {
    use crate::fuel::*;
    #[test]
    fn estimate_goal_trip_fuel_kg_accounts_for_outbound_return_and_escape_reserve() {
        use crate::arbiter::tests::goal_of;
        let pol = FuelPolicy {
            home_system_id: Some(30_000_001),
            return_casts_in_home: Some(1),
            return_casts_from_away: Some(4),
            per_cast_fuel_kg: Some(170.0),
            escape_reserve_kg: Some(200.0),
            ..FuelPolicy::default()
        };
        let hr = compute_fuel_headroom(566.0, None, 170.0, 0, 200.0);
        let estimate = |goal: &crate::arbiter::ActiveGoal| {
            let steps = steps_left(goal);
            estimate_goal_trip_fuel_kg(goal, &pol.trip_casts(None, &steps, 0, Some(30_000_001), None), &hr)
        };

        // Outbound jump + cast away from home: (1 + 1 + 4) * 170 + 200 = 1,220 kg (> 566 kg aboard).
        let away = goal_of(r#"[{"do": "jump", "target": {"type": "Gate-A"}}, {"do": "cast", "point": [1000000.0, 0.0, 0.0]}]"#);
        assert_eq!(estimate(&away), 1_220.0);

        // Non-outbound missions (go_home, craft, resupply) are never gated.
        let home = goal_of(r#"[{"do": "flight", "to": "home"}]"#);
        assert_eq!(estimate(&home), 0.0);
        let mut resupply = away.clone();
        resupply.id = FuelMaterialKind::Electrolysis.goal_id().into();
        assert_eq!(estimate(&resupply), 0.0);

        // Mission overrides replace return_casts and fuel_reserve_kg, including zero.
        let mut zero_override = away.clone();
        zero_override.fuel_reserve_kg = Some(0.0);
        zero_override.return_casts = Some(0);
        assert_eq!(estimate(&zero_override), 340.0);

        let mut custom_override = away.clone();
        custom_override.fuel_reserve_kg = Some(50.0);
        custom_override.return_casts = Some(1);
        assert_eq!(estimate(&custom_override), 560.0);

        // Partial override: only fuel_reserve_kg set keeps policy return casts; only return_casts set keeps policy reserve.
        let mut only_reserve = away.clone();
        only_reserve.fuel_reserve_kg = Some(0.0);
        assert_eq!(estimate(&only_reserve), 1_020.0);

        let mut only_casts = away.clone();
        only_casts.return_casts = Some(0);
        assert_eq!(estimate(&only_casts), 540.0);
    }

    /// Systems in a row, each with a Stargate to the next one: `SYS-0`, where home is, up to `SYS-7`. None leads to `GAP`.
    fn row_of_systems() -> ghost_world::Atlas {
        let mut atlas = ghost_world::Atlas::default();
        for id in 0..7 {
            let [here, next] = [id, id + 1].map(|id| format!("SYS-{id}"));
            atlas.record_gate_link(30_000_010 + id, Some(&here), 30_000_011 + id, Some(&next), 1_000);
        }
        atlas.system_mut(30_000_020).system_name = "GAP".into();
        atlas
    }

    fn home_policy() -> FuelPolicy {
        FuelPolicy {
            home_system_id: Some(30_000_010),
            return_casts_from_away: Some(4),
            per_cast_fuel_kg: Some(170.0),
            escape_reserve_kg: Some(200.0),
            ..FuelPolicy::default()
        }
    }

    /// The options of the first of `steps`.
    fn options_for(steps: &str) -> crate::runner::RunOptions {
        let overlay = crate::overlay::LocalOverlay { fuel: home_policy(), ..Default::default() };
        crate::runner::RunOptions {
            atlas: Some(row_of_systems()),
            steps_left: steps_left(&crate::arbiter::tests::goal_of(steps)),
            ..crate::runner::RunOptions::by(overlay)
        }
    }

    #[test]
    fn a_mission_that_ends_far_from_home_keeps_fuel_for_each_cast_of_the_known_way_back() {
        let steps = r#"[{"do": "jump", "gate_to": "SYS-7"}]"#;
        let goal = crate::arbiter::tests::goal_of(steps);
        let (mut options, left) = (options_for(steps), steps_left(&goal));
        let trip = home_policy().trip_casts(options.atlas.as_ref(), &left, 0, Some(30_000_016), None);
        let kept = options.effective_return_casts(options.system_after_cast(30_000_016, Some("SYS-7"), None), None);
        assert_eq!((trip.casts, trip.way_back, kept), (1, 7, 7));
        for (casts_back, goes) in [(4.0, false), (7.0, true)] {
            let fuel_kg = 170.0 * (1.0 + casts_back) + 200.0;
            let headroom = compute_fuel_headroom(fuel_kg, None, 170.0, kept, 200.0);
            assert_eq!(check_bingo_fuel_for_cast(&headroom, 170.0, "SYS-7").is_ok(), goes, "{casts_back} casts back");
            assert_eq!(fuel_kg >= estimate_goal_trip_fuel_kg(&goal, &trip, &headroom), goes, "{casts_back} casts back");
        }
        // The mission's own number wins, and the fixed one counts where no way is known.
        options.return_casts = Some(2);
        assert_eq!(options.effective_return_casts(Some(30_000_017), None), 2);
        options.return_casts = None;
        assert_eq!(options.effective_return_casts(Some(30_000_020), None), 4);
        // A cast aimed at another system ends there.
        let aimed = options_for(r#"[{"do": "cast", "target_id": 30000017}]"#);
        assert_eq!(aimed.system_after_cast(30_000_012, None, Some(30_000_017)), Some(30_000_017));
    }

    #[test]
    fn a_mission_that_leaves_an_unknown_home_system_keeps_the_fixed_number_of_casts() {
        let by_mission = FuelPolicy { home_system_id: None, home_mission: Some("home.json".into()), ..home_policy() };
        let by_name = FuelPolicy { home_system_id: None, home_system_name: Some("HOME".into()), ..home_policy() };
        let jump = r#"{"do": "jump", "gate_to": "SYS-3"}"#;
        let near = r#"{"do": "cast", "point": [0.0, 0.0, 9e9]}"#;
        let laid = r#"{"do": "laid_cast", "system": "SYS-3", "size_ls": 900}"#;
        let home = r#"{"do": "flight", "to": "home", "system_id": 30000011}"#;
        for policy in [by_mission, by_name] {
            // The casts of the steps, those of the way back, and those kept in flight beside the first step.
            for (steps, gate_to, counts) in [
                (format!("[{jump}]"), Some("SYS-3"), (1, 4, 4)),
                (format!("[{jump}, {near}]"), Some("SYS-3"), (2, 4, 4)),
                (format!("[{near}, {jump}]"), None, (2, 4, 4)),
                (format!("[{laid}, {near}]"), None, (1, 4, 4)),
                (format!("[{jump}, {home}]"), Some("SYS-3"), (1, 2, 4)),
                (format!("[{near}]"), None, (1, 2, 2)),
            ] {
                let mut options = options_for(&steps);
                std::sync::Arc::make_mut(&mut options.overlay).fuel = policy.clone();
                let trip = policy.trip_casts(options.atlas.as_ref(), &options.steps_left, 0, Some(30_000_012), None);
                let kept = options.effective_return_casts(options.system_after_cast(30_000_012, gate_to, None), None);
                assert_eq!((trip.casts, trip.way_back, kept), counts, "{steps}");
            }
            let steps = format!("[{jump}]");
            let (goal, options) = (crate::arbiter::tests::goal_of(&steps), options_for(&steps));
            let trip = policy.trip_casts(options.atlas.as_ref(), &options.steps_left, 0, Some(30_000_012), None);
            let headroom = compute_fuel_headroom(1_050.0, None, 170.0, 4, 200.0);
            assert_eq!(estimate_goal_trip_fuel_kg(&goal, &trip, &headroom), 1_050.0);
        }
    }

    #[test]
    fn a_cast_to_another_system_does_not_count_as_staying_in_this_one() {
        let thrown = r#"{"do": "static_cast", "target": {"type": "Static Caster"}}"#;
        let near = r#"{"do": "cast", "point": [0.0, 0.0, 9e9]}"#;
        let carried = r#"{"do": "duo_cast", "role": "carry", "partner": "Partner", "target_id": 30000017}"#;
        let home = Some(30_000_010);
        // From home, with where the first step leaves the ship: the casts of the steps, those of the way back, and those
        // kept beside the first step.
        for (steps, landing, counts) in [
            (format!("[{thrown}]"), None, (1, 4, 4)),
            (format!("[{near}, {thrown}]"), home, (2, 4, 4)),
            (format!("[{carried}]"), Some(30_000_017), (1, 7, 7)),
        ] {
            let (goal, options) = (crate::arbiter::tests::goal_of(&steps), options_for(&steps));
            let trip = home_policy().trip_casts(options.atlas.as_ref(), &options.steps_left, 0, home, None);
            let kept = options.effective_return_casts(landing, None);
            assert_eq!((trip.casts, trip.way_back, kept), counts, "{steps}");
            let headroom = compute_fuel_headroom(0.0, None, 170.0, kept, 200.0);
            let trip_kg = f64::from(counts.0 + counts.1) * 170.0 + 200.0;
            assert_eq!(estimate_goal_trip_fuel_kg(&goal, &trip, &headroom), trip_kg, "{steps}");
        }
    }

    #[test]
    fn a_mission_that_comes_home_pays_for_the_way_back_once() {
        let jump = |id: u32| format!(r#"{{"do": "jump", "gate_to": "SYS-{id}"}}"#);
        let laid = |name: &str| format!(r#"{{"do": "laid_cast", "system": "{name}", "size_ls": 900}}"#);
        let near = r#"{"do": "cast", "point": [0.0, 0.0, 9e9]}"#.to_owned();
        let home = r#"{"do": "flight", "to": "home"}"#.to_owned();
        let detach = r#"{"do": "detach_section", "section_id": 20, "confirm": true, "expected_sections_leaving": 1}"#;
        // Where the ship starts and where its first step leaves it, then the casts of the steps, those of the way back, and
        // those kept beside the first step.
        for (steps, start, landing, counts) in [
            (vec![jump(1), jump(2), jump(1), jump(0)], 10, 11, (4, 0, 1)),
            (vec![jump(1), jump(2), home.clone()], 10, 11, (2, 2, 1)),
            (vec![laid("GAP"), laid("SYS-1"), jump(0)], 10, 20, (1, 0, 1)),
            (vec![laid("GAP"), near.clone(), near.clone(), laid("SYS-0")], 10, 20, (2, 0, 0)),
            (vec![laid("GAP"), laid("SYS-2"), home.clone()], 10, 20, (0, 2, 2)),
            (vec![near.clone(), near.clone(), near.clone()], 12, 12, (3, 2, 2)),
            (vec![near.clone(), near.clone()], 10, 10, (2, 1, 1)),
            (vec![jump(3), detach.to_owned(), home.clone()], 12, 13, (1, 3, 3)),
        ] {
            let steps = format!("[{}]", steps.join(", "));
            let options = options_for(&steps);
            let [start, landing] = [start, landing].map(|id| Some(30_000_000 + id));
            let trip = home_policy().trip_casts(options.atlas.as_ref(), &options.steps_left, 0, start, None);
            let kept = options.effective_return_casts(landing, None);
            assert_eq!((trip.casts, trip.way_back, kept), counts, "{steps}");
        }
    }

    #[tokio::test]
    async fn fuel_in_the_tanks_of_a_section_that_is_cut_off_does_not_count_for_the_way_home() {
        let mut client = gmind_client::MockClient::new();
        client.set_default("list_cargo", serde_json::json!({"items": []}));
        client.set_default("get_vitals", serde_json::json!({"fuel": 1_000.0, "fuel_tanks": [
            {"module_id": 1, "fuel": 600.0, "online": true}, {"module_id": 2, "fuel": 400.0, "online": true},
        ]}));
        client.set_default("list_modules", serde_json::json!({"modules": [
            {"module_id": 1, "placement": {"section_id": 10}}, {"module_id": 2, "placement": {"section_id": 20}},
        ]}));
        let detach = r#"{"do": "detach_section", "section_id": 20, "confirm": true, "expected_sections_leaving": 1}"#;
        let (out, home) = (r#"{"do": "jump", "gate_to": "SYS-3"}"#, r#"{"do": "flight", "to": "home"}"#);
        // The jump and the three casts home take 680 kg and an escape 200 kg, and 1,000 kg are aboard.
        for (steps, goes) in [
            (format!("[{out}, {home}]"), true),
            (format!("[{out}, {detach}, {home}]"), false),
            (format!("[{out}, {home}, {detach}]"), true),
        ] {
            let options = options_for(&steps);
            let checked = crate::exec::cast::ensure_fuel_for_return(
                &mut client, "SYS-3", 170.0, 170.0, (Some(30_000_013), None), Some(1_000.0), &options,
            )
            .await;
            assert_eq!(checked.is_ok(), goes, "{steps}: {checked:?}");
            if let Err(refused) = checked {
                assert!(refused.to_string().contains("without the 400 kg in the tanks of the Section"), "{refused}");
            }
        }
        // What is detached at home is not missed on the way there, though no step names the system.
        let mut options = options_for(&format!(
            r#"[{{"do": "cast", "point": [9e9, 0.0, 0.0]}}, {{"do": "cast", "point": [0.0, 0.0, 0.0]}}, {detach}]"#
        ));
        std::sync::Arc::make_mut(&mut options.overlay).fuel.home_point = Some([0.0, 0.0, 0.0]);
        let landing = (options.overlay.fuel.home_system_id, Some([9e9, 0.0, 0.0]));
        let checked = crate::exec::cast::ensure_fuel_for_return(
            &mut client, "site", 170.0, 170.0, landing, Some(600.0), &options,
        )
        .await;
        assert!(checked.is_ok(), "{checked:?}");
    }

    #[test]
    fn mission_json_and_script_loader_parse_validate_and_forward_fuel_overrides() {
        let doc = crate::mission::parse_mission_doc_str(
            r#"{"format": 1, "fuel_reserve_kg": 0.0, "return_casts": 0, "steps": [{"do": "cast", "point": [1000000.0, 0.0, 0.0]}]}"#,
        )
        .unwrap();
        assert_eq!(doc.fuel_reserve_kg, Some(0.0));
        assert_eq!(doc.return_casts, Some(0));

        let err = crate::mission::parse_mission_doc_str(
            r#"{"format": 1, "fuel_reserve_kg": -10.0, "steps": [{"do": "cast", "point": [1000000.0, 0.0, 0.0]}]}"#,
        )
        .unwrap_err();
        assert!(format!("{err:#}").contains("fuel_reserve_kg"), "{err:#}");

        let default_doc = crate::mission::parse_mission_doc_str(
            r#"{"format": 1, "steps": [{"do": "cast", "point": [1000000.0, 0.0, 0.0]}]}"#,
        )
        .unwrap();
        assert_eq!(default_doc.fuel_reserve_kg, None);
        assert_eq!(default_doc.return_casts, None);

        let tmp = std::env::temp_dir().join(format!("gmind-fuel-override-{}.json", std::process::id()));
        std::fs::write(
            &tmp,
            r#"{"format": 1, "fuel_reserve_kg": 25.0, "return_casts": 0, "steps": [{"do": "cast", "point": [1000000.0, 0.0, 0.0]}]}"#,
        )
        .unwrap();
        let (src, args) = crate::script::load_script_or_json(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert!(src.contains("fuel_reserve_kg=args[\"fuel_reserve_kg\"]"), "{src}");
        assert!(src.contains("return_casts=args[\"return_casts\"]"), "{src}");
        assert_eq!(args["fuel_reserve_kg"], serde_json::json!(25.0));
        assert_eq!(args["return_casts"], serde_json::json!(0));
    }

    #[test]
    fn only_a_mission_whose_own_steps_lead_on_into_the_home_system_is_the_way_home() {
        use crate::arbiter::tests::goal_of;
        const HOME: u64 = 30_000_001;
        const MID: u64 = 30_000_002;
        const FAR: u64 = 30_000_003;
        let mut atlas = ghost_world::Atlas::default();
        atlas.record_gate_link(FAR, Some("FAR"), 30_000_004, Some("EDGE"), 1_000);
        atlas.record_gate_link(MID, Some("MID"), HOME, Some("HOME"), 1_000);
        let policy = FuelPolicy {
            home_system_id: Some(HOME),
            home_system_name: Some("HOME".into()),
            ..FuelPolicy::default()
        };
        let over_the_gap = r#"[{"do": "cast", "gate_to": "EDGE"}, {"do": "jump", "gate_to": "EDGE"},
            {"do": "laid_cast", "point": [0.0, 0.0, 9e12]}, {"do": "laid_cast", "system": "MID", "size_ls": 900},
            {"do": "jump", "gate_to": "HOME"}, {"do": "flight", "to": "home"}]"#;
        let there_and_back = r#"[{"do": "jump", "gate_to": "EDGE"}, {"do": "jump", "gate_to": "FAR"},
            {"do": "laid_cast", "system": "HOME", "size_ls": 900}]"#;
        let unnamed = r#"[{"do": "jump", "target": {"type": "Stargate"}}, {"do": "jump", "gate_to": "HOME"}]"#;
        let no_named_way = r#"[{"do": "jump", "gate_to": "EDGE"}, {"do": "flight", "to": "home"}]"#;
        for (steps, from, is_home) in [
            (over_the_gap, FAR, true),
            (over_the_gap, HOME, false),
            (there_and_back, FAR, false),
            (unnamed, FAR, false),
            (no_named_way, FAR, false),
        ] {
            let mut goal = goal_of(steps);
            assert_eq!(is_way_home(&goal, from, &policy, &atlas), is_home, "from {from}: {steps}");
            goal.was_home = true;
            assert!(!is_way_home(&goal, from, &policy, &atlas), "a round trip from home: {steps}");
        }
    }
}

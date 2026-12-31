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

        // Outbound jump + cast away from home: (1 + 1 + 4) * 170 + 200 = 1,220 kg (> 566 kg aboard).
        let away = goal_of(r#"[{"do": "jump", "target": {"type": "Gate-A"}}, {"do": "cast", "point": [1000000.0, 0.0, 0.0]}]"#);
        assert_eq!(estimate_goal_trip_fuel_kg(&away, &pol, &hr), 1_220.0);

        // Non-outbound missions (go_home, craft, resupply) are never gated.
        let home = goal_of(r#"[{"do": "flight", "to": "home"}]"#);
        assert_eq!(estimate_goal_trip_fuel_kg(&home, &pol, &hr), 0.0);
        let mut resupply = away.clone();
        resupply.id = FuelMaterialKind::Electrolysis.goal_id().into();
        assert_eq!(estimate_goal_trip_fuel_kg(&resupply, &pol, &hr), 0.0);

        // Mission overrides replace return_casts and fuel_reserve_kg, including zero.
        let mut zero_override = away.clone();
        zero_override.fuel_reserve_kg = Some(0.0);
        zero_override.return_casts = Some(0);
        assert_eq!(estimate_goal_trip_fuel_kg(&zero_override, &pol, &hr), 340.0);

        let mut custom_override = away.clone();
        custom_override.fuel_reserve_kg = Some(50.0);
        custom_override.return_casts = Some(1);
        assert_eq!(estimate_goal_trip_fuel_kg(&custom_override, &pol, &hr), 560.0);

        // Partial override: only fuel_reserve_kg set keeps policy return casts; only return_casts set keeps policy reserve.
        let mut only_reserve = away.clone();
        only_reserve.fuel_reserve_kg = Some(0.0);
        assert_eq!(estimate_goal_trip_fuel_kg(&only_reserve, &pol, &hr), 1_020.0);

        let mut only_casts = away.clone();
        only_casts.return_casts = Some(0);
        assert_eq!(estimate_goal_trip_fuel_kg(&only_casts, &pol, &hr), 540.0);

        // Way-home mission: default drops return casts to 0 while keeping escape reserve,
        // while explicit mission overrides win over way-home defaults.
        assert_eq!(estimate_goal_trip_fuel_kg_with_way_home(&away, &pol, &hr, true), 540.0);
        assert_eq!(estimate_goal_trip_fuel_kg_with_way_home(&zero_override, &pol, &hr, true), 340.0);
        let mut way_home_explicit = away.clone();
        way_home_explicit.return_casts = Some(2);
        way_home_explicit.fuel_reserve_kg = Some(50.0);
        assert_eq!(estimate_goal_trip_fuel_kg_with_way_home(&way_home_explicit, &pol, &hr, true), 730.0);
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

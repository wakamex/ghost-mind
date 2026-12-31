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
        let home = goal_of(r#"[{"do": "go_home"}]"#);
        assert_eq!(estimate_goal_trip_fuel_kg(&home, &pol, &hr), 0.0);
        let mut resupply = away.clone();
        resupply.id = FuelMaterialKind::Electrolysis.goal_id().into();
        assert_eq!(estimate_goal_trip_fuel_kg(&resupply, &pol, &hr), 0.0);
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
            {"do": "jump", "gate_to": "HOME"}, {"do": "go_home"}]"#;
        let there_and_back = r#"[{"do": "jump", "gate_to": "EDGE"}, {"do": "jump", "gate_to": "FAR"},
            {"do": "laid_cast", "system": "HOME", "size_ls": 900}]"#;
        let unnamed = r#"[{"do": "jump", "target": {"type": "Stargate"}}, {"do": "jump", "gate_to": "HOME"}]"#;
        let no_named_way = r#"[{"do": "jump", "gate_to": "EDGE"}, {"do": "go_home"}]"#;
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

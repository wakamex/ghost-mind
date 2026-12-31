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
}

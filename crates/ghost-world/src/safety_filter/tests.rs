#![allow(clippy::field_reassign_with_default)]

use super::*;

fn rock(id: &str, pos: Vec3, radius_m: f64, despawnable: bool) -> LiveOccluder {
    LiveOccluder {
        ball_id: id.to_owned(),
        name: if despawnable {
            "Salvageable Wreckage".to_owned()
        } else {
            "Ingot".to_owned()
        },
        pos,
        radius_m,
        despawnable,
        is_decor: false,
        exact_shade_point: None,
    }
}

#[test]
fn calibrated_injury_rate_matches_live_regimes() {
    let cal = SafetyCalibration::default();
    // Near 500 K: ~10.0 s/pt (live median 9.95 s/pt).
    let r500 = 1.0 / cal.injury_rate_pts_per_s(500.0, 500.0);
    assert!((r500 - 10.0).abs() < 0.1);
    // At 672.8 K sunlight equilibrium: ~5.1 s/pt (live Loss 6 was 5.85 s/pt; conservative!).
    let r673 = 1.0 / cal.injury_rate_pts_per_s(672.8, 500.0);
    assert!((4.5..5.9).contains(&r673), "got {r673}");
    // At 725 K (sunlight + Leap/beam): ~4.4 s/pt (live p50 5.43, p10 3.55).
    let r725 = 1.0 / cal.injury_rate_pts_per_s(725.0, 500.0);
    assert!((3.5..5.4).contains(&r725), "got {r725}");
}

#[test]
fn sunlit_dock_is_not_in_safe_set_and_triggers_undock_to_shade() {
    // Verified at Access Dock (observed telemetry): docked ship in sunlight heated to 568 K.
    let cal = SafetyCalibration::default();
    let mut st = WorldState::default();
    st.docked = true;
    st.external_k = 672.8;
    st.internal_k = 568.0;
    st.heat_grace = 0.75;
    st.thermal_salves = 0;
    st.sun_pos = [0.0, 0.0, -1.0e10];
    st.occluders.push(rock("ingot1", [20_000.0, 0.0, 0.0], 180.0, false));

    assert!(!is_in_safe_set(&st, &cal));
    assert!(!can_restart_or_stop(&st, &cal, false, false, true));

    let dec = evaluate_safety_filter(
        &st,
        &ProposedAction::PreemptibleStep { target_pos: None },
        &cal,
    );
    match dec {
        SafetyDecision::PreemptForBackup { backup, .. } => match backup.primitive {
            BackupPrimitive::Shade { undock_first, .. } => assert!(undock_first),
            other => panic!("expected Shade with undock_first, got {other:?}"),
        },
        other => panic!("expected PreemptForBackup from sunlit dock, got {other:?}"),
    }
}

#[test]
fn kill_zones_rank_emergency_cover_instead_of_burning_in_open_sun() {
    // When every reachable occluder sits inside a kill zone, certain heat death
    // must NOT beat a hypothetical ambush.
    let cal = SafetyCalibration::default();
    let mut st = WorldState::default();
    st.external_k = 672.8;
    st.internal_k = 560.0;
    st.heat_grace = 0.75;
    st.thermal_salves = 0;
    st.sun_pos = [0.0, 0.0, -1.0e10];
    st.occluders.push(rock("spar_kz", [15_000.0, 0.0, 0.0], 120.0, false));
    st.kill_zones.push(([15_000.0, 0.0, 0.0], PLAYER_KILL_ZONE_RADIUS_M));

    let backups = enumerate_backups(&st, &cal);
    let best = &backups[0];
    assert!(best.outcome.survived_to_safe);
    match &best.primitive {
        BackupPrimitive::Shade {
            occluder_ball_id,
            in_kill_zone,
            ..
        } => {
            assert_eq!(occluder_ball_id, "spar_kz");
            assert!(*in_kill_zone);
        }
        other => panic!("expected kill-zone Shade over open-sun Hold, got {other:?}"),
    }

    // Still hard-rejected as a nominal goal target!
    let nom = evaluate_safety_filter(
        &st,
        &ProposedAction::EngageLeap {
            target_pos: [15_000.0, 0.0, 0.0],
            target_ball_id: Some("spar_kz".to_owned()),
            target_in_shade: true,
        },
        &cal,
    );
    assert!(matches!(nom, SafetyDecision::RejectInfeasible { .. }));
}

#[test]
fn under_heavy_fire_away_then_shade_beats_hold_in_shade() {
    // Under 260 DPS Cutting Laser fire while sitting in shade, survival-time
    // ranking must pick AwayThenShade over Hold instead of tying on death.
    let cal = SafetyCalibration::default();
    let mut st = WorldState::default();
    st.external_k = SHADOW_TEMP_K;
    st.internal_k = 45.0;
    st.sun_pos = [0.0, 0.0, -1.0e10];
    st.occluders.push(rock("near_rock", [500.0, 0.0, 0.0], 150.0, false));
    st.occluders.push(rock("far_rock", [90_000.0, 0.0, 0.0], 200.0, false));
    st.threats = ThreatSnapshot {
        under_active_fire: true,
        observed_dps: 260.0,
        attacker_pos: Some([-1_200.0, 0.0, 0.0]),
        ..Default::default()
    };

    let dec = evaluate_safety_filter(
        &st,
        &ProposedAction::PreemptibleStep { target_pos: None },
        &cal,
    );
    match dec {
        SafetyDecision::PreemptForBackup { backup, .. } => {
            // Must NEVER pick Hold in shade under fire: either direct Leap to far_rock
            // (90 km out of range) or AwayThenShade escapes cleanly.
            assert!(
                !matches!(backup.primitive, BackupPrimitive::Hold),
                "must never pick Hold in shade under 260 DPS fire"
            );
            assert!(backup.outcome.survived_to_safe);
        }
        other => panic!("expected PreemptForBackup under fire, got {other:?}"),
    }

    // Now remove far_rock and push DPS to 450 (lethal within 2.7 s if staying put, even
    // challenging an escape): an active Leap escape (AwayThenShade or deep-shadow Leap >= 35 km
    // from attacker) must win, and AwayThenShade must STILL strictly outrank Hold!
    st.occluders.retain(|o| o.ball_id == "near_rock");
    st.hull_hp = 1_200.0;
    st.threats.observed_dps = 450.0;
    let backups = enumerate_backups(&st, &cal);
    let attacker = st.threats.attacker_pos.unwrap();
    let top_is_active_escape = match &backups[0].primitive {
        BackupPrimitive::AwayThenShade { .. } => true,
        BackupPrimitive::Shade {
            point,
            use_leap: true,
            ..
        } => dist(*point, attacker) >= 35_000.0,
        _ => false,
    };
    assert!(
        top_is_active_escape,
        "expected active Leap escape (AwayThenShade or >=35 km deep-shadow Leap) to beat Hold under extreme 450 DPS fire, got {:?}",
        backups[0].primitive
    );
    let away_idx = backups
        .iter()
        .position(|b| matches!(b.primitive, BackupPrimitive::AwayThenShade { .. }))
        .expect("AwayThenShade must be enumerated");
    let hold_idx = backups
        .iter()
        .position(|b| matches!(b.primitive, BackupPrimitive::Hold))
        .expect("Hold must be enumerated");
    assert!(
        away_idx < hold_idx,
        "AwayThenShade (idx {away_idx}) must strictly outrank Hold (idx {hold_idx}) under 450 DPS fire"
    );
}

#[test]
fn salvageable_wreckage_is_eligible_cover_and_small_debris_is_rejected() {
    // Salvageable Wreckage (radius 85 m) must NOT be filtered by name, while
    // 12 m debris / 14 m tank are rejected by `radius_m >= ship_radius_m + 5.0`.
    let cal = SafetyCalibration::default();
    let mut st = WorldState::default();
    st.ship_radius_m = 28.0;
    st.occluders.push(rock("wreck_big", [10_000.0, 0.0, 0.0], 85.0, true));
    st.occluders.push(rock("debris_12m", [2_000.0, 0.0, 0.0], 12.0, true));
    st.occluders.push(rock("tank_14m", [3_000.0, 0.0, 0.0], 14.0, true));

    let elig = eligible_occluders(&st, &cal);
    assert_eq!(elig.len(), 1);
    assert_eq!(elig[0].0.ball_id, "wreck_big");
}

#[test]
fn emergency_backup_ignores_60mj_escape_reserve_when_dying_in_sun() {
    // Neon E4: a ship in sunlight with only 45 MJ must still Leap 30 km to shade even
    // though only ~15 MJ remains on arrival (< 60 MJ proposer escape reserve).
    let cal = SafetyCalibration::default();
    let mut st = WorldState::default();
    st.external_k = 672.8;
    st.internal_k = 520.0;
    st.heat_grace = 0.45;
    st.cap_mj = 45.0;
    st.ship_params.cap_mj = 45.0;
    st.sun_pos = [0.0, 0.0, -1.0e10];
    st.occluders.push(rock("close_shade", [30_000.0, 0.0, 0.0], 150.0, false));

    // Proposer Leap to the same point MUST be rejected/preempted due to escape reserve,
    // while emergency backup Shade MUST certify and succeed with end_cap_mj < 60 MJ.
    let backups = enumerate_backups(&st, &cal);
    assert!(backups[0].outcome.certified, "got {:?}", backups[0]);
    assert!(backups[0].outcome.end_cap_mj < 30.0);
    assert!(matches!(
        backups[0].primitive,
        BackupPrimitive::Shade { use_leap: true, .. }
    ));
}

#[test]
fn beam_fire_mask_blocks_mining_with_player_within_5km() {
    // Fallback when 3D positions are not resolved: 5 km sphere mask still fails safe.
    let cal = SafetyCalibration::default();
    let mut st = WorldState::default();
    st.threats.nearest_player_m = Some(3_200.0);
    st.occluders.push(rock("rock1", [500.0, 0.0, 0.0], 150.0, false));

    let dec = evaluate_safety_filter(
        &st,
        &ProposedAction::StartMining {
            target_ball_id: "rock1".to_owned(),
            target_pos: Some([500.0, 0.0, 0.0]),
        },
        &cal,
    );
    assert!(matches!(dec, SafetyDecision::RejectInfeasible { .. }));
}

#[test]
fn deterministic_beam_corridor_allows_parked_player_behind_and_blocks_in_line_moving_or_swept() {
    let cal = SafetyCalibration::default();
    let mk_player = |name: &str, pos: Vec3, speed: f64| NearbyPlayer {
        ball_id: format!("pl_{name}"),
        name: name.to_owned(),
        pos,
        radius_m: 30.0,
        speed_mps: speed,
    };

    // 1. A player parked 2.5 km BEHIND us while we mine a Pitch rock 800 m ahead -> CLEAR!
    let behind = mk_player("Miner", [-2_500.0, 0.0, 0.0], 0.0);
    let v1 = check_beam_corridor([0.0, 0.0, 0.0], [800.0, 0.0, 0.0], None, std::slice::from_ref(&behind));
    assert!(v1.clear, "parked player behind us must NOT block mining: {v1:?}");

    // 2. A player parked 1.2 km off to the side (> 280 m clearance) -> CLEAR!
    let beside = mk_player("Miner", [400.0, 1_200.0, 0.0], 0.0);
    assert!(check_beam_corridor([0.0, 0.0, 0.0], [800.0, 0.0, 0.0], None, &[beside]).clear);

    // 3. A player parked on the far side of the rock (1,200 m > 800 + 50 + 280 = 1,130 m) -> CLEAR!
    let beyond = mk_player("Miner", [1_200.0, 0.0, 0.0], 0.0);
    assert!(check_beam_corridor([0.0, 0.0, 0.0], [800.0, 0.0, 0.0], None, &[beyond]).clear);

    // 4. Player sitting 150 m lateral to the beam segment (< 280 m required) -> BLOCKED!
    let in_line = mk_player("PilotB", [400.0, 150.0, 0.0], 0.0);
    let v4 = check_beam_corridor([0.0, 0.0, 0.0], [800.0, 0.0, 0.0], None, &[in_line]);
    assert!(!v4.clear);
    assert_eq!(v4.blocking_player.as_deref(), Some("PilotB"));

    // 5. Moving player (100 m/s) 450 m lateral (< 30 + 300 + 250 = 580 m dynamic buffer) -> BLOCKED!
    let moving = mk_player("FastMiner", [400.0, 450.0, 0.0], 100.0);
    assert!(!check_beam_corridor([0.0, 0.0, 0.0], [800.0, 0.0, 0.0], None, &[moving]).clear);

    // 6. Swept wedge (AimMining slewing from +Y to -Y across a player parked at +X 600 m) -> BLOCKED!
    let in_wedge = mk_player("PilotB", [600.0, 0.0, 0.0], 0.0);
    let v6 = check_beam_corridor(
        [0.0, 0.0, 0.0],
        [600.0, -500.0, 0.0],
        Some([600.0, 500.0, 0.0]),
        &[in_wedge],
    );
    assert!(!v6.clear, "slewing live beam across a parked player must be blocked");

    // 8. Short-range distance-scaled margin (Observed flight Spar + PilotA fixture, 2026-12-18 22:10 UTC):
    //    Spar centre at [100000, 0, 0], PilotA (radius 52 m, speed 0)
    //    parked 209 m away at [100168, -124, -19].
    //    Side-on cut from 300 m needs 52 + clamp(0.35*300, 120, 250) = 172 m (< 209 m) -> CLEAR!
    //    In-line cut toward PilotA has 209 - 50 = 159 m (< 172 m) -> BLOCKED!
    //    Moving PilotA (30 m/s) -> 52 + 90 + 120 = 262 m (> 209 m) -> BLOCKED!
    //    Long-range 2.7 km shot retains full 250 m static margin (52 + 250 = 302 m).
    let spar = [100_000.0, 0.0, 0.0];
    let pilot_a_pos = [100_168.0, -124.0, -19.0];
    let pilot_a = NearbyPlayer {
        ball_id: "pilot-a".to_owned(),
        name: "PilotA".to_owned(),
        pos: pilot_a_pos,
        radius_m: 52.0,
        speed_mps: 0.0,
    };
    // Side-on firing spot 300 m orthogonal to spar->pilot_a vector (in +Z).
    let ship_side = [spar[0], spar[1], spar[2] + 300.0];
    let v_side = check_beam_corridor(ship_side, spar, None, std::slice::from_ref(&pilot_a));
    assert!(
        v_side.clear,
        "side-on 300 m cut with parked PilotA 209 m from Spar should clear: {v_side:?}"
    );
    assert!((v_side.required_clearance_m - 172.0).abs() < 1.0);
    // Swept small aim adjustment (25 m on rock) side-on also clears, while sweeping toward PilotA blocks.
    let v_sweep_ok = check_beam_corridor(
        ship_side,
        [spar[0], spar[1], spar[2] - 20.0],
        Some(spar),
        std::slice::from_ref(&pilot_a),
    );
    assert!(v_sweep_ok.clear, "small side-on sweep should clear: {v_sweep_ok:?}");
    // In-line shot (ship on opposite side of Spar from PilotA, shooting straight toward PilotA).
    let to_pilot_a = normalize(sub(pilot_a_pos, spar)).unwrap();
    let ship_inline = sub(spar, scale(to_pilot_a, 300.0));
    let v_inline = check_beam_corridor(ship_inline, spar, None, std::slice::from_ref(&pilot_a));
    assert!(!v_inline.clear, "shooting directly through Spar toward PilotA must block");
    // Moving PilotA (30 m/s) blocks even side-on.
    let mut pilot_a_moving = pilot_a.clone();
    pilot_a_moving.speed_mps = 30.0;
    assert!(
        !check_beam_corridor(ship_side, spar, None, &[pilot_a_moving]).clear,
        "moving PilotA (30 m/s) must block 300 m side-on cut"
    );
    // Long 2.7 km shot retains full 250 m static margin (52 + 250 = 302 m).
    let v_long = check_beam_corridor(
        [0.0, 0.0, 0.0],
        [2_700.0, 0.0, 0.0],
        None,
        &[NearbyPlayer {
            ball_id: "pilot-b".to_owned(),
            name: "PilotB".to_owned(),
            pos: [2_700.0, 290.0, 0.0],
            radius_m: 52.0,
            speed_mps: 0.0,
        }],
    );
    assert!(!v_long.clear && (v_long.required_clearance_m - 302.0).abs() < 1e-6);

    // 7. Full PSF integration: Pitch rock with a player parked 2.5 km behind us -> ALLOW!
    let mut st = WorldState::default();
    st.threats.nearest_player_m = Some(2_500.0);
    st.nearby_players = vec![behind];
    st.occluders.push(rock("pitch1", [800.0, 0.0, 0.0], 150.0, false));
    st.occluders.push(rock("ingot_backup", [50_000.0, 0.0, 0.0], 180.0, false));
    let dec = evaluate_safety_filter(
        &st,
        &ProposedAction::StartMining {
            target_ball_id: "pitch1".to_owned(),
            target_pos: Some([800.0, 0.0, 0.0]),
        },
        &cal,
    );
    assert!(
        matches!(dec, SafetyDecision::Allow { .. }),
        "expected PSF Allow when a player is parked 2.5 km behind us, got {dec:?}"
    );
}

#[test]
fn n_minus_1_rule_requires_second_backup_when_cutting_sole_despawnable_cover() {
    // N-1 backup rule: harvesting the sole occluder in a 1-rock/1-wreck cluster requires
    // a second certified backup (e.g., reachable far Shade Leap).
    let cal = SafetyCalibration::default();
    let mut st = WorldState::default();
    st.external_k = 672.8;
    st.internal_k = 200.0;
    st.sun_pos = [0.0, 0.0, -1.0e10];
    st.occluders.push(rock("only_wreck", [500.0, 0.0, 0.0], 85.0, true));

    // With no second backup anywhere, starting to mine that sole wreck is rejected!
    let dec = evaluate_safety_filter(
        &st,
        &ProposedAction::StartMining {
            target_ball_id: "only_wreck".to_owned(),
            target_pos: Some([500.0, 0.0, 0.0]),
        },
        &cal,
    );
    assert!(matches!(dec, SafetyDecision::RejectInfeasible { .. }));

    // Add a second permanent rock 60 km away (reachable with cap): now N-1 passes!
    st.occluders.push(rock("backup_ingot", [60_000.0, 0.0, 0.0], 180.0, false));
    let dec2 = evaluate_safety_filter(
        &st,
        &ProposedAction::StartMining {
            target_ball_id: "only_wreck".to_owned(),
            target_pos: Some([500.0, 0.0, 0.0]),
        },
        &cal,
    );
    assert!(matches!(dec2, SafetyDecision::Allow { .. }));
}

#[test]
fn restart_gate_ignores_idle_known_hostile() {
    // An idle known hostile in the system must not block deploys/restarts.
    let cal = SafetyCalibration::default();
    let mut st = WorldState::default();
    st.threats.known_hostile_evade = true;
    assert!(!is_in_safe_set(&st, &cal));
    assert!(can_restart_or_stop(&st, &cal, false, false, true));
    // But active fire DOES block restart!
    st.threats.under_active_fire = true;
    assert!(!can_restart_or_stop(&st, &cal, false, false, true));
}

#[test]
fn pitch_four_neutral_miners_trigger_zero_evades_and_allow_step() {
    let cal = SafetyCalibration::default();
    let mut st = WorldState::default();
    st.external_k = SHADOW_TEMP_K;
    st.internal_k = 45.0;
    st.threats.nearest_player_m = Some(12_000.0); // neutral miners parked nearby, > 5 km
    st.occluders.push(rock("pitch_rock", [400.0, 0.0, 0.0], 160.0, false));

    let dec = evaluate_safety_filter(
        &st,
        &ProposedAction::PreemptibleStep { target_pos: None },
        &cal,
    );
    assert!(matches!(dec, SafetyDecision::Allow { .. }));
}

#[test]
fn must_allow_195km_leg_with_5_salves_and_0_salve_75km_wreck_hop() {
    let cal = SafetyCalibration::default();
    let mut st = WorldState::default();
    st.external_k = SHADOW_TEMP_K;
    st.internal_k = 45.0;
    st.sun_pos = [0.0, 0.0, -1.0e10];
    st.occluders.push(rock("origin_rock", [500.0, 0.0, 0.0], 150.0, false));
    st.occluders.push(rock("dest_ingot", [195_900.0, 0.0, 0.0], 180.0, false));

    // 195.9 km leg with 5 salves on starter ship (257.2 MJ cap, ~195 km uses ~195 MJ -> wait:
    // on starter ship, 195.9 km uses ~190 MJ leaving ~67 MJ >= ~55 MJ escape reserve).
    let dec195 = evaluate_safety_filter(
        &st,
        &ProposedAction::EngageLeap {
            target_pos: [195_900.0, 0.0, 0.0],
            target_ball_id: Some("dest_ingot".to_owned()),
            target_in_shade: true,
        },
        &cal,
    );
    assert!(
        matches!(dec195, SafetyDecision::Allow { .. }),
        "expected 195.9 km leg with 5 salves to be allowed, got {dec195:?}"
    );

    // 0-salve 75 km hop to verified Salvageable Wreckage shade (with N-1 permanent rock at origin).
    st.thermal_salves = 0;
    st.occluders.push(rock("wreck_75km", [75_000.0, 0.0, 0.0], 85.0, true));
    let dec75 = evaluate_safety_filter(
        &st,
        &ProposedAction::EngageLeap {
            target_pos: [75_000.0, 0.0, 0.0],
            target_ball_id: Some("wreck_75km".to_owned()),
            target_in_shade: true,
        },
        &cal,
    );
    assert!(
        matches!(dec75, SafetyDecision::Allow { .. }),
        "expected 0-salve 75 km wreck hop to be allowed, got {dec75:?}"
    );
}

#[test]
fn loss_regressions_psf_blocks_462km_cap_drop_and_life8_empty_cap_slingshot() {
    let cal = SafetyCalibration::default();
    let mut st = WorldState::default();
    st.sun_pos = [0.0, 0.0, -1.0e10];
    st.occluders.push(rock("origin", [500.0, 0.0, 0.0], 150.0, false));

    // 462 km Leap on starter cap (257.2 MJ): infeasible even from rested state!
    let dec462 = evaluate_safety_filter(
        &st,
        &ProposedAction::EngageLeap {
            target_pos: [462_000.0, 0.0, 0.0],
            target_ball_id: None,
            target_in_shade: true,
        },
        &cal,
    );
    assert!(matches!(dec462, SafetyDecision::RejectInfeasible { .. }));

    // Observed flight: Slingshot cast with low cap (40 MJ) into sunlit DistantSite where nearest
    // clean shade (Ingot) is 267 km away -> preempts to rest/recharge first!
    st.cap_mj = 40.0;
    st.ship_params.cap_mj = 40.0;
    let dec_sling = evaluate_safety_filter(
        &st,
        &ProposedAction::CastCommit {
            target_pos: None,
            landing_spread_m: 10_000.0,
            nearest_atlas_cover_m: Some(267_000.0),
            second_atlas_cover_m: Some(267_000.0),
            dest_external_k: 672.8,
            dest_external_k_known: true,
        },
        &cal,
    );
    assert!(
        !matches!(dec_sling, SafetyDecision::Allow { .. }),
        "must refuse low-cap Slingshot cast into sunlit DistantSite"
    );
}

#[test]
fn safety_chain_contacts_and_risk_envelope_behave_as_specified() {
    let cal = SafetyCalibration::default();
    let mut st = WorldState {
        observed_ms: 10_000,
        pos: [10_600.0, 0.0, 0.0],
        sun_pos: [0.0; 3],
        external_k: SHADOW_TEMP_K,
        internal_k: 45.0,
        hull_hp: 1_980.0,
        hull_max: 2_100.0,
        occluders: vec![rock("rock-1", [10_000.0, 0.0, 0.0], 300.0, false)],
        ..WorldState::default()
    };

    // Nominal in shade: Closed.
    assert!(chain(&st, &RiskEnvelope::default(), &cal).is_closed());

    // Contact 2: Player fire (npc_fire_only == false) NEVER closes even with hull_floor.
    st.threats.hull_damage_rose = true;
    st.threats.npc_fire_only = false;
    let floor_env = RiskEnvelope {
        hull_floor: Some(1_400.0),
        ..RiskEnvelope::default()
    };
    match chain(&st, &floor_env, &cal) {
        ChainState::Open { contact, plan, .. } => {
            assert_eq!(contact, SafetyContact::Hit);
            assert!(contact.drops_mission());
            assert!(plan.is_some());
        }
        other => panic!("player fire must open Hit even above hull_floor, got {other:?}"),
    }

    // Any hit or target lock NEVER closes even with hull_floor and npc_fire_only (2026-12-20 shale455).
    st.threats.npc_fire_only = true;
    st.threats.nearest_raider_m = Some(30_000.0);
    assert!(matches!(
        chain(&st, &floor_env, &cal),
        ChainState::Open { contact: SafetyContact::Hit, .. }
    ));

    // Passive NPC raider in the 15-40 km band IS relaxed by hull_floor when above floor.
    st.threats.hull_damage_rose = false;
    assert!(chain(&st, &floor_env, &cal).is_closed());

    // Passive strong NPC raider <= 15 km NEVER relaxes, even with hull_floor above floor.
    st.threats.nearest_raider_m = Some(14_500.0);
    assert!(matches!(
        chain(&st, &floor_env, &cal),
        ChainState::Open { contact: SafetyContact::Company, .. }
    ));

    // Once hull_hp drops to or below hull_floor, 15-40 km passive raider opens Company.
    st.threats.nearest_raider_m = Some(30_000.0);
    st.hull_hp = 1_350.0;
    assert!(matches!(
        chain(&st, &floor_env, &cal),
        ChainState::Open { contact: SafetyContact::Company, .. }
    ));

    // Contact 3: Company on NPC raider <= 40 km without hull_floor.
    st.hull_hp = 2_000.0;
    st.threats.hull_damage_rose = false;
    st.threats.npc_fire_only = false;
    assert!(matches!(
        chain(&st, &RiskEnvelope::default(), &cal),
        ChainState::Open { contact: SafetyContact::Company, .. }
    ));

    // Told to leave someone, it says whom.
    for (npc_fire_only, who) in [(true, "a raider"), (false, "a player")] {
        let mut told = st.clone();
        (told.threats.known_hostile_evade, told.threats.npc_fire_only) = (true, npc_fire_only);
        let state = chain(&told, &RiskEnvelope::default(), &cal);
        assert!(matches!(&state, ChainState::Open { reason, .. } if reason.starts_with(who)), "{state:?}");
    }

    // Contact 3: Company on parked_ok crowd or moving player within 25 km.
    st.threats.nearest_raider_m = None;
    st.nearby_players = vec![NearbyPlayer {
        ball_id: "p1".into(),
        name: "PilotA".into(),
        pos: [10_900.0, 0.0, 0.0],
        radius_m: 30.0,
        speed_mps: 0.0,
    }];
    let parked_one = RiskEnvelope {
        parked_ok: Some(1),
        ..RiskEnvelope::default()
    };
    assert!(chain(&st, &parked_one, &cal).is_closed());
    st.nearby_players[0].speed_mps = 20.0;
    assert!(matches!(
        chain(&st, &parked_one, &cal),
        ChainState::Open { contact: SafetyContact::Company, .. }
    ));
    st.nearby_players[0].speed_mps = 0.0;
    st.nearby_players.push(NearbyPlayer {
        ball_id: "p2".into(),
        name: "rciq".into(),
        pos: [11_000.0, 0.0, 0.0],
        radius_m: 30.0,
        speed_mps: 0.0,
    });
    assert!(matches!(
        chain(&st, &parked_one, &cal),
        ChainState::Open { contact: SafetyContact::Company, .. }
    ));

    // Injuries above max_shell alone open no contact.
    let shell_env = RiskEnvelope {
        max_shell: Some(30.0),
        ..RiskEnvelope::default()
    };
    st.nearby_players.clear();
    st.shell_points = 35.0;
    assert!(chain(&st, &shell_env, &cal).is_closed());

    // Contact 5: Cover (no feasible escape in sunlight with 0 occluders and 0 salves) -> plan = None.
    let mut doomed = WorldState {
        external_k: 672.8,
        internal_k: 650.0,
        heat_grace: 0.95,
        thermal_salves: 0,
        occluders: Vec::new(),
        atlas_shades: Vec::new(),
        ..WorldState::default()
    };
    doomed.ship_params.has_online_leap = false;
    match chain(&doomed, &RiskEnvelope::default(), &cal) {
        ChainState::Open { contact, plan, .. } => {
            assert_eq!(contact, SafetyContact::Cover);
            assert!(plan.is_none(), "Contact 5 Cover must return plan=None (stay put and alarm)");
        }
        other => panic!("expected Contact 5 Cover with plan=None, got {other:?}"),
    }

    // Regression (2026-12-20 20:24-20:34 UTC TestShipA sunlit-escape): sunlit at 680.9 K with
    // 0 salves and only 1 despawnable occluder fails N-1 Cover certification, so the mission
    // must drop (SafetyContact::Cover), AND the guard must still fly to that occluder's shade
    // instead of standing still in sunlight (plan=None) until the shell expires.
    let exposed_one_wreck = WorldState {
        pos: [0.0, 0.0, 0.0],
        sun_pos: [-1.0e10, 0.0, 0.0],
        external_k: 680.9,
        sunlit_external_k: 680.9,
        internal_k: 250.0,
        heat_grace: 0.0,
        thermal_salves: 0,
        occluders: vec![rock("wreck-1", [10_000.0, 0.0, 0.0], 350.0, true)],
        atlas_shades: Vec::new(),
        ..WorldState::default()
    };
    match chain(&exposed_one_wreck, &RiskEnvelope::default(), &cal) {
        ChainState::Open { contact, plan, .. } => {
            assert_eq!(contact, SafetyContact::Cover);
            let plan = plan.expect("sunlit Cover rejection with reachable shade must fly to shade");
            assert!(
                matches!(plan.primitive, BackupPrimitive::Shade { ref occluder_ball_id, .. } if occluder_ball_id == "wreck-1"),
                "expected Shade escape to wreck-1, got {:?}",
                plan.primitive
            );
        }
        other => panic!("expected Contact 5 Cover with Shade plan, got {other:?}"),
    }

    // Step max_shell honors salves_carry up to 70 when carrying >= 8 salves, while keeping
    // 30 as the default and refusing > 70 or < 8 salves.
    let mut salved_51 = WorldState {
        pos: [0.0, 0.0, 0.0],
        sun_pos: [-1.0e10, 0.0, 0.0],
        external_k: 680.9,
        sunlit_external_k: 680.9,
        internal_k: 120.0,
        heat_grace: 0.0,
        shell_points: 51.0,
        thermal_salves: 10,
        occluders: Vec::new(),
        atlas_shades: Vec::new(),
        ..WorldState::default()
    };
    assert!(
        matches!(chain(&salved_51, &RiskEnvelope::default(), &cal), ChainState::Open { contact: SafetyContact::Cover, .. }),
        "default max_shell (30) must still reject shell 51 in sunlight without shade"
    );
    let env_80 = RiskEnvelope { max_shell: Some(80.0), ..RiskEnvelope::default() };
    assert!(
        chain(&salved_51, &env_80, &cal).is_closed(),
        "step max_shell=80 must allow shell 51 via salves_carry (clamped to 85) with >= 8 salves"
    );
    salved_51.thermal_salves = 7;
    assert!(
        matches!(chain(&salved_51, &env_80, &cal), ChainState::Open { contact: SafetyContact::Cover, .. }),
        "fewer than 8 salves must still reject"
    );
    salved_51.thermal_salves = 10;
    salved_51.shell_points = 73.0;
    assert!(
        chain(&salved_51, &env_80, &cal).is_closed(),
        "shell 73 must pass with max_shell=80 and >= 8 salves"
    );
    salved_51.shell_points = 86.0;
    let env_95 = RiskEnvelope { max_shell: Some(95.0), ..RiskEnvelope::default() };
    assert!(
        matches!(chain(&salved_51, &env_95, &cal), ChainState::Open { contact: SafetyContact::Cover, .. }),
        "shell above 85 hard cap must still reject even with max_shell=95"
    );
}

#[test]
fn sublight_shade_crawl_charges_fire_only_within_weapon_range_of_attacker() {
    let cal = SafetyCalibration::default();
    let without_leap = LeapShipParams { has_online_leap: false, ..WorldState::default().ship_params };
    let far_rock = rock("bone", [0.0, 60_000.0, 0.0], 2_000.0, false);

    // 58 km from attacker_pos ([0,0,0]), crawling last ~4 km into shade at 62 km: zero crawl DPS.
    let far_state = WorldState {
        pos: [0.0, 58_000.0, 0.0],
        external_k: 24.0,
        sun_pos: [0.0, -1.0e10, 0.0],
        ship_params: without_leap.clone(),
        occluders: vec![far_rock],
        threats: ThreatSnapshot {
            under_active_fire: true,
            attacker_pos: Some([0.0; 3]),
            ..ThreatSnapshot::default()
        },
        ..WorldState::default()
    };
    let far_plan = enumerate_backups(&far_state, &cal)
        .into_iter()
        .find(|b| matches!(&b.primitive, BackupPrimitive::Shade { occluder_ball_id, .. } if occluder_ball_id == "bone"))
        .expect("bone shade candidate");
    assert!(far_plan.outcome.survived_to_safe, "58 km crawl away from shooter must survive: {far_plan:?}");
    assert_eq!(far_plan.outcome.hull_lost_frac, 0.0);

    // Crawl starting at 20 km from shooter into shade at 24 km (within 35 km weapon range): takes full DPS.
    let near_rock = rock("near", [0.0, 22_000.0, 0.0], 1_000.0, false);
    let near_state = WorldState {
        pos: [0.0, 20_000.0, 0.0],
        external_k: 24.0,
        sun_pos: [0.0, -1.0e10, 0.0],
        ship_params: without_leap.clone(),
        occluders: vec![near_rock],
        threats: ThreatSnapshot {
            under_active_fire: true,
            attacker_pos: Some([0.0; 3]),
            ..ThreatSnapshot::default()
        },
        ..WorldState::default()
    };
    let near_plan = enumerate_backups(&near_state, &cal)
        .into_iter()
        .find(|b| matches!(&b.primitive, BackupPrimitive::Shade { occluder_ball_id, .. } if occluder_ball_id == "near"))
        .expect("near shade candidate");
    assert!(!near_plan.outcome.survived_to_safe, "crawl inside weapon range must remain unsafe");
    assert!(near_plan.outcome.hull_lost_frac > 0.5);
}

#[test]
fn row3_heat_contact_opens_during_sunlit_leap_and_at_1000k_ceiling() {
    let cal = SafetyCalibration::default();
    let cover = rock("ingot", [0.0, 20_000.0, 0.0], 400.0, false);

    // Sunlit Leap at grace 0.65 (no salves) opens Heat before injuries start.
    let mut leaping_hot = WorldState {
        pos: [0.0, 0.0, 0.0],
        external_k: 672.8,
        internal_k: 650.0,
        heat_grace: 0.65,
        leaping: true,
        speed_mps: 2_078.0,
        thermal_salves: 0,
        sun_pos: [0.0, -1.0e10, 0.0],
        occluders: vec![cover.clone()],
        ..WorldState::default()
    };
    assert!(
        matches!(
            chain(&leaping_hot, &RiskEnvelope::default(), &cal),
            ChainState::Open { contact: SafetyContact::Heat, plan: Some(_), .. }
        ),
        "sunlit Leap at grace 0.65 with 0 salves must open Heat"
    );

    // Even with salves and low grace, internal_k past 1,000 K (hard thermal ceiling) opens Heat.
    leaping_hot.heat_grace = 0.20;
    leaping_hot.internal_k = 1_010.0;
    leaping_hot.thermal_salves = 5;
    assert!(
        matches!(
            chain(&leaping_hot, &RiskEnvelope::default(), &cal),
            ChainState::Open { contact: SafetyContact::Heat, plan: Some(_), .. }
        ),
        "internal_k >= 1,000 K must open Heat even with salves"
    );
}

#[test]
fn row4_strain_and_corruption_open_contact_and_respect_psyche_immune() {
    let cal = SafetyCalibration::default();
    let cover = rock("ingot", [0.0, 20_000.0, 0.0], 400.0, false);
    let base = WorldState {
        pos: [0.0, 0.0, 0.0],
        external_k: 2.7,
        internal_k: 50.0,
        sun_pos: [0.0, -1.0e10, 0.0],
        occluders: vec![cover],
        ..WorldState::default()
    };
    let raider = NearbyRaider {
        ball_id: "raider".into(),
        name: "Armilla".into(),
        distance_m: 50_000.0,
        attacking_me: true,
        targeting_me: true,
        pos: None,
    };
    let beside_it = WorldState { nearby_raiders: vec![raider], ..base.clone() };

    for (label, mutate) in [
        ("strain_grace", Box::new(|w: &mut WorldState| w.strain_grace = 0.3) as Box<dyn Fn(&mut WorldState)>),
        ("strain_triggered", Box::new(|w: &mut WorldState| w.strain_triggered = true)),
        ("corruption_armed", Box::new(|w: &mut WorldState| w.corruption_armed = true)),
        ("corruption_triggered", Box::new(|w: &mut WorldState| w.corruption_triggered = true)),
    ] {
        let mut st = beside_it.clone();
        mutate(&mut st);
        let res = chain(&st, &RiskEnvelope::default(), &cal);
        assert!(
            matches!(res, ChainState::Open { contact: SafetyContact::StrainAndCorruption, plan: Some(_), .. }),
            "{label} must open StrainAndCorruption with escape plan, got {res:?}"
        );
        // Corruption only drains once the raiders are left behind, but Strain comes from the place.
        st.nearby_raiders.clear();
        let is_closed = chain(&st, &RiskEnvelope::default(), &cal).is_closed();
        assert_eq!(is_closed, label.starts_with("corruption"), "{label} with nobody around");
    }

    // A change of system arms Strain as well, and takes it back within 8 s.
    let mut passing = base.clone();
    passing.strain_armed = true;
    passing.strain_grace = 0.17;
    assert!(chain(&passing, &RiskEnvelope::default(), &cal).is_closed());

    // Psyche Inoculation immunity suppresses Corruption without suppressing Strain.
    let mut immune = beside_it;
    immune.corruption_armed = true;
    immune.corruption_grace = 0.4;
    immune.corruption_immune = true;
    assert!(
        chain(&immune, &RiskEnvelope::default(), &cal).is_closed(),
        "Psyche-immune Corruption should keep chain closed"
    );
}

#[test]
fn row9_kill_zone_and_watcher_hazard_refuse_nominal_leap_and_preemptible_fly_to() {
    let cal = SafetyCalibration::default();
    let kz = [100_000.0, 0.0, 0.0];
    let watcher = [0.0, 300_000.0, 0.0];
    let st = WorldState {
        pos: [0.0, 0.0, 0.0],
        external_k: 2.7,
        internal_k: 40.0,
        sun_pos: [-1.0e10, 0.0, 0.0],
        occluders: vec![rock("home", [-500.0, 0.0, 0.0], 400.0, false)],
        kill_zones: vec![(kz, PLAYER_KILL_ZONE_RADIUS_M)],
        hazard_zones: vec![(watcher, 250_000.0)],
        ..WorldState::default()
    };

    // Nominal Leap into 25 km kill zone -> RejectInfeasible.
    let leap_kz = evaluate_safety_filter(
        &st,
        &ProposedAction::EngageLeap {
            target_pos: [110_000.0, 0.0, 0.0],
            target_ball_id: None,
            target_in_shade: true,
        },
        &cal,
    );
    assert!(matches!(leap_kz, SafetyDecision::RejectInfeasible { .. }), "got {leap_kz:?}");

    // Sublight fly_to (PreemptibleStep with target_pos) into 25 km kill zone -> RejectInfeasible.
    let fly_kz = evaluate_safety_filter(
        &st,
        &ProposedAction::PreemptibleStep {
            target_pos: Some([105_000.0, 0.0, 0.0]),
        },
        &cal,
    );
    assert!(matches!(fly_kz, SafetyDecision::RejectInfeasible { .. }), "got {fly_kz:?}");

    // Nominal Leap into 250 km Watcher hazard zone -> RejectInfeasible.
    let leap_watcher = evaluate_safety_filter(
        &st,
        &ProposedAction::EngageLeap {
            target_pos: [0.0, 150_000.0, 0.0],
            target_ball_id: None,
            target_in_shade: true,
        },
        &cal,
    );
    assert!(matches!(leap_watcher, SafetyDecision::RejectInfeasible { .. }), "got {leap_watcher:?}");
}

#[test]
fn row10_leap_certification_includes_crawl_and_blocks_zero_salve_while_allowing_five_salve_leg() {
    let cal = SafetyCalibration::default();
    // Starter StarterStation ship (2,078 m/s Leap, 257.2 MJ cap) on a capacitor-feasible 180 km sunlit
    // leg (~87 s Leap + decel + 1.5 km crawl = ~112 s in 672.8 K sunlight):
    // 0 salves exceeds heat grace during the leg+crawl -> rejected; 5 salves -> allowed.
    let dest = [0.0, 180_000.0, 0.0];
    let ingot = rock("ingot", [0.0, 179_500.0, 0.0], 400.0, false);
    let mut st = WorldState {
        pos: [0.0, 0.0, 0.0],
        external_k: 672.8,
        sunlit_external_k: 672.8,
        internal_k: 550.0,
        heat_grace: 0.15,
        thermal_salves: 0,
        sun_pos: [0.0, -1.0e10, 0.0],
        occluders: vec![ingot],
        ..WorldState::default()
    };
    let action = ProposedAction::EngageLeap {
        target_pos: dest,
        target_ball_id: Some("ingot".to_owned()),
        target_in_shade: true,
    };
    // Lives 8 & 9: 0 salves on long sunlit starter Leap + 1.5 km crawl -> refused.
    let zero_salve = evaluate_safety_filter(&st, &action, &cal);
    assert!(
        !matches!(zero_salve, SafetyDecision::Allow { .. }),
        "0-salve 180 km sunlit starter Leap must not be allowed: {zero_salve:?}"
    );

    // Observed flight: 5 Thermal Salves on the same 180 km sunlit starter Leap into shade -> Allowed.
    st.thermal_salves = 5;
    let five_salve = evaluate_safety_filter(&st, &action, &cal);
    assert!(
        matches!(five_salve, SafetyDecision::Allow { .. }),
        "5-salve 180 km sunlit starter Leap into verified shade should be allowed: {five_salve:?}"
    );
}

#[test]
fn row11_sunlit_empty_destination_refused_even_when_return_leap_is_feasible() {
    let cal = SafetyCalibration::default();
    let home_rock = rock("ingot", [0.0, 0.0, 0.0], 400.0, false);
    let stripped_field = [0.0, 96_000.0, 0.0];
    let mut st = WorldState {
        pos: [0.0, 500.0, 0.0],
        external_k: 2.7,
        sunlit_external_k: 672.8,
        internal_k: 45.0,
        sun_pos: [0.0, -1.0e10, 0.0],
        occluders: vec![home_rock],
        sunlit_empty_zones: vec![stripped_field],
        ..WorldState::default()
    };
    // Even with fast Twin Boosters (where a return Leap to Ingot is thermally trivial),
    // leaping to a known sunlit-empty trap must be rejected.
    st.ship_params.leap_speed_mps = 7_055.0;
    let decision = evaluate_safety_filter(
        &st,
        &ProposedAction::EngageLeap {
            target_pos: stripped_field,
            target_ball_id: None,
            target_in_shade: false,
        },
        &cal,
    );
    assert!(
        matches!(decision, SafetyDecision::RejectInfeasible { .. }),
        "sunlit-empty destination must be rejected: {decision:?}"
    );
}

#[test]
fn turn_speed_and_nose_heading_steer_heavy_ship_forward_under_fire() {
    let cal = SafetyCalibration::default();
    // 3,294 t 3-section Exclave ship facing +X, taking 160 DPS Cutting Laser fire at 1,000 HP.
    // Forward rock (+X, 120 km) takes ~0.5 s to align (~600 HP lost -> survives).
    // Rear rock (-X, 200 km) requires a 180 deg U-turn (~5.1 s + 3 s Leap = 8.1 s -> ~1,300 HP lost -> dies!).
    let fwd_rock = rock("rock-ahead", [120_000.0, 0.0, 0.0], 200.0, false);
    let rear_rock = rock("rock-behind", [-200_000.0, 0.0, 0.0], 200.0, false);
    let mut st = WorldState {
        pos: [0.0, 0.0, 0.0],
        forward: Some([1.0, 0.0, 0.0]),
        sun_pos: [0.0, -1.0e10, 0.0],
        external_k: 24.0,
        sunlit_external_k: 672.8,
        internal_k: 45.0,
        hull_hp: 1_000.0,
        hull_max: 2_100.0,
        occluders: vec![fwd_rock, rear_rock],
        threats: ThreatSnapshot {
            under_active_fire: true,
            attacker_pos: Some([0.0, 0.0, 0.0]),
            observed_dps: 160.0,
            ..Default::default()
        },
        ..WorldState::default()
    };
    st.ship_radius_m = 28.83;
    st.ship_params.mass_kg = 3_294_000.0;
    st.ship_params.agility = 2.1;
    st.ship_params.leap_speed_mps = 7_055.0;

    let ahead_s = estimate_align_seconds(&st, [120_000.0, 0.0, 0.0]);
    let right_angle_s = estimate_align_seconds(&st, [0.0, 120_000.0, 0.0]);
    let behind_s = estimate_align_seconds(&st, [-200_000.0, 0.0, 0.0]);
    assert!(ahead_s < 1.0, "aligned escape should take <1 s, got {ahead_s}");
    assert!(
        (3.3..=3.8).contains(&right_angle_s),
        "3,294 t Exclave 90-deg turn should be ~3.5 s, got {right_angle_s}"
    );
    assert!(
        (4.9..=5.3).contains(&behind_s),
        "3,294 t Exclave 180-deg turn should be ~5.1 s, got {behind_s}"
    );
    // A ship steered from a larger Section turns more slowly.
    let on_r02 = WorldState { turn_radius_m: 26.65, ..st.clone() };
    let behind_on_r02_s = estimate_align_seconds(&on_r02, [-200_000.0, 0.0, 0.0]);
    assert!(behind_on_r02_s > 2.0 * behind_s, "{behind_on_r02_s} s on a Section R02");

    let backups = enumerate_backups(&st, &cal);
    let best = &backups[0];
    assert!(best.outcome.survived_to_safe, "forward escape must survive: {best:?}");
    // First movement target (direct Shade point or AwayThenShade's first leg) must launch
    // forward along +X (0.5 s align) instead of making a fatal 5.1 s 180-deg U-turn into -X.
    let first_leg_pt = match &best.primitive {
        BackupPrimitive::Shade { point, .. } => *point,
        BackupPrimitive::AwayThenShade { escape_point, .. } => *escape_point,
        BackupPrimitive::Hold => panic!("must not Hold under 160 DPS fire"),
    };
    assert!(
        estimate_align_seconds(&st, first_leg_pt) < 1.5,
        "under heavy fire, first escape leg must launch along nose (<1.5 s align), got {:?}",
        best.primitive
    );
    // Confirm direct Shade to rock-behind (-X, 180 deg) loses far more hull / dies compared
    // to direct Shade to rock-ahead (+X, 0 deg).
    let shade_ahead = backups
        .iter()
        .find(|b| matches!(&b.primitive, BackupPrimitive::Shade { occluder_ball_id, .. } if occluder_ball_id == "rock-ahead"))
        .expect("shade rock-ahead");
    let shade_behind = backups
        .iter()
        .find(|b| matches!(&b.primitive, BackupPrimitive::Shade { occluder_ball_id, .. } if occluder_ball_id == "rock-behind"))
        .expect("shade rock-behind");
    assert!(
        shade_ahead.outcome.survived_to_safe && !shade_behind.outcome.survived_to_safe,
        "0.5 s forward Shade must survive while 5.1 s U-turn Shade dies at 1,000 HP: ahead={:?} behind={:?}",
        shade_ahead.outcome,
        shade_behind.outcome
    );

    // When shooter is unseen at `state.pos` and nose faces +Y, first escape leg must align
    // with +Y (`state.forward`), not an arbitrary hardcoded +X vector.
    let mut st_y = st.clone();
    st_y.forward = Some([0.0, 1.0, 0.0]);
    let best_y = &enumerate_backups(&st_y, &cal)[0];
    let first_y = match &best_y.primitive {
        BackupPrimitive::Shade { point, .. } => *point,
        BackupPrimitive::AwayThenShade { escape_point, .. } => *escape_point,
        BackupPrimitive::Hold => panic!("must not Hold under fire"),
    };
    assert!(
        estimate_align_seconds(&st_y, first_y) < 1.5,
        "unseen-shooter escape must launch along +Y nose, got {:?}",
        best_y.primitive
    );

    // When NOT under fire (Company), both survive with 0 hull loss, so farthest (-X, 200 km)
    // beats much closer (+X, 120 km); when two rocks are in the same 25 km reach band
    // (180 km behind vs 179 km ahead), pure departure time (`depart_s`) picks the 0.5 s ahead
    // rock over the 11.4 s U-turn!
    st.threats.under_active_fire = false;
    st.threats.known_hostile_evade = true;
    st.threats.known_hostile_pos = Some([0.0, 0.0, 0.0]);
    let company_backups = enumerate_backups(&st, &cal);
    let cid = match &company_backups[0].primitive {
        BackupPrimitive::Shade { occluder_ball_id, .. } => occluder_ball_id.as_str(),
        BackupPrimitive::AwayThenShade { shade_occluder_id, .. } => {
            shade_occluder_id.as_deref().unwrap_or("")
        }
        BackupPrimitive::Hold => panic!("must not Hold for hostile player"),
    };
    assert!(
        cid.starts_with("rock-behind"),
        "when not under fire, much farther clean shade (200 km vs 120 km) should still win, got {cid}"
    );

    let mut close_band = st.clone();
    close_band.occluders = vec![
        rock("rock-ahead-179", [179_000.0, 0.0, 0.0], 200.0, false),
        rock("rock-behind-180", [-180_000.0, 0.0, 0.0], 200.0, false),
    ];
    let band_best = &enumerate_backups(&close_band, &cal)[0];
    let band_first_pt = match &band_best.primitive {
        BackupPrimitive::Shade { point, .. } => *point,
        BackupPrimitive::AwayThenShade { escape_point, .. } => *escape_point,
        BackupPrimitive::Hold => panic!("must not Hold for hostile player"),
    };
    assert!(
        estimate_align_seconds(&close_band, band_first_pt) < 1.5,
        "within the same 25 km reach band, faster departure (0.5 s vs 5.1 s) must beat 1 extra km, got {:?}",
        band_best.primitive
    );
}

#[test]
fn shade_at_the_other_end_of_the_system_is_no_escape_and_costs_no_time() {
    // Cold Stargate landing at 73 K, every known shade 1.38 Tm off.
    let cal = SafetyCalibration::default();
    let mut st = WorldState::default();
    st.ship_params.has_online_leap = true;
    st.pos = [-1.272e12, 0.0, -5.3e11];
    st.atlas_shades = vec![[-1.99e9, 5.6e8, 1.63e10]; 6];
    st.external_k = 73.0;
    st.sunlit_external_k = 73.0;
    st.internal_k = 82.0;
    st.cap_mj = 257.0;
    st.fuel_kg = 1_100.0;
    let started = std::time::Instant::now();
    let decision = evaluate_safety_filter(&st, &ProposedAction::PreemptibleStep { target_pos: None }, &cal);
    assert!(matches!(decision, SafetyDecision::Allow { .. }), "{decision:?}");
    assert!(enumerate_backups(&st, &cal).iter().all(|plan| matches!(plan.primitive, BackupPrimitive::Hold)));
    assert!(started.elapsed().as_secs_f64() < 2.0, "{:?}", started.elapsed());
}

/// The places that the backups of a ship in the sun lead to, the best first.
fn shades_to_go_to(st: &WorldState) -> Vec<Vec3> {
    let plans = enumerate_backups(st, &SafetyCalibration::default());
    let point = |plan: &BackupPlan| match plan.primitive {
        BackupPrimitive::Shade { point, in_kill_zone: false, .. } => Some(point),
        _ => None,
    };
    let mut places: Vec<Vec3> = Vec::new();
    for place in plans.iter().filter_map(point) {
        // Each has a plan with salves and one without.
        if !places.contains(&place) {
            places.push(place);
        }
    }
    places
}

#[test]
fn a_heavy_ship_takes_longer_to_get_going() {
    let mut st = WorldState { pos: [1.0e11 + 300.0, 2_000.0, 0.0], sun_pos: [0.0; 3], ..WorldState::default() };
    st.occluders = vec![rock("rock", [1.0e11, 0.0, 0.0], 90.0, false)];
    let took_s = [1.0e6, 3.0e6].map(|mass_kg| {
        st.ship_params.mass_kg = mass_kg;
        let plans = enumerate_backups(&st, &SafetyCalibration::default());
        let shade = plans.iter().find(|plan| matches!(plan.primitive, BackupPrimitive::Shade { .. }));
        shade.unwrap().outcome.time_to_safe_s
    });
    assert!(took_s[1] - took_s[0] > 4.0, "{took_s:?} s");
}

#[test]
fn a_leap_is_planned_with_the_flight_back_after_a_miss() {
    let mut st = WorldState { sun_pos: [0.0; 3], cap_mj: 250.0, ..WorldState::default() };
    let ship = &mut st.ship_params;
    (ship.has_online_leap, ship.leap_speed_mps, ship.cruise_speed_mps) = (true, 7_000.0, 70.0);
    st.occluders = vec![rock("rock", [1.0e11, 0.0, 0.0], 90.0, false)];
    // Along the shade, across it at an angle, and straight across: 500 m take 7.1 s.
    for (behind_m, beside_m, back_s) in [(-50_000.0, 0.0, 0.0), (0.0, 5_000.0, 2.3), (0.0, 60_000.0, 7.1)] {
        st.pos = [1.0e11 + behind_m, beside_m, 0.0];
        let plans = enumerate_backups(&st, &SafetyCalibration::default());
        let into_shade = |plan: &BackupPlan| match plan.primitive {
            BackupPrimitive::Shade { point, .. } => Some((point, plan.outcome.time_to_safe_s)),
            _ => None,
        };
        let (point, takes_s) = plans.iter().find_map(into_shade).unwrap();
        let leg = simulate_leap_leg(&st.ship_params, dist(st.pos, point), 1_500.0, 0.8, false);
        let flies_back_s = takes_s - estimate_align_seconds(&st, point) - leg.hold_s - leg.decel_s;
        assert!((flies_back_s - back_s).abs() < 0.1, "from {behind_m}, {beside_m}: {flies_back_s:.2} s");
    }
}

#[test]
fn a_ship_enters_a_shade_where_it_gets_there_soonest() {
    let (star, rock_at) = ([0.0; 3], [1.0e11, 0.0, 0.0]);
    let (body, point) = (rock("rock", rock_at, 175.0, false), add(rock_at, [300.0, 0.0, 0.0]));
    let mut st = WorldState { sun_pos: star, cap_mj: 250.0, ..WorldState::default() };
    let ship = &mut st.ship_params;
    (ship.has_online_leap, ship.leap_speed_mps, ship.cruise_speed_mps) = (true, 7_000.0, 70.0);
    // How far behind the rock the ship is and how far beside its shade, and where it goes. The way from 5 km beside
    // it is 15.8 km long.
    for (behind_m, beside_m, goes_m) in [
        (10_000.0, 5_000.0, 25_000.0),
        (300.0, 5_000.0, 15_300.0),
        (300.0, 1_000.0, 7_300.0),
        (300.0, 500.0, 300.0),
        (-50_000.0, 5_000.0, 2_300.0),
        (300.0, 60_000.0, 2_300.0),
        (90_000.0, 5_000.0, 50_300.0),
    ] {
        st.pos = add(rock_at, [behind_m, beside_m, 0.0]);
        let goes = sub(st.way_into_shade(point, Some(&body)), rock_at);
        assert!(dist(goes, [goes_m, 0.0, 0.0]) < 1.0, "from {behind_m}, {beside_m}: {goes:?}");
    }
    // Two stars leave it dark only close by, and whoever does not know the rock does not know how far.
    st.suns = vec![[0.0, 0.0, 1.0e9], [0.0, 0.0, -1.0e9]];
    let known = Some(&body);
    for (behind_m, body, goes_m) in [(5_000.0, known, 5_000.0), (30_000.0, known, 300.0), (5_000.0, None, 300.0)] {
        st.pos = add(rock_at, [behind_m, 5_000.0, 0.0]);
        let goes = sub(st.way_into_shade(point, body), rock_at);
        assert!(dist(goes, [goes_m, 0.0, 0.0]) < 60.0, "from {behind_m}: {goes:?}");
    }
    st.suns.clear();
    // By sublight it goes straight across, and need not stay clear of the rock.
    for (has_online_leap, cap_mj) in [(false, 250.0), (true, 30.0)] {
        (st.ship_params.has_online_leap, st.cap_mj) = (has_online_leap, cap_mj);
        for (behind_m, goes_m) in [(-50_000.0, 300.0), (10_000.0, 10_000.0)] {
            st.pos = add(rock_at, [behind_m, 5_000.0, 0.0]);
            let goes = sub(st.way_into_shade(point, Some(&body)), rock_at);
            assert!(dist(goes, [goes_m, 0.0, 0.0]) < 1.0, "from {behind_m}: {goes:?}");
        }
    }
}

#[test]
fn a_coasting_ship_goes_to_the_shade_nearest_to_where_it_would_come_to_rest() {
    let mut st = WorldState { pos: [1.0e11, 0.0, 0.0], sun_pos: [0.0; 3], ..WorldState::default() };
    st.ship_params.has_online_leap = true;
    let beside = |z: f64| [1.0e11 - 300.0, 0.0, z];
    let (behind, ahead) = (beside(-12_000.0), beside(22_500.0));
    st.occluders = vec![rock("behind", behind, 175.0, false), rock("ahead", ahead, 175.0, false)];
    // At 6 km/s it would come to rest 22 km on, which leaves it 500 m to fly.
    for (mps, goes_to, leaps) in [(0.0, "behind", true), (6_000.0, "ahead", false), (-6_000.0, "behind", true)] {
        st.vel = [0.0, 0.0, mps];
        let ways = enumerate_backups(&st, &SafetyCalibration::default());
        let first = ways.iter().find_map(|way| match &way.primitive {
            BackupPrimitive::Shade { occluder_ball_id: id, use_leap, .. } => Some((id.as_str(), *use_leap)),
            _ => None,
        });
        assert_eq!(first, Some((goes_to, leaps)), "at {mps} m/s");
    }
}

#[test]
fn a_ship_that_coasts_in_shade_stays_there() {
    let mut st = WorldState { pos: [1.0e11, 0.0, 0.0], sun_pos: [0.0; 3], ..WorldState::default() };
    (st.external_k, st.sunlit_external_k) = (2.7, 666.0);
    // It is far down the shadow of one rock and close behind the other.
    let behind = |off_m: f64, z: f64| [1.0e11 - off_m, 0.0, z];
    let (far, near) = (behind(20_000.0, 0.0), behind(300.0, 100.0));
    st.occluders = vec![rock("far", far, 90.0, false), rock("near", near, 90.0, false)];
    for (mps, internal_k) in [(0.0, 560.0), (13.0, 480.0), (60.0, 560.0), (60.0, 300.0)] {
        (st.vel, st.speed_mps, st.internal_k) = ([0.0, 0.0, mps], mps, internal_k);
        let ChainState::Closed { best_backup, .. } =
            chain(&st, &RiskEnvelope::default(), &SafetyCalibration::default())
        else {
            panic!("nothing threatens it");
        };
        assert!(best_backup.outcome.is_hold, "{mps} m/s, {internal_k} K: {best_backup:?}");
    }
}

#[test]
fn a_coasting_ship_leaps_to_a_shade_that_it_would_not_reach() {
    let mut st = WorldState { pos: [1.0e11, 0.0, 0.0], sun_pos: [0.0; 3], ..WorldState::default() };
    (st.external_k, st.sunlit_external_k, st.internal_k) = (666.0, 666.0, 480.0);
    (st.vel, st.speed_mps) = ([0.0, 0.0, 1_200.0], 1_200.0);
    // It comes to rest 4.4 km on, 4.5 km before the one ahead: a minute without the Leap.
    let beside = |z: f64| [1.0e11 - 300.0, 0.0, z];
    st.occluders = vec![rock("ahead", beside(8_900.0), 90.0, false), rock("far", beside(-24_000.0), 90.0, false)];
    let first = |plan: &BackupPlan| match &plan.primitive {
        BackupPrimitive::Shade { occluder_ball_id, use_leap, .. } => (occluder_ball_id.clone(), *use_leap),
        other => panic!("{other:?}"),
    };
    let cal = SafetyCalibration::default();
    let ways = enumerate_backups(&st, &cal);
    assert_eq!(first(&ways[0]), ("ahead".to_owned(), true), "{ways:?}");
    let (ChainState::Closed { best_backup: way, .. } | ChainState::Open { plan: Some(way), .. }) =
        chain(&st, &RiskEnvelope::default(), &cal)
    else {
        panic!("it knows of two ways");
    };
    assert_eq!(first(&way), first(&ways[0]));
}

#[test]
fn a_shade_that_was_none_is_none_farther_behind_the_same_thing() {
    let point = [1.0e11, 0.0, 0.0];
    let mut st = WorldState { sun_pos: [0.0; 3], ..WorldState::default() };
    for (tried, is_none) in [
        ([20_000.0, 0.0, 0.0], true),
        ([-20_000.0, 5.0, 0.0], true),
        ([20_000.0, 15.0, 0.0], false),
        ([60_000.0, 0.0, 0.0], false),
    ] {
        st.no_shade = vec![add(point, tried)];
        assert_eq!(st.gives_no_shade(point), is_none, "{tried:?}");
    }
}

#[test]
fn a_place_that_gave_no_shade_is_left_out_and_so_is_one_near_people_the_ship_leaves() {
    let mut st = WorldState::default();
    // By sublight it goes straight across to each.
    (st.sun_pos, st.ship_params.has_online_leap) = ([-1.0e10, 0.0, 0.0], false);
    (st.external_k, st.sunlit_external_k, st.internal_k) = (673.0, 673.0, 400.0);
    st.occluders = (1..=8).map(|n| rock(&format!("rock-{n}"), [0.0, 1_000.0 * f64::from(n), 0.0], 60.0, false)).collect();
    let remembered = [0.0, -2_000.0, 0.0];
    st.atlas_shades = vec![remembered];
    let all = shades_to_go_to(&st);
    assert!(all.contains(&remembered), "{all:?}");
    // Another one takes the place of the one ruled out, also among the nearest.
    st.no_shade = vec![add(all[0], [0.0, 3.0, 0.0]), remembered];
    let left = shades_to_go_to(&st);
    assert!(!left.contains(&all[0]) && !left.contains(&remembered), "{left:?}");
    assert_eq!(left.len(), all.len() - 1, "{left:?}");
    // All of them are near players it met, which only counts while it gets away from them.
    st.recent_contacts = vec![([0.0; 3], 60.0)];
    assert_eq!(shades_to_go_to(&st), left);
    st.leaves_contacts = true;
    assert_eq!(shades_to_go_to(&st), Vec::<Vec3>::new());
    // Nor does it fly past them.
    st.occluders = vec![rock("far", [0.0, 100_000.0, 0.0], 60.0, false)];
    for (contact, shades) in [
        ([10_000.0, 50_000.0, 0.0], 0),
        ([40_000.0, 50_000.0, 0.0], 1),
        // Right behind it, so that it only gets away from them.
        ([0.0, -5_000.0, 0.0], 1),
    ] {
        st.recent_contacts = vec![(contact, 60.0)];
        assert_eq!(shades_to_go_to(&st).len(), shades, "{contact:?}");
    }
}

#[test]
fn a_far_shade_is_reached_by_recharging_on_salves_first() {
    // The trip to HotSite: 160 km from the nearest shade, 103 of 257 MJ left on arrival.
    let cal = SafetyCalibration::default();
    let mut st = WorldState::default();
    st.ship_params.has_online_leap = true;
    st.ship_params.leap_speed_mps = 2_078.0;
    st.ship_params.cap_max_mj = 257.0;
    st.pos = [0.0; 3];
    st.atlas_shades = vec![[160_000.0, 0.0, 0.0]];
    st.external_k = 673.0;
    st.sunlit_external_k = 673.0;
    st.internal_k = 400.0;
    st.cap_mj = 103.0;
    st.fuel_kg = 850.0;
    st.thermal_salves = 20;
    let judge = |st: &WorldState| evaluate_safety_filter(st, &ProposedAction::PreemptibleStep { target_pos: None }, &cal);
    let SafetyDecision::Allow { best_backup, .. } = judge(&st) else { panic!("{:?}", judge(&st)) };
    let needed = best_backup.recharge_to_mj.expect("a recharge");
    assert!((150.0..190.0).contains(&needed) && best_backup.outcome.salves_used >= 4, "{best_backup:?}");
    // With few salves, or under fire, waiting in the sun is no way home.
    st.thermal_salves = 4;
    assert!(!matches!(judge(&st), SafetyDecision::Allow { .. }));
    st.thermal_salves = 20;
    st.threats.under_active_fire = true;
    assert!(enumerate_backups(&st, &cal).iter().all(|plan| plan.recharge_to_mj.is_none()));
    // With the charge aboard it goes at once.
    st.threats.under_active_fire = false;
    st.cap_mj = 250.0;
    let SafetyDecision::Allow { best_backup, .. } = judge(&st) else { panic!("{:?}", judge(&st)) };
    assert_eq!(best_backup.recharge_to_mj, None);
}

#[test]
fn a_long_trip_on_salves_stays_certified_all_the_way() {
    // Out to HotSite and the look round there, as the ship flew it on 2026-12-19.
    let cal = SafetyCalibration::default();
    let mut st = WorldState::default();
    st.ship_params.has_online_leap = true;
    st.ship_params.leap_speed_mps = 2_078.0;
    st.ship_params.cap_max_mj = 257.0;
    st.atlas_shades = vec![[0.0; 3], [0.0, 61_000.0, 0.0]];
    (st.external_k, st.sunlit_external_k, st.fuel_kg, st.thermal_salves) = (673.0, 673.0, 850.0, 26);
    st.forward = Some([1.0, 0.0, 0.0]);
    for second in 0..=110 {
        let t = second as f64;
        let flying = t < 77.0;
        st.pos = [(t * 2_078.0).min(160_000.0), 0.0, 0.0];
        st.vel = [if flying { 2_078.0 } else { 0.0 }, 0.0, 0.0];
        (st.speed_mps, st.leaping) = (st.vel[0], flying);
        st.cap_mj = 257.0 - 2.0 * t.min(77.0);
        st.internal_k = 690.0 - 680.0 * (-t / 45.0).exp();
        st.heat_grace = ((t - 50.0) / 85.0).clamp(0.0, 0.5);
        let judged = chain(&st, &RiskEnvelope::default(), &cal);
        assert!(judged.is_closed(), "{second} s: {judged:?}");
    }
}

#[test]
fn under_fire_in_the_sun_a_charged_ship_leaves_for_a_far_shade() {
    // HotSite, 2026-12-19 08:31:40: an attacker 20 km off, the nearest shade 160 km away.
    let cal = SafetyCalibration::default();
    let mut st = WorldState::default();
    st.ship_params.has_online_leap = true;
    st.ship_params.leap_speed_mps = 2_078.0;
    st.ship_params.cap_max_mj = 257.0;
    st.atlas_shades = vec![[160_000.0, 0.0, 0.0]];
    (st.external_k, st.sunlit_external_k, st.internal_k) = (673.0, 673.0, 713.0);
    (st.cap_mj, st.fuel_kg, st.thermal_salves) = (209.0, 800.0, 20);
    st.threats.under_active_fire = true;
    st.threats.attacking_me = true;
    st.threats.known_hostile_evade = true;
    st.threats.attacker_pos = Some([-19_900.0, 0.0, 0.0]);
    st.threats.known_hostile_pos = st.threats.attacker_pos;
    let plans = enumerate_backups(&st, &cal);
    assert!(!matches!(plans[0].primitive, BackupPrimitive::Hold), "{:#?}", plans);
}

#[test]
fn with_salves_the_ship_may_leap_where_no_shade_is_known() {
    // The sunlit landing at the DistantSite after a server restart.
    let cal = SafetyCalibration::default();
    let mut st = WorldState::default();
    st.ship_params.has_online_leap = true;
    st.ship_params.leap_speed_mps = 2_078.0;
    st.ship_params.cap_max_mj = 257.0;
    (st.external_k, st.sunlit_external_k, st.internal_k) = (673.0, 673.0, 400.0);
    (st.cap_mj, st.fuel_kg, st.thermal_salves) = (257.0, 800.0, 20);
    let leap = ProposedAction::EngageLeap { target_pos: [190_000.0, 0.0, 0.0], target_ball_id: None, target_in_shade: false };
    let allowed = |st: &WorldState| matches!(evaluate_safety_filter(st, &leap, &cal), SafetyDecision::Allow { .. }) && chain(st, &RiskEnvelope::default(), &cal).is_closed();
    assert!(allowed(&st), "{:?}", evaluate_safety_filter(&st, &leap, &cal));
    let way_out = |st: &WorldState| match evaluate_safety_filter(st, &ProposedAction::PreemptibleStep { target_pos: None }, &cal) {
        SafetyDecision::Allow { best_backup, .. } => best_backup.primitive,
        other => panic!("{other:?}"),
    };
    assert_eq!(way_out(&st), BackupPrimitive::Hold);
    // A wreck 20 km off is shade, though not certified while it is the only one and may vanish.
    let wreck = LiveOccluder { ball_id: "w".into(), name: "Salvageable Wreckage".into(), pos: [20_000.0, 0.0, 0.0], radius_m: 300.0, despawnable: true, is_decor: false, exact_shade_point: None };
    st.occluders.push(wreck);
    assert!(matches!(way_out(&st), BackupPrimitive::Shade { .. }), "{:?}", way_out(&st));
    st.occluders.clear();
    st.thermal_salves = 7;
    assert!(!allowed(&st));
    (st.thermal_salves, st.shell_points) = (20, 45.0);
    assert!(!allowed(&st));
    // Explicit step max_shell up to 85 allows a heal mission at shell 73 with >= 8 salves,
    // while still blocking above 85 (even if step requests 95).
    st.shell_points = 73.0;
    st.max_salve_shell = Some(80.0);
    assert!(matches!(evaluate_safety_filter(&st, &leap, &cal), SafetyDecision::Allow { .. }));
    st.shell_points = 86.0;
    st.max_salve_shell = Some(95.0);
    assert!(!matches!(evaluate_safety_filter(&st, &leap, &cal), SafetyDecision::Allow { .. }));
    st.max_salve_shell = None;
    // Explicit step min_salves=2 allows sunlit legs at fresh shell 0 with 2 salves,
    // rejects 0 salves, and still requires 8 salves once shell > 30.
    st.shell_points = 0.0;
    st.thermal_salves = 2;
    st.min_salves_explore = Some(2);
    assert!(matches!(evaluate_safety_filter(&st, &leap, &cal), SafetyDecision::Allow { .. }));
    st.thermal_salves = 0;
    assert!(!matches!(evaluate_safety_filter(&st, &leap, &cal), SafetyDecision::Allow { .. }));
    // Explicit step min_salves=0 allows a cold-start sunlit sortie (e.g. Pitch shade -> HotSite
    // 181 km at 2,078 m/s) ONLY while shell < 10, and blocks once shell >= 10.
    st.min_salves_explore = Some(0);
    st.shell_points = 6.0;
    st.external_k = 2.7;
    st.internal_k = 25.0;
    st.heat_grace = 0.0;
    st.heat_triggered = false;
    st.sunlit_external_k = 672.8;
    let hot_site_leap = ProposedAction::EngageLeap {
        target_pos: [180_900.0, 0.0, 0.0],
        target_in_shade: false,
        target_ball_id: None,
    };
    assert!(
        matches!(evaluate_safety_filter(&st, &hot_site_leap, &cal), SafetyDecision::Allow { .. }),
        "min_salves=0 at shell 6 from cold shade must allow 181 km HotSite sortie: {:?}",
        evaluate_safety_filter(&st, &hot_site_leap, &cal)
    );
    st.shell_points = 10.0;
    assert!(
        !matches!(evaluate_safety_filter(&st, &hot_site_leap, &cal), SafetyDecision::Allow { .. }),
        "min_salves=0 must reject once shell >= 10"
    );
    st.min_salves_explore = Some(2);
    st.thermal_salves = 2;
    st.shell_points = 35.0;
    st.max_salve_shell = Some(80.0);
    assert!(!matches!(evaluate_safety_filter(&st, &leap, &cal), SafetyDecision::Allow { .. }));
    st.min_salves_explore = None;
    st.max_salve_shell = None;
    (st.shell_points, st.threats.under_active_fire) = (5.0, true);
    assert!(!allowed(&st));
}

#[test]
fn a_shade_near_a_known_raider_is_not_safe_cover() {
    let cal = SafetyCalibration::default();
    let rock = |id: &str, y: f64| LiveOccluder {
        ball_id: id.to_owned(),
        name: "Spar".to_owned(),
        pos: [0.0, y, 0.0],
        radius_m: 1_000.0,
        despawnable: false,
        is_decor: false,
        exact_shade_point: None,
    };
    let mut st = WorldState {
        pos: [0.0, 0.0, 0.0],
        sun_pos: [-1.0e10, 0.0, 0.0],
        external_k: 24.0,
        sunlit_external_k: 24.0,
        occluders: vec![rock("near", 50_000.0), rock("far", -50_000.0)],
        threats: ThreatSnapshot { known_hostile_evade: true, nearest_raider_m: Some(10_000.0), ..Default::default() },
        ..Default::default()
    };
    st.nearby_raiders.push(NearbyRaider {
        ball_id: "r1".into(),
        name: "Frail Mycena".into(),
        distance_m: 10_000.0,
        attacking_me: false,
        targeting_me: false,
        pos: Some([0.0, 50_000.0, 0.0]),
    });
    let plans = enumerate_backups(&st, &cal);
    let best_shade = |id: &str| {
        plans
            .iter()
            .filter(|p| matches!(&p.primitive, BackupPrimitive::Shade { occluder_ball_id, .. } if occluder_ball_id == id))
            .max_by(|a, b| a.outcome.cmp_better(&b.outcome))
            .unwrap()
    };
    assert!(!best_shade("near").outcome.survived_to_safe, "shade near raider must not count as safe");
    assert!(best_shade("far").outcome.survived_to_safe, "clean shade should be safe");
}

#[test]
fn a_ship_in_the_sun_without_shade_may_cast_away_hot() {
    // At the place the lone Bone had left, 2026-12-19 15:07 UTC.
    let cal = SafetyCalibration::default();
    let mut st = WorldState::default();
    st.ship_params.has_online_leap = true;
    st.ship_params.leap_speed_mps = 2_078.0;
    st.ship_params.cap_max_mj = 257.0;
    (st.external_k, st.internal_k, st.heat_grace, st.cap_mj, st.fuel_kg, st.thermal_salves) = (689.5, 680.0, 0.55, 257.0, 1_150.0, 11);
    let cast = ProposedAction::CastCommit { target_pos: Some([-1.6e12, 0.0, 0.0]), landing_spread_m: 10.0, nearest_atlas_cover_m: None, second_atlas_cover_m: None, dest_external_k: 681.0, dest_external_k_known: true };
    let allowed = |st: &WorldState| matches!(evaluate_safety_filter(st, &cast, &cal), SafetyDecision::Allow { .. });
    assert!(allowed(&st), "{:?}", evaluate_safety_filter(&st, &cast, &cal));
    // (with a rock's shade in reach it cools there first)
    st.occluders = vec![LiveOccluder { ball_id: "rock".into(), name: "Pitch".into(), pos: [2_000.0, 0.0, 0.0], radius_m: 900.0, despawnable: false, is_decor: false, exact_shade_point: None }];
    st.sun_pos = [-1.0e10, 0.0, 0.0];
    assert!(!allowed(&st));
}

#[test]
fn a_ship_leaves_players_who_could_kill_it_unless_every_way_through_the_sun_would() {
    let here = [16.0e9, 0.0, 0.0];
    let players = ThreatSnapshot { known_hostile_evade: true, leap_first: true, ..Default::default() };
    // Beside the ship, so that its own shade is no place to go.
    let beside = ThreatSnapshot { known_hostile_pos: Some(add(here, [0.0, 3_000.0, 0.0])), ..players.clone() };
    // Someone to leave who could not kill it so fast.
    let others = ThreatSnapshot { leap_first: false, ..beside.clone() };
    // Verified atlas shades keep their recorded point because their occluder geometry is not in live view.
    for (threats, shades_km, shell_points, heat_grace, thermal_salves, cap_mj, goes) in [
        (&players, vec![100.0], 2.0, 0.95, 0, 250.0, Some((100.0, false))),
        (&others, vec![100.0], 2.0, 0.95, 0, 250.0, None),
        (&others, vec![0.0, 400.0], 2.0, 0.0, 0, 250.0, Some((0.0, false))),
        (&players, vec![40.0], 80.0, 0.95, 0, 250.0, Some((40.0, false))),
        // The Leap out of their reach comes first, or else the ship would live.
        (&players, vec![40.0], 89.0, 0.95, 0, 250.0, None),
        (&players, vec![20.0], 89.0, 0.95, 0, 30.0, Some((20.0, false))),
        (&players, vec![40.0], 89.0, 0.95, 4, 250.0, Some((40.0, true))),
        (&players, vec![40.0], 97.0, 0.95, 4, 250.0, None),
        (&players, vec![40.0], 97.0, 0.0, 0, 250.0, Some((40.0, false))),
        // Out in the open it still needs a cast to get out of the sun.
        (&players, vec![400.0], 2.0, 0.95, 0, 250.0, Some((60.0, false))),
        (&beside, vec![0.0, 400.0], 84.0, 0.8, 0, 250.0, Some((60.0, false))),
        (&players, vec![400.0], 84.0, 0.95, 0, 250.0, None),
    ] {
        let ship = WorldState {
            pos: here,
            external_k: SHADOW_TEMP_K,
            internal_k: 120.0 + 350.0 * heat_grace,
            heat_grace,
            shell_points,
            thermal_salves,
            cap_mj,
            atlas_shades: shades_km.iter().map(|km| add(here, [km * 1_000.0, 0.0, 0.0])).collect(),
            threats: threats.clone(),
            ..Default::default()
        };
        let plan = chain(&ship, &RiskEnvelope::default(), &SafetyCalibration::default());
        let ChainState::Open { plan: Some(plan), .. } = plan else { panic!("nothing to leave") };
        let way_km = dist(backup_end_point(&plan, here), here) / 1_000.0;
        let flown = (!plan.outcome.is_hold).then_some((way_km, plan.use_thermal_salve));
        assert_eq!(flown, goes, "{shades_km:?} km, {shell_points} injuries, {plan:?}");
    }
}

#[test]
fn a_cast_into_known_sunlight_needs_salves() {
    // To an observed flight's ship at the Stone Cluster, 2026-12-19.
    let cal = SafetyCalibration::default();
    let mut st = WorldState::default();
    st.ship_params.has_online_leap = true;
    st.ship_params.leap_speed_mps = 2_078.0;
    st.ship_params.cap_max_mj = 257.0;
    (st.external_k, st.internal_k, st.cap_mj, st.fuel_kg, st.thermal_salves) = (SHADOW_TEMP_K, 23.0, 257.0, 482.0, 17);
    let there = [-1.2e10, 0.0, 0.0];
    st.sunlit_empty_zones = vec![there];
    let cast = ProposedAction::CastCommit { target_pos: Some(there), landing_spread_m: 10.0, nearest_atlas_cover_m: None, second_atlas_cover_m: None, dest_external_k: 672.8, dest_external_k_known: true };
    assert!(matches!(evaluate_safety_filter(&st, &cast, &cal), SafetyDecision::Allow { .. }), "{:?}", evaluate_safety_filter(&st, &cast, &cal));
    st.thermal_salves = 7;
    assert!(!matches!(evaluate_safety_filter(&st, &cast, &cal), SafetyDecision::Allow { .. }));
}

#[test]
fn binary_star_binary_system_rejects_deep30km_and_far_rock_after_failed_shade() {
    // Exact BinarySystem coordinates from flight telemetry (2026-12-20 05:31-05:37 UTC).
    let s1 = [200_000_000_000.0, 0.0, 0.0];
    let s2 = [-300_000_000_000.0, 0.0, 0.0];
    let ship = [-303_200_000_000.0, -210_000_000.0, -1_200_000_000.0];
    let bone_pos = add(ship, [37_439.3, 2_563.7, 13_849.8]);
    let spar_pos = add(ship, [329_647.9, -52_791.2, 432_006.2]);

    let bone = LiveOccluder {
        ball_id: "rock-bin-1".into(),
        name: "Bone".into(),
        pos: bone_pos,
        radius_m: 238.4,
        despawnable: false,
        is_decor: false,
        exact_shade_point: None,
    };
    let spar = LiveOccluder {
        ball_id: "rock-bin-2".into(),
        name: "Spar".into(),
        pos: spar_pos,
        radius_m: 349.0,
        despawnable: false,
        is_decor: false,
        exact_shade_point: None,
    };

    let cal = SafetyCalibration::default();
    let mut st = WorldState {
        pos: ship,
        sun_pos: s2,
        suns: vec![s1, s2],
        external_k: 525.2,
        sunlit_external_k: 525.2,
        internal_k: 489.7,
        occluders: vec![bone.clone(), spar.clone()],
        ..Default::default()
    };

    // 1. Multi-sun shade behind Bone must be occluded from BOTH S1 and S2,
    //    and NO `:deep30km` sunlit shadow may be emitted for either rock.
    let plans = enumerate_backups(&st, &cal);
    let deep_plans: Vec<_> = plans
        .iter()
        .filter(|p| matches!(&p.primitive, BackupPrimitive::Shade { occluder_ball_id, .. } if occluder_ball_id.contains(":deep")))
        .collect();
    assert!(deep_plans.is_empty(), "binary star must reject sunlit :deep30km shades: {deep_plans:?}");
    let bone_plan = plans.iter().find_map(|p| match &p.primitive {
        BackupPrimitive::Shade { occluder_ball_id, point, .. } if occluder_ball_id == "rock-bin-1" => Some(*point),
        _ => None,
    }).expect("close multi-sun shade behind Bone must exist");
    assert!(sphere_occludes_star(bone.pos, bone.radius_m, bone_plan, s1, 14.0));
    assert!(sphere_occludes_star(bone.pos, bone.radius_m, bone_plan, s2, 14.0));

    // 2. After Bone fails (`failed_shades_in_system = 1` and Bone removed), the 551 km Spar
    //    must NOT be proposed as a rock-shade backup.
    st.occluders = vec![spar];
    st.failed_shades_in_system = 1;
    let after_fail = enumerate_backups(&st, &cal);
    assert!(
        after_fail.iter().all(|p| matches!(p.primitive, BackupPrimitive::Hold)),
        "551 km Spar must be skipped after a failed shade in the same system: {after_fail:?}"
    );
}

#[test]
fn strain_escape_never_hides_behind_fault_and_clears_deposit_and_rift_centre_by_100km() {
    // Reproduces 2026-12-20 05:43:10 UTC in BinarySystem: ship landed 25 km from Rough Young
    // Fault and 60 km from TestRift at 32.8 K with Strain armed, here 9 s later.
    let ship = [500_000_000.0, 0.0, 0.0];
    let fault_pos = add(ship, [23_523.0, -6_922.7, -10_598.6]);
    let rift_centre = add(ship, [-45_000.0, 20_000.0, 34_000.0]);

    let st = WorldState {
        pos: ship,
        external_k: 32.8,
        sunlit_external_k: 32.8,
        internal_k: 68.8,
        strain_armed: true,
        strain_grace: 0.3,
        // Even if a Rough Young Fault somehow appeared in occluders, it must be rejected.
        occluders: vec![LiveOccluder {
            ball_id: "fault-1".into(),
            name: "Rough Young Fault".into(),
            pos: fault_pos,
            radius_m: 1_500.0,
            despawnable: false,
            is_decor: false,
            exact_shade_point: None,
        }],
        rift_hazards: vec![fault_pos, rift_centre],
        threats: ThreatSnapshot {
            hazard_source_pos: Some(fault_pos),
            ..Default::default()
        },
        ..Default::default()
    };

    let cal = SafetyCalibration::default();
    assert!(eligible_occluders(&st, &cal).is_empty(), "Fault must never serve as shade");
    let ChainState::Open {
        contact: SafetyContact::StrainAndCorruption,
        plan: Some(best),
        ..
    } = chain(&st, &RiskEnvelope::default(), &cal)
    else {
        panic!("expected StrainAndCorruption Open");
    };
    let BackupPrimitive::AwayThenShade { escape_point, shade_point, shade_occluder_id, .. } = &best.primitive else {
        panic!("expected AwayThenShade away from Rift, got {:?}", best.primitive);
    };
    assert!(shade_occluder_id.is_none());
    assert!(dist(*escape_point, fault_pos) >= RIFT_STRAIN_CLEAR_M, "must clear Fault by >= 100 km");
    assert!(dist(*escape_point, rift_centre) >= RIFT_STRAIN_CLEAR_M, "must clear Rift centre by >= 100 km");
    assert!(dist(*shade_point, fault_pos) >= RIFT_STRAIN_CLEAR_M);
    assert!(dist(*shade_point, rift_centre) >= RIFT_STRAIN_CLEAR_M);
    assert!(best.outcome.survived_to_safe && best.outcome.certified);
}

#[test]
fn weak_raider_uses_15km_above_1900_hull_while_callers_stay_at_40km() {
    let cal = SafetyCalibration::default();
    let make_state = |hull_hp: f64, raiders: Vec<(&str, f64)>| WorldState {
        hull_hp,
        external_k: 87.0,
        sunlit_external_k: 87.0,
        internal_k: 105.0,
        threats: ThreatSnapshot {
            nearest_raider_m: raiders.iter().map(|(_, d)| *d).reduce(f64::min),
            ..Default::default()
        },
        nearby_raiders: raiders
            .into_iter()
            .enumerate()
            .map(|(i, (name, d))| NearbyRaider {
                ball_id: format!("r{i}"),
                name: name.to_owned(),
                distance_m: d,
                attacking_me: false,
                targeting_me: false,
                pos: Some([d, 0.0, 0.0]),
            })
            .collect(),
        ..Default::default()
    };

    // Frail Mycena at 39.8 km with hull 2,820 (> 1,900) must NOT break off a mission.
    let st_far_weak = make_state(2_820.0, vec![("Frail Mycena", 39_800.0)]);
    assert!(
        chain(&st_far_weak, &RiskEnvelope::default(), &cal).is_closed(),
        "Frail Mycena at 39.8 km with hull > 1900 must stay Closed"
    );

    // Frail Mycena at 14.5 km with hull 2,820 DOES trigger Company (<= 15 km).
    let st_close_weak = make_state(2_820.0, vec![("Frail Mycena", 14_500.0)]);
    assert!(matches!(
        chain(&st_close_weak, &RiskEnvelope::default(), &cal),
        ChainState::Open { contact: SafetyContact::Company, .. }
    ));

    // Frail Mycena at 39.8 km with hull 1,850 (<= 1,900) falls back to 40 km and opens Company.
    let st_low_hull = make_state(1_850.0, vec![("Frail Mycena", 39_800.0)]);
    assert!(matches!(
        chain(&st_low_hull, &RiskEnvelope::default(), &cal),
        ChainState::Open { contact: SafetyContact::Company, .. }
    ));

    // Dowsers and Scriveners stay at 40 km even at full hull (they summon reinforcements).
    for caller in ["Dowser", "Scrivener", "Caird", "Mycena"] {
        let st_caller = make_state(2_820.0, vec![(caller, 39_800.0)]);
        assert!(
            matches!(
                chain(&st_caller, &RiskEnvelope::default(), &cal),
                ChainState::Open { contact: SafetyContact::Company, .. }
            ),
            "{caller} at 39.8 km must stay at 40 km Company range"
        );
    }

    // Mixed group: Frail Mycena at 20 km + Dowser at 38 km must open Company on the Dowser.
    let st_mixed = make_state(2_820.0, vec![("Frail Mycena", 20_000.0), ("Dowser", 38_000.0)]);
    assert!(matches!(
        chain(&st_mixed, &RiskEnvelope::default(), &cal),
        ChainState::Open { contact: SafetyContact::Company, .. }
    ));

    // shale455 regression (2026-12-20 12:12-12:24 UTC): hull_floor 1800 with hull 2,100
    // relaxes 15-40 km passive raiders, NEVER strong raiders <= 15 km, NEVER any lock or hit.
    let floor_1800 = RiskEnvelope {
        hull_floor: Some(1_800.0),
        ..RiskEnvelope::default()
    };
    let st_band = make_state(2_100.0, vec![("Luthier", 25_000.0), ("Shambler", 32_000.0)]);
    assert!(chain(&st_band, &floor_1800, &cal).is_closed(), "15-40 km passive band relaxed by hull_floor");

    let st_close_strong = make_state(2_100.0, vec![("Shambler", 14_500.0), ("Caird", 18_000.0)]);
    assert!(matches!(
        chain(&st_close_strong, &floor_1800, &cal),
        ChainState::Open { contact: SafetyContact::Company, .. }
    ), "strong raider <= 15 km must open Company even above hull_floor");

    let mut st_locked = make_state(2_100.0, vec![("Shambler", 30_000.0)]);
    st_locked.threats.targeting_me = true;
    st_locked.threats.npc_fire_only = true;
    assert!(matches!(
        chain(&st_locked, &floor_1800, &cal),
        ChainState::Open { contact: SafetyContact::Hit, .. }
    ), "any lock must open Hit even above hull_floor");
}

#[test]
fn extreme_heat_over_800k_outside_opens_heat_at_500k_inside_without_waiting_for_grace() {
    let cal = SafetyCalibration::default();
    // 924 K outside, 505 K inside, heat_grace still 0.0 -> must open Heat immediately!
    let st_hot = WorldState {
        external_k: 924.0,
        sunlit_external_k: 924.0,
        internal_k: 505.0,
        heat_grace: 0.0,
        thermal_salves: 14,
        ..Default::default()
    };
    assert!(
        matches!(
            chain(&st_hot, &RiskEnvelope::default(), &cal),
            ChainState::Open { contact: SafetyContact::Heat, .. }
        ),
        "924 K outside + 505 K inside must open Heat immediately even at grace 0.0"
    );

    // 924 K outside, 480 K inside (below 500 K), grace 0.0 -> stays Closed while still cool.
    let st_cool = WorldState {
        internal_k: 480.0,
        ..st_hot
    };
    assert!(
        chain(&st_cool, &RiskEnvelope::default(), &cal).is_closed(),
        "924 K outside with 480 K inside and grace 0.0 stays Closed until 500 K"
    );
}

#[test]
fn round479_480_frail_mycena_at_rest_leaps_100km_clear_and_wreck_round_continues() {
    let cal = SafetyCalibration::default();
    // Cold-space test state: 86 K cold space, 257 MJ cap, Frail Mycena at 9.3 km.
    let mut st = WorldState {
        pos: [1_000_000.0, 0.0, 0.0],
        sun_pos: [0.0, 0.0, 0.0],
        external_k: 86.4,
        sunlit_external_k: 86.4,
        internal_k: 120.0,
        cap_mj: 257.0,
        hull_hp: 2_821.0,
        hull_max: 2_821.0,
        threats: ThreatSnapshot {
            nearest_raider_m: Some(9_300.0),
            npc_fire_only: true,
            ..Default::default()
        },
        nearby_raiders: vec![NearbyRaider {
            ball_id: "fm1".into(),
            name: "Frail Mycena".into(),
            distance_m: 9_300.0,
            attacking_me: false,
            targeting_me: false,
            pos: Some([1_009_300.0, 0.0, 0.0]),
        }],
        ..Default::default()
    };
    st.ship_params.has_online_leap = true;
    st.ship_params.cap_max_mj = 257.2;

    // (1) At rest (default envelope): Company opens AND MUST provide a certified non-Hold
    // escape Leap >= 100 km away from the Frail Mycena (never Hold or None).
    match chain(&st, &RiskEnvelope::default(), &cal) {
        ChainState::Open { contact: SafetyContact::Company, plan: Some(plan), .. } => {
            assert!(
                !matches!(plan.primitive, BackupPrimitive::Hold),
                "at rest Company must Leap clear, not Hold: {plan:?}"
            );
            if let BackupPrimitive::Shade { point, use_leap, .. } = plan.primitive {
                assert!(use_leap, "cold-space escape should use Leap");
                assert!(
                    dist(point, st.pos) >= 90_000.0,
                    "escape must clear >= 100 km from raider, got {:.1} km",
                    dist(point, st.pos) * 0.001
                );
            }
        }
        other => panic!("expected Company with non-Hold Leap backup at rest, got {other:?}"),
    }

    // (2) Inside wreck_round (`raider_15km_guard_only = true`), a LONE passive Frail Mycena
    // above 1,900 HP with no lock must stay Closed so wreck_round skips the wreck and goes on.
    let wr_env = RiskEnvelope { raider_15km_guard_only: true, ..RiskEnvelope::default() };
    assert!(
        chain(&st, &wr_env, &cal).is_closed(),
        "lone Frail Mycena above 1,900 HP without lock must not drop wreck_round"
    );

    // Two Frail Mycenas within 15 km OR one Caird OR a lock OR hull <= 1,900 still opens!
    let mut two_frail = st.clone();
    two_frail.nearby_raiders.push(NearbyRaider {
        ball_id: "fm2".into(),
        name: "Frail Mycena".into(),
        distance_m: 11_000.0,
        attacking_me: false,
        targeting_me: false,
        pos: Some([989_000.0, 0.0, 0.0]),
    });
    assert!(matches!(
        chain(&two_frail, &wr_env, &cal),
        ChainState::Open { contact: SafetyContact::Company, .. }
    ));

    let mut locked = st.clone();
    locked.threats.targeting_me = true;
    assert!(matches!(
        chain(&locked, &wr_env, &cal),
        ChainState::Open { contact: SafetyContact::Hit, .. }
    ));

    let mut low_hp = st.clone();
    low_hp.hull_hp = 1_850.0;
    assert!(matches!(
        chain(&low_hp, &wr_env, &cal),
        ChainState::Open { contact: SafetyContact::Company, .. }
    ));
}

#[test]
fn kite_drill_frail_company_tolerates_frail_mycena_within_15km_but_aborts_on_others_or_low_hull() {
    let cal = SafetyCalibration::default();
    let drill_env = RiskEnvelope {
        allow_frail_company: true,
        hull_floor: Some(1_900.0),
        parked_ok: Some(0),
        max_shell: Some(40.0),
        ..RiskEnvelope::default()
    };
    let mut st = WorldState {
        pos: [2_000_000.0, 0.0, 0.0],
        external_k: 86.0,
        sunlit_external_k: 86.0,
        internal_k: 120.0,
        overheat_at_k: 560.0,
        cap_mj: 257.0,
        fuel_kg: 900.0,
        hull_hp: 2_100.0,
        threats: ThreatSnapshot {
            nearest_raider_m: Some(8_500.0),
            npc_fire_only: true,
            ..Default::default()
        },
        nearby_raiders: vec![
            NearbyRaider {
                ball_id: "fm1".into(),
                name: "Frail Mycena".into(),
                distance_m: 8_500.0,
                attacking_me: false,
                targeting_me: false,
                pos: Some([2_008_500.0, 0.0, 0.0]),
            },
            NearbyRaider {
                ball_id: "fm2".into(),
                name: "Frail Mycena".into(),
                distance_m: 12_000.0,
                attacking_me: false,
                targeting_me: false,
                pos: Some([2_012_000.0, 0.0, 0.0]),
            },
        ],
        ..Default::default()
    };
    st.ship_params.has_online_leap = true;
    st.ship_params.cap_max_mj = 257.2;

    // 1-2 passive Frail Mycenas within 15 km while hull > 1,900: stays Closed.
    assert!(chain(&st, &drill_env, &cal).is_closed());

    // Zero-damage kiting rule: FIRST LOCK (targeting_me) or fire ALWAYS opens Hit immediately!
    let mut locked = st.clone();
    locked.threats.targeting_me = true;
    assert!(matches!(
        chain(&locked, &drill_env, &cal),
        ChainState::Open { contact: SafetyContact::Hit, .. }
    ));

    // Hull <= 1,900 immediately opens Company (and Hit if under fire).
    let mut low = st.clone();
    low.hull_hp = 1_890.0;
    assert!(matches!(
        chain(&low, &drill_env, &cal),
        ChainState::Open { contact: SafetyContact::Company, .. }
    ));

    // Any Dowser/Scrivener/Caird within 15 km immediately opens Company.
    let mut with_dowser = st.clone();
    with_dowser.nearby_raiders.push(NearbyRaider {
        ball_id: "dowser1".into(),
        name: "Dowser".into(),
        distance_m: 14_000.0,
        attacking_me: false,
        targeting_me: false,
        pos: Some([2_014_000.0, 0.0, 0.0]),
    });
    assert!(matches!(
        chain(&with_dowser, &drill_env, &cal),
        ChainState::Open { contact: SafetyContact::Company, .. }
    ));

    // And with a Dowser present, fire is NO LONGER absorbed!
    with_dowser.threats.under_active_fire = true;
    assert!(matches!(
        chain(&with_dowser, &drill_env, &cal),
        ChainState::Open { contact: SafetyContact::Hit, .. }
    ));
}

#[test]
fn non_threat_escape_prefers_on_the_way_shade_and_player_threat_ignores_goal() {
    let cal = SafetyCalibration::default();
    // Ship in sunlight at origin, heading to mission goal at +250 km on +X.
    // Back shade at -20 km, on-the-way shade at +100 km (both safe and certified),
    // and a forward shade at +120 km inside a kill zone.
    let mut ship_params = WorldState::default().ship_params;
    ship_params.has_online_leap = true;
    ship_params.leap_speed_mps = 2_000.0;
    ship_params.cruise_speed_mps = 78.0;
    ship_params.leap_cap_drain_mw = 2.0;
    ship_params.cap_max_mj = 257.0;
    let mut st = WorldState {
        pos: [0.0, 0.0, 0.0],
        sun_pos: [0.0, 0.0, -1.0e10],
        external_k: 680.0,
        sunlit_external_k: 680.0,
        internal_k: 200.0,
        heat_grace: 0.25,
        thermal_salves: 0,
        cap_mj: 257.0,
        cap_max_mj: 257.0,
        fuel_kg: 500.0,
        ship_params,
        mission_goal: Some([250_000.0, 0.0, 0.0]),
        kill_zones: vec![([150_000.0, 0.0, 0.0], PLAYER_KILL_ZONE_RADIUS_M)],
        occluders: vec![
            LiveOccluder {
                ball_id: "back_rock".into(),
                name: "Rock Back".into(),
                pos: [-20_000.0, 0.0, 0.0],
                radius_m: 1_200.0,
                despawnable: false,
                is_decor: false,
                exact_shade_point: None,
            },
            LiveOccluder {
                ball_id: "forward_rock".into(),
                name: "Rock Forward".into(),
                pos: [100_000.0, 0.0, 0.0],
                radius_m: 1_200.0,
                despawnable: false,
                is_decor: false,
                exact_shade_point: None,
            },
            LiveOccluder {
                ball_id: "kz_rock".into(),
                name: "Rock KillZone".into(),
                pos: [150_000.0, 0.0, 0.0],
                radius_m: 90.0,
                despawnable: false,
                is_decor: false,
                exact_shade_point: None,
            },
        ],
        ..WorldState::default()
    };

    let plans = enumerate_backups(&st, &cal);
    let best = plans.first().expect("must have a backup");
    match &best.primitive {
        BackupPrimitive::Shade { occluder_ball_id, .. } => {
            assert_eq!(
                occluder_ball_id, "forward_rock",
                "equal-safety heat escape must pick on-the-way clean shade over nearer back shade and over kill-zone shade"
            );
        }
        other => panic!("expected forward Shade backup, got {other:?}"),
    }

    // Now add a player attacking from +60 km on +X (along the mission direction):
    // mission_goal must be ignored and the ship must flee AWAY from the player (never toward).
    st.threats.under_active_fire = true;
    st.threats.attacker_pos = Some([60_000.0, 0.0, 0.0]);
    st.nearby_players.push(NearbyPlayer {
        ball_id: "p1".into(),
        name: "Hunter".into(),
        pos: [60_000.0, 0.0, 0.0],
        speed_mps: 200.0,
        radius_m: 50.0,
    });
    let threat_plans = enumerate_backups(&st, &cal);
    let threat_best = threat_plans.first().expect("must have threat backup");
    let end = backup_end_point(threat_best, st.pos);
    assert!(
        end[0] < 0.0,
        "under player fire from +X, escape must go away (-X), not toward mission goal (+X); ended at {end:?} via {:?}",
        threat_best.primitive
    );
}

#[test]
fn mission_goal_includes_on_the_way_occluder_beyond_six_nearest_rocks() {
    let cal = SafetyCalibration::default();
    let mut occluders = Vec::new();
    // 8 nearby rocks all behind the ship on -X.
    for i in 1..=8 {
        occluders.push(LiveOccluder {
            ball_id: format!("behind_{i}"),
            name: format!("Behind {i}"),
            pos: [-(i as f64) * 5_000.0, 0.0, 0.0],
            radius_m: 1_200.0,
            despawnable: false,
            is_decor: false,
            exact_shade_point: None,
        });
    }
    // One on-the-way rock at +95 km toward +250 km goal.
    occluders.push(LiveOccluder {
        ball_id: "waystation".into(),
        name: "Waystation".into(),
        pos: [95_000.0, 0.0, 0.0],
        radius_m: 1_500.0,
        despawnable: false,
        is_decor: false,
        exact_shade_point: None,
    });
    let mut ship_params = WorldState::default().ship_params;
    ship_params.has_online_leap = true;
    ship_params.leap_speed_mps = 2_000.0;
    ship_params.cruise_speed_mps = 78.0;
    ship_params.leap_cap_drain_mw = 2.0;
    ship_params.cap_max_mj = 257.0;
    let st = WorldState {
        pos: [0.0, 0.0, 0.0],
        sun_pos: [0.0, 0.0, -1.0e10],
        external_k: 680.0,
        sunlit_external_k: 680.0,
        internal_k: 180.0,
        heat_grace: 0.2,
        thermal_salves: 0,
        cap_mj: 257.0,
        cap_max_mj: 257.0,
        fuel_kg: 500.0,
        ship_params,
        mission_goal: Some([250_000.0, 0.0, 0.0]),
        occluders,
        ..WorldState::default()
    };
    let plans = enumerate_backups(&st, &cal);
    match &plans[0].primitive {
        BackupPrimitive::Shade { occluder_ball_id, .. } => {
            assert_eq!(occluder_ball_id, "waystation");
        }
        other => panic!("expected waystation Shade beyond 6-nearest cap, got {other:?}"),
    }
}

#[test]
fn hot_site_2301_utc_dropped_mission_in_sunlight_must_fly_to_shade_never_stuck() {
    // Exact telemetry from flight telemetry on 2026-12-20 23:01:07.037 UTC (TestShipB at HotSite):
    // Mission dropped on "no Mummified Corpse within 30 km" -> Rest (default envelope,
    // mission_goal = None, min_salves = None, max_shell = None), sunlit 672.8 K outside,
    // internal 646.8 K, heat_grace 0.727, shell 7.0, 0 salves, cap 139.5 MJ.
    // Eight distant DistantSite live occluders (188-205 km away, past 139.5 MJ reach) were
    // cached alongside the verified 129.2 km Atlas deep shadow [10_000_000, 129_200, 0].
    let cal = SafetyCalibration::default();
    let mut ship_params = WorldState::default().ship_params;
    ship_params.has_online_leap = true;
    ship_params.leap_speed_mps = 2_078.0;
    ship_params.cruise_speed_mps = 77.7;
    ship_params.leap_cap_drain_mw = 2.0;
    ship_params.cap_max_mj = 257.16;
    let hot_pos = [10_000_000.0, 0.0, 0.0];
    let atlas_shade_129km = [10_000_000.0, 129_200.0, 0.0];
    let occluders = vec![
        LiveOccluder {
            ball_id: "rock-far-1".into(),
            name: "Pitch".into(),
            pos: [10_000_000.0, 195_000.0, 0.0],
            radius_m: 500.0,
            despawnable: false,
            is_decor: false,
            exact_shade_point: None,
        },
        LiveOccluder {
            ball_id: "rock-far-2".into(),
            name: "Ingot".into(),
            pos: [10_000_000.0, 198_000.0, 10_000.0],
            radius_m: 500.0,
            despawnable: false,
            is_decor: false,
            exact_shade_point: None,
        },
        LiveOccluder {
            ball_id: "rock-far-3".into(),
            name: "Spar".into(),
            pos: [10_000_000.0, 205_000.0, -10_000.0],
            radius_m: 400.0,
            despawnable: false,
            is_decor: false,
            exact_shade_point: None,
        },
    ];
    let st = WorldState {
        pos: hot_pos,
        sun_pos: [0.0, 0.0, 0.0],
        external_k: 672.8,
        sunlit_external_k: 672.8,
        internal_k: 646.8,
        overheat_at_k: 500.0,
        heat_grace: 0.727,
        heat_triggered: false,
        shell_points: 7.0,
        thermal_salves: 0,
        cap_mj: 139.5,
        cap_max_mj: 257.16,
        fuel_kg: 917.0,
        ship_params: ship_params.clone(),
        occluders: occluders.clone(),
        atlas_shades: vec![atlas_shade_129km],
        mission_goal: None,
        ..WorldState::default()
    };

    // Case 1: exact 23:01:07 UTC Rest state (default envelope, 0 salves, distant live rocks + 129 km Atlas shade).
    let res = chain(&st, &RiskEnvelope::default(), &cal);
    match res {
        ChainState::Open { plan: Some(plan), .. } => {
            assert!(
                !matches!(plan.primitive, BackupPrimitive::Hold),
                "sunlit ship must fly to shade, not Hold: {plan:?}"
            );
        }
        other => panic!("23:01 UTC HotSite regression: sunlit ship must NEVER be stuck/None, got {other:?}"),
    }

    // Case 2: even with low cap (50 MJ, below single-Leap reach to 129 km) and high shell (55 > max_shell 30),
    // guard outside shade MUST still return a non-Hold shade escape regardless of min_salves/max_shell.
    let mut low_cap = st.clone();
    low_cap.cap_mj = 50.0;
    low_cap.shell_points = 55.0;
    let strict_env = RiskEnvelope {
        min_salves: Some(8),
        max_shell: Some(30.0),
        ..Default::default()
    };
    match chain(&low_cap, &strict_env, &cal) {
        ChainState::Open { plan: Some(plan), .. } => {
            assert!(
                !matches!(plan.primitive, BackupPrimitive::Hold),
                "low-cap high-shell sunlit ship must still fly/recharge toward shade, not Hold: {plan:?}"
            );
            assert!(!plan.outcome.in_kill_zone);
        }
        other => panic!("sunlit ship with low cap & high shell must never be stuck/None, got {other:?}"),
    }
}

#[test]
fn an_escape_goes_to_the_shade_that_it_reaches_alive_when_the_charge_ends_on_the_way() {
    let cal = SafetyCalibration::default();
    let rock = |id: &str, x: f64| LiveOccluder {
        ball_id: id.into(),
        name: id.into(),
        pos: [x, 0.0, 0.0],
        radius_m: 1_200.0,
        despawnable: false,
        is_decor: false,
        exact_shade_point: None,
    };
    let company = NearbyPlayer {
        ball_id: "p1".into(),
        name: "Neutral".into(),
        pos: [0.0, 4_700.0, 0.0],
        speed_mps: 0.0,
        radius_m: 50.0,
    };
    for players in [vec![], vec![company]] {
        for leap_mps in [2_000.0, 3_300.0] {
            for cap_mj in [183.0, 1_157.0] {
                for internal_k in [300.0, 520.0] {
                    // Nine Leaps run together, and drain 183 MJ within 10 s.
                    let ship_params = LeapShipParams {
                        has_online_leap: true,
                        leap_speed_mps: leap_mps,
                        cruise_speed_mps: 78.0,
                        leap_cap_drain_mw: 18.0,
                        cap_mj,
                        cap_max_mj: 1_157.0,
                        ..WorldState::default().ship_params
                    };
                    let state = WorldState {
                        pos: [0.0; 3],
                        sun_pos: [0.0, 0.0, -1.0e10],
                        external_k: 681.0,
                        sunlit_external_k: 681.0,
                        internal_k,
                        heat_grace: 0.25,
                        thermal_salves: 0,
                        cap_mj,
                        cap_max_mj: 1_157.0,
                        fuel_kg: 2_000.0,
                        ship_params,
                        nearby_players: players.clone(),
                        occluders: vec![rock("near", 43_000.0), rock("far", -183_000.0)],
                        ..WorldState::default()
                    };
                    let plan = match chain(&state, &RiskEnvelope::default(), &cal) {
                        ChainState::Open { plan, .. } => plan.unwrap(),
                        ChainState::Closed { best_backup, .. } => best_backup,
                    };
                    let case = format!("{leap_mps} m/s, {cap_mj} MJ, {internal_k} K, {} players", players.len());
                    let BackupPrimitive::Shade { point, .. } = plan.primitive else { panic!("{case}: {plan:?}") };
                    assert!(point[0] > 0.0, "{case}: flies to the far shade: {:?}", plan.outcome);
                    assert!(plan.outcome.arrives_alive && plan.outcome.new_shell_injuries < 60.0, "{case}: {plan:?}");
                }
            }
        }
    }
}

#[test]
fn star_heat_1000k_opens_heat_immediately_and_cast_commit_rejects_extreme_star_heat() {
    let cal = SafetyCalibration::default();
    let star_hot = WorldState {
        external_k: 1_438.5,
        sunlit_external_k: 1_438.5,
        internal_k: 216.0,
        heat_grace: 0.0,
        thermal_salves: 20,
        fuel_kg: 1_400.0,
        ..Default::default()
    };
    assert!(
        matches!(
            chain(&star_hot, &RiskEnvelope::default(), &cal),
            ChainState::Open { contact: SafetyContact::Heat, .. }
        ),
        "star heat (>= 1,000 K) must open Heat immediately even while internal is cool"
    );

    // CastCommit must refuse destinations in extreme star heat (> 800 K) even when cold inside with many salves.
    let mut cold = WorldState::default();
    cold.ship_params.has_online_leap = true;
    cold.ship_params.leap_speed_mps = 4_000.0;
    cold.ship_params.cap_max_mj = 765.0;
    cold.cap_mj = 765.0;
    cold.external_k = SHADOW_TEMP_K;
    cold.internal_k = 35.0;
    cold.thermal_salves = 25;
    let cast = ProposedAction::CastCommit {
        target_pos: Some([2.0e9, 0.0, -9.0e8]),
        landing_spread_m: 1_000.0,
        nearest_atlas_cover_m: None,
        second_atlas_cover_m: None,
        dest_external_k: 1_438.5,
        dest_external_k_known: true,
    };
    assert!(
        !matches!(evaluate_safety_filter(&cold, &cast, &cal), SafetyDecision::Allow { .. }),
        "CastCommit must refuse star-heat destinations (> 800 K)"
    );

    // Escaping FROM > 800 K heat (star or hot cluster) when the quote omits destination temp
    // (dest_external_k_known = false) must NOT be blocked by the ship's own origin heat.
    let mut escaping = cold.clone();
    escaping.external_k = 1_438.5;
    escaping.internal_k = 320.0;
    let cast_out = ProposedAction::CastCommit {
        target_pos: Some([-1.6e12, 0.0, 0.0]),
        landing_spread_m: 1_000.0,
        nearest_atlas_cover_m: Some(10_000.0),
        second_atlas_cover_m: Some(15_000.0),
        dest_external_k: 1_438.5,
        dest_external_k_known: false,
    };
    assert!(
        matches!(evaluate_safety_filter(&escaping, &cast_out, &cal), SafetyDecision::Allow { .. }),
        "ship in star heat must be allowed to cast out when quote omits dest_external_k"
    );
}

#[test]
fn inter_system_laid_cast_with_galactic_spread_terminates_fast() {
    let cal = SafetyCalibration::default();
    let mut ws = WorldState::default();
    ws.external_k = 295.0;
    ws.internal_k = 300.0;
    ws.overheat_at_k = 500.0;
    ws.cap_mj = 250.0;
    ws.cap_max_mj = 250.0;
    ws.ship_params.has_online_leap = true;
    ws.ship_params.leap_speed_mps = 6_500.0;
    ws.ship_params.cruise_speed_mps = 77.7;

    let started = std::time::Instant::now();
    // Cool inter-system laid_cast with 5.2e15 m galactic spread must return Allow in milliseconds
    // instead of spinning billions of rollout steps.
    let cool_cast = ProposedAction::CastCommit {
        target_pos: None,
        landing_spread_m: 5.2e15,
        nearest_atlas_cover_m: None,
        second_atlas_cover_m: None,
        dest_external_k: 145.0,
        dest_external_k_known: true,
    };
    assert!(
        matches!(evaluate_safety_filter(&ws, &cool_cast, &cal), SafetyDecision::Allow { .. }),
        "cool inter-system laid_cast must be allowed without hanging"
    );

    // Hot inter-system laid_cast with 5.2e15 m spread must also terminate fast and refuse cleanly.
    let hot_cast = ProposedAction::CastCommit {
        target_pos: None,
        landing_spread_m: 5.2e15,
        nearest_atlas_cover_m: None,
        second_atlas_cover_m: None,
        dest_external_k: 666.0,
        dest_external_k_known: true,
    };
    assert!(
        !matches!(evaluate_safety_filter(&ws, &hot_cast, &cal), SafetyDecision::Allow { .. }),
        "hot inter-system laid_cast with huge spread must refuse cleanly"
    );
    assert!(
        started.elapsed() < std::time::Duration::from_millis(200),
        "inter-system cast safety filter took {:?}, must finish in milliseconds",
        started.elapsed()
    );
}

#[test]
fn salved_cast_into_hot_sun_renews_salves_without_gap_and_refuses_when_short() {
    let cal = SafetyCalibration::default();
    let mut ws = WorldState::default();
    ws.external_k = 73.0;
    ws.internal_k = 158.0;
    ws.overheat_at_k = 500.0;
    ws.cap_mj = 745.0;
    ws.cap_max_mj = 745.0;
    ws.fuel_kg = 1_200.0;
    ws.ship_params.has_online_leap = true;
    ws.ship_params.leap_speed_mps = 6_500.0;
    ws.ship_params.cap_mj = 745.0;
    ws.ship_params.cap_max_mj = 745.0;
    ws.ship_params.cruise_speed_mps = 78.0;

    let hot_cast = ProposedAction::CastCommit {
        target_pos: Some([1.0e10, 0.0, 0.0]),
        landing_spread_m: 500_000.0,
        nearest_atlas_cover_m: Some(1_000.0),
        second_atlas_cover_m: Some(19_000.0),
        dest_external_k: 681.0,
        dest_external_k_known: true,
    };

    // With 31 salves (and even with unknown atlas cover), salves renew cleanly without leaking
    // unprotected heat between cycles.
    ws.thermal_salves = 31;
    assert!(
        matches!(evaluate_safety_filter(&ws, &hot_cast, &cal), SafetyDecision::Allow { .. }),
        "31-salve twin-booster ship casting into 681 K zone with 500 km spread must Allow"
    );
    let blind_cast = ProposedAction::CastCommit {
        target_pos: Some([1.0e10, 0.0, 0.0]),
        landing_spread_m: 500_000.0,
        nearest_atlas_cover_m: None,
        second_atlas_cover_m: None,
        dest_external_k: 681.0,
        dest_external_k_known: true,
    };
    assert!(
        matches!(evaluate_safety_filter(&ws, &blind_cast, &cal), SafetyDecision::Allow { .. }),
        "31-salve ship with blind 200 km + 500 km cover must still Allow"
    );

    // Zero salves on a long 681 K blind escape leg must still refuse.
    ws.thermal_salves = 0;
    let zero_dec = evaluate_safety_filter(&ws, &blind_cast, &cal);
    assert!(
        !matches!(zero_dec, SafetyDecision::Allow { .. }),
        "0-salve ship casting into 681 K with 500 km spread must refuse: {zero_dec:?}"
    );

    // Insufficient salves (2 salves on a 2,000 km spread at 2,078 m/s) must still refuse.
    let mut short_salves = ws.clone();
    short_salves.ship_params.leap_speed_mps = 2_078.0;
    short_salves.cap_mj = 3_000.0;
    short_salves.cap_max_mj = 3_000.0;
    short_salves.thermal_salves = 2;
    let long_cast = ProposedAction::CastCommit {
        target_pos: Some([1.0e10, 0.0, 0.0]),
        landing_spread_m: 2_000_000.0,
        nearest_atlas_cover_m: None,
        second_atlas_cover_m: None,
        dest_external_k: 681.0,
        dest_external_k_known: true,
    };
    assert!(
        !matches!(evaluate_safety_filter(&short_salves, &long_cast, &cal), SafetyDecision::Allow { .. }),
        "2 salves must not certify a 1,000+ s sunlit escape leg"
    );

    // Insufficient capacitor must still refuse even with 31 salves.
    let mut low_cap = ws.clone();
    low_cap.thermal_salves = 31;
    low_cap.cap_mj = 50.0;
    assert!(
        !matches!(evaluate_safety_filter(&low_cap, &hot_cast, &cal), SafetyDecision::Allow { .. }),
        "50 MJ cap must refuse 500+ km sunlit blind-arrival escape"
    );
}

#[test]
fn hot_cast_with_unbounded_injury_budget_requires_shade_or_escape_cast_fuel() {
    let cal = SafetyCalibration::default();
    let mut ws = WorldState::default();
    ws.external_k = 470.0;
    ws.internal_k = 470.0;
    ws.overheat_at_k = 500.0;
    ws.cap_mj = 257.2;
    ws.cap_max_mj = 257.2;
    ws.thermal_salves = 0;
    ws.max_shell_injuries = f64::INFINITY;
    ws.ship_params.has_online_leap = true;
    ws.ship_params.leap_speed_mps = 2_110.0;
    ws.ship_params.cap_mj = 257.2;
    ws.ship_params.cap_max_mj = 257.2;

    let blind_hot = ProposedAction::CastCommit {
        target_pos: Some([1.0e10, 0.0, 0.0]),
        landing_spread_m: 100.0,
        nearest_atlas_cover_m: None,
        second_atlas_cover_m: None,
        dest_external_k: 760.0,
        dest_external_k_known: true,
    };

    // No known shade and no fuel for a cast out: refuse even with unbounded max_shell_injuries.
    ws.cast_can_escape_by_cast = false;
    assert!(
        matches!(
            evaluate_safety_filter(&ws, &blind_hot, &cal),
            SafetyDecision::RejectInfeasible { .. }
        ),
        "hot cast with no shade and no escape cast fuel must refuse"
    );

    // Known shade near landing allows recovery under unbounded budget.
    let shaded_hot = ProposedAction::CastCommit {
        target_pos: Some([1.0e10, 0.0, 0.0]),
        landing_spread_m: 100.0,
        nearest_atlas_cover_m: Some(50_000.0),
        second_atlas_cover_m: None,
        dest_external_k: 760.0,
        dest_external_k_known: true,
    };
    assert!(
        matches!(evaluate_safety_filter(&ws, &shaded_hot, &cal), SafetyDecision::Allow { .. }),
        "hot cast with known nearby shade must allow when Shell survives"
    );

    // Fuel for a cast out allows recovery below CAST_SAFE_START_K (800 K).
    ws.cast_can_escape_by_cast = true;
    assert!(
        matches!(evaluate_safety_filter(&ws, &blind_hot, &cal), SafetyDecision::Allow { .. }),
        "hot cast with escape cast fuel below 800 K must allow when Shell survives"
    );

    // Explicit max_shell_injuries = 0 still refuses even with escape cast fuel.
    ws.max_shell_injuries = 0.0;
    assert!(
        !matches!(evaluate_safety_filter(&ws, &blind_hot, &cal), SafetyDecision::Allow { .. }),
        "max_shell_injuries = 0 must refuse hot cast even with escape cast fuel"
    );
}

#[test]
fn escape_shade_uses_leap_respects_minimum_pulse_distance_for_fast_leap() {
    let mut ws = WorldState::default();
    ws.external_k = 666.0;
    ws.internal_k = 460.0;
    ws.overheat_at_k = 500.0;
    ws.heat_grace = 0.2;
    ws.cap_mj = 250.0;
    ws.cap_max_mj = 250.0;
    ws.ship_params.has_online_leap = true;
    ws.ship_params.leap_speed_mps = 14_000.0;
    ws.ship_params.cruise_speed_mps = 60.0;

    // A 14 km/s Leap covers ~4,340 m in its 0.31 s minimum physical pulse, so a 3.5 km shade
    // must fly sublight instead of Leaping past it into the sun.
    assert!(
        !escape_shade_uses_leap(&ws, 3_500.0, true, false, Some(ws.cap_mj)),
        "14 km/s ship must not Leap for a 3.5 km shade below its 0.31 s minimum pulse distance"
    );
    // Beyond 4,340 m (e.g. 5.5 km), sublight would exceed SAFE_PEAK_GRACE, so Leap is used.
    assert!(
        escape_shade_uses_leap(&ws, 5_500.0, true, false, Some(ws.cap_mj)),
        "14 km/s ship must Leap for a 5.5 km shade when sublight would exceed SAFE_PEAK_GRACE"
    );

    // With a slow 0.25 s release delay (`leap_min_push_s = 0.45 s`), the 14 km/s minimum pulse
    // rises to 6,300 m so 5.5 km stays sublight while 6.8 km still Leaps.
    ws.leap_min_push_s = crate::leap::leap_min_push_s(0.25);
    assert!(
        !escape_shade_uses_leap(&ws, 5_500.0, true, false, Some(ws.cap_mj)),
        "14 km/s ship with 0.25 s release delay must not Leap for 5.5 km (< 6.3 km minimum pulse)"
    );
    assert!(
        escape_shade_uses_leap(&ws, 6_800.0, true, false, Some(ws.cap_mj)),
        "14 km/s ship with 0.25 s release delay must Leap for 6.8 km"
    );
}

#[test]
fn pure_heat_escape_calm_sublight_gate_only_applies_to_fast_leap_mild_heat() {
    let make_state = |sun_k: f64, in_k: f64, grace: f64, leap_mps: f64, cruise: f64, d1: f64, d2: f64| {
        let mut st = WorldState {
            pos: [1.5e10, 0.0, 0.0],
            sun_pos: [0.0; 3],
            external_k: sun_k,
            sunlit_external_k: sun_k,
            internal_k: in_k,
            heat_grace: grace,
            overheat_at_k: 500.0,
            cap_mj: 250.0,
            cap_max_mj: 250.0,
            ..WorldState::default()
        };
        st.ship_params.has_online_leap = true;
        st.ship_params.leap_speed_mps = leap_mps;
        st.ship_params.cruise_speed_mps = cruise;
        st.atlas_shades = vec![[1.5e10, d1, 0.0], [1.5e10, -d2, 0.0]];
        st
    };

    // 1. Fast-Leap (6.5 km/s) + mild sublight (peak_k ~ 553 K <= 580 K): prefers clean sublight.
    let mild_fast = make_state(560.0, 495.0, 0.0, 6_500.0, 61.35, 2_765.0, 4_235.0);
    let plans = enumerate_backups(&mild_fast, &SafetyCalibration::default());
    assert!(
        matches!(plans[0].primitive, BackupPrimitive::Shade { use_leap: false, .. }),
        "fast-Leap ship with mild sublight shade must prefer sublight: {:?}",
        plans[0].primitive
    );

    // 2. Fast-Leap (6.5 km/s) + hot sublight (peak_k ~ 621 K > 580 K, case 070): faster Leap wins.
    let hot_fast = make_state(666.0, 480.0, 0.0, 6_500.0, 45.0, 2_039.0, 4_961.0);
    let plans = enumerate_backups(&hot_fast, &SafetyCalibration::default());
    assert!(
        matches!(plans[0].primitive, BackupPrimitive::Shade { use_leap: true, .. }),
        "fast-Leap ship with hot sublight shade must still prefer faster Leap: {:?}",
        plans[0].primitive
    );

    // 3. Slow-Leap (2 km/s, case 161): never overrides time_to_safe_s even in mild 560 K sun.
    let mild_slow = make_state(560.0, 480.0, 0.4, 2_000.0, 45.0, 1_320.0, 5_960.0);
    let plans = enumerate_backups(&mild_slow, &SafetyCalibration::default());
    assert!(
        matches!(plans[0].primitive, BackupPrimitive::Shade { use_leap: true, .. }),
        "2 km/s ship must rank purely by time_to_safe_s: {:?}",
        plans[0].primitive
    );

    // 4. Case 376 (6 km/s, sublight 3.06 km vs clean 7.94 km Leap): long Leap is cooler and
    //    well past short-Leap overshoot risk, so Leap must win over the hotter sublight leg.
    let case_376 = make_state(560.0, 495.0, 0.0, 6_000.0, 77.7, 3_064.0, 7_936.0);
    let plans = enumerate_backups(&case_376, &SafetyCalibration::default());
    assert!(
        matches!(plans[0].primitive, BackupPrimitive::Shade { use_leap: true, .. }),
        "case 376 must pick the cooler 7.9 km Leap instead of crawling 3.1 km sublight: {:?}",
        plans[0].primitive
    );

    // 5. Case 425 (6.5 km/s estimate, sublight 4.47 km vs 6.53 km Leap) and case 448 (300 K
    //    start, sublight 2.13 km vs 8.87 km Leap): cooler longer Leap must win.
    for (label, st) in [
        ("case 425", make_state(560.0, 480.0, 0.0, 6_500.0, 77.7, 4_468.0, 6_532.0)),
        ("case 448", make_state(560.0, 300.0, 0.0, 6_500.0, 45.0, 2_130.0, 8_870.0)),
    ] {
        let plans = enumerate_backups(&st, &SafetyCalibration::default());
        assert!(
            matches!(plans[0].primitive, BackupPrimitive::Shade { use_leap: true, .. }),
            "{label} must prefer the cooler longer Leap over sublight: {:?}",
            plans[0].primitive
        );
    }

    // 6. Case 221 (6 km/s, close sublight 1.28 km vs 6.01 km Leap): keeps sublight preference.
    let case_221 = make_state(666.0, 420.0, 0.4, 6_000.0, 45.0, 1_275.0, 6_005.0);
    let plans = enumerate_backups(&case_221, &SafetyCalibration::default());
    assert!(
        matches!(plans[0].primitive, BackupPrimitive::Shade { use_leap: false, .. }),
        "case 221 must keep sublight over a 6.0 km Leap: {:?}",
        plans[0].primitive
    );
}

#[test]
fn resting_in_shade_with_estimate_only_stays_when_open_way_injures_but_leaves_for_attacker() {
    let cal = SafetyCalibration::default();
    let here = [1.5e10, 0.0, 0.0];
    let mut st = WorldState {
        pos: here,
        sun_pos: [0.0; 3],
        external_k: 2.7,
        sunlit_external_k: 666.0,
        internal_k: 495.0,
        overheat_at_k: 500.0,
        heat_grace: 0.95,
        cap_mj: 250.0,
        cap_max_mj: 250.0,
        thermal_salves: 0,
        shell_points: 10.0,
        shell_points_cap: 100.0,
        shade_leap_blocked: true,
        atlas_shades: vec![[1.5e10, 70_000.0, 0.0]],
        threats: ThreatSnapshot {
            known_hostile_evade: true,
            leap_first: true,
            estimate_only: true,
            known_hostile_pos: Some([1.5e10, 1_600.0, 0.0]),
            ..Default::default()
        },
        ..WorldState::default()
    };
    st.ship_params.has_online_leap = true;
    st.ship_params.leap_speed_mps = 6_000.0;
    st.ship_params.cruise_speed_mps = 143.0;

    let idle_dec = evaluate_safety_filter(
        &st,
        &ProposedAction::PreemptibleStep { target_pos: None },
        &cal,
    );
    match idle_dec {
        SafetyDecision::PreemptForBackup { backup, .. } => assert!(
            matches!(backup.primitive, BackupPrimitive::Hold),
            "resting ship in shade over estimate alone must hold when the open way injures: {:?}",
            backup.primitive
        ),
        other => panic!("expected Hold in shade over estimate alone, got {other:?}"),
    }

    st.threats.attacking_me = true;
    st.threats.under_active_fire = true;
    st.threats.estimate_only = false;
    st.threats.attacker_pos = Some([1.5e10, 1_600.0, 0.0]);
    let attack_dec = evaluate_safety_filter(
        &st,
        &ProposedAction::PreemptibleStep { target_pos: None },
        &cal,
    );
    match attack_dec {
        SafetyDecision::PreemptForBackup { backup, .. } => assert!(
            !matches!(backup.primitive, BackupPrimitive::Hold),
            "ship in shade must leave at once when under attack"
        ),
        other => panic!("expected PreemptForBackup under attack, got {other:?}"),
    }
}

#[test]
fn planned_flight_does_not_retreat_when_retreat_plus_restart_costs_more_than_continuing() {
    let cal = SafetyCalibration::default();
    let here = [1.5e10, 60_000.0, 0.0];
    let goal = [1.5e10, 100_000.0, 0.0];
    let mut st = WorldState {
        pos: here,
        sun_pos: [0.0; 3],
        external_k: 515.0,
        sunlit_external_k: 515.0,
        internal_k: 510.0,
        overheat_at_k: 500.0,
        heat_grace: 0.85,
        speed_mps: 143.0,
        cap_mj: 250.0,
        cap_max_mj: 250.0,
        thermal_salves: 0,
        shell_points: 0.0,
        shell_points_cap: 100.0,
        atlas_shades: vec![[1.5e10, 0.0, 0.0]],
        planned_flight: Some(PlannedFlightPath {
            goal,
            goal_in_shade: true,
            remaining_s: 280.0,
            peak_internal_k: 550.0,
            peak_grace: 1.0,
            expected_shell_injuries: 10.0,
            survives: true,
            leap_speed_mps: 0.0,
            max_shell_injuries: 50.0,
            initial_shell_points: 0.0,
            cap_recharge_mw: 0.0,
        }),
        ..WorldState::default()
    };
    st.ship_params.has_online_leap = false;
    st.ship_params.cruise_speed_mps = 143.0;

    let dec = evaluate_safety_filter(
        &st,
        &ProposedAction::PreemptibleStep { target_pos: Some(goal) },
        &cal,
    );
    assert!(
        matches!(dec, SafetyDecision::Allow { .. }),
        "slow flight must continue when retreating plus restarting costs more than finishing: {dec:?}"
    );
}

use super::*;

/// Per-step risk envelope, read exclusively by `chain`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct RiskEnvelope {
    /// Close Contacts 2 (`Hit`) and 3 (`Company`) for NPC ships ONLY while `world.hull_hp > hull_floor`.
    /// Never absorbs player fire or known hostile players.
    pub hull_floor: Option<f64>,
    /// When true (set for `wreck_round`, which handles the 15 to 40 km passive raider band by
    /// skipping the contested wreck and moving on), the outer safety chain only opens `Company`
    /// for NPC raiders at the 15 km hard floor (`STRONG_RAIDER_HARD_RANGE_M`). Locks, hits, and
    /// strong raiders within 15 km always trigger immediate cast-away.
    #[serde(default)]
    pub raider_15km_guard_only: bool,
    /// When true (set for `kite_drill` targeting Frail raiders), passive Frail Mycena proximity
    /// within 15 km does not open Contact 3 (`Company`) while `world.hull_hp > WEAK_RAIDER_HULL_FLOOR`
    /// (1,900 HP). Any target lock (`targeting_me`), hit, player, non-Frail raider (Dowser,
    /// Scrivener, Caird, etc.), or hull <= 1,900 still triggers immediate escape.
    #[serde(default)]
    pub allow_frail_company: bool,
    /// Maximum number of stationary non-hostile players tolerated within 25 km (`None` = no count
    /// limit; `Some(n)` = open Contact 3 if more than `n` players are within 25 km or any moves).
    pub parked_ok: Option<usize>,
    /// Optional per-step shell-injury ceiling for `salves_carry` (`WorldState::max_salve_shell`).
    pub max_shell: Option<f64>,
    /// Optional per-step minimum effective Thermal Salves for `salves_carry` (honored down to 1
    /// while `shell_points <= 30.0`; `None` preserves default 8).
    #[serde(default)]
    pub min_salves: Option<u32>,
}

/// The five contacts of the flight controller's safety chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SafetyContact {
    Heat,
    Hit,
    Company,
    StrainAndCorruption,
    Cover,
}

impl SafetyContact {
    /// After Contact 2 (`Hit`) or Contact 3 (`Company`) the active mission is dropped rather than
    /// resumed so the ship does not fly back into an attacker or hostile crowd.
    pub fn drops_mission(self) -> bool {
        matches!(self, Self::Hit | Self::Company)
    }
}

/// Result of evaluating the safety chain on one `(WorldState, RiskEnvelope)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ChainState {
    Closed {
        best_backup: BackupPlan,
        reason: String,
    },
    Open {
        contact: SafetyContact,
        /// `None` for Contact 5 (`Cover`, no feasible escape left: stay put and alarm).
        plan: Option<BackupPlan>,
        reason: String,
    },
}

impl ChainState {
    pub fn is_closed(&self) -> bool {
        matches!(self, Self::Closed { .. })
    }
}

impl RiskEnvelope {
    /// Whether the fire or lock the ship is under is absorbed by the step's envelope.
    /// Always false since 2026-12-20 (shale455 + zero-damage kiting rule): any lock
    /// (`targeting_me`), attack (`attacking_me`), combat hit, or hull damage rise ALWAYS breaks
    /// off at once. `allow_frail_company` and `hull_floor` only affect passive Contact 3 (`Company`).
    pub fn absorbs_fire(&self, _world: &WorldState) -> bool {
        false
    }
}

/// Pure safety chain: evaluates all five
/// contacts against `world` and `envelope`, keeping `evaluate_safety_filter` underneath.
///
/// - Contact 1 (`Heat`): filter forecast of grace, internal temp, and shell (docked or not).
/// - Contact 2 (`Hit`): combat `game_message`, `hull_low`, `hull_critical`, `attacked_by`,
///   `locked_by`, `attacking_me`, `targeting_me`, or `hull_damage` rising between polls.
///   Never suppressed by `hull_floor`: any lock or hit ends the step and casts away.
/// - Contact 3 (`Company`): known hostile player, NPC raider within its effective range (15 km
///   hard floor for every strong raider even with `hull_floor`; `hull_floor` relaxes only 15-40 km;
///   Frail Mycena uses 15 km when hull > 1,900), or `parked_ok` player count / moving player <= 25 km.
/// - Contact 4 (`StrainAndCorruption`): Rift Strain or Feral Corruption hazard.
/// - Contact 5 (`Cover`): no feasible escape left -> `plan: None` (stay put and alarm).
pub fn chain(
    world: &WorldState,
    envelope: &RiskEnvelope,
    cal: &SafetyCalibration,
) -> ChainState {
    let above_hull_floor = envelope.raider_15km_guard_only
        || envelope.hull_floor.is_some_and(|floor| world.hull_hp > floor);
    let npc_fire_absorbed = envelope.absorbs_fire(world);

    // Contact 2: Hit (combat event, attacking_me, targeting_me, or hull_damage rise between polls).
    let hit_active = world.threats.under_active_fire
        || world.threats.attacking_me
        || world.threats.targeting_me
        || world.threats.hull_damage_rose;
    if hit_active && !npc_fire_absorbed {
        let mut threat_world = world.clone();
        threat_world.threats.under_active_fire = true;
        let plan = plan_from_decision(evaluate_safety_filter(
            &threat_world,
            &ProposedAction::PreemptibleStep { target_pos: None },
            cal,
        ));
        let reason = if world.threats.hull_damage_rose {
            "it has taken damage".to_owned()
        } else if world.threats.attacking_me {
            "a ship attacks it".to_owned()
        } else if world.threats.targeting_me {
            "a ship has locked on to it".to_owned()
        } else {
            "it is under fire".to_owned()
        };
        return ChainState::Open {
            contact: SafetyContact::Hit,
            plan,
            reason,
        };
    }

    // Contact 3: Company (known hostile player, NPC raider within its effective company range,
    // or player crowd / moving player within 25 km when `parked_ok` is set).
    if world.threats.known_hostile_evade {
        let plan = plan_from_decision(evaluate_safety_filter(
            world,
            &ProposedAction::PreemptibleStep { target_pos: None },
            cal,
        ));
        let who = if world.threats.npc_fire_only { "raider" } else { "player" };
        return ChainState::Open {
            contact: SafetyContact::Company,
            plan,
            reason: format!("a {who} the ship has to leave is near"),
        };
    }
    // For `wreck_round` (`raider_15km_guard_only`), a lone passive weak raider (e.g. one Frail
    // Mycena at 9-10 km) while hull > 1,900 and without any lock/hit must NOT drop the round:
    // `wreck_round` skips the contested wreck and keeps looting (2026-12-20 round479/round480).
    let lone_weak_raider_in_wreck_round = envelope.raider_15km_guard_only
        && world.hull_hp > WEAK_RAIDER_HULL_FLOOR
        && !world.nearby_raiders.is_empty()
        && {
            let within_15: Vec<&NearbyRaider> = world
                .nearby_raiders
                .iter()
                .filter(|r| r.distance_m <= STRONG_RAIDER_HARD_RANGE_M)
                .collect();
            within_15.len() == 1 && is_weak_raider(&within_15[0].name)
        };
    let ignore_weak_for_drill =
        envelope.allow_frail_company && world.hull_hp > WEAK_RAIDER_HULL_FLOOR;
    if !lone_weak_raider_in_wreck_round
        && let Some((raider_d, limit_m, raider_pos, raider_name)) =
            triggering_company_raider_filtered(world, above_hull_floor, ignore_weak_for_drill)
    {
        let mut raider_world = world.clone();
        raider_world.threats.known_hostile_evade = true;
        raider_world.threats.npc_fire_only = true;
        if raider_world.threats.known_hostile_pos.is_none() {
            raider_world.threats.known_hostile_pos = raider_pos.or_else(|| {
                world
                    .nearby_raiders
                    .iter()
                    .min_by(|a, b| a.distance_m.total_cmp(&b.distance_m))
                    .and_then(|r| r.pos)
            });
        }
        let plan = plan_from_decision(evaluate_safety_filter(
            &raider_world,
            &ProposedAction::PreemptibleStep { target_pos: None },
            cal,
        ));
        return ChainState::Open {
            contact: SafetyContact::Company,
            plan,
            reason: format!(
                "{raider_name} at {:.1} km (<= {:.0} km company range)",
                raider_d * 0.001,
                limit_m * 0.001
            ),
        };
    }
    if let Some(limit) = envelope.parked_ok {
        let close_players: Vec<&NearbyPlayer> = world
            .nearby_players
            .iter()
            .filter(|p| dist(p.pos, world.pos) <= PLAYER_COMPANY_RANGE_M)
            .collect();
        let moving = close_players
            .iter()
            .find(|p| p.speed_mps > PLAYER_MOVING_SPEED_MPS);
        if moving.is_some() || close_players.len() > limit {
            let mut crowd_world = world.clone();
            crowd_world.threats.known_hostile_evade = true;
            if crowd_world.threats.known_hostile_pos.is_none() {
                crowd_world.threats.known_hostile_pos = moving
                    .copied()
                    .or_else(|| close_players.first().copied())
                    .map(|p| p.pos);
            }
            let plan = plan_from_decision(evaluate_safety_filter(
                &crowd_world,
                &ProposedAction::PreemptibleStep { target_pos: None },
                cal,
            ));
            let reason = if let Some(m) = moving {
                format!(
                    "player {} moving at {:.1} m/s within 25 km",
                    m.name, m.speed_mps
                )
            } else {
                format!(
                    "{} players within 25 km (exceeds parked_ok={limit})",
                    close_players.len()
                )
            };
            return ChainState::Open {
                contact: SafetyContact::Company,
                plan,
                reason,
            };
        }
    }

    // Star-level external heat (>= 1,000 K): open Heat immediately regardless of current internal
    // temperature so the ship casts away at once before align/charge pushes internal heat past the
    // 800 K cast limit.
    if !world.docked && world.external_k >= STAR_HEAT_EXTERNAL_K {
        let mut hot_world = world.clone();
        hot_world.heat_grace = hot_world.heat_grace.max(0.8);
        let plan = plan_from_decision(evaluate_safety_filter(
            &hot_world,
            &ProposedAction::PreemptibleStep { target_pos: None },
            cal,
        ));
        return ChainState::Open {
            contact: SafetyContact::Heat,
            plan,
            reason: format!(
                "star heat ({:.0} K outside >= {:.0} K): cast away immediately",
                world.external_k, STAR_HEAT_EXTERNAL_K
            ),
        };
    }

    // Extreme external heat (> 800 K): open Heat immediately without waiting for heat_grace when
    // internal temperature is already above 500 K OR when Newton heating predicts crossing the
    // 800 K cast start limit within 35 s (catching fast-heating hulls before overheating).
    let cast_limit_s = if !world.docked && world.external_k > EXTREME_HEAT_EXTERNAL_K {
        let eq_k = world.external_k + cal.idle_heat_offset_k;
        let tau = world.tau_heat_s.max(1.0);
        crate::thermal::seconds_to_temp(
            world.internal_k,
            eq_k,
            crate::thermal::CAST_SAFE_START_K,
            tau,
        )
    } else {
        f64::INFINITY
    };
    if world.external_k > EXTREME_HEAT_EXTERNAL_K
        && (world.internal_k > EXTREME_HEAT_CAST_INTERNAL_K
            || cast_limit_s <= super::EXTREME_HEAT_CAST_HORIZON_S)
    {
        let mut hot_world = world.clone();
        hot_world.heat_grace = hot_world.heat_grace.max(0.8);
        let plan = plan_from_decision(evaluate_safety_filter(
            &hot_world,
            &ProposedAction::PreemptibleStep { target_pos: None },
            cal,
        ));
        return ChainState::Open {
            contact: SafetyContact::Heat,
            plan,
            reason: format!(
                "extreme heat ({:.0} K outside > {:.0} K, {:.0} K inside, {:.0} s to 800 K cast limit): cast away before cast lockout",
                world.external_k,
                EXTREME_HEAT_EXTERNAL_K,
                world.internal_k,
                cast_limit_s.min(999.0)
            ),
        };
    }

    // Contacts 1 (Heat), 4 (Strain/Corruption), and 5 (Cover) via `evaluate_safety_filter`.
    let mut eval_world = world.clone();
    eval_world.max_salve_shell = envelope.max_shell;
    eval_world.min_salves_explore = envelope.min_salves;
    if npc_fire_absorbed {
        eval_world.threats.under_active_fire = false;
        eval_world.threats.observed_dps = 0.0;
    }
    match evaluate_safety_filter(
        &eval_world,
        &ProposedAction::PreemptibleStep { target_pos: None },
        cal,
    ) {
        SafetyDecision::Allow {
            best_backup,
            reason,
        } => ChainState::Closed {
            best_backup,
            reason,
        },
        SafetyDecision::PreemptForBackup { backup, reason, .. } => {
            let rl = reason.to_ascii_lowercase();
            let contact = if (world.strain_active() || world.corruption_active())
                && (rl.contains("strain") || rl.contains("corruption") || rl.contains("hazard"))
            {
                SafetyContact::StrainAndCorruption
            } else {
                SafetyContact::Heat
            };
            ChainState::Open {
                contact,
                plan: Some(backup),
                reason,
            }
        }
        SafetyDecision::RejectInfeasible {
            best_backup,
            reason,
        } => {
            // Once the ship is outside shade, ALWAYS fly the best non-Hold shade/escape backup
            // whatever `min_salves` and `max_shell` say (2026-12-20 20:24-20:34 UTC TestShipA
            // sunlit-escape and 23:01 UTC TestShipB HotSite regressions: never stand still in sunlight).
            let escape_plan = if !is_in_safe_set(&eval_world, cal) {
                best_backup
                    .filter(|p| !matches!(p.primitive, BackupPrimitive::Hold))
                    .or_else(|| best_non_hold_escape(&enumerate_backups(&eval_world, cal)))
            } else {
                None
            };
            ChainState::Open {
                contact: SafetyContact::Cover,
                plan: escape_plan,
                reason,
            }
        }
    }
}

pub(super) fn plan_from_decision(decision: SafetyDecision) -> Option<BackupPlan> {
    match decision {
        SafetyDecision::Allow { best_backup, .. } => Some(best_backup),
        SafetyDecision::PreemptForBackup { backup, .. } => Some(backup),
        SafetyDecision::RejectInfeasible { best_backup, .. } => best_backup,
    }
}

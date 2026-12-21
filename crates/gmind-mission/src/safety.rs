//! Minimal preflight and stop-on-threat safety gate for first flights.
//!
//! `gmind` refuses to start or continue a flight when another player is within 25 km, any ship is
//! targeting or attacking the ship, shell injuries exceed 30, hull damage rises mid-flight, or
//! internal heat approaches overheat while sunlit. It stops rather than evading or fighting.
//! This module is intentionally small and is meant to be replaced by the shared safety certifier
//! once calibration and replay stabilize, rather than growing into a second safety implementation.

use crate::resolve::parse_vec3;
use anyhow::{Context, Result};
use gmind_client::GhostClient;
use serde::Serialize;
use serde_json::{Value, json};

/// Safety thresholds enforced before and during a mission.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SafetyLimits {
    /// Minimum distance in metres to any other player ship.
    pub player_clearance_m: f64,
    /// Maximum tolerated shell injury points before refusing flight.
    pub max_shell_injuries: f64,
    /// External temperature (K) at or above which the ship is treated as sunlit.
    pub sunlit_k: f64,
    /// Margin below `overheat_at` (K) at which sunlit flight aborts and stops.
    pub overheat_margin_k: f64,
}

impl Default for SafetyLimits {
    fn default() -> Self {
        Self {
            player_clearance_m: 25_000.0,
            max_shell_injuries: 30.0,
            sunlit_k: 300.0,
            overheat_margin_k: 50.0,
        }
    }
}

/// Summary of another ship observed by `list_ships`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct NearbyShipSummary {
    pub ball_id: String,
    pub name: String,
    pub type_name: String,
    pub npc: bool,
    pub distance_m: f64,
    pub targeting_me: bool,
    pub attacking_me: bool,
}

/// Point-in-time ship, thermal, shell, vitals, and threat snapshot.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SafetySnapshot {
    pub in_space: bool,
    pub ship_ball_id: Option<String>,
    pub ship_name: String,
    pub ship_type: String,
    pub solar_system_id: u64,
    pub position: Option<[f64; 3]>,
    pub speed: f64,
    pub external_k: f64,
    pub internal_k: f64,
    pub overheat_at_k: f64,
    pub shell_points: f64,
    pub shell_points_cap: f64,
    pub hull_hp: f64,
    pub hull_damage: f64,
    pub capacitor: f64,
    pub capacitor_capacity: f64,
    pub fuel: f64,
    pub nearby_players: Vec<NearbyShipSummary>,
    pub aggressors: Vec<NearbyShipSummary>,
}

impl SafetySnapshot {
    pub fn is_shaded(&self, sunlit_k: f64) -> bool {
        self.external_k < sunlit_k
    }
}

/// Decision produced by preflight or in-flight safety evaluation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SafetyVerdict {
    Safe,
    Refuse(Vec<String>),
}

impl SafetyVerdict {
    pub fn is_safe(&self) -> bool {
        matches!(self, SafetyVerdict::Safe)
    }

    pub fn reasons(&self) -> &[String] {
        match self {
            SafetyVerdict::Safe => &[],
            SafetyVerdict::Refuse(reasons) => reasons,
        }
    }
}

/// Reads ship state, temperature, shell status, vitals, and nearby ships in one 5-call batch.
pub async fn read_safety_snapshot(
    client: &mut impl GhostClient,
    limits: &SafetyLimits,
) -> Result<SafetySnapshot> {
    let batch = client
        .call_batch(&[
            ("get_ship_state", json!({})),
            ("get_temperature", json!({})),
            ("get_shell_status", json!({})),
            ("get_vitals", json!({})),
            ("list_ships", json!({})),
        ])
        .await
        .context("reading safety snapshot")?;

    let mut iter = batch.into_iter();
    let ship = iter
        .next()
        .context("missing get_ship_state reply")?
        .context("get_ship_state failed")?;
    let temp = iter
        .next()
        .context("missing get_temperature reply")?
        .context("get_temperature failed")?;
    let shell = iter
        .next()
        .context("missing get_shell_status reply")?
        .context("get_shell_status failed")?;
    let vitals = iter
        .next()
        .context("missing get_vitals reply")?
        .context("get_vitals failed")?;
    let ships = iter
        .next()
        .context("missing list_ships reply")?
        .context("list_ships failed")?;

    Ok(snapshot_from_values(&ship, &temp, &shell, &vitals, &ships, limits))
}

/// Constructs a `SafetySnapshot` from raw Ghost Protocol command replies.
pub fn snapshot_from_values(
    ship: &Value,
    temp: &Value,
    shell: &Value,
    vitals: &Value,
    ships: &Value,
    limits: &SafetyLimits,
) -> SafetySnapshot {
    let ship_ball_id = ship["ball_id"]
        .as_str()
        .map(str::to_owned)
        .or_else(|| ship["ball_id"].as_u64().map(|n| n.to_string()));

    let mut nearby_players = Vec::new();
    let mut aggressors = Vec::new();

    for entry in ships["ships"].as_array().into_iter().flatten() {
        let ball_id = entry["ball_id"]
            .as_str()
            .map(str::to_owned)
            .or_else(|| entry["ball_id"].as_u64().map(|n| n.to_string()))
            .unwrap_or_default();
        if !ball_id.is_empty() && Some(ball_id.as_str()) == ship_ball_id.as_deref() {
            continue;
        }
        let npc = entry["npc"].as_bool().unwrap_or(false);
        let distance_m = entry["distance"].as_f64().unwrap_or(f64::INFINITY);
        let targeting_me = entry["targeting_me"].as_bool().unwrap_or(false);
        let attacking_me = entry["attacking_me"].as_bool().unwrap_or(false);
        let name = entry["pilot_name"]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| entry["name"].as_str().filter(|s| !s.trim().is_empty()))
            .unwrap_or("")
            .to_owned();
        let type_name = entry["type_name"].as_str().unwrap_or("").to_owned();

        let summary = NearbyShipSummary {
            ball_id,
            name,
            type_name,
            npc,
            distance_m,
            targeting_me,
            attacking_me,
        };

        if attacking_me || targeting_me {
            aggressors.push(summary.clone());
        }
        // Treat unknown `npc` (null/absent) conservatively as a potential player ship.
        if !npc && distance_m <= limits.player_clearance_m {
            nearby_players.push(summary);
        }
    }

    nearby_players.sort_by(|a, b| a.distance_m.total_cmp(&b.distance_m));
    aggressors.sort_by(|a, b| a.distance_m.total_cmp(&b.distance_m));

    SafetySnapshot {
        in_space: ship["in_space"].as_bool().unwrap_or(false),
        ship_ball_id,
        ship_name: ship["ship_name"].as_str().unwrap_or("").to_owned(),
        ship_type: ship["type_name"].as_str().unwrap_or("").to_owned(),
        solar_system_id: ship["solar_system_id"].as_u64().unwrap_or(0),
        position: parse_vec3(&ship["position"]),
        speed: ship["speed"].as_f64().unwrap_or(0.0),
        external_k: temp["external"].as_f64().unwrap_or(0.0),
        internal_k: temp["internal"].as_f64().unwrap_or(0.0),
        overheat_at_k: temp["overheat_at"].as_f64().unwrap_or(500.0),
        shell_points: shell["shell_points"].as_f64().unwrap_or(0.0),
        shell_points_cap: shell["shell_points_cap"].as_f64().unwrap_or(100.0),
        hull_hp: vitals["hull_hp"].as_f64().unwrap_or(0.0),
        hull_damage: vitals["hull_damage"].as_f64().unwrap_or(0.0),
        capacitor: vitals["capacitor"].as_f64().unwrap_or(0.0),
        capacitor_capacity: vitals["capacitor_capacity"].as_f64().unwrap_or(0.0),
        fuel: vitals["fuel"].as_f64().unwrap_or(0.0),
        nearby_players,
        aggressors,
    }
}

/// Evaluates whether it is safe to start a mission.
pub fn evaluate_preflight(snapshot: &SafetySnapshot, limits: &SafetyLimits) -> SafetyVerdict {
    let mut reasons = Vec::new();
    if !snapshot.in_space {
        reasons.push("ship is not in space".into());
    }
    for player in &snapshot.nearby_players {
        let label = if !player.name.is_empty() {
            player.name.as_str()
        } else if !player.type_name.is_empty() {
            player.type_name.as_str()
        } else {
            "unknown ship"
        };
        reasons.push(format!(
            "player ship \"{label}\" is {:.1} km away (clearance {:.0} km)",
            player.distance_m / 1000.0,
            limits.player_clearance_m / 1000.0
        ));
    }
    for agg in &snapshot.aggressors {
        let action = if agg.attacking_me {
            "attacking"
        } else {
            "targeting"
        };
        let label = if !agg.name.is_empty() {
            agg.name.as_str()
        } else if !agg.type_name.is_empty() {
            agg.type_name.as_str()
        } else {
            "ship"
        };
        reasons.push(format!(
            "{label} ({:.1} km) is {action} your ship",
            agg.distance_m / 1000.0
        ));
    }
    if snapshot.shell_points > limits.max_shell_injuries {
        reasons.push(format!(
            "shell injuries {:.1} exceed limit {:.1}",
            snapshot.shell_points, limits.max_shell_injuries
        ));
    }
    if reasons.is_empty() {
        SafetyVerdict::Safe
    } else {
        SafetyVerdict::Refuse(reasons)
    }
}

/// Evaluates safety during an active flight or wait step.
pub fn evaluate_inflight(
    snapshot: &SafetySnapshot,
    baseline_hull_damage: f64,
    limits: &SafetyLimits,
) -> SafetyVerdict {
    let mut reasons = match evaluate_preflight(snapshot, limits) {
        SafetyVerdict::Safe => Vec::new(),
        SafetyVerdict::Refuse(r) => r,
    };
    if snapshot.hull_damage > baseline_hull_damage + 0.5 {
        reasons.push(format!(
            "hull damage increased from {:.1} to {:.1}",
            baseline_hull_damage, snapshot.hull_damage
        ));
    }
    let heat_limit = (snapshot.overheat_at_k - limits.overheat_margin_k).max(0.0);
    if !snapshot.is_shaded(limits.sunlit_k) && snapshot.internal_k >= heat_limit {
        reasons.push(format!(
            "internal temperature {:.1} K reached warning margin ({:.1} K below overheat {:.1} K) in sunlight",
            snapshot.internal_k, limits.overheat_margin_k, snapshot.overheat_at_k
        ));
    }
    if reasons.is_empty() {
        SafetyVerdict::Safe
    } else {
        SafetyVerdict::Refuse(reasons)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn accepts_clean_space_snapshot() {
        let snap = safe_snapshot();
        assert_eq!(evaluate_preflight(&snap, &SafetyLimits::default()), SafetyVerdict::Safe);
    }

    #[test]
    fn refuses_nearby_player_aggressor_and_high_shell() {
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
        assert_eq!(verdict.reasons().len(), 3);
    }

    #[test]
    fn inflight_aborts_on_hull_damage_or_sunlit_heat() {
        let limits = SafetyLimits::default();
        let mut snap = safe_snapshot();
        snap.hull_damage = 42.0;
        snap.external_k = 620.0;
        snap.internal_k = 460.0;
        let verdict = evaluate_inflight(&snap, 0.0, &limits);
        assert!(!verdict.is_safe());
        assert_eq!(verdict.reasons().len(), 2);
    }
}

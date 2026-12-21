//! Shared Ghost Protocol self-cast quote/status parsing, state machine, solar-scatter dogleg
//! geometry, Stargate prompt classification, and escape-cast policy.
//!
//! Used by both `gmind-mission` and external consumers so live `get_cast_quote`, `get_cast_status`,
//! `cast_plot`, `cast_commit`, and combat/thermal escape-cast decisions share one tested source of
//! truth.

use crate::leap::simulate_leap_leg;
use crate::safety_filter::{
    BACKUP_LEAP_MIN_DISTANCE_M, BackupPlan, BackupPrimitive, WorldState, triggering_company_raider,
};
use crate::shapes::{Vec3, norm, sub};
use crate::thermal::CAST_HEAT_LIMIT_K;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Minimum in-system hop-cast distance in metres.
pub const HOP_MIN_M: f64 = 1_000.0;
/// Maximum distance (m) to trust an unproven live rock shadow in >= 500 K heat when casting gear
/// is fitted: farther than this, casting outward to cold open space beats a long sunlit Leap.
pub const MAX_UNPROVEN_HEAT_SHADE_M: f64 = 150_000.0;

/// Parsed live response from `get_cast_quote`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CastQuote {
    pub target_id: u64,
    pub castable: bool,
    pub limit: String,
    pub distance_m: f64,
    pub arrival: f64,
    pub charge_s: Option<f64>,
    pub transit_s: Option<f64>,
    pub landing_spread_m: f64,
    pub cooldown_s: f64,
    pub settle_left_s: f64,
    pub wait_after_s: f64,
    pub fuel_kg: Option<f64>,
    pub fuel_held_kg: Option<f64>,
    pub fuel_open_kg: Option<f64>,
    pub fuel_travel_kg: Option<f64>,
    pub fuel_short: bool,
    pub fuel_kind: Option<String>,
    pub heat_k: f64,
    pub temperature_k: Option<f64>,
    pub heat_limit_k: f64,
    pub walled: bool,
    pub wall_mw: Option<f64>,
    pub spare_mw: Option<f64>,
    pub no_generator: bool,
    pub over_capacity: bool,
    pub why_not: Option<String>,
}

/// Parses a live `get_cast_quote` JSON response (either unwrapped result or `{"result": ...}`).
pub fn parse_cast_quote(v: &Value) -> Option<CastQuote> {
    let root = v.get("result").unwrap_or(v);
    if !root.is_object() {
        return None;
    }
    let f64_opt = |k: &str| {
        root.get(k)
            .and_then(Value::as_f64)
            .filter(|x| x.is_finite())
    };
    Some(CastQuote {
        target_id: root.get("target_id").and_then(Value::as_u64).unwrap_or(0),
        castable: root
            .get("castable")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        limit: root
            .get("limit")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned(),
        distance_m: f64_opt("distance")
            .or_else(|| f64_opt("distance_m"))
            .unwrap_or(0.0),
        arrival: f64_opt("arrival").unwrap_or(1.0),
        charge_s: f64_opt("charge_s"),
        transit_s: f64_opt("transit_s"),
        landing_spread_m: f64_opt("landing_spread")
            .or_else(|| f64_opt("landing_spread_m"))
            .unwrap_or(0.0),
        cooldown_s: f64_opt("cooldown_s").unwrap_or(0.0),
        settle_left_s: f64_opt("settle_left_s").unwrap_or(0.0),
        wait_after_s: f64_opt("wait_after_s").unwrap_or(0.0),
        fuel_kg: f64_opt("fuel_kg"),
        fuel_held_kg: f64_opt("fuel_held_kg"),
        fuel_open_kg: f64_opt("fuel_open_kg"),
        fuel_travel_kg: f64_opt("fuel_travel_kg"),
        fuel_short: root
            .get("fuel_short")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        fuel_kind: root
            .get("fuel_kind")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        heat_k: f64_opt("heat_k").unwrap_or(0.0),
        temperature_k: f64_opt("temperature_k"),
        heat_limit_k: f64_opt("heat_limit_k").unwrap_or(CAST_HEAT_LIMIT_K),
        walled: root
            .get("walled")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        wall_mw: f64_opt("wall_mw"),
        spare_mw: f64_opt("spare_mw"),
        no_generator: root
            .get("no_generator")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        over_capacity: root
            .get("over_capacity")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        why_not: root
            .get("why_not")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned),
    })
}

/// Actionable preflight verdict for a `get_cast_quote` response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum CastQuoteVerdict {
    /// Quote is castable and arrival probability meets the safety floor.
    Ready,
    /// Emitters are still settling from a previous cast; wait `seconds`.
    WaitSettle { seconds: f64 },
    /// Ship is on cast cooldown or cooling down; wait `seconds`.
    WaitCooldown { seconds: f64 },
    /// Peak post-cast temperature exceeds `heat_limit_k` and ship cannot cool here; seek shade.
    CoolInShade {
        temperature_k: f64,
        heat_k: f64,
        heat_limit_k: f64,
    },
    /// Generator fuel bays lack required fuel for this cast.
    Refuel {
        fuel_kind: String,
        need_kg: f64,
        held_kg: f64,
    },
    /// Game reports `castable: true`, but `arrival` is below `min_arrival_prob`.
    LowArrivalRisk { arrival: f64, min_arrival_prob: f64 },
    /// Non-transient refusal (power wall, no generator, over capacity, out of range, etc.).
    Refused { reason: String },
}

/// Evaluates a live `CastQuote` before calling `cast_plot` / `cast_commit`.
///
/// Explicitly guards the case where `castable: true` ignores `arrival` (so a cast with low
/// `arrival` would commit and break mid-transit).
pub fn evaluate_cast_quote(quote: &CastQuote, min_arrival_prob: f64) -> CastQuoteVerdict {
    if quote.settle_left_s > 0.0 {
        return CastQuoteVerdict::WaitSettle {
            seconds: quote.settle_left_s,
        };
    }
    if quote.no_generator {
        return CastQuoteVerdict::Refused {
            reason: "no fuelled generator online".to_owned(),
        };
    }
    if quote.walled {
        return CastQuoteVerdict::Refused {
            reason: format!(
                "interstellar power wall: need {:.1} MW spare, have {:.1} MW",
                quote.wall_mw.unwrap_or(0.0),
                quote.spare_mw.unwrap_or(0.0)
            ),
        };
    }
    if quote.over_capacity {
        return CastQuoteVerdict::Refused {
            reason: "bubble over payload capacity (carry less or fit more Cast Torches)".to_owned(),
        };
    }
    if quote.fuel_short {
        return CastQuoteVerdict::Refuel {
            fuel_kind: quote
                .fuel_kind
                .clone()
                .unwrap_or_else(|| "field".to_owned()),
            need_kg: quote.fuel_kg.unwrap_or(0.0),
            held_kg: quote.fuel_held_kg.unwrap_or(0.0),
        };
    }
    if !quote.castable {
        let wait_s = quote.cooldown_s.max(quote.wait_after_s);
        if wait_s > 0.0 {
            return CastQuoteVerdict::WaitCooldown { seconds: wait_s };
        }
        if let Some(t) = quote.temperature_k
            && t + quote.heat_k > quote.heat_limit_k
        {
            return CastQuoteVerdict::CoolInShade {
                temperature_k: t,
                heat_k: quote.heat_k,
                heat_limit_k: quote.heat_limit_k,
            };
        }
        return CastQuoteVerdict::Refused {
            reason: quote
                .why_not
                .clone()
                .unwrap_or_else(|| format!("not castable (limit={})", quote.limit)),
        };
    }
    if quote.arrival < min_arrival_prob {
        return CastQuoteVerdict::LowArrivalRisk {
            arrival: quote.arrival,
            min_arrival_prob,
        };
    }
    CastQuoteVerdict::Ready
}

/// Parsed live response from `get_cast_status`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CastStatus {
    pub plotted: bool,
    pub charging: bool,
    pub committed: bool,
    pub aligned: Option<bool>,
    pub off_rad: Option<f64>,
    pub circle_rad: Option<f64>,
    pub phase_name: Option<String>,
    pub phase_left_s: Option<f64>,
    pub within_system: Option<bool>,
    pub arrival_present: bool,
    pub arrival_outcome: Option<String>,
    pub arrival_where: Option<String>,
    pub arrival_off_m: Option<f64>,
}

/// Parses a live `get_cast_status` JSON response (unwrapped or `{"result": ...}`).
///
/// Handles real live responses where `plot` is an object (`{"aligned": true, "off_rad": ...}`) or
/// `null` with no top-level `"plotted"` boolean, as well as legacy flat `"plotted"` / `"aligned"` /
/// `"ready"` shapes.
pub fn parse_cast_status(v: &Value) -> Option<CastStatus> {
    let root = v.get("result").unwrap_or(v);
    if !root.is_object() {
        return None;
    }
    let plot = root.get("plot").and_then(Value::as_object);
    let phase = root.get("phase").and_then(Value::as_object);
    let arrival_val = root.get("arrival");
    let arrival = arrival_val.and_then(Value::as_object);
    let plotted = plot.is_some()
        || root
            .get("plotted")
            .and_then(Value::as_bool)
            .unwrap_or(false);
    let aligned = plot
        .and_then(|p| p.get("aligned"))
        .and_then(Value::as_bool)
        .or_else(|| root.get("aligned").and_then(Value::as_bool))
        .or_else(|| root.get("ready").and_then(Value::as_bool));
    let off_rad = plot
        .and_then(|p| p.get("off_rad"))
        .and_then(Value::as_f64)
        .or_else(|| root.get("off_rad").and_then(Value::as_f64));
    Some(CastStatus {
        plotted,
        charging: root
            .get("charging")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        committed: root
            .get("committed")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        aligned,
        off_rad,
        circle_rad: plot
            .and_then(|p| p.get("circle_rad"))
            .and_then(Value::as_f64),
        phase_name: phase
            .and_then(|p| p.get("name"))
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        phase_left_s: phase.and_then(|p| p.get("left_s")).and_then(Value::as_f64),
        within_system: phase
            .and_then(|p| p.get("within_system"))
            .and_then(Value::as_bool),
        arrival_present: arrival_val.is_some_and(|a| !a.is_null()),
        arrival_outcome: arrival
            .and_then(|a| a.get("outcome"))
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        arrival_where: arrival
            .and_then(|a| a.get("where"))
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        arrival_off_m: arrival.and_then(|a| a.get("off_m")).and_then(Value::as_f64),
    })
}

/// Next step for an automated self-cast loop (`cast_plot` -> align -> `cast_commit` -> transit -> land).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CastProgress {
    /// No active plot or cast; call `cast_plot`.
    NeedPlot,
    /// Plot exists and onboard computer is turning the ship onto the vector; keep polling.
    WaitAlign,
    /// Aligned inside `circle_rad` and not charging yet; safe to call `cast_commit` once.
    ReadyToCommit,
    /// `cast_commit` returned `pending: true` or server is charging/forming/transiting; wait, never re-commit.
    WaitTransit,
    /// Cast landed (`phase = landing, left_s = 0` or `arrival` updated).
    Landed { outcome: String },
    /// Cast charge was aborted/stopped by the server.
    Stopped,
}

/// Determines the next action in a self-cast state machine without double-committing during the
/// 5-18 s on-chain fuel-bay read window (`cast_commit` returning `pending: true`).
pub fn next_cast_action(
    status: &CastStatus,
    commit_pending: bool,
    prior_arrival_outcome: Option<&str>,
) -> CastProgress {
    let phase = status.phase_name.as_deref().unwrap_or("");
    if phase == "stopped" {
        return CastProgress::Stopped;
    }
    if status.charging || matches!(phase, "charge" | "formation" | "transit") {
        return CastProgress::WaitTransit;
    }
    if phase == "landing" && status.phase_left_s.unwrap_or(1.0) <= 0.0 && !status.plotted {
        let out = status
            .arrival_outcome
            .clone()
            .unwrap_or_else(|| "arrived".to_owned());
        return CastProgress::Landed { outcome: out };
    }
    if commit_pending {
        if let Some(out) = status.arrival_outcome.as_deref()
            && prior_arrival_outcome != Some(out)
            && !status.plotted
        {
            return CastProgress::Landed {
                outcome: out.to_owned(),
            };
        }
        return CastProgress::WaitTransit;
    }
    if !status.plotted {
        return CastProgress::NeedPlot;
    }
    if status.aligned == Some(true) {
        CastProgress::ReadyToCommit
    } else {
        CastProgress::WaitAlign
    }
}

/// Builds exact `cast_plot` arguments for an in-system point-to-point hop (`target_id: 0`) from
/// `ship_pos` to `target_pos`. Returns `None` if `target_pos` is closer than `HOP_MIN_M` (1,000 m).
pub fn hop_cast_plot_args(ship_pos: Vec3, target_pos: Vec3, align: bool) -> Option<Value> {
    let dist = norm(sub(target_pos, ship_pos));
    if !dist.is_finite() || dist < HOP_MIN_M {
        return None;
    }
    Some(json!({
        "target_id": 0,
        "align": align,
        "distance": dist,
        "x": target_pos[0],
        "y": target_pos[1],
        "z": target_pos[2],
    }))
}

/// Checks whether the Sun at `[0, 0, 0]` lies inside the Gabriel sphere of a cast from
/// `ship_pos` to `target_pos` (`dot(ship_pos, target_pos) < 0`), which widens solar landing scatter.
pub fn sun_in_cast_gabriel_sphere(ship_pos: Vec3, target_pos: Vec3) -> bool {
    ship_pos[0] * target_pos[0] + ship_pos[1] * target_pos[1] + ship_pos[2] * target_pos[2] < 0.0
}

/// Computes a single cold-space dogleg waypoint around the Sun (`[0, 0, 0]`) whenever
/// `sun_in_cast_gabriel_sphere(ship_pos, target_pos)` is true so both legs keep the Sun strictly
/// outside their Gabriel spheres.
pub fn sun_dogleg_waypoint(
    ship_pos: Vec3,
    target_pos: Vec3,
    min_sun_radius_m: f64,
) -> Option<Vec3> {
    if !sun_in_cast_gabriel_sphere(ship_pos, target_pos) {
        return None;
    }
    let ra = norm(ship_pos);
    let rb = norm(target_pos);
    if ra <= 1.0 || rb <= 1.0 {
        return None;
    }
    let ua = [ship_pos[0] / ra, ship_pos[1] / ra, ship_pos[2] / ra];
    let ub = [target_pos[0] / rb, target_pos[1] / rb, target_pos[2] / rb];
    let sum = [ua[0] + ub[0], ua[1] + ub[1], ua[2] + ub[2]];
    let s_norm = norm(sum);
    if s_norm < 1e-6 {
        return None;
    }
    let bis = [sum[0] / s_norm, sum[1] / s_norm, sum[2] / s_norm];
    let r = ra.min(rb).max(min_sun_radius_m);
    let p = [bis[0] * r, bis[1] * r, bis[2] * r];
    if sun_in_cast_gabriel_sphere(ship_pos, p) || sun_in_cast_gabriel_sphere(p, target_pos) {
        None
    } else {
        Some(p)
    }
}

/// Safety classification for a Stargate `jump` confirmation prompt (`list_prompts`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StargatePromptSafety {
    /// Destination gate is confirmed Dormant (ruined) or Unfueled -- do not auto-confirm.
    OneWayTrap,
    /// Destination gate state is Unknown (unvisited).
    UnknownDestination,
    /// Unrelated or non-blocking prompt.
    Other,
}

/// Classifies a `list_prompts` title/key/body string produced by `jump`.
pub fn classify_stargate_jump_prompt(prompt_text: &str) -> StargatePromptSafety {
    let low = prompt_text.to_ascii_lowercase();
    if low.contains("dormant")
        || low.contains("ruined")
        || low.contains("unfueled")
        || low.contains("unfuelled")
        || low.contains("no fuel")
    {
        StargatePromptSafety::OneWayTrap
    } else if low.contains("unknown")
        && (low.contains("stargate") || low.contains("jump") || low.contains("gate"))
    {
        StargatePromptSafety::UnknownDestination
    } else {
        StargatePromptSafety::Other
    }
}

/// Whether `point` can be reached in one Leap with the capacitor aboard (or sublight when close).
pub fn point_within_a_leap(point: Vec3, state: &WorldState) -> bool {
    let d = norm(sub(point, state.pos));
    if d < BACKUP_LEAP_MIN_DISTANCE_M {
        return true;
    }
    if !state.ship_params.has_online_leap
        || state.ship_params.leap_speed_mps <= state.ship_params.cruise_speed_mps * 2.0
    {
        return false;
    }
    let leg = simulate_leap_leg(&state.ship_params, d, 1_500.0, 0.8, false);
    leg.cap_used_mj <= state.cap_mj + 0.5
}

/// Whether a backup plan's shade destination can be reached in one Leap (or after its recharge).
pub fn shade_within_a_leap(plan: &BackupPlan, state: &WorldState) -> bool {
    if plan.recharge_to_mj.is_some() {
        return true;
    }
    match &plan.primitive {
        BackupPrimitive::Hold => false,
        BackupPrimitive::Shade { point, .. } => point_within_a_leap(*point, state),
        BackupPrimitive::AwayThenShade { shade_point, .. } => {
            point_within_a_leap(*shade_point, state)
        }
    }
}

/// True when the ship is in >= overheat heat, cool enough inside to cast (< 795 K), and has no
/// proven shade within a reasonable Leap so casting 300 Gm outward to cold open space is safer.
pub fn should_cast_out_of_heat(state: &WorldState, plan: &BackupPlan) -> bool {
    if state.external_k < state.overheat_at_k || state.internal_k >= CAST_HEAT_LIMIT_K - 5.0 {
        return false;
    }
    if state.external_k > crate::safety_filter::EXTREME_HEAT_EXTERNAL_K
        && state.internal_k > crate::safety_filter::EXTREME_HEAT_CAST_INTERNAL_K
    {
        return true;
    }
    match &plan.primitive {
        BackupPrimitive::Hold => true,
        BackupPrimitive::Shade {
            point,
            from_atlas_fallback,
            in_kill_zone,
            despawnable,
            ..
        } => {
            if *in_kill_zone || !shade_within_a_leap(plan, state) {
                return true;
            }
            if *from_atlas_fallback {
                return false;
            }
            state.failed_shades_in_system > 0
                || *despawnable
                || norm(sub(*point, state.pos)) > MAX_UNPROVEN_HEAT_SHADE_M
        }
        BackupPrimitive::AwayThenShade { .. } => false,
    }
}

/// Shared combat/thermal/strain cast-escape decision.
///
/// When online casting gear (`Torchlighter` + `Cast Torch`) is fitted, internal heat is below
/// `CAST_HEAT_LIMIT_K`, and fuel bays are not below the minimum in-system cast opening cost (55 kg),
/// cast away immediately on raider lock/fire/company, active hostile fire/lock, known hostile evade,
/// extreme heat, rift strain, or whenever the nearest shade lies outside a single Leap.
pub fn should_cast_for_escape(
    ws: &WorldState,
    plan: Option<&BackupPlan>,
    has_cast_gear: bool,
    has_aggressors: bool,
) -> bool {
    if !has_cast_gear
        || ws.internal_k >= CAST_HEAT_LIMIT_K - 5.0
        || (ws.fuel_kg > 0.0 && ws.fuel_kg < 55.0)
    {
        return false;
    }
    let heat_cast = plan.is_some_and(|p| should_cast_out_of_heat(ws, p));
    let strain_cast = ws.strain_active();
    let raider_hit = (ws.threats.npc_fire_only
        && (ws.threats.hull_damage_rose
            || ws.threats.observed_dps > 0.0
            || ws.threats.attacking_me
            || ws.threats.targeting_me
            || ws.threats.under_active_fire))
        || triggering_company_raider(ws).is_some();
    let active_fire_or_hostile = has_aggressors
        || ws.threats.under_active_fire
        || ws.threats.attacking_me
        || ws.threats.targeting_me
        || ws.threats.hull_damage_rose
        || ws.threats.known_hostile_evade;
    let no_shade_in_a_leap = match plan.map(|p| &p.primitive) {
        None | Some(BackupPrimitive::Hold) => true,
        Some(BackupPrimitive::Shade { .. }) => {
            let p = plan.unwrap();
            p.outcome.in_kill_zone || !shade_within_a_leap(p, ws)
        }
        Some(BackupPrimitive::AwayThenShade { escape_point, .. }) => {
            !point_within_a_leap(*escape_point, ws)
        }
    };
    heat_cast || strain_cast || raider_hit || active_fire_or_hostile || no_shade_in_a_leap
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_cast_status_handles_real_nested_plot_without_top_level_plotted() {
        let aligning = json!({
            "arrival": null,
            "charging": false,
            "phase": null,
            "plot": {
                "aligned": false,
                "circle_rad": 0.2618,
                "off_rad": 1.124
            }
        });
        let st = parse_cast_status(&aligning).unwrap();
        assert!(st.plotted);
        assert_eq!(st.aligned, Some(false));
        assert!(!st.arrival_present);
        assert_eq!(next_cast_action(&st, false, None), CastProgress::WaitAlign);

        let aligned = json!({
            "arrival": null,
            "charging": false,
            "phase": null,
            "plot": {
                "aligned": true,
                "circle_rad": 0.2618,
                "off_rad": 5.7e-6
            }
        });
        let st2 = parse_cast_status(&aligned).unwrap();
        assert!(st2.plotted);
        assert_eq!(st2.aligned, Some(true));
        assert_eq!(
            next_cast_action(&st2, false, None),
            CastProgress::ReadyToCommit
        );

        let landed = json!({
            "arrival": {"outcome": "arrived", "off_m": 8.2},
            "charging": false,
            "phase": null,
            "plot": null
        });
        let st3 = parse_cast_status(&landed).unwrap();
        assert!(!st3.plotted);
        assert!(st3.arrival_present);
        assert_eq!(
            next_cast_action(&st3, true, None),
            CastProgress::Landed {
                outcome: "arrived".into()
            }
        );
    }

    #[test]
    fn evaluate_cast_quote_handles_cooldown_settle_fuel_and_arrival_floor() {
        let cd = parse_cast_quote(&json!({
            "castable": false,
            "arrival": 1.0,
            "cooldown_s": 14.5
        }))
        .unwrap();
        assert_eq!(
            evaluate_cast_quote(&cd, 0.95),
            CastQuoteVerdict::WaitCooldown { seconds: 14.5 }
        );

        let low = parse_cast_quote(&json!({
            "castable": true,
            "arrival": 0.40
        }))
        .unwrap();
        assert!(matches!(
            evaluate_cast_quote(&low, 0.95),
            CastQuoteVerdict::LowArrivalRisk { .. }
        ));
    }

    #[test]
    fn classify_stargate_jump_prompt_blocks_one_way_traps() {
        assert_eq!(
            classify_stargate_jump_prompt("Warning: destination stargate is Dormant (ruined)"),
            StargatePromptSafety::OneWayTrap
        );
        assert_eq!(
            classify_stargate_jump_prompt("Destination stargate state is Unknown"),
            StargatePromptSafety::UnknownDestination
        );
        assert_eq!(
            classify_stargate_jump_prompt("Jump confirmed"),
            StargatePromptSafety::Other
        );
    }

    #[test]
    fn sun_dogleg_clears_gabriel_sphere_on_both_legs() {
        let a = [100_000_000_000.0, 10_000_000_000.0, 0.0];
        let b = [-100_000_000_000.0, 10_000_000_000.0, 0.0];
        assert!(sun_in_cast_gabriel_sphere(a, b));
        let mid = sun_dogleg_waypoint(a, b, 50_000_000_000.0).unwrap();
        assert!(!sun_in_cast_gabriel_sphere(a, mid));
        assert!(!sun_in_cast_gabriel_sphere(mid, b));
    }
}

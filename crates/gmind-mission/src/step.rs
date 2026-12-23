//! Typed mission step definitions with strict unknown-field rejection.
//!
//! Missions are bare JSON arrays of `{"do": ...}` objects. Known optional per-step metadata
//! (`note` and typed risk-override fields) are separated cleanly during deserialization while
//! every unknown field is refused.

use anyhow::{Context, Result, bail};
use serde::de::{self, Deserializer, MapAccess, Visitor};
use serde::ser::Serializer;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::path::Path;

/// A spatial target resolved at runtime by object type, category, Assembly name/ship_item_id,
/// or explicit ball ID.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Target {
    ByType(TypeTarget),
    ByCategory(CategoryTarget),
    ByAssembly(AssemblyTarget),
    ByShipItemId(ShipItemIdTarget),
    ByBallId(String),
}

impl Target {
    pub fn is_hardcoded_id(&self) -> bool {
        matches!(self, Target::ByBallId(_))
    }

    pub fn describe(&self) -> String {
        match self {
            Target::ByType(t) => format!("type \"{}\"", t.type_name),
            Target::ByCategory(c) => format!("category \"{}\"", c.category),
            Target::ByAssembly(a) => match a.ship_item_id {
                Some(id) => format!("assembly \"{}\" (ship_item_id {id})", a.assembly),
                None => format!("assembly \"{}\"", a.assembly),
            },
            Target::ByShipItemId(s) => format!("ship_item_id {}", s.ship_item_id),
            Target::ByBallId(id) => format!("ball_id \"{id}\""),
        }
    }
}

/// Target matching an Assembly / ship by stable name (and optional `ship_item_id`) via
/// `list_ships`, resolving the current session's live `ball_id` safely across server restarts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AssemblyTarget {
    pub assembly: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ship_item_id: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_distance: Option<f64>,
}

/// Target matching an Assembly / ship by persistent `ship_item_id` via `list_ships`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShipItemIdTarget {
    pub ship_item_id: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_distance: Option<f64>,
}

/// Target matching the nearest object with `type_name == type`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TypeTarget {
    #[serde(rename = "type")]
    pub type_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_distance: Option<f64>,
}

/// Target matching the nearest object with `category_name == category` (for example `"Asteroid"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CategoryTarget {
    pub category: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_distance: Option<f64>,
}

/// A fitted ship module resolved by type name (for example `"Emergency Printer"` or `"Leap"`),
/// or by legacy numeric `module_id`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ModuleTarget {
    ByType(ModuleTypeTarget),
    ByName(String),
    ById(u64),
}

impl ModuleTarget {
    pub fn is_hardcoded_id(&self) -> bool {
        matches!(self, ModuleTarget::ById(_))
    }

    pub fn describe(&self) -> String {
        match self {
            ModuleTarget::ByType(t) => format!("module type \"{}\"", t.type_name),
            ModuleTarget::ByName(name) => format!("module \"{name}\""),
            ModuleTarget::ById(id) => format!("module_id {id}"),
        }
    }
}

/// Explicit object form `{"type": "Emergency Printer"}` for module targets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModuleTypeTarget {
    #[serde(rename = "type")]
    pub type_name: String,
}

/// One lookout vantage point and optional beacon directions for a `wreck_round` step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WreckLookout {
    pub point: [f64; 3],
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub beacons: Vec<[f64; 3]>,
}

/// Optional per-step risk-envelope overrides parsed for compatibility with downstream pilots.
///
/// `gmind run` refuses risk-widening overrides; `gmind lint --strict` reports them as errors.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RiskOverrides {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hull_floor: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hull_floor_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_shell: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_salves: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parked_ok: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strain_ok: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evade_m: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accept_risk: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_external_k: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub star_distance_m: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub star_distance_km: Option<f64>,
}

impl RiskOverrides {
    pub fn has_any(&self) -> bool {
        self.hull_floor.is_some()
            || self.hull_floor_reason.is_some()
            || self.max_shell.is_some()
            || self.min_salves.is_some()
            || self.parked_ok.is_some()
            || self.strain_ok.is_some()
            || self.evade_m.is_some()
            || self.accept_risk == Some(true)
    }
}

/// One typed mission step. Every variant refuses unknown fields.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "do", rename_all = "snake_case", deny_unknown_fields)]
pub enum Step {
    Travel {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target: Option<Target>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        point: Option<[f64; 3]>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        gap: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        shade: Option<bool>,
    },
    Route {
        point: [f64; 3],
        #[serde(default, skip_serializing_if = "Option::is_none")]
        gap: Option<f64>,
    },
    Shade {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        radius: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        clearance: Option<f64>,
    },
    Wait { seconds: f64 },
    Use {
        #[serde(rename = "type")]
        item_type: String,
    },
    Refuel {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        amount: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fuel_type: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        floor_kg: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        to_kg: Option<f64>,
    },
    Dock {
        target: Target,
        #[serde(default)]
        take: bool,
        #[serde(default)]
        stay: bool,
    },
    Undock {},
    BoardShip {
        target: Target,
    },
    SetAssemblyPower {
        target: Target,
        #[serde(default = "default_true")]
        on: bool,
    },
    SetAssemblyModuleOnline {
        target: Target,
        module: ModuleTarget,
        #[serde(default = "default_true")]
        online: bool,
    },
    Install {
        #[serde(rename = "type")]
        module_type: String,
    },
    InstallExterior {
        #[serde(rename = "type")]
        module_type: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        facing: Option<String>,
    },
    Uninstall {
        #[serde(rename = "type")]
        module_type: String,
    },
    SetModuleOnline {
        module: ModuleTarget,
        #[serde(default = "default_true")]
        online: bool,
    },
    Craft {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        module: Option<ModuleTarget>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        module_id: Option<u64>,
        recipe_id: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        runs: Option<u64>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        keep: Vec<String>,
        #[serde(default)]
        fit: bool,
    },
    FinishOrders {
        #[serde(default)]
        among_players: bool,
    },
    Cast {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target_id: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        point: Option<[f64; 3]>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        gate_to: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        refuel: Option<bool>,
    },
    LaidCast {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        system: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        point: Option<[f64; 3]>,
        /// The size of a system the pilot has not been to, where the star map only guesses it.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        size_ls: Option<f64>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        along: Vec<String>,
    },
    StaticCast { target: Target },
    Jump {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target: Option<Target>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        gate_to: Option<String>,
    },
    ScoutSystem {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        expect_system: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        refuel: Option<bool>,
    },
    Backtrack {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        distance: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        log_path: Option<String>,
    },
    CrecheExit {},
    Recharge { to: f64 },
    TakeNearby {
        #[serde(rename = "type")]
        object_type: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        count: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        radius: Option<f64>,
    },
    LootNearby {
        #[serde(rename = "type", default, skip_serializing_if = "Option::is_none")]
        object_type: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        radius: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        room: Option<f64>,
    },
    Harvest {
        kind: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target: Option<Target>,
        stock: f64,
        yields: BTreeMap<String, f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_cuts: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cut_s: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_rock_s: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        search_range_m: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        require_clear_exit: Option<Vec<Value>>,
    },
    Extract {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        want: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        seconds: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        return_to: Option<[f64; 3]>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cast_to: Option<[f64; 3]>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cast_target_id: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cast_away: Option<bool>,
    },
    WreckRound {
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        lookouts: Vec<WreckLookout>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        return_to: Option<[f64; 3]>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        room: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        standoff_m: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        refuel: Option<bool>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fuel_floor_kg: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        min_fd_per_min: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cast_over_m: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        nearby_m: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        scanner_id: Option<u64>,
        /// Whether the daemon flies the round again each time the system should have new wrecks, until the mission
        /// is taken off its stack.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        repeat: Option<bool>,
    },
    KiteDrill {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        weapon: Option<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        types: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        frail_only: Option<bool>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target_ball_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_shots: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_kills: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        slug_speed_mps: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        leap_backoff: Option<bool>,
        #[serde(default)]
        offline_after: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        abort_other_m: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        break_on_lock: Option<bool>,
        /// Distance under which the drill leaps back from its target, in place of `min_range_m`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        hop_trigger_m: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        min_range_m: Option<f64>,
        /// Distance of the farthest target, by default 43 km, short of the 45 km that a slug flies.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_range_m: Option<f64>,
    },
    /// Route-aware return home from any solar system to configured `[fuel]` home (`home_system_id`
    /// / `home_point`) or explicit overrides: plans gate hops dynamically via `list_known_systems`,
    /// `add_waypoint`+`get_route`, or local `atlas.json`, casts + jumps each gate with auto-refuel,
    /// then casts to `home_point` and settles in verified shade.
    GoHome {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        system_id: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        system_name: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        point: Option<[f64; 3]>,
        #[serde(default = "default_true")]
        refuel: bool,
        #[serde(default = "default_true")]
        shade: bool,
    },
    Call {
        command: String,
        #[serde(default = "default_empty_object")]
        arguments: Value,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        shield_drop_ok: Option<bool>,
    },
}

impl Step {
    /// Whether the ship is inside a structure during the whole step.
    pub(crate) fn is_indoors(&self) -> bool {
        matches!(self, Step::CrecheExit {})
    }

    /// Whether this step gives orders to the ship's printers and refineries, or can do so.
    pub(crate) fn works_machines(&self) -> bool {
        matches!(self, Step::Craft { .. } | Step::FinishOrders { .. } | Step::Call { .. })
    }

    /// Whether this step comes back until its mission is taken off the daemon's stack.
    pub(crate) fn repeats(&self) -> bool {
        matches!(self, Step::WreckRound { repeat: Some(true), .. })
    }

    /// The rest of a round that has to end early: only its way home, if it has one.
    pub(crate) fn way_home(&self) -> Option<Step> {
        let mut home = self.clone();
        let Step::WreckRound { lookouts, return_to: Some(_), nearby_m, .. } = &mut home else { return None };
        lookouts.clear();
        *nearby_m = Some(0.0);
        Some(home)
    }

    /// Whether the pilot can sit in another ship after this step.
    pub(crate) fn boards_a_ship(&self) -> bool {
        match self {
            Step::BoardShip { .. } => true,
            Step::Call { command, .. } => command == "board_ship",
            _ => false,
        }
    }

    pub fn kind(&self) -> &'static str {
        match self {
            Step::Travel { .. } => "travel",
            Step::Route { .. } => "route",
            Step::Shade { .. } => "shade",
            Step::Wait { .. } => "wait",
            Step::Use { .. } => "use",
            Step::Refuel { .. } => "refuel",
            Step::Dock { .. } => "dock",
            Step::Undock {} => "undock",
            Step::BoardShip { .. } => "board_ship",
            Step::SetAssemblyPower { .. } => "set_assembly_power",
            Step::SetAssemblyModuleOnline { .. } => "set_assembly_module_online",
            Step::Install { .. } => "install",
            Step::InstallExterior { .. } => "install_exterior",
            Step::Uninstall { .. } => "uninstall",
            Step::SetModuleOnline { .. } => "set_module_online",
            Step::Craft { .. } => "craft",
            Step::FinishOrders { .. } => "finish_orders",
            Step::Cast { .. } => "cast",
            Step::LaidCast { .. } => "laid_cast",
            Step::StaticCast { .. } => "static_cast",
            Step::Jump { .. } => "jump",
            Step::ScoutSystem { .. } => "scout_system",
            Step::Backtrack { .. } => "backtrack",
            Step::CrecheExit {} => "creche_exit",
            Step::Recharge { .. } => "recharge",
            Step::TakeNearby { .. } => "take_nearby",
            Step::LootNearby { .. } => "loot_nearby",
            Step::Harvest { .. } => "harvest",
            Step::Extract { .. } => "extract",
            Step::WreckRound { .. } => "wreck_round",
            Step::KiteDrill { .. } => "kite_drill",
            Step::GoHome { .. } => "go_home",
            Step::Call { .. } => "call",
        }
    }
}

fn default_true() -> bool {
    true
}

fn default_empty_object() -> Value {
    Value::Object(Map::new())
}

/// One element of a mission JSON array: the typed `Step`, an optional human `note`, and optional
/// typed `RiskOverrides`.
#[derive(Debug, Clone, PartialEq)]
pub struct MissionStep {
    pub step: Step,
    pub note: Option<String>,
    pub risk: RiskOverrides,
}

impl MissionStep {
    pub fn new(step: Step) -> Self {
        Self {
            step,
            note: None,
            risk: RiskOverrides::default(),
        }
    }
}

const RISK_KEYS: &[&str] = &[
    "hull_floor",
    "hull_floor_reason",
    "reason",
    "max_shell",
    "min_salves",
    "parked_ok",
    "strain_ok",
    "evade_m",
    "accept_risk",
    "expected_external_k",
    "star_distance_m",
    "star_distance_km",
];

impl<'de> Deserialize<'de> for MissionStep {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct MissionStepVisitor;

        impl<'de> Visitor<'de> for MissionStepVisitor {
            type Value = MissionStep;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a mission step JSON object with a \"do\" field")
            }

            fn visit_map<A>(self, mut map: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut step_map = Map::new();
                let mut risk_map = Map::new();
                let mut note: Option<String> = None;

                while let Some((key, value)) = map.next_entry::<String, Value>()? {
                    if key == "note" {
                        if note.is_some() {
                            return Err(de::Error::duplicate_field("note"));
                        }
                        let parsed: Option<String> =
                            serde_json::from_value(value).map_err(de::Error::custom)?;
                        note = parsed;
                    } else if RISK_KEYS.contains(&key.as_str()) {
                        if risk_map.contains_key(&key) {
                            return Err(de::Error::custom(format!("duplicate field `{key}`")));
                        }
                        risk_map.insert(key, value);
                    } else {
                        if step_map.contains_key(&key) {
                            return Err(de::Error::custom(format!("duplicate field `{key}`")));
                        }
                        step_map.insert(key, value);
                    }
                }

                let risk: RiskOverrides =
                    serde_json::from_value(Value::Object(risk_map)).map_err(de::Error::custom)?;
                let step: Step =
                    serde_json::from_value(Value::Object(step_map)).map_err(de::Error::custom)?;
                Ok(MissionStep { step, note, risk })
            }
        }

        deserializer.deserialize_map(MissionStepVisitor)
    }
}

impl Serialize for MissionStep {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut out = match serde_json::to_value(&self.step).map_err(serde::ser::Error::custom)? {
            Value::Object(map) => map,
            other => {
                return Err(serde::ser::Error::custom(format!(
                    "expected step object, got {other}"
                )));
            }
        };
        if let Some(note) = &self.note {
            out.insert("note".into(), Value::String(note.clone()));
        }
        if let Value::Object(risk_fields) =
            serde_json::to_value(&self.risk).map_err(serde::ser::Error::custom)?
        {
            for (k, v) in risk_fields {
                out.insert(k, v);
            }
        }
        Value::Object(out).serialize(serializer)
    }
}

/// Self-documenting summary for one mission step kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct StepDoc {
    pub kind: &'static str,
    pub executable: bool,
    pub fields: &'static str,
    pub summary: &'static str,
}

/// Reference list of all typed mission step kinds accepted by `gmind-mission`.
pub const STEP_DOCS: &[StepDoc] = &[
    StepDoc {
        kind: "travel",
        executable: true,
        fields: "target ({type|category|ball_id}) OR point [x,y,z], gap?, shade?",
        summary: "Fly to a target object, anti-sun shade point behind it (shade: true), or coordinate",
    },
    StepDoc {
        kind: "route",
        executable: true,
        fields: "point [x,y,z], gap?",
        summary: "Fly to a coordinate near or inside a structure, by the way the detour hook plans through it",
    },
    StepDoc {
        kind: "shade",
        executable: true,
        fields: "radius?, clearance?",
        summary: "If sunlit, fly to the anti-sun shadow behind the nearest asteroid or large occluder",
    },
    StepDoc {
        kind: "wait",
        executable: true,
        fields: "seconds",
        summary: "Hold position for N seconds while renewing lease and monitoring safety",
    },
    StepDoc {
        kind: "recharge",
        executable: true,
        fields: "to",
        summary: "Wait until capacitor charge reaches `to` MJ while monitoring safety",
    },
    StepDoc {
        kind: "use",
        executable: true,
        fields: "type",
        summary: "Use a consumable item from cargo by type name",
    },
    StepDoc {
        kind: "refuel",
        executable: true,
        fields: "amount?, fuel_type?, floor_kg?, to_kg?",
        summary: "Load fuel from cargo into the ship's fuel bay",
    },
    StepDoc {
        kind: "take_nearby",
        executable: true,
        fields: "type, count?, radius?",
        summary: "Fly within reach of loose objects of `type` and pick them up whole",
    },
    StepDoc {
        kind: "loot_nearby",
        executable: true,
        fields: "type?, radius?, room?",
        summary: "Fly within reach of nearby containers or wrecks and loot them",
    },
    StepDoc {
        kind: "dock",
        executable: true,
        fields: "target, take?, stay?",
        summary: "Fly to a station or assembly and dock; take: true empties its hold into the cargo; undocks afterward unless stay: true",
    },
    StepDoc {
        kind: "undock",
        executable: true,
        fields: "(none)",
        summary: "Undock from the current station or assembly",
    },
    StepDoc {
        kind: "board_ship",
        executable: true,
        fields: "target ({assembly} | {ship_item_id} | {type})",
        summary: "Resolve an empty Assembly/ship by name or ship_item_id, approach within boarding range, and board it",
    },
    StepDoc {
        kind: "set_assembly_power",
        executable: true,
        fields: "target ({assembly} | {ship_item_id}), on?",
        summary: "Toggle an Assembly's main power switch via its remote Assembly Panel (build 3871971+)",
    },
    StepDoc {
        kind: "set_assembly_module_online",
        executable: true,
        fields: "target ({assembly} | {ship_item_id}), module, online?",
        summary: "Switch a module on an Assembly online or offline via get_assembly_panel (build 3871971+)",
    },
    StepDoc {
        kind: "install",
        executable: true,
        fields: "type",
        summary: "Fit an interior module from cargo by type name",
    },
    StepDoc {
        kind: "install_exterior",
        executable: true,
        fields: "type, facing?",
        summary: "Fit an exterior module from cargo by type name on an optional hull facing",
    },
    StepDoc {
        kind: "uninstall",
        executable: true,
        fields: "type",
        summary: "Uninstall a fitted module back to cargo by type name",
    },
    StepDoc {
        kind: "set_module_online",
        executable: true,
        fields: "module (type name or {type}), online?",
        summary: "Bring a fitted module online or offline by type name",
    },
    StepDoc {
        kind: "call",
        executable: true,
        fields: "command, arguments?",
        summary: "Run a raw catalog command (requires --allow-raw-call; rejected by lint --strict)",
    },
    StepDoc {
        kind: "craft",
        executable: true,
        fields: "module (type name or {type}) | module_id, recipe_id, runs?, keep?, fit?",
        summary: "Run an industry job on a module resolved by type, wait, collect output, and with fit put it into the ship. It takes nothing of the materials that keep names",
    },
    StepDoc {
        kind: "finish_orders",
        executable: true,
        fields: "among_players?",
        summary: "Wait for running industry jobs to finish and collect ready outputs",
    },
    StepDoc {
        kind: "cast",
        executable: true,
        fields: "gate_to | point | target_id, refuel?",
        summary: "Quote, certify with ghost-world safety_filter, plot, commit, and land a cast",
    },
    StepDoc {
        kind: "laid_cast",
        executable: true,
        fields: "system | point, size_ls?, along?",
        summary: "Lay 3 Cast Torches from the hold round the ship and cast to another system or a point",
    },
    StepDoc {
        kind: "static_cast",
        executable: true,
        fields: "target",
        summary: "Verify Thermal Salves/shell, initiate static caster, center inside field, and commit",
    },
    StepDoc {
        kind: "jump",
        executable: true,
        fields: "gate_to? | target?",
        summary: "Resolve a stargate by destination name or target, approach, and jump",
    },
    StepDoc {
        kind: "scout_system",
        executable: true,
        fields: "expect_system?, refuel?",
        summary: "Survey system map, cast targets, sites, overview, and ships with optional refuel",
    },
    StepDoc {
        kind: "backtrack",
        executable: true,
        fields: "distance?, log_path?",
        summary: "Fly recorded track backwards until a cast direction quotes clear (> 0.95 arrival)",
    },
    StepDoc {
        kind: "creche_exit",
        executable: true,
        fields: "(none)",
        summary: "Merge with a Keeper's Assembly, fit a Leap and boosters, refuel, and fly out of the creche by the overlay's [creches] points",
    },
    StepDoc {
        kind: "harvest",
        executable: true,
        fields: "kind, stock, yields, target?, max_cuts?, cut_s?, max_rock_s?, search_range_m?, require_clear_exit?",
        summary: "Mine matching asteroids with lens + ghost-world beam-corridor checks until stock or cut limit",
    },
    StepDoc {
        kind: "extract",
        executable: true,
        fields: "want?, seconds?, return_to?, cast_to?, cast_target_id?, cast_away?",
        summary: "Extract Crude Matter from Fault/Rift retrying CannotActivate/TooHot, then cast away",
    },
    StepDoc {
        kind: "wreck_round",
        executable: true,
        fields: "lookouts, return_to?, room?, standoff_m?, refuel?, fuel_floor_kg?, min_fd_per_min?, cast_over_m?, nearby_m?, scanner_id?, repeat?",
        summary: "Scan lookouts, rank wrecks by yield/min, skip raider-guarded wrecks, loot, and return, once or for as long as the daemon has it on its stack",
    },
    StepDoc {
        kind: "kite_drill",
        executable: true,
        fields: "weapon?, types?, frail_only?, target_ball_id?, max_shots?, max_kills?, min_range_m?, max_range_m?, hop_trigger_m?, leap_backoff?, slug_speed_mps?, abort_other_m?, break_on_lock?, offline_after?",
        summary: "ROE-gated NPC kiting drill with Leap pulses, lead ballistics, and player-free line checks",
    },
];

/// Returns a JSON Schema (Draft 2020-12) describing the bare JSON array mission format accepted
/// by `gmind-mission`, suitable for editor validation and autocompletion.
pub fn mission_json_schema() -> Value {
    use serde_json::json;

    let vec3 = json!({
        "type": "array",
        "items": { "type": "number" },
        "minItems": 3,
        "maxItems": 3
    });

    let target_ref = json!({ "$ref": "#/$defs/target" });
    let module_target_ref = json!({ "$ref": "#/$defs/module_target" });

    let step_variants = vec![
        json!({
            "type": "object",
            "required": ["do"],
            "properties": {
                "do": { "const": "travel" },
                "target": target_ref,
                "point": vec3,
                "gap": { "type": "number", "minimum": 0 },
                "shade": { "type": "boolean" },
                "note": { "type": "string" }
            },
            "additionalProperties": false
        }),
        json!({
            "type": "object",
            "required": ["do", "point"],
            "properties": {
                "do": { "const": "route" },
                "point": vec3,
                "gap": { "type": "number", "minimum": 0 },
                "note": { "type": "string" }
            },
            "additionalProperties": false
        }),
        json!({
            "type": "object",
            "required": ["do"],
            "properties": {
                "do": { "const": "shade" },
                "radius": { "type": "number", "exclusiveMinimum": 0 },
                "clearance": { "type": "number", "minimum": 0 },
                "note": { "type": "string" }
            },
            "additionalProperties": false
        }),
        json!({
            "type": "object",
            "required": ["do", "seconds"],
            "properties": {
                "do": { "const": "wait" },
                "seconds": { "type": "number", "minimum": 0 },
                "note": { "type": "string" }
            },
            "additionalProperties": false
        }),
        json!({
            "type": "object",
            "required": ["do", "to"],
            "properties": {
                "do": { "const": "recharge" },
                "to": { "type": "number", "exclusiveMinimum": 0 },
                "note": { "type": "string" }
            },
            "additionalProperties": false
        }),
        json!({
            "type": "object",
            "required": ["do", "type"],
            "properties": {
                "do": { "const": "use" },
                "type": { "type": "string" },
                "note": { "type": "string" }
            },
            "additionalProperties": false
        }),
        json!({
            "type": "object",
            "required": ["do"],
            "properties": {
                "do": { "const": "refuel" },
                "amount": { "type": "integer", "minimum": 0 },
                "fuel_type": { "type": "string" },
                "floor_kg": { "type": "number", "minimum": 0 },
                "to_kg": { "type": "number", "minimum": 0 },
                "note": { "type": "string" }
            },
            "additionalProperties": false
        }),
        json!({
            "type": "object",
            "required": ["do", "target"],
            "properties": {
                "do": { "const": "dock" },
                "target": target_ref,
                "take": { "type": "boolean" },
                "stay": { "type": "boolean" },
                "note": { "type": "string" }
            },
            "additionalProperties": false
        }),
        json!({
            "type": "object",
            "required": ["do"],
            "properties": {
                "do": { "const": "undock" },
                "note": { "type": "string" }
            },
            "additionalProperties": false
        }),
        json!({
            "type": "object",
            "required": ["do", "type"],
            "properties": {
                "do": { "const": "install" },
                "type": { "type": "string" },
                "note": { "type": "string" }
            },
            "additionalProperties": false
        }),
        json!({
            "type": "object",
            "required": ["do", "type"],
            "properties": {
                "do": { "const": "install_exterior" },
                "type": { "type": "string" },
                "facing": { "type": "string", "enum": ["x+", "x-", "y+", "y-", "up", "down"] },
                "note": { "type": "string" }
            },
            "additionalProperties": false
        }),
        json!({
            "type": "object",
            "required": ["do", "type"],
            "properties": {
                "do": { "const": "uninstall" },
                "type": { "type": "string" },
                "note": { "type": "string" }
            },
            "additionalProperties": false
        }),
        json!({
            "type": "object",
            "required": ["do", "module"],
            "properties": {
                "do": { "const": "set_module_online" },
                "module": module_target_ref,
                "online": { "type": "boolean" },
                "note": { "type": "string" }
            },
            "additionalProperties": false
        }),
        json!({
            "type": "object",
            "required": ["do", "target"],
            "properties": {
                "do": { "const": "board_ship" },
                "target": target_ref,
                "note": { "type": "string" }
            },
            "additionalProperties": false
        }),
        json!({
            "type": "object",
            "required": ["do", "target"],
            "properties": {
                "do": { "const": "set_assembly_power" },
                "target": target_ref,
                "on": { "type": "boolean" },
                "note": { "type": "string" }
            },
            "additionalProperties": false
        }),
        json!({
            "type": "object",
            "required": ["do", "target", "module"],
            "properties": {
                "do": { "const": "set_assembly_module_online" },
                "target": target_ref,
                "module": module_target_ref,
                "online": { "type": "boolean" },
                "note": { "type": "string" }
            },
            "additionalProperties": false
        }),
        json!({
            "type": "object",
            "required": ["do", "type"],
            "properties": {
                "do": { "const": "take_nearby" },
                "type": { "type": "string" },
                "count": { "type": "integer", "minimum": 1 },
                "radius": { "type": "number", "exclusiveMinimum": 0 },
                "note": { "type": "string" }
            },
            "additionalProperties": false
        }),
        json!({
            "type": "object",
            "required": ["do"],
            "properties": {
                "do": { "const": "loot_nearby" },
                "type": { "type": "string" },
                "radius": { "type": "number", "exclusiveMinimum": 0 },
                "room": { "type": "number", "minimum": 0 },
                "note": { "type": "string" }
            },
            "additionalProperties": false
        }),
        json!({
            "type": "object",
            "required": ["do"],
            "properties": {
                "do": { "const": "cast" },
                "gate_to": { "type": "string" },
                "point": vec3,
                "target_id": { "type": "integer", "minimum": 1 },
                "refuel": { "type": "boolean" },
                "note": { "type": "string" }
            },
            "additionalProperties": false
        }),
        json!({
            "type": "object",
            "required": ["do"],
            "properties": {
                "do": { "const": "laid_cast" },
                "system": { "type": "string" },
                "point": vec3,
                "size_ls": { "type": "number", "exclusiveMinimum": 0 },
                "along": { "type": "array", "items": { "type": "string" } },
                "note": { "type": "string" }
            },
            "additionalProperties": false
        }),
        json!({
            "type": "object",
            "required": ["do"],
            "properties": {
                "do": { "const": "jump" },
                "gate_to": { "type": "string" },
                "target": target_ref,
                "note": { "type": "string" }
            },
            "additionalProperties": false
        }),
        json!({
            "type": "object",
            "required": ["do", "kind", "stock", "yields"],
            "properties": {
                "do": { "const": "harvest" },
                "kind": { "type": "string" },
                "target": target_ref,
                "stock": { "type": "number", "exclusiveMinimum": 0 },
                "yields": { "type": "object", "additionalProperties": { "type": "number" } },
                "max_cuts": { "type": "integer", "minimum": 1 },
                "cut_s": { "type": "integer", "minimum": 1 },
                "max_rock_s": { "type": "integer", "minimum": 1 },
                "search_range_m": { "type": "number", "exclusiveMinimum": 0 },
                "require_clear_exit": { "type": "array" },
                "note": { "type": "string" }
            },
            "additionalProperties": false
        }),
        json!({
            "type": "object",
            "required": ["do", "recipe_id"],
            "properties": {
                "do": { "const": "craft" },
                "module": module_target_ref,
                "recipe_id": { "type": "integer", "minimum": 1 },
                "runs": { "type": "integer", "minimum": 1 },
                "keep": { "type": "array", "items": { "type": "string" } },
                "fit": { "type": "boolean" },
                "note": { "type": "string" }
            },
            "additionalProperties": false
        }),
        json!({
            "type": "object",
            "required": ["do", "command"],
            "properties": {
                "do": { "const": "call" },
                "command": { "type": "string" },
                "arguments": { "type": "object" },
                "note": { "type": "string" }
            },
            "additionalProperties": false
        }),
    ];

    json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "gmind mission",
        "description": "Portable EVE Frontier Ghost Protocol mission array",
        "type": "array",
        "minItems": 1,
        "items": {
            "oneOf": step_variants
        },
        "$defs": {
            "target": {
                "oneOf": [
                    {
                        "type": "object",
                        "required": ["type"],
                        "properties": {
                            "type": { "type": "string" },
                            "max_distance": { "type": "number", "exclusiveMinimum": 0 }
                        },
                        "additionalProperties": false
                    },
                    {
                        "type": "object",
                        "required": ["category"],
                        "properties": {
                            "category": { "type": "string" },
                            "max_distance": { "type": "number", "exclusiveMinimum": 0 }
                        },
                        "additionalProperties": false
                    },
                    {
                        "type": "object",
                        "required": ["assembly"],
                        "properties": {
                            "assembly": { "type": "string" },
                            "ship_item_id": { "type": "integer", "minimum": 1 },
                            "max_distance": { "type": "number", "exclusiveMinimum": 0 }
                        },
                        "additionalProperties": false
                    },
                    {
                        "type": "object",
                        "required": ["ship_item_id"],
                        "properties": {
                            "ship_item_id": { "type": "integer", "minimum": 1 },
                            "max_distance": { "type": "number", "exclusiveMinimum": 0 }
                        },
                        "additionalProperties": false
                    },
                    {
                        "type": "string",
                        "description": "Explicit ball_id (discouraged in portable missions; rotates on server restart)"
                    }
                ]
            },
            "module_target": {
                "oneOf": [
                    {
                        "type": "string",
                        "description": "Module type or group name, such as Emergency Printer"
                    },
                    {
                        "type": "object",
                        "required": ["type"],
                        "properties": {
                            "type": { "type": "string" }
                        },
                        "additionalProperties": false
                    },
                    {
                        "type": "integer",
                        "minimum": 0,
                        "description": "Legacy numeric module_id (discouraged in portable missions)"
                    }
                ]
            }
        }
    })
}

/// Refuses a mission that never ends, where nothing would fly it more than once.
pub(crate) fn refuse_repeating(steps: &[MissionStep]) -> Result<()> {
    match steps.iter().position(|ms| ms.step.repeats()) {
        Some(idx) => bail!(
            "step {idx} ({}) repeats, which only the daemon does: add the mission to the stack that \
             `gmind daemon run --stack` watches",
            steps[idx].step.kind()
        ),
        None => Ok(()),
    }
}

/// Refuses what a step of the `kind` once took, and says what does its work now.
pub(crate) fn refuse_old_field(kind: &str, field: &str) -> Result<()> {
    let now = match (kind, field) {
        ("travel", "expect" | "fallback") => {
            "it looks for nothing on arrival, so name what should be there as its `target`, without which the step fails"
        }
        ("cast", "exit_candidates") => {
            "it goes to the one place that `gate_to`, `point` or `target_id` names, and to a `point` it finds a way round \
             a blocked line by itself"
        }
        (_, "no_craft") => {
            "the daemon works the printers beside every step, and pauses them by itself during a Leap and once something \
             has attacked the ship"
        }
        ("harvest", "room") => {
            "it ends by itself when no hold has room for another unit, and gives the reason as `hold_full`"
        }
        ("harvest", "only_wanted") => {
            "it takes aboard only what `yields` names, so list a by-product you want there, with worth 0 if it should \
             not count toward `stock`"
        }
        ("kite_drill", "scan_point" | "search_point" | "search_range_m" | "scan_angle_deg" | "rescan_before_shot") => {
            "it finds its targets among the ships that `list_ships` gives, and scans for none, so bring the ship near \
             them first"
        }
        ("kite_drill", "cruise_backoff") => {
            "it backs off from a close target only with a Leap, as `hop_trigger_m` or `min_range_m` asks, unless \
             `leap_backoff` is false"
        }
        ("kite_drill", "loot_kills" | "room") => {
            "it loots nothing, and a `loot_nearby` step after it, which takes `room`, loots the wrecks"
        }
        ("wreck_round", "wreck_timeout_s" | "wreck_max_stall_legs" | "cast_check_s") => {
            "it gives up by itself on a wreck that no cast or flight reaches, and names it in `left_out`"
        }
        ("wreck_round", "scanner") => {
            "it scans with the ship's Directional Scanner, or with the module that `scanner_id` names"
        }
        _ => return Ok(()),
    };
    bail!("a {kind} step no longer takes `{field}`: {now}")
}

fn parse_step(item: &Value) -> Result<MissionStep> {
    if let Some(kind) = item["do"].as_str() {
        item.as_object().into_iter().flatten().try_for_each(|(field, _)| refuse_old_field(kind, field))?;
    }
    Ok(serde_json::from_value(item.clone())?)
}

/// Parses a slice of already-decoded JSON step values, refusing unknown step kinds and unknown
/// fields.
pub fn parse_mission_values(items: &[Value]) -> Result<Vec<MissionStep>> {
    let mut steps = Vec::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        let step = parse_step(item).with_context(|| format!("invalid mission step at index {idx}"))?;
        steps.push(step);
    }
    Ok(steps)
}

/// Reads the steps of a mission with the same checks as [`parse_mission_values`].
pub(crate) fn deserialize_steps<'de, D: serde::Deserializer<'de>>(source: D) -> Result<Vec<MissionStep>, D::Error> {
    let items = Vec::<Value>::deserialize(source)?;
    parse_mission_values(&items).map_err(|err| serde::de::Error::custom(format!("{err:#}")))
}

/// Parses a bare JSON array of mission steps, refusing unknown step kinds and unknown fields.
pub fn parse_mission_str(input: &str) -> Result<Vec<MissionStep>> {
    let raw: Value = serde_json::from_str(input).context("mission is not valid JSON")?;
    let Some(items) = raw.as_array() else {
        bail!("mission must be a JSON array of step objects");
    };
    parse_mission_values(items)
}

/// Reads and parses a mission JSON file from disk.
pub fn parse_mission_file(path: &Path) -> Result<Vec<MissionStep>> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("reading mission file {}", path.display()))?;
    parse_mission_str(&text)
        .with_context(|| format!("parsing mission file {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_way_home_from_a_round_loots_nothing() {
        let round = |more: &str| {
            let raw = format!(r#"[{{"do": "wreck_round", "refuel": false, "repeat": true, {more}}}]"#);
            parse_mission_str(&raw).unwrap().remove(0).step
        };
        let lookouts = r#""lookouts": [{"point": [4, 5, 6], "beacons": [[7, 8, 9]]}]"#;
        let whole = round(&format!(r#""return_to": [1, 2, 3], {lookouts}"#));
        assert_eq!(whole.way_home(), Some(round(r#""return_to": [1, 2, 3], "nearby_m": 0"#)));
        assert_eq!(round(lookouts).way_home(), None);
    }

    #[test]
    fn parses_portable_asteroid_shade_mission() {
        let raw = r#"[
            {"do": "travel", "target": {"category": "Asteroid"}, "shade": true, "note": "Fly to shade behind nearest asteroid"},
            {"do": "wait", "seconds": 30}
        ]"#;
        let steps = parse_mission_str(raw).unwrap();
        assert_eq!(steps.len(), 2);
        assert_eq!(steps[0].step.kind(), "travel");
        assert_eq!(
            steps[0].note.as_deref(),
            Some("Fly to shade behind nearest asteroid")
        );
        match &steps[0].step {
            Step::Travel { target, shade, .. } => {
                assert_eq!(*shade, Some(true));
                assert!(matches!(target, Some(Target::ByCategory(c)) if c.category == "Asteroid"));
            }
            other => panic!("expected travel, got {other:?}"),
        }

        // Round-trip serialization stays a bare JSON array of flat objects.
        let encoded = serde_json::to_string(&steps).unwrap();
        let reparsed = parse_mission_str(&encoded).unwrap();
        assert_eq!(reparsed, steps);
    }

    #[test]
    fn a_step_says_what_does_the_work_of_a_field_it_no_longer_takes() {
        let read = |mission: &str| crate::mission::parse_mission_doc_str(mission);
        for (field, value, now) in [("room", "40", "`hold_full`"), ("only_wanted", "false", "`yields`")] {
            let harvest = r#"{"do": "harvest", "kind": "Grist", "stock": 9, "yields": {"Floe": 1}"#;
            let steps = format!(r#"[{{"do": "undock"}}, {harvest}, "{field}": {value}}}]"#);
            let text = format!("harvest Grist stock=9 yields=\"Floe:1\" {field}");
            for mission in [steps.clone(), format!(r#"{{"format": 1, "steps": {steps}}}"#), text] {
                let err = format!("{:#}", read(&mission).unwrap_err());
                let is_told = err.contains(&format!("no longer takes `{field}`")) && err.contains(now);
                assert!(is_told, "{mission}: {err}");
                assert_eq!(err.contains("at index 1"), !mission.starts_with("harvest"), "{err}");
            }
            read(&steps.replace(&format!(r#", "{field}": {value}"#), "")).unwrap();
        }
        read(r#"[{"do": "loot_nearby", "room": 40}]"#).unwrap();
        for (step, field, value, now) in [
            (r#""travel", "point": [1, 2, 3]"#, "expect", r#""Grist""#, "`target`"),
            (r#""travel", "point": [1, 2, 3]"#, "fallback", "[3, 2, 1]", "`target`"),
            (r#""cast", "gate_to": "SYS-B""#, "exit_candidates", "[]", "`gate_to`"),
            (r#""cast", "gate_to": "SYS-B""#, "no_craft", "true", "printers"),
        ] {
            let err = format!("{:#}", read(&format!(r#"[{{"do": {step}, "{field}": {value}}}]"#)).unwrap_err());
            assert!(err.contains(&format!("no longer takes `{field}`")) && err.contains(now), "{err}");
            read(&format!(r#"[{{"do": {step}}}]"#)).unwrap();
        }
    }

    #[test]
    fn a_drill_or_wreck_round_says_what_does_the_work_of_a_field_it_no_longer_takes() {
        let read = |mission: &str| crate::mission::parse_mission_doc_str(mission);
        let drill = r#"{"do": "kite_drill", "types": ["Frail Mycena"], "max_range_m": 35000"#;
        let of_drill = [
            ("scan_point", "[1, 2, 3]", "`list_ships`"),
            ("search_point", "[1, 2, 3]", "`list_ships`"),
            ("search_range_m", "64000", "`list_ships`"),
            ("scan_angle_deg", "15", "`list_ships`"),
            ("rescan_before_shot", "true", "`list_ships`"),
            ("cruise_backoff", "false", "Leap"),
            ("loot_kills", "true", "`loot_nearby`"),
            ("room", "40", "`loot_nearby`"),
        ];
        let round = r#"{"do": "wreck_round", "lookouts": [{"point": [1, 2, 3]}], "room": 40"#;
        let of_round = [
            ("wreck_timeout_s", "240", "`left_out`"),
            ("wreck_max_stall_legs", "3", "`left_out`"),
            ("cast_check_s", "2", "`left_out`"),
            ("scanner", r#"{"type": "Directional Scanner"}"#, "`scanner_id`"),
        ];
        let steps = [
            (drill, r#"kite_drill types="Frail Mycena""#, &of_drill[..]),
            (round, "wreck_round room=40", &of_round[..]),
        ];
        for (step, text, old) in steps {
            for (field, value, now) in old {
                for mission in [format!(r#"[{step}, "{field}": {value}}}]"#), format!("{text} {field}=1")] {
                    let err = format!("{:#}", read(&mission).unwrap_err());
                    let is_told = err.contains(&format!("no longer takes `{field}`")) && err.contains(now);
                    assert!(is_told, "{mission}: {err}");
                }
            }
            read(&format!("[{step}}}]")).unwrap();
        }
    }

    #[test]
    fn refuses_unknown_fields_and_unknown_steps() {
        let typo_field = r#"[{"do": "wait", "secnds": 10}]"#;
        let err = parse_mission_str(typo_field).unwrap_err();
        assert!(format!("{err:#}").contains("unknown field"));

        let unknown_step = r#"[{"do": "teleport_home"}]"#;
        let err = parse_mission_str(unknown_step).unwrap_err();
        assert!(format!("{err:#}").contains("unknown variant"));

        let typo_target = r#"[{"do": "travel", "target": {"tyep": "Pitch"}}]"#;
        assert!(parse_mission_str(typo_target).is_err());
    }

    #[test]
    fn parses_module_targets_by_type_name() {
        let raw = r#"[
            {"do": "set_module_online", "module": "Emergency Printer", "online": true},
            {"do": "craft", "module": {"type": "Emergency Printer"}, "recipe_id": 68, "runs": 2}
        ]"#;
        let steps = parse_mission_str(raw).unwrap();
        assert_eq!(steps.len(), 2);
        match &steps[0].step {
            Step::SetModuleOnline { module, online } => {
                assert_eq!(*module, ModuleTarget::ByName("Emergency Printer".into()));
                assert!(*online);
            }
            other => panic!("unexpected {other:?}"),
        }
    }
}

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

/// A spatial target resolved at runtime by object type, category, or explicit ball ID.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Target {
    ByType(TypeTarget),
    ByCategory(CategoryTarget),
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
            Target::ByBallId(id) => format!("ball_id \"{id}\""),
        }
    }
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
    pub no_craft: Option<bool>,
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
            || self.no_craft == Some(true)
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
        #[serde(default, skip_serializing_if = "Option::is_none")]
        expect: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fallback: Option<[f64; 3]>,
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
        #[serde(default, skip_serializing_if = "Option::is_none")]
        exit_candidates: Option<Vec<Value>>,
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
        room: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_cuts: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cut_s: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_rock_s: Option<u64>,
        #[serde(default)]
        only_wanted: bool,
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
    Call {
        command: String,
        #[serde(default = "default_empty_object")]
        arguments: Value,
    },
}

impl Step {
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
            Step::Install { .. } => "install",
            Step::InstallExterior { .. } => "install_exterior",
            Step::Uninstall { .. } => "uninstall",
            Step::SetModuleOnline { .. } => "set_module_online",
            Step::Craft { .. } => "craft",
            Step::FinishOrders { .. } => "finish_orders",
            Step::Cast { .. } => "cast",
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
    "max_shell",
    "min_salves",
    "parked_ok",
    "strain_ok",
    "evade_m",
    "accept_risk",
    "no_craft",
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

/// Parses a bare JSON array of mission steps, refusing unknown step kinds and unknown fields.
pub fn parse_mission_str(input: &str) -> Result<Vec<MissionStep>> {
    let raw: Value = serde_json::from_str(input).context("mission is not valid JSON")?;
    let Some(items) = raw.as_array() else {
        bail!("mission must be a JSON array of step objects");
    };
    let mut steps = Vec::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        let step: MissionStep = serde_json::from_value(item.clone())
            .with_context(|| format!("invalid mission step at index {idx}"))?;
        steps.push(step);
    }
    Ok(steps)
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

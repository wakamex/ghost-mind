//! Typed mission step definitions with strict unknown-field rejection.
//!
//! In JSON a step is a `{"do": ...}` object. Known optional per-step metadata (`note` and typed
//! risk-override fields) are separated cleanly during deserialization while every unknown field is
//! refused.

use crate::dock_types::{DropGoods, Keep};
use crate::mission::Mission;
use crate::overlay::AvoidZone;
use anyhow::{Context, Result, bail};
use gmind_client::catalog::scope_of;
use schemars::{JsonSchema, schema_for};
use serde::de::{self, Deserializer, MapAccess, Visitor};
use serde::ser::Serializer;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;

/// A spatial target resolved at runtime by object type, category, Assembly name/ship_item_id,
/// or explicit ball ID.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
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
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AssemblyTarget {
    pub assembly: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ship_item_id: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_distance: Option<f64>,
}

/// Target matching an Assembly / ship by persistent `ship_item_id` via `list_ships`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ShipItemIdTarget {
    pub ship_item_id: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_distance: Option<f64>,
}

/// Target matching the nearest object with `type_name == type`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TypeTarget {
    #[serde(rename = "type")]
    pub type_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_distance: Option<f64>,
}

/// Target matching the nearest object with `category_name == category` (for example `"Asteroid"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CategoryTarget {
    pub category: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_distance: Option<f64>,
}

/// Exact exterior placement chosen from the game's `list_exterior_spots` reply.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExteriorSpot {
    pub section_id: u64,
    pub level: i64,
    pub x: i64,
    pub y: i64,
    #[serde(default, alias = "quarter_turns", skip_serializing_if = "Option::is_none")]
    pub rotation: Option<i64>,
}

/// Exact interior placement spot (`list_fit_spots`, `install_module`, `move_module`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InteriorSpot {
    pub section_id: u64,
    pub level: i64,
    pub x: i64,
    pub y: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotation: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tip_x: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tip_y: Option<i64>,
}

/// Target matching a fitted ship module resolved by type name (for example `"Emergency Printer"` or `"Leap"`),
/// or by legacy numeric `module_id`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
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
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModuleTypeTarget {
    #[serde(rename = "type")]
    pub type_name: String,
}

/// Optional per-order hunt data merged on top of the owner's `overlay.toml` so shared
/// `kite_drill` orders with `hunt_players: true` work without local overlay setup on the target PC.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HuntRoster {
    /// Observed total hours played keyed by pilot character ID or pilot name, merged with
    /// `overlay.toml` (`[pilot_hours]` / `pilot_profiles.hours_played`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub pilot_hours: BTreeMap<String, f64>,
    /// Legacy field kept for backward compatibility with existing order files; ignored by
    /// `hunt_players` (use `overlay.toml` `avoid_systems` to exclude whole systems, and
    /// `never_attack` or `min_hours` to protect specific or new pilots).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub creche_systems: Vec<u64>,
    /// Extra character IDs that must never be attacked, unioned with `overlay.toml`
    /// `never_attack`. Supplying `Some(...)` (even `[]`) satisfies the `never_attack`
    /// requirement when the owner's local overlay has none configured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub never_attack: Option<Vec<u64>>,
}

/// Role of this ship in a coordinated two-ship cast (`duo_cast`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DuoCastRole {
    /// Closes up to carry range, verifies carry weight in `cast_plot`, casts to carry the
    /// partner, and waits at the destination if the partner was left behind.
    Carry,
    /// Lowers Displacement Shield, closes up into the carrier's carry range, rides along when
    /// carried, logs post-carry cooldown telemetry, and casts after at once if left behind.
    Ride,
}

/// The other ship of a spar, a drill against one manned ship whose pilot agrees to each slug in messages signed by the keys
/// of gmind comms.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Spar {
    /// The peer on the roster of gmind comms who speaks for the other ship.
    pub with: String,
    /// The other ship's pilot, as the game lists the ship.
    pub pilot: String,
    /// The spar ends for good when the target tells of fewer hull points left than these.
    #[schemars(extend("exclusiveMinimum" = 0))]
    pub min_hull: f64,
    /// The spar ends for good after a slug that did more damage than this, by the game's message of the hit, or on the
    /// target by the hull points that it took.
    #[schemars(extend("exclusiveMinimum" = 0))]
    pub max_slug_damage: f64,
    /// The spar ends for good after this many hits, by default 3.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_hits: Option<u32>,
}

/// One lookout vantage point and optional beacon directions for a `wreck_round` step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WreckLookout {
    /// What the log calls it when the round leaves it out.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub point: [f64; 3],
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub beacons: Vec<[f64; 3]>,
}

/// What ends a `cut_ship` step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CutUntil {
    /// End as soon as a new ship or piece appears in view.
    Piece,
    /// End when the target ship is destroyed and its wreck appears.
    Destroyed,
}

/// Optional clearing-drill plan for a `wreck_round` step. When set, stops with listed ferals are
/// assessed for clearing survivability, cleared from standoff with `kite_drill`, and only then
/// looted. When absent, stops with listed ferals are skipped or turned away from before entering reach.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ClearFerals {
    /// Clearing weapon (defaults to `"Railgun"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weapon: Option<ModuleTarget>,
    /// Optional strategy lines passed to `kite_drill` during clearing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moves: Option<Vec<String>>,
    /// Maximum clearing engagement range in metres (defaults to `43_000.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("exclusiveMinimum" = 0))]
    pub max_range_m: Option<f64>,
    /// Clearing standoff / hop-back distance in metres (defaults to `25_000.0`). Cannot be combined with `moves`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("exclusiveMinimum" = 0))]
    pub min_range_m: Option<f64>,
    /// Maximum shots allowed per clearing engagement (defaults to `40`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("exclusiveMinimum" = 0))]
    pub max_shots: Option<usize>,
}

/// What a step says about its risk. `gmind run` and the strict lint refuse `parked_ok` and `accept_risk`. The daemon goes
/// by `parked_ok`, and the others are notes for the checks of a pilot's own tools.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RiskOverrides {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parked_ok: Option<u64>,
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
        self.parked_ok.is_some() || self.accept_risk == Some(true)
    }
}

/// Literal `"all"` keyword for `can_put` item amounts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CanAll {
    All,
}

/// Quantity of one good to put into a jettison can: a positive amount or `"all"`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum CanAmount {
    Quantity(f64),
    All(CanAll),
}

impl fmt::Display for CanAmount {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CanAmount::Quantity(q) => write!(f, "{q}"),
            CanAmount::All(CanAll::All) => f.write_str("all"),
        }
    }
}

/// Resolves a requested cargo hold transfer amount against what is `aboard`.
///
/// Cargo displays often round fractional quantities up to whole numbers (for example asking for
/// `12,142` when `12,141.899` is aboard). When `requested` exceeds `aboard` by strictly less than
/// one unit (`requested - aboard < 1.0`, guarding decimal-exact 1.0 differences against float
/// representation noise), this clamps to `Some(aboard)` so the whole quantity is moved without
/// splitting. Anything shorter by one unit or more returns `None` so callers refuse cleanly.
pub fn resolve_hold_amount(requested: f64, aboard: f64) -> Option<f64> {
    const MIN_CARGO: f64 = 1e-3;
    const UNIT_SHORTAGE_EPS: f64 = 1e-9;
    if !requested.is_finite() || !aboard.is_finite() || requested <= MIN_CARGO || aboard <= MIN_CARGO
    {
        return None;
    }
    if requested <= aboard {
        Some(requested)
    } else if requested - aboard < 1.0 - UNIT_SHORTAGE_EPS {
        Some(aboard)
    } else {
        None
    }
}

fn deserialize_optional_ball_id<'de, D>(deserializer: D) -> std::result::Result<Option<String>, D::Error>
where
    D: Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum RawOptBallId {
        Str(String),
        Num(u64),
    }
    match Option::<RawOptBallId>::deserialize(deserializer)? {
        None => Ok(None),
        Some(RawOptBallId::Str(s)) => Ok(Some(s)),
        Some(RawOptBallId::Num(n)) => Ok(Some(n.to_string())),
    }
}

/// Pack coordination settings for `kite_drill` with `hunt_players: true`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HuntPack {
    /// Comms roster aliases of all ships in the pack (including this ship).
    pub members: Vec<String>,
    /// Optional override for this ship's own name in `members` when it differs from `ship_name`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub self_name: Option<String>,
    /// Optional shared hunt/job identifier to isolate messages from prior hunts and seed cone order.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job_id: Option<String>,
}

/// Desired count for one module type in `creche_exit.collect`: a positive integer count or `"all"`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum CollectTarget {
    Count(u64),
    All(CollectAll),
}

/// Sentinel string `"all"` for [`CollectTarget`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum CollectAll {
    All,
}

impl CollectTarget {
    pub fn is_all(&self) -> bool {
        matches!(self, Self::All(CollectAll::All))
    }

    pub fn count(&self) -> Option<usize> {
        match self {
            Self::Count(n) => Some(*n as usize),
            Self::All(CollectAll::All) => None,
        }
    }

    pub fn satisfied(&self, aboard: usize) -> bool {
        match self {
            Self::Count(n) => (aboard as u64) >= *n,
            Self::All(CollectAll::All) => false,
        }
    }
}

/// Refuel setting for `creche_exit`: `true` fills the tank to full, `false` skips refueling,
/// and a positive number fills up to that many kg.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum CrecheRefuel {
    Enabled(bool),
    ToKg(f64),
}

impl CrecheRefuel {
    pub fn enabled(self) -> bool {
        match self {
            Self::Enabled(on) => on,
            Self::ToKg(kg) => kg.is_finite() && kg > 0.0,
        }
    }

    pub fn target_kg(self) -> Option<f64> {
        match self {
            Self::ToKg(kg) if kg.is_finite() && kg > 0.0 => Some(kg),
            _ => None,
        }
    }
}

/// What the ship is to do with the object that a `flight` takes it to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FlightEnd {
    /// Loot it.
    Loot,
    /// Take it aboard.
    Take,
    /// Put a can beside it, for a friend to take.
    HandOver,
}

impl FlightEnd {
    /// From how near the ship can do it. The game's own limit is 2.5 km.
    pub fn reach_m(self) -> f64 {
        match self {
            Self::Loot => 2_300.0,
            Self::Take | Self::HandOver => 2_400.0,
        }
    }

    /// The gap to fly to. A flight to another ship is over at up to 1.15 times its gap, which is still in reach.
    pub fn gap_m(self) -> f64 {
        0.85 * self.reach_m()
    }
}

/// Where a `flight` step goes, named by `to`. Every place takes only its own fields.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "to", rename_all = "snake_case", deny_unknown_fields)]
pub enum FlightTo {
    /// A coordinate, by a way round the walls of what stands near.
    Point {
        point: [f64; 3],
        /// Optional solar system name or numeric `solar_system_id` that this step belongs to; refused before
        /// moving if the ship is in another system.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        system: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(range(min = 0.0))]
        gap: Option<f64>,
        /// When `true`, requires the flight to be Leaped; refuses before leaving shade if the ship
        /// lacks an online Leap/booster or capacitor, is inside an enclosing structure, or is
        /// closer than the minimum Leap distance, and aborts instead of crawling on engines if
        /// Leap engagement is refused.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        leap: Option<bool>,
        /// How much fuel and charge count against time in the choice between a Leap and the engines: from 0, where only
        /// time counts, to 1, where time does not. By default a third.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(range(min = 0.0, max = 1.0))]
        economy: Option<f64>,
        /// When `false`, forbids casting and keeps the flight on engines/Leap (refusing beyond
        /// `TRAVEL_MAX_M`). When unset or `true`, compares engines/Leap against a cast and casts
        /// when that gets there sooner and is safe (or when beyond `TRAVEL_MAX_M`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cast: Option<bool>,
        /// Optional time penalty (seconds) added to a cast's forecast duration when comparing it
        /// against engines/Leap (for example to price fuel or Torch wear).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(range(min = 0.0))]
        cast_cost_s: Option<f64>,
    },
    /// An object that the game lists, or with `shade` the shade behind it.
    Object {
        target: Target,
        /// As for a point.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        system: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(range(min = 0.0))]
        gap: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        shade: Option<bool>,
        /// As for a point.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        leap: Option<bool>,
        /// As for a point.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(range(min = 0.0, max = 1.0))]
        economy: Option<f64>,
        /// Ends the flight where the ship can do this, in place of a `gap`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        until: Option<FlightEnd>,
        /// As for a point.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cast: Option<bool>,
        /// As for a point.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(range(min = 0.0))]
        cast_cost_s: Option<f64>,
    },
    /// The nearest shade.
    Shade {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(extend("exclusiveMinimum" = 0))]
        radius: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(range(min = 0.0))]
        clearance: Option<f64>,
    },
    /// Out of the structure that encloses the ship: powers on and undocks if needed, finds or derives an exit
    /// point, and flies there on the engines without outfitting.
    Outside {
        /// As for a point.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        system: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(range(min = 0.0))]
        gap: Option<f64>,
    },
    /// A station or assembly, to dock there.
    Dock {
        target: Target,
        #[serde(default)]
        take: bool,
        #[serde(default)]
        stay: bool,
        /// Dock only at a connector, where sections can be merged, and never at a Docking Module.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        connect: bool,
        /// Optional ship port `[section_id, connector_id]` from `list_dock_ports` to pin; must be
        /// given together with `target_port`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        ship_port: Option<[u64; 2]>,
        /// Optional target port `[section_id, connector_id]` from `list_dock_ports` to pin; must be
        /// given together with `ship_port`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target_port: Option<[u64; 2]>,
    },
    /// Home, gate by gate from any system.
    Home {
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
}

/// One typed mission step. Every variant refuses unknown fields.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "do", rename_all = "snake_case", deny_unknown_fields)]
pub enum Step {
    /// The only step that flies the ship to a place. The way there, the Leaps and the stops in shade are planned.
    Flight(FlightTo),
    Wait {
        #[schemars(range(min = 0.0))]
        seconds: f64,
        /// What this wait is waiting for (for example "thermal_recovery", "cooldown", "planned_rest").
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
        /// How gmind or the caller tells the wait is over (for example "elapsed", "temperature_below_100k").
        #[serde(default, skip_serializing_if = "Option::is_none")]
        until: Option<String>,
        /// Whether the ship rests with its main power off meanwhile and burns no fuel. The daemon goes on watching, and
        /// brings the power back for an escape, for a mission that needs the ship, and when the wait ends.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        power_off: bool,
    },
    Use {
        #[serde(rename = "type")]
        item_type: String,
    },
    CreateCrown {
        /// Optional memory IDs from `get_character_sheet` (at most 6, unique); omit or leave
        /// empty for the Weave's default pick of deepest memories.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        memory_ids: Vec<u64>,
    },
    CrownShell {
        /// Optional Nest module target; defaults to the ship's fitted Nest (preferring online).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        module: Option<ModuleTarget>,
        /// Optional Shell `item_id` inside the Nest (from `list_nest`); defaults to the first
        /// uncrowned Shell owned by the pilot.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        item_id: Option<u64>,
        /// Optional Crown `item_id` in ship cargo (from `list_cargo`); defaults to the first
        /// Crown item in cargo.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        crown_id: Option<u64>,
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
    Undock {},
    BoardShip {
        target: Target,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        allow_no_hatch: bool,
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
        #[serde(rename = "type", default, skip_serializing_if = "Option::is_none")]
        module_type: Option<String>,
        /// Direct install from a finished printer/assembler job via negative `module_id` (no `collect_output`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        from_module: Option<ModuleTarget>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        section_id: Option<u64>,
        /// Fit onto the Section that the mission's last `deliver_section` step attached. Takes no
        /// `section_id` or `spot`.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        delivered: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        spot: Option<InteriorSpot>,
    },
    InstallExterior {
        #[serde(rename = "type")]
        module_type: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        facing: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        section_id: Option<u64>,
        /// Fit onto the Section that the mission's last `deliver_section` step attached. Takes no
        /// `section_id` or `spot`.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        delivered: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        spot: Option<ExteriorSpot>,
    },
    MoveModule {
        module: ModuleTarget,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        section_id: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        spot: Option<InteriorSpot>,
    },
    DeliverSection {
        /// Builder module holding the finished Section job.
        module: ModuleTarget,
        /// Target section to attach onto; defaults to the root section when omitted.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        section_id: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        connector_id: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        item_connector: Option<i64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        rotation: Option<i64>,
    },
    DetachSection {
        /// Section ID to detach (from `list_sections`); optional when `module_id` is given.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        section_id: Option<u64>,
        /// Any fitted module ID on the section to detach (resolved via `list_modules`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        module_id: Option<u64>,
        /// Connector ID on `section_id` to cut (auto-resolved from `list_sections` when the
        /// section has a single joint).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        connector_id: Option<u64>,
        /// Cut off exactly the Sections that the mission's last `merge_section` step brought, at
        /// whatever joint they hang on. Takes no Section, module, connector or expectation.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        merged: bool,
        /// When `false` (default), runs only the `confirm: false` dry run and logs what would
        /// leave. When `true`, verifies dry-run guards and detaches, logging the new ship.
        #[serde(default)]
        confirm: bool,
        /// Expected number of sections leaving in the `confirm: false` dry run (required when
        /// `confirm: true` unless `expected_section_ids` is set).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        expected_sections_leaving: Option<usize>,
        /// Expected exact section IDs leaving in the `confirm: false` dry run.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        expected_section_ids: Vec<u64>,
        #[serde(default)]
        allow_groups_lost: bool,
        #[serde(default)]
        allow_links_cut: bool,
    },
    LinkModules {
        source: ModuleTarget,
        target: ModuleTarget,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        swap_off: Option<ModuleTarget>,
    },
    UnlinkModules {
        source: ModuleTarget,
        target: ModuleTarget,
    },
    MoveCargo {
        #[serde(rename = "type", default, skip_serializing_if = "Option::is_none")]
        item_type: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        item_id: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        container_id: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        container: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(extend("exclusiveMinimum" = 0))]
        quantity: Option<f64>,
        /// Move goods out of the holds on the Sections that the mission's last `merge_section`
        /// step brought, into the ship's own holds. Takes no `container_id` or `container`.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        merged: bool,
    },
    MergeSection {
        /// Optional docked target ball_id when docked to multiple assemblies.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        ball_id: Option<String>,
        /// Maximum exterior module count allowed after merge (defaults to 15).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_exterior: Option<u64>,
        /// Allow overloaded (non-critical) load marks in the merge preview.
        #[serde(default)]
        allow_overloaded: bool,
    },
    Uninstall {
        #[serde(rename = "type", default, skip_serializing_if = "Option::is_none")]
        module_type: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        module_id: Option<u64>,
        /// Take only a module on the Sections that the mission's last `merge_section` step brought.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        merged: bool,
    },
    SetModuleOnline {
        module: ModuleTarget,
        #[serde(default = "default_true")]
        online: bool,
    },
    /// Loads a charge (e.g. a mining lens such as `"M-Lens"` or `"Synthetic Mining Lens"`) into
    /// every matching fitted module that has no charge loaded (or all matching modules when
    /// `only_empty` is `false`).
    LoadCharge {
        module: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        charge: Option<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        charges: Vec<String>,
        #[serde(default = "default_true")]
        only_empty: bool,
    },
    RenameShip {
        #[schemars(length(min = 1, max = 20))]
        name: String,
    },
    /// Destroys the current ship on purpose, waits for the respawn map, and wakes on a new ship
    /// at the named location. Lists fitted modules and hold right before destroying and refuses if
    /// either cannot be listed or if any unlisted module or good (or more than its allowed count)
    /// is aboard.
    Respawn {
        /// Respawn destination title (for example `"Emergency Shell"` or `"Creche"`).
        at: String,
        /// Optional solar system name or numeric `solar_system_id` when several locations share `at`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        system: Option<String>,
        /// Fitted modules allowed to be lost with the ship, keyed by `type_name` to max count.
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        modules: BTreeMap<String, u64>,
        /// Cargo goods allowed to be lost with the ship, keyed by `type_name` to max quantity.
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        cargo: BTreeMap<String, f64>,
        /// Maximum seconds to wait for the respawn map and the new ship (default 180 s).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(extend("minimum" = 1))]
        timeout_s: Option<u64>,
    },
    Shield {
        up: bool,
        /// When `true` on `up: false`, allow lowering the Displacement Shield despite stationary
        /// non-attacking player ships beyond 5 km (still refuses moving, locking, or attacking ships).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        beside_parked: Option<bool>,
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
        /// When `true`, finish this step once the job is running with all requested runs (after
        /// collecting any finished output already in the machine) instead of waiting to collect.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        leave: bool,
    },
    FinishOrders {
        #[serde(default)]
        among_players: bool,
        /// When true, eject a finished output via `jettison_industry_items` if it is larger than
        /// every cargo container on the ship (`DestinationFull`) so the blocked printer is freed.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        jettison_uncollectable: bool,
    },
    Cast {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target_id: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        point: Option<[f64; 3]>,
        /// Optional solar system name or numeric `solar_system_id` that this step's coordinates
        /// belong to; refused before moving if the ship is in another system.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        system: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        gate_to: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        refuel: Option<bool>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        along: Vec<String>,
    },
    LaidCast {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        system: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        point: Option<[f64; 3]>,
        /// The size of a system the pilot has not been to, where the star map only guesses it.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(extend("exclusiveMinimum" = 0))]
        size_ls: Option<f64>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        along: Vec<String>,
        /// When `true`, tolerate stationary non-attacking player ships beyond 5 km when lowering
        /// the Displacement Shield and starting this laid cast (still aborts if they move, lock, or attack).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        beside_parked: Option<bool>,
        /// When `true`, allow an intentional one-way laid cast (such as an onward leg toward home)
        /// without requiring a Stargate or Torch return path back to the departure system.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        one_way: Option<bool>,
        /// Optional minimum hit-chance floor `(0.0, 1.0]`. Without it, `laid_cast` casts regardless
        /// of hit chance or spare Cast Torches (recording the chance in the log and step result, and
        /// emitting an alert when no spare set of 3 Torches is aboard). When set, the cast is
        /// refused before laying Torches if the quoted hit chance is below it.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(extend("exclusiveMinimum" = 0, "maximum" = 1))]
        min_chance: Option<f64>,
    },
    /// Coordinated two-ship cast: close up within carry range, ensure shield down on the
    /// passenger and carry weight in the carrier's cast plot, carry the partner, verify both
    /// arrived, and cast after at once if left behind.
    DuoCast {
        role: DuoCastRole,
        /// Ship name or pilot name of the partner ship.
        partner: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        gate_to: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        point: Option<[f64; 3]>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target_id: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        refuel: Option<bool>,
        /// Target separation (m) when closing up into carry range (default 35 m, max 150 m).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(extend("exclusiveMinimum" = 0))]
        gap_m: Option<f64>,
        /// Seconds to wait for rendezvous / carry before falling back or failing (default 180 s).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(extend("minimum" = 10))]
        wait_s: Option<u64>,
    },
    /// Wait for a peer ship event over gmind comms (and/or local `list_ships`): mission done or
    /// failed, peer at rest, peer within a distance, or peer in a solar system, with a timeout.
    WaitPeer {
        /// Comms roster alias or ship/pilot name of the peer ship.
        peer: String,
        /// Optional peer mission `goal_id` to wait for (`"*"` matches any mission finishing/failing).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        mission: Option<String>,
        /// When `true` and the awaited peer mission reports `goal_failed`, fail this step too.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fail_on_peer_error: Option<bool>,
        /// Wait until the peer is within this distance (m) in the same solar system.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(extend("exclusiveMinimum" = 0))]
        within_m: Option<f64>,
        /// Wait until the peer is at rest (`speed <= 1 m/s`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        at_rest: Option<bool>,
        /// Wait until the peer is in this solar system (name or numeric `solar_system_id`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        system: Option<String>,
        /// Maximum seconds to wait before failing (default 600 s).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(extend("minimum" = 1))]
        timeout_s: Option<u64>,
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
    ScanAround {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        scanner_id: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        point: Option<[f64; 3]>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        direction: Option<[f64; 3]>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        angle_deg: Option<f64>,
    },
    /// Lists nearby objects up to `range_m` (default and max 500 km) without moving the ship,
    /// returning each object's type, name, ball_id, and distance and logging a shared `look_around`
    /// decision.
    Look {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        range_m: Option<f64>,
    },
    /// Read-only `get_cast_quote` check without casting or laying a torch; logs a shared
    /// `cast_quote` decision with either the quote or the game's refusal.
    CastQuote {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        system: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        point: Option<[f64; 3]>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target_id: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        lanterns: Option<u32>,
    },
    /// Run a strictly read-only Ghost Protocol `observe` command (such as `list_exterior_spots` or
    /// `get_merge_preview`) and log the answer over comms `NEWS` without moving or mutating state.
    Inspect {
        command: String,
        #[serde(default = "default_empty_object")]
        arguments: Value,
    },
    Backtrack {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        distance: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        log_path: Option<String>,
    },
    CrecheExit {
        /// Whether to search Keeper Assemblies and containers before leaving (default `true`).
        /// Set `false` to fly straight out under sublight without outfitting.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        outfit: Option<bool>,
        /// When `true`, fail instead of leaving under sublight if outfitting cannot assemble a
        /// Thruster, Leap, and working Leap Booster (default `false`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        require_leap: Option<bool>,
        /// When `true`, merge with every reachable Keeper Assembly until the ship has no room for another, and loot every
        /// Cargo Container in sight, fitting as many Leaps and Leap Boosters as ports and cells
        /// allow and carrying the rest out in cargo.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        take_all: Option<bool>,
        /// Module targets to collect as `{module_name: count_or_"all"}`. Merges with Keeper
        /// Assemblies and loots containers until every requested count is aboard or a game limit
        /// is reached (32 Sections, 200 modules, or exterior module limit), then refuels and
        /// flies out. Without `collect`, `creche_exit` behaves as before.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        collect: Option<BTreeMap<String, CollectTarget>>,
        /// Module type names that `creche_exit` may uninstall when a module limit blocks
        /// `collect`. When omitted or empty, no module aboard is removed automatically; the
        /// result reports which modules would have to go.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        may_drop: Option<Vec<String>>,
        /// Whether to fill up at a Fueling Dock on the way out when the tank is less than half
        /// full (default `true`). Pass a positive number of kg to fill up to that amount instead,
        /// or `false` when the fuel aboard is enough for what comes next.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        refuel: Option<CrecheRefuel>,
    },
    /// Power on, undock if needed, and fly from a creche respawn pocket along the known `way_in`
    /// until at least one Keeper Assembly is in sight, then stop there without docking or leaving.
    CrecheBay {},
    Recharge {
        #[schemars(extend("exclusiveMinimum" = 0))]
        to: f64,
    },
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
        /// A place where a ship was destroyed, in m: the step loots only what lies nearest to it. `radius` is 1 km then.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        at: Option<[f64; 3]>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        room: Option<f64>,
        /// How much of which goods stays aboard when the ship throws some out to make room, besides what stays anyway and
        /// what the overlay keeps.
        #[serde(default, skip_serializing_if = "Keep::is_empty")]
        keep: Keep,
        /// Bulk goods to leave behind (jettisoned with floor 0 when making room and proactively after looting/refining,
        /// unless protected by the owner's overlay `[keep]`).
        #[serde(default, skip_serializing_if = "DropGoods::is_empty")]
        drop: DropGoods,
    },
    /// Put exact quantities of goods (or `"all"`) from cargo into one jettison can at rest,
    /// refusing if any non-friend player ship is within `clear_m` (default 100 km) or if no
    /// friendly ship is within 2.5 km (unless `require_friend` is false). Logs decision `can_put`
    /// with the new container `ball_id`.
    CanPut {
        items: BTreeMap<String, CanAmount>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        require_friend: Option<bool>,
        /// Minimum clearance (m) required from non-friend piloted ships before jettisoning
        /// (default 100,000 m; set `0` to allow jettisoning with strangers on grid).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        clear_m: Option<f64>,
    },
    /// Loot all goods from a jettisoned Cargo Container identified by `ball_id` and wait for them
    /// to appear in cargo. Logs decision `can_take` with what came aboard.
    CanTake {
        #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "deserialize_optional_ball_id")]
        ball_id: Option<String>,
    },
    /// Dynamically acquire a named item from the hold and reachable rocks/crafts (starter-ship bootstrap).
    Acquire {
        /// Target item name to acquire (e.g. "Control Frame", "Displacement Shield").
        item: String,
        /// Target quantity (default 1).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        count: Option<u32>,
        /// Fit the final item after printing when true.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fit: Option<bool>,
        /// Allow looting wrecks for non-mineable materials (requires `Right::Jettison`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        loot: Option<bool>,
        /// Minimum free cargo room (m3) kept during harvesting.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        room: Option<f64>,
        /// Maximum harvest/craft replanning rounds (default 12).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_rounds: Option<u32>,
    },
    Harvest {
        kind: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target: Option<Target>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(extend("exclusiveMinimum" = 0))]
        stock: Option<f64>,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        yields: BTreeMap<String, f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_cuts: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cut_s: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_rock_s: Option<u64>,
        /// Minimum pieces-per-minute yield of the last minute of cutting required to stay on a rock (e.g. `4.0`).
        /// When omitted, harvest never leaves a rock for low yield rate.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(extend("exclusiveMinimum" = 0))]
        min_pieces_per_min: Option<f64>,
        /// With less fuel (kg) in the tanks the ship flies to no other rock, and the step ends as done with what it has.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(extend("exclusiveMinimum" = 0))]
        min_fuel_kg: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        search_range_m: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        require_clear_exit: Option<Vec<Value>>,
        /// Whether the lasers are lit on the straight way to an asteroid, as soon as they reach it, instead of after
        /// the ship has stopped (default true).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        light_early: Option<bool>,
        /// Whether loose pieces are ordered on an adaptive beat chosen by observed hold gain (cycling candidates
        /// between cuts and while cutting) for comparison against the default event-driven nearest-first pickup
        /// (default false).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pickup_beat: Option<bool>,
        /// Target distance (m) from the rock's surface to stand while cutting so freed loose pieces lie within
        /// reach without a pull (default 900 m).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(extend("exclusiveMinimum" = 0))]
        stand_m: Option<f64>,
        /// When `true`, enables onboard `P1:refine` of mined ore and `P1:drop` of by-products
        /// (respecting `keep` floors). Requires `Right::Jettison`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        drop: Option<bool>,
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
        /// Where to look for wrecks, in this order. Without them the round goes to the wreck fields that it knows of.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        lookouts: Option<Vec<WreckLookout>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        return_to: Option<[f64; 3]>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        room: Option<f64>,
        /// How much of which goods stays aboard when the ship throws some out to make room, besides what stays anyway and
        /// what the overlay keeps.
        #[serde(default, skip_serializing_if = "Keep::is_empty")]
        keep: Keep,
        /// Bulk goods to leave behind (jettisoned with floor 0 when making room and proactively after looting/refining,
        /// unless protected by the owner's overlay `[keep]`).
        #[serde(default, skip_serializing_if = "DropGoods::is_empty")]
        drop: DropGoods,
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
        /// Optional clearing drill for feral-guarded stops. Without this, any stop with listed ferals is skipped
        /// (or turned away from on approach). With this, survivable packs are cleared from standoff and then looted,
        /// while unsurvivable packs are skipped.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        clear: Option<Box<ClearFerals>>,
        /// Additional avoid zones carried by this step and merged with `overlay.toml` and mission-level avoid zones
        /// (honoured when picking wreck fields, scanning, and approaching stops).
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        avoid_zones: Vec<AvoidZone>,
    },
    KiteDrill {
        /// The guns to fire: by name every online module of that name, or the first of them when none is online, which
        /// the drill switches on; or by `module_id` that one module, of this ship only. Each fires on its own as soon as
        /// it can, while the slugs of the others are on their way, and a spar fires one. The game's message of a hit
        /// names no slug, so the `drill_shot` of a slug that got to its target within 1.5 s of another lists in
        /// `mixed_with` when that one was fired (its `fired_ms`): the hit, damage and kill of the two may be swapped.
        /// Slugs on their way that should destroy a target, by what destroyed one of its kind before, leave it to them:
        /// the next goes to another target, and with none that the drill would still want then, it waits for what they
        /// do. The game lists a ship that a slug destroyed for a while more, and answers a look at it with where it was
        /// once it lists it no longer. A target that the drill's slugs hit and that the game stops listing while it is in
        /// reach counts as destroyed by the last of them: its `drill_shot` says `kill`, or where that is logged already, a
        /// `drill_kill` record names its `fired_ms`. Before a slug leaves, the drill reads the list again when its last
        /// reading is older than a second, and fires at no target that the game no longer lists. A Railgun when unset.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        weapon: Option<Box<ModuleTarget>>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        types: Vec<String>,
        /// The exact name of one empty, resting ship of our own or of a friend to fly round without firing. Requires
        /// `unarmed: true` and excludes `types`, `spar`, `loot_kills`, `kills_wanted` and `target_ball_id`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        ship: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        frail_only: Option<bool>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target_ball_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_shots: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_kills: Option<u32>,
        /// The kinds to shoot at, each with the kills still wanted, as `{"Ostler": 3}`. The drill shoots only at
        /// kinds of which kills are still wanted, of those that `types` names when it names any, and ends once none
        /// is. Ships of kinds that `types` does not name, or without it `kills_wanted`, count as company, as players
        /// do, so a mixed crowd calls for all its kinds in `types`.
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        kills_wanted: BTreeMap<String, u32>,
        /// Whether the drill loots what its kills left, once no target is in reach and before it ends after its
        /// shots or kills: what lies where no target stands within `hop_trigger_m` or `min_range_m` of it, nor any
        /// other ship but a friend's within `max_range_m` or `abort_other_m`. A target that stands so near a kill is
        /// wanted until it is destroyed or gone, whatever `kills_wanted` says, within `max_kills` and `max_shots`, and
        /// the drill tries the kill again then. It logs each loot as `looted`, with the kill and what it held, each
        /// kill that it leaves as `kill_not_looted`, and in `drill_summary` lists as `left` the kills that it did not
        /// loot in the end, with where and why.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        loot_kills: Option<bool>,
        /// Room in the hold, in m3, that has to be free for each loot, as for `loot_nearby`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        room: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        slug_speed_mps: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        leap_backoff: Option<bool>,
        #[serde(default)]
        offline_after: bool,
        /// The drill ends when any other ship but a friend's is this close.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        abort_other_m: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        break_on_lock: Option<bool>,
        /// Whether the aim follows the target's lead after each order to fire, from a new look every 0.1 s until the gun
        /// shows its cooldown, as far as each new aim keeps the slug's way as clear of player ships as the shot's own
        /// has to. The slug takes the last new aim before `launch_s`, which for the Railgun comes too early for any.
        /// Off unless set. The `drill_shot` record of each slug tells in `follows` when the game took
        /// each new aim after the order (`aims_s`), how many it refused and why, by how many degrees the aim turned, and
        /// why the turning ended.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        follow_lead: Option<bool>,
        /// Whether every second slug leaves with the other aim than `follow_lead` gives, from the first after it, so
        /// that both kinds of shot see the same target, range and speed. Each `drill_shot` says in `follow_lead` which
        /// aim it had. Off unless set.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        alternate_follow_lead: Option<bool>,
        /// How long after each order to fire the drill takes it that the slug leaves the gun, in seconds, which it aims
        /// by: by default 0.035, matching measured live Railgun launch timing. Each `drill_shot` says in `launch_s` what it
        /// aimed by.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(extend("minimum" = 0))]
        launch_s: Option<f64>,
        /// Another time to aim by, for the third and fourth of every four slugs, so that one drill tries both, each with
        /// the ship leaping across the line to either side where it does. A slug leaves only where its way is clear of
        /// player ships by either time. Unset, every slug aims by `launch_s`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(extend("minimum" = 0))]
        alternate_launch_s: Option<f64>,
        /// Whether the drill fires no slug and leaves the gun as it is, online or not, loaded or not. It goes through
        /// each shot as it would armed, in a spar with every message, and counts it a miss when the slug would have come.
        /// Its records say `unarmed`. Off unless set.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        unarmed: Option<bool>,
        /// The fastest that the ship may fly for the drill to fire, by default 80 m/s, so that the drill waits after a
        /// Leap until the ship has slowed down. A faster ship's aim takes it to coast, slowing down as after a Leap.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(extend("exclusiveMinimum" = 0))]
        max_ship_mps: Option<f64>,
        /// The speed in m/s to which the drill leaps across the line to its target before each slug, square to that
        /// line and each time to the other side, so that the ship stays where it is. It fires as soon as it has let go,
        /// and makes each Leap as long as the speed across that the one before had at the look to fire by calls for.
        /// It needs a `max_ship_mps` at least as fast, and a spar flies none. Unset, the drill fires from where it is.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(extend("exclusiveMinimum" = 0))]
        cross_mps: Option<f64>,
        /// How the ship moves round its target while it fires, as the lines of a strategy that the duel simulator flies as
        /// well, such as `["when distance > 4.5 km: close to 3 km, weave 20 degrees every 3 s", "otherwise: hold, jump 0.25
        /// s every 1 s"]` or `["otherwise: keep 2 km, circle"]`. Of the lines whose conditions hold, checked once a second,
        /// the first gives the order: to close to, open to or keep a distance, or to hold, and how to dodge meanwhile, by
        /// weaving, by jumping (a short Leap sideways) or by going round in short Leaps. The conditions may ask for the
        /// distance, the ship's hull and battery, and the time since the drill began on its target, and distances may count
        /// from `my reach`, which is `max_range_m`. A drill takes no other condition, no `cast to` or `leave`, no `strafe`,
        /// no dodge on their beat, and no `aim:` or `fire:` line. It flies by four looks a second at the target on a
        /// connection of its own, gives its orders on another, and lets go of its Leap for each slug. Such a drill fires at
        /// any speed unless `max_ship_mps` says otherwise, keeps its own distance, so takes neither `cross_mps`,
        /// `min_range_m` nor `hop_trigger_m`, and is no spar. For each target it logs how the ship moved as a `drill_moved`
        /// decision: the distances and speeds of its looks, how many Leaps it took and for what share of the time, how many
        /// looks each line held for, and how far the ship moved from where it began. Unset, the drill fires from where it
        /// is.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        moves: Option<Box<Vec<String>>>,
        /// Distance under which the drill leaps back from its target, in place of `min_range_m`. When another ship of
        /// the game that could hit the ship comes this close, the drill leaps up to its reach away to where those in
        /// view could do the least, and shoots on. When that Leap does not engage, the drill breaks off, so that the
        /// ship casts away.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        hop_trigger_m: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        min_range_m: Option<f64>,
        /// Distance of the farthest target, by default 43 km, short of the 45 km that a slug flies. A drill that
        /// leaps back from a close target moves up, while none that it wants is in reach, to one that the game lists
        /// out of reach, within `move_up_m`: to the one that stands farthest from the other ships, up to this distance,
        /// and there to some 4 km inside this distance, or halfway to `hop_trigger_m` or `min_range_m` when that is
        /// farther, where no other ship but a friend's is within this distance or `abort_other_m`. It tries each
        /// target once, and again after each kill. It stops short where the game lists a ship that it did not when the
        /// ship set out, but one of the kinds that it shoots at, and then chooses anew. The log says why it finds no
        /// place to move up to.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_range_m: Option<f64>,
        /// How far away a target may be that the drill moves up to, by default twice `max_range_m`. It moves up only where
        /// it leaps back from a close target, so only with `hop_trigger_m` or `min_range_m`, and with `leap_backoff` not
        /// false.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        move_up_m: Option<f64>,
        /// How long the drill watches for a target while none is in reach, from when it last had one, began or moved
        /// up. By default it waits only until the game has listed the ships around, some 9 s after the ship slowed
        /// down, but NPC ships may come minutes after a landing. In a spar, how long it waits for the first consent,
        /// by default 60 s.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        watch_s: Option<f64>,
        /// The character number (`pilot_id` in `list_ships`) of one player to attack instead of NPC ships. Looked up by
        /// this number at every look and again right before every order to fire, never by a name; shoots at nobody else.
        /// Cannot stand beside `spar`, `types`, `kills_wanted`, or `frail_only`. Counts as the `attack_player` action in
        /// `allow.actions`. On armed ordered attacks, `never_attack`, friends/tribe, and the duel policy advise via
        /// warnings without blocking the order (flying by the advised opening unless `moves` overrides it, or default
        /// attack moves when no policy matches). Unarmed ones take nobody but a friend or a member of the ship's tribe.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pilot: Option<u64>,
        /// Autonomously hunt qualifying player ships: look via `list_ships` and directional scan
        /// (optionally patrolling `lookouts`), skip `never_attack`, friends/tribe, raised shields,
        /// and pilots below `min_hours`, pick the fairest target by duel odds, attack, loot kills
        /// when cargo scope permits (unless `loot_kills: false`), and continue to the next look.
        /// Counts as `attack_player`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        hunt_players: Option<bool>,
        /// Optional minimum hours played required for `hunt_players` (default 0 = off; unknown
        /// hours are skipped only when set above 0).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        min_hours: Option<f64>,
        /// Optional per-order hunt roster (`pilot_hours`, `never_attack`; legacy `creche_systems`
        /// accepted and ignored) merged with `overlay.toml` so shared `hunt_players` orders need no
        /// local setup.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        hunt: Option<Box<HuntRoster>>,
        /// Optional sequence of patrol lookouts to cast between during a `hunt_players` step.
        /// At each lookout the ship looks (`list_ships` + scanner), engages qualifying targets by
        /// fairest duel odds, loots kills, and moves on to the next look/lookout.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        lookouts: Option<Vec<WreckLookout>>,
        /// Optional pack coordination (`members`, optional `self_name`, optional `job_id`) for
        /// `hunt_players: true`: splits directional scans across co-located packmates and shares
        /// fast target-found callouts over `gmind comms`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pack: Option<Box<HuntPack>>,
        /// Keep hunting across passes (`hunt_players: true`) until fuel, slugs, hull, or a new
        /// mission on the stack ends it.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        repeat: Option<bool>,
        /// When `repeat: true` on `hunt_players` finds no qualifying targets on a pass, fly one
        /// `wreck_round` over known wreck fields instead of sitting still, then resume hunting.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        between_wrecks: Option<bool>,
        /// When set alongside `pilot` on an armed drill, if `pilot` is not in `list_ships`, runs a
        /// one-shot qualifying-target check in view (unshielded, solo, moving, not on
        /// `never_attack`, verified `duel_policy` good odds) and switches to that target instead of
        /// ending immediately.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        opportunistic: Option<bool>,
        /// Optional death-chance limit for this drill, for players and raiders (0.0 to 1.0; default 0.10; 1.0 turns off
        /// leaving).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(extend("minimum" = 0, "maximum" = 1.0))]
        max_death_chance: Option<f64>,
        /// A spar in place of NPC ships: the drill asks `spar.with` for one and fires at the ship of `spar.pilot` alone,
        /// each slug only on that peer's consent to it, which names this ship, the slug and their own ship, and holds
        /// until a time of their choosing. It ends for good after `max_shots` or `spar.max_hits`, when what they told
        /// last runs out, when they tell of fewer hull points left than `spar.min_hull` or of a new injury, or stop the
        /// spar, when a player ship that is not a friend's comes into view, or when the ship is in sunlight. It holds
        /// fire for every other player as it does without a spar. The `weave` step is the target's side.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        spar: Option<Box<Spar>>,
    },
    /// The target's side of a spar (see `spar` of `kite_drill`): agrees to one slug at a time from the ship of
    /// `spar.pilot` when `spar.with` asks, flies across that ship's line of sight on legs that change sides at moments
    /// that the shooter cannot foresee, and after each slug tells its hull points left and its injuries, and agrees to
    /// the next only while all is well: the spar ends for good after `spar.max_hits`, under `spar.min_hull`, at a new
    /// injury, when another player ship that is not a friend's comes into view, when the ship is in sunlight, or when
    /// anyone else hits it, or that shooter hits it without a consent.
    Weave {
        spar: Spar,
        /// How long each consent holds, by default 60 s. The shooter trusts what it tells no longer.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(extend("exclusiveMinimum" = 0))]
        consent_s: Option<f64>,
        /// How long the step waits for the shooter to ask, by default 600 s.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        watch_s: Option<f64>,
        /// How far each leg turns from the way that the ship runs, in degrees, by default 30. With 0 the ship flies
        /// straight across, for a comparison.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(range(min = 0, max = 80))]
        weave_deg: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        slug_speed_mps: Option<f64>,
    },
    /// Flies short Leaps where the ship is, to measure them: `repeats` bursts of each length of `bursts_s` at each of
    /// `throttles`, each from rest. For each the ship sets the throttle, holds the yaw key to turn its nose to the side
    /// that points back to where the step began, engages the Leap while the nose turns, lets go as long after the game
    /// answered as the burst lasts, and reads its flight input as often as the game allows until 3 s after the release,
    /// when it lets the key go. Each burst goes to the log as a `leap_burst` decision with the times of the orders and readings. No
    /// burst starts while a ship other than a friend's is within `clear_m`.
    LeapBursts {
        /// How long each Leap is held, in seconds, by default 0.25, 0.5 and 1.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        bursts_s: Option<Vec<f64>>,
        /// How many bursts of each length at each throttle, by default 3.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(range(min = 1))]
        repeats: Option<u32>,
        /// The throttle before each Leap, from -0.25 to 1: by default full for the first bursts, and then zero.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        throttles: Option<Vec<f64>>,
        /// How far every ship but a friend's has to be, by default 30 km.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(extend("minimum" = 0))]
        clear_m: Option<f64>,
    },
    /// Lock a target ship, aim at it, and hold beam weapons on it until a piece breaks off, it is destroyed, or hull
    /// reaches `least_hull`. Releases the trigger on every exit path (including cancellation and daemon shutdown).
    /// Requires the `other-ships` right over relays; refuses targets with a pilot aboard or marked as a friend in the
    /// overlay unless explicitly permitted by `allow_piloted` or `allow_friend`.
    CutShip {
        target: Target,
        until: CutUntil,
        /// Optional beam weapons to hold. When omitted or empty, holds all beam weapons that have a charge and can fire.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        weapons: Option<Vec<ModuleTarget>>,
        /// Optional minimum hull fraction (0.0..=1.0) at which to stop even if no piece came off.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(extend("minimum" = 0, "maximum" = 1.0))]
        least_hull: Option<f64>,
        /// Allow cutting a target that has a pilot aboard.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        allow_piloted: Option<bool>,
        /// Allow cutting a target whose owner or pilot is marked as a friend in the overlay.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        allow_friend: Option<bool>,
    },
    /// Route-aware return home from any solar system to configured `[fuel]` home (`home_system_id`
    /// / `home_point`) or explicit overrides: plans gate hops dynamically via `list_known_systems`,
    /// `add_waypoint`+`get_route`, or local `atlas.json`, casts + jumps each gate with auto-refuel,
    /// then casts to `home_point` and settles in verified shade.
    Call {
        command: String,
        #[serde(default = "default_empty_object")]
        arguments: Value,
        /// Tells other linters that this may drop the shield. ghost-mind does nothing with it.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        shield_drop_ok: Option<bool>,
    },
}

/// Scope reported for a raw `call` step whose command is not in the bundled catalog.
const UNKNOWN_SCOPE: &str = "unknown";

/// Exclusive ship-local resource slot claimed by a delegated step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StepResource {
    HullMotion,
    CastSlot,
    CargoTransfer,
    ShipSystem,
}

/// Single-source-of-truth capability and scheduling descriptor for one `Step`.
///
/// Every action verb, header permission action, Ghost Protocol scope list, co-pilot `Right`,
/// delegated resource slot, and scheduling flag derives from [`Step::spec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepSpec {
    pub kind: &'static str,
    pub action: &'static str,
    pub scopes: &'static [&'static str],
    pub rights: &'static [Right],
    pub resource: StepResource,
    pub background: bool,
    pub repeats: bool,
    pub indoors: bool,
    pub goes_far: bool,
}

impl Step {
    /// Returns the unified capability and scheduling descriptor for this step.
    pub fn spec(&self) -> StepSpec {
        use StepResource::{CargoTransfer, CastSlot, HullMotion, ShipSystem};
        const OBS: &[&str] = &["observe"];
        const OBS_CHAR: &[&str] = &["observe", "character"];
        const OBS_CARGO: &[&str] = &["observe", "cargo"];
        const OBS_NAV: &[&str] = &["observe", "nav"];
        const OBS_SHIP: &[&str] = &["observe", "ship"];
        const OBS_SHIP_CHAR: &[&str] = &["observe", "ship", "character"];
        const OBS_CARGO_SHIP: &[&str] = &["observe", "cargo", "ship"];
        const OBS_NAV_SHIP: &[&str] = &["observe", "nav", "ship"];
        const OBS_NAV_CARGO_SHIP: &[&str] = &["observe", "nav", "cargo", "ship"];
        const OBS_NAV_CARGO_IND: &[&str] = &["observe", "nav", "cargo", "industry"];
        const OBS_NAV_CARGO_IND_SHIP: &[&str] = &["observe", "nav", "cargo", "industry", "ship"];
        const OBS_NAV_SHIP_COMBAT: &[&str] = &["observe", "nav", "ship", "combat"];
        const OBS_NAV_CARGO_SHIP_COMBAT: &[&str] = &["observe", "nav", "cargo", "ship", "combat"];

        const NONE: &[Right] = &[];
        const LEAVE_SYS: &[Right] = &[Right::LeaveSystem];
        const OTHER_SHIPS: &[Right] = &[Right::OtherShips];
        const SHIELD: &[Right] = &[Right::Shield];
        const JETTISON: &[Right] = &[Right::Jettison];
        const FIRE: &[Right] = &[Right::Fire];
        const SPAR: &[Right] = &[Right::Spar];
        const JETTISON_FIRE: &[Right] = &[Right::Jettison, Right::Fire];
        const FIRE_SPAR: &[Right] = &[Right::Fire, Right::Spar];
        const JETTISON_FIRE_SPAR: &[Right] = &[Right::Jettison, Right::Fire, Right::Spar];
        const FIRE_ATTACK: &[Right] = &[Right::Fire, Right::AttackPlayer];
        const JETTISON_FIRE_ATTACK: &[Right] = &[Right::Jettison, Right::Fire, Right::AttackPlayer];

        let base = |kind: &'static str, scopes: &'static [&'static str], resource: StepResource| StepSpec {
            kind,
            action: kind,
            scopes,
            rights: NONE,
            resource,
            background: false,
            repeats: false,
            indoors: false,
            goes_far: false,
        };

        match self {
            Step::Flight(FlightTo::Outside { .. }) => {
                StepSpec { indoors: true, ..base("flight", OBS_NAV_SHIP, HullMotion) }
            }
            Step::Flight(FlightTo::Dock { take: true, .. }) => base("flight", OBS_NAV_CARGO_SHIP, HullMotion),
            Step::Flight(FlightTo::Home { .. }) => {
                StepSpec { rights: LEAVE_SYS, goes_far: true, ..base("flight", OBS_NAV_SHIP, HullMotion) }
            }
            Step::Flight(_) => base("flight", OBS_NAV_SHIP, HullMotion),
            Step::Wait { power_off, .. } => {
                StepSpec { background: true, ..base("wait", if *power_off { OBS_SHIP } else { OBS }, HullMotion) }
            }
            Step::Use { .. } => StepSpec { background: true, ..base("use", OBS_SHIP, ShipSystem) },
            Step::CreateCrown { .. } => StepSpec { background: true, ..base("create_crown", OBS_CHAR, ShipSystem) },
            Step::CrownShell { .. } => StepSpec { background: true, ..base("crown_shell", OBS_CHAR, ShipSystem) },
            Step::Refuel { .. } => StepSpec { background: true, ..base("refuel", OBS_SHIP, ShipSystem) },
            Step::Undock {} => base("undock", OBS_NAV, HullMotion),
            Step::BoardShip { .. } => StepSpec { rights: OTHER_SHIPS, ..base("board_ship", OBS_NAV_SHIP, HullMotion) },
            Step::SetAssemblyPower { .. } => {
                StepSpec { rights: OTHER_SHIPS, ..base("set_assembly_power", OBS_SHIP, ShipSystem) }
            }
            Step::SetAssemblyModuleOnline { .. } => {
                StepSpec { rights: OTHER_SHIPS, ..base("set_assembly_module_online", OBS_SHIP, ShipSystem) }
            }
            Step::Install { .. } => base("install", OBS_SHIP, ShipSystem),
            Step::InstallExterior { .. } => base("install_exterior", OBS_SHIP, ShipSystem),
            Step::MoveModule { .. } => base("move_module", OBS_SHIP, ShipSystem),
            Step::DeliverSection { .. } => base("deliver_section", OBS_SHIP, ShipSystem),
            Step::DetachSection { .. } => {
                StepSpec { rights: OTHER_SHIPS, ..base("detach_section", OBS_SHIP, HullMotion) }
            }
            Step::LinkModules { .. } => base("link_modules", OBS_SHIP, ShipSystem),
            Step::UnlinkModules { .. } => base("unlink_modules", OBS_SHIP, ShipSystem),
            Step::MoveCargo { .. } => {
                StepSpec { rights: JETTISON, ..base("move_cargo", OBS_CARGO, CargoTransfer) }
            }
            Step::MergeSection { .. } => {
                StepSpec { rights: OTHER_SHIPS, ..base("merge_section", OBS_SHIP, HullMotion) }
            }
            Step::Uninstall { merged: true, .. } => base("uninstall", OBS_CARGO_SHIP, ShipSystem),
            Step::Uninstall { .. } => base("uninstall", OBS_SHIP, ShipSystem),
            Step::SetModuleOnline { .. } => base("set_module_online", OBS_SHIP, ShipSystem),
            Step::LoadCharge { .. } => base("load_charge", OBS_SHIP, ShipSystem),
            Step::RenameShip { .. } => base("rename_ship", OBS_SHIP, ShipSystem),
            Step::Respawn { .. } => {
                StepSpec { rights: LEAVE_SYS, goes_far: true, ..base("respawn", OBS_SHIP_CHAR, HullMotion) }
            }
            // An escape leaves ShipSystem to a ship that its shield holds still.
            Step::Shield { .. } => StepSpec { rights: SHIELD, ..base("shield", OBS_SHIP, ShipSystem) },
            Step::Craft { fit: true, .. } => {
                StepSpec { background: true, ..base("craft", OBS_NAV_CARGO_IND_SHIP, HullMotion) }
            }
            Step::Craft { .. } => StepSpec { background: true, ..base("craft", OBS_NAV_CARGO_IND, HullMotion) },
            Step::FinishOrders { jettison_uncollectable: true, .. } => StepSpec {
                rights: JETTISON,
                background: true,
                ..base("finish_orders", OBS_NAV_CARGO_IND, HullMotion)
            },
            Step::FinishOrders { .. } => {
                StepSpec { background: true, ..base("finish_orders", OBS_NAV_CARGO_IND, HullMotion) }
            }
            Step::Cast { .. } => StepSpec { goes_far: true, ..base("cast", OBS_NAV_SHIP, CastSlot) },
            Step::LaidCast { .. } => {
                StepSpec { rights: LEAVE_SYS, goes_far: true, ..base("laid_cast", OBS_NAV_SHIP, CastSlot) }
            }
            Step::DuoCast { .. } => {
                StepSpec { goes_far: true, ..base("duo_cast", OBS_NAV_SHIP, CastSlot) }
            }
            Step::WaitPeer { .. } => base("wait_peer", OBS, HullMotion),
            Step::StaticCast { .. } => {
                StepSpec { rights: LEAVE_SYS, goes_far: true, ..base("static_cast", OBS_NAV_SHIP, CastSlot) }
            }
            Step::Jump { .. } => {
                StepSpec { rights: LEAVE_SYS, goes_far: true, ..base("jump", OBS_NAV_SHIP, HullMotion) }
            }
            Step::ScoutSystem { refuel: Some(true), .. } => base("scout_system", OBS_SHIP, HullMotion),
            Step::ScoutSystem { .. } => base("scout_system", OBS, HullMotion),
            Step::ScanAround { .. } => base("scan_around", OBS_SHIP, HullMotion),
            Step::Look { .. } => base("look", OBS, ShipSystem),
            Step::CastQuote { .. } => base("cast_quote", OBS, ShipSystem),
            Step::Inspect { .. } => StepSpec { background: true, ..base("inspect", OBS, ShipSystem) },
            Step::Backtrack { .. } => base("backtrack", OBS_NAV, HullMotion),
            Step::CrecheExit { outfit: Some(false), .. } => {
                StepSpec { indoors: true, ..base("creche_exit", OBS_NAV_SHIP, HullMotion) }
            }
            Step::CrecheExit { .. } => {
                StepSpec { indoors: true, ..base("creche_exit", OBS_NAV_CARGO_SHIP, HullMotion) }
            }
            Step::CrecheBay {} => {
                StepSpec { indoors: true, ..base("creche_bay", OBS_NAV_SHIP, HullMotion) }
            }
            Step::Recharge { .. } => StepSpec { background: true, ..base("recharge", OBS, HullMotion) },
            Step::TakeNearby { .. } => base("take_nearby", OBS_NAV_CARGO_SHIP, CargoTransfer),
            Step::LootNearby { .. } => {
                StepSpec { rights: JETTISON, ..base("loot_nearby", OBS_NAV_CARGO_SHIP, CargoTransfer) }
            }
            Step::CanPut { .. } => {
                StepSpec { rights: JETTISON, ..base("can_put", OBS_CARGO, CargoTransfer) }
            }
            Step::CanTake { .. } => base("can_take", OBS_CARGO, CargoTransfer),
            Step::Acquire { loot, .. } => {
                let rights = if *loot == Some(true) { JETTISON } else { NONE };
                StepSpec { rights, ..base("acquire", OBS_NAV_CARGO_IND_SHIP, HullMotion) }
            }
            Step::Harvest { drop: Some(true), .. } => {
                StepSpec { rights: JETTISON, ..base("harvest", OBS_NAV_CARGO_IND_SHIP, HullMotion) }
            }
            Step::Harvest { .. } => base("harvest", OBS_NAV_CARGO_IND_SHIP, HullMotion),
            Step::Extract { .. } => {
                StepSpec { goes_far: true, ..base("extract", OBS_NAV_CARGO_IND_SHIP, HullMotion) }
            }
            Step::WreckRound { repeat, clear, .. } => {
                let (scopes, rights) = if clear.is_some() {
                    (OBS_NAV_CARGO_SHIP_COMBAT, JETTISON_FIRE)
                } else {
                    (OBS_NAV_CARGO_SHIP, JETTISON)
                };
                StepSpec {
                    rights,
                    repeats: *repeat == Some(true),
                    goes_far: true,
                    ..base("wreck_round", scopes, HullMotion)
                }
            }
            Step::KiteDrill { pilot, hunt_players, ship, unarmed, spar, loot_kills, between_wrecks, .. } => {
                let loot = *loot_kills == Some(true) || *between_wrecks == Some(true);
                let (action, scopes, rights) = if pilot.is_some() || *hunt_players == Some(true) {
                    let s = if loot { OBS_NAV_CARGO_SHIP_COMBAT } else { OBS_NAV_SHIP_COMBAT };
                    let r = if loot { JETTISON_FIRE_ATTACK } else { FIRE_ATTACK };
                    ("attack_player", s, r)
                } else if ship.is_some() && *unarmed == Some(true) {
                    ("kite_drill", OBS_NAV_SHIP, NONE)
                } else if spar.is_some() {
                    let s = if loot { OBS_NAV_CARGO_SHIP_COMBAT } else { OBS_NAV_SHIP_COMBAT };
                    let r = if loot { JETTISON_FIRE_SPAR } else { FIRE_SPAR };
                    ("kite_drill", s, r)
                } else {
                    let s = if loot { OBS_NAV_CARGO_SHIP_COMBAT } else { OBS_NAV_SHIP_COMBAT };
                    let r = if loot { JETTISON_FIRE } else { FIRE };
                    ("kite_drill", s, r)
                };
                StepSpec { action, rights, ..base("kite_drill", scopes, HullMotion) }
            }
            Step::Weave { .. } => StepSpec { rights: SPAR, ..base("weave", OBS_NAV_SHIP, HullMotion) },
            Step::CutShip { .. } => {
                StepSpec { rights: OTHER_SHIPS, ..base("cut_ship", OBS_NAV_SHIP_COMBAT, HullMotion) }
            }
            Step::LeapBursts { .. } => base("leap_bursts", OBS_NAV_SHIP, HullMotion),
            // Raw calls can do anything; the strict lint refuses them altogether.
            Step::Call { .. } => base("call", OBS, HullMotion),
        }
    }

    /// Returns the Ghost Protocol scopes required to execute this step, including dynamic catalog
    /// lookup for `Step::Call`.
    pub fn required_scopes(&self) -> Vec<&'static str> {
        if let Step::Call { command, .. } = self {
            return match scope_of(command) {
                Some("observe") => vec!["observe"],
                scope => vec!["observe", scope.unwrap_or(UNKNOWN_SCOPE)],
            };
        }
        self.spec().scopes.to_vec()
    }

    /// Exclusive ship-local resource slot claimed when this step is delegated to the runner.
    pub fn resource(&self) -> StepResource {
        self.spec().resource
    }

    /// Whether the ship is inside a structure during the whole step.
    pub fn is_indoors(&self) -> bool {
        self.spec().indoors
    }

    /// Whether a mission of nothing but such steps leaves the ship to the others.
    pub fn is_background(&self) -> bool {
        self.spec().background
    }

    /// Whether this step comes back until its mission is taken off the daemon's stack.
    pub fn repeats(&self) -> bool {
        self.spec().repeats
    }

    /// The rest of a round that has to end early: only its way home, if it has one.
    pub fn way_home(&self) -> Option<Step> {
        let mut home = self.clone();
        let Step::WreckRound { lookouts, return_to: Some(_), nearby_m, clear, .. } = &mut home else { return None };
        (*lookouts, *nearby_m, *clear) = (Some(Vec::new()), Some(0.0), None);
        Some(home)
    }

    /// Whether this step ends far from where it begins.
    pub fn goes_far(&self) -> bool {
        self.spec().goes_far
    }

    /// Whether this step can end in another system.
    pub fn leaves_system(&self) -> bool {
        self.spec().rights.contains(&Right::LeaveSystem)
    }

    /// Returns the solar system asserted for this step (a `Flight` to a point, an object or outside, or a `Cast`), if any.
    pub fn expected_system(&self) -> Option<&str> {
        match self {
            Step::Flight(
                FlightTo::Point { system, .. } | FlightTo::Object { system, .. } | FlightTo::Outside { system, .. },
            )
            | Step::Cast { system, .. } => system.as_deref(),
            _ => None,
        }
    }

    /// Returns a copy of this step with `default_system` filled in when this is a step of
    /// [`Self::expected_system`] without its own `system`.
    pub fn with_default_system(&self, default_system: &str) -> Step {
        let mut out = self.clone();
        match &mut out {
            Step::Flight(
                FlightTo::Point { system, .. } | FlightTo::Object { system, .. } | FlightTo::Outside { system, .. },
            )
            | Step::Cast { system, .. }
                if system.is_none() =>
            {
                *system = Some(default_system.to_owned());
            }
            _ => {}
        }
        out
    }

    /// What somebody who flies the ship for its owner needs for this step besides leave to fly.
    pub fn rights(&self) -> &'static [Right] {
        self.spec().rights
    }

    /// Optional `group_fire` death-chance ceiling carried by this step (0.0..=1.0).
    pub fn max_death_chance(&self) -> Option<f64> {
        match self {
            Step::KiteDrill { max_death_chance: Some(v), .. }
                if v.is_finite() && (0.0..=crate::group_fire::MAX_ORDER_DEATH_CHANCE).contains(v) =>
            {
                Some(*v)
            }
            _ => None,
        }
    }

    /// How far the targets of a `kite_drill` may be: its `max_range_m`, or the weapon's default reach
    /// (12 km for Cutting Laser, 43 km for Railgun). `None` for a named ship.
    pub fn drill_reach_m(&self) -> Option<f64> {
        match self {
            Step::KiteDrill { ship: None, weapon, max_range_m, .. } => {
                Some(max_range_m.unwrap_or_else(|| crate::run_options::default_drill_reach_m(weapon.as_deref())))
            }
            _ => None,
        }
    }

    /// Whether this step is an armed `kite_drill` (NPC or player attack).
    pub fn is_attack_drill(&self) -> bool {
        matches!(self, Step::KiteDrill { ship: None, .. })
    }

    /// The explicit player `pilot_id` targeted by a `kite_drill`, if any.
    pub fn drill_pilot(&self) -> Option<u64> {
        match self {
            Step::KiteDrill { pilot: Some(id), .. } => Some(*id),
            _ => None,
        }
    }

    /// Preferred standoff distance (m) for a `travel` to a ship right before a `kite_drill`.
    /// Uses the `moves` strategy's `keep` / `close to` distance when given (or midpoint above a
    /// `distance < X: leave` floor), otherwise the midpoint of `min_range_m` / `hop_trigger_m` and
    /// `max_range_m`, or `None` when the drill names neither.
    pub fn drill_standoff_m(&self) -> Option<f64> {
        let reach_m = self.drill_reach_m()?;
        let Step::KiteDrill {
            ship: None,
            min_range_m,
            hop_trigger_m,
            leap_backoff,
            moves,
            ..
        } = self
        else {
            return None;
        };
        let cap = (reach_m - 500.0).max(0.0).min(reach_m);
        let floor = 3_000.0_f64.min(cap);
        if let Some(lines) = moves.as_deref()
            && !lines.is_empty()
            && let Ok(strategy) = crate::helm::drill_strategy(lines)
        {
            use ghost_world::strategy::{Ask, Base, Go, Length, Reading, Than};
            let resolve = |len: Length| match len.from {
                Base::Zero => Some(len.plus),
                Base::MyReach => Some(reach_m + len.plus),
                Base::TheirReach => None,
            };
            let extract = |go: Go| match go {
                Go::Keep(len) | Go::Close(len) => resolve(len),
                _ => None,
            };
            let leave_floor = strategy
                .rules
                .iter()
                .filter(|r| matches!(r.order.go, Go::Leave))
                .flat_map(|r| &r.when)
                .filter(|t| !t.not)
                .filter_map(|t| match t.ask {
                    Ask::Is(Reading::Distance, Than::Less | Than::LessOrEqual, len) => resolve(len),
                    _ => None,
                })
                .fold(0.0_f64, f64::max);
            let preferred = strategy
                .rules
                .iter()
                .filter(|r| r.when.is_empty())
                .find_map(|r| extract(r.order.go))
                .or_else(|| strategy.rules.iter().find_map(|r| extract(r.order.go)));
            if let Some(dist) = preferred
                && dist.is_finite()
                && dist > 0.0
            {
                let safe = if leave_floor > 0.0 && leave_floor < cap && dist <= leave_floor {
                    (leave_floor + cap) / 2.0
                } else {
                    dist
                };
                return Some(safe.clamp(floor, cap));
            }
            if leave_floor > 0.0 && leave_floor < cap {
                return Some(((leave_floor + cap) / 2.0).clamp(floor, cap));
            }
        }
        if *leap_backoff != Some(false)
            && let Some(min_m) = min_range_m.or(*hop_trigger_m)
            && min_m.is_finite()
            && min_m > 0.0
        {
            return Some(((min_m + reach_m) / 2.0).clamp(min_m.min(cap), cap));
        }
        None
    }

    /// The action name this step requires in the mission header's `allow.actions`. A `kite_drill` targeting a player
    /// (`pilot`) counts as `attack_player` so ordinary `kite_drill` permission does not cover it.
    pub fn action(&self) -> &'static str {
        self.spec().action
    }

    /// Refuses a `kite_drill` that names a ship without `unarmed: true`, or alongside fields that conflict with it.
    pub fn validate_kite_drill_ship(&self) -> Result<()> {
        let Step::KiteDrill { ship: Some(name), unarmed, types, pilot, spar, loot_kills, kills_wanted, target_ball_id, .. } = self else {
            return Ok(());
        };
        if name.trim().is_empty() {
            bail!("kite_drill ship must not be empty");
        }
        if *unarmed != Some(true) {
            bail!("kite_drill with ship requires unarmed: true");
        }
        if pilot.is_some() {
            bail!("kite_drill cannot set both ship and pilot");
        }
        if !types.is_empty() {
            bail!("kite_drill cannot set both ship and types");
        }
        if spar.is_some() {
            bail!("kite_drill cannot set both ship and spar");
        }
        if *loot_kills == Some(true) {
            bail!("kite_drill with ship cannot set loot_kills");
        }
        if !kills_wanted.is_empty() {
            bail!("kite_drill with ship cannot set kills_wanted");
        }
        if target_ball_id.is_some() {
            bail!("kite_drill cannot set both ship and target_ball_id");
        }
        Ok(())
    }

    /// Validates `can_put` and `can_take` parameters at parse time.
    pub fn validate_can(&self) -> Result<()> {
        match self {
            Step::CanPut { items, clear_m, .. } => {
                if items.is_empty() {
                    bail!("can_put requires at least one item");
                }
                if let Some(m) = clear_m
                    && (!m.is_finite() || *m < 0.0)
                {
                    bail!("can_put clear_m must be finite and >= 0");
                }
                for (name, amount) in items {
                    if name.trim().is_empty() {
                        bail!("can_put item name must not be empty");
                    }
                    if let CanAmount::Quantity(q) = amount
                        && (!q.is_finite() || *q <= 0.0)
                    {
                        bail!("can_put quantity for \"{name}\" must be finite and above 0");
                    }
                }
                Ok(())
            }
            Step::CanTake { ball_id } => {
                if let Some(ball_id) = ball_id {
                    let parsed: u64 = ball_id
                        .trim()
                        .parse()
                        .with_context(|| format!("can_take ball_id \"{ball_id}\" must be a positive integer"))?;
                    if parsed == 0 {
                        bail!("can_take ball_id must be positive");
                    }
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// Refuses a `flight` to `dock` that names only one of `ship_port` and `target_port`.
    pub fn validate_dock_ports(&self) -> Result<()> {
        if let Step::Flight(FlightTo::Dock {
            ship_port,
            target_port,
            ..
        }) = self
            && ship_port.is_some() != target_port.is_some()
        {
            bail!(
                "flight to dock must specify both ship_port and target_port ([section_id, connector_id]), or neither"
            );
        }
        Ok(())
    }

    pub fn kind(&self) -> &'static str {
        self.spec().kind
    }

    /// The kind as people see it in the log, with the place that a flight goes to.
    pub fn label(&self) -> &'static str {
        match self {
            Step::Flight(FlightTo::Point { .. }) => "flight to point",
            Step::Flight(FlightTo::Object { .. }) => "flight to object",
            Step::Flight(FlightTo::Shade { .. }) => "flight to shade",
            Step::Flight(FlightTo::Outside { .. }) => "flight to outside",
            Step::Flight(FlightTo::Dock { .. }) => "flight to dock",
            Step::Flight(FlightTo::Home { .. }) => "flight to home",
            other => other.kind(),
        }
    }
}

/// What a mission does beyond flying the ship within its system and working its modules. Whoever lets somebody else fly
/// the ship grants each of these by its name, or keeps it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Right {
    LeaveSystem,
    /// To board another ship, and to switch its power or its modules.
    OtherShips,
    /// To throw goods out of the hold.
    Jettison,
    /// To fire at ships.
    Fire,
    /// To fire at one player's ship, or to let one fire at this ship, one slug at a time as the other side agrees.
    Spar,
    /// To attack one player's ship named by character number in `kite_drill`.
    AttackPlayer,
    /// To raise and lower the Displacement Shield.
    Shield,
}

impl Right {
    pub const ALL: [Self; 7] = [
        Self::LeaveSystem,
        Self::OtherShips,
        Self::Jettison,
        Self::Fire,
        Self::Spar,
        Self::AttackPlayer,
        Self::Shield,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::LeaveSystem => "leave-system",
            Self::OtherShips => "other-ships",
            Self::Jettison => "jettison",
            Self::Fire => "fire",
            Self::Spar => "spar",
            Self::AttackPlayer => "attack-player",
            Self::Shield => "shield",
        }
    }

    /// All that a mission of these steps needs.
    pub fn needed_by(steps: &[MissionStep]) -> Vec<Self> {
        Self::ALL.into_iter().filter(|right| steps.iter().any(|step| step.step.rights().contains(right))).collect()
    }
}

impl fmt::Display for Right {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Right {
    type Err = anyhow::Error;

    fn from_str(name: &str) -> Result<Self> {
        let right = Self::ALL.into_iter().find(|right| right.as_str() == name);
        right.with_context(|| format!("there is no \"{name}\", only {}", Self::ALL.map(Self::as_str).join(", ")))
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

const RISK_KEYS: &[&str] =
    &["parked_ok", "accept_risk", "expected_external_k", "star_distance_m", "star_distance_km"];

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
                step.validate_kite_drill_ship().map_err(de::Error::custom)?;
                step.validate_can().map_err(de::Error::custom)?;
                step.validate_dock_ports().map_err(de::Error::custom)?;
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
        kind: "flight",
        executable: true,
        fields: "to, and by it: point: point [x,y,z], system?, gap?, leap?, economy?, cast?, cast_cost_s? | \
            object: target ({type|category|ball_id}), system?, gap? or until?, shade?, leap?, economy?, cast?, cast_cost_s? | \
            shade: radius?, clearance? | outside: system?, gap? | dock: target, take?, stay?, connect?, ship_port?, target_port? | \
            home: system_id? | system_name?, point?, refuel?, shade?",
        summary: "Fly the ship to a place, with the way, the Leaps and the stops in shade planned. `point`: a coordinate, round walls near \
            it. `object`: a target, or the shade behind it (shade: true); until: loot, take or hand_over ends the flight where the ship \
            can do that, in place of a gap. For `point` and `object` in the same system, compares engines/Leap \
            against a cast (time, heat, fuel, cast gear) and casts when that arrives sooner and is safe, landing beside the target if needed \
            and flying the last stretch to `gap`; refuses at once naming missing cast gear or fuel when beyond engine range. `cast: false` \
            keeps the flight on engines/Leap, and `cast_cost_s` adds a time price (seconds) to casting in the comparison. `shade`: if sunlit, the nearest shade within `radius` (2,000 km), \
            `clearance` (60 m) behind a body or where the atlas knows one, and on to the next when there is no way or no shade. \
            `outside`: out of an enclosing structure on the engines. `dock`: dock at a station or assembly; take: true empties its hold \
            into the cargo; undocks afterward unless stay: true; connect: true docks only at a connector, which merge_section needs; \
            ship_port and target_port ([section_id, connector_id] from list_dock_ports, both or neither) pin that exact pair and refuse \
            with the ready ports if it is not ready. \
            `home`: cast and jump gate by gate to the home of the overlay's [fuel] table or the one named here, then come to rest in \
            shade; ends as done at once when already at home. leap: true requires a Leap and refuses in shade if none is ready; \
            economy: how much fuel and charge count against time in the choice between a Leap and the engines, from 0 (only time) to 1 \
            (only fuel and charge), by default a third",
    },
    StepDoc {
        kind: "wait",
        executable: true,
        fields: "seconds, reason, until, power_off",
        summary: "Hold position for at most seconds while stating what it waits for (reason) and how to tell it is over (until). \
            power_off: true has the daemon keep the ship's main power off meanwhile, until the ship is needed",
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
        fields: "type?, radius?, at?, room?, keep?, drop?",
        summary: "Fly within reach of the containers and wrecks within `radius`, 30 km by default, and of what dead raiders left there, the nearest first, and loot them. With `at`, [x, y, z] in m, only the wreck or spawn container nearest to that place, or the nearest thing of `type`, within `radius` of it, 1 km by default",
    },
    StepDoc {
        kind: "can_put",
        executable: true,
        fields: "items, require_friend?, clear_m?",
        summary: "Put exact item quantities (or \"all\") into one jettison can at rest with no non-friend ships within clear_m (100 km default; 0 disables) and a friendly ship within 2.5 km (unless require_friend is false)",
    },
    StepDoc {
        kind: "can_take",
        executable: true,
        fields: "ball_id",
        summary: "Loot all goods from a jettisoned Cargo Container identified by `ball_id` and wait for them to appear in cargo",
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
        fields: "target ({assembly} | {ship_item_id} | {type}), allow_no_hatch?",
        summary: "Resolve an empty Assembly/ship by name or ship_item_id, approach within boarding range, and board it (refuses leaving a ship without a linked Hatch unless allow_no_hatch is true)",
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
        fields: "type?, from_module?, section_id?, delivered?, spot?",
        summary: "Fit an interior module from cargo or directly from a finished printer/assembler job (via negative module_id) onto an optional section, the last delivered section (delivered:true), or an exact listed fit spot",
    },
    StepDoc {
        kind: "install_exterior",
        executable: true,
        fields: "type, facing?, section_id?, delivered?, spot?",
        summary: "Fit an exterior module from cargo by type name on an optional section_id, the last delivered section (delivered:true), hull facing, or exact listed fit spot",
    },
    StepDoc {
        kind: "move_module",
        executable: true,
        fields: "module, section_id?, spot?",
        summary: "Move a fitted interior module to another section or exact listed fit spot",
    },
    StepDoc {
        kind: "deliver_section",
        executable: true,
        fields: "module, section_id?, connector_id?, item_connector?, rotation?",
        summary: "Deliver a completed Section from a builder onto a free ship port and wait for list_sections confirmation",
    },
    StepDoc {
        kind: "detach_section",
        executable: true,
        fields: "section_id?, module_id?, connector_id?, merged?, confirm?, expected_sections_leaving?, expected_section_ids?, allow_groups_lost?, allow_links_cut?",
        summary: "Dry-run a section detach (confirm:false, default) and log what would leave, or verify dry-run guards and detach with confirm:true logging the new ship; merged:true cuts off exactly what the last merge_section brought",
    },
    StepDoc {
        kind: "create_crown",
        executable: true,
        fields: "memory_ids?",
        summary: "Run create_crown once (default Weave pick or up to 6 memory_ids) and log the crown_item_id and woven memories or exact refusal",
    },
    StepDoc {
        kind: "crown_shell",
        executable: true,
        fields: "module?, item_id?, crown_id?",
        summary: "Run crown_shell once on an uncrowned Shell in the ship's Nest with a Crown from cargo and log the Nest state or exact refusal",
    },
    StepDoc {
        kind: "link_modules",
        executable: true,
        fields: "source, target, swap_off?",
        summary: "Link two fitted modules (optionally swapping off an existing link on a full target)",
    },
    StepDoc {
        kind: "unlink_modules",
        executable: true,
        fields: "source, target",
        summary: "Unlink two linked fitted modules",
    },
    StepDoc {
        kind: "move_cargo",
        executable: true,
        fields: "type?, item_id?, container_id?, container?, quantity?, merged?",
        summary: "Move a cargo stack (or partial quantity) into a target container on the ship; merged:true moves goods from the last merge_section's holds into the ship's own holds",
    },
    StepDoc {
        kind: "merge_section",
        executable: true,
        fields: "ball_id?, max_exterior?, allow_overloaded?",
        summary: "Inspect get_merge_preview for exterior limit and load safety, then merge the docked Section or Assembly",
    },
    StepDoc {
        kind: "uninstall",
        executable: true,
        fields: "type?, module_id?, merged?",
        summary: "Uninstall a fitted module back to cargo by type name or module_id; merged:true only from the Sections that the last merge_section brought",
    },
    StepDoc {
        kind: "set_module_online",
        executable: true,
        fields: "module (type name or {type}), online?",
        summary: "Bring a fitted module online or offline by type name",
    },
    StepDoc {
        kind: "load_charge",
        executable: true,
        fields: "module, charge?, charges?, only_empty?",
        summary: "Load a charge (such as a mining lens) into matching fitted modules",
    },
    StepDoc {
        kind: "rename_ship",
        executable: true,
        fields: "name",
        summary: "Give the ship another name, of at most 20 characters, which others find in `list_ships`",
    },
    StepDoc {
        kind: "respawn",
        executable: true,
        fields: "at, system?, modules?, cargo?, timeout_s?",
        summary: "Destroy the ship only if modules and cargo match what may be lost, then wake on a new ship at the named respawn place",
    },
    StepDoc {
        kind: "shield",
        executable: true,
        fields: "up (true or false), beside_parked?",
        summary: "Raise the Displacement Shield, or lower it once nobody around could harm the ship, and go on when the ship shows it",
    },
    StepDoc {
        kind: "call",
        executable: true,
        fields: "command, arguments?, shield_drop_ok?",
        summary: "Run a raw catalog command (requires --allow-raw-call; rejected by lint --strict)",
    },
    StepDoc {
        kind: "craft",
        executable: true,
        fields: "module (type name or {type}) | module_id, recipe_id, runs?, keep?, fit?, leave?",
        summary: "Run an industry job on a module resolved by type, wait, collect output, and with fit put it into the ship; with leave finish as soon as all requested runs are running. It takes nothing of the materials that keep names",
    },
    StepDoc {
        kind: "finish_orders",
        executable: true,
        fields: "among_players?, jettison_uncollectable?",
        summary: "Wait for running industry jobs to finish and collect ready outputs (optionally jettisoning uncollectable oversized outputs)",
    },
    StepDoc {
        kind: "cast",
        executable: true,
        fields: "gate_to | point | target_id, system?, refuel?, along?",
        summary: "Quote, certify with ghost-world safety_filter, plot, commit, and land a cast",
    },
    StepDoc {
        kind: "laid_cast",
        executable: true,
        fields: "system | point, size_ls?, along?, beside_parked?, one_way?, min_chance?",
        summary: "Lay 3 Cast Torches from the hold round the ship and cast to another system or a point",
    },
    StepDoc {
        kind: "duo_cast",
        executable: true,
        fields: "role (carry or ride), partner, gate_to | point | target_id, refuel?, gap_m?, wait_s?",
        summary: "Close up into carry range with a partner, verify shield is down and carry weight is in plot, carry to the destination, and cast after if left behind",
    },
    StepDoc {
        kind: "wait_peer",
        executable: true,
        fields: "peer, mission?, fail_on_peer_error?, within_m?, at_rest?, system?, timeout_s?",
        summary: "Wait for a peer ship event over gmind comms (mission done or failed, at rest, within distance, or in solar system) with a timeout",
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
        fields: "gate_to | target",
        summary: "Jump through a stargate, after a cast to it when `gate_to` names one more than 500 km away",
    },
    StepDoc {
        kind: "scout_system",
        executable: true,
        fields: "expect_system?, refuel?",
        summary: "Survey system map, cast targets, sites, overview, and ships with optional refuel",
    },
    StepDoc {
        kind: "scan_around",
        executable: true,
        fields: "scanner_id?, point?, direction?, angle_deg?",
        summary: "Sweep 10 overlapping 45-degree directional scans covering the full sphere (or 1 aimed cone when point or direction is given) and record every player ship seen with name, owner, distance, and direction",
    },
    StepDoc {
        kind: "look",
        executable: true,
        fields: "range_m?",
        summary: "List nearby objects up to range_m (default/max 500 km) with distances without moving the ship",
    },
    StepDoc {
        kind: "inspect",
        executable: true,
        fields: "command, arguments?",
        summary: "Run a read-only observe command (such as list_exterior_spots or get_merge_preview) and log its answer over comms NEWS",
    },
    StepDoc {
        kind: "cast_quote",
        executable: true,
        fields: "system?, point?, target_id?, lanterns?",
        summary: "Read-only get_cast_quote check without casting or laying a torch; logs quote or refusal",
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
        fields: "outfit?, require_leap?, take_all?, collect?, may_drop?, refuel?",
        summary: "Outfit from Keeper Assemblies and containers (all reachable with take_all: true, or until collect: {name: count | \"all\"} is met or a game limit is hit, dropping only types in may_drop), fit Leap(s) and boosters, refuel (unless refuel: false), and fly out (or leave under sublight if no Leap is found unless require_leap: true)",
    },
    StepDoc {
        kind: "creche_bay",
        executable: true,
        fields: "",
        summary: "Power on, undock if needed, and fly from the creche respawn pocket along the known way in until a Keeper Assembly is in sight, then stop there without docking or leaving",
    },
    StepDoc {
        kind: "acquire",
        executable: true,
        fields: "item, count?, fit?, loot?, room?, max_rounds?",
        summary: "Dynamically mine, refine, print, and optionally fit a named item from the hold and reachable rocks.",
    },
    StepDoc {
        kind: "harvest",
        executable: true,
        fields: "kind, stock?, yields?, target?, max_cuts?, cut_s?, max_rock_s?, min_pieces_per_min?, min_fuel_kg?, search_range_m?, require_clear_exit?, light_early?, pickup_beat?, stand_m?, drop?",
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
        fields: "lookouts?, return_to?, room?, keep?, drop?, standoff_m?, refuel?, fuel_floor_kg?, min_fd_per_min?, cast_over_m?, nearby_m?, scanner_id?, repeat?, clear?, avoid_zones?",
        summary: "Go through the lookouts, or without them to the known wreck fields with the most wrecks a minute (honouring avoid_zones), skip stops with listed ferals unless clear clears a survivable pack first, loot the wrecks, and return, once or for as long as the daemon has it on its stack",
    },
    StepDoc {
        kind: "kite_drill",
        executable: true,
        fields: "weapon?, types?, ship?, frail_only?, target_ball_id?, max_shots?, max_kills?, kills_wanted?, loot_kills?, room?, min_range_m?, max_range_m?, move_up_m?, hop_trigger_m?, watch_s?, leap_backoff?, slug_speed_mps?, abort_other_m?, break_on_lock?, follow_lead?, alternate_follow_lead?, launch_s?, alternate_launch_s?, unarmed?, max_ship_mps?, cross_mps?, moves?, offline_after?, pilot?, hunt_players?, min_hours?, hunt?, lookouts?, pack?, repeat?, between_wrecks?, opportunistic?, max_death_chance?, spar?",
        summary: "ROE-gated NPC kiting drill with Leap pulses, a move up to a listed target out of reach, lead ballistics, and player-free line checks, an ordered attack on one player (where odds and lists advise), a dynamic hunt loop across grid or lookouts picking the fairest target by duel odds and looting kills, an unarmed circle round one empty resting ship, or a spar against one player's ship, slug by slug as its pilot agrees over gmind comms",
    },
    StepDoc {
        kind: "weave",
        executable: true,
        fields: "spar, consent_s?, watch_s?, weave_deg?, slug_speed_mps?",
        summary: "The target's side of a spar: agree to one slug at a time from the ship of the pilot who asks over gmind comms, fly across their line of sight on legs that change sides by chance, and tell the hull and injuries after each slug",
    },
    StepDoc {
        kind: "cut_ship",
        executable: true,
        fields: "target, until, weapons?, least_hull?, allow_piloted?, allow_friend?",
        summary: "Lock a target ship, aim at it, and hold beam weapons until the first new piece appears or the target is destroyed (stopping at least_hull if set, releasing the trigger on every exit path). Needs the other-ships right over relays; refuses piloted or overlay-friend targets unless allow_piloted or allow_friend is true",
    },
    StepDoc {
        kind: "leap_bursts",
        executable: true,
        fields: "bursts_s?, repeats?, throttles?, clear_m?",
        summary: "Short Leaps from rest at each throttle, the nose turning, with the times of the orders and the flight input read as often as the game allows, to measure how short a Leap can be",
    },
];

/// Returns a JSON Schema (Draft 2020-12) of a mission in JSON, with which an editor can check and complete one. It comes
/// from the types that read the mission, so it has every kind of step and every field that they take.
pub fn mission_json_schema() -> Value {
    let mut schema = json!(schema_for!(Mission));
    schema["title"] = json!("gmind mission");
    schema["description"] = json!("Portable EVE Frontier Ghost Protocol mission");
    schema["properties"]["steps"]["minItems"] = json!(1);
    schema["required"] = json!(["steps"]);
    // What a step of any kind can have besides its own fields.
    let mut common = json!(schema_for!(RiskOverrides))["properties"].take();
    common["note"] = json!({"type": ["string", "null"]});
    // An editor completes a flight by its `to`, so each place to fly to stands as a step of its own.
    if let Some(steps) = schema["$defs"]["Step"]["oneOf"].as_array_mut()
        && let Some(at) = steps.iter().position(|step| step["properties"]["do"]["const"] == "flight")
    {
        let mut flight = steps.remove(at);
        for mut place in flight["oneOf"].as_array_mut().map(std::mem::take).unwrap_or_default() {
            place["properties"]["do"] = json!({"type": "string", "const": "flight"});
            place["required"].as_array_mut().into_iter().for_each(|required| required.insert(0, json!("do")));
            steps.push(place);
        }
    }
    for kind in schema["$defs"]["Step"]["oneOf"].as_array_mut().into_iter().flatten() {
        // The places of a flight have descriptions of their own.
        if let Some(doc) = STEP_DOCS.iter().find(|doc| kind["properties"]["do"]["const"] == doc.kind && doc.kind != "flight") {
            kind["description"] = json!(doc.summary);
        }
        for (name, field) in common.as_object().into_iter().flatten() {
            kind["properties"][name] = field.clone();
        }
    }
    schema
}

/// Refuses a mission that never ends, where nothing would fly it more than once.
pub fn refuse_repeating(steps: &[MissionStep]) -> Result<()> {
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
pub fn refuse_old_field(kind: &str, field: &str) -> Result<()> {
    let now = match (kind, field) {
        ("flight", "expect" | "fallback") => {
            "it looks for nothing on arrival, so name what should be there as its `target`, without which the step fails"
        }
        ("cast", "exit_candidates") => {
            "it goes to the one place that `gate_to`, `point` or `target_id` names, and to a `point` it finds a way round \
             a blocked line by itself"
        }
        (_, "hull_floor" | "max_shell" | "min_salves" | "strain_ok" | "evade_m") => {
            "no step ever went by it. The ship gets away from damage, heat, injuries and other players by itself, and your \
             own limits for all missions stand in `overlay.toml`"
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

/// The flight that does the same as a step of a kind that it has replaced. `None` for any other step.
pub fn flight_for_old_kind(item: &Value) -> Option<Value> {
    let kind = item["do"].as_str()?;
    let to = match kind {
        "travel" if item["target"].is_null() => "point",
        "travel" => "object",
        "route" if item["outside"] == true => "outside",
        "route" => "point",
        "shade" | "dock" => kind,
        "go_home" => "home",
        _ => return None,
    };
    let mut now = item.clone();
    now["do"] = json!("flight");
    now["to"] = json!(to);
    if let Some(fields) = now.as_object_mut() {
        fields.remove("outside");
        if to == "point" {
            fields.remove("shade");
        }
    }
    Some(now)
}

/// Refuses the kinds of step that a `flight` has replaced, and writes out the flight that does the same.
fn refuse_old_flight(item: &Value) -> Result<()> {
    let Some(now) = flight_for_old_kind(item) else { return Ok(()) };
    let kind = item["do"].as_str().unwrap_or_default();
    bail!("there is no `{kind}` step any more, every way to fly is a `flight`: write {now}")
}

fn parse_step(item: &Value) -> Result<MissionStep> {
    refuse_old_flight(item)?;
    if let Some(kind) = item["do"].as_str() {
        item.as_object().into_iter().flatten().try_for_each(|(field, _)| refuse_old_field(kind, field))?;
    }
    if !matches!(item["do"].as_str(), Some("link_modules" | "unlink_modules"))
        && let Some(id) = item["target"].as_str().filter(|id| id.parse::<u64>().is_err())
    {
        let named = format!(r#"{{"type": {id:?}}} or {{"assembly": {id:?}}}"#);
        bail!("{id:?} is no ball id, which is a number: name the target as {named}");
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
pub fn deserialize_steps<'de, D: serde::Deserializer<'de>>(source: D) -> Result<Vec<MissionStep>, D::Error> {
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
        assert_eq!(whole.way_home(), Some(round(r#""return_to": [1, 2, 3], "nearby_m": 0, "lookouts": []"#)));
        assert_eq!(round(lookouts).way_home(), None);
    }

    #[test]
    fn parses_portable_asteroid_shade_mission() {
        let raw = r#"[
            {"do": "flight", "to": "object", "target": {"category": "Asteroid"}, "shade": true, "note": "Fly to shade behind nearest asteroid"},
            {"do": "wait", "seconds": 30}
        ]"#;
        let steps = parse_mission_str(raw).unwrap();
        assert_eq!(steps.len(), 2);
        assert_eq!(steps[0].step.kind(), "flight");
        assert_eq!(
            steps[0].note.as_deref(),
            Some("Fly to shade behind nearest asteroid")
        );
        match &steps[0].step {
            Step::Flight(FlightTo::Object { target, shade, .. }) => {
                assert_eq!(*shade, Some(true));
                assert!(matches!(target, Target::ByCategory(c) if c.category == "Asteroid"));
            }
            other => panic!("expected a flight, got {other:?}"),
        }

        // Round-trip serialization stays a bare JSON array of flat objects.
        let encoded = serde_json::to_string(&steps).unwrap();
        let reparsed = parse_mission_str(&encoded).unwrap();
        assert_eq!(reparsed, steps);
    }

    #[test]
    fn an_old_way_to_fly_is_refused_with_the_flight_that_does_the_same() {
        for (old, new) in [
            (r#"{"do": "travel", "point": [1, 2, 3], "gap": 5.0}"#, r#"{"do": "flight", "to": "point", "point": [1, 2, 3], "gap": 5.0}"#),
            (r#"{"do": "travel", "target": {"type": "Rock"}, "shade": true}"#, r#"{"do": "flight", "to": "object", "target": {"type": "Rock"}, "shade": true}"#),
            (r#"{"do": "route", "point": [1, 2, 3]}"#, r#"{"do": "flight", "to": "point", "point": [1, 2, 3]}"#),
            (r#"{"do": "route", "outside": true}"#, r#"{"do": "flight", "to": "outside"}"#),
            (r#"{"do": "shade", "radius": 9.0}"#, r#"{"do": "flight", "to": "shade", "radius": 9.0}"#),
            (r#"{"do": "dock", "target": "7", "stay": true}"#, r#"{"do": "flight", "to": "dock", "target": "7", "stay": true}"#),
            (r#"{"do": "go_home", "system_id": 4}"#, r#"{"do": "flight", "to": "home", "system_id": 4}"#),
        ] {
            let err = format!("{:#}", parse_mission_str(&format!("[{old}]")).unwrap_err());
            let told = err.split_once("write ").unwrap_or_else(|| panic!("{old}: {err}")).1;
            let read = |step: &str| parse_mission_str(&format!("[{step}]")).unwrap();
            assert_eq!(read(told), read(new), "{old}");
        }
        for wrong in [r#""point""#, r#""point", "point": [1, 2, 3], "target": "7""#, r#""shade", "gap": 5"#, r#""moon""#] {
            parse_mission_str(&format!(r#"[{{"do": "flight", "to": {wrong}}}]"#)).unwrap_err();
        }
    }

    #[test]
    fn a_target_without_a_form_is_the_number_of_a_ball() {
        let read = |target| parse_mission_str(&format!(r#"[{{"do": "flight", "to": "object", "target": {target}}}]"#));
        for target in [r#""9000000000000000001""#, r#"{"type": "Frail Mycena"}"#] {
            read(target).unwrap();
        }
        for target in [r#""Frail Mycena""#, r#""""#, r#""12 13""#, r#""-1""#] {
            let err = format!("{:#}", read(target).unwrap_err());
            assert!(err.contains(&format!(r#"{{"type": {target}}}"#)) && err.contains("at index 0"), "{err}");
        }
    }

    #[test]
    fn a_step_says_what_does_the_work_of_a_field_it_no_longer_takes() {
        let read = |mission: &str| crate::mission::parse_mission_doc_str(mission);
        for (field, value, now) in [("room", "40", "`hold_full`"), ("only_wanted", "false", "`yields`")] {
            let harvest = r#"{"do": "harvest", "kind": "Grist", "stock": 9, "yields": {"Floe": 1}"#;
            let steps = format!(r#"[{{"do": "undock"}}, {harvest}, "{field}": {value}}}]"#);
            for mission in [steps.clone(), format!(r#"{{"format": 1, "steps": {steps}}}"#)] {
                let err = format!("{:#}", read(&mission).unwrap_err());
                let is_told = err.contains(&format!("no longer takes `{field}`")) && err.contains(now);
                assert!(is_told, "{mission}: {err}");
                assert!(err.contains("at index 1"), "{err}");
            }
            read(&steps.replace(&format!(r#", "{field}": {value}"#), "")).unwrap();
        }
        read(r#"[{"do": "loot_nearby", "room": 40}]"#).unwrap();
        for (step, field, value, now) in [
            (r#""flight", "to": "point", "point": [1, 2, 3]"#, "expect", r#""Grist""#, "`target`"),
            (r#""flight", "to": "point", "point": [1, 2, 3]"#, "fallback", "[3, 2, 1]", "`target`"),
            (r#""cast", "gate_to": "SYS-B""#, "exit_candidates", "[]", "`gate_to`"),
            (r#""cast", "gate_to": "SYS-B""#, "no_craft", "true", "printers"),
            (r#""undock""#, "hull_floor", "1500", "`overlay.toml`"),
            (r#""undock""#, "max_shell", "20", "`overlay.toml`"),
            (r#""undock""#, "min_salves", "2", "`overlay.toml`"),
            (r#""undock""#, "strain_ok", "10", "`overlay.toml`"),
            (r#""undock""#, "evade_m", "50000", "`overlay.toml`"),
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
        ];
        let round = r#"{"do": "wreck_round", "lookouts": [{"point": [1, 2, 3]}], "room": 40"#;
        let of_round = [
            ("wreck_timeout_s", "240", "`left_out`"),
            ("wreck_max_stall_legs", "3", "`left_out`"),
            ("cast_check_s", "2", "`left_out`"),
            ("scanner", r#"{"type": "Directional Scanner"}"#, "`scanner_id`"),
        ];
        let steps = [(drill, &of_drill[..]), (round, &of_round[..])];
        for (step, old) in steps {
            for (field, value, now) in old {
                let mission = format!(r#"[{step}, "{field}": {value}}}]"#);
                let err = format!("{:#}", read(&mission).unwrap_err());
                let is_told = err.contains(&format!("no longer takes `{field}`")) && err.contains(now);
                assert!(is_told, "{mission}: {err}");
            }
            read(&format!("[{step}}}]")).unwrap();
        }
    }

    #[test]
    fn a_step_needs_the_rights_to_what_it_does_beyond_flying() {
        let hull = json!({"assembly": "Barge"});
        let spar = json!({"with": "mate", "pilot": "Mate", "min_hull": 1_000, "max_slug_damage": 600});
        let mut listed = Vec::new();
        for (needed, steps) in [
            (&[][..], json!([
                {"do": "flight", "to": "point", "point": [1, 2, 3]}, {"do": "flight", "to": "point", "point": [1, 2, 3]}, {"do": "flight", "to": "shade"},
                {"do": "wait", "seconds": 5}, {"do": "wait_peer", "peer": "Wing", "at_rest": true}, {"do": "recharge", "to": 0.9}, {"do": "use", "type": "Salve"},
                {"do": "create_crown"}, {"do": "crown_shell"},
                {"do": "refuel"}, {"do": "take_nearby", "type": "Can"}, {"do": "can_take", "ball_id": "9001"}, {"do": "flight", "to": "dock", "target": hull}, {"do": "undock"},
                {"do": "install", "type": "Thruster"}, {"do": "install_exterior", "type": "Shell"},
                {"do": "uninstall", "type": "Thruster"}, {"do": "set_module_online", "module": "Thruster"},
                {"do": "load_charge", "module": "Cutting Laser"},
                {"do": "rename_ship", "name": "Wren"}, {"do": "craft", "module": "Printer", "recipe_id": 1},
                {"do": "finish_orders"}, {"do": "cast", "point": [1, 2, 3], "along": ["Barge"]}, {"do": "scout_system"},
                {"do": "scan_around"},
            {"do": "look", "range_m": 500000},
            {"do": "inspect", "command": "get_merge_preview"},
            {"do": "cast_quote", "system": 30000001, "lanterns": 3}, {"do": "look"},
                {"do": "backtrack"}, {"do": "creche_exit"}, {"do": "creche_bay"}, {"do": "extract"}, {"do": "call", "command": "stop"},
                {"do": "acquire", "item": "Control Frame"},
                {"do": "harvest", "kind": "Grist", "stock": 1, "yields": {"Floe": 1}}, {"do": "leap_bursts"},
                {"do": "kite_drill", "unarmed": true, "ship": "Bench"},
                {"do": "duo_cast", "role": "carry", "partner": "Wing", "point": [1.0, 2.0, 3.0]},
                {"do": "duo_cast", "role": "ride", "partner": "Lead", "point": [1.0, 2.0, 3.0]},
                {"do": "move_module", "module": "Fuel Bay", "section_id": 1001},
                {"do": "deliver_section", "module": "Assembler"},
                {"do": "link_modules", "source": "Handling Room", "target": "Cutting Laser"},
                {"do": "unlink_modules", "source": "Handling Room", "target": "Cutting Laser"},
            ])),
            (&[Right::LeaveSystem], json!([
                {"do": "laid_cast", "system": "SYS-B"},
                {"do": "static_cast", "target": {"type": "Torch"}},
                {"do": "jump", "gate_to": "SYS-B"}, {"do": "flight", "to": "home"},
                {"do": "respawn", "at": "Emergency Shell"},
            ])),
            (&[Right::OtherShips], json!([
                {"do": "board_ship", "target": hull}, {"do": "set_assembly_power", "target": hull},
                {"do": "set_assembly_module_online", "target": hull, "module": "Thruster"},
                {"do": "detach_section", "section_id": 1001, "connector_id": 2, "expected_sections_leaving": 1},
                {"do": "merge_section"},
                {"do": "cut_ship", "target": hull, "until": "piece"},
            ])),
            (&[Right::Jettison], json!([{"do": "loot_nearby"}, {"do": "can_put", "items": {"Water": 50}}, {"do": "move_cargo", "type": "Thruster", "container_id": 5001}, {"do": "wreck_round"}, {"do": "acquire", "item": "Displacement Shield", "loot": true}])),
            (&[Right::Fire], json!([{"do": "kite_drill"}])),
            (&[Right::Jettison, Right::Fire], json!([{"do": "kite_drill", "loot_kills": true}])),
            (&[Right::Fire, Right::AttackPlayer], json!([
                {"do": "kite_drill", "pilot": 42001},
                {"do": "kite_drill", "hunt_players": true},
            ])),
            (&[Right::Jettison, Right::Fire, Right::AttackPlayer], json!([
                {"do": "kite_drill", "pilot": 42001, "loot_kills": true},
                {"do": "kite_drill", "hunt_players": true, "between_wrecks": true},
            ])),
            (&[Right::Fire, Right::Spar], json!([{"do": "kite_drill", "spar": spar}])),
            (&[Right::Jettison, Right::Fire, Right::Spar], json!([{"do": "kite_drill", "spar": spar, "loot_kills": true}])),
            (&[Right::Spar], json!([{"do": "weave", "spar": spar}])),
            (&[Right::Shield], json!([
                {"do": "shield", "up": true},
                {"do": "shield", "up": false},
            ])),
        ] {
            for step in parse_mission_values(steps.as_array().unwrap()).unwrap() {
                assert_eq!(Right::needed_by(std::slice::from_ref(&step)), needed, "{}", step.step.kind());
                listed.push(step.step.kind());
            }
        }
        assert!(STEP_DOCS.iter().all(|doc| listed.contains(&doc.kind)), "{listed:?}");
        for right in Right::ALL {
            assert_eq!(right.to_string().parse::<Right>().unwrap(), right);
            assert_eq!(serde_json::to_value(right).unwrap(), right.as_str());
        }
        let unknown = "trade".parse::<Right>().unwrap_err().to_string();
        assert!(unknown.contains("only leave-system, other-ships, jettison, fire, spar, attack-player"), "{unknown}");
        let attack: Step = serde_json::from_value(json!({"do": "kite_drill", "pilot": 42001})).unwrap();
        let npc: Step = serde_json::from_value(json!({"do": "kite_drill"})).unwrap();
        assert_eq!((attack.action(), npc.action()), ("attack_player", "kite_drill"));
    }

    #[test]
    fn a_kite_drill_with_ship_requires_unarmed_and_excludes_types_in_parser() {
        let spar = json!({"with": "mate", "pilot": "Mate", "min_hull": 1_000, "max_slug_damage": 600});
        for bad in [
            json!({"do": "kite_drill", "ship": "Bench"}),
            json!({"do": "kite_drill", "ship": "Bench", "unarmed": false}),
            json!({"do": "kite_drill", "ship": "  ", "unarmed": true}),
            json!({"do": "kite_drill", "ship": "Bench", "unarmed": true, "types": ["Frail Mycena"]}),
            json!({"do": "kite_drill", "ship": "Bench", "unarmed": true, "spar": spar}),
            json!({"do": "kite_drill", "ship": "Bench", "unarmed": true, "loot_kills": true}),
            json!({"do": "kite_drill", "ship": "Bench", "unarmed": true, "kills_wanted": {"Frail Mycena": 1}}),
            json!({"do": "kite_drill", "ship": "Bench", "unarmed": true, "target_ball_id": "123"}),
        ] {
            assert!(parse_mission_values(std::slice::from_ref(&bad)).is_err(), "{bad}");
            assert!(serde_json::from_value::<MissionStep>(bad.clone()).is_err(), "{bad}");
        }
        let ok = json!({"do": "kite_drill", "ship": "Bench", "unarmed": true, "moves": ["otherwise: keep 4 km, circle"]});
        assert!(parse_mission_values(&[ok]).is_ok());
        assert!(crate::mission::parse_mission_doc_str(r#"{"name": "Ok", "steps": [{"do": "kite_drill", "unarmed": true, "ship": "Bench"}]}"#).is_ok());
    }

    #[test]
    fn a_dock_step_accepts_named_port_pair_and_rejects_half_specified_pair() {
        let both = json!({
            "do": "flight",
            "to": "dock",
            "target": {"assembly": "Depot Hull"},
            "connect": true,
            "stay": true,
            "ship_port": [1001, 2],
            "target_port": [2001, 0]
        });
        let parsed = parse_mission_values(std::slice::from_ref(&both)).unwrap();
        match &parsed[0].step {
            Step::Flight(FlightTo::Dock {
                connect,
                stay,
                ship_port,
                target_port,
                ..
            }) => {
                assert!(*connect && *stay);
                assert_eq!(*ship_port, Some([1001, 2]));
                assert_eq!(*target_port, Some([2001, 0]));
            }
            other => panic!("expected FlightTo::Dock, got {other:?}"),
        }
        let encoded = serde_json::to_string(&parsed).unwrap();
        assert_eq!(parse_mission_str(&encoded).unwrap(), parsed);

        let neither = json!({
            "do": "flight",
            "to": "dock",
            "target": {"assembly": "Depot Hull"},
            "connect": true
        });
        let parsed_none = parse_mission_values(&[neither]).unwrap();
        let encoded_none = serde_json::to_string(&parsed_none).unwrap();
        assert!(!encoded_none.contains("ship_port") && !encoded_none.contains("target_port"));

        for bad in [
            json!({"do": "flight", "to": "dock", "target": {"assembly": "Depot Hull"}, "ship_port": [1001, 2]}),
            json!({"do": "flight", "to": "dock", "target": {"assembly": "Depot Hull"}, "target_port": [2001, 0]}),
            json!({"do": "flight", "to": "dock", "target": {"assembly": "Depot Hull"}, "ship_port": [1001], "target_port": [2001, 0]}),
        ] {
            assert!(parse_mission_values(std::slice::from_ref(&bad)).is_err(), "{bad}");
            assert!(serde_json::from_value::<MissionStep>(bad.clone()).is_err(), "{bad}");
        }
    }

    #[test]
    fn creche_exit_refuel_accepts_bool_and_kg() {
        for (raw, enabled, target_kg) in [
            (json!({"do": "creche_exit", "refuel": true}), true, None),
            (json!({"do": "creche_exit", "refuel": false}), false, None),
            (json!({"do": "creche_exit", "refuel": 1200}), true, Some(1200.0)),
            (json!({"do": "creche_exit", "refuel": 950.5}), true, Some(950.5)),
        ] {
            let parsed = parse_mission_values(std::slice::from_ref(&raw)).unwrap();
            match &parsed[0].step {
                Step::CrecheExit { refuel: Some(r), .. } => {
                    assert_eq!(r.enabled(), enabled, "{raw}");
                    assert_eq!(r.target_kg(), target_kg, "{raw}");
                }
                other => panic!("expected Step::CrecheExit with refuel, got {other:?}"),
            }
        }
    }

    #[test]
    fn creche_exit_collect_and_may_drop_parse() {
        let raw = json!({
            "do": "creche_exit",
            "collect": {"Leap": 2, "Thruster": "all"},
            "may_drop": ["Headlight", "Spare Gun"],
        });
        let parsed = parse_mission_values(std::slice::from_ref(&raw)).unwrap();
        match &parsed[0].step {
            Step::CrecheExit { collect: Some(targets), may_drop: Some(drop_list), .. } => {
                assert_eq!(targets.get("Leap"), Some(&CollectTarget::Count(2)));
                assert_eq!(targets.get("Thruster"), Some(&CollectTarget::All(CollectAll::All)));
                assert_eq!(drop_list, &vec!["Headlight".to_string(), "Spare Gun".to_string()]);
            }
            other => panic!("expected Step::CrecheExit with collect and may_drop, got {other:?}"),
        }
    }

    #[test]
    fn the_schema_and_the_list_of_steps_have_every_kind_and_field_that_a_mission_can_have() {
        let schema = mission_json_schema();
        let kinds = schema["$defs"]["Step"]["oneOf"].as_array().unwrap();
        let places = kinds.iter().filter(|kind| kind["properties"]["do"]["const"] == "flight").count();
        assert_eq!((places, kinds.len()), (6, STEP_DOCS.len() + 5));
        for kind in kinds {
            let name = kind["properties"]["do"]["const"].as_str().unwrap();
            let doc = STEP_DOCS.iter().find(|doc| doc.kind == name).unwrap_or_else(|| panic!("{name} is not listed"));
            let to = &kind["properties"]["to"]["const"];
            assert_eq!(kind["description"] == doc.summary, to.is_null(), "{name}");
            let words: Vec<&str> = doc.fields.split(|c: char| !(c.is_alphanumeric() || c == '_')).collect();
            // The reader names every field of a kind when it meets one that it does not know.
            let refusal = serde_json::from_value::<Step>(if to.is_null() { json!({"do": name, "?": 0}) } else { json!({"do": name, "to": to, "?": 0}) }).unwrap_err().to_string();
            let (_, fields) = refusal.split_once("expected").unwrap_or_default();
            let fields: Vec<&str> = fields.split('`').skip(1).step_by(2).collect();
            for field in &fields {
                assert!(words.contains(field), "{name}: the list leaves out {field}");
            }
            let common = RISK_KEYS.iter().chain(&["note", "do"]).chain((!to.is_null()).then_some(&"to"));
            let mut expected: Vec<&str> = fields.into_iter().chain(common.copied()).collect();
            expected.sort_unstable();
            let in_schema: Vec<&String> = kind["properties"].as_object().unwrap().keys().collect();
            assert_eq!(in_schema, expected, "{name}");
        }
    }

    #[test]
    fn step_spec_is_exhaustive_and_consistent_with_schema_and_step_docs() {
        let hull = json!({"assembly": "Hull"});
        let spar = json!({"with": "mate", "pilot": "Mate", "min_hull": 1_000, "max_slug_damage": 600});
        let samples: Vec<Value> = vec![
            json!({"do": "flight", "to": "point", "point": [1.0, 2.0, 3.0]}),
            json!({"do": "flight", "to": "object", "target": hull}),
            json!({"do": "flight", "to": "shade"}),
            json!({"do": "flight", "to": "outside"}),
            json!({"do": "wait", "seconds": 1}),
            json!({"do": "wait_peer", "peer": "Wing", "at_rest": true}),
            json!({"do": "use", "type": "Thermal Salve"}),
            json!({"do": "create_crown"}),
            json!({"do": "crown_shell"}),
            json!({"do": "refuel"}),
            json!({"do": "flight", "to": "dock", "target": hull}),
            json!({"do": "undock"}),
            json!({"do": "board_ship", "target": hull}),
            json!({"do": "set_assembly_power", "target": hull}),
            json!({"do": "set_assembly_module_online", "target": hull, "module": "Thruster"}),
            json!({"do": "install", "type": "Thruster"}),
            json!({"do": "install_exterior", "type": "Cast Torch"}),
            json!({"do": "inspect", "command": "get_merge_preview"}),
            json!({"do": "uninstall", "type": "Thruster"}),
            json!({"do": "set_module_online", "module": "Thruster", "online": true}),
            json!({"do": "load_charge", "module": "Cutting Laser", "charge": "M-Lens"}),
            json!({"do": "rename_ship", "name": "Scout"}),
            json!({"do": "respawn", "at": "Emergency Shell"}),
            json!({"do": "move_module", "module": "Fuel Bay", "section_id": 1001}),
            json!({"do": "deliver_section", "module": "Assembler"}),
            json!({"do": "detach_section", "section_id": 1001, "connector_id": 2, "expected_sections_leaving": 1}),
            json!({"do": "link_modules", "source": "Handling Room", "target": "Cutting Laser"}),
            json!({"do": "unlink_modules", "source": "Handling Room", "target": "Cutting Laser"}),
            json!({"do": "move_cargo", "type": "Thruster", "container_id": 5001}),
            json!({"do": "merge_section"}),
            json!({"do": "shield", "up": true}),
            json!({"do": "craft", "recipe_id": 1}),
            json!({"do": "finish_orders"}),
            json!({"do": "cast", "point": [1.0, 2.0, 3.0]}),
            json!({"do": "laid_cast", "system": "SYS-B"}),
            json!({"do": "duo_cast", "role": "carry", "partner": "Wing", "point": [1.0, 2.0, 3.0]}),
            json!({"do": "static_cast", "target": {"type": "Static Caster"}}),
            json!({"do": "jump", "gate_to": "SYS-B"}),
            json!({"do": "scout_system"}),
            json!({"do": "scan_around"}),
            json!({"do": "look", "range_m": 500000}),
            json!({"do": "cast_quote", "system": 30000001, "lanterns": 3}),
            json!({"do": "backtrack"}),
            json!({"do": "creche_exit"}),
            json!({"do": "creche_bay"}),
            json!({"do": "recharge", "to": 100.0}),
            json!({"do": "take_nearby", "type": "Ore"}),
            json!({"do": "loot_nearby"}),
            json!({"do": "can_put", "items": {"Water": 50}}),
            json!({"do": "can_take", "ball_id": "9001"}),
            json!({"do": "acquire", "item": "Control Frame"}),
            json!({"do": "harvest", "kind": "Silicate", "stock": 100, "yields": {"Silicate Ore": 1}}),
            json!({"do": "extract"}),
            json!({"do": "wreck_round"}),
            json!({"do": "kite_drill"}),
            json!({"do": "weave", "spar": spar}),
            json!({"do": "cut_ship", "target": hull, "until": "piece"}),
            json!({"do": "leap_bursts"}),
            json!({"do": "flight", "to": "home"}),
            json!({"do": "call", "command": "get_ship_state"}),
        ];
        let parsed = parse_mission_values(&samples).unwrap();
        let mut seen = std::collections::BTreeSet::new();
        for ms in &parsed {
            let spec = ms.step.spec();
            assert_eq!(spec.kind, ms.step.kind());
            assert_eq!(spec.action, ms.step.action());
            assert!(spec.scopes.contains(&"observe"), "{} must require observe", spec.kind);
            assert_eq!(ms.step.leaves_system(), spec.rights.contains(&Right::LeaveSystem));
            assert!(seen.insert(spec.kind) || spec.kind == "flight", "duplicate sample for {}", spec.kind);
        }
        let doc_kinds: std::collections::BTreeSet<&str> = STEP_DOCS.iter().map(|d| d.kind).collect();
        let schema = mission_json_schema();
        let schema_kinds: std::collections::BTreeSet<&str> = schema["$defs"]["Step"]["oneOf"]
            .as_array()
            .unwrap()
            .iter()
            .map(|k| k["properties"]["do"]["const"].as_str().unwrap())
            .collect();
        assert_eq!(seen, doc_kinds, "Step::spec() samples must cover every STEP_DOCS kind");
        assert_eq!(seen, schema_kinds, "Step::spec() samples must cover every schema kind");

        // Parameter-dependent specs (c2ad448 pilotdrill, 9510f37 oneship, 9efe004 shieldstep).
        let special = parse_mission_values(
            json!([
                {"do": "kite_drill", "pilot": 42001},
                {"do": "kite_drill", "ship": "Mule", "unarmed": true},
                {"do": "shield", "up": false}
            ])
            .as_array()
            .unwrap(),
        )
        .unwrap();
        assert_eq!(special[0].step.spec().action, "attack_player");
        assert_eq!(special[0].step.spec().rights, &[Right::Fire, Right::AttackPlayer]);
        assert_eq!(special[1].step.spec().action, "kite_drill");
        assert_eq!(special[1].step.spec().scopes, &["observe", "nav", "ship"]);
        assert!(special[1].step.spec().rights.is_empty());
        assert_eq!(special[2].step.spec().rights, &[Right::Shield]);
        assert_eq!(special[2].step.spec().resource, StepResource::ShipSystem);
    }

    #[test]
    fn refuses_unknown_fields_and_unknown_steps() {
        let typo_field = r#"[{"do": "wait", "secnds": 10}]"#;
        let err = parse_mission_str(typo_field).unwrap_err();
        assert!(format!("{err:#}").contains("unknown field"));

        let unknown_step = r#"[{"do": "teleport_home"}]"#;
        let err = parse_mission_str(unknown_step).unwrap_err();
        assert!(format!("{err:#}").contains("unknown variant"));

        let typo_target = r#"[{"do": "flight", "to": "object", "target": {"tyep": "Pitch"}}]"#;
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

//! Local private pilot overlay (never shared or touched by mission import).
//!
//! Holds personal tighter safety bounds, private avoid/kill zones, hostile pilot names, and
//! forbidden solar systems. The overlay can only tighten compiled safety limits; it can never
//! loosen them, except that the pilots it calls friends are no danger until they attack.

use crate::duel::WhenAttacked;
use crate::dock_types::{DropGoods, Keep};
use crate::fuel::FuelPolicy;
use crate::kills::LootKills;
use crate::group_fire::Arms;
use crate::resolve::{norm, sub};
use crate::safety::{NearbyShipSummary, SafetyLimits, SafetySnapshot};
use crate::shields::ShieldFeed;
use crate::slug_core::SlugPolicy;
use anyhow::{Context, Result};
use ghost_world::safety_filter::point_to_segment_distance;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;

/// File beside the overlay file that says what other players shoot with. See [`Arms`].
pub const WEAPONS_FILE: &str = "gmind-weapons.json";
/// Optional sibling JSON file beside `overlay.toml` holding additional character IDs that gmind
/// must never shoot at (additive union only; never written back to `overlay.toml`).
pub const NEVER_ATTACK_FILE: &str = "never-attack.json";
/// Default refresh interval (seconds) for a `[[fetch]]` entry in `overlay.toml`.
pub const DEFAULT_FETCH_INTERVAL_S: u64 = 300;
/// Minimum allowed refresh interval (seconds) for a `[[fetch]]` entry in `overlay.toml`.
pub const MIN_FETCH_INTERVAL_S: u64 = 30;

fn default_fetch_interval_s() -> u64 {
    DEFAULT_FETCH_INTERVAL_S
}

/// One periodic HTTPS JSON fetch configured locally under `[[fetch]]` in `overlay.toml`.
///
/// Files are always written atomically inside the directory containing `overlay.toml`. When `sign`
/// is `true`, each request carries a NIP-98 (`Authorization: Nostr ...`) header signed with the
/// local comms key from `comms.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FetchEntry {
    pub url: String,
    pub file: String,
    #[serde(default = "default_fetch_interval_s")]
    pub every_s: u64,
    #[serde(default)]
    pub sign: bool,
}

impl FetchEntry {
    /// Validates and normalizes `file` as a relative path confined inside `overlay.toml`'s
    /// directory (stripping leading `./` segments and rejecting `..`, roots, or drive prefixes).
    pub fn normalize_file(file: &str) -> Result<String> {
        let trimmed = file.trim();
        anyhow::ensure!(!trimmed.is_empty(), "fetch.file cannot be empty");
        let rel = Path::new(trimmed);
        anyhow::ensure!(
            !rel.is_absolute(),
            "fetch.file \"{trimmed}\" must be relative to overlay.toml"
        );
        let mut parts = Vec::new();
        for comp in rel.components() {
            match comp {
                std::path::Component::Normal(part) => {
                    parts.push(part.to_string_lossy().into_owned());
                }
                std::path::Component::CurDir => {}
                std::path::Component::ParentDir
                | std::path::Component::RootDir
                | std::path::Component::Prefix(_) => {
                    anyhow::bail!("fetch.file \"{trimmed}\" cannot escape overlay.toml's directory");
                }
            }
        }
        anyhow::ensure!(
            !parts.is_empty(),
            "fetch.file \"{trimmed}\" must name a file"
        );
        Ok(parts.join("/"))
    }

    /// Validates `url` (https:// with a host, no whitespace/quotes/control chars), `file`
    /// (relative path confined inside overlay.toml's directory), and `every_s` (>=
    /// `MIN_FETCH_INTERVAL_S`).
    pub fn validate(&self) -> Result<()> {
        let url = self.url.trim();
        anyhow::ensure!(!url.is_empty(), "fetch.url cannot be empty");
        anyhow::ensure!(
            !url.chars()
                .any(|c| c.is_control() || c.is_whitespace() || c == '"' || c == '\\'),
            "fetch.url contains unsupported whitespace, quote, or control characters"
        );
        let rest = url
            .strip_prefix("https://")
            .with_context(|| format!("fetch.url must use https:// (got \"{url}\")"))?;
        anyhow::ensure!(
            !rest.is_empty() && !rest.starts_with('/'),
            "fetch.url must include a host after https:// (got \"{url}\")"
        );
        Self::normalize_file(&self.file)?;
        anyhow::ensure!(
            self.every_s >= MIN_FETCH_INTERVAL_S,
            "fetch.every_s must be at least {MIN_FETCH_INTERVAL_S} s (got {})",
            self.every_s
        );
        Ok(())
    }
}

/// Resolves a configured path string relative to `overlay_path`'s parent directory when relative.
pub fn resolve_overlay_relative(raw: &str, overlay_path: Option<&Path>) -> PathBuf {
    let p = PathBuf::from(raw.trim());
    if p.is_absolute() {
        return p;
    }
    if let Some(parent) = overlay_path.and_then(Path::parent)
        && !parent.as_os_str().is_empty()
    {
        return parent.join(p);
    }
    p
}

/// Parameterized policy for N-ship opportunistic shared/chain casting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SharedCastPolicy {
    /// Opt-in toggle for opportunistic N-ship shared casting (default `false`).
    #[serde(default)]
    pub enabled: bool,
    /// Maximum departure time spread (seconds) for matching friendly ships (default 60 s).
    #[serde(default = "default_shared_cast_departure_window_s")]
    pub departure_window_s: u64,
    /// Hard cap on rendezvous wait (seconds) before riders fall back to solo cast (default 90 s).
    #[serde(default = "default_shared_cast_max_wait_s")]
    pub max_wait_s: u64,
    /// Minimum estimated combined fuel saved (kg) required to form a shared cast (default 50 kg).
    #[serde(default = "default_shared_cast_min_fuel_saved_kg")]
    pub min_fuel_saved_kg: f64,
    /// Maximum allowed detour hops (v1 keeps 0: same destination or shared next hop).
    #[serde(default)]
    pub max_detour_hops: u32,
}

fn default_shared_cast_departure_window_s() -> u64 {
    60
}

fn default_shared_cast_max_wait_s() -> u64 {
    90
}

fn default_shared_cast_min_fuel_saved_kg() -> f64 {
    50.0
}

impl Default for SharedCastPolicy {
    fn default() -> Self {
        Self {
            enabled: false,
            departure_window_s: default_shared_cast_departure_window_s(),
            max_wait_s: default_shared_cast_max_wait_s(),
            min_fuel_saved_kg: default_shared_cast_min_fuel_saved_kg(),
            max_detour_hops: 0,
        }
    }
}

/// One private avoid zone (for example a known hostile camp or kill zone), or a place that stops slugs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AvoidZone {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solar_system_id: Option<u64>,
    pub position: [f64; 3],
    pub radius_m: f64,
}

/// Default parked clearance radius (m) for `opportunist` pilot profiles.
pub const DEFAULT_OPPORTUNIST_PARKED_RADIUS_M: f64 = 40_000.0;
/// Default clearance radius (m) for `armed_unknown` pilot profiles.
pub const DEFAULT_ARMED_UNKNOWN_RADIUS_M: f64 = 100_000.0;

/// Threat classification tier for a pilot listed in `LocalOverlay::pilot_profiles`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PilotThreatTier {
    /// Evade on sight at any range.
    Hunter,
    /// Evade at any range when closing; cap parked clearance at `parked_radius_m` (default 40 km),
    /// or watch-only when parked and `cast_ability == NonCaster` beyond close range.
    Opportunist,
    /// Evade within 100 km (or at any range when closing).
    ArmedUnknown,
    /// Explicitly marked neutral (no extra evasion beyond standard clearance).
    Neutral,
    /// No danger until they lock or hit the ship.
    Friend,
}

impl PilotThreatTier {
    pub fn as_str(&self) -> &'static str {
        match self {
            PilotThreatTier::Hunter => "hunter",
            PilotThreatTier::Opportunist => "opportunist",
            PilotThreatTier::ArmedUnknown => "armed_unknown",
            PilotThreatTier::Neutral => "neutral",
            PilotThreatTier::Friend => "friend",
        }
    }
}

/// Observed casting capability for a pilot profile (guides escape primitive preference).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CastCapability {
    Casts,
    NonCaster,
    #[default]
    Unknown,
}

impl CastCapability {
    pub fn as_str(&self) -> &'static str {
        match self {
            CastCapability::Casts => "casts",
            CastCapability::NonCaster => "non_caster",
            CastCapability::Unknown => "unknown",
        }
    }
}

/// A hidden base configured in local `overlay.toml` (`[[hidden_bases]]`).
/// Every normal fitted cast to or from a hidden base routes via a fresh equidistant empty stop.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HiddenBase {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solar_system_id: Option<u64>,
    pub position: [f64; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radius_m: Option<f64>,
}

impl HiddenBase {
    /// Arrival/departure radius (m) treated as being at this hidden base (defaults to 50 km).
    pub fn effective_radius_m(&self) -> f64 {
        self.radius_m
            .filter(|r| r.is_finite() && *r > 0.0)
            .unwrap_or(crate::fuel::HOME_ARRIVAL_RADIUS_M)
    }

    /// Whether `pos` in `solar_system_id` lies at this hidden base.
    pub fn contains(&self, solar_system_id: u64, pos: [f64; 3]) -> bool {
        if let Some(sys) = self.solar_system_id
            && solar_system_id != 0
            && solar_system_id != sys
        {
            return false;
        }
        norm(sub(pos, self.position)) <= self.effective_radius_m()
    }
}

/// Generic tiered pilot threat entry stored in local private `overlay.toml`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PilotProfile {
    pub name: String,
    pub tier: PilotThreatTier,
    #[serde(default)]
    pub cast_ability: CastCapability,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parked_radius_m: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hours_played: Option<f64>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub notes: String,
}

/// Decision produced by `LocalOverlay::evaluate_pilot_threat` for one observed player ship.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PilotThreatAction {
    Evade {
        /// True when the threat is known not to carry casting gear so casting away beats a Leap.
        prefer_cast: bool,
        reason: String,
    },
    Watch {
        reason: String,
    },
    Ignore,
}

/// Where to fly inside one type of creche, for the `creche_exit` step. All places are in one frame of any
/// kind, and `hull` tells how the copy around the ship lies in it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CrechePlan {
    /// Three boxes of its collision hull that lie far apart and not on one line.
    pub hull: [HullBox; 3],
    /// Points to fly by until one of the Keeper's Assemblies is in sight.
    pub way_in: Vec<[f64; 3]>,
    /// Points to fly by from there out of the creche.
    pub way_out: Vec<[f64; 3]>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HullBox {
    /// Its number, from 0, in the `boxes` that `get_collision_shapes` lists.
    pub number: usize,
    pub centre: [f64; 3],
}

/// Private per-pilot overlay stored locally in `~/.config/gmind/overlay.toml` (or `GMIND_OVERLAY`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LocalOverlay {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_player_clearance_m: Option<f64>,
    /// A larger distance than the default at which a cast starts from ships that it does not take along.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_cast_clearance_m: Option<f64>,
    /// A larger distance than the default from which an attacker counts, before any shot has hit the ship.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_weapon_reach_m: Option<f64>,
    /// The chance of losing the ship in a whole fight, by the `ships` of the duel policy, above which it leaves another
    /// ship as soon as it sees it: 0.1 by default, and at 1 it leaves none for that.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leave_on_sight_above: Option<f64>,
    /// Maximum death chance tolerated before leaving players or raiders (0.0 to 1.0): 0.1 by default, and at 1.0 it turns
    /// off the `group_fire` leave (and `stronger` on-sight leave) for hunts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_death_chance: Option<f64>,
    /// `max_death_chance` threshold above which a fighting mission (one with an attack step or
    /// effective non-`leave` `when_attacked`) requires `fire` and `attack-player` rights: 0.10 by
    /// default. A mission that only leaves (`when_attacked = "leave"`, or omitted while the ship's
    /// standing `when_attacked` is `"leave"`, and no attack step) needs neither right at any value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fight_risk_rights_above: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_shell_injuries: Option<f64>,
    /// Deprecated and ignored: thermal safety now uses the coupled Shell heat-grace budget
    /// (`SAFE_PEAK_GRACE = 0.80`) rather than a fixed sub-overheat temperature margin. Kept only
    /// so existing local `overlay.toml` files parse without error.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_overheat_margin_k: Option<f64>,
    /// While the Leap is not ready to get the ship away, distance decides about other players. When
    /// `true`, flights, casts, and jumps then watch parked non-hostile pilots beyond 5 km instead of
    /// aborting (matching `ContactTracker` tiered company rules for parked gate traffic). Setting
    /// `false` keeps strict 25 km refusal on all players at all times, as does a
    /// `min_player_clearance_m` above 25 km with that distance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parked_ok: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preferred_ship_name: Option<String>,
    /// Optional local path to a `ghost.duel_policy.v1` JSON file, by whose odds `when_attacked = "defend"` fights.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duel_policy_path: Option<String>,
    /// Optional local path to a `ghost.shields.v1` JSON file of external target shield readings.
    /// When omitted, defaults to `shields.json` beside `overlay.toml` (or `GMIND_SHIELDS`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shields_path: Option<String>,
    /// Optional periodic HTTPS JSON fetches written atomically beside `overlay.toml`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fetch: Vec<FetchEntry>,
    /// What the ship does when a player locks or hits it: `"leave"` (the default), `"defend"` or `"fight"`.
    #[serde(default, skip_serializing_if = "is_leave")]
    pub when_attacked: WhenAttacked,
    /// Deprecated and ignored: the daemon no longer automatically raises or lowers the
    /// Displacement Shield while idle. Missions control their own shield with `shield` steps
    /// and `shield_on_failure`. Kept only so existing local `overlay.toml` files parse without error.
    #[serde(default, skip_serializing_if = "is_false")]
    pub shield_at_rest: bool,
    /// Optional bingo-fuel, home-return, and pre-emptive D-Fuel/Oxidiser printing policy (`[fuel]`).
    #[serde(default, skip_serializing_if = "is_default_fuel_policy")]
    pub fuel: FuelPolicy,
    /// Optional Railgun Slug floor and automatic parked printing policy (`[slugs]`).
    #[serde(default, skip_serializing_if = "is_default_slug_policy")]
    pub slugs: SlugPolicy,
    /// How much of which goods stays aboard when the ship throws some out to make room (`[keep]`).
    #[serde(default, skip_serializing_if = "Keep::is_empty")]
    pub keep: Keep,
    /// Bulk goods that `wreck_round` and `loot_nearby` should leave behind (jettisoned with floor 0
    /// and after looting or background Debris refining).
    #[serde(default, skip_serializing_if = "DropGoods::is_empty")]
    pub drop: DropGoods,
    /// Additional hidden bases (`[[hidden_bases]]`) that enforce two-hop equidistant empty-stop
    /// routing on every normal fitted cast to or from them (in addition to `[fuel] hidden_base = true`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hidden_bases: Vec<HiddenBase>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub avoid_zones: Vec<AvoidZone>,
    /// Places at rest that stop slugs although no look shows them, each a sphere in a system, until
    /// `slug_blockers_until_s`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub slug_blockers: Vec<AvoidZone>,
    /// The Unix time in seconds from which `slug_blockers` no longer hold, such as that of the next server restart,
    /// after which they may be gone. Without it they hold until the file drops them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slug_blockers_until_s: Option<u64>,
    /// Character numbers that gmind must never shoot at, in a `kite_drill` or in fire-back.
    /// Absent (`None`) refuses an armed `kite_drill` with `pilot`; an empty list (`[]`) means the owner has decided.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub never_attack: Option<Vec<u64>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub avoid_pilots: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pilot_profiles: Vec<PilotProfile>,
    /// Observed total hours played by pilot character ID (`"42001" = 42.5`), used by
    /// `kite_drill` with `hunt_players = true` to enforce the minimum hours-played floor.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub pilot_hours: BTreeMap<String, f64>,
    /// Whether the ship loots what its kills leave, and its limits for that. A mission may set its own.
    #[serde(default, skip_serializing_if = "LootKills::is_default")]
    pub loot_kills: LootKills,
    /// Opt-in overlay setting: when `true`, the daemon automatically engages qualifying solo
    /// on-grid player targets of opportunity (`P0:opportunistic_attack`), whose kill is looted as `loot_kills` says
    /// during any mission and resumes the mission afterwards. Defaults to `false`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub opportunistic_attack: bool,
    /// Optional minimum hours played required for overlay-driven `opportunistic_attack` targets.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opportunistic_min_hours: Option<f64>,
    /// Parameterized policy for N-ship opportunistic shared/chain casting.
    #[serde(default)]
    pub shared_cast: SharedCastPolicy,
    /// Explicit per-pilot baby classification (`"42001" = true|false`, e.g. from dossier archetype).
    /// Pilots marked `true` are never attacked by `opportunistic_attack`; when this map is
    /// non-empty (or `opportunistic_require_known_adult` is true), unknown/missing pilots are
    /// also refused rather than guessing from hours.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub pilot_is_baby: BTreeMap<String, bool>,
    /// When `true`, `opportunistic_attack` requires an explicit `pilot_is_baby[pid] == false`
    /// entry (refusing both `true` and unknown/missing pilots).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub opportunistic_require_known_adult: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub avoid_systems: Vec<u64>,
    /// Legacy field kept for backward compatibility with existing `overlay.toml` files; ignored
    /// by `hunt_players` (use `avoid_systems` to exclude whole systems, and `never_attack` or
    /// `min_hours` to protect specific or new pilots).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub creche_systems: Vec<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub routine_scopes: Vec<String>,
    /// Ways through the creches, by the type name of their structure (`[creches."Old Creche"]`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub creches: BTreeMap<String, CrechePlan>,
    /// Additional character IDs loaded from optional sibling [`NEVER_ATTACK_FILE`].
    /// Additive union only; skipped by serde so `save_overlay_to` never writes it into `overlay.toml`.
    #[serde(skip)]
    pub sibling_never_attack: Vec<u64>,
    /// From the [`WEAPONS_FILE`] beside the overlay file.
    #[serde(skip)]
    pub arms: Arc<Arms>,
    /// Resolved local `ghost.shields.v1` target shield readings feed (`None` on `LocalOverlay::default()`).
    #[serde(skip)]
    pub shield_feed: Option<Arc<ShieldFeed>>,
    /// When `overlay.toml`, [`WEAPONS_FILE`], and [`NEVER_ATTACK_FILE`] were last written as of
    /// loading them, so that a later change to any of the three is seen.
    #[serde(skip)]
    pub written: Option<(SystemTime, Option<SystemTime>, Option<SystemTime>)>,
}

fn is_leave(rule: &WhenAttacked) -> bool {
    *rule == WhenAttacked::Leave
}

fn is_false(value: &bool) -> bool {
    !*value
}

fn is_default_fuel_policy(p: &FuelPolicy) -> bool {
    *p == FuelPolicy::default()
}

fn is_default_slug_policy(p: &SlugPolicy) -> bool {
    *p == SlugPolicy::default()
}

/// Which of these zones a place lies in, in words. `None` when it is in none.
pub fn avoided(zones: &[AvoidZone], solar_system_id: u64, point: [f64; 3]) -> Option<String> {
    for zone in zones {
        let off_m = norm(sub(point, zone.position));
        if zone.solar_system_id.is_none_or(|id| id == solar_system_id) && off_m <= zone.radius_m {
            return Some(format!(
                "destination is {:.1} km from local avoid zone \"{}\" (radius {:.1} km)",
                off_m / 1000.0,
                zone.name,
                zone.radius_m / 1000.0
            ));
        }
    }
    None
}

impl LocalOverlay {
    /// Returns the configured `max_death_chance` threshold above which a fighting mission requires
    /// `fire` and `attack-player` rights (default `MAX_DEATH_CHANCE`, 0.10, clamped to `[0.0, 1.0]`).
    pub fn fight_risk_rights_above(&self) -> f64 {
        self.fight_risk_rights_above
            .filter(|v| v.is_finite())
            .map(|v| v.clamp(0.0, crate::group_fire::MAX_ORDER_DEATH_CHANCE))
            .unwrap_or(crate::group_fire::MAX_DEATH_CHANCE)
    }

    /// Whether any hidden base is configured (either `[fuel] hidden_base = true` with `home_point`
    /// or at least one `[[hidden_bases]]` entry).
    pub fn has_hidden_bases(&self) -> bool {
        (self.fuel.hidden_base && self.fuel.home_point.is_some()) || !self.hidden_bases.is_empty()
    }

    /// Returns the hidden base coordinate when `pos` in `solar_system_id` lies at a configured
    /// hidden base (`[fuel] hidden_base = true` + `home_point`, or `[[hidden_bases]]`).
    pub fn hidden_base_at(&self, solar_system_id: u64, pos: Option<[f64; 3]>) -> Option<[f64; 3]> {
        let p = pos?;
        if self.fuel.hidden_base && self.fuel.is_at_home_point(solar_system_id, Some(p)) {
            return self.fuel.home_point;
        }
        self.hidden_bases
            .iter()
            .find(|base| base.contains(solar_system_id, p))
            .map(|base| base.position)
    }

    /// Whether `pos` in `solar_system_id` lies at a configured hidden base.
    pub fn is_hidden_base_point(&self, solar_system_id: u64, pos: Option<[f64; 3]>) -> bool {
        self.hidden_base_at(solar_system_id, pos).is_some()
    }

    /// Whether `pilot_id` is listed in `never_attack` or sibling [`NEVER_ATTACK_FILE`].
    pub fn is_never_attack(&self, pilot_id: u64) -> bool {
        self.never_attack
            .as_ref()
            .is_some_and(|ids| ids.contains(&pilot_id))
            || self.sibling_never_attack.contains(&pilot_id)
    }

    /// Whether any pilot ID is protected by `overlay.never_attack` or sibling [`NEVER_ATTACK_FILE`].
    pub fn has_any_never_attack(&self) -> bool {
        self.never_attack
            .as_ref()
            .is_some_and(|ids| !ids.is_empty())
            || !self.sibling_never_attack.is_empty()
    }

    /// Sorted, deduplicated union of `overlay.never_attack` and sibling [`NEVER_ATTACK_FILE`].
    pub fn all_never_attack_ids(&self) -> Vec<u64> {
        let mut out: Vec<u64> = self
            .never_attack
            .iter()
            .flatten()
            .chain(&self.sibling_never_attack)
            .copied()
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Effective `never_attack` list preserving the `None` (unset) vs `Some(...)` distinction on
    /// `overlay.toml`: sibling [`NEVER_ATTACK_FILE`] only adds to an already-set list and never
    /// turns `None` into `Some`.
    pub fn effective_never_attack(&self) -> Option<Vec<u64>> {
        self.never_attack.as_ref()?;
        Some(self.all_never_attack_ids())
    }

    /// Hours played for `pilot_id` (or matching `pilot_name` in `pilot_profiles`), if known.
    pub fn hours_played(&self, pilot_id: u64, pilot_name: &str) -> Option<f64> {
        if let Some(&h) = self.pilot_hours.get(&pilot_id.to_string()) {
            return Some(h);
        }
        let name = pilot_name.trim();
        if name.is_empty() {
            return None;
        }
        self.pilot_profiles
            .iter()
            .find(|p| p.name.eq_ignore_ascii_case(name))
            .and_then(|p| p.hours_played)
    }

    /// The first of the `slug_blockers` in the system `solar_system_id` that the line from `from` to `to` passes
    /// through, while they hold at `now_ms`.
    pub fn slug_blocker(&self, solar_system_id: u64, from: [f64; 3], to: [f64; 3], now_ms: u64) -> Option<&AvoidZone> {
        if self.slug_blockers_until_s.is_some_and(|until_s| now_ms / 1_000 >= until_s) {
            return None;
        }
        self.slug_blockers.iter().find(|zone| {
            zone.solar_system_id.is_none_or(|id| id == solar_system_id) && point_to_segment_distance(zone.position, from, to) <= zone.radius_m
        })
    }

    /// Applies the overlay to `base` limits. Can only tighten limits, never loosen them, but for the pilots it calls
    /// friends and `leave_on_sight_above`.
    pub fn tighten_limits(&self, mut base: SafetyLimits) -> SafetyLimits {
        if let Some(clearance) = self.min_player_clearance_m
            && clearance.is_finite()
        {
            base.keep_distance |= clearance > base.player_clearance_m;
            base.player_clearance_m = base.player_clearance_m.max(clearance);
        }
        if let Some(clearance) = self.min_cast_clearance_m
            && clearance.is_finite()
        {
            base.cast_clearance_m = base.cast_clearance_m.max(clearance);
        }
        if let Some(reach) = self.min_weapon_reach_m
            && reach.is_finite()
        {
            base.weapon_reach_m = base.weapon_reach_m.max(reach);
        }
        if let Some(chance) = self.leave_on_sight_above
            && (0.0..=1.0).contains(&chance)
        {
            base.leave_on_sight_above = chance;
        }
        if let Some(chance) = self.max_death_chance
            && (0.0..=1.0).contains(&chance)
        {
            base.accept_death_chance(chance);
        }
        if let Some(shell) = self.max_shell_injuries
            && shell.is_finite()
            && shell >= 0.0
        {
            base.max_shell_injuries = base.max_shell_injuries.min(shell);
        }
        if let Some(parked_ok) = self.parked_ok {
            base.keep_distance |= !parked_ok;
            base.parked_ok = parked_ok;
        }
        base.arms = Arc::clone(&self.arms);
        if base.shield_feed.is_none() {
            base.shield_feed = self.shield_feed.clone();
        }
        base.avoid_pilots = self.avoid_pilots.clone();
        base.pilot_profiles = self.pilot_profiles.clone();
        base
    }

    /// Suffix for a pilot's baby classification: `" (baby)"` when `true`, `""` when confirmed
    /// adult (`false`), and `" (baby?)"` when unclassified/missing.
    pub fn pilot_baby_tag(&self, pilot_id: u64) -> &'static str {
        match self.pilot_is_baby.get(&pilot_id.to_string()).copied() {
            Some(true) => " (baby)",
            Some(false) => "",
            None => " (baby?)",
        }
    }

    /// Formats a pilot label with its baby classification suffix (`" (baby)"`, `""`, or `" (baby?)"`).
    pub fn format_pilot_with_baby(&self, name: &str, pilot_id: u64) -> String {
        format!("{name}{}", self.pilot_baby_tag(pilot_id))
    }

    /// Checks whether a candidate 3D destination falls inside a forbidden system or avoid zone.
    pub fn check_destination(&self, solar_system_id: u64, point: [f64; 3]) -> Option<String> {
        if self.avoid_systems.contains(&solar_system_id) {
            return Some(format!(
                "solar system {solar_system_id} is listed in local overlay avoid_systems"
            ));
        }
        avoided(&self.avoid_zones, solar_system_id, point)
    }

    /// Checks a live safety snapshot against forbidden systems and avoid zones. Pilots to avoid are part of
    /// the tightened limits.
    pub fn check_snapshot(&self, snap: &SafetySnapshot) -> Vec<String> {
        let mut reasons = Vec::new();
        if self.avoid_systems.contains(&snap.solar_system_id) {
            reasons.push(format!(
                "current solar system {} is in local overlay avoid_systems",
                snap.solar_system_id
            ));
        }
        if let Some(pos) = snap.position
            && let Some(msg) = self.check_destination(snap.solar_system_id, pos)
        {
            reasons.push(msg);
        }
        reasons
    }

    /// Looks up a configured `PilotProfile` by case-insensitive pilot name.
    pub fn find_pilot_profile(&self, name: &str) -> Option<&PilotProfile> {
        if name.trim().is_empty() {
            return None;
        }
        self.pilot_profiles
            .iter()
            .find(|p| p.name.eq_ignore_ascii_case(name))
    }

    /// Returns true if `name` is listed in `avoid_pilots` or has a `pilot_profiles` entry that is neither
    /// neutral nor a friend (used to decide whether a player beyond 25 km still needs 3D position resolution).
    pub fn is_tracked_pilot(&self, name: &str) -> bool {
        if name.trim().is_empty() {
            return false;
        }
        if let Some(p) = self.find_pilot_profile(name) {
            return !matches!(p.tier, PilotThreatTier::Neutral | PilotThreatTier::Friend);
        }
        self.avoid_pilots
            .iter()
            .any(|h| h.eq_ignore_ascii_case(name))
    }

    /// Evaluates one observed player ship against `avoid_pilots` and tiered `pilot_profiles`.
    pub fn evaluate_pilot_threat(
        &self,
        ship: &NearbyShipSummary,
        closing: bool,
    ) -> PilotThreatAction {
        if ship.npc || ship.name.trim().is_empty() {
            return PilotThreatAction::Ignore;
        }
        let parked = ship.speed_mps < crate::safety::CRAFT_PARKED_SPEED_MPS && !closing;

        if let Some(profile) = self
            .pilot_profiles
            .iter()
            .find(|p| p.name.eq_ignore_ascii_case(&ship.name))
        {
            let prefer_cast = profile.cast_ability == CastCapability::NonCaster;
            return match profile.tier {
                PilotThreatTier::Hunter => PilotThreatAction::Evade {
                    prefer_cast,
                    reason: format!(
                        "hunter \"{}\" detected {:.1} km away",
                        ship.name,
                        ship.distance_m / 1000.0
                    ),
                },
                PilotThreatTier::Opportunist => {
                    let cap_m = profile
                        .parked_radius_m
                        .unwrap_or(DEFAULT_OPPORTUNIST_PARKED_RADIUS_M);
                    if closing {
                        PilotThreatAction::Evade {
                            prefer_cast,
                            reason: format!(
                                "closing opportunist \"{}\" at {:.1} km",
                                ship.name,
                                ship.distance_m / 1000.0
                            ),
                        }
                    } else if parked && profile.cast_ability == CastCapability::NonCaster {
                        if ship.distance_m <= crate::safety::CRAFT_PARKED_SHADE_CLEAR_M {
                            PilotThreatAction::Evade {
                                prefer_cast: true,
                                reason: format!(
                                    "parked non-caster opportunist \"{}\" within {:.1} km",
                                    ship.name,
                                    ship.distance_m / 1000.0
                                ),
                            }
                        } else {
                            PilotThreatAction::Watch {
                                reason: format!(
                                    "watching parked non-caster opportunist \"{}\" at {:.1} km",
                                    ship.name,
                                    ship.distance_m / 1000.0
                                ),
                            }
                        }
                    } else if ship.distance_m <= cap_m {
                        PilotThreatAction::Evade {
                            prefer_cast,
                            reason: format!(
                                "opportunist \"{}\" within {:.1} km (cap {:.0} km)",
                                ship.name,
                                ship.distance_m / 1000.0,
                                cap_m / 1000.0
                            ),
                        }
                    } else {
                        PilotThreatAction::Watch {
                            reason: format!(
                                "opportunist \"{}\" parked beyond {:.0} km ({:.1} km)",
                                ship.name,
                                cap_m / 1000.0,
                                ship.distance_m / 1000.0
                            ),
                        }
                    }
                }
                PilotThreatTier::ArmedUnknown => {
                    let cap_m = profile
                        .parked_radius_m
                        .unwrap_or(DEFAULT_ARMED_UNKNOWN_RADIUS_M);
                    if closing || ship.distance_m <= cap_m {
                        PilotThreatAction::Evade {
                            prefer_cast,
                            reason: format!(
                                "armed_unknown \"{}\" at {:.1} km",
                                ship.name,
                                ship.distance_m / 1000.0
                            ),
                        }
                    } else {
                        PilotThreatAction::Watch {
                            reason: format!(
                                "watching armed_unknown \"{}\" at {:.1} km",
                                ship.name,
                                ship.distance_m / 1000.0
                            ),
                        }
                    }
                }
                PilotThreatTier::Neutral | PilotThreatTier::Friend => PilotThreatAction::Ignore,
            };
        }

        if self
            .avoid_pilots
            .iter()
            .any(|bad| bad.eq_ignore_ascii_case(&ship.name))
        {
            return PilotThreatAction::Evade {
                prefer_cast: false,
                reason: format!(
                    "avoided pilot \"{}\" detected {:.1} km away",
                    ship.name,
                    ship.distance_m / 1000.0
                ),
            };
        }
        PilotThreatAction::Ignore
    }

    /// Deterministic SHA-256 hex digest of this overlay so saved plans detect intel updates.
    pub fn sha256(&self) -> Result<String> {
        let bytes = serde_json::to_vec(self)?;
        let mut hasher = Sha256::new();
        hasher.update(bytes);
        Ok(format!("{:x}", hasher.finalize()))
    }
}

/// Returns the default local overlay file path (`GMIND_OVERLAY` if set).
pub fn default_overlay_path() -> Result<PathBuf> {
    if let Some(override_path) = std::env::var_os("GMIND_OVERLAY").filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(override_path));
    }
    #[cfg(target_os = "macos")]
    {
        let home = std::env::var_os("HOME").context("HOME environment variable is not set")?;
        Ok(PathBuf::from(home)
            .join("Library")
            .join("Application Support")
            .join("gmind")
            .join("overlay.toml"))
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
            return Ok(PathBuf::from(xdg).join("gmind").join("overlay.toml"));
        }
        let home = std::env::var_os("HOME").context("HOME environment variable is not set")?;
        Ok(PathBuf::from(home)
            .join(".config")
            .join("gmind")
            .join("overlay.toml"))
    }
    #[cfg(windows)]
    {
        let local = std::env::var_os("LOCALAPPDATA")
            .context("LOCALAPPDATA environment variable is not set")?;
        Ok(PathBuf::from(local).join("gmind").join("overlay.toml"))
    }
}

/// Parses optional sibling [`NEVER_ATTACK_FILE`] JSON (character IDs only).
/// Accepts either a top-level JSON array `[42001, 42002]` or a JSON object with a
/// `"character_ids"` or `"never_attack"` array of positive integer IDs.
pub fn parse_never_attack_json(raw: &str) -> Result<Vec<u64>> {
    let val: serde_json::Value = serde_json::from_str(raw)
        .context("parsing never-attack.json as JSON")?;
    let arr = if let Some(list) = val.as_array() {
        list
    } else if let Some(list) = val.get("character_ids").and_then(serde_json::Value::as_array) {
        list
    } else if let Some(list) = val.get("never_attack").and_then(serde_json::Value::as_array) {
        list
    } else {
        anyhow::bail!(
            "never-attack.json must be a JSON array of character IDs or an object with \"character_ids\""
        );
    };
    let mut ids = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let id = item
            .as_u64()
            .or_else(|| item.as_str().and_then(|s| s.trim().parse::<u64>().ok()))
            .filter(|&id| id > 0)
            .with_context(|| format!("never-attack.json entry {idx} is not a positive character ID: {item}"))?;
        ids.push(id);
    }
    ids.sort_unstable();
    ids.dedup();
    Ok(ids)
}

/// Loads optional sibling [`NEVER_ATTACK_FILE`] from `path`, returning an empty list when absent.
pub fn load_never_attack_file(path: &Path) -> Result<Vec<u64>> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("reading {NEVER_ATTACK_FILE} at {}", path.display()))?;
    parse_never_attack_json(&raw)
        .with_context(|| format!("loading {NEVER_ATTACK_FILE} from {}", path.display()))
}

/// When the overlay at `path`, [`WEAPONS_FILE`], and [`NEVER_ATTACK_FILE`] beside it were last
/// written, or `None` without an overlay.
pub fn overlay_written(path: &Path) -> Option<(SystemTime, Option<SystemTime>, Option<SystemTime>)> {
    let written = |path: &Path| std::fs::metadata(path).ok()?.modified().ok();
    Some((
        written(path)?,
        written(&path.with_file_name(WEAPONS_FILE)),
        written(&path.with_file_name(NEVER_ATTACK_FILE)),
    ))
}

/// Loads `overlay.toml`, [`WEAPONS_FILE`], and [`NEVER_ATTACK_FILE`], keeping `last_good_sibling`
/// and returning its error message if [`NEVER_ATTACK_FILE`] fails to parse during hot-reload.
pub fn load_overlay_preserving_never_attack(
    path: &Path,
    last_good_sibling: &[u64],
) -> Result<(LocalOverlay, Option<String>)> {
    let never_path = path.with_file_name(NEVER_ATTACK_FILE);
    if !path.exists() {
        let (sibling_never_attack, never_err) = match load_never_attack_file(&never_path) {
            Ok(ids) => (ids, None),
            Err(err) => (last_good_sibling.to_vec(), Some(format!("{err:#}"))),
        };
        return Ok((
            LocalOverlay {
                sibling_never_attack,
                shield_feed: ShieldFeed::resolve_path(None, None, Some(path))
                    .map(|p| Arc::new(ShieldFeed::new(p))),
                ..LocalOverlay::default()
            },
            never_err,
        ));
    }
    let written = overlay_written(path);
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("reading local overlay {}", path.display()))?;
    let mut overlay: LocalOverlay = if path.extension().and_then(|e| e.to_str()) == Some("json") {
        serde_json::from_str(&text)
            .with_context(|| format!("parsing JSON overlay {}", path.display()))?
    } else {
        toml::from_str(&text).with_context(|| format!("parsing TOML overlay {}", path.display()))?
    };
    for good in overlay.drop.iter() {
        if overlay.keep.contains(good) {
            anyhow::bail!("local overlay {} names {good:?} in both [keep] and drop", path.display());
        }
    }
    overlay.arms = Arc::new(Arms::load(&path.with_file_name(WEAPONS_FILE))?);
    let (sibling_never_attack, never_err) = match load_never_attack_file(&never_path) {
        Ok(ids) => (ids, None),
        Err(err) => (last_good_sibling.to_vec(), Some(format!("{err:#}"))),
    };
    overlay.sibling_never_attack = sibling_never_attack;
    overlay.shield_feed = ShieldFeed::resolve_path(None, overlay.shields_path.as_deref(), Some(path))
        .map(|p| Arc::new(ShieldFeed::new(p)));
    overlay.written = written;
    Ok((overlay, never_err))
}

/// Loads the local overlay from `path` (TOML or JSON), [`WEAPONS_FILE`], and optional
/// [`NEVER_ATTACK_FILE`] beside it. Returns `Default` when missing.
pub fn load_overlay_from(path: &Path) -> Result<LocalOverlay> {
    let (overlay, never_err) = load_overlay_preserving_never_attack(path, &[])?;
    if let Some(err) = never_err {
        anyhow::bail!("{err}");
    }
    Ok(overlay)
}

/// Loads the default local overlay if present, else returns an empty default overlay.
pub fn load_default_overlay() -> Result<LocalOverlay> {
    let path = default_overlay_path()?;
    load_overlay_from(&path)
}

/// Returns the default local persistent spatial atlas path (`GMIND_ATLAS` if set).
pub fn default_atlas_path() -> Result<PathBuf> {
    if let Some(override_path) = std::env::var_os("GMIND_ATLAS").filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(override_path));
    }
    let overlay = default_overlay_path()?;
    Ok(overlay
        .parent()
        .map(|p| p.join("atlas.json"))
        .unwrap_or_else(|| PathBuf::from("atlas.json")))
}

/// Returns the sibling `landmarks.json` path beside an `overlay.toml` or `atlas.json` path.
pub fn landmarks_path_beside(path: &Path) -> PathBuf {
    path.with_file_name("landmarks.json")
}

/// Loads the default local persistent `Atlas` if present, merging any sibling `landmarks.json`
/// beside `atlas.json` or `overlay.toml` when present (ignoring missing files).
pub fn load_default_atlas() -> Result<ghost_world::Atlas> {
    let path = default_atlas_path()?;
    let mut atlas = ghost_world::Atlas::load(&path)?;
    let mut candidates = vec![landmarks_path_beside(&path)];
    if let Ok(overlay) = default_overlay_path() {
        let beside_overlay = landmarks_path_beside(&overlay);
        if !candidates.contains(&beside_overlay) {
            candidates.push(beside_overlay);
        }
    }
    for lm_path in candidates {
        if let Ok(Some(table)) = ghost_world::LandmarksTable::load(&lm_path) {
            atlas.merge_landmarks(&table);
        }
    }
    Ok(atlas)
}

/// Acquires an exclusive sibling `.lock` file beside `overlay.toml` to serialize read-modify-write
/// updates across concurrent processes.
pub fn lock_overlay_file(path: &Path) -> Result<std::fs::File> {
    ghost_world::lock_sibling_file(path)
        .with_context(|| format!("locking local overlay {}", path.display()))
}

fn save_overlay_unlocked(path: &Path, overlay: &LocalOverlay) -> Result<()> {
    let text = toml::to_string_pretty(overlay).context("serializing local overlay")?;
    ghost_world::atomic_write_file(path, text.as_bytes())
        .with_context(|| format!("writing local overlay {}", path.display()))
}

/// Saves `overlay` to `path` as TOML atomically under a sibling `.lock`, creating parent
/// directories if needed.
pub fn save_overlay_to(path: &Path, overlay: &LocalOverlay) -> Result<()> {
    let _locked = lock_overlay_file(path)?;
    save_overlay_unlocked(path, overlay)
}

/// Atomically loads, modifies, and saves `LocalOverlay` at `path` under a sibling `.lock` file.
pub fn edit_overlay_at<R>(
    path: &Path,
    change: impl FnOnce(&mut LocalOverlay) -> Result<R>,
) -> Result<R> {
    let _locked = lock_overlay_file(path)?;
    let mut overlay = load_overlay_from(path)?;
    let out = change(&mut overlay)?;
    save_overlay_unlocked(path, &overlay)?;
    Ok(out)
}

/// Returns a commented starter `overlay.toml` template that pilots can customize locally.
pub fn starter_overlay_toml() -> &'static str {
    "# Local private gmind overlay (never shared or touched by mission import).\n\
     # This file can only tighten compiled safety limits, never loosen them, except that the pilots\n\
     # it calls friends are no danger until they attack, and for leave_on_sight_above.\n\
     \n\
     # A larger distance than this also counts while the Leap could get the ship away.\n\
     # min_player_clearance_m = 25000.0\n\
     # min_cast_clearance_m = 2500.0\n\
     # min_weapon_reach_m = 100000.0\n\
     # leave_on_sight_above = 0.1\n\
     # max_death_chance = 0.1\n\
     # fight_risk_rights_above = 0.1\n\
     # max_shell_injuries = 30.0\n\
     # min_overheat_margin_k = 50.0\n\
     \n\
     # Scopes considered routine by `gmind explain` (higher scopes are highlighted).\n\
     routine_scopes = [\"observe\", \"nav\"]\n\
     \n\
     # avoid_pilots = []\n\
     # never_attack = []\n\
     # avoid_systems = []\n\
     \n\
     # How much of a good stays aboard at least when a full hold throws some out.\n\
     # [keep]\n\
     # Nickel-iron = 94000\n\
     # Bulk goods to leave behind on wreck_round / loot_nearby (including Debris refine products).\n\
     # drop = [\"Feldspar\", \"Carbon\", \"Silica\"]\n\
     # \"Iron sulfide\" = 5000\n\
     \n\
     # The ship loots what its kills leave. `false` turns that off, and a table sets from how far away and for how long.\n\
     # loot_kills = { within_m = 50000, within_s = 600 }\n\
     \n\
     # The daemon tells `reserve_low` once when the ship has less fuel than this, with what it can make of its hold.\n\
     # `keep_ready_kg` keeps that much ready fuel (tanks and hold together) printed in the background.\n\
     # [fuel]\n\
     # reserve_kg = 2000.0\n\
     # keep_ready_kg = 3000.0\n\
     \n\
     # Railgun Slug floor (loaded plus spare). Below `min_slugs`, the daemon emits `slugs_low` and, while\n\
     # parked with an online full Printer and full-batch inputs aboard, prints more automatically.\n\
     # [slugs]\n\
     # min_slugs = 50\n\
     # keep = [\"Platinoids\", \"Tetrataenite\"]\n\
     \n\
     # [[pilot_profiles]]\n\
     # name = \"Example Pilot\"\n\
     # tier = \"friend\"\n\
     \n\
     # [[avoid_zones]]\n\
     # name = \"Example Hazard\"\n\
     # solar_system_id = 30000001\n\
     # position = [0.0, 0.0, 0.0]\n\
     # radius_m = 25000.0\n"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_overlay_names_goods_to_keep_by_their_amounts() {
        let text = "[keep]\nNickel-iron = 94000\n\"Iron sulfide\" = 5000.5\nDebris = 1e9\n";
        let read: LocalOverlay = toml::from_str(text).unwrap();
        assert_eq!(read.keep.to_string(), "Debris:1000000000,Iron sulfide:5000.5,Nickel-iron:94000");
        assert_eq!(toml::from_str::<LocalOverlay>(&toml::to_string(&read).unwrap()).unwrap(), read);
        // One that a slip in a name would leave without what its pilot wants to keep.
        let slip = toml::from_str::<LocalOverlay>("[keep]\n\"Nickel iron\" = 94000\n").unwrap_err().to_string();
        assert!(slip.contains("`keep` names \"Nickel iron\", which no ship throws out"), "{slip}");
        let starter = starter_overlay_toml().replace("# [keep]\n# Nickel-iron", "[keep]\nNickel-iron");
        assert_eq!(toml::from_str::<LocalOverlay>(&starter).unwrap().keep.to_string(), "Nickel-iron:94000");
    }

    #[test]
    fn a_slug_blocker_stands_in_the_lines_through_it_in_its_system_until_its_time() {
        let text = "slug_blockers_until_s = 2000\n[[slug_blockers]]\nname = \"Wall\"\nsolar_system_id = 7\nposition = [0, 7000, 0]\nradius_m = 1000\n";
        let read: LocalOverlay = toml::from_str(text).unwrap();
        assert_eq!(toml::from_str::<LocalOverlay>(&toml::to_string(&read).unwrap()).unwrap(), read);
        let stops = |system: u64, to: [f64; 3], now_s: u64| read.slug_blocker(system, [0.0; 3], to, now_s * 1_000).map(|zone| zone.name.as_str());
        assert_eq!(stops(7, [0.0, 14_000.0, 0.0], 1_999), Some("Wall"));
        // Past its edge, short of it, in another system, and once its time is over.
        assert_eq!(stops(7, [2_100.0, 14_000.0, 0.0], 1_999), None);
        assert_eq!(stops(7, [0.0, 5_900.0, 0.0], 1_999), None);
        assert_eq!(stops(8, [0.0, 14_000.0, 0.0], 1_999), None);
        assert_eq!(stops(7, [0.0, 14_000.0, 0.0], 2_000), None);
    }

    #[test]
    fn a_creche_plan_needs_three_boxes_of_the_hull() {
        let plan = |hull: &str| {
            let text = format!(
                "[creches.\"Old Creche\"]\nhull = [{hull}]\n\
                 way_in = [[0.0, 0.0, 800.0]]\nway_out = [[2500, -1500, 800], [6000, -1500, 800]]\n"
            );
            toml::from_str::<LocalOverlay>(&text)
        };
        let boxes = |count: usize| vec!["{ number = 7, centre = [1200, 0, 0] }"; count].join(", ");
        let read = plan(&boxes(3)).unwrap();
        let creche = &read.creches["Old Creche"];
        assert_eq!((creche.hull[2].number, creche.hull[2].centre), (7, [1_200.0, 0.0, 0.0]));
        assert_eq!((creche.way_in.len(), creche.way_out.len()), (1, 2));
        assert_eq!(toml::from_str::<LocalOverlay>(&toml::to_string(&read).unwrap()).unwrap(), read);
        assert!(plan(&boxes(2)).is_err());
    }

    #[test]
    fn overlay_only_tightens_safety_limits_and_blocks_avoid_zones() {
        let toml_text = r#"
min_player_clearance_m = 40000.0
max_shell_injuries = 15.0
min_overheat_margin_k = 10.0

[[avoid_zones]]
name = "Known Camp"
solar_system_id = 30000001
position = [12000.0, 0.0, 0.0]
radius_m = 25000.0
"#;
        let overlay: LocalOverlay = toml::from_str(toml_text).unwrap();
        let tightened = overlay.tighten_limits(SafetyLimits::default());
        assert_eq!(tightened.player_clearance_m, 40_000.0);
        assert_eq!(tightened.max_shell_injuries, 15.0);
        // A looser max_shell_injuries (80 > default 30) must preserve the default 30.
        let loose_shell: LocalOverlay = toml::from_str("max_shell_injuries = 80.0\n").unwrap();
        assert_eq!(loose_shell.tighten_limits(SafetyLimits::default()).max_shell_injuries, 30.0);
        assert_eq!(tightened.cast_clearance_m, 2_500.0);
        for (asked, clearance_m) in [("4000.0", 4_000.0), ("1000.0", 2_500.0), ("inf", 2_500.0), ("nan", 2_500.0)] {
            let overlay: LocalOverlay = toml::from_str(&format!("min_cast_clearance_m = {asked}")).unwrap();
            assert_eq!(overlay.tighten_limits(SafetyLimits::default()).cast_clearance_m, clearance_m, "{asked}");
        }
        for (asked, reach_m) in [("150e3", 150_000.0), ("50e3", 100_000.0), ("inf", 100_000.0), ("nan", 100_000.0)] {
            let overlay: LocalOverlay = toml::from_str(&format!("min_weapon_reach_m = {asked}")).unwrap();
            assert_eq!(overlay.tighten_limits(SafetyLimits::default()).weapon_reach_m, reach_m, "{asked}");
        }
        for (asked, above) in [("0.25", 0.25), ("0.0", 0.0), ("1", 1.0), ("25", 0.1), ("-1", 0.1), ("nan", 0.1)] {
            let overlay: LocalOverlay = toml::from_str(&format!("leave_on_sight_above = {asked}")).unwrap();
            assert_eq!(overlay.tighten_limits(SafetyLimits::default()).leave_on_sight_above, above, "{asked}");
        }

        let hit = overlay.check_destination(30000001, [12_200.0, 0.0, 0.0]);
        assert!(hit.unwrap().contains("Known Camp"));
        assert!(overlay.check_destination(30000002, [12_200.0, 0.0, 0.0]).is_none());
    }

    #[test]
    fn an_overlay_brings_the_weapons_file_beside_it() {
        let dir = tempfile::tempdir().unwrap();
        let (path, weapons) = (dir.path().join("overlay.toml"), dir.path().join(WEAPONS_FILE));
        assert_eq!(overlay_written(&path), None);
        std::fs::write(&path, "avoid_pilots = []\n").unwrap();
        let alone = overlay_written(&path);
        assert_eq!(load_overlay_from(&path).unwrap().arms, Arc::default());

        std::fs::write(&weapons, r#"{"pilots": {"Someone": {"Cutting Laser": 2}}}"#).unwrap();
        assert_ne!(overlay_written(&path), alone);
        let overlay = load_overlay_from(&path).unwrap();
        assert_eq!(overlay.arms.known_pilots(), 1);
        assert_eq!(overlay.tighten_limits(SafetyLimits::default()).arms, overlay.arms);

        std::fs::write(&weapons, r#"{"pilots": "#).unwrap();
        let refused = format!("{:#}", load_overlay_from(&path).unwrap_err());
        assert!(refused.contains(WEAPONS_FILE), "{refused}");
    }

    #[test]
    fn tiered_pilot_profiles_distinguish_hunter_opportunist_and_non_caster() {
        let toml_text = r#"
[[pilot_profiles]]
name = "AlphaHunter"
tier = "hunter"
cast_ability = "casts"

[[pilot_profiles]]
name = "BetaOpp"
tier = "opportunist"
cast_ability = "non_caster"

[[pilot_profiles]]
name = "GammaOpp"
tier = "opportunist"
cast_ability = "casts"
"#;
        let overlay: LocalOverlay = toml::from_str(toml_text).unwrap();
        let make_ship = |name: &str, dist: f64, speed: f64| NearbyShipSummary {
            pilot_id: None,
            ball_id: "p".into(),
            name: name.into(),
            ship_name: String::new(),
            type_name: "Reflex".into(),
            npc: false,
            distance_m: dist,
            speed_mps: speed,
            speed_known: true,
            closing: false,
            targeting_me: false,
            attacking_me: false,
            attacks_from_afar: false,
            position: None,
            friend: false,
            tribe_member: false,
            empty_hull: false,
            target_shield: None,
        };

        // Hunter evades on sight at 200 km.
        assert!(matches!(
            overlay.evaluate_pilot_threat(&make_ship("AlphaHunter", 200_000.0, 0.0), false),
            PilotThreatAction::Evade { prefer_cast: false, .. }
        ));
        // Parked non-caster opportunist at 35 km -> watch only.
        assert!(matches!(
            overlay.evaluate_pilot_threat(&make_ship("BetaOpp", 35_000.0, 0.0), false),
            PilotThreatAction::Watch { .. }
        ));
        // Closing non-caster opportunist at 150 km -> evade preferring cast!
        assert!(matches!(
            overlay.evaluate_pilot_threat(&make_ship("BetaOpp", 150_000.0, 60.0), true),
            PilotThreatAction::Evade { prefer_cast: true, .. }
        ));
        // Parked casting opportunist at 35 km (<= 40 km cap) -> evade; at 50 km -> watch.
        assert!(matches!(
            overlay.evaluate_pilot_threat(&make_ship("GammaOpp", 35_000.0, 0.0), false),
            PilotThreatAction::Evade { .. }
        ));
        assert!(matches!(
            overlay.evaluate_pilot_threat(&make_ship("GammaOpp", 50_000.0, 0.0), false),
            PilotThreatAction::Watch { .. }
        ));
    }

    #[test]
    fn never_attack_distinguishes_absent_from_empty_and_listed_numbers() {
        let absent: LocalOverlay = toml::from_str("avoid_pilots = []\n").unwrap();
        assert_eq!(absent.never_attack, None);
        assert!(!absent.is_never_attack(42001));

        let empty: LocalOverlay = toml::from_str("never_attack = []\n").unwrap();
        assert_eq!(empty.never_attack, Some(vec![]));
        assert!(!empty.is_never_attack(42001));

        let listed: LocalOverlay = toml::from_str("never_attack = [42001, 42002]\n").unwrap();
        assert_eq!(listed.never_attack, Some(vec![42001, 42002]));
        assert!(listed.is_never_attack(42001) && listed.is_never_attack(42002) && !listed.is_never_attack(42003));
        assert_eq!(toml::from_str::<LocalOverlay>(&toml::to_string(&listed).unwrap()).unwrap(), listed);
    }

    #[test]
    fn fetch_entries_and_overlay_relative_paths_parse_and_resolve() {
        let toml_text = r#"
duel_policy_path = "duel-policy.json"

[[fetch]]
url = "https://example.invalid/duel.json"
file = "duel-policy.json"
every_s = 600
sign = true

[[fetch]]
url = "https://example.invalid/public.json"
file = "wreck-fields.json"
"#;
        let overlay: LocalOverlay = toml::from_str(toml_text).unwrap();
        assert_eq!(overlay.fetch.len(), 2);
        assert_eq!(overlay.fetch[0].every_s, 600);
        assert!(overlay.fetch[0].sign);
        assert_eq!(overlay.fetch[1].every_s, DEFAULT_FETCH_INTERVAL_S);
        assert!(!overlay.fetch[1].sign);

        let ov_path = Path::new("/tmp/gmind-cfg/overlay.toml");
        assert_eq!(
            resolve_overlay_relative("duel-policy.json", Some(ov_path)),
            PathBuf::from("/tmp/gmind-cfg/duel-policy.json")
        );
        assert_eq!(
            resolve_overlay_relative("/abs/duel.json", Some(ov_path)),
            PathBuf::from("/abs/duel.json")
        );
        assert_eq!(
            resolve_overlay_relative("duel-policy.json", None),
            PathBuf::from("duel-policy.json")
        );
    }

    #[test]
    fn overlay_drop_parses_and_rejects_overlap_with_keep() {
        let dir = tempfile::tempdir().unwrap();
        let ok_path = dir.path().join("ok.toml");
        std::fs::write(&ok_path, "drop = [\"Feldspar\", \"Carbon\", \"Silica\"]\n[keep]\nNickel-iron = 1e9\n").unwrap();
        let ov = load_overlay_from(&ok_path).unwrap();
        assert_eq!(ov.drop.to_string(), "Carbon,Feldspar,Silica");
        assert!(ov.keep.contains("Nickel-iron"));

        let bad_path = dir.path().join("bad.toml");
        std::fs::write(&bad_path, "drop = [\"Feldspar\"]\n[keep]\nFeldspar = 1e9\n").unwrap();
        let err = load_overlay_from(&bad_path).unwrap_err().to_string();
        assert!(err.contains("both [keep] and drop"), "{err}");
    }

    #[test]
    fn edit_overlay_at_serializes_concurrent_writers_under_sibling_lock() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("overlay.toml");
        save_overlay_to(&path, &LocalOverlay::default()).unwrap();
        let threads: Vec<_> = (0..6)
            .map(|i| {
                let p = path.clone();
                std::thread::spawn(move || {
                    edit_overlay_at(&p, |ov| {
                        ov.avoid_systems.push(30_000_000 + i);
                        Ok(())
                    })
                    .unwrap();
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        let loaded = load_overlay_from(&path).unwrap();
        assert_eq!(loaded.avoid_systems.len(), 6);
        for i in 0..6 {
            assert!(loaded.avoid_systems.contains(&(30_000_000 + i)));
        }
        assert!(path.with_file_name("overlay.toml.lock").exists());
    }

    #[test]
    fn sibling_never_attack_unions_without_weakening_none_or_writing_back_and_preserves_last_good() {
        let dir = tempfile::tempdir().unwrap();
        let ov_path = dir.path().join("overlay.toml");
        let na_path = dir.path().join(NEVER_ATTACK_FILE);

        // 1. When overlay.never_attack is None, sibling never-attack.json still protects listed
        // IDs via is_never_attack / all_never_attack_ids, but never turns effective_never_attack
        // from None into Some.
        std::fs::write(&ov_path, "avoid_systems = []\n").unwrap();
        std::fs::write(&na_path, "[42002, 42001, 42002]").unwrap();
        let ov = load_overlay_from(&ov_path).unwrap();
        assert_eq!(ov.never_attack, None);
        assert_eq!(ov.effective_never_attack(), None);
        assert_eq!(ov.sibling_never_attack, vec![42001, 42002]);
        assert!(ov.is_never_attack(42001) && ov.is_never_attack(42002) && !ov.is_never_attack(42099));
        assert!(ov.has_any_never_attack());

        // 2. Saving overlay.toml never writes sibling IDs back into overlay.toml.
        save_overlay_to(&ov_path, &ov).unwrap();
        let saved_raw = std::fs::read_to_string(&ov_path).unwrap();
        assert!(!saved_raw.contains("42001"), "sibling IDs leaked into overlay.toml: {saved_raw}");

        // 3. When overlay.never_attack is Some([42003]), effective_never_attack unions both.
        std::fs::write(&ov_path, "never_attack = [42003]\n").unwrap();
        std::fs::write(&na_path, r#"{"character_ids": [42001, "42002"]}"#).unwrap();
        let ov2 = load_overlay_from(&ov_path).unwrap();
        assert_eq!(ov2.effective_never_attack(), Some(vec![42001, 42002, 42003]));
        assert!(overlay_written(&ov_path).is_some());

        // 4. Parse error on never-attack.json preserves last_good_sibling on hot-reload.
        std::fs::write(&na_path, "{broken json").unwrap();
        assert!(load_overlay_from(&ov_path).is_err());
        let (preserved, err) =
            load_overlay_preserving_never_attack(&ov_path, &ov2.sibling_never_attack).unwrap();
        assert!(err.is_some());
        assert_eq!(preserved.sibling_never_attack, vec![42001, 42002]);
        assert_eq!(preserved.effective_never_attack(), Some(vec![42001, 42002, 42003]));
    }
}
